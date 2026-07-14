//! HDRI environment maps: load Radiance .hdr, downsample, and precompute
//! image-based lighting (SH9 diffuse irradiance + GGX-prefiltered specular mips).
//!
//! Radiance values are treated as absolute luminance (cd/m²) — the capture scene's
//! HDRI Sky volume runs in Exposure mode with exposure=0 / multiplier=1, so HDRP
//! consumes the raw cubemap values the same way. Display mapping happens later via
//! the fixed-exposure divide (1.2 * 2^EV100).

use anyhow::{Context, Result};
use glam::Vec3;
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

/// HDRP's effective HDRI-sky intensity is ~2850× the raw .hdr values at the
/// per-HDRI FixedExposureEV settings — calibrated against the v1 reference render
/// in run `ablation_closeup_10` (kloofendal @ EV 13.5): cloud bodies (raw p90
/// ≈ 0.88) land at ~0.31 sRGB, i.e. ~0.15 pre-ACES, requiring
/// K = 0.15 · 1.2 · 2^13.5 / 0.88 ≈ 2850. Applied to sky radiance only; the
/// analytic sun stays in absolute lux.
pub const SKY_SCALE: f32 = 2850.0;

/// Default visible-background equirect width (height = w/2). The native HDRIs are
/// 16384 wide; this is the sharp-at-4K default that keeps GPU memory bounded for
/// multi-HDRI runs (16 bytes/texel: 8192² → 0.5 GB, 16384² → 2.1 GB per map).
/// Override with `--bg-res` (batch) / DatasetSpec.bg_w. The IBL prefilter is
/// always derived from the small `IBL_W` map below, independent of this.
pub const DEFAULT_BG_W: usize = 8192;
const IBL_W: usize = 128;
const IBL_H: usize = 64;
const SH_W: usize = 64;
const SH_H: usize = 32;
const SPEC_MIPS: usize = crate::consts::SPEC_MIPS as usize; // single-sourced
const SPEC_SAMPLES: usize = 64;

#[derive(Clone)]
pub struct Image32F {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>, // rgb interleaved
}

impl Image32F {
    pub fn new(w: usize, h: usize) -> Self {
        Image32F { w, h, data: vec![0.0; w * h * 3] }
    }

    #[inline]
    pub fn texel(&self, x: usize, y: usize) -> Vec3 {
        let i = (y * self.w + x) * 3;
        Vec3::new(self.data[i], self.data[i + 1], self.data[i + 2])
    }

    #[inline]
    pub fn set_texel(&mut self, x: usize, y: usize, c: Vec3) {
        let i = (y * self.w + x) * 3;
        self.data[i] = c.x;
        self.data[i + 1] = c.y;
        self.data[i + 2] = c.z;
    }

    /// Bilinear sample, u wraps, v clamps. (u, v) in [0,1].
    pub fn sample(&self, u: f32, v: f32) -> Vec3 {
        let x = u * self.w as f32 - 0.5;
        let y = v * self.h as f32 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let xi = |x: f32| -> usize {
            let w = self.w as i64;
            (((x as i64) % w + w) % w) as usize
        };
        let yi = |y: f32| -> usize { (y.max(0.0) as usize).min(self.h - 1) };
        let (x0i, x1i) = (xi(x0), xi(x0 + 1.0));
        let (y0i, y1i) = (yi(y0), yi(y0 + 1.0));
        self.texel(x0i, y0i) * (1.0 - fx) * (1.0 - fy)
            + self.texel(x1i, y0i) * fx * (1.0 - fy)
            + self.texel(x0i, y1i) * (1.0 - fx) * fy
            + self.texel(x1i, y1i) * fx * fy
    }
}

/// Equirect direction → (u, v).
#[inline]
pub fn dir_to_uv(d: Vec3) -> (f32, f32) {
    let u = d.x.atan2(d.z) / std::f32::consts::TAU + 0.5;
    let v = d.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
    (u, v)
}

/// Equirect (u, v) → direction.
#[inline]
pub fn uv_to_dir(u: f32, v: f32) -> Vec3 {
    let phi = (u - 0.5) * std::f32::consts::TAU;
    let theta = v * std::f32::consts::PI;
    let st = theta.sin();
    Vec3::new(st * phi.sin(), theta.cos(), st * phi.cos())
}

pub struct EnvMap {
    pub bg: Image32F,
    /// 9 RGB SH coefficients of radiance, cosine-convolution folded in at eval.
    pub sh: [[f32; 3]; 9],
    /// Prefiltered specular chain, mip 0 = roughness 0 … last = roughness 1.
    pub spec_mips: Vec<Image32F>,
    /// Mean radiance near the horizon (fog inscatter color).
    pub horizon: Vec3,
}

impl EnvMap {
    /// `bg_w` is the visible-background equirect width (height = w/2); the source
    /// is area-resampled to it (kept native when bg_w == the source width). The
    /// IBL (SH9 + specular + horizon) is always built from the small `IBL_W` map,
    /// so raising bg_w sharpens only the directly-visible sky, not the lighting.
    pub fn load(hdr_path: &Path, cache_dir: &Path, slug: &str, bg_w: usize) -> Result<EnvMap> {
        let mut bg = load_bg_cached(hdr_path, cache_dir, slug, bg_w)?;
        for v in &mut bg.data {
            *v *= SKY_SCALE;
        }
        let ibl = resize_area(&bg, IBL_W, IBL_H);
        let shsrc = resize_area(&ibl, SH_W, SH_H);
        let sh = project_sh9(&shsrc);
        let spec_mips = prefilter_specular(&ibl);
        let horizon = horizon_mean(&ibl);
        Ok(EnvMap { bg, sh, spec_mips, horizon })
    }

    /// Build an `EnvMap` from an already-radiance equirect (no `SKY_SCALE`
    /// applied — the caller supplies absolute values), reusing the exact IBL
    /// chain used for HDRIs: SH9 diffuse projection, GGX specular prefilter, and
    /// horizon mean. This is the seam the procedural gradient sky
    /// (`illum::sky`) feeds so it adds zero new shading math (the minimal core §3.1).
    pub fn from_equirect(bg: Image32F) -> EnvMap {
        let ibl = resize_area(&bg, IBL_W, IBL_H);
        let shsrc = resize_area(&ibl, SH_W, SH_H);
        let sh = project_sh9(&shsrc);
        let spec_mips = prefilter_specular(&ibl);
        let horizon = horizon_mean(&ibl);
        EnvMap { bg, sh, spec_mips, horizon }
    }

    pub fn sample_bg(&self, dir: Vec3) -> Vec3 {
        let (u, v) = dir_to_uv(dir);
        self.bg.sample(u, v)
    }

    /// Diffuse irradiance E(n) from SH9 (already includes the cosine lobe).
    pub fn irradiance(&self, n: Vec3) -> Vec3 {
        // Band convolution constants A0=π, A1=2π/3, A2=π/4 times SH basis values.
        let (x, y, z) = (n.x, n.y, n.z);
        let basis = [
            0.282095,
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ];
        let a = [
            std::f32::consts::PI,
            2.0 * std::f32::consts::PI / 3.0,
            2.0 * std::f32::consts::PI / 3.0,
            2.0 * std::f32::consts::PI / 3.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
            std::f32::consts::PI / 4.0,
        ];
        let mut e = Vec3::ZERO;
        for i in 0..9 {
            let c = Vec3::new(self.sh[i][0], self.sh[i][1], self.sh[i][2]);
            e += c * (basis[i] * a[i]);
        }
        e.max(Vec3::ZERO)
    }

    /// Prefiltered specular radiance for reflection dir + roughness (trilinear).
    pub fn specular(&self, dir: Vec3, roughness: f32) -> Vec3 {
        let lod = roughness.clamp(0.0, 1.0) * (SPEC_MIPS - 1) as f32;
        let lo = lod.floor() as usize;
        let hi = (lo + 1).min(SPEC_MIPS - 1);
        let f = lod - lo as f32;
        let (u, v) = dir_to_uv(dir);
        self.spec_mips[lo].sample(u, v) * (1.0 - f) + self.spec_mips[hi].sample(u, v) * f
    }
}

fn load_bg_cached(hdr_path: &Path, cache_dir: &Path, slug: &str, bg_w: usize) -> Result<Image32F> {
    let bg_w = bg_w.max(64);
    let bg_h = (bg_w / 2).max(32);
    let cache_path = cache_dir.join(format!("{slug}.{bg_w}x{bg_h}.f32"));
    if cache_path.exists() {
        let mut f = std::fs::File::open(&cache_path)?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        let expect = bg_w * bg_h * 3 * 4;
        if bytes.len() == expect {
            let mut img = Image32F::new(bg_w, bg_h);
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                img.data[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            return Ok(img);
        }
        eprintln!("[hdri] cache {} has wrong size, re-decoding", cache_path.display());
    }

    eprintln!("[hdri] decoding {} (first run is slow; cached after)", hdr_path.display());
    let mut reader = image::ImageReader::open(hdr_path)
        .with_context(|| format!("opening HDRI {}", hdr_path.display()))?;
    reader.no_limits(); // 16k equirects exceed the crate's default decode budget
    let dyn_img = reader
        .decode()
        .with_context(|| format!("decoding HDRI {}", hdr_path.display()))?;
    let rgb = dyn_img.to_rgb32f();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    let src = Image32F { w: sw, h: sh, data: rgb.into_raw() };
    // resize_area returns a clone when bg_w == source width (native, no blur).
    let bg = resize_area(&src, bg_w, bg_h);
    eprintln!("[hdri] {slug}: native {sw}x{sh} -> background {bg_w}x{bg_h}");
    drop(src);

    std::fs::create_dir_all(cache_dir)?;
    let mut f = std::fs::File::create(&cache_path)?;
    let mut bytes = Vec::with_capacity(bg.data.len() * 4);
    for v in &bg.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;
    Ok(bg)
}

/// Area-average resize (handles arbitrary downsample ratios).
fn resize_area(src: &Image32F, dw: usize, dh: usize) -> Image32F {
    if src.w == dw && src.h == dh {
        return src.clone();
    }
    let mut acc = vec![0.0f64; dw * dh * 3];
    let mut cnt = vec![0.0f64; dw * dh];
    for sy in 0..src.h {
        let dy = (sy * dh / src.h).min(dh - 1);
        for sx in 0..src.w {
            let dx = (sx * dw / src.w).min(dw - 1);
            let si = (sy * src.w + sx) * 3;
            let di = (dy * dw + dx) * 3;
            acc[di] += src.data[si] as f64;
            acc[di + 1] += src.data[si + 1] as f64;
            acc[di + 2] += src.data[si + 2] as f64;
            cnt[dy * dw + dx] += 1.0;
        }
    }
    let mut out = Image32F::new(dw, dh);
    for i in 0..dw * dh {
        let c = cnt[i].max(1.0);
        out.data[i * 3] = (acc[i * 3] / c) as f32;
        out.data[i * 3 + 1] = (acc[i * 3 + 1] / c) as f32;
        out.data[i * 3 + 2] = (acc[i * 3 + 2] / c) as f32;
    }
    out
}

fn project_sh9(env: &Image32F) -> [[f32; 3]; 9] {
    let mut sh = [[0.0f32; 3]; 9];
    let dphi = std::f32::consts::TAU / env.w as f32;
    let dtheta = std::f32::consts::PI / env.h as f32;
    for y in 0..env.h {
        let v = (y as f32 + 0.5) / env.h as f32;
        let theta = v * std::f32::consts::PI;
        let domega = dphi * dtheta * theta.sin();
        for x in 0..env.w {
            let u = (x as f32 + 0.5) / env.w as f32;
            let d = uv_to_dir(u, v);
            let l = env.texel(x, y);
            let (dx, dy, dz) = (d.x, d.y, d.z);
            let basis = [
                0.282095,
                0.488603 * dy,
                0.488603 * dz,
                0.488603 * dx,
                1.092548 * dx * dy,
                1.092548 * dy * dz,
                0.315392 * (3.0 * dz * dz - 1.0),
                1.092548 * dx * dz,
                0.546274 * (dx * dx - dy * dy),
            ];
            for i in 0..9 {
                let w = basis[i] * domega;
                sh[i][0] += l.x * w;
                sh[i][1] += l.y * w;
                sh[i][2] += l.z * w;
            }
        }
    }
    sh
}

/// Split-sum specular prefilter: GGX importance sampling around each texel direction.
fn prefilter_specular(base: &Image32F) -> Vec<Image32F> {
    let mut mips = Vec::with_capacity(SPEC_MIPS);
    for mip in 0..SPEC_MIPS {
        let w = (IBL_W >> mip).max(4);
        let h = (IBL_H >> mip).max(2);
        let roughness = mip as f32 / (SPEC_MIPS - 1) as f32;
        let mut img = Image32F::new(w, h);
        if mip == 0 {
            img = resize_area(base, w, h);
        } else {
            let rows: Vec<Vec<f32>> = (0..h)
                .into_par_iter()
                .map(|y| {
                    let mut row = vec![0.0f32; w * 3];
                    let v = (y as f32 + 0.5) / h as f32;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / w as f32;
                        let n = uv_to_dir(u, v);
                        let c = prefilter_texel(base, n, roughness);
                        row[x * 3] = c.x;
                        row[x * 3 + 1] = c.y;
                        row[x * 3 + 2] = c.z;
                    }
                    row
                })
                .collect();
            for (y, row) in rows.into_iter().enumerate() {
                img.data[y * w * 3..(y + 1) * w * 3].copy_from_slice(&row);
            }
        }
        mips.push(img);
    }
    mips
}

fn prefilter_texel(env: &Image32F, n: Vec3, roughness: f32) -> Vec3 {
    // N = V = R approximation (standard split-sum prefilter).
    let up = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
    let tx = up.cross(n).normalize();
    let ty = n.cross(tx);
    let a = (roughness * roughness).max(1e-3);
    let mut sum = Vec3::ZERO;
    let mut wsum = 0.0f32;
    for i in 0..SPEC_SAMPLES {
        // Hammersley sequence.
        let e1 = (i as f32 + 0.5) / SPEC_SAMPLES as f32;
        let e2 = radical_inverse(i as u32);
        // GGX half-vector sampling.
        let phi = std::f32::consts::TAU * e1;
        let cos_theta = ((1.0 - e2) / (1.0 + (a * a - 1.0) * e2)).sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let h = tx * (sin_theta * phi.cos()) + ty * (sin_theta * phi.sin()) + n * cos_theta;
        let l = (h * (2.0 * n.dot(h)) - n).normalize();
        let nol = n.dot(l);
        if nol > 0.0 {
            let (u, v) = dir_to_uv(l);
            sum += env.sample(u, v) * nol;
            wsum += nol;
        }
    }
    if wsum > 0.0 {
        sum / wsum
    } else {
        let (u, v) = dir_to_uv(n);
        env.sample(u, v)
    }
}

fn radical_inverse(mut bits: u32) -> f32 {
    bits = (bits << 16) | (bits >> 16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    bits as f32 * 2.328_306_4e-10
}

fn horizon_mean(env: &Image32F) -> Vec3 {
    let y0 = env.h * 47 / 100;
    let y1 = env.h * 53 / 100;
    let mut sum = Vec3::ZERO;
    let mut n = 0.0f32;
    for y in y0..y1.max(y0 + 1) {
        for x in 0..env.w {
            sum += env.texel(x, y);
            n += 1.0;
        }
    }
    sum / n.max(1.0)
}
