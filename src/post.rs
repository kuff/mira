//! Display mapping: HDRP-style fixed exposure, bloom, color adjustments,
//! ACES tonemapping (Hill fit), vignette, film grain, sRGB encode.
//!
//! One display-referred sRGB domain end to end — Stage B applies all further
//! degradations downstream, so this stays a clean "well-exposed camera" look.

use crate::scene::{FrameScene, PostState};
use glam::{Mat3, Vec3};
use rayon::prelude::*;

/// Full chain: linear HDR radiance → display-referred sRGB u8 (RGB).
pub fn process(color: &mut [f32], w: usize, h: usize, scene: &FrameScene) -> Vec<u8> {
    // 1. Fixed exposure (HDRP: maxLuminance = 1.2 * 2^EV100).
    let exposure = 1.0 / (1.2 * scene.sky.exposure_ev.exp2());
    color.par_iter_mut().for_each(|v| *v *= exposure);

    // 2. Bloom (bright-pass at quarter res, separable gaussian, additive).
    if scene.post.bloom_intensity > 0.0 {
        apply_bloom(color, w, h, scene.post.bloom_intensity);
    }

    // 3. Color adjustments in linear (hue shift, saturation, contrast).
    let hue_mat = hue_rotation(scene.post.hue_shift_deg);
    let sat = 1.0 + scene.post.saturation_delta / 100.0;
    let contrast = 1.0 + scene.post.contrast_delta / 100.0;
    const CONTRAST_PIVOT: f32 = crate::consts::CONTRAST_PIVOT; // single-sourced (ACEScc midgray)

    let grain_i = scene.post.film_grain_intensity;
    let vignette_i = scene.post.vignette_intensity;
    let frame_seed = scene.iteration as u32;

    let mut out = vec![0u8; w * h * 3];
    out.par_chunks_mut(w * 3)
        .zip(color.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (orow, irow))| {
            for x in 0..w {
                let mut c = Vec3::new(irow[x * 3], irow[x * 3 + 1], irow[x * 3 + 2]);

                // Hue.
                c = hue_mat * c;
                // Saturation around luma.
                let luma = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                c = Vec3::splat(luma) + (c - Vec3::splat(luma)) * sat;
                // Contrast around pivot.
                c = (c - Vec3::splat(CONTRAST_PIVOT)) * contrast + Vec3::splat(CONTRAST_PIVOT);
                c = c.max(Vec3::ZERO);

                // ACES tonemap.
                c = aces_hill(c);

                // Vignette (corner distance normalized to 1).
                if vignette_i > 0.0 {
                    let dx = (x as f32 + 0.5) / w as f32 - 0.5;
                    let dy = (y as f32 + 0.5) / h as f32 - 0.5;
                    let r = (dx * dx * 4.0 + dy * dy * 4.0).sqrt() / std::f32::consts::SQRT_2;
                    let f = 1.0 - vignette_i * smoothstep(0.3, 1.0, r);
                    c *= f;
                }

                // Film grain (deterministic hash noise, luminance-weighted).
                if grain_i > 0.0 {
                    let n = hash_noise(x as u32, y as u32, frame_seed) * 2.0 - 1.0;
                    let lum = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                    c += Vec3::splat(n * grain_i * 0.12 * (1.0 - lum).max(0.0));
                }

                // sRGB encode.
                let px = &mut orow[x * 3..x * 3 + 3];
                px[0] = (lin_to_srgb(c.x) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                px[1] = (lin_to_srgb(c.y) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                px[2] = (lin_to_srgb(c.z) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    out
}

fn apply_bloom(color: &mut [f32], w: usize, h: usize, intensity: f32) {
    let qw = (w / 4).max(1);
    let qh = (h / 4).max(1);
    // Bright pass + downsample.
    let mut bright = vec![Vec3::ZERO; qw * qh];
    for qy in 0..qh {
        for qx in 0..qw {
            let mut acc = Vec3::ZERO;
            let mut cnt = 0.0f32;
            for sy in (qy * 4)..((qy * 4 + 4).min(h)) {
                for sx in (qx * 4)..((qx * 4 + 4).min(w)) {
                    let i = (sy * w + sx) * 3;
                    let c = Vec3::new(color[i], color[i + 1], color[i + 2]);
                    let lum = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                    if lum > 1.0 {
                        acc += c * ((lum - 1.0) / lum);
                    }
                    cnt += 1.0;
                }
            }
            bright[qy * qw + qx] = acc / cnt.max(1.0);
        }
    }
    // Two-pass gaussian blur (radius 6 at quarter res).
    let kernel: Vec<f32> = (-6i32..=6).map(|i| (-(i * i) as f32 / 18.0).exp()).collect();
    let ksum: f32 = kernel.iter().sum();
    let mut tmp = vec![Vec3::ZERO; qw * qh];
    for y in 0..qh {
        for x in 0..qw {
            let mut acc = Vec3::ZERO;
            for (k, kv) in kernel.iter().enumerate() {
                let sx = (x as i32 + k as i32 - 6).clamp(0, qw as i32 - 1) as usize;
                acc += bright[y * qw + sx] * *kv;
            }
            tmp[y * qw + x] = acc / ksum;
        }
    }
    for y in 0..qh {
        for x in 0..qw {
            let mut acc = Vec3::ZERO;
            for (k, kv) in kernel.iter().enumerate() {
                let sy = (y as i32 + k as i32 - 6).clamp(0, qh as i32 - 1) as usize;
                acc += tmp[sy * qw + x] * *kv;
            }
            bright[y * qw + x] = acc / ksum;
        }
    }
    // Upsample (bilinear) and add.
    color.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        let fy = (y as f32 + 0.5) / 4.0 - 0.5;
        let y0 = (fy.floor().max(0.0) as usize).min(qh - 1);
        let y1 = (y0 + 1).min(qh - 1);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        for x in 0..w {
            let fx = (x as f32 + 0.5) / 4.0 - 0.5;
            let x0 = (fx.floor().max(0.0) as usize).min(qw - 1);
            let x1 = (x0 + 1).min(qw - 1);
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let b = bright[y0 * qw + x0] * (1.0 - tx) * (1.0 - ty)
                + bright[y0 * qw + x1] * tx * (1.0 - ty)
                + bright[y1 * qw + x0] * (1.0 - tx) * ty
                + bright[y1 * qw + x1] * tx * ty;
            row[x * 3] += b.x * intensity;
            row[x * 3 + 1] += b.y * intensity;
            row[x * 3 + 2] += b.z * intensity;
        }
    });
}

/// Stephen Hill's ACES fit (sRGB-space input/output matrices + RRT/ODT curve).
fn aces_hill(c: Vec3) -> Vec3 {
    let input = Mat3::from_cols(
        Vec3::new(0.59719, 0.07600, 0.02840),
        Vec3::new(0.35458, 0.90834, 0.13383),
        Vec3::new(0.04823, 0.01566, 0.83777),
    );
    let output = Mat3::from_cols(
        Vec3::new(1.60475, -0.10208, -0.00327),
        Vec3::new(-0.53108, 1.10813, -0.07276),
        Vec3::new(-0.07367, -0.00605, 1.07602),
    );
    let v = input * c;
    let rrt = |x: f32| -> f32 {
        (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081)
    };
    let v = Vec3::new(rrt(v.x), rrt(v.y), rrt(v.z));
    (output * v).clamp(Vec3::ZERO, Vec3::ONE)
}

pub fn hue_rotation(deg: f32) -> Mat3 {
    // YIQ-space hue rotation.
    let a = deg * std::f32::consts::PI / 180.0;
    let (s, c) = a.sin_cos();
    let to_yiq = Mat3::from_cols(
        Vec3::new(0.299, 0.596, 0.211),
        Vec3::new(0.587, -0.274, -0.523),
        Vec3::new(0.114, -0.322, 0.312),
    );
    let from_yiq = Mat3::from_cols(
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.956, -0.272, -1.106),
        Vec3::new(0.621, -0.647, 1.703),
    );
    let rot = Mat3::from_cols(
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, c, s),
        Vec3::new(0.0, -s, c),
    );
    from_yiq * rot * to_yiq
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// PCG-style 2D hash → [0,1).
fn hash_noise(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x.wrapping_mul(374_761_393)
        ^ y.wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn lin_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Suppress unused-warning when scenarios omit PostProcessRandomizer.
pub fn _post_defaults() -> PostState {
    PostState {
        bloom_intensity: 0.0,
        vignette_intensity: 0.0,
        film_grain_intensity: 0.0,
        hue_shift_deg: 0.0,
        saturation_delta: 0.0,
        contrast_delta: 0.0,
    }
}
