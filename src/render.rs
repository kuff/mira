//! The renderer: a software rasterizer with PBR metallic-roughness shading,
//! HDRI image-based lighting, an analytic directional sun, and exponential haze.
//!
//! The drone is rasterized into a supersampled tile covering its screen bbox
//! (SS×SS samples per pixel), box-downsampled to premultiplied color +
//! coverage, softened by a small gaussian camera PSF, and composited over the
//! analytically-smooth HDRI background. The instance mask is thresholded from
//! the *pre-PSF* coverage so it stays a hard mask aligned with Perception's
//! convention. Output is linear HDR radiance; `post.rs` handles exposure,
//! tonemapping and display-referred effects.

use crate::assets::{DroneMesh, RotorXform};
use crate::hdri::EnvMap;
use crate::mathx::{basis, DEG2RAD};
use crate::scene::{FrameScene, FAR_PLANE};
use glam::{Mat3, Vec2, Vec3, Vec4};
use rayon::prelude::*;

pub struct FrameBuffers {
    /// Linear HDR radiance, rgb interleaved.
    pub color: Vec<f32>,
    /// 0 = background, otherwise instance id.
    pub instance: Vec<u32>,
}

/// Linear supersampling factor for the drone tile (SS² samples per pixel).
const SS: usize = 4;
/// Single-sourced from [`crate::consts`] (no hand-synced duplicates): tile
/// padding and the fixed reconstruction filter — the renderer's sampling
/// low-pass, NOT a lens model (the lens lives in `sensor::Optics.psf`).
const TILE_PAD: i64 = crate::consts::TILE_PAD as i64;
const RECON_SIGMA: f32 = crate::consts::RECON_FILTER_SIGMA;
const RECON_RADIUS: i64 = crate::consts::RECON_FILTER_RADIUS as i64;

struct Vert {
    clip_xy: Vec2, // full-res pixel coords
    inv_z: f32,
    world_pos: Vec3,
    normal: Vec3,
    uv: Vec2,
}

pub fn render(
    scene: &FrameScene,
    mesh: &DroneMesh,
    env: &EnvMap,
    rotors: &[RotorXform],
    w: usize,
    h: usize,
) -> FrameBuffers {
    let (right, up, forward) = basis(scene.camera.rotation);
    let cam_pos = scene.camera.position;
    let vfov = scene.camera.vfov_deg * DEG2RAD;
    let m11 = 1.0 / (vfov * 0.5).tan();
    let m00 = m11 / scene.camera.aspect;

    // --- Background: sample the HDRI along each pixel ray (parallel rows). ---
    let mut color = vec![0.0f32; w * h * 3];
    color
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let ndc_y = 1.0 - 2.0 * (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let ndc_x = 2.0 * (x as f32 + 0.5) / w as f32 - 1.0;
                let dir =
                    (right * (ndc_x / m00) + up * (ndc_y / m11) + forward).normalize();
                let c = env.sample_bg(dir);
                row[x * 3] = c.x;
                row[x * 3 + 1] = c.y;
                row[x * 3 + 2] = c.z;
            }
        });
    let mut instance = vec![0u32; w * h];

    // --- Transform drone vertices to world, then full-res pixel space. ---
    let model_rot = scene.drone.rotation;
    let model_pos = scene.drone.position;
    let rot3 = Mat3::from_quat(model_rot);
    let verts: Vec<Vert> = (0..mesh.positions.len())
        .map(|i| {
            // Spin the rotor blades about their hub (same host-computed matrix the
            // GPU path uses) before the body transform, so props animate per frame.
            let (p, n) = spin_vertex(rotors, mesh.rotor_id.get(i).copied().unwrap_or(0), mesh.positions[i], mesh.normals[i]);
            let uv = &mesh.uvs[i];
            let wp = rot3 * p + model_pos;
            let rel = wp - cam_pos;
            let cz = rel.dot(forward);
            let cx = rel.dot(right);
            let cy = rel.dot(up);
            let (px, py) = if cz > 1e-6 {
                let ndc_x = m00 * cx / cz;
                let ndc_y = m11 * cy / cz;
                ((ndc_x + 1.0) * 0.5 * w as f32, (1.0 - ndc_y) * 0.5 * h as f32)
            } else {
                (f32::NAN, f32::NAN)
            };
            Vert {
                clip_xy: Vec2::new(px, py),
                inv_z: if cz > 1e-6 { 1.0 / cz } else { 0.0 },
                world_pos: wp,
                normal: (rot3 * n).normalize_or_zero(),
                uv: *uv,
            }
        })
        .collect();

    // --- Drone tile bounds (full-res pixels, padded, clamped to frame). ---
    let (mut bb_min_x, mut bb_min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut bb_max_x, mut bb_max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for v in &verts {
        if v.inv_z > 0.0 {
            bb_min_x = bb_min_x.min(v.clip_xy.x);
            bb_min_y = bb_min_y.min(v.clip_xy.y);
            bb_max_x = bb_max_x.max(v.clip_xy.x);
            bb_max_y = bb_max_y.max(v.clip_xy.y);
        }
    }
    if !bb_min_x.is_finite() {
        return FrameBuffers { color, instance }; // drone fully behind camera
    }
    let tile_x0 = (bb_min_x.floor() as i64 - TILE_PAD).max(0);
    let tile_y0 = (bb_min_y.floor() as i64 - TILE_PAD).max(0);
    let tile_x1 = (bb_max_x.ceil() as i64 + TILE_PAD).min(w as i64 - 1);
    let tile_y1 = (bb_max_y.ceil() as i64 + TILE_PAD).min(h as i64 - 1);
    if tile_x0 > tile_x1 || tile_y0 > tile_y1 {
        return FrameBuffers { color, instance }; // drone fully off-screen
    }
    let tw = (tile_x1 - tile_x0 + 1) as usize; // full-res tile size
    let th = (tile_y1 - tile_y0 + 1) as usize;
    let (sw, sh) = (tw * SS, th * SS); // supersampled tile size

    // --- Rasterize into the supersampled tile. ---
    let mut tile_rgb = vec![Vec3::ZERO; sw * sh];
    let mut tile_cov = vec![false; sw * sh];
    let mut tile_depth = vec![f32::INFINITY; sw * sh];
    let sun_l = -scene.sky.sun_forward; // toward the sun
    let sun_color = kelvin_to_rgb(scene.sky.sun_color_temperature_k) * scene.sky.sun_intensity_lux;
    let fog_mfp = scene.haze.mean_free_path_m;
    let fog_color = env.horizon;
    let to_tile =
        |p: Vec2| -> Vec2 { (p - Vec2::new(tile_x0 as f32, tile_y0 as f32)) * SS as f32 };

    for (tri_idx, tri) in mesh.indices.iter().enumerate() {
        let v0 = &verts[tri[0] as usize];
        let v1 = &verts[tri[1] as usize];
        let v2 = &verts[tri[2] as usize];
        if v0.inv_z <= 0.0 || v1.inv_z <= 0.0 || v2.inv_z <= 0.0 {
            continue; // behind near plane — drone never straddles it at sane ranges
        }
        if 1.0 / v0.inv_z > FAR_PLANE && 1.0 / v1.inv_z > FAR_PLANE && 1.0 / v2.inv_z > FAR_PLANE {
            continue;
        }
        let (a, b, c) = (to_tile(v0.clip_xy), to_tile(v1.clip_xy), to_tile(v2.clip_xy));
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        // Rasterize double-sided regardless of material: the z-buffer resolves
        // correctness and this sidesteps winding-sign pitfalls from the RH→LH
        // conversion. (Normals are flipped toward the viewer at shading time.)
        let (area, flip) = if area < 0.0 { (-area, true) } else { (area, false) };
        if area <= 1e-8 {
            continue;
        }
        let (b, c, v1r, v2r) = if flip { (c, b, v2, v1) } else { (b, c, v1, v2) };

        // Per-triangle texture LOD: pixel footprint in UV units. Screen area is
        // in supersamples; convert to full-res pixels (÷SS²) so mips engage at
        // the right distance regardless of supersampling.
        let uv_area = ((v1r.uv - v0.uv).x * (v2r.uv - v0.uv).y
            - (v1r.uv - v0.uv).y * (v2r.uv - v0.uv).x)
            .abs();
        let screen_area_px = area / (SS * SS) as f32;
        let footprint_uv = if screen_area_px > 1e-8 {
            (uv_area / screen_area_px).sqrt()
        } else {
            1.0
        };

        let mat = &mesh.materials[mesh.tri_material[tri_idx] as usize];
        let min_x = a.x.min(b.x).min(c.x).floor().max(0.0) as usize;
        let max_x = (a.x.max(b.x).max(c.x).ceil() as i64).clamp(0, sw as i64 - 1) as usize;
        let min_y = a.y.min(b.y).min(c.y).floor().max(0.0) as usize;
        let max_y = (a.y.max(b.y).max(c.y).ceil() as i64).clamp(0, sh as i64 - 1) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        let inv_area = 1.0 / area;
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let pxy = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                let w0 = ((b.x - pxy.x) * (c.y - pxy.y) - (b.y - pxy.y) * (c.x - pxy.x)) * inv_area;
                let w1 = ((c.x - pxy.x) * (a.y - pxy.y) - (c.y - pxy.y) * (a.x - pxy.x)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                // Perspective-correct interpolation.
                let iz = w0 * v0.inv_z + w1 * v1r.inv_z + w2 * v2r.inv_z;
                let z = 1.0 / iz;
                let di = py * sw + px;
                if z >= tile_depth[di] {
                    continue;
                }
                tile_depth[di] = z;
                tile_cov[di] = true;

                let persp = |f0: f32, f1: f32, f2: f32| -> f32 {
                    (w0 * f0 * v0.inv_z + w1 * f1 * v1r.inv_z + w2 * f2 * v2r.inv_z) * z
                };
                let wp = Vec3::new(
                    persp(v0.world_pos.x, v1r.world_pos.x, v2r.world_pos.x),
                    persp(v0.world_pos.y, v1r.world_pos.y, v2r.world_pos.y),
                    persp(v0.world_pos.z, v1r.world_pos.z, v2r.world_pos.z),
                );
                let mut n = Vec3::new(
                    persp(v0.normal.x, v1r.normal.x, v2r.normal.x),
                    persp(v0.normal.y, v1r.normal.y, v2r.normal.y),
                    persp(v0.normal.z, v1r.normal.z, v2r.normal.z),
                )
                .normalize_or_zero();
                let uv = Vec2::new(
                    persp(v0.uv.x, v1r.uv.x, v2r.uv.x),
                    persp(v0.uv.y, v1r.uv.y, v2r.uv.y),
                );

                let view = (cam_pos - wp).normalize();
                if n.dot(view) < 0.0 {
                    n = -n; // double-sided / interpolation guard
                }

                // Material inputs (trilinear mipmapped).
                let mut base = mat.base_color_factor;
                if let Some(t) = mat.base_color_tex {
                    base *= mesh.textures[t].sample_lod(uv, footprint_uv);
                }
                let albedo = Vec3::new(base.x, base.y, base.z) * scene.drone.albedo_tint;
                let (mut metallic, mut roughness) = (mat.metallic_factor, mat.roughness_factor);
                if let Some(t) = mat.metallic_roughness_tex {
                    let mr = mesh.textures[t].sample_lod(uv, footprint_uv);
                    roughness *= mr.y;
                    metallic *= mr.z;
                }
                if let Some(m) = scene.drone.metallic_override {
                    metallic = m;
                }
                if let Some(r) = scene.drone.roughness_override {
                    roughness = r;
                }
                roughness = roughness.clamp(0.045, 1.0);

                let mut radiance = shade(
                    env, albedo, metallic, roughness, n, view, sun_l, sun_color,
                );
                radiance += mat.emissive_factor * 100.0; // emissive nits guess; rarely present

                // Exponential haze toward the horizon color.
                if fog_mfp.is_finite() {
                    let t = (-z / fog_mfp).exp();
                    radiance = radiance * t + fog_color * (1.0 - t);
                }

                tile_rgb[di] = radiance;
            }
        }
    }

    // --- Resolve: box-downsample to premultiplied color + coverage. ---
    let inv_ss2 = 1.0 / (SS * SS) as f32;
    let mut drone_premul = vec![Vec3::ZERO; tw * th];
    let mut alpha = vec![0.0f32; tw * th];
    for ty in 0..th {
        for tx in 0..tw {
            let mut acc = Vec3::ZERO;
            let mut cov = 0usize;
            for sy in (ty * SS)..(ty * SS + SS) {
                for sx in (tx * SS)..(tx * SS + SS) {
                    let i = sy * sw + sx;
                    if tile_cov[i] {
                        acc += tile_rgb[i];
                        cov += 1;
                    }
                }
            }
            drone_premul[ty * tw + tx] = acc * inv_ss2;
            alpha[ty * tw + tx] = cov as f32 * inv_ss2;
        }
    }

    // --- Hard instance mask from PRE-PSF coverage (Perception-style). ---
    for ty in 0..th {
        for tx in 0..tw {
            if alpha[ty * tw + tx] >= 0.5 {
                let fx = tile_x0 as usize + tx;
                let fy = tile_y0 as usize + ty;
                instance[fy * w + fx] = crate::consts::OBJECT_INSTANCE_ID_BASE;
            }
        }
    }

    // --- Camera PSF: small gaussian on premultiplied color + coverage. ---
    let kernel: Vec<f32> = (-RECON_RADIUS..=RECON_RADIUS)
        .map(|i| (-(i * i) as f32 / (2.0 * RECON_SIGMA * RECON_SIGMA)).exp())
        .collect();
    let ksum: f32 = kernel.iter().sum();
    let blur = |src_rgb: &[Vec3], src_a: &[f32], horizontal: bool| -> (Vec<Vec3>, Vec<f32>) {
        let mut out_rgb = vec![Vec3::ZERO; tw * th];
        let mut out_a = vec![0.0f32; tw * th];
        for y in 0..th {
            for x in 0..tw {
                let mut crgb = Vec3::ZERO;
                let mut ca = 0.0f32;
                for (k, kv) in kernel.iter().enumerate() {
                    let o = k as i64 - RECON_RADIUS;
                    let (sx, sy) = if horizontal {
                        ((x as i64 + o).clamp(0, tw as i64 - 1) as usize, y)
                    } else {
                        (x, (y as i64 + o).clamp(0, th as i64 - 1) as usize)
                    };
                    crgb += src_rgb[sy * tw + sx] * *kv;
                    ca += src_a[sy * tw + sx] * *kv;
                }
                out_rgb[y * tw + x] = crgb / ksum;
                out_a[y * tw + x] = ca / ksum;
            }
        }
        (out_rgb, out_a)
    };
    let (tmp_rgb, tmp_a) = blur(&drone_premul, &alpha, true);
    let (drone_premul, alpha) = blur(&tmp_rgb, &tmp_a, false);

    // --- Composite the drone layer over the background. ---
    for ty in 0..th {
        for tx in 0..tw {
            let a = alpha[ty * tw + tx];
            if a <= 0.0 {
                continue;
            }
            let fx = tile_x0 as usize + tx;
            let fy = tile_y0 as usize + ty;
            let ci = (fy * w + fx) * 3;
            let d = drone_premul[ty * tw + tx];
            color[ci] = d.x + color[ci] * (1.0 - a);
            color[ci + 1] = d.y + color[ci + 1] * (1.0 - a);
            color[ci + 2] = d.z + color[ci + 2] * (1.0 - a);
        }
    }

    FrameBuffers { color, instance }
}

/// Rotate a rotor vertex (position + normal) about its hub. Written in the same
/// column-accumulation order as the WGSL `vtx_transform` so the CPU and GPU
/// rasterizers produce bit-identical spun geometry (the mask/bbox oracle relies
/// on it). `rid` is 1-based; 0 (or out of range) leaves the vertex untouched.
#[inline]
fn spin_vertex(rotors: &[RotorXform], rid: u32, p: Vec3, n: Vec3) -> (Vec3, Vec3) {
    if rid == 0 || rid as usize > rotors.len() {
        return (p, n);
    }
    let r = &rotors[rid as usize - 1];
    let q = p - r.hub;
    let p2 = r.hub + r.col0 * q.x + r.col1 * q.y + r.col2 * q.z;
    let n2 = r.col0 * n.x + r.col1 * n.y + r.col2 * n.z;
    (p2, n2)
}

#[allow(clippy::too_many_arguments)]
fn shade(
    env: &EnvMap,
    albedo: Vec3,
    metallic: f32,
    roughness: f32,
    n: Vec3,
    v: Vec3,
    sun_l: Vec3,
    sun_color: Vec3,
) -> Vec3 {
    let diffuse_color = albedo * (1.0 - metallic);
    let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
    let nov = n.dot(v).max(1e-4);

    // IBL diffuse.
    let mut out = diffuse_color / std::f32::consts::PI * env.irradiance(n);

    // IBL specular (split-sum with analytic env BRDF).
    let r = (n * (2.0 * nov) - v).normalize();
    let prefiltered = env.specular(r, roughness);
    let ab = env_brdf_approx(nov, roughness);
    // Multi-scatter energy compensation (Fdez-Agüera): add back the energy a
    // single GGX bounce loses, so rough/metallic surfaces reflect the environment
    // at full strength. Must stay byte-identical to drone.wgsl::shade_pbr.
    let ess = ab.x + ab.y;
    let energy = Vec3::ONE + f0 * (1.0 / ess.max(1e-3) - 1.0);
    out += prefiltered * (f0 * ab.x + Vec3::splat(ab.y)) * energy;

    // Directional sun (no shadowing — airborne target).
    let nol = n.dot(sun_l);
    if nol > 0.0 {
        let h = (v + sun_l).normalize();
        let noh = n.dot(h).max(0.0);
        let voh = v.dot(h).max(1e-4);
        let a = roughness * roughness;
        let a2 = a * a;
        let denom = noh * noh * (a2 - 1.0) + 1.0;
        let d = a2 / (std::f32::consts::PI * denom * denom).max(1e-8);
        let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
        let g = (nov / (nov * (1.0 - k) + k)) * (nol / (nol * (1.0 - k) + k));
        let f = f0 + (Vec3::ONE - f0) * (1.0 - voh).powi(5);
        let spec = f * (d * g / (4.0 * nov * nol).max(1e-6));
        // Treat lux as the radiometric irradiance proxy (HDRP physical units).
        let e = sun_color / std::f32::consts::PI;
        out += (diffuse_color / std::f32::consts::PI + spec) * e * nol;
    }
    out
}

/// Lazarov's analytic environment BRDF approximation.
fn env_brdf_approx(nov: f32, roughness: f32) -> Vec2 {
    let c0 = Vec4::new(-1.0, -0.0275, -0.572, 0.022);
    let c1 = Vec4::new(1.0, 0.0425, 1.04, -0.04);
    let r = c0 * roughness + c1;
    let a004 = (r.x * r.x).min((-9.28 * nov).exp2()) * r.x + r.y;
    Vec2::new(-1.04 * a004 + r.z, 1.04 * a004 + r.w)
}

/// Tanner Helland-style color temperature → linear RGB (normalized to max 1).
pub fn kelvin_to_rgb(kelvin: f32) -> Vec3 {
    let t = (kelvin / 100.0).clamp(10.0, 400.0);
    let r = if t <= 66.0 {
        255.0
    } else {
        329.698_727_446 * (t - 60.0).powf(-0.133_204_759_2)
    };
    let g = if t <= 66.0 {
        99.470_802_586_1 * t.ln() - 161.119_568_166_1
    } else {
        288.122_169_528_3 * (t - 60.0).powf(-0.075_514_849_2)
    };
    let b = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.517_731_223_1 * (t - 10.0).ln() - 305.044_792_730_7
    };
    let srgb = Vec3::new(
        (r / 255.0).clamp(0.0, 1.0),
        (g / 255.0).clamp(0.0, 1.0),
        (b / 255.0).clamp(0.0, 1.0),
    );
    // sRGB → linear, normalize so white stays white.
    let lin = Vec3::new(srgb_to_lin(srgb.x), srgb_to_lin(srgb.y), srgb_to_lin(srgb.z));
    lin / lin.max_element().max(1e-4)
}

fn srgb_to_lin(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
