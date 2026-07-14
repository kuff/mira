//! Procedural gradient sky — the license-clean, zero-external-asset
//! `Illumination` impl (the minimal core §3.1).
//!
//! It synthesizes a small equirect (zenith↔horizon radiance gradient + a
//! ground half + an analytic directional sun disc) and feeds the *existing* IBL
//! chain via [`crate::hdri::EnvMap::from_equirect`] — SH9 diffuse + GGX
//! prefiltered specular + horizon mean. Zero new shading math, zero assets: a
//! stranger can `cargo run -- render --config examples/smoke.json` with no
//! downloads.
//!
//! Units are RGB-relative radiance (non-radiometric): the values mimic a clear
//! daytime sky luminance profile but carry no per-band calibration, so
//! `radiometric()` is `false` and manifests are flagged accordingly. P1's ASTM
//! E-490 spectral sky replaces this behind the same trait and returns `true`.
//! Completed by: the owned-world milestone (spectral analytic sky)
#![allow(dead_code)]

use crate::hdri::{uv_to_dir, EnvMap, Image32F};
use glam::Vec3;

use super::Illumination;

/// Parameters for the procedural gradient sky. Build with [`SkyParams::build`].
#[derive(Clone, Debug)]
pub struct SkyParams {
    /// Radiance straight up.
    pub zenith: Vec3,
    /// Radiance at the horizon.
    pub horizon: Vec3,
    /// Radiance below the horizon (the ground hemisphere).
    pub ground: Vec3,
    /// Unit vector pointing toward the sun.
    pub sun_dir: Vec3,
    /// Sun disc radiance (added on top of the sky gradient within the disc).
    pub sun_radiance: Vec3,
    /// Angular radius of the sun disc [degrees]. Kept a touch larger than the
    /// real ~0.53° so the disc registers in the low-res prefilter (sample sky,
    /// not photoreal).
    pub sun_angular_radius_deg: f32,
    /// Synthesized equirect width (height = w/2). The IBL is derived from a
    /// downsample of this, so a modest width suffices.
    pub equirect_w: usize,
}

impl SkyParams {
    /// A clear-daytime preset: cool-blue zenith, brighter hazy horizon, a sun
    /// high in the +X/+Z quadrant.
    pub fn daylight() -> Self {
        SkyParams {
            zenith: Vec3::new(2000.0, 4200.0, 9000.0),
            horizon: Vec3::new(7000.0, 7800.0, 8600.0),
            ground: Vec3::new(1400.0, 1450.0, 1500.0),
            sun_dir: Vec3::new(0.3, 0.75, 0.4).normalize(),
            sun_radiance: Vec3::splat(160_000.0),
            sun_angular_radius_deg: 2.0,
            equirect_w: 256,
        }
    }

    /// Synthesize the equirect and build the `EnvMap` (SH9 + specular + horizon)
    /// through the shared IBL chain.
    pub fn build(self) -> GradientSky {
        let w = self.equirect_w.max(64);
        let h = (w / 2).max(32);
        let mut img = Image32F::new(w, h);
        let cos_sun = (self.sun_angular_radius_deg.to_radians()).cos();
        // Soft edge margin so the disc doesn't alias hard in the prefilter.
        let cos_sun_outer = ((self.sun_angular_radius_deg + 1.0).to_radians()).cos();
        let sun_dir = self.sun_dir.normalize_or_zero();

        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let dir = uv_to_dir(u, v);
                let mut c = self.gradient(dir);

                // Analytic directional sun disc with a smoothstep falloff.
                let cd = dir.dot(sun_dir);
                if cd > cos_sun_outer {
                    let t = ((cd - cos_sun_outer) / (cos_sun - cos_sun_outer).max(1e-6))
                        .clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    c += self.sun_radiance * s;
                }
                img.set_texel(x, y, c);
            }
        }

        GradientSky { env: EnvMap::from_equirect(img) }
    }

    /// Zenith↔horizon↔ground radiance for a direction (no sun).
    fn gradient(&self, dir: Vec3) -> Vec3 {
        let up = dir.y.clamp(-1.0, 1.0);
        if up >= 0.0 {
            // Bias the blend toward the horizon (sqrt) for a natural falloff.
            let t = up.sqrt();
            self.horizon.lerp(self.zenith, t)
        } else {
            self.ground
        }
    }
}

/// A procedural gradient sky as an `Illumination` source, backed by an `EnvMap`
/// built through the shared IBL chain.
pub struct GradientSky {
    env: EnvMap,
}

impl GradientSky {
    /// Convenience: the daylight preset's parameters (call `.build()`).
    pub fn daylight() -> SkyParams {
        SkyParams::daylight()
    }

    pub fn env(&self) -> &EnvMap {
        &self.env
    }
}

impl Illumination for GradientSky {
    fn sample_bg(&self, dir: Vec3) -> Vec3 {
        self.env.sample_bg(dir)
    }

    fn irradiance(&self, n: Vec3) -> Vec3 {
        self.env.irradiance(n)
    }

    fn specular(&self, dir: Vec3, roughness: f32) -> Vec3 {
        self.env.specular(dir, roughness)
    }

    fn horizon(&self) -> Vec3 {
        self.env.horizon
    }

    fn radiometric(&self) -> bool {
        // RGB-relative gradient (the minimal core §3.1); P1's spectral sky returns true.
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daylight_sky_builds_and_is_non_radiometric() {
        let sky = GradientSky::daylight().build();
        assert!(!sky.radiometric());
        let e = sky.irradiance(Vec3::Y);
        assert!(e.x > 0.0 && e.y > 0.0 && e.z > 0.0);
        assert!(e.x.is_finite() && e.y.is_finite() && e.z.is_finite());
    }

    #[test]
    fn zenith_is_bluer_than_it_is_red() {
        let sky = GradientSky::daylight().build();
        let up = sky.sample_bg(Vec3::Y);
        assert!(up.z > up.x, "zenith should be blue-dominant: {up:?}");
    }

    #[test]
    fn sun_direction_is_much_brighter_than_anti_sun() {
        let params = SkyParams::daylight();
        let sun = params.sun_dir;
        let sky = params.build();
        let toward = sky.sample_bg(sun);
        let away = sky.sample_bg(-sun);
        let l = |c: Vec3| c.x + c.y + c.z;
        assert!(l(toward) > 5.0 * l(away), "sun {toward:?} vs anti {away:?}");
    }

    #[test]
    fn ground_hemisphere_is_dimmer_than_zenith() {
        let sky = GradientSky::daylight().build();
        let down = sky.sample_bg(Vec3::NEG_Y);
        let up = sky.sample_bg(Vec3::Y);
        let l = |c: Vec3| c.x + c.y + c.z;
        assert!(l(down) < l(up));
    }
}
