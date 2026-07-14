//! HDRI illumination backend (D4/D13): wraps the legacy `crate::hdri::EnvMap`
//! (SH9 diffuse + GGX-prefiltered specular) behind the `Illumination` trait.
//!
//! This backend is RGB-only and `radiometric: false`: its `SKY_SCALE`
//! calibration and any lux-parameterized sun are confined here and must not leak
//! into other illumination sources (P0 §4.1). NIR scene illumination is
//! extrapolated from RGB (D4) until P1's spectral sky.
//! Completed by: the owned-world milestone (per-band radiometric HDRI)
#![allow(dead_code)]

use crate::hdri::EnvMap;
use glam::Vec3;

use super::Illumination;

/// The HDRI backend as an `Illumination` source. Construct from a loaded
/// `EnvMap` (`EnvMap::load(...)`, kept behind `--assets-root`; never in the
/// repo).
pub struct HdriIllumination {
    env: EnvMap,
}

impl HdriIllumination {
    pub fn new(env: EnvMap) -> Self {
        HdriIllumination { env }
    }

    pub fn env(&self) -> &EnvMap {
        &self.env
    }

    pub fn into_env(self) -> EnvMap {
        self.env
    }
}

impl Illumination for HdriIllumination {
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
        // HDRI backend is RGB-relative (SKY_SCALE calibration, D13).
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdri::{EnvMap, Image32F};

    /// Build a tiny uniform-radiance env via the shared IBL chain and confirm
    /// the adapter forwards the trait queries and reports non-radiometric.
    #[test]
    fn adapter_forwards_ibl_queries() {
        let mut img = Image32F::new(32, 16);
        for v in &mut img.data {
            *v = 0.5;
        }
        let env = EnvMap::from_equirect(img);
        let illum = HdriIllumination::new(env);
        assert!(!illum.radiometric());
        // Uniform white sky → positive, finite irradiance for any normal.
        let e = illum.irradiance(Vec3::Y);
        assert!(e.x > 0.0 && e.x.is_finite());
        let bg = illum.sample_bg(Vec3::Z);
        assert!((bg.x - 0.5).abs() < 1e-3);
    }
}
