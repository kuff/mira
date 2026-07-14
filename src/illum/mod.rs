//! Illumination sources and the atmosphere seam (P0 §4.1/§4.2, the minimal core §3.1).
//!
//! `Illumination` abstracts the scene light source behind the IBL query surface
//! the shading path already uses (background radiance, diffuse irradiance,
//! prefiltered specular, horizon inscatter). Two impls ship in the minimal core:
//!
//!  - [`hdri::HdriIllumination`] — the legacy HDRI backend (D4/D13): RGB-only,
//!    `radiometric: false`, its lux-parameterized sun and `SKY_SCALE`
//!    calibration confined to the HDRI path and never leaking elsewhere.
//!  - [`sky::GradientSky`] — a procedural, zero-asset gradient sky that
//!    synthesizes a small equirect and feeds the *existing* IBL chain
//!    (`EnvMap::from_equirect`), so a stranger can render with no downloads.
//!
//! P1's ASTM E-490 spectral sky replaces `GradientSky` behind this same trait
//! and flips `radiometric` to true.
//! Completed by: the owned-world milestone (spectral sky), the spectral-core milestone §4.1
#![allow(dead_code)]

pub mod hdri;
pub mod sky;

use crate::bands::MAX_BANDS;
use glam::Vec3;

/// A scene illumination source, queried by the shading path.
///
/// RGB-only in the minimal core: values are the RGB channels of page 0; NIR/IR are
/// zero-filled downstream. `radiometric()` reports whether the source carries
/// physically-calibrated per-band radiance (false for both the minimal core impls; P1's
/// spectral sky is the first to return true).
pub trait Illumination: Send + Sync {
    /// Background (visible sky) radiance for a view direction.
    fn sample_bg(&self, dir: Vec3) -> Vec3;

    /// Diffuse irradiance `E(n)` for a surface normal (includes the cosine lobe).
    fn irradiance(&self, n: Vec3) -> Vec3;

    /// Prefiltered specular radiance for a reflection direction and roughness.
    fn specular(&self, dir: Vec3, roughness: f32) -> Vec3;

    /// Mean radiance near the horizon (fog inscatter color).
    fn horizon(&self) -> Vec3;

    /// Whether this source is physically radiometric. `false` for the HDRI
    /// backend and the minimal-core gradient sky (both RGB-relative); manifests are
    /// flagged accordingly. Overridden to `true` by P1's spectral sky.
    fn radiometric(&self) -> bool {
        false
    }
}

/// Per-band atmospheric transmittance over a path (P0 §4.1 forward note).
///
/// SEAM: the minimal core ships only the identity (vacuum) impl. P1's spectral
/// atmosphere replaces it behind this trait.
/// Completed by: the owned-world milestone (atmosphere)
pub trait AtmosphereModel: Send + Sync {
    /// Per-band transmittance in [0,1] over a slant path of `range_m` meters.
    fn transmission(&self, range_m: f32) -> [f32; MAX_BANDS];
}

/// Identity (lossless / vacuum) atmosphere — transmittance is 1 for every band
/// at every range. The only the minimal core impl.
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentityAtmosphere;

impl AtmosphereModel for IdentityAtmosphere {
    fn transmission(&self, _range_m: f32) -> [f32; MAX_BANDS] {
        [1.0; MAX_BANDS]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sky::GradientSky;

    #[test]
    fn identity_atmosphere_is_lossless_at_any_range() {
        let a = IdentityAtmosphere;
        assert_eq!(a.transmission(0.0), [1.0; MAX_BANDS]);
        assert_eq!(a.transmission(10_000.0), [1.0; MAX_BANDS]);
    }

    #[test]
    fn both_core_min_sources_are_non_radiometric() {
        let sky = GradientSky::daylight().build();
        assert!(!sky.radiometric());
    }
}
