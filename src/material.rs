//! Per-band materials and per-instance emission state (P0 §4.2).
//!
//! the minimal core scope (WS2 stub/seam): the *types* are present in full — a per-band
//! reflectance array, a band-independent BRDF shape, a static emission default,
//! and a per-INSTANCE per-TICK `InstanceEmission` block sized to `MAX_BANDS`
//! from day 1. They are inert: scene content is RGB-only, so `from_rgb`
//! zero-fills the NIR (and reserved IR) slots, and emission defaults to zero.
//! The material-class NIR multiplier table (D6) is present as a documented seam
//! but is not applied to content in the minimal core.
//!
//! Hard interface commitment to P4: the thermal phase uploads per-slot emission
//! radiance *every tick* under the object uniform budget, and must not require a
//! material-system refactor — hence `InstanceEmission` reserves `MAX_BANDS` f32
//! per instance now, and emission is per-instance state, not a baked constant.
//! Completed by: the spectral-core milestone §4.2 (mira-p0 WS2: measured NIR curves, applied table)
#![allow(dead_code)]

use crate::bands::MAX_BANDS;
use serde::{Deserialize, Serialize};

/// Opaque texture handle. `base_color_tex` modulates the RGB bands ONLY — NIR
/// has no per-material spatial texture (no NIR texture data exists for our
/// assets; the multiplier table is the honest granularity — P0 §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TexId(pub u32);

/// Metallic/roughness BRDF shape — band-independent (P0 §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MrParams {
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for MrParams {
    fn default() -> Self {
        MrParams { metallic: 0.0, roughness: 0.5 }
    }
}

/// A material with per-band diffuse reflectance and a static emission default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandMaterial {
    /// Per-band diffuse albedo scale. RGB bands carry content; NIR/IR slots are
    /// zero in the minimal core (populated from the material-class multiplier table by
    /// mira-p0 WS2).
    pub reflectance: [f32; MAX_BANDS],
    /// BRDF shape (band-independent).
    pub metallic_roughness: MrParams,
    /// Seeds the per-instance emission state; anything (thermal model, nav-light
    /// blink) may overwrite it each tick.
    pub emission_default: [f32; MAX_BANDS],
    /// RGB-only texture modulation (see `TexId`).
    pub base_color_tex: Option<TexId>,
    /// Reserved for future measured spectral reflectance curves (P0 §4.2); no
    /// content in the minimal core.
    #[serde(default)]
    pub spectrum: Option<Vec<f32>>,
}

impl BandMaterial {
    /// Build a material from linear RGB diffuse albedo, zero-filling NIR/IR
    /// (the minimal core is RGB-only content — the honest inert state).
    pub fn from_rgb(rgb: [f32; 3], mr: MrParams) -> Self {
        let mut reflectance = [0.0f32; MAX_BANDS];
        reflectance[0] = rgb[0];
        reflectance[1] = rgb[1];
        reflectance[2] = rgb[2];
        BandMaterial {
            reflectance,
            metallic_roughness: mr,
            emission_default: [0.0; MAX_BANDS],
            base_color_tex: None,
            spectrum: None,
        }
    }

    /// A statically emissive material (e.g. the P0 nav-light fixture that keeps
    /// the emission path exercised by test, not dead code — P0 §4.2). NIR/IR
    /// emission slots stay zero in the minimal core.
    pub fn emissive_rgb(rgb: [f32; 3], emission_rgb: [f32; 3]) -> Self {
        let mut m = Self::from_rgb(rgb, MrParams::default());
        m.emission_default[0] = emission_rgb[0];
        m.emission_default[1] = emission_rgb[1];
        m.emission_default[2] = emission_rgb[2];
        m
    }
}

/// Per-INSTANCE, per-TICK emission radiance state (P0 §4.2). P3 nav-light blink
/// patterns and P4's thermal model overwrite `radiance` every tick under the
/// uniform budget; `MAX_BANDS` f32 are reserved per instance from day 1.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstanceEmission {
    pub radiance: [f32; MAX_BANDS],
}

impl InstanceEmission {
    pub const ZERO: InstanceEmission = InstanceEmission { radiance: [0.0; MAX_BANDS] };

    /// Seed the instance state from a material's static default.
    pub fn from_default(mat: &BandMaterial) -> Self {
        InstanceEmission { radiance: mat.emission_default }
    }
}

impl Default for InstanceEmission {
    fn default() -> Self {
        InstanceEmission::ZERO
    }
}

/// Curated material-class NIR reflectance multipliers (D6). Seam only in
/// the minimal core — present and documented, but NOT applied to scene content (NIR is
/// zero-filled). mira-p0 WS2 applies these to populate `reflectance[3]` and
/// makes gate 6 (NIR non-degenerate) pass.
/// Completed by: the spectral-core milestone §4.2 (mira-p0 WS2)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialClass {
    PaintedMetal,
    Plastic,
    Fabric,
    Foliage,
    Skin,
}

impl MaterialClass {
    /// Approximate NIR-to-visible reflectance ratio (curated seam values; real
    /// measured curves replace these in mira-p0). Foliage's high NIR reflectance
    /// (the "red edge") is the load-bearing distinguisher for gate 6.
    pub fn nir_multiplier(self) -> f32 {
        match self {
            MaterialClass::PaintedMetal => 1.05,
            MaterialClass::Plastic => 1.10,
            MaterialClass::Fabric => 1.20,
            MaterialClass::Foliage => 3.50,
            MaterialClass::Skin => 1.60,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_rgb_zero_fills_nir_and_ir() {
        let m = BandMaterial::from_rgb([0.2, 0.4, 0.6], MrParams::default());
        assert_eq!(&m.reflectance[0..3], &[0.2, 0.4, 0.6]);
        // NIR (index 3) and the reserved IR slots are zero in the minimal core.
        assert!(m.reflectance[3..].iter().all(|&r| r == 0.0));
        assert_eq!(m.emission_default, [0.0; MAX_BANDS]);
        assert!(m.base_color_tex.is_none());
    }

    #[test]
    fn instance_emission_reserves_max_bands_and_zero_default() {
        assert_eq!(InstanceEmission::ZERO.radiance.len(), MAX_BANDS);
        assert_eq!(InstanceEmission::default(), InstanceEmission::ZERO);
        let m = BandMaterial::emissive_rgb([0.1, 0.1, 0.1], [10.0, 0.0, 0.0]);
        let e = InstanceEmission::from_default(&m);
        assert_eq!(e.radiance[0], 10.0);
        assert!(e.radiance[3..].iter().all(|&r| r == 0.0));
    }

    #[test]
    fn material_json_roundtrip_denies_unknown() {
        let m = BandMaterial::from_rgb([0.5, 0.5, 0.5], MrParams { metallic: 1.0, roughness: 0.2 });
        let js = serde_json::to_string(&m).unwrap();
        let back: BandMaterial = serde_json::from_str(&js).unwrap();
        assert_eq!(m, back);
        assert!(serde_json::from_str::<MrParams>(r#"{"metallic":0.0,"roughness":0.5,"x":1}"#).is_err());
    }

    #[test]
    fn nir_multiplier_table_is_a_documented_seam() {
        // Foliage's red-edge is the strongest distinguisher (gate 6, mira-p0).
        assert!(MaterialClass::Foliage.nir_multiplier() > MaterialClass::PaintedMetal.nir_multiplier());
    }
}
