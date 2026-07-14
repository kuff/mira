//! Radiometric bands and the runtime-configured, GPU-page-packed `BandSet`
//! (P0 §4.1). Bands are runtime *data*, not statics: a launch config is
//! `[R, G, B, NIR]` — exactly one `Rgba16Float` page (D5). Thermal IR (P4) is a
//! second page; because the render loop, readbacks, and sensor chain all iterate
//! pages, adding a page is config, not code.
//!
//! the minimal core scope (WS2 stub/seam): the *types* are present in full and the
//! launch RGBA+NIR set is real, but scene content is RGB-only — the NIR band is
//! zero-filled at the buffer/readback/writer boundary and manifests are flagged
//! `radiometric: false`. In-shading multi-band radiance and the NIR reflectance
//! table are DEFERRED.
//! Completed by: the spectral-core milestone §4.1/§4.4 (mira-p0 WS2+WS4)
#![allow(dead_code)]

use serde::{Deserialize, Serialize};

/// RGB+NIR page + a reserved 4-slot IR page. The per-instance emission and
/// per-material reflectance arrays are sized to this so a second page never
/// forces a struct-layout refactor.
pub const MAX_BANDS: usize = 8;

/// Bands are packed into GPU "pages" of at most 4 channels (one `Rgba16Float`).
pub const BANDS_PER_PAGE: usize = 4;

/// A radiometric band: half-power wavelength bounds plus a response curve.
///
/// `response` is owned and sampled at `step_nm` (VIS/NIR presets use 10 nm; a
/// future LWIR band would use ~100 nm — a fixed global 10 nm grid would waste
/// ~600 samples per thermal band), normalized so `∫ response dλ = 1`. The
/// response is consumed *exactly once*, at illumination/shading time, to project
/// source spectra → band radiance `L_b`; the sensor formula must not integrate
/// it again (the classic double-counting bug — P0 §4.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub name: String,
    pub lo_nm: f32,
    pub hi_nm: f32,
    pub step_nm: f32,
    /// Normalized so the trapezoidal integral over [lo_nm, hi_nm] is 1.
    pub response: Vec<f32>,
}

impl Band {
    /// Build a band from a raw (un-normalized) response sampled at `step_nm`
    /// across `[lo_nm, hi_nm]`, normalizing so `∫ response dλ = 1`.
    pub fn new(name: impl Into<String>, lo_nm: f32, hi_nm: f32, step_nm: f32, response: Vec<f32>) -> Self {
        let mut b = Band { name: name.into(), lo_nm, hi_nm, step_nm, response };
        b.normalize();
        b
    }

    /// A flat (box) band: uniform response across `[lo_nm, hi_nm]`, normalized.
    /// The honest minimum for a seam — real curves arrive with measured spectra.
    pub fn boxcar(name: impl Into<String>, lo_nm: f32, hi_nm: f32, step_nm: f32) -> Self {
        let n = Self::sample_count(lo_nm, hi_nm, step_nm);
        Band::new(name, lo_nm, hi_nm, step_nm, vec![1.0; n])
    }

    fn sample_count(lo_nm: f32, hi_nm: f32, step_nm: f32) -> usize {
        debug_assert!(step_nm > 0.0 && hi_nm > lo_nm);
        (((hi_nm - lo_nm) / step_nm).round() as usize) + 1
    }

    /// Trapezoidal integral of the (current) response over wavelength [nm].
    fn integral(&self) -> f32 {
        if self.response.len() < 2 {
            return self.response.iter().copied().sum::<f32>() * self.step_nm;
        }
        let mut acc = 0.0f32;
        for w in self.response.windows(2) {
            acc += 0.5 * (w[0] + w[1]) * self.step_nm;
        }
        acc
    }

    /// Scale the response so its wavelength integral is 1.
    fn normalize(&mut self) {
        let area = self.integral();
        if area > 0.0 {
            let inv = 1.0 / area;
            for r in &mut self.response {
                *r *= inv;
            }
        }
    }

    /// Response-weighted mean wavelength `λ_eff` [nm] — the effective wavelength
    /// the sensor conversion uses for `λ_eff / hc` (P0 §4.3).
    pub fn lambda_eff_nm(&self) -> f32 {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (i, &r) in self.response.iter().enumerate() {
            let lambda = self.lo_nm + i as f32 * self.step_nm;
            num += lambda * r;
            den += r;
        }
        if den > 0.0 {
            num / den
        } else {
            0.5 * (self.lo_nm + self.hi_nm)
        }
    }
}

/// Runtime-configured ordered band list, packed into GPU pages of ≤4 channels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, transparent)]
pub struct BandSet {
    bands: Vec<Band>,
}

impl BandSet {
    /// Construct a band set, rejecting more than `MAX_BANDS` bands (the uniform
    /// budget and reserved page layout). Fails loudly rather than truncating.
    pub fn new(bands: Vec<Band>) -> Result<Self, BandSetError> {
        if bands.is_empty() {
            return Err(BandSetError::Empty);
        }
        if bands.len() > MAX_BANDS {
            return Err(BandSetError::TooMany { got: bands.len(), max: MAX_BANDS });
        }
        Ok(BandSet { bands })
    }

    /// The launch band set: `[R, G, B, NIR]` — exactly one `Rgba16Float` page.
    /// VIS/NIR use 10 nm boxcar responses (the seam's honest minimum). The RGB
    /// bands carry scene content; NIR is plumbed but zero-filled in the minimal core.
    pub fn launch_rgba_nir() -> Self {
        let step = 10.0;
        BandSet {
            bands: vec![
                Band::boxcar("R", 600.0, 700.0, step),
                Band::boxcar("G", 500.0, 600.0, step),
                Band::boxcar("B", 400.0, 500.0, step),
                Band::boxcar("NIR", 750.0, 900.0, step),
            ],
        }
    }

    pub fn bands(&self) -> &[Band] {
        &self.bands
    }

    pub fn len(&self) -> usize {
        self.bands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bands.is_empty()
    }

    /// Number of GPU pages (`ceil(len / 4)`).
    pub fn page_count(&self) -> usize {
        self.bands.len().div_ceil(BANDS_PER_PAGE)
    }

    /// Iterate the bands as GPU pages — contiguous chunks of ≤4 bands, one per
    /// `Rgba16Float` target. Render targets, readbacks, and the sensor chain all
    /// iterate this, so a new page is config, not code.
    pub fn pages(&self) -> impl Iterator<Item = &[Band]> {
        self.bands.chunks(BANDS_PER_PAGE)
    }
}

/// Structured, loud errors for band-set construction (never silently truncate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BandSetError {
    Empty,
    TooMany { got: usize, max: usize },
}

impl std::fmt::Display for BandSetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BandSetError::Empty => write!(f, "BandSet must contain at least one band"),
            BandSetError::TooMany { got, max } => {
                write!(f, "BandSet has {got} bands but MAX_BANDS is {max}")
            }
        }
    }
}

impl std::error::Error for BandSetError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_bands_is_eight() {
        // RGB+NIR page + a reserved 4-slot IR page (P0 §4.1, D5).
        assert_eq!(MAX_BANDS, 8);
    }

    #[test]
    fn launch_set_is_one_page_of_four() {
        let bs = BandSet::launch_rgba_nir();
        assert_eq!(bs.len(), 4);
        assert_eq!(bs.page_count(), 1);
        let pages: Vec<&[Band]> = bs.pages().collect();
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].len(), 4);
        let names: Vec<&str> = bs.bands().iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["R", "G", "B", "NIR"]);
    }

    #[test]
    fn response_is_normalized_to_unit_integral() {
        for b in BandSet::launch_rgba_nir().bands() {
            let area: f32 = b
                .response
                .windows(2)
                .map(|w| 0.5 * (w[0] + w[1]) * b.step_nm)
                .sum();
            assert!((area - 1.0).abs() < 1e-4, "band {} integral {}", b.name, area);
        }
    }

    #[test]
    fn lambda_eff_is_band_center_for_boxcar() {
        let r = Band::boxcar("R", 600.0, 700.0, 10.0);
        assert!((r.lambda_eff_nm() - 650.0).abs() < 1e-3);
        let nir = Band::boxcar("NIR", 750.0, 900.0, 10.0);
        assert!((nir.lambda_eff_nm() - 825.0).abs() < 1e-3);
    }

    #[test]
    fn pages_chunk_by_four() {
        let mut bands = Vec::new();
        for i in 0..6 {
            bands.push(Band::boxcar(format!("b{i}"), 400.0 + i as f32 * 50.0, 450.0 + i as f32 * 50.0, 10.0));
        }
        let bs = BandSet::new(bands).unwrap();
        assert_eq!(bs.page_count(), 2);
        let lens: Vec<usize> = bs.pages().map(|p| p.len()).collect();
        assert_eq!(lens, [4, 2]);
    }

    #[test]
    fn rejects_too_many_and_empty() {
        assert_eq!(BandSet::new(vec![]).unwrap_err(), BandSetError::Empty);
        let too_many: Vec<Band> = (0..MAX_BANDS + 1)
            .map(|i| Band::boxcar(format!("b{i}"), 400.0, 410.0, 10.0))
            .collect();
        assert!(matches!(
            BandSet::new(too_many).unwrap_err(),
            BandSetError::TooMany { got: 9, max: 8 }
        ));
    }

    #[test]
    fn bandset_json_roundtrip_and_denies_unknown() {
        let bs = BandSet::launch_rgba_nir();
        let js = serde_json::to_string(&bs).unwrap();
        let back: BandSet = serde_json::from_str(&js).unwrap();
        assert_eq!(bs, back);
        // deny_unknown_fields on Band: an extra field must fail to parse.
        let bad = r#"[{"name":"R","lo_nm":600.0,"hi_nm":700.0,"step_nm":10.0,"response":[1.0],"bogus":1}]"#;
        assert!(serde_json::from_str::<BandSet>(bad).is_err());
    }
}
