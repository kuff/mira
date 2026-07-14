//! The unified electrons-parameterized **SensorModel** chain (P0 §4.3, VISION
//! layer 4). One chain — optics → focal plane → ISP — that the batch and (later)
//! live paths run *identically*, so there is no sim-to-real fork.
//!
//! the minimal core scope (WS4/WS5 stub/seam):
//! - The **full P0 §4.3 types** are present: [`SensorModel`], [`Optics`]
//!   (single PSF home, D11), [`FocalPlaneStage`] (`Electrons` implemented,
//!   `Bolometer` reserved for P4), [`Isp`] with [`OutputMode`].
//! - The chain is **applied CPU-side** on the readback ([`cpu`] is the oracle);
//!   the seam is [`SensorModel::apply`], site-agnostic, so mira-p0 WS5 moves the
//!   application into WGSL without an API change.
//! - **Noise is OFF by default** ([`ElectronsFpa::enable_noise`]); the noise
//!   code paths exist and are exercised by test, but analytic-moment validation
//!   is deferred to mira-p0 WS5.
//! - The **exposure-window accumulation hook** ([`ExposureAccumulator`]) is
//!   present with **K = 1** only; `K > 1` returns a structured
//!   [`SensorError::NotYetImplemented`] — it never silently ignores.
//! - SCR is *measurement only* ([`scr`]); the `augment` fold is a parse-only
//!   stub (empty is the sole accepted value).
//! Completed by: the spectral-core milestone §4.3/§4.7 (mira-p0 WS4 HDR band-page + WS5 WGSL sensor + K>1 accumulation)
#![allow(dead_code)]

pub mod cpu;
pub mod scr;

use crate::bands::{BANDS_PER_PAGE, MAX_BANDS};
use crate::kernel::streams::Streams;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;

/// Loud failure for the sensor chain. Seams fail with
/// [`SensorError::NotYetImplemented`] rather than degrading silently (a silent
/// no-op is a bug — VISION engineering doctrine).
#[derive(Debug)]
pub enum SensorError {
    /// A seam a later phase completes; `completed_by` names the spec/phase.
    NotYetImplemented { feature: &'static str, completed_by: &'static str },
    /// The chain was asked to run on a page in the wrong domain, or with
    /// inconsistent dimensions.
    InvalidConfig(String),
    /// I/O while loading a sensor config.
    Io(std::io::Error),
    /// A sensor config failed to parse (incl. an unknown field — those stay hard
    /// errors under `deny_unknown_fields`).
    Parse(String),
}

impl fmt::Display for SensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SensorError::NotYetImplemented { feature, completed_by } => {
                write!(f, "not yet implemented: {feature} (completed by: {completed_by})")
            }
            SensorError::InvalidConfig(m) => write!(f, "invalid sensor config: {m}"),
            SensorError::Io(e) => write!(f, "sensor config I/O error: {e}"),
            SensorError::Parse(m) => write!(f, "sensor config parse error: {m}"),
        }
    }
}

impl std::error::Error for SensorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SensorError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for SensorError {
    fn from(e: std::io::Error) -> Self {
        SensorError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, SensorError>;

// ---- Optics -------------------------------------------------------------

/// The point-spread function of the **lens** (D11: there is exactly one optical
/// blur, and it lives here — the renderer's reconstruction/AA filter,
/// `consts::RECON_FILTER_SIGMA`, is *not* a lens model). Launch kernel is
/// `Gaussian`; `Airy` must parse + render (its core derives from the f-number),
/// with the diffraction-accurate profile arriving later.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Psf {
    Gaussian { sigma_px: f32 },
    /// Reserved: rendered as a Gaussian whose sigma is derived from the f-number
    /// until the diffraction-accurate Airy profile lands (fidelity later).
    Airy { defocus_waves: f32 },
}

impl Psf {
    /// The effective Gaussian sigma [px] used by the CPU oracle blur. For `Airy`
    /// this is a coarse stand-in derived from defocus (must render, not be exact).
    fn effective_sigma_px(&self, f_number: f32) -> f32 {
        match *self {
            Psf::Gaussian { sigma_px } => sigma_px.max(0.0),
            // Coarse: a defocused Airy core widens with f-number and defocus.
            Psf::Airy { defocus_waves } => (0.5 + defocus_waves.abs() * f_number * 0.1).max(0.0),
        }
    }
}

/// The optics own the aperture: `f_number` lives HERE and nowhere else (the
/// focal-plane photon conversion reads it from here — no second copy).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Optics {
    pub f_number: f32,
    pub psf: Psf,
    /// Per-band optical transmission `T_b` (indexed by global band index).
    pub transmission: [f32; MAX_BANDS],
}

// ---- Focal plane --------------------------------------------------------

/// Static fixed-pattern non-uniformity — persists across a clip (drawn from the
/// `sensor.fpn` substream, keyed on the clip seed, NOT the frame index). Zero by
/// default in the minimal core (noise off).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpnParams {
    /// Per-pixel additive offset sigma [electrons].
    #[serde(default)]
    pub offset_sigma_e: f32,
    /// Per-pixel multiplicative gain non-uniformity (fractional, e.g. 0.01 = 1%).
    #[serde(default)]
    pub gain_sigma_frac: f32,
}

impl Default for FpnParams {
    fn default() -> Self {
        FpnParams { offset_sigma_e: 0.0, gain_sigma_frac: 0.0 }
    }
}

/// The photon-counting focal plane: band radiance → electrons → DN. Per-band
/// `qe`/`transmission` are already band-averaged scalars — the conversion must
/// not re-integrate `Band.response` (double-counting bug, P0 §4.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectronsFpa {
    /// Per-band quantum efficiency (global band index).
    pub qe: [f32; MAX_BANDS],
    /// Pixel pitch [µm]; `A_pix = (pitch_um·1e-6)²`.
    pub pitch_um: f32,
    pub full_well_e: f32,
    pub read_noise_e: f32,
    pub dark_e_per_s: f32,
    pub fpn: FpnParams,
    pub exposure_s: f32,
    pub adc_bits: u8,
    /// Noise is **OFF by default** (the minimal core): the code paths exist but draw
    /// nothing unless explicitly enabled. mira-p0 WS5 validates them against
    /// analytic moments.
    #[serde(default)]
    pub enable_noise: bool,
}

/// The focal-plane stage. A **seam, not just a struct**: P4 swaps in a
/// microbolometer chain (no shot noise; gain/offset non-uniformity + NETD +
/// detector time-constant) as a second variant. the minimal core implements only
/// `Electrons`; the enum *is* the interface commitment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocalPlaneStage {
    Electrons(ElectronsFpa),
    // Bolometer(BolometerFpa) — reserved, P4.
    // Completed by: the spectral-core milestone §4.3 (mira-p4 thermal FPA)
}

// ---- ISP ----------------------------------------------------------------

/// The on-disk / delivered product form. `RawDn` is the canonical data product
/// (D7); `DisplayRgb` is a derived display view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputMode {
    /// Digital numbers per band page — the canonical product (P0 §4.3, D14).
    RawDn,
    /// 8-bit sRGB display view of the linear scene (derived, D7).
    DisplayRgb,
}

/// Image-signal processing: per-band digital gain + output selection. Bayer/CFA
/// is **not** modeled in P0 (a future ISP insert, P0 §4.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Isp {
    /// Per-band digital gain (global band index).
    pub gains: [f32; MAX_BANDS],
    pub output: OutputMode,
}

// ---- Augment stub -------------------------------------------------------

/// Non-physical post-sensor perturbations (D8). the minimal core is a **parse-only
/// stub**: the enum is uninhabited, so `augment: []` is the sole value that
/// deserializes and the apply-time guard can never fire. mira-p0 folds the v1
/// Stage-B degrade ops (jpeg, etc.) in here as real variants.
/// Completed by: the spectral-core milestone §4.3 (mira-p0 WS5 degrade fold, D8)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AugmentOp {}

// ---- The model ----------------------------------------------------------

/// The full sensor chain. Runs identically in batch and live (the live path is
/// deferred in the minimal core); the CPU reference in [`cpu`] is the parity oracle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorModel {
    pub optics: Optics,
    pub fpa: FocalPlaneStage,
    pub isp: Isp,
    /// Post-sensor non-physical perturbation list (parse-only stub; see
    /// [`AugmentOp`]). Defaults to empty.
    #[serde(default)]
    pub augment: Vec<AugmentOp>,
}

/// Per-application context: the RNG root for this readout plus the frame index,
/// so per-frame noise (`sensor.read`/`sensor.shot`/`sensor.dark`) and static
/// per-clip noise (`sensor.fpn`) draw from named, order-independent substreams.
pub struct SensorCtx {
    /// Clip-root stream (fork substreams off it; do NOT advance it directly).
    pub streams: Streams,
    /// Frame/readout index within the clip.
    pub frame_idx: u64,
}

impl SensorCtx {
    pub fn new(streams: Streams, frame_idx: u64) -> Self {
        SensorCtx { streams, frame_idx }
    }
}

impl SensorModel {
    /// The **v1-equivalence** sensor config (D11), also serialized to
    /// `fixtures/sensor_v1_equiv.json`: an identity lens PSF (v1's only blur is
    /// the reconstruction filter, now owned by the renderer), noise off, unit
    /// gains, `DisplayRgb` output. Applying it to a display-lifted page is a
    /// byte-exact passthrough — which is what keeps the minimal-core batch insertion
    /// non-destructive for the regression goldens.
    pub fn v1_equiv() -> Self {
        SensorModel {
            optics: Optics {
                f_number: 2.8,
                psf: Psf::Gaussian { sigma_px: 0.0 },
                transmission: [1.0; MAX_BANDS],
            },
            fpa: FocalPlaneStage::Electrons(ElectronsFpa {
                qe: {
                    let mut q = [0.0; MAX_BANDS];
                    // R, G, B, NIR — representative CMOS QE; unused by DisplayRgb.
                    q[0] = 0.55;
                    q[1] = 0.62;
                    q[2] = 0.50;
                    q[3] = 0.30;
                    q
                },
                pitch_um: 3.45,
                full_well_e: 10_000.0,
                read_noise_e: 2.0,
                dark_e_per_s: 5.0,
                fpn: FpnParams::default(),
                exposure_s: 0.005,
                adc_bits: 12,
                enable_noise: false,
            }),
            isp: Isp { gains: [1.0; MAX_BANDS], output: OutputMode::DisplayRgb },
            augment: Vec::new(),
        }
    }

    /// Load a sensor config from JSON, denying unknown fields and reporting a
    /// structured parse error (never a silent default).
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path)?;
        Self::from_json_str(&txt)
            .map_err(|e| SensorError::Parse(format!("{}: {e}", path.display())))
    }

    /// Parse a sensor config from a JSON string (`deny_unknown_fields`).
    pub fn from_json_str(s: &str) -> std::result::Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }

    /// The f-number, read from the single owner ([`Optics`]).
    pub fn f_number(&self) -> f32 {
        self.optics.f_number
    }

    /// Apply the full chain to a page **in place**. The seam is site-agnostic:
    /// the minimal core calls it CPU-side on the readback; mira-p0 WS5 calls the WGSL
    /// port with the identical signature contract.
    ///
    /// - `RawDn` requires a linear-domain page (the physical radiance→electrons
    ///   →DN chain); a wrong-domain page is a **loud** [`SensorError::InvalidConfig`].
    /// - `DisplayRgb` is the derived display view (D7): optics + digital gain in
    ///   linear light, then the readout re-encodes to sRGB. It does not route
    ///   through the electron/DN quantizer — that is the `RawDn` data product.
    pub fn apply(&self, page: &mut BandPage, ctx: &mut SensorCtx) -> Result<()> {
        if !self.augment.is_empty() {
            // Unreachable while `AugmentOp` is uninhabited, but fail loud if a
            // future variant reaches here before its apply is implemented.
            return Err(SensorError::NotYetImplemented {
                feature: "augment ops",
                completed_by: "the spectral-core milestone §4.3 (mira-p0 WS5)",
            });
        }
        if page.channels == 0 || page.channels > BANDS_PER_PAGE {
            return Err(SensorError::InvalidConfig(format!(
                "page has {} channels; a page holds 1..={BANDS_PER_PAGE}",
                page.channels
            )));
        }
        if page.encoding != Encoding::Linear {
            return Err(SensorError::InvalidConfig(
                "apply expects a linear-domain page (Encoding::Linear)".into(),
            ));
        }

        // 1) Optics: one lens blur, in linear light, per channel.
        let sigma = self.optics.psf.effective_sigma_px(self.optics.f_number);
        for c in 0..page.channels {
            cpu::gaussian_blur_channel(&mut page.data, page.width, page.height, page.channels, c, sigma);
        }

        match self.isp.output {
            OutputMode::DisplayRgb => {
                // Derived display view: per-band digital gain, stay linear; the
                // readout (`to_display_rgb8`) applies the sRGB OETF.
                for px in page.data.chunks_mut(page.channels) {
                    for (c, v) in px.iter_mut().enumerate() {
                        *v *= self.isp.gains[page.band_offset + c];
                    }
                }
                // Encoding stays Linear; the display OETF is applied at readout.
                Ok(())
            }
            OutputMode::RawDn => {
                self.apply_electrons_to_dn(page, ctx)?;
                Ok(())
            }
        }
    }

    /// The physical radiance→electrons→DN chain (the `RawDn` data product).
    fn apply_electrons_to_dn(&self, page: &mut BandPage, ctx: &mut SensorCtx) -> Result<()> {
        let FocalPlaneStage::Electrons(fpa) = &self.fpa;
        let dn_max = ((1u32 << fpa.adc_bits) - 1) as f32;
        let opt = &self.optics;

        // Static per-clip FPN field (offset + gain), keyed on the clip seed via
        // the `sensor.fpn` substream — NOT the frame index (persists across the
        // clip). Materialized only when noise is enabled.
        let fpn = if fpa.enable_noise
            && (fpa.fpn.offset_sigma_e > 0.0 || fpa.fpn.gain_sigma_frac > 0.0)
        {
            let mut s = ctx.streams.fork("sensor.fpn");
            let n = page.width * page.height;
            let mut offset = vec![0.0f32; n];
            let mut gain = vec![1.0f32; n];
            for i in 0..n {
                if fpa.fpn.offset_sigma_e > 0.0 {
                    offset[i] = s.next_gaussian() * fpa.fpn.offset_sigma_e;
                }
                if fpa.fpn.gain_sigma_frac > 0.0 {
                    gain[i] = 1.0 + s.next_gaussian() * fpa.fpn.gain_sigma_frac;
                }
            }
            Some((offset, gain))
        } else {
            None
        };

        // Per-frame temporally-white noise substream (read + shot + dark).
        let mut noise = ctx.streams.fork("sensor.readout").fork_frame(ctx.frame_idx);

        let (w, h, ch) = (page.width, page.height, page.channels);
        for c in 0..ch {
            let b = page.band_offset + c;
            let factor = cpu::radiance_to_electrons_factor(
                opt.f_number,
                opt.transmission[b],
                fpa.pitch_um,
                fpa.exposure_s,
                fpa.qe[b],
                page.lambda_eff_nm[c],
            );
            let dark = (fpa.dark_e_per_s * fpa.exposure_s) as f64;
            let gain = self.isp.gains[b];
            for y in 0..h {
                for x in 0..w {
                    let pi = (y * w + x) * ch + c;
                    let l = page.data[pi].max(0.0) as f64;
                    let mut e = l * factor + dark;
                    if fpa.enable_noise {
                        // Photon shot noise on the mean signal (per readout).
                        e = cpu::poisson_like(e, &mut noise);
                        if let Some((offset, ref gainf)) = fpn.as_ref().map(|(o, g)| (o, g)) {
                            e = e * gainf[y * w + x] as f64 + offset[y * w + x] as f64;
                        }
                        if fpa.read_noise_e > 0.0 {
                            e += noise.next_gaussian() as f64 * fpa.read_noise_e as f64;
                        }
                    }
                    // Full-well clip → ADC quantize → digital gain.
                    let e = e.clamp(0.0, fpa.full_well_e as f64);
                    let dn = (e / fpa.full_well_e as f64) as f32 * dn_max * gain;
                    page.data[pi] = dn.round().clamp(0.0, dn_max);
                }
            }
        }
        page.encoding = Encoding::Dn { bits: fpa.adc_bits };
        Ok(())
    }
}

// ---- BandPage -----------------------------------------------------------

/// What the f32 samples in a [`BandPage`] currently represent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Linear light (scene radiance, or display-linear before the OETF). In
    /// the minimal core these are not absolutely calibrated — runs are flagged
    /// `radiometric: false` in the manifest (D13).
    Linear,
    /// Post-ADC digital numbers, `bits` deep (the `RawDn` product).
    Dn { bits: u8 },
}

/// One GPU-page-worth of image data: up to [`BANDS_PER_PAGE`] channels of f32,
/// interleaved, with the per-channel effective wavelength the electrons
/// conversion needs. The sensor seam is `apply(&mut BandPage)` — page-oriented,
/// so a second (IR) page is config, not code.
#[derive(Clone, Debug)]
pub struct BandPage {
    pub width: usize,
    pub height: usize,
    /// Number of active channels (1..=[`BANDS_PER_PAGE`]).
    pub channels: usize,
    /// Global band index of channel 0 (page 0 → 0). Indexes `qe`/`transmission`
    /// /`gains` correctly for a second page.
    pub band_offset: usize,
    /// Per-channel `λ_eff` [nm] (from `Band::lambda_eff_nm`).
    pub lambda_eff_nm: [f32; BANDS_PER_PAGE],
    /// `width*height*channels` interleaved samples.
    pub data: Vec<f32>,
    pub encoding: Encoding,
}

impl BandPage {
    /// A blank linear page.
    pub fn new_linear(width: usize, height: usize, channels: usize, band_offset: usize) -> Self {
        BandPage {
            width,
            height,
            channels,
            band_offset,
            lambda_eff_nm: [0.0; BANDS_PER_PAGE],
            data: vec![0.0; width * height * channels],
            encoding: Encoding::Linear,
        }
    }

    /// Lift an 8-bit sRGB frame into a **linear** page (channels = 3, NIR
    /// zero-filled by omission — the minimal core is RGB-only content). The inverse of
    /// [`BandPage::to_display_rgb8`]; the round-trip is byte-exact.
    pub fn from_display_rgb8(rgb: &[u8], width: usize, height: usize) -> Self {
        let mut data = vec![0.0f32; width * height * 3];
        for (o, &c) in data.iter_mut().zip(rgb.iter()) {
            *o = cpu::srgb8_to_linear(c);
        }
        BandPage {
            width,
            height,
            channels: 3,
            band_offset: 0,
            lambda_eff_nm: [0.0; BANDS_PER_PAGE],
            data,
            encoding: Encoding::Linear,
        }
    }

    /// Encode the first three (linear) channels back to an 8-bit sRGB frame.
    /// Requires a linear page (the `DisplayRgb` readout).
    pub fn to_display_rgb8(&self) -> Result<Vec<u8>> {
        if self.encoding != Encoding::Linear {
            return Err(SensorError::InvalidConfig(
                "to_display_rgb8 expects a linear page".into(),
            ));
        }
        if self.channels < 3 {
            return Err(SensorError::InvalidConfig(format!(
                "display readout needs ≥3 channels, page has {}",
                self.channels
            )));
        }
        let mut out = vec![0u8; self.width * self.height * 3];
        for (px_in, px_out) in self.data.chunks(self.channels).zip(out.chunks_mut(3)) {
            for c in 0..3 {
                px_out[c] = cpu::linear_to_srgb8(px_in[c]);
            }
        }
        Ok(out)
    }
}

// ---- Exposure-window accumulation hook (P0 §4.3/§4.7; K=1 in the minimal core) ---

/// Fractional sub-sample offsets across the exposure window for `k` sub-samples,
/// centred on the tick: `frac_j = (j+0.5)/k - 0.5` (so `k=1` → `[0.0]`, the tick
/// centre). Feed each `frac` to `SimClock::sub_time_s(tick, frac·exposure_frac)`
/// — the clock owns the time arithmetic (`render_at(tick + f·exposure)`).
pub fn exposure_sub_fracs(k: u32) -> Vec<f64> {
    let k = k.max(1);
    (0..k).map(|j| (j as f64 + 0.5) / k as f64 - 0.5).collect()
}

/// Accumulates `k` linear-radiance sub-samples of one exposure window **before**
/// the focal-plane stage — physically, the exposure integrates radiance and the
/// FPA reads once, so noise is applied a single time on the accumulated result
/// (not per sub-sample). the minimal core lands the hook + buffer with **K = 1**; any
/// `k > 1` is a loud [`SensorError::NotYetImplemented`].
#[derive(Debug)]
pub struct ExposureAccumulator {
    k: u32,
    added: u32,
    acc: Vec<f64>,
    width: usize,
    height: usize,
    channels: usize,
    band_offset: usize,
    lambda_eff_nm: [f32; BANDS_PER_PAGE],
}

impl ExposureAccumulator {
    /// Create an accumulator for `k` sub-samples. the minimal core supports `k == 1`
    /// only; `k > 1` returns [`SensorError::NotYetImplemented`] (the adaptive-K
    /// policy and rotor/articulation consumers arrive in P3).
    pub fn new(k: u32, width: usize, height: usize, channels: usize, band_offset: usize) -> Result<Self> {
        if k == 0 {
            return Err(SensorError::InvalidConfig("K must be ≥ 1".into()));
        }
        if k > 1 {
            return Err(SensorError::NotYetImplemented {
                feature: "K>1 exposure-window accumulation",
                completed_by: "the spectral-core milestone §4.3 (mira-p0 WS4 / P3 adaptive-K)",
            });
        }
        Ok(ExposureAccumulator {
            k,
            added: 0,
            acc: vec![0.0; width * height * channels],
            width,
            height,
            channels,
            band_offset,
            lambda_eff_nm: [0.0; BANDS_PER_PAGE],
        })
    }

    /// Add one linear sub-sample. Errors if more than `k` sub-samples are added
    /// or dimensions disagree.
    pub fn add(&mut self, sub: &BandPage) -> Result<()> {
        if sub.encoding != Encoding::Linear {
            return Err(SensorError::InvalidConfig("accumulation expects linear sub-samples".into()));
        }
        if sub.width != self.width || sub.height != self.height || sub.channels != self.channels {
            return Err(SensorError::InvalidConfig("sub-sample dimensions disagree".into()));
        }
        if self.added >= self.k {
            return Err(SensorError::InvalidConfig(format!(
                "added more than K={} sub-samples",
                self.k
            )));
        }
        for (a, &s) in self.acc.iter_mut().zip(sub.data.iter()) {
            *a += s as f64;
        }
        self.lambda_eff_nm = sub.lambda_eff_nm;
        self.band_offset = sub.band_offset;
        self.added += 1;
        Ok(())
    }

    /// The exposure-integrated (mean) linear page, ready for the focal plane.
    /// Errors if no sub-samples were added.
    pub fn finish(self) -> Result<BandPage> {
        if self.added == 0 {
            return Err(SensorError::InvalidConfig("no sub-samples accumulated".into()));
        }
        let inv = 1.0 / self.added as f64;
        let data: Vec<f32> = self.acc.iter().map(|&a| (a * inv) as f32).collect();
        Ok(BandPage {
            width: self.width,
            height: self.height,
            channels: self.channels,
            band_offset: self.band_offset,
            lambda_eff_nm: self.lambda_eff_nm,
            data,
            encoding: Encoding::Linear,
        })
    }
}

/// Drive the `render_at(tick + f·exposure)` hook: render `k` sub-samples via the
/// closure, accumulate them in linear radiance, and return the exposure page for
/// the FPA. the minimal core: `k = 1` (one call), so this is exactly the direct path.
pub fn accumulate_exposure<F>(k: u32, template: &BandPage, mut render_sub: F) -> Result<BandPage>
where
    F: FnMut(usize) -> BandPage,
{
    let mut acc = ExposureAccumulator::new(
        k,
        template.width,
        template.height,
        template.channels,
        template.band_offset,
    )?;
    for j in 0..k {
        acc.add(&render_sub(j as usize))?;
    }
    acc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> SensorCtx {
        SensorCtx::new(Streams::root(42), 0)
    }

    #[test]
    fn v1_equiv_display_passthrough_is_byte_identical() {
        // The load-bearing property for the non-destructive batch insertion:
        // display8 → lift → apply(v1-equiv) → readout == the original bytes.
        let (w, h) = (17usize, 13usize);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 7 + 3) % 256) as u8).collect();
        let mut page = BandPage::from_display_rgb8(&rgb, w, h);
        SensorModel::v1_equiv().apply(&mut page, &mut ctx()).unwrap();
        let out = page.to_display_rgb8().unwrap();
        assert_eq!(out, rgb, "v1-equiv DisplayRgb must be a byte-exact passthrough");
    }

    #[test]
    fn raw_dn_is_deterministic_and_monotonic_noise_off() {
        // A linear ramp through the electrons chain with noise off is a
        // deterministic, monotonic DN ramp (the parity-comparable leg, D16).
        let (w, h) = (8usize, 4usize);
        let mut page = BandPage::new_linear(w, h, 1, 0);
        page.lambda_eff_nm[0] = 550.0;
        for (i, v) in page.data.iter_mut().enumerate() {
            *v = i as f32 * 1000.0; // arbitrary linear radiance ramp
        }
        let mut m = SensorModel::v1_equiv();
        m.isp.output = OutputMode::RawDn;
        // High enough exposure/QE so the ramp spans the ADC range.
        {
            let FocalPlaneStage::Electrons(f) = &mut m.fpa;
            f.exposure_s = 1.0;
            f.full_well_e = 1.0e9;
        }
        let mut a = page.clone();
        let mut b = page.clone();
        m.apply(&mut a, &mut ctx()).unwrap();
        m.apply(&mut b, &mut ctx()).unwrap();
        assert_eq!(a.data, b.data, "noise-off chain must be deterministic");
        assert!(matches!(a.encoding, Encoding::Dn { bits: 12 }));
        // Monotonic non-decreasing in the input ramp.
        for i in 1..a.data.len() {
            assert!(a.data[i] >= a.data[i - 1], "DN ramp must be monotonic");
        }
        assert!(a.data.iter().any(|&d| d > 0.0), "some signal must survive");
    }

    #[test]
    fn raw_dn_rejects_nonlinear_page() {
        let mut m = SensorModel::v1_equiv();
        m.isp.output = OutputMode::RawDn;
        let mut page = BandPage::new_linear(4, 4, 1, 0);
        page.encoding = Encoding::Dn { bits: 12 };
        assert!(matches!(m.apply(&mut page, &mut ctx()), Err(SensorError::InvalidConfig(_))));
    }

    #[test]
    fn k1_accumulation_equals_direct_path() {
        // Acceptance (the minimal core §6.1): K=1 accumulation ≡ the direct path.
        let (w, h) = (6usize, 5usize);
        let mut direct = BandPage::new_linear(w, h, 3, 0);
        for (i, v) in direct.data.iter_mut().enumerate() {
            *v = (i as f32).sin().abs();
        }
        let accd = accumulate_exposure(1, &direct, |_| direct.clone()).unwrap();
        assert_eq!(accd.data, direct.data, "K=1 accumulation must equal the direct page");
        assert_eq!(accd.channels, direct.channels);
    }

    #[test]
    fn k_greater_than_one_is_not_yet_implemented() {
        // Must fail LOUD, never silently ignore (VISION doctrine).
        let err = ExposureAccumulator::new(4, 2, 2, 3, 0).unwrap_err();
        assert!(matches!(err, SensorError::NotYetImplemented { .. }));
        let tmpl = BandPage::new_linear(2, 2, 3, 0);
        assert!(matches!(
            accumulate_exposure(2, &tmpl, |_| tmpl.clone()),
            Err(SensorError::NotYetImplemented { .. })
        ));
    }

    #[test]
    fn exposure_sub_fracs_center_for_k1() {
        assert_eq!(exposure_sub_fracs(1), vec![0.0]);
        let f = exposure_sub_fracs(4);
        assert_eq!(f.len(), 4);
        // Symmetric about the tick centre.
        assert!((f.iter().sum::<f64>()).abs() < 1e-12);
    }

    #[test]
    fn noise_on_changes_result_and_replays_bit_exact() {
        let (w, h) = (8usize, 8usize);
        let mut base = BandPage::new_linear(w, h, 1, 0);
        base.lambda_eff_nm[0] = 550.0;
        // A mid-range signal (well below full-well) so the noise is not clipped.
        base.data.iter_mut().for_each(|v| *v = 1.0);
        let mut m = SensorModel::v1_equiv();
        m.isp.output = OutputMode::RawDn;
        {
            let FocalPlaneStage::Electrons(f) = &mut m.fpa;
            f.full_well_e = 20_000.0;
            f.enable_noise = true;
            f.read_noise_e = 5.0;
            f.fpn = FpnParams { offset_sigma_e: 3.0, gain_sigma_frac: 0.01 };
        }
        let mut off = base.clone();
        let mut m_off = m.clone();
        m_off.isp.output = OutputMode::RawDn;
        {
            let FocalPlaneStage::Electrons(f) = &mut m_off.fpa;
            f.enable_noise = false;
        }
        m_off.apply(&mut off, &mut ctx()).unwrap();
        let mut on1 = base.clone();
        let mut on2 = base.clone();
        m.apply(&mut on1, &mut ctx()).unwrap();
        m.apply(&mut on2, &mut ctx()).unwrap();
        assert_eq!(on1.data, on2.data, "same seed → bit-exact replay per path");
        assert_ne!(on1.data, off.data, "noise on must perturb the result");
    }

    #[test]
    fn committed_fixture_parses_and_matches_v1_equiv() {
        // The regression gate's sensor config (D11, the minimal core §7) must load and
        // equal the built-in v1-equivalence model the batch path uses.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/sensor_v1_equiv.json");
        let m = SensorModel::from_json_file(std::path::Path::new(path))
            .expect("fixtures/sensor_v1_equiv.json must load");
        assert_eq!(m, SensorModel::v1_equiv(), "fixture drifted from SensorModel::v1_equiv()");
        assert_eq!(m.isp.output, OutputMode::DisplayRgb);
        assert!(matches!(m.optics.psf, Psf::Gaussian { sigma_px } if sigma_px == 0.0));
    }

    #[test]
    fn config_json_roundtrips_and_denies_unknown() {
        let m = SensorModel::v1_equiv();
        let js = serde_json::to_string(&m).unwrap();
        let back: SensorModel = SensorModel::from_json_str(&js).unwrap();
        assert_eq!(m, back);
        // Unknown field → hard error (deny_unknown_fields).
        let bad = js.replace("\"optics\":{", "\"optics\":{\"bogus\":1,");
        assert!(SensorModel::from_json_str(&bad).is_err());
        // A non-empty augment → hard error (uninhabited AugmentOp).
        assert!(SensorModel::from_json_str(&js.replace("\"augment\":[]", "\"augment\":[{\"x\":1}]")).is_err());
    }
}
