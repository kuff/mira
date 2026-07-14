// Single source of truth for every shared render/sensor constant: a literal
// is written exactly once here and never hand-duplicated at a use site. When
// the GPU path lands (P0 §4.6), a build script `include!`s this same file and
// emits the WGSL constants from it, so CPU and shader values cannot drift —
// any hand-written duplicate in a shader becomes a CI failure.
//
// This file must stay `include!`-safe: no `use`, no `//!` inner docs, no
// macros — only `pub const` items with `///` outer docs, so it pastes cleanly
// into both the crate (`mod consts;`) and a build script.
// Completed by: the spectral-core milestone §4.6 (full no-magic-consts gate)

/// Instance-mask value written for a target object in the packed instance
/// buffer; GT derivation and the object shader both key off it. v1 named this
/// `DRONE_INSTANCE_ID = 2` ("parity with the reference-perception pipeline runs"); v2 owns it as
/// a neutral base. Cross-language: the object shader writes it, the CPU/GPU GT
/// path reads it.
pub const OBJECT_INSTANCE_ID_BASE: u32 = 2;

/// Tile padding in full-res pixels — room for the reconstruction filter to
/// spill past the projected object bounds. Duplicated in v1 across `render.rs`
/// and `gpu/mod.rs`; hoisted here so the two paths cannot drift.
pub const TILE_PAD: i32 = 4;

/// ACEScc mid-gray contrast pivot (HDRP's pivot). Duplicated in v1 across
/// `post.rs` and `gpu/mod.rs` and referenced by `post.wgsl`; single-sourced
/// here for the display/ISP tone path.
pub const CONTRAST_PIVOT: f32 = 0.4135;

/// Reconstruction / anti-alias filter sigma in full-res pixels (D11). This is
/// the renderer's fixed sampling low-pass — NOT a lens model. v1 called it
/// `PSF_SIGMA = 0.6` and (incorrectly) sold it as the camera PSF; in v2 the
/// *lens* lives only in `sensor::Optics.psf`, and this constant is demoted to a
/// documented, fixed reconstruction filter. There is exactly one optical blur,
/// and it is not this.
pub const RECON_FILTER_SIGMA: f32 = 0.6;

/// Reconstruction filter half-width in full-res pixels (kernel spans
/// `-RECON_FILTER_RADIUS ..= RECON_FILTER_RADIUS`). Paired with
/// `RECON_FILTER_SIGMA`; v1's `PSF_RADIUS = 2`.
pub const RECON_FILTER_RADIUS: i32 = 2;

/// Number of GGX-prefiltered specular mips in the IBL chain (`hdri.rs` +
/// `illum::sky`). Shared so the CPU prefilter and any shader LOD math agree.
pub const SPEC_MIPS: u32 = 6;

/// TPDF dither amplitude in LSB, applied before ADC quantization in the sensor
/// ISP / SCR measurement path (P0 §4.3). Seam value for mira-p0 WS5; 1 LSB TPDF
/// is the standard whitening choice. Present so the sensor insertion reads it
/// from here rather than baking a literal into WGSL.
pub const DITHER_AMP_LSB: f32 = 1.0;
