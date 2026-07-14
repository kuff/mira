//! Output writers (the minimal core CM5, P0 §4.4 / WS6 full).
//!
//! Every writer is a thin adapter over [`crate::gt::Annotations`] — the label is
//! derived once in [`crate::gt`] and never re-derived here. The [`Writer`] trait
//! is the format seam (COCO, CSV, video, … are all future impls behind it):
//!
//! ```text
//! begin(run)              // once, with the run manifest
//! frame(ann, frames) ...  // once per rendered frame
//! finish()                // once, flush + close
//! ```
//!
//! the minimal core ships [`coco::CocoWriter`] (COCO json), [`frames::FrameWriter`]
//! (8-bit PNG DisplayRgb + 16-bit RawDn pages, D14) and
//! [`extras::ExtrasWriter`] (the 3D-GT sidecar). The default product is
//! `DisplayRgb` 8-bit PNG + COCO + extras; `RawDn` is opt-in (D7/D14).
//!
//! Seam note: the [`Writer`]-trait implementations are exercised by this
//! module's unit tests and wired into the binary by the `render`/`preview`
//! agent verbs. Until that wiring lands they are legitimately unused in the
//! non-test build, so this seam module allows `dead_code`. The batch path
//! (`src/coco.rs`) already consumes [`extras::ExtrasWriter::frame_json`].
//! Completed by: the spectral-core milestone §4.8 (agent verbs → writers).
#![allow(dead_code)]

pub mod coco;
pub mod extras;
pub mod frames;

use crate::gt::Annotations;
use crate::kernel::manifest::RunManifest;
use std::fmt;

/// The default schema version stamped into COCO/extras outputs. Bumped when the
/// on-disk shape changes; the extras schema in `docs/schema/extras.v0.json`
/// tracks it.
pub const SCHEMA_VERSION: &str = "0.4.0";

/// Errors a writer can surface. Writers **fail loudly** — a label that cannot be
/// written is an error, never a silent drop (VISION doctrine).
#[derive(Debug)]
pub enum WriterError {
    Io(std::io::Error),
    /// Dimensions of the delivered frame disagree with the annotation frame.
    DimMismatch { expected: (usize, usize), got: (usize, usize) },
    /// A seam that the minimal core does not implement was exercised.
    /// Completed by: the named milestone.
    NotYetImplemented(String),
    Other(String),
}

impl fmt::Display for WriterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WriterError::Io(e) => write!(f, "writer io: {e}"),
            WriterError::DimMismatch { expected, got } => {
                write!(f, "frame dim mismatch: annotation {expected:?} vs delivered {got:?}")
            }
            WriterError::NotYetImplemented(what) => write!(f, "not yet implemented: {what}"),
            WriterError::Other(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for WriterError {}

impl From<std::io::Error> for WriterError {
    fn from(e: std::io::Error) -> Self {
        WriterError::Io(e)
    }
}

impl From<image::ImageError> for WriterError {
    fn from(e: image::ImageError) -> Self {
        WriterError::Other(format!("image: {e}"))
    }
}

pub type WriterResult<T> = std::result::Result<T, WriterError>;

/// One rendered frame of pixel data, across band pages.
///
/// `display_rgb` is the 8-bit sRGB DisplayRgb product (always present — it is
/// the default deliverable). `raw_pages` carries the optional `RawDn` pages
/// (D14): one 16-bit page per GPU band page, NIR zero-filled in the minimal core,
/// flagged non-radiometric in the manifest.
#[derive(Clone, Debug)]
pub struct BandFrames {
    pub width: usize,
    pub height: usize,
    pub display_rgb: Vec<u8>,
    pub raw_pages: Vec<RawPage>,
}

/// One page of raw digital numbers (post-ADC), interleaved by channel.
#[derive(Clone, Debug)]
pub struct RawPage {
    /// Global band index of channel 0 (page 0 → 0).
    pub band_offset: usize,
    pub channels: usize,
    /// ADC bit depth (≤16 — stored in a 16-bit PNG per D14).
    pub bits: u8,
    /// `width*height*channels` DN samples.
    pub dn: Vec<u16>,
}

impl BandFrames {
    /// A DisplayRgb-only frame (no raw pages).
    pub fn display(width: usize, height: usize, display_rgb: Vec<u8>) -> Self {
        BandFrames { width, height, display_rgb, raw_pages: Vec::new() }
    }
}

/// A format-agnostic output writer. Implementations are thin adapters over
/// [`Annotations`]; they must not derive geometry themselves.
pub trait Writer {
    /// Called once before any frame, with the run manifest (seeds, hashes, GPU
    /// identity). A writer may record output paths back into the manifest.
    fn begin(&mut self, run: &RunManifest) -> WriterResult<()>;
    /// Called once per rendered frame with its ground truth and pixels.
    fn frame(&mut self, ann: &Annotations, frames: &BandFrames) -> WriterResult<()>;
    /// Called once at the end to flush and close. Consumes the writer (via the
    /// box) so a half-finished writer cannot be reused.
    fn finish(self: Box<Self>) -> WriterResult<()>;
}
