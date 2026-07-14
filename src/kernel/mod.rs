//! Determinism kernel (mira v2 the minimal core, workstream CM1 / P0 WS1).
//!
//! Three responsibilities, each in its own file:
//! - [`streams`] — a hierarchical counter-based RNG (SplitMix64-tree). A stream
//!   is `(key, counter)`; children fork by hashing the parent key with a label.
//!   Named substreams are independent of draw order, so bit-exact replay holds
//!   per path. The kernel is SplitMix64-only (P0 D1).
//! - [`clock`] — a fixed-timestep [`clock::SimClock`] with rational `dt` and an
//!   integer tick, so time never accumulates float error. Batch clips and the
//!   (deferred) live loop both consume ticks.
//! - [`manifest`] — the [`manifest::RunManifest`]: engine/git identity, spec
//!   hash, seeds, asset hashes, CLI args, per-writer outputs and GPU/driver
//!   identity, with phase-namespaced extensibility. Written atomically and
//!   re-verified by `audit`.
//!
//! Everything here is consumed by later workstreams (sensor noise substreams,
//! GT/writer manifest emission, agent verbs); the module carries a crate-wide
//! `allow(dead_code)` because the seams are laid ahead of their first caller.
#![allow(dead_code)]

pub mod clock;
pub mod manifest;
pub mod streams;

use std::fmt;

/// The kernel's error type. Stubs and seams fail *loudly* with
/// [`KernelError::NotYetImplemented`] rather than silently degrading — a hang or
/// a silent no-op is a bug (VISION engineering doctrine).
#[derive(Debug)]
pub enum KernelError {
    /// A seam that a later phase completes. `completed_by` names the spec/phase
    /// that lands the real implementation.
    NotYetImplemented {
        feature: &'static str,
        completed_by: &'static str,
    },
    /// I/O failure while reading or writing a manifest.
    Io(std::io::Error),
    /// A manifest failed to parse (including an unknown field inside a known
    /// section — those stay hard errors; unknown *sections* are preserved).
    Parse(String),
    /// `audit` found a manifest whose recomputed content hash disagrees with the
    /// stored one, or a required identity field was missing.
    HashMismatch { expected: String, actual: String },
    /// A clock or stream was constructed with invalid parameters.
    InvalidParam(String),
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KernelError::NotYetImplemented {
                feature,
                completed_by,
            } => write!(
                f,
                "not yet implemented: {feature} (completed by: {completed_by})"
            ),
            KernelError::Io(e) => write!(f, "manifest I/O error: {e}"),
            KernelError::Parse(m) => write!(f, "manifest parse error: {m}"),
            KernelError::HashMismatch { expected, actual } => write!(
                f,
                "manifest hash mismatch: expected {expected}, recomputed {actual}"
            ),
            KernelError::InvalidParam(m) => write!(f, "invalid kernel parameter: {m}"),
        }
    }
}

impl std::error::Error for KernelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            KernelError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for KernelError {
    fn from(e: std::io::Error) -> Self {
        KernelError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, KernelError>;

/// SplitMix64 finalizer — the one mixing primitive shared by the RNG tree and
/// the manifest content hash. Single source of truth: no hand-duplicated
/// magic-constant copies of this elsewhere in the tree.
///
/// Constants are the canonical SplitMix64 (Steele, Lea & Flood 2014).
#[inline]
pub(crate) fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
