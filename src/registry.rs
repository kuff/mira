//! HDRI asset resolution. `.hdr` files are optional, local-only RGB-band
//! backends (never load-bearing): they are resolved under
//! `<assets_root>/Assets/HDRIs/<slug>.hdr` and selected by slug in the
//! scenario (`sky.source = "hdri"`).

use std::path::{Path, PathBuf};

pub fn hdr_path(assets_root: &Path, slug: &str) -> PathBuf {
    assets_root.join("Assets").join("HDRIs").join(format!("{slug}.hdr"))
}
