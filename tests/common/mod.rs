//! Shared helpers for the minimal-core acceptance gates (CM7).
//!
//! These are black-box integration tests: mira is a bin-only crate, so the gates
//! drive the compiled binary Cargo hands us via `CARGO_BIN_EXE_mira` and inspect
//! the delivered bytes with the crate's own `serde_json`/`image` dependencies —
//! no access to private internals, exactly a stranger's view of the product.

#![allow(dead_code)]

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Absolute path to the freshly built `mira` binary (Cargo-provided).
pub fn mira_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mira"))
}

/// Repository root (the crate manifest directory).
pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// A unique scratch directory under the target dir (never the source tree).
pub fn scratch(tag: &str) -> PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("mira-gate-{tag}-{pid}-{nanos}"));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Run `mira <args...>` from the repo root. Returns (exit_code, stdout, stderr).
pub fn run_mira(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(mira_bin())
        .args(args)
        .current_dir(repo_root())
        .output()
        .expect("spawn mira");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Render a scenario into `out_root/<run_id>` via the zero-asset agent verb and
/// return that run directory. Panics loudly if the render exits nonzero.
pub fn render(scenario: &str, out_root: &Path, run_id: &str) -> PathBuf {
    let (code, _stdout, stderr) = run_mira(&[
        "render",
        scenario,
        "--out-root",
        &out_root.to_string_lossy(),
        "--run-id",
        run_id,
    ]);
    assert_eq!(code, 0, "render `{scenario}` failed (exit {code}):\n{stderr}");
    out_root.join(run_id)
}

/// Read + parse a JSON file, panicking with a clear message on failure.
pub fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

/// Re-derive a tight `[x, y, w, h]` box from a COCO uncompressed RLE
/// (`size = [h, w]`, column-major runs alternating background/foreground starting
/// with background). This is the *independent* re-derivation the tightness gate
/// compares the stored box against — it must not share code with the product.
pub fn bbox_from_rle(counts: &[u64], h: usize, w: usize) -> [f32; 4] {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut any = false;
    let mut idx: usize = 0;
    let total = w * h;
    for (i, &c) in counts.iter().enumerate() {
        let fg = i % 2 == 1;
        if fg {
            let end = (idx + c as usize).min(total);
            for k in idx..end {
                let x = k / h;
                let y = k % h;
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        idx += c as usize;
    }
    if !any {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [
            min_x as f32,
            min_y as f32,
            (max_x - min_x + 1) as f32,
            (max_y - min_y + 1) as f32,
        ]
    }
}
