//! the minimal core acceptance criterion 3 — same-machine replay byte-identity.
//!
//! The same spec + seed, run twice on the same machine with an identical command,
//! must produce byte-identical outputs and manifests, modulo the manifest's
//! wall-clock fields (which are excluded from its content hash). This is the
//! determinism kernel's hard invariant (VISION layer 7).

mod common;

use common::*;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const SCENARIO: &str = "examples/smoke.json";

/// Relative paths of every file under `dir`.
fn file_list(dir: &Path) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.insert(p.strip_prefix(dir).unwrap().to_path_buf());
            }
        }
    }
    out
}

#[test]
fn same_spec_and_seed_replays_byte_identical() {
    let root = scratch("replay");
    // Run 1 → out/A ; snapshot to out/B ; Run 2 → out/A again (identical command
    // so even `cli_args` in the manifest match — only wall-clock may differ).
    let a = root.join("out");
    let run1 = render(SCENARIO, &a, "r");
    let snapshot = root.join("snapshot");
    copy_tree(&run1, &snapshot);
    let run2 = render(SCENARIO, &a, "r");

    // 1. Same set of files.
    let files1 = file_list(&snapshot);
    let files2 = file_list(&run2);
    assert_eq!(files1, files2, "the two runs wrote different file sets");

    // 2. Every non-manifest file byte-identical.
    for rel in &files2 {
        if rel == Path::new("manifest.json") {
            continue;
        }
        let b1 = std::fs::read(snapshot.join(rel)).unwrap();
        let b2 = std::fs::read(run2.join(rel)).unwrap();
        assert!(
            b1 == b2,
            "{} differs between replays ({} vs {} bytes)",
            rel.display(),
            b1.len(),
            b2.len()
        );
    }

    // 3. Manifest: content_hash identical; only wall-clock fields may differ.
    let m1 = read_json(&snapshot.join("manifest.json"));
    let m2 = read_json(&run2.join("manifest.json"));
    assert_eq!(
        m1.get("content_hash"),
        m2.get("content_hash"),
        "manifest content_hash changed across an identical replay"
    );
    assert!(
        m1.get("content_hash").is_some(),
        "manifest carries no content_hash to anchor the replay invariant"
    );
    let differing = differing_keys(&m1, &m2);
    for k in &differing {
        assert!(
            k.starts_with("wall_"),
            "manifest field `{k}` differs across replays but is not a wall-clock field: {:?} vs {:?}",
            m1.get(k),
            m2.get(k)
        );
    }

    std::fs::remove_dir_all(&root).ok();
}

fn differing_keys(a: &Value, b: &Value) -> Vec<String> {
    let mut keys = BTreeSet::new();
    if let Some(o) = a.as_object() {
        keys.extend(o.keys().cloned());
    }
    if let Some(o) = b.as_object() {
        keys.extend(o.keys().cloned());
    }
    keys.into_iter().filter(|k| a.get(k) != b.get(k)).collect()
}

fn copy_tree(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for e in std::fs::read_dir(src).unwrap() {
        let p = e.unwrap().path();
        let target = dst.join(p.file_name().unwrap());
        if p.is_dir() {
            copy_tree(&p, &target);
        } else {
            std::fs::copy(&p, &target).unwrap();
        }
    }
}
