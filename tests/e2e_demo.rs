//! the minimal core acceptance criterion 2 — end-to-end procedural demo.
//!
//! Renders the zero-asset procedural-drone scenario (`examples/smoke.json`) and
//! asserts, over the *delivered bytes*:
//!   (a) every COCO box is tight against its own delivered RLE mask — the box is
//!       re-derived here from the mask, independently of the product's derivation;
//!   (b) the extras sidecar carries the full 3D GT for every object in every
//!       frame — camera intrinsics K, extrinsics `world_from_camera`, and per
//!       object world position, range, and velocity;
//!   (c) `mira audit` recomputes label integrity from the run and passes.
//!
//! Formal JSON-Schema conformance (extras.v0.json / scenario.v0.json / COCO
//! shape) is the companion `ci/validate_schema.py` leg of this same gate.

mod common;

use common::*;
use serde_json::Value;

const SCENARIO: &str = "examples/smoke.json";

fn counts_as_u64(seg: &Value) -> Vec<u64> {
    seg.get("counts")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default()
}

#[test]
fn procedural_demo_boxes_are_tight_against_delivered_masks() {
    let out = scratch("e2e");
    let run = render(SCENARIO, &out, "smoke");
    let coco = read_json(&run.join("annotations.json"));

    let anns = coco["annotations"].as_array().expect("annotations array");
    assert!(!anns.is_empty(), "demo produced no annotations");

    let mut checked = 0;
    for a in anns {
        let seg = &a["segmentation"];
        let counts = counts_as_u64(seg);
        let size: Vec<u64> = seg["size"]
            .as_array()
            .map(|s| s.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        assert_eq!(size.len(), 2, "segmentation.size must be [h, w]");
        let (h, w) = (size[0] as usize, size[1] as usize);
        assert!(!counts.is_empty(), "empty RLE in a delivered annotation");

        let derived = bbox_from_rle(&counts, h, w);
        let stored: Vec<f64> = a["bbox"]
            .as_array()
            .map(|b| b.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default();
        assert_eq!(stored.len(), 4, "bbox must be [x,y,w,h]");
        for k in 0..4 {
            assert!(
                (stored[k] as f32 - derived[k]).abs() < 1e-3,
                "annotation {} box not tight vs mask: stored {stored:?} vs re-derived {derived:?}",
                a["id"]
            );
        }
        checked += 1;
    }
    assert!(checked >= 1, "no boxes checked");
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn procedural_demo_extras_carry_full_3d_gt_every_object_every_frame() {
    let out = scratch("e2e-extras");
    let run = render(SCENARIO, &out, "smoke");

    let coco = read_json(&run.join("annotations.json"));
    let n_frames = coco["images"].as_array().map(|a| a.len()).unwrap_or(0);
    assert!(n_frames >= 1, "no frames rendered");

    let extras_dir = run.join("extras");
    assert!(extras_dir.is_dir(), "no extras/ sidecar directory");
    let mut sidecars: Vec<_> = std::fs::read_dir(&extras_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .collect();
    sidecars.sort();
    assert_eq!(
        sidecars.len(),
        n_frames,
        "one extras sidecar per frame expected"
    );

    for sc in &sidecars {
        let e = read_json(sc);
        // Camera intrinsics K.
        let k = &e["camera"]["intrinsics"];
        for f in ["fx", "fy", "cx", "cy"] {
            assert!(k[f].is_number(), "{}: intrinsics.{f} missing", sc.display());
        }
        assert!(k["fx"].as_f64().unwrap() > 0.0, "degenerate fx");
        // Camera extrinsics world_from_camera (quaternion + translation).
        let wfc = &e["camera"]["world_from_camera"];
        assert_eq!(
            wfc["quaternion"].as_array().map(|a| a.len()),
            Some(4),
            "{}: extrinsics quaternion must be length 4",
            sc.display()
        );
        assert_eq!(
            wfc["translation"].as_array().map(|a| a.len()),
            Some(3),
            "{}: extrinsics translation must be length 3",
            sc.display()
        );
        // Per-object 3D GT.
        let objs = e["objects"].as_array().expect("objects array");
        assert!(!objs.is_empty(), "{}: no objects in extras", sc.display());
        for o in objs {
            assert_eq!(
                o["world_pos_m"].as_array().map(|a| a.len()),
                Some(3),
                "world_pos_m must be a 3-vector"
            );
            assert!(o["range_m"].is_number(), "range_m missing");
            assert_eq!(
                o["velocity_mps"].as_array().map(|a| a.len()),
                Some(3),
                "velocity_mps must be a 3-vector (honest zero, never null)"
            );
            // Range must be self-consistent with |world_pos - cam_translation|.
            let wp = o["world_pos_m"].as_array().unwrap();
            let tr = wfc["translation"].as_array().unwrap();
            let d: f64 = (0..3)
                .map(|i| {
                    let a = wp[i].as_f64().unwrap() - tr[i].as_f64().unwrap();
                    a * a
                })
                .sum::<f64>()
                .sqrt();
            let range = o["range_m"].as_f64().unwrap();
            assert!(
                (d - range).abs() < 1e-2,
                "range_m {range} disagrees with |world_pos - cam| {d}"
            );
        }
    }
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn procedural_demo_passes_audit() {
    let out = scratch("e2e-audit");
    let run = render(SCENARIO, &out, "smoke");
    let (code, stdout, stderr) =
        run_mira(&["audit", &run.to_string_lossy()]);
    assert_eq!(code, 0, "audit failed:\nstdout:{stdout}\nstderr:{stderr}");
    let report: Value = serde_json::from_str(&stdout).expect("audit emits JSON");
    assert_eq!(report["ok"], Value::Bool(true), "audit not ok: {stdout}");
    assert_eq!(
        report["checks"]["bbox_tightness"]["status"], "ok",
        "audit tightness not ok"
    );
    std::fs::remove_dir_all(&out).ok();
}
