//! CM6 unit tests: scenario parsing (strictness + teaching errors), sampler
//! resolution, the zero-asset render→writer pipeline, and the inspect/audit
//! verbs recomputing integrity from delivered bytes.

use super::*;

fn valid_scenario_json(range: f32, w: u32, h: u32) -> String {
    format!(
        r#"{{
          "name": "cm6-test",
          "seed": 42,
          "output": {{ "mode": "stills", "count": 1, "fps": 30, "width": {w}, "height": {h} }},
          "assets": {{ "drone": {{ "source": "procedural", "procgen_seed": 7 }} }},
          "sky": {{ "source": "procedural", "exposure_ev": {{ "fixed": 12.5 }} }},
          "camera": {{
            "position_m": [0.0, 2.0, -3.0],
            "pitch_up_deg": {{ "fixed": 0.0 }},
            "yaw_deg": {{ "fixed": 0.0 }},
            "vfov_deg": {{ "fixed": 35.0 }}
          }},
          "object": {{
            "class": "drone", "is_target": true,
            "range_m": {{ "fixed": {range} }}
          }},
          "sensor": {{ "f_number": {{ "fixed": 5.6 }}, "iso": {{ "fixed": 200 }} }}
        }}"#
    )
}

#[test]
fn parses_a_valid_scenario() {
    let sc = Scenario::parse(&valid_scenario_json(6.0, 320, 240), "t.json").unwrap();
    assert_eq!(sc.name, "cm6-test");
    assert_eq!(sc.seed, 42);
    assert!(matches!(sc.output.mode, Mode::Stills));
    assert!(matches!(sc.assets.drone.source, DroneSource::Procedural));
    assert_eq!(sc.assets.drone.procgen_seed, 7);
}

#[test]
fn unknown_field_is_a_teaching_error() {
    let mut v: Value = serde_json::from_str(&valid_scenario_json(6.0, 320, 240)).unwrap();
    v["bogus_top_level"] = json!(1);
    let err = Scenario::parse(&v.to_string(), "t.json").unwrap_err();
    assert_eq!(err.code, "invalid_scenario");
    assert!(err.message.contains("unknown field"), "msg: {}", err.message);
    assert!(err.hint.contains("mira schema"));
    assert_eq!(err.path, "t.json");
}

#[test]
fn missing_required_field_errors() {
    let mut v: Value = serde_json::from_str(&valid_scenario_json(6.0, 320, 240)).unwrap();
    v.as_object_mut().unwrap().remove("object");
    let err = Scenario::parse(&v.to_string(), "t.json").unwrap_err();
    assert_eq!(err.code, "invalid_scenario");
    assert!(err.message.contains("missing field"), "msg: {}", err.message);
}

#[test]
fn gltf_without_model_is_rejected() {
    let mut v: Value = serde_json::from_str(&valid_scenario_json(6.0, 320, 240)).unwrap();
    v["assets"]["drone"] = json!({ "source": "gltf" });
    let err = Scenario::parse(&v.to_string(), "t.json").unwrap_err();
    assert_eq!(err.code, "missing_model");
}

#[test]
fn samplers_resolve_deterministically() {
    let root = Streams::root(1);
    // Fixed is exact.
    let mut s = root.fork("x");
    assert_eq!(SamplerNumber::Fixed(3.5).resolve(&mut s, "p", "f").unwrap(), 3.5);
    // Uniform stays within [a,b) and is reproducible for the same stream key.
    let mut s1 = root.fork("y");
    let mut s2 = root.fork("y");
    let u = SamplerNumber::Uniform([2.0, 4.0]);
    let a = u.resolve(&mut s1, "p", "f").unwrap();
    let b = u.resolve(&mut s2, "p", "f").unwrap();
    assert_eq!(a, b);
    assert!((2.0..4.0).contains(&a));
    // Choice picks a valid element; empty choice is a teaching error.
    let mut s3 = root.fork("z");
    let c = SamplerNumber::Choice(vec![10.0, 20.0, 30.0]);
    assert!([10.0, 20.0, 30.0].contains(&c.resolve(&mut s3, "p", "f").unwrap()));
    let empty = SamplerNumber::Choice(vec![]);
    assert_eq!(empty.resolve(&mut s3, "p", "f").unwrap_err().code, "empty_choice");
}

#[test]
fn committed_schemas_are_valid_and_strict() {
    for s in [SCENARIO_SCHEMA, EXTRAS_SCHEMA, INSPECT_SCHEMA, AUDIT_SCHEMA] {
        let v: Value = serde_json::from_str(s).expect("schema is valid JSON");
        assert_eq!(v["additionalProperties"], json!(false), "top-level must be strict");
    }
    // The scenario schema exposes the three sampler forms.
    let sc: Value = serde_json::from_str(SCENARIO_SCHEMA).unwrap();
    let forms = sc["$defs"]["samplerNumber"]["oneOf"].as_array().unwrap();
    assert_eq!(forms.len(), 3);
}

#[test]
fn bbox_from_rle_inverts_the_gt_derivation() {
    // Build a rectangle mask, derive its RLE via gt::derive, then re-derive the
    // box from the RLE and require it matches — the audit tightness check.
    let (w, h) = (40usize, 30usize);
    let mut instance = vec![0u32; w * h];
    for y in 6..=15 {
        for x in 8..=20 {
            instance[y * w + x] = OBJECT_INSTANCE_ID_BASE;
        }
    }
    let d = gt::derive::derive_from_instance(&instance, w, h, OBJECT_INSTANCE_ID_BASE).unwrap();
    let counts: Vec<u64> = d.rle.counts.iter().map(|&c| c as u64).collect();
    let re = bbox_from_rle(&counts, h, w);
    assert_eq!(re, d.bbox_tight);
    assert_eq!(re, [8.0, 6.0, 13.0, 10.0]);
    // Empty mask → degenerate box.
    assert_eq!(bbox_from_rle(&[(w * h) as u64], h, w), [0.0, 0.0, 0.0, 0.0]);
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mira_cm6_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// End-to-end: render a zero-asset procedural scenario, then verify the delivered
/// COCO + extras + manifest and that `audit`/`inspect` recompute clean.
#[test]
fn zero_asset_render_then_audit_and_inspect() {
    let out = tmpdir("render");
    let spec = out.join("smoke.json");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(&spec, valid_scenario_json(5.0, 96, 72)).unwrap();

    let opts = Opts {
        json: true,
        assets_root: PathBuf::from("assets"),
        cache_dir: PathBuf::from(".cache/hdri"),
        out_root: Some(out.clone()),
        run_id: Some("run".into()),
        positional: vec![spec.to_string_lossy().into()],
    };
    render(&opts, false).expect("procedural render succeeds with zero external assets");

    let run_dir = out.join("run");
    assert!(run_dir.join("images/000000.png").exists(), "display PNG written");
    assert!(run_dir.join("manifest.json").exists(), "kernel manifest written");

    // COCO: one image, one annotation, a drone category.
    let ann: Value =
        serde_json::from_str(&std::fs::read_to_string(run_dir.join("annotations.json")).unwrap())
            .unwrap();
    assert_eq!(ann["images"].as_array().unwrap().len(), 1);
    assert_eq!(ann["annotations"].as_array().unwrap().len(), 1);

    // Extras: full 3D GT for the object every frame.
    let ex: Value =
        serde_json::from_str(&std::fs::read_to_string(run_dir.join("extras/000000.json")).unwrap())
            .unwrap();
    assert!(ex["camera"]["convention"].as_str().unwrap().contains("left-handed"));
    assert_eq!(ex["camera"]["intrinsics"]["width"], 96);
    let o = &ex["objects"][0];
    assert!(o["world_pos_m"].is_array());
    assert!(o["range_m"].as_f64().unwrap() > 0.0);
    assert!(o["velocity_mps"].is_array());

    // Audit: manifest hash ok + every box tight vs its delivered mask.
    let (report, ok) = audit_run_dir(&run_dir).unwrap();
    assert!(ok, "fresh render audits clean: {report:#}");
    assert_eq!(report["checks"]["manifest_hash"]["status"], "ok");
    assert_eq!(report["checks"]["bbox_tightness"]["status"], "ok");

    // Inspect (run dir): reads manifest + GT, no re-render.
    let ins = inspect_run_dir(&run_dir).unwrap();
    assert_eq!(ins["source"], "run_dir");
    assert_eq!(ins["frame_count"], 1);
    assert_eq!(ins["radiometric"], false);
    assert_eq!(ins["seed_tree"]["root_seed"], 42);
    assert!(ins["targets"].as_array().unwrap().len() == 1);

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn audit_flags_a_tampered_box() {
    let out = tmpdir("tamper_box");
    let spec = out.join("s.json");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(&spec, valid_scenario_json(5.0, 96, 72)).unwrap();
    let opts = Opts {
        json: true,
        assets_root: PathBuf::from("assets"),
        cache_dir: PathBuf::from(".cache/hdri"),
        out_root: Some(out.clone()),
        run_id: Some("run".into()),
        positional: vec![spec.to_string_lossy().into()],
    };
    render(&opts, false).unwrap();
    let run_dir = out.join("run");

    // Corrupt the first box so it no longer matches its mask.
    let ann_path = run_dir.join("annotations.json");
    let mut ann: Value = serde_json::from_str(&std::fs::read_to_string(&ann_path).unwrap()).unwrap();
    ann["annotations"][0]["bbox"] = json!([1.0, 1.0, 999.0, 999.0]);
    std::fs::write(&ann_path, serde_json::to_string(&ann).unwrap()).unwrap();

    let (report, ok) = audit_run_dir(&run_dir).unwrap();
    assert!(!ok, "a tampered box must fail the audit");
    assert_eq!(report["checks"]["bbox_tightness"]["status"], "fail");
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn audit_flags_a_tampered_manifest() {
    let out = tmpdir("tamper_manifest");
    let spec = out.join("s.json");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(&spec, valid_scenario_json(5.0, 96, 72)).unwrap();
    let opts = Opts {
        json: true,
        assets_root: PathBuf::from("assets"),
        cache_dir: PathBuf::from(".cache/hdri"),
        out_root: Some(out.clone()),
        run_id: Some("run".into()),
        positional: vec![spec.to_string_lossy().into()],
    };
    render(&opts, false).unwrap();
    let run_dir = out.join("run");

    // Tamper a hashed field of the manifest.
    let mpath = run_dir.join("manifest.json");
    let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&mpath).unwrap()).unwrap();
    m["root_seed"] = json!(999999);
    std::fs::write(&mpath, serde_json::to_string(&m).unwrap()).unwrap();

    let (report, ok) = audit_run_dir(&run_dir).unwrap();
    assert!(!ok, "a tampered manifest must fail the audit");
    assert_eq!(report["checks"]["manifest_hash"]["status"], "mismatch");
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn inspect_scenario_estimates_pixel_size() {
    let out = tmpdir("inspect_spec");
    std::fs::create_dir_all(&out).unwrap();
    let spec = out.join("s.json");
    std::fs::write(&spec, valid_scenario_json(20.0, 1920, 1080)).unwrap();
    let opts = Opts {
        json: true,
        assets_root: PathBuf::from("assets"),
        cache_dir: PathBuf::from(".cache/hdri"),
        out_root: None,
        run_id: None,
        positional: vec![spec.to_string_lossy().into()],
    };
    let rep = inspect_scenario(&opts, &spec.to_string_lossy()).unwrap();
    assert_eq!(rep["source"], "scenario");
    let t = &rep["targets"][0];
    assert_eq!(t["estimated"], true);
    let px = t["px_size"][0].as_f64().unwrap();
    assert!(px > 0.0 && px < 1080.0, "estimated px size in range: {px}");
    assert!((t["range_m"].as_f64().unwrap() - 20.0).abs() < 0.5);
    let _ = std::fs::remove_dir_all(&out);
}

fn opts_for(out: &Path, run_id: &str, spec: &Path) -> Opts {
    Opts {
        json: true,
        assets_root: PathBuf::from("assets"),
        cache_dir: PathBuf::from(".cache/hdri"),
        out_root: Some(out.to_path_buf()),
        run_id: Some(run_id.into()),
        positional: vec![spec.to_string_lossy().into()],
    }
}

/// Finding #3: the preview frame cap must bound the *total* delivered frames even
/// when a single clip is longer than the cap (previously `frames_per_iter` was
/// never truncated, so a clip_length>8 clip rendered in full in preview).
#[test]
fn preview_caps_total_frames_within_a_long_clip() {
    let out = tmpdir("preview_cap");
    std::fs::create_dir_all(&out).unwrap();
    let spec = out.join("s.json");
    // One clip, longer than the 8-frame preview cap.
    let clip_len = PREVIEW_MAX_FRAMES + 12;
    let jsonc = format!(
        r#"{{
          "name": "cap-test", "seed": 42,
          "output": {{ "mode": "clips", "count": 3, "clip_length": {clip_len}, "fps": 30, "width": 96, "height": 72 }},
          "assets": {{ "drone": {{ "source": "procedural", "procgen_seed": 7 }} }},
          "sky": {{ "source": "procedural", "exposure_ev": {{ "fixed": 12.5 }} }},
          "camera": {{ "position_m": [0.0,2.0,-3.0], "pitch_up_deg": {{"fixed":0.0}}, "yaw_deg": {{"fixed":0.0}}, "vfov_deg": {{"fixed":35.0}} }},
          "object": {{ "class": "drone", "is_target": true, "range_m": {{"fixed": 8.0}} }},
          "sensor": {{ "f_number": {{"fixed": 5.6}} }}
        }}"#
    );
    std::fs::write(&spec, jsonc).unwrap();
    render(&opts_for(&out, "run", &spec), true).unwrap(); // preview

    let run_dir = out.join("run");
    let n = std::fs::read_dir(run_dir.join("images")).unwrap().count();
    assert!(
        n <= PREVIEW_MAX_FRAMES,
        "preview wrote {n} frames of a clip_length={clip_len} clip; cap is {PREVIEW_MAX_FRAMES}"
    );
    // The COCO metadata must describe exactly the frames on disk (register_video
    // reads the same clamped per-clip count).
    let ann: Value =
        serde_json::from_str(&std::fs::read_to_string(run_dir.join("annotations.json")).unwrap())
            .unwrap();
    assert_eq!(ann["images"].as_array().unwrap().len(), n, "coco images == files");
    let claimed: i64 = ann["videos"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["frame_count"].as_i64().unwrap())
        .sum();
    assert_eq!(claimed as usize, n, "video frame_count matches written frames");
    let _ = std::fs::remove_dir_all(&out);
}

/// Finding #2: the flagship `render` verb must run the SensorModel over the
/// delivered bytes — a real lens PSF must reach the pixels, while the
/// v1-equivalence config (no lens / sigma 0) stays a byte-exact passthrough so
/// the regression goldens are undisturbed.
#[test]
fn render_applies_the_sensor_model() {
    let out = tmpdir("sensor_apply");
    std::fs::create_dir_all(&out).unwrap();
    let render_png = |psf_frag: &str, id: &str| -> Vec<u8> {
        let spec = out.join(format!("{id}.json"));
        let jsonc = format!(
            r#"{{
              "name": "psf-test", "seed": 42,
              "output": {{ "mode": "stills", "count": 1, "fps": 30, "width": 128, "height": 96 }},
              "assets": {{ "drone": {{ "source": "procedural", "procgen_seed": 7 }} }},
              "sky": {{ "source": "procedural", "exposure_ev": {{ "fixed": 12.5 }} }},
              "camera": {{ "position_m": [0.0,2.0,-3.0], "pitch_up_deg": {{"fixed":0.0}}, "yaw_deg": {{"fixed":0.0}}, "vfov_deg": {{"fixed":35.0}} }},
              "object": {{ "class": "drone", "is_target": true, "range_m": {{"fixed": 8.0}} }},
              "sensor": {{ "f_number": {{"fixed": 5.6}}{psf_frag} }}
            }}"#
        );
        std::fs::write(&spec, jsonc).unwrap();
        render(&opts_for(&out, id, &spec), false).unwrap();
        std::fs::read(out.join(id).join("images/000000.png")).unwrap()
    };

    let identity = render_png("", "identity");
    let zero_psf = render_png(r#", "psf": {"kind":"gaussian","sigma_px":{"fixed":0.0}}"#, "zero");
    let blurred = render_png(r#", "psf": {"kind":"gaussian","sigma_px":{"fixed":2.5}}"#, "blur");

    assert_eq!(identity, zero_psf, "sigma=0 lens PSF must be byte-identical to no PSF (passthrough)");
    assert_ne!(identity, blurred, "a non-trivial lens PSF must change the delivered image");
    let _ = std::fs::remove_dir_all(&out);
}
