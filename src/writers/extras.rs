//! Extras sidecar writer — the full 3D ground-truth stream (the minimal core §3.2).
//!
//! One JSON per frame under `extras/{frame:06}.json`, carrying everything a
//! consumer needs to close the detection→3D loop in closed form: the camera
//! intrinsics **K**, the camera extrinsics `world_from_camera` (P0 §4.0
//! left-handed, +Y up, +Z forward — "the mira convention"), and, per object,
//! the world position [m], range [m], and velocity [m/s]. `occlusion_fraction`
//! is 0.0 and `micro_motion` is null in the minimal core (P1/P3 seams).
//!
//! The on-disk shape is documented by `docs/schema/extras.v0.json`; this writer
//! is its producer of record.

use super::{BandFrames, Writer, WriterError, WriterResult, SCHEMA_VERSION};
use crate::gt::Annotations;
use crate::kernel::manifest::RunManifest;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The world convention string stamped into every extras sidecar so a consumer
/// never has to guess the handedness of `world_from_camera`.
pub const WORLD_CONVENTION: &str = "left-handed, +Y up, +Z forward (the mira convention)";

pub struct ExtrasWriter {
    run_dir: PathBuf,
}

impl ExtrasWriter {
    pub fn new(run_dir: impl Into<PathBuf>) -> Self {
        ExtrasWriter { run_dir: run_dir.into() }
    }

    /// The JSON document for one frame (also used by the batch bridge).
    pub fn frame_json(ann: &Annotations) -> Value {
        let fm = &ann.frame;
        let k = &fm.intrinsics;
        let pose = &fm.world_from_camera;
        let objects: Vec<Value> = ann
            .objects
            .iter()
            .map(|o| {
                json!({
                    "id": o.id,
                    "class": o.class.as_str(),
                    "is_target": o.is_target,
                    "world_pos_m": o.world_pos_m,
                    "range_m": o.range_m,
                    "velocity_mps": o.velocity_mps,
                    "bbox_tight": o.bbox_tight,
                    "px_area": o.px_area,
                    "scr_measured": o.scr_measured,
                    "occlusion_fraction": o.occlusion_fraction,
                    "micro_motion": o.micro_motion,
                })
            })
            .collect();
        json!({
            "schema_version": SCHEMA_VERSION,
            "frame": fm.frame_no,
            "sequence": fm.sequence_id,
            "frame_index_in_sequence": fm.frame_index_in_sequence,
            "video_id": fm.video_id,
            "t_s": fm.t_s,
            "camera": {
                "convention": WORLD_CONVENTION,
                "intrinsics": {
                    "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
                    "width": k.width, "height": k.height,
                },
                "world_from_camera": {
                    "quaternion": pose.quaternion,
                    "translation": pose.translation,
                },
            },
            "objects": objects,
        })
    }
}

impl Writer for ExtrasWriter {
    fn begin(&mut self, _run: &RunManifest) -> WriterResult<()> {
        std::fs::create_dir_all(self.run_dir.join("extras"))?;
        Ok(())
    }

    fn frame(&mut self, ann: &Annotations, _frames: &BandFrames) -> WriterResult<()> {
        let doc = Self::frame_json(ann);
        let path = self.run_dir.join(format!("extras/{:06}.json", ann.frame.frame_no));
        let s = serde_json::to_string_pretty(&doc).map_err(|e| WriterError::Other(e.to_string()))?;
        std::fs::write(path, s)?;
        Ok(())
    }

    fn finish(self: Box<Self>) -> WriterResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gt::{Annotations, Class, FrameMeta, K3x3, ObjectAnn, Pose, Rle};

    fn ann() -> Annotations {
        Annotations {
            frame: FrameMeta {
                frame_no: 5,
                sequence_id: 1,
                frame_index_in_sequence: 2,
                video_id: Some(1),
                t_s: 0.1,
                width: 128,
                height: 96,
                intrinsics: K3x3::from_vfov(50.0, 128, 96),
                world_from_camera: Pose {
                    quaternion: [0.0, 0.1, 0.0, 0.995],
                    translation: [0.0, 2.0, -3.0],
                },
            },
            objects: vec![ObjectAnn {
                id: 2,
                class: Class::Drone,
                is_target: true,
                bbox_tight: [1.0, 2.0, 3.0, 4.0],
                mask_rle: Rle { counts: vec![0, 12], size: [96, 128] },
                px_area: 12.0,
                scr_measured: Some(3.5),
                occlusion_fraction: 0.0,
                world_pos_m: [5.0, 6.0, 40.0],
                range_m: 41.0,
                velocity_mps: [1.0, 0.0, -2.0],
                micro_motion: None,
            }],
        }
    }

    #[test]
    fn sidecar_carries_full_3d_gt() {
        let dir = std::env::temp_dir().join(format!("mira_extras_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = Box::new(ExtrasWriter::new(&dir));
        let m = RunManifest::new(1, "s", crate::kernel::clock::SimClock::from_fps(30).unwrap());
        w.begin(&m).unwrap();
        let frames = BandFrames::display(128, 96, vec![0u8; 128 * 96 * 3]);
        w.frame(&ann(), &frames).unwrap();
        w.finish().unwrap();

        let text = std::fs::read_to_string(dir.join("extras/000005.json")).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["camera"]["intrinsics"]["width"], 128);
        assert!(v["camera"]["convention"].as_str().unwrap().contains("left-handed"));
        assert_eq!(v["camera"]["world_from_camera"]["translation"][1], 2.0);
        let o = &v["objects"][0];
        assert_eq!(o["world_pos_m"], json!([5.0, 6.0, 40.0]));
        assert_eq!(o["range_m"], 41.0);
        assert_eq!(o["velocity_mps"], json!([1.0, 0.0, -2.0]));
        assert_eq!(o["occlusion_fraction"], 0.0);
        assert!(o["micro_motion"].is_null());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
