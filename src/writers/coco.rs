//! COCO writer (P0 §4.4 / D18). A thin adapter over [`crate::gt::Annotations`]:
//! every box and RLE it emits was derived once in [`crate::gt::derive`] — this
//! writer never computes geometry. Emits `annotations.json`
//! (images / annotations / categories / videos), `metrics.json`, and the run
//! `manifest.json`. Image *pixels* are the [`super::frames::FrameWriter`]'s job;
//! this writer only records `file_name` references (shared naming via
//! [`image_file_name`]).

use super::{BandFrames, Writer, WriterError, WriterResult, SCHEMA_VERSION};
use crate::gt::Annotations;
use crate::kernel::manifest::{RunManifest, WriterOutput};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Canonical per-frame image file name (shared with [`super::frames`] so the
/// COCO `file_name` and the PNG on disk always agree).
pub fn image_file_name(frame_no: i32) -> String {
    format!("images/{frame_no:06}.png")
}

pub struct CocoWriter {
    run_dir: PathBuf,
    images: Vec<Value>,
    annotations: Vec<Value>,
    videos: Vec<Value>,
    /// class name → category id.
    categories: HashMap<String, u32>,
    /// (video_id, object id) → track id.
    track_ids: HashMap<(i32, u32), u32>,
    next_track: u32,
    next_ann: u32,
    manifest: Option<RunManifest>,
    /// External image file names (e.g. mp4-referenced clip frames) keyed by
    /// frame number; when absent the still-image name is used.
    frame_names: HashMap<i32, String>,
}

impl CocoWriter {
    pub fn new(run_dir: impl Into<PathBuf>) -> Self {
        CocoWriter {
            run_dir: run_dir.into(),
            images: Vec::new(),
            annotations: Vec::new(),
            videos: Vec::new(),
            categories: HashMap::new(),
            track_ids: HashMap::new(),
            next_track: 0,
            next_ann: 0,
            manifest: None,
            frame_names: HashMap::new(),
        }
    }

    /// Register a clip so its frames can carry `video_id` + track continuity.
    pub fn register_video(&mut self, video_id: i32, frame_count: i32, fps: f32) {
        self.videos.push(json!({
            "id": video_id,
            "frame_count": frame_count,
            "fps": fps,
        }));
    }

    /// Override the image file name for a frame (e.g. an mp4-embedded frame that
    /// has no standalone PNG). Must be called before [`Writer::frame`].
    pub fn set_frame_name(&mut self, frame_no: i32, name: impl Into<String>) {
        self.frame_names.insert(frame_no, name.into());
    }

    fn category_id(&mut self, class_name: &str) -> u32 {
        let next = self.categories.len() as u32;
        *self.categories.entry(class_name.to_string()).or_insert(next)
    }
}

impl Writer for CocoWriter {
    fn begin(&mut self, run: &RunManifest) -> WriterResult<()> {
        std::fs::create_dir_all(&self.run_dir)?;
        std::fs::create_dir_all(self.run_dir.join("images"))?;
        self.manifest = Some(run.clone());
        Ok(())
    }

    fn frame(&mut self, ann: &Annotations, frames: &BandFrames) -> WriterResult<()> {
        let fm = &ann.frame;
        if (fm.width, fm.height) != (frames.width, frames.height) {
            return Err(WriterError::DimMismatch {
                expected: (fm.width, fm.height),
                got: (frames.width, frames.height),
            });
        }
        let k = &fm.intrinsics;
        let pose = &fm.world_from_camera;
        let file_name = self
            .frame_names
            .get(&fm.frame_no)
            .cloned()
            .unwrap_or_else(|| image_file_name(fm.frame_no));
        self.images.push(json!({
            "id": fm.frame_no,
            "file_name": file_name,
            "width": fm.width,
            "height": fm.height,
            "sequence_id": fm.sequence_id.to_string(),
            "frame_index_in_sequence": fm.frame_index_in_sequence,
            "video_id": fm.video_id,
            "timestamp": fm.t_s,
            "intrinsics": {
                "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
                "width": k.width, "height": k.height,
            },
            "world_from_camera": {
                "quaternion": pose.quaternion,
                "translation": pose.translation,
            },
        }));

        for obj in &ann.objects {
            let cat = self.category_id(obj.class.as_str());
            let vid = fm.video_id.unwrap_or(-1);
            let track = *self.track_ids.entry((vid, obj.id)).or_insert_with(|| {
                let t = self.next_track;
                self.next_track += 1;
                t
            });
            self.annotations.push(json!({
                "id": self.next_ann,
                "image_id": fm.frame_no,
                "category_id": cat,
                "bbox": obj.bbox_tight,
                "area": obj.px_area,
                "iscrowd": 0,
                "segmentation": { "counts": obj.mask_rle.counts, "size": obj.mask_rle.size },
                "track_id": if fm.video_id.is_some() { json!(track) } else { Value::Null },
                "extras": {
                    "is_target": obj.is_target,
                    "world_pos_m": obj.world_pos_m,
                    "range_m": obj.range_m,
                    "velocity_mps": obj.velocity_mps,
                    "occlusion_fraction": obj.occlusion_fraction,
                    "scr_measured": obj.scr_measured,
                    "micro_motion": obj.micro_motion,
                },
            }));
            self.next_ann += 1;
        }
        Ok(())
    }

    fn finish(mut self: Box<Self>) -> WriterResult<()> {
        let categories: Vec<Value> = {
            let mut v: Vec<(&String, &u32)> = self.categories.iter().collect();
            v.sort_by_key(|(_, id)| **id);
            v.into_iter()
                .map(|(name, id)| json!({"id": id, "name": name, "supercategory": "object"}))
                .collect()
        };
        let annotations_file = json!({
            "schema_version": SCHEMA_VERSION,
            "images": self.images,
            "annotations": self.annotations,
            "categories": categories,
            "videos": self.videos,
        });
        write_json(&self.run_dir.join("annotations.json"), &annotations_file)?;

        let metrics = json!({
            "frame_count": self.images.len(),
            "annotation_count": self.annotations.len(),
            "clip_count": self.videos.len(),
        });
        write_json(&self.run_dir.join("metrics.json"), &metrics)?;

        // Write the run manifest (with our outputs recorded) atomically at run end.
        if let Some(mut manifest) = self.manifest.take() {
            manifest.outputs.push(WriterOutput {
                format: "coco".into(),
                path: "annotations.json".into(),
                content_hash: None,
            });
            manifest
                .write(&self.run_dir)
                .map_err(|e| WriterError::Other(format!("manifest write: {e}")))?;
        }
        Ok(())
    }
}

fn write_json(path: &Path, v: &Value) -> WriterResult<()> {
    let s = serde_json::to_string_pretty(v).map_err(|e| WriterError::Other(e.to_string()))?;
    std::fs::write(path, s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gt::{Annotations, Class, FrameMeta, K3x3, ObjectAnn, Pose, Rle};
    use crate::kernel::clock::SimClock;

    fn ann(frame_no: i32, w: usize, h: usize) -> Annotations {
        Annotations {
            frame: FrameMeta {
                frame_no,
                sequence_id: 0,
                frame_index_in_sequence: frame_no,
                video_id: None,
                t_s: frame_no as f32 / 30.0,
                width: w,
                height: h,
                intrinsics: K3x3::from_vfov(60.0, w, h),
                world_from_camera: Pose {
                    quaternion: [0.0, 0.0, 0.0, 1.0],
                    translation: [0.0, 2.0, -3.0],
                },
            },
            objects: vec![ObjectAnn {
                id: 2,
                class: Class::Drone,
                is_target: true,
                bbox_tight: [10.0, 7.0, 5.0, 3.0],
                mask_rle: Rle { counts: vec![100, 15, 200], size: [h, w] },
                px_area: 15.0,
                scr_measured: None,
                occlusion_fraction: 0.0,
                world_pos_m: [1.0, 2.0, 27.0],
                range_m: 30.0,
                velocity_mps: [0.1, 0.0, -0.2],
                micro_motion: None,
            }],
        }
    }

    #[test]
    fn writes_coco_with_3d_extras() {
        let dir = std::env::temp_dir().join(format!("mira_coco_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = Box::new(CocoWriter::new(&dir));
        let manifest = RunManifest::new(42, "spec-hash", SimClock::from_fps(30).unwrap());
        w.begin(&manifest).unwrap();
        let frames = BandFrames::display(64, 48, vec![0u8; 64 * 48 * 3]);
        w.frame(&ann(0, 64, 48), &frames).unwrap();
        w.finish().unwrap();

        let text = std::fs::read_to_string(dir.join("annotations.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let img = &v["images"][0];
        assert_eq!(img["intrinsics"]["width"], 64);
        assert_eq!(img["world_from_camera"]["translation"][2], -3.0);
        let a = &v["annotations"][0];
        assert_eq!(a["bbox"], json!([10.0, 7.0, 5.0, 3.0]));
        assert_eq!(a["area"], 15.0);
        assert_eq!(a["extras"]["world_pos_m"], json!([1.0, 2.0, 27.0]));
        assert_eq!(a["extras"]["range_m"], 30.0);
        assert!(a["extras"]["velocity_mps"].is_array());
        // Manifest was written.
        assert!(dir.join("manifest.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dim_mismatch_is_loud() {
        let dir = std::env::temp_dir().join(format!("mira_coco_dim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = Box::new(CocoWriter::new(&dir));
        let manifest = RunManifest::new(1, "s", SimClock::from_fps(30).unwrap());
        w.begin(&manifest).unwrap();
        let frames = BandFrames::display(32, 32, vec![0u8; 32 * 32 * 3]);
        let err = w.frame(&ann(0, 64, 48), &frames).unwrap_err();
        assert!(matches!(err, WriterError::DimMismatch { .. }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
