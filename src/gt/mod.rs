//! Ground-truth engine (the minimal core CM5, P0 §4.4 / WS6 full + sliver b).
//!
//! One derivation pass turns render products into labels: tight boxes + RLE
//! masks + per-object 3D state (world position, range, velocity) and per-frame
//! camera state (intrinsics K + extrinsics `world_from_camera`). Format-specific
//! writers ([`crate::writers`]) are thin adapters over these types — the label
//! is derived **once**, here, and never re-derived by a writer.
//!
//! The v1 analytic-square/SCR-disc bbox bug is *structurally* gone: there is no
//! code path from an analytic size to a label. Every box and area in
//! [`ObjectAnn`] is produced by [`derive`] from the packed 1-bit instance mask
//! (D18) or the full instance buffer — never from a projected radius.

pub mod derive;

use crate::mathx::{basis, DEG2RAD};
use crate::scene::FrameScene;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Semantic class of a labelled object. the minimal core renders drones only; the enum
/// is the interface commitment for P2's semantic layer and P3's distractors.
/// Completed by: the structures-and-difficulty milestone (semantic GT), the dynamics-and-distractors milestone (distractors).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Drone,
    Bird,
    Person,
    Vehicle,
    Unknown,
}

impl Class {
    pub fn as_str(self) -> &'static str {
        match self {
            Class::Drone => "drone",
            Class::Bird => "bird",
            Class::Person => "person",
            Class::Vehicle => "vehicle",
            Class::Unknown => "unknown",
        }
    }
}

/// A 3×3 pinhole camera intrinsics matrix, stored as its non-trivial entries
/// (square-pixel focal length + principal point) plus the image dimensions the
/// projection was defined against. Serialized flat for the extras schema.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct K3x3 {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub width: usize,
    pub height: usize,
}

impl K3x3 {
    /// Pinhole intrinsics for a vertical-FOV camera with square pixels and a
    /// centred principal point (the mira convention; matches the renderer's
    /// projection in `render.rs`/`mathx::basis`).
    pub fn from_vfov(vfov_deg: f32, width: usize, height: usize) -> Self {
        let f = (height as f32 * 0.5) / (vfov_deg * DEG2RAD * 0.5).tan();
        K3x3 {
            fx: f,
            fy: f,
            cx: width as f32 * 0.5,
            cy: height as f32 * 0.5,
            width,
            height,
        }
    }

    /// Row-major 3×3 matrix (for consumers that want the dense form; the
    /// COCO/extras writers use the flat fx/fy/cx/cy form).
    #[allow(dead_code)]
    pub fn matrix(&self) -> [[f32; 3]; 3] {
        [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
    }
}

/// A rigid pose: rotation quaternion + translation, in the **mira world
/// convention** (left-handed, +Y up, +Z forward — P0 §4.0). `world_from_camera`
/// maps a point expressed in camera space to world space:
/// `p_world = translation + rotation · p_camera`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    /// Quaternion `[x, y, z, w]`.
    pub quaternion: [f32; 4],
    /// Translation `[x, y, z]` in metres.
    pub translation: [f32; 3],
}

impl Pose {
    pub fn new(rotation: Quat, translation: Vec3) -> Self {
        Pose {
            quaternion: [rotation.x, rotation.y, rotation.z, rotation.w],
            translation: [translation.x, translation.y, translation.z],
        }
    }
}

/// COCO uncompressed RLE (column-major runs, leading background run; size = [h, w]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rle {
    pub counts: Vec<u32>,
    pub size: [usize; 2],
}

/// Micro-motion signature metadata (rotor flicker, wingbeat, gait). Seam only —
/// always `None` in the minimal core; the temporal micro-motion difference becomes a
/// first-class label in P3.
/// Completed by: the dynamics-and-distractors milestone (micro-motion GT metadata).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicroMotion {
    pub kind: String,
    pub rate_hz: f32,
}

/// Per-frame metadata: camera intrinsics + extrinsics + timing + dimensions.
/// The 3D-GT sliver (the minimal core §3.2): `intrinsics` + `world_from_camera` let any
/// consumer close the detection→3D loop in closed form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameMeta {
    /// Global frame number (monotonic over the whole run).
    pub frame_no: i32,
    /// Sequence / clip index this frame belongs to.
    pub sequence_id: i32,
    /// Frame index within its sequence.
    pub frame_index_in_sequence: i32,
    /// Video id (Some for clip frames referenced by an mp4; None for stills).
    pub video_id: Option<i32>,
    /// Simulation time of the frame [s].
    pub t_s: f32,
    pub width: usize,
    pub height: usize,
    pub intrinsics: K3x3,
    /// Camera extrinsics: camera-space → world-space (P0 §4.0 LH convention).
    pub world_from_camera: Pose,
}

impl FrameMeta {
    /// Build per-frame metadata from a rendered scene.
    #[allow(clippy::too_many_arguments)]
    pub fn from_scene(
        scene: &FrameScene,
        frame_no: i32,
        sequence_id: i32,
        frame_index_in_sequence: i32,
        video_id: Option<i32>,
        t_s: f32,
        width: usize,
        height: usize,
    ) -> Self {
        FrameMeta {
            frame_no,
            sequence_id,
            frame_index_in_sequence,
            video_id,
            t_s,
            width,
            height,
            intrinsics: K3x3::from_vfov(scene.camera.vfov_deg, width, height),
            world_from_camera: Pose::new(scene.camera.rotation, scene.camera.position),
        }
    }
}

/// Ground truth for one object in one frame. Every geometric field
/// (`bbox_tight`, `mask_rle`, `px_area`) is derived from the delivered mask —
/// never analytic (the v1 bug is unrepresentable here).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectAnn {
    pub id: u32,
    pub class: Class,
    pub is_target: bool,
    /// Tight bounding box `[x, y, w, h]` from the instance mask.
    pub bbox_tight: [f32; 4],
    pub mask_rle: Rle,
    /// Foreground pixel count.
    pub px_area: f32,
    /// Measured signal-to-clutter ratio on delivered DN (None until measured).
    pub scr_measured: Option<f32>,
    /// 0.0 in the minimal core. P1 populates for environment occluders (flagged); P2
    /// completes with object–object occlusion.
    /// Completed by: the owned-world milestone, the structures-and-difficulty milestone.
    pub occlusion_fraction: f32,
    /// Object world position [m] (3D-GT sliver, the minimal core §3.2).
    pub world_pos_m: [f32; 3],
    pub range_m: f32,
    /// Object world velocity [m/s] (P0 §4.4 `velocity_mps: Vec3` — non-optional).
    /// Analytically derived from the trajectory model for every frame, including
    /// frame 0 and single-frame stills (a static object is honest zero, never
    /// null); the v1 finite-difference-across-frames gap is structurally gone.
    pub velocity_mps: [f32; 3],
    /// `None` until P3 (micro-motion GT).
    pub micro_motion: Option<MicroMotion>,
}

/// A full frame of ground truth: per-frame metadata + one entry per visible
/// object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Annotations {
    pub frame: FrameMeta,
    pub objects: Vec<ObjectAnn>,
}

/// Project a world point onto the image plane → top-origin pixel coords +
/// visibility (2 = in-frame, 1 = out/behind). The single projection site for
/// keypoint-style GT; unused until a label consumes projected points (the
/// delivered-pixels boxes/masks never project — they are derived from bytes).
/// Completed by: the structures-and-difficulty milestone (P2 GT extensions).
#[allow(dead_code)]
pub fn project_to_screen(scene: &FrameScene, w: usize, h: usize, p: Vec3) -> (f64, f64, i32) {
    let (right, up, forward) = basis(scene.camera.rotation);
    let rel = p - scene.camera.position;
    let (cx, cy, cz) = (rel.dot(right), rel.dot(up), rel.dot(forward));
    let vfov = scene.camera.vfov_deg * DEG2RAD;
    let m11 = 1.0 / (vfov * 0.5).tan();
    let m00 = m11 / scene.camera.aspect;
    if cz <= 0.0 {
        return (0.0, 0.0, 1);
    }
    let ndc_x = m00 * cx / cz;
    let ndc_y = m11 * cy / cz;
    let px = (ndc_x as f64 + 1.0) * 0.5 * w as f64;
    let py = (1.0 - (ndc_y as f64 + 1.0) * 0.5) * h as f64;
    let vis = if px < 0.0 || px > w as f64 || py < 0.0 || py > h as f64 { 1 } else { 2 };
    (px, py, vis)
}
