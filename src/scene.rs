//! Per-frame scene state, resolved from the sampled scenario.

use glam::{Quat, Vec3};

/// Default camera world position when the scenario does not set one.
pub const CAMERA_POSITION: Vec3 = Vec3::new(0.0, 2.0, -3.0);
pub const FAR_PLANE: f32 = 1000.0;

pub struct CameraState {
    pub position: Vec3,
    pub rotation: Quat,
    pub vfov_deg: f32,
    pub aspect: f32,
    pub iso: f32,
    pub shutter_sec: f32,
    pub aperture: f32,
}

pub struct DroneState {
    pub position: Vec3,
    pub rotation: Quat,
    /// HDRP `_BaseColor` property-block tint (multiplies the base color map).
    pub albedo_tint: Vec3,
    pub metallic_override: Option<f32>,
    pub roughness_override: Option<f32>,
}

pub struct SkyState {
    pub hdri_slug: String,
    pub exposure_ev: f32,
    /// Sun forward direction (from sun toward scene), the mira convention.
    pub sun_forward: Vec3,
    pub sun_intensity_lux: f32,
    pub sun_color_temperature_k: f32,
}

pub struct HazeState {
    /// HDRP fog meanFreePath in metres. f32::INFINITY = no haze.
    pub mean_free_path_m: f32,
}

pub struct PostState {
    pub bloom_intensity: f32,
    pub vignette_intensity: f32,
    pub film_grain_intensity: f32,
    pub hue_shift_deg: f32,
    pub saturation_delta: f32,
    pub contrast_delta: f32,
}

pub struct FrameScene {
    pub iteration: i32,
    pub camera: CameraState,
    pub drone: DroneState,
    pub sky: SkyState,
    pub haze: HazeState,
    pub post: PostState,
}

impl FrameScene {
    pub fn new(iteration: i32, aspect: f32) -> Self {
        FrameScene {
            iteration,
            camera: CameraState {
                position: CAMERA_POSITION,
                rotation: Quat::IDENTITY,
                vfov_deg: 60.0,
                aspect,
                iso: 200.0,
                shutter_sec: 1.0 / 200.0,
                aperture: 8.0,
            },
            drone: DroneState {
                position: Vec3::new(0.0, 2.0, 27.0),
                rotation: Quat::IDENTITY,
                albedo_tint: Vec3::ONE,
                metallic_override: None,
                roughness_override: None,
            },
            sky: SkyState {
                hdri_slug: String::new(),
                exposure_ev: 13.0,
                sun_forward: Vec3::new(0.0, -1.0, 0.0),
                sun_intensity_lux: 70_000.0,
                sun_color_temperature_k: 5500.0,
            },
            haze: HazeState { mean_free_path_m: f32::INFINITY },
            post: PostState {
                bloom_intensity: 0.0,
                vignette_intensity: 0.0,
                film_grain_intensity: 0.0,
                hue_shift_deg: 0.0,
                saturation_delta: 0.0,
                contrast_delta: 0.0,
            },
        }
    }
}
