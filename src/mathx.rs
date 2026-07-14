//! Math helpers on top of glam for the mira convention: left-handed world,
//! +Y up, +Z forward, quaternions stored (x, y, z, w), and
//! `quat_euler_lh(x, y, z)` = Qy * Qx * Qz.

use glam::{Quat, Vec2, Vec3};

pub const DEG2RAD: f32 = std::f32::consts::PI / 180.0;

/// Left-handed Euler rotation (x_deg, y_deg, z_deg), composed Qy * Qx * Qz.
pub fn quat_euler_lh(x_deg: f32, y_deg: f32, z_deg: f32) -> Quat {
    let qx = Quat::from_axis_angle(Vec3::X, x_deg * DEG2RAD);
    let qy = Quat::from_axis_angle(Vec3::Y, y_deg * DEG2RAD);
    let qz = Quat::from_axis_angle(Vec3::Z, z_deg * DEG2RAD);
    qy * qx * qz
}

/// Orthonormal camera basis from a rotation: (right, up, forward).
pub fn basis(rot: Quat) -> (Vec3, Vec3, Vec3) {
    (rot * Vec3::X, rot * Vec3::Y, rot * Vec3::Z)
}

/// World-referenced aim from `from` toward `to`: `(yaw_deg, pitch_up_deg, range_m)`.
///
/// `yaw = atan2(dx, dz)` (left-handed heading: +Z forward, +X right),
/// `pitch_up = atan2(dy, hypot(dx, dz))` (positive => look up),
/// `range = |d|`. To point a camera here, apply
/// `quat_euler_lh(-pitch_up, yaw, 0)` (note the negated pitch). The single
/// aim-inversion site: the trajectory/platform paths (P3 closed loop) consume
/// this rather than re-deriving it.
/// Completed by: the dynamics-and-distractors milestone (P3 platform/controller paths).
#[allow(dead_code)]
pub fn aim_yaw_pitch_range(from: Vec3, to: Vec3) -> (f32, f32, f32) {
    let d = to - from;
    let horiz = Vec2::new(d.x, d.z).length();
    let yaw = d.x.atan2(d.z) / DEG2RAD;
    let pitch_up = d.y.atan2(horiz) / DEG2RAD;
    (yaw, pitch_up, d.length())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_pitch_up_lifts_forward() {
        // quat_euler_lh(-30, 0, 0) * forward has positive Y.
        let q = quat_euler_lh(-30.0, 0.0, 0.0);
        let f = q * Vec3::Z;
        assert!(f.y > 0.49 && f.y < 0.51, "got {f:?}");
        assert!((f.z - 0.866).abs() < 1e-3);
    }

    #[test]
    fn euler_yaw_rotates_forward_toward_x() {
        // quat_euler_lh(0, 90, 0) * forward == right (+X).
        let q = quat_euler_lh(0.0, 90.0, 0.0);
        let f = q * Vec3::Z;
        assert!((f.x - 1.0).abs() < 1e-5, "got {f:?}");
    }

    #[test]
    fn aim_points_gimbal_at_target() {
        // aim_yaw_pitch_range + the gimbal's quat_euler_lh(-pitch_up, yaw, 0)
        // must make the camera forward axis point straight at the target.
        let from = Vec3::new(0.0, 2.0, -3.0);
        let to = Vec3::new(10.0, 9.0, 40.0);
        let (yaw, pitch_up, range) = aim_yaw_pitch_range(from, to);
        let (_r, _u, fwd) = basis(quat_euler_lh(-pitch_up, yaw, 0.0));
        let dir = (to - from).normalize();
        assert!((fwd - dir).length() < 1e-4, "fwd {fwd:?} vs dir {dir:?}");
        assert!((range - (to - from).length()).abs() < 1e-4);
    }
}
