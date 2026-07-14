//! Procedural sample assets — a parametric quadcopter generator (the minimal core §3.1,
//! sliver a).
//!
//! Purpose: a **license-clean, zero-external-asset** drone the engine can render
//! in a clean checkout with no downloads and no `--assets-root`. It emits the
//! same [`DroneMesh`] the glTF loader produces, so it flows through the exact
//! CPU/GPU render + rotor-spin paths unchanged (full reuse, no new code path).
//!
//! It is a *sample/test* asset, not a photoreal model: the fidelity doctrine
//! (VISION) defines fidelity by what a detector observes at 3–200 px, so this
//! aims only at a **silhouette-plausible quad** — a body, radial arms, motors,
//! and spinning multi-blade props — at a few hundred triangles.
//!
//! Determinism: every sampled value comes from a seeded [`SplitMix64`] stream.
//! The determinism kernel (CM1, merged) already provides the substream API
//! (`Streams::root(s).fork("assets.procgen")`); wiring it to this generator is a
//! caller-side concern, so until the render path forks that substream callers
//! pass an explicit `u64` seed. Same seed ⇒ byte-identical mesh.
//! Completed by: the minimal-core milestone CM6 — the caller-side render wiring forks the
//! `assets.procgen` substream and passes its seed here instead of a raw `u64`.
//!
//! Conventions: geometry is authored **directly in the engine's left-handed,
//! +Y-up, +Z-forward frame** (P0 §4.0), so there is no RH→LH conversion here —
//! the single-conversion-site rule (`assets.rs`) is not touched because there is
//! no right-handed source. Winding is irrelevant: the rasterizer is double-sided
//! (`render.rs`/`drone.wgsl` take `abs(area)` and orient normals toward the
//! view), so faces are always visible.

use super::{DroneMesh, Material, RotorSpec};
use glam::{Vec2, Vec3, Vec4};
use std::f32::consts::TAU;

/// A tiny, fast, deterministic PRNG (Vigna's SplitMix64). This is the leaf
/// generator the P0 determinism kernel (D2, SplitMix64-tree) uses; procgen only
/// needs a deterministic stream seeded from the kernel fork, so it steps its own
/// copy rather than duplicating any *shared* constant that must agree
/// cross-module.
#[derive(Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform f32 in [0, 1).
    fn unit(&mut self) -> f32 {
        // 24 high bits → [0,1) with a clean power-of-two divisor (exact in f32).
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Uniform f32 in [lo, hi).
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// P0 §4.2 curated material classes (painted metal, plastic, fabric, foliage,
/// skin — D6). procgen tags each part with a class and emits the RGB-only launch
/// view as an [`assets::Material`](super::Material).
/// Completed by: the minimal-core milestone CM4 — the sensor chain maps `MaterialClass`
/// to a `BandMaterial` with per-band (NIR) reflectance via the §4.2 multiplier
/// table (there are no NIR spatial textures; the class multiplier is the
/// granularity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialClass {
    PaintedMetal,
    Plastic,
    Fabric,
    Foliage,
    Skin,
}

impl MaterialClass {
    /// The RGB-only launch material for this class (base color + PBR shape).
    /// Values are plausible-not-measured; the honest spectral granularity is the
    /// per-class NIR multiplier the sensor phase adds (see type doc).
    fn material(self, base_color: Vec3) -> Material {
        let (metallic, roughness) = match self {
            MaterialClass::PaintedMetal => (0.85, 0.35),
            MaterialClass::Plastic => (0.0, 0.55),
            MaterialClass::Fabric => (0.0, 0.9),
            MaterialClass::Foliage => (0.0, 0.8),
            MaterialClass::Skin => (0.0, 0.6),
        };
        Material {
            base_color_factor: Vec4::new(base_color.x, base_color.y, base_color.z, 1.0),
            base_color_tex: None,
            metallic_factor: metallic,
            roughness_factor: roughness,
            metallic_roughness_tex: None,
            normal_tex: None,
            emissive_factor: Vec3::ZERO,
            emissive_tex: None,
            double_sided: false,
        }
    }
}

/// Parametric quadcopter shape. All lengths are in metres of the *unscaled*
/// construction; the mesh is finally recentred and uniformly rescaled so its max
/// extent equals `target_extent_m` (matching the glTF loader's behaviour).
#[derive(Clone, Debug)]
pub struct QuadParams {
    /// Number of arms / rotors (4 = quad; 6/8 also valid).
    pub arms: u32,
    /// Hub-to-motor radial arm length.
    pub arm_length_m: f32,
    /// Arm cross-section half-width (square section).
    pub arm_half_w_m: f32,
    /// Body box full dimensions (x, y, z).
    pub body_m: Vec3,
    /// Rotor disc radius (prop blade tip distance from motor axis).
    pub rotor_radius_m: f32,
    /// Motor cylinder radius / height.
    pub motor_radius_m: f32,
    pub motor_height_m: f32,
    /// Blades per prop.
    pub blades: u32,
    /// Final uniform rescale target (max extent, metres). ~0.35 m ≈ a DJI-class
    /// airframe (matches `assets::target_extent_m`'s default).
    pub target_extent_m: f32,
}

impl Default for QuadParams {
    fn default() -> Self {
        QuadParams {
            arms: 4,
            arm_length_m: 0.18,
            arm_half_w_m: 0.012,
            body_m: Vec3::new(0.10, 0.035, 0.14),
            rotor_radius_m: 0.075,
            motor_radius_m: 0.014,
            motor_height_m: 0.02,
            blades: 2,
            target_extent_m: 0.35,
        }
    }
}

impl QuadParams {
    /// Draw a plausible quad within small bounds around the defaults. Deterministic
    /// in `seed`; `arms`/`blades` stay fixed (4/2) so the sample is always a quad.
    pub fn sample(seed: u64) -> QuadParams {
        let mut r = SplitMix64::new(seed ^ 0x5061_7261_6D51_7561); // "ParamQua"
        let d = QuadParams::default();
        QuadParams {
            arms: 4,
            arm_length_m: r.range(0.15, 0.22),
            arm_half_w_m: r.range(0.010, 0.015),
            body_m: Vec3::new(
                r.range(0.08, 0.12),
                r.range(0.030, 0.045),
                r.range(0.12, 0.17),
            ),
            rotor_radius_m: r.range(0.065, 0.090),
            motor_radius_m: r.range(0.012, 0.017),
            motor_height_m: r.range(0.016, 0.026),
            blades: 2,
            target_extent_m: d.target_extent_m,
        }
    }
}

/// Accumulates positions/normals/tangents/uvs/indices/material + rotor ids.
struct MeshBuilder {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    tangents: Vec<Vec4>,
    uvs: Vec<Vec2>,
    indices: Vec<[u32; 3]>,
    tri_material: Vec<u32>,
    rotor_id: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        MeshBuilder {
            positions: Vec::new(),
            normals: Vec::new(),
            tangents: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            tri_material: Vec::new(),
            rotor_id: Vec::new(),
        }
    }

    /// Append one flat-shaded quad (4 corners, CCW) with a shared face normal.
    /// `rotor` is the per-vertex rotor id (0 = static body).
    fn push_quad(&mut self, corners: [Vec3; 4], material: u32, rotor: u32) {
        let e1 = corners[1] - corners[0];
        let e2 = corners[3] - corners[0];
        let mut n = e1.cross(e2);
        let nl = n.length();
        n = if nl > 1e-12 { n / nl } else { Vec3::Y };
        // A tangent perpendicular to n (arbitrary but stable): use e1 if usable.
        let t = if e1.length() > 1e-9 {
            (e1 - n * n.dot(e1)).normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let t = if t.length() > 1e-6 { t } else { any_perp(n) };
        let base = self.positions.len() as u32;
        let uv = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        for i in 0..4 {
            self.positions.push(corners[i]);
            self.normals.push(n);
            self.tangents.push(Vec4::new(t.x, t.y, t.z, 1.0));
            self.uvs.push(uv[i]);
            self.rotor_id.push(rotor);
        }
        self.indices.push([base, base + 1, base + 2]);
        self.indices.push([base, base + 2, base + 3]);
        self.tri_material.push(material);
        self.tri_material.push(material);
    }

    /// Append an axis-aligned box, transformed by `yaw` about +Y then translated
    /// to `center`. `half` are half-extents in the box's local frame.
    fn push_box(&mut self, center: Vec3, half: Vec3, yaw: f32, material: u32, rotor: u32) {
        let (s, c) = yaw.sin_cos();
        let rot = |p: Vec3| Vec3::new(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
        let xf = |x: f32, y: f32, z: f32| center + rot(Vec3::new(x, y, z));
        let (hx, hy, hz) = (half.x, half.y, half.z);
        // +Z, -Z, +X, -X, +Y, -Y faces (each CCW seen from outside).
        let faces = [
            [xf(-hx, -hy, hz), xf(hx, -hy, hz), xf(hx, hy, hz), xf(-hx, hy, hz)],
            [xf(hx, -hy, -hz), xf(-hx, -hy, -hz), xf(-hx, hy, -hz), xf(hx, hy, -hz)],
            [xf(hx, -hy, hz), xf(hx, -hy, -hz), xf(hx, hy, -hz), xf(hx, hy, hz)],
            [xf(-hx, -hy, -hz), xf(-hx, -hy, hz), xf(-hx, hy, hz), xf(-hx, hy, -hz)],
            [xf(-hx, hy, hz), xf(hx, hy, hz), xf(hx, hy, -hz), xf(-hx, hy, -hz)],
            [xf(-hx, -hy, -hz), xf(hx, -hy, -hz), xf(hx, -hy, hz), xf(-hx, -hy, hz)],
        ];
        for f in faces {
            self.push_quad(f, material, rotor);
        }
    }

    /// Append an n-gon prism (cylinder) standing on the +Y axis, centred at
    /// `center`, with `sides` facets. Includes top/bottom caps as triangle fans.
    fn push_cylinder(
        &mut self,
        center: Vec3,
        radius: f32,
        height: f32,
        sides: u32,
        material: u32,
        rotor: u32,
    ) {
        let sides = sides.max(3);
        let hy = height * 0.5;
        let ring = |i: u32, y: f32| -> Vec3 {
            let a = TAU * (i as f32) / (sides as f32);
            center + Vec3::new(radius * a.cos(), y, radius * a.sin())
        };
        for i in 0..sides {
            let j = (i + 1) % sides;
            // Side quad (CCW seen from outside).
            self.push_quad(
                [ring(i, -hy), ring(j, -hy), ring(j, hy), ring(i, hy)],
                material,
                rotor,
            );
        }
        // Caps as fans of quads-degenerating triangles: emit triangles directly.
        let top_c = center + Vec3::new(0.0, hy, 0.0);
        let bot_c = center + Vec3::new(0.0, -hy, 0.0);
        for i in 0..sides {
            let j = (i + 1) % sides;
            self.push_tri(top_c, ring(i, hy), ring(j, hy), material, rotor);
            self.push_tri(bot_c, ring(j, -hy), ring(i, -hy), material, rotor);
        }
    }

    /// Append a single flat triangle.
    fn push_tri(&mut self, a: Vec3, b: Vec3, c: Vec3, material: u32, rotor: u32) {
        let mut n = (b - a).cross(c - a);
        let nl = n.length();
        n = if nl > 1e-12 { n / nl } else { Vec3::Y };
        let t = any_perp(n);
        let base = self.positions.len() as u32;
        for (p, uv) in [
            (a, Vec2::new(0.0, 0.0)),
            (b, Vec2::new(1.0, 0.0)),
            (c, Vec2::new(0.5, 1.0)),
        ] {
            self.positions.push(p);
            self.normals.push(n);
            self.tangents.push(Vec4::new(t.x, t.y, t.z, 1.0));
            self.uvs.push(uv);
            self.rotor_id.push(rotor);
        }
        self.indices.push([base, base + 1, base + 2]);
        self.tri_material.push(material);
    }
}

/// An arbitrary unit vector perpendicular to `n`.
fn any_perp(n: Vec3) -> Vec3 {
    let a = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    (a - n * n.dot(a)).normalize_or_zero()
}

/// Generate a procedural quadcopter with parameters sampled from `seed`.
/// Convenience wrapper over [`quadcopter_with`].
pub fn quadcopter(seed: u64) -> DroneMesh {
    let params = QuadParams::sample(seed);
    quadcopter_with(&params, seed)
}

/// Generate a procedural quadcopter from explicit `params`; `seed` drives only
/// the per-rotor phase offsets (so counter-rotating pairs don't strobe in sync).
/// Deterministic in `(params, seed)`.
pub fn quadcopter_with(params: &QuadParams, seed: u64) -> DroneMesh {
    let arms = params.arms.max(3);
    let mut r = SplitMix64::new(seed ^ 0x5175_6164_5F72_6E67); // "Quad_rng"

    // Material palette (RGB launch view; classes per §4.2).
    let materials = vec![
        MaterialClass::PaintedMetal.material(Vec3::new(0.06, 0.06, 0.07)), // 0 body
        MaterialClass::Plastic.material(Vec3::new(0.10, 0.10, 0.11)),      // 1 arms
        MaterialClass::PaintedMetal.material(Vec3::new(0.20, 0.20, 0.22)), // 2 motors
        MaterialClass::Plastic.material(Vec3::new(0.02, 0.02, 0.02)),      // 3 props
    ];
    const MAT_BODY: u32 = 0;
    const MAT_ARM: u32 = 1;
    const MAT_MOTOR: u32 = 2;
    const MAT_PROP: u32 = 3;

    let mut b = MeshBuilder::new();

    // --- Body ---
    b.push_box(
        Vec3::ZERO,
        params.body_m * 0.5,
        0.0,
        MAT_BODY,
        0,
    );

    // --- Arms + motors + props, one per rotor. ---
    let mut rotors: Vec<RotorSpec> = Vec::with_capacity(arms as usize);
    let body_top = params.body_m.y * 0.5;
    for k in 0..arms {
        // X-configuration: arms at 45°, 135°, … so the nose (+Z) sits between two.
        let ang = TAU * (k as f32 + 0.5) / (arms as f32);
        let (sa, ca) = ang.sin_cos();
        let radial = Vec3::new(sa, 0.0, ca); // unit direction in XZ
        let motor_xz = radial * params.arm_length_m;

        // Arm: a box spanning body edge → motor, local +Z along the radial dir.
        let arm_center = motor_xz * 0.5 + Vec3::new(0.0, body_top * 0.2, 0.0);
        let arm_half = Vec3::new(
            params.arm_half_w_m,
            params.arm_half_w_m,
            params.arm_length_m * 0.5,
        );
        // yaw so local +Z aligns with `radial`.
        let yaw = sa.atan2(ca);
        b.push_box(arm_center, arm_half, yaw, MAT_ARM, 0);

        // Motor cylinder at the arm end.
        let motor_base_y = body_top * 0.4;
        let motor_center = Vec3::new(motor_xz.x, motor_base_y + params.motor_height_m * 0.5, motor_xz.z);
        b.push_cylinder(
            motor_center,
            params.motor_radius_m,
            params.motor_height_m,
            8,
            MAT_MOTOR,
            0,
        );

        // Prop hub + blades sit just above the motor; these spin (rotor id k+1).
        let rotor_id = k + 1;
        let hub = Vec3::new(
            motor_xz.x,
            motor_base_y + params.motor_height_m + params.motor_radius_m * 0.6,
            motor_xz.z,
        );
        // Hub: small box (part of the spinning group).
        b.push_box(
            hub,
            Vec3::splat(params.motor_radius_m * 0.6),
            0.0,
            MAT_PROP,
            rotor_id,
        );
        // Blades: thin boxes radiating from the hub in the XZ plane.
        let blade_len = params.rotor_radius_m;
        let blade_half = Vec3::new(
            params.rotor_radius_m * 0.10, // chord half-width
            params.motor_radius_m * 0.12, // very thin
            blade_len * 0.5,
        );
        let blades = params.blades.max(1);
        let phase0 = r.range(0.0, TAU);
        for bl in 0..blades {
            let bang = phase0 + TAU * (bl as f32) / (blades as f32);
            let (bs, bc) = bang.sin_cos();
            let dir = Vec3::new(bs, 0.0, bc);
            let blade_center = hub + dir * (blade_len * 0.5) + Vec3::new(0.0, blade_half.y, 0.0);
            b.push_box(blade_center, blade_half, bang, MAT_PROP, rotor_id);
        }

        // Counter-rotating diagonal pairs: even index +1, odd −1 (diagonals share
        // parity for an even arm count → the classic quad spin pattern).
        let spin_dir = if k % 2 == 0 { 1.0 } else { -1.0 };
        rotors.push(RotorSpec {
            hub,
            axis: Vec3::Y,
            dir: spin_dir,
            phase0,
        });
    }

    // --- Recentre on the AABB centre and uniformly rescale to target extent
    //     (mirrors `assets::load_drone` so downstream sizing is identical). ---
    let (mut mn, mut mx) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for p in &b.positions {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let center = (mn + mx) * 0.5;
    let raw_extent = (mx - mn).max_element();
    let scale = params.target_extent_m / raw_extent.max(1e-6);
    for p in &mut b.positions {
        *p = (*p - center) * scale;
    }
    for rs in &mut rotors {
        rs.hub = (rs.hub - center) * scale;
    }
    let aabb_min = (mn - center) * scale;
    let aabb_max = (mx - center) * scale;

    DroneMesh {
        positions: b.positions,
        normals: b.normals,
        tangents: b.tangents,
        uvs: b.uvs,
        indices: b.indices,
        tri_material: b.tri_material,
        materials,
        textures: Vec::new(), // procedural: no image assets (zero-asset build)
        aabb_min,
        aabb_max,
        rotor_id: b.rotor_id,
        rotors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mesh_valid(m: &DroneMesh) {
        let nv = m.positions.len();
        assert_eq!(m.normals.len(), nv, "normals parallel to positions");
        assert_eq!(m.tangents.len(), nv, "tangents parallel to positions");
        assert_eq!(m.uvs.len(), nv, "uvs parallel to positions");
        assert_eq!(m.rotor_id.len(), nv, "rotor_id parallel to positions");
        assert_eq!(
            m.tri_material.len(),
            m.indices.len(),
            "one material per triangle"
        );
        // Every index in range; every triangle non-degenerate; normals unit.
        for tri in &m.indices {
            for &i in tri {
                assert!((i as usize) < nv, "index {i} out of range ({nv} verts)");
            }
            let (a, b, c) = (
                m.positions[tri[0] as usize],
                m.positions[tri[1] as usize],
                m.positions[tri[2] as usize],
            );
            let area2 = (b - a).cross(c - a).length();
            assert!(area2 > 1e-9, "degenerate triangle, area2={area2}");
        }
        for n in &m.normals {
            assert!((n.length() - 1.0).abs() < 1e-3, "normal not unit: {n:?}");
        }
        // AABB must bound every vertex and match the recorded box.
        let (mut mn, mut mx) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for p in &m.positions {
            mn = mn.min(*p);
            mx = mx.max(*p);
        }
        assert!((mn - m.aabb_min).abs().max_element() < 1e-4, "aabb_min mismatch");
        assert!((mx - m.aabb_max).abs().max_element() < 1e-4, "aabb_max mismatch");
    }

    #[test]
    fn deterministic_same_seed() {
        let a = quadcopter(42);
        let b = quadcopter(42);
        assert_eq!(a.positions, b.positions, "positions must be identical");
        assert_eq!(a.indices, b.indices, "indices must be identical");
        assert_eq!(a.tri_material, b.tri_material);
        assert_eq!(a.rotor_id, b.rotor_id);
        assert_eq!(a.rotors.len(), b.rotors.len());
        for (x, y) in a.rotors.iter().zip(&b.rotors) {
            assert_eq!(x.hub, y.hub);
            assert_eq!(x.dir, y.dir);
            assert_eq!(x.phase0, y.phase0);
        }
    }

    #[test]
    fn different_seed_differs() {
        let a = quadcopter(1);
        let b = quadcopter(2);
        // Sampled params differ, so the geometry must differ somewhere.
        assert_ne!(a.positions, b.positions, "distinct seeds should differ");
    }

    #[test]
    fn geometry_is_valid_and_a_few_hundred_tris() {
        let m = quadcopter(7);
        assert_mesh_valid(&m);
        let tris = m.indices.len();
        assert!(
            (100..=1500).contains(&tris),
            "expected a few hundred triangles, got {tris}"
        );
    }

    #[test]
    fn rescaled_to_target_extent() {
        let mut p = QuadParams::default();
        p.target_extent_m = 0.35;
        let m = quadcopter_with(&p, 99);
        let extent = (m.aabb_max - m.aabb_min).max_element();
        assert!(
            (extent - 0.35).abs() < 1e-3,
            "max extent should equal target 0.35 m, got {extent}"
        );
    }

    #[test]
    fn rotor_structure_is_a_counter_rotating_quad() {
        let m = quadcopter(3);
        assert_eq!(m.rotors.len(), 4, "quad has four rotors");
        // Each rotor spins about +Y; diagonal pairs counter-rotate ⇒ dirs sum 0.
        let mut dir_sum = 0.0;
        for rs in &m.rotors {
            assert!((rs.axis - Vec3::Y).length() < 1e-6, "prop axis is +Y");
            assert!(rs.dir == 1.0 || rs.dir == -1.0);
            dir_sum += rs.dir;
        }
        assert_eq!(dir_sum, 0.0, "counter-rotating pairs cancel");
        // Rotor ids 1..=4 must actually be present on vertices, plus static body.
        let mut seen = [false; 5];
        for &rid in &m.rotor_id {
            assert!((rid as usize) < 5);
            seen[rid as usize] = true;
        }
        assert!(seen[0], "static body vertices (rotor 0) exist");
        for k in 1..=4 {
            assert!(seen[k], "rotor {k} has vertices");
        }
    }

    #[test]
    fn flows_through_existing_rotor_path() {
        // The procedural mesh must drive the untouched rotor-spin machinery.
        let m = quadcopter(11);
        let xf = crate::assets::rotor_xforms(&m, 0.25, 30.0, 0.0);
        assert_eq!(xf.len(), 4, "one xform per detected/generated rotor");
    }

    #[test]
    fn license_clean_zero_assets() {
        // No image textures are referenced or embedded (procedural, offline).
        let m = quadcopter(5);
        assert!(m.textures.is_empty(), "procgen must embed no image assets");
        for mat in &m.materials {
            assert!(mat.base_color_tex.is_none());
            assert!(mat.normal_tex.is_none());
            assert!(mat.metallic_roughness_tex.is_none());
            assert!(mat.emissive_tex.is_none());
        }
        assert!(m.materials.len() >= 2, "multiple material classes present");
    }
}
