//! Drone asset loading: glTF 2.0 → flattened triangle soup in the mira convention.
//!
//! glTF is right-handed (+Y up, -Z forward); we convert to mira's left-handed
//! frame by negating X and reversing triangle winding. Models are recentred on
//! their AABB centre and
//! uniformly rescaled so the largest extent matches the real airframe size
//! (Sketchfab exports have arbitrary units).

use anyhow::{bail, Context, Result};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use std::path::Path;

/// Procedural, license-clean sample assets (parametric quadcopter generator).
/// See `src/assets/procgen.rs` and the minimal core §3.1.
///
/// `allow(dead_code)`: this is a seam. The generator is exercised by its own
/// unit tests but is not yet reachable from the CLI — the `render` verb wiring
/// (select the procedural drone) and `examples/smoke.json` land in CM6 (WS7).
/// Completed by: the minimal-core milestone CM6 — wire procgen into the schema/verbs.
#[allow(dead_code)]
pub mod procgen;

pub struct TexLevel {
    pub w: usize,
    pub h: usize,
    /// RGBA, linear (sRGB decoded at load for base-color textures).
    pub data: Vec<f32>,
}

/// Mipmapped texture; level 0 is full resolution, each level a 2×2 box filter
/// of the previous, down to 1×1.
pub struct Texture {
    pub levels: Vec<TexLevel>,
}

impl Texture {
    pub fn from_base(base: TexLevel) -> Texture {
        let mut levels = vec![base];
        loop {
            let prev = levels.last().unwrap();
            if prev.w <= 1 && prev.h <= 1 {
                break;
            }
            let (w, h) = ((prev.w / 2).max(1), (prev.h / 2).max(1));
            let mut data = vec![0.0f32; w * h * 4];
            for y in 0..h {
                let (y0, y1) = (2 * y, (2 * y + 1).min(prev.h - 1));
                for x in 0..w {
                    let (x0, x1) = (2 * x, (2 * x + 1).min(prev.w - 1));
                    for c in 0..4 {
                        data[(y * w + x) * 4 + c] = 0.25
                            * (prev.data[(y0 * prev.w + x0) * 4 + c]
                                + prev.data[(y0 * prev.w + x1) * 4 + c]
                                + prev.data[(y1 * prev.w + x0) * 4 + c]
                                + prev.data[(y1 * prev.w + x1) * 4 + c]);
                    }
                }
            }
            levels.push(TexLevel { w, h, data });
        }
        Texture { levels }
    }

    fn sample_level(&self, level: usize, uv: Vec2) -> Vec4 {
        let lv = &self.levels[level];
        let x = uv.x * lv.w as f32 - 0.5;
        let y = uv.y * lv.h as f32 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let (fx, fy) = (x - x0, y - y0);
        let wrap = |v: f32, n: usize| -> usize {
            let n = n as i64;
            (((v as i64) % n + n) % n) as usize
        };
        let t = |xi: usize, yi: usize| -> Vec4 {
            let i = (yi * lv.w + xi) * 4;
            Vec4::new(lv.data[i], lv.data[i + 1], lv.data[i + 2], lv.data[i + 3])
        };
        let (x0i, x1i) = (wrap(x0, lv.w), wrap(x0 + 1.0, lv.w));
        let (y0i, y1i) = (wrap(y0, lv.h), wrap(y0 + 1.0, lv.h));
        t(x0i, y0i) * (1.0 - fx) * (1.0 - fy)
            + t(x1i, y0i) * fx * (1.0 - fy)
            + t(x0i, y1i) * (1.0 - fx) * fy
            + t(x1i, y1i) * fx * fy
    }

    /// Trilinear sample. `footprint_uv` is the pixel footprint in UV units
    /// (texels-per-pixel = footprint_uv × texture size); 0 = sharpest level.
    pub fn sample_lod(&self, uv: Vec2, footprint_uv: f32) -> Vec4 {
        let max_dim = self.levels[0].w.max(self.levels[0].h) as f32;
        let lod = (footprint_uv * max_dim).max(1.0).log2().clamp(
            0.0,
            (self.levels.len() - 1) as f32,
        );
        let lo = lod.floor() as usize;
        let hi = (lo + 1).min(self.levels.len() - 1);
        let f = lod - lo as f32;
        self.sample_level(lo, uv) * (1.0 - f) + self.sample_level(hi, uv) * f
    }
}

pub struct Material {
    pub base_color_factor: Vec4,
    pub base_color_tex: Option<usize>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub metallic_roughness_tex: Option<usize>,
    /// Loaded but not yet shaded: normal mapping and the emission slot are
    /// consumed by the spectral-core milestone (P0 §4.1 emission term).
    #[allow(dead_code)]
    pub normal_tex: Option<usize>,
    pub emissive_factor: Vec3,
    #[allow(dead_code)]
    pub emissive_tex: Option<usize>,
    #[allow(dead_code)]
    pub double_sided: bool,
}

pub struct DroneMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Tangent xyz + handedness sign in w (glTF convention; bitangent =
    /// cross(normal, tangent.xyz) * tangent.w).
    pub tangents: Vec<Vec4>,
    pub uvs: Vec<Vec2>,
    /// Triangles as index triples; per-triangle material index.
    pub indices: Vec<[u32; 3]>,
    pub tri_material: Vec<u32>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    /// Local-space AABB after recentre+rescale (drone pivot = AABB centre).
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    /// Per-vertex rotor assignment (parallel to `positions`): 0 = static body,
    /// 1..=rotors.len() = the spinning rotor that vertex belongs to. Detected
    /// geometrically from the glTF node groups (see `detect_rotors`).
    pub rotor_id: Vec<u32>,
    /// Spinning rotor groups (empty if none detected / not a plausible rotor set).
    pub rotors: Vec<RotorSpec>,
}

/// A detected spinning rotor: its hub (rotation centre) and spin axis in the
/// drone's local frame, plus a stable per-rotor direction and phase offset so
/// the four props neither synchronise nor co-rotate (real quads counter-rotate
/// in diagonal pairs).
#[derive(Clone, Copy, Debug)]
pub struct RotorSpec {
    pub hub: Vec3,
    /// Unit spin axis (drone-local). Quad props spin about local up (+Y).
    /// Consumed (with `dir`/`phase0`) by `rotor_xforms` when clips animate.
    #[allow(dead_code)]
    pub axis: Vec3,
    /// +1 / -1 — diagonal pairs share a sign.
    #[allow(dead_code)]
    pub dir: f32,
    /// Constant phase offset (radians).
    #[allow(dead_code)]
    pub phase0: f32,
}

/// Small extra rotor drift (revolutions/sec) used by temporal outputs so the
/// props never strobe to a visual standstill when the tick rate × RPM lands on
/// whole revolutions per frame.
/// Completed by: the dynamics-and-distractors milestone (P3 rotor motion model).
#[allow(dead_code)]
pub const ROTOR_DECORR_HZ: f32 = 0.37;

/// A rotor's per-frame rotation, precomputed on the host and shared verbatim by
/// the CPU renderer and the GPU uniform so both paths spin bit-identically.
/// Columns of the local rotation about `hub`: `p' = hub + c0*qx + c1*qy + c2*qz`
/// with `q = p - hub`.
#[derive(Clone, Copy, Debug)]
pub struct RotorXform {
    pub col0: Vec3,
    pub col1: Vec3,
    pub col2: Vec3,
    pub hub: Vec3,
}

/// Per-frame rotor rotations. Each rotor turns to angle
/// `phase0 + extra_phase + dir*omega*t` (rad): `omega*t` is the physical spin
/// over the within-clip time `t`, and `extra_phase` is a per-frame decorrelation
/// offset (the caller passes a golden-angle step) so the prop orientation is
/// always well-spread across frames — never strobing to a standstill when the
/// RPM × frame-rate happens to land on whole revolutions (e.g. 5400 rpm @ 30 fps
/// = 3 rev/frame), and evenly covering all blade angles across independent
/// stills. Returns one `RotorXform` per detected rotor (empty if none).
/// Completed by: the dynamics-and-distractors milestone (P3 rotor motion model).
#[allow(dead_code)]
pub fn rotor_xforms(mesh: &DroneMesh, t: f32, omega: f32, extra_phase: f32) -> Vec<RotorXform> {
    use std::f32::consts::TAU;
    mesh.rotors
        .iter()
        .map(|r| {
            // Wrap to keep sin/cos in a well-conditioned range over long runs.
            let theta = (r.phase0 + extra_phase + r.dir * omega * t).rem_euclid(TAU);
            let (s, c) = theta.sin_cos();
            let a = r.axis;
            let omc = 1.0 - c;
            // Rodrigues rotation about unit axis `a` by `theta`, as columns.
            let col0 = Vec3::new(c + omc * a.x * a.x, omc * a.x * a.y + s * a.z, omc * a.x * a.z - s * a.y);
            let col1 = Vec3::new(omc * a.y * a.x - s * a.z, c + omc * a.y * a.y, omc * a.y * a.z + s * a.x);
            let col2 = Vec3::new(omc * a.z * a.x + s * a.y, omc * a.z * a.y - s * a.x, c + omc * a.z * a.z);
            RotorXform { col0, col1, col2, hub: r.hub }
        })
        .collect()
}

/// Real-world target size (max extent, metres) per known model.
fn target_extent_m(model: &str) -> f32 {
    match model {
        "DJI_Mavic_3" => 0.38,
        "DJI_Air_2S" => 0.30,
        "DJI_Mini_3_Pro" => 0.25,
        "DJI_FPV" => 0.31,
        _ => 0.35,
    }
}

/// Rest-heading correction (degrees yaw) so every model's nose points +Z, the
/// engine's canonical forward (trajectory attitude flies nose-first). The
/// Sketchfab DJI_Mavic_3 asset is authored 180° off the glTF "+Z is front"
/// convention; the other three comply (verified by fixed-pose renders,
/// 2026-06-12).
fn rest_heading_correction_deg(model: &str) -> f32 {
    match model {
        "DJI_Mavic_3" => 180.0,
        _ => 0.0,
    }
}

pub fn load_drone(assets_root: &Path, model: &str) -> Result<DroneMesh> {
    let path = assets_root.join("Assets").join("Drones").join(model).join("scene.gltf");
    if !path.exists() {
        bail!("drone model not found: {}", path.display());
    }
    let (doc, buffers, images) =
        gltf::import(&path).with_context(|| format!("importing {}", path.display()))?;

    // Decode textures; remember which glTF image indices are base-color (sRGB).
    let mut srgb_images = vec![false; images.len()];
    for mat in doc.materials() {
        if let Some(info) = mat.pbr_metallic_roughness().base_color_texture() {
            srgb_images[info.texture().source().index()] = true;
        }
        // Emissive maps are sRGB; normal/MR maps stay linear.
        if let Some(info) = mat.emissive_texture() {
            srgb_images[info.texture().source().index()] = true;
        }
    }
    let mut textures = Vec::with_capacity(images.len());
    for (i, img) in images.iter().enumerate() {
        textures.push(decode_image(img, srgb_images[i])?);
    }

    let mut materials = Vec::new();
    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        materials.push(Material {
            base_color_factor: Vec4::from_array(pbr.base_color_factor()),
            base_color_tex: pbr.base_color_texture().map(|t| t.texture().source().index()),
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            metallic_roughness_tex: pbr
                .metallic_roughness_texture()
                .map(|t| t.texture().source().index()),
            normal_tex: mat.normal_texture().map(|t| t.texture().source().index()),
            emissive_factor: Vec3::from_array(mat.emissive_factor()),
            emissive_tex: mat.emissive_texture().map(|t| t.texture().source().index()),
            double_sided: mat.double_sided(),
        });
    }
    if materials.is_empty() {
        materials.push(Material {
            base_color_factor: Vec4::new(0.5, 0.5, 0.5, 1.0),
            base_color_tex: None,
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            metallic_roughness_tex: None,
            normal_tex: None,
            emissive_factor: Vec3::ZERO,
            emissive_tex: None,
            double_sided: false,
        });
    }

    let mut mesh = DroneMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
        tri_material: Vec::new(),
        materials,
        textures,
        aabb_min: Vec3::ZERO,
        aabb_max: Vec3::ZERO,
        rotor_id: Vec::new(),
        rotors: Vec::new(),
    };

    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("glTF has no scene")?;
    // Walk per top-level part group so geometry keeps a group id (lost once the
    // hierarchy is flattened); the rotor detector classifies groups afterwards.
    let (group_roots, pre) = find_group_roots(&scene);
    let mut groups: Vec<u32> = Vec::new();
    for (gid, gnode) in group_roots.iter().enumerate() {
        walk_node(gnode, pre, &buffers, &mut mesh, gid as u32, &mut groups)?;
    }
    if mesh.indices.is_empty() {
        bail!("glTF {} produced no triangles", path.display());
    }

    // RH → LH: negate X, reverse winding. Tangent: negate X and flip the
    // handedness sign (mirroring one axis flips bitangent chirality).
    for p in &mut mesh.positions {
        p.x = -p.x;
    }
    for n in &mut mesh.normals {
        n.x = -n.x;
    }
    for t in &mut mesh.tangents {
        t.x = -t.x;
        t.w = -t.w;
    }
    for tri in &mut mesh.indices {
        tri.swap(1, 2);
    }

    // Canonicalize the rest heading (180° yaw = negate X and Z).
    if rest_heading_correction_deg(model) == 180.0 {
        for p in &mut mesh.positions {
            p.x = -p.x;
            p.z = -p.z;
        }
        for n in &mut mesh.normals {
            n.x = -n.x;
            n.z = -n.z;
        }
        for t in &mut mesh.tangents {
            t.x = -t.x;
            t.z = -t.z;
        }
    }

    // Recentre on AABB centre, rescale to real airframe size.
    let (mut mn, mut mx) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for p in &mesh.positions {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let center = (mn + mx) * 0.5;
    let raw_extent = (mx - mn).max_element();
    let scale = target_extent_m(model) / raw_extent.max(1e-6);
    eprintln!(
        "[assets] {model}: {} tris, raw extent {:.3} units → scaled ×{:.5} to {:.2} m",
        mesh.indices.len(),
        raw_extent,
        scale,
        target_extent_m(model)
    );
    for p in &mut mesh.positions {
        *p = (*p - center) * scale;
    }
    mesh.aabb_min = (mn - center) * scale;
    mesh.aabb_max = (mx - center) * scale;

    // Detect spinning rotors from the part groups (final local space).
    mesh.rotor_id = vec![0u32; mesh.positions.len()];
    mesh.rotors = detect_rotors(
        &mesh.positions,
        &groups,
        mesh.aabb_min,
        mesh.aabb_max,
        &mut mesh.rotor_id,
        model,
    );
    Ok(mesh)
}

/// Descend single-child chains from the scene roots to the first branch point;
/// its children are the candidate part groups (body, gimbal, each propeller).
/// Returns the group root nodes plus the accumulated transform above them.
fn find_group_roots<'a>(scene: &gltf::Scene<'a>) -> (Vec<gltf::Node<'a>>, Mat4) {
    let mut current: Vec<gltf::Node> = scene.nodes().collect();
    let mut pre = Mat4::IDENTITY;
    loop {
        if current.len() != 1 {
            break; // a real branch point (or empty)
        }
        let n = current[0].clone();
        if n.mesh().is_some() {
            break; // geometry here — treat as one group
        }
        let children: Vec<gltf::Node> = n.children().collect();
        if children.is_empty() {
            break;
        }
        pre = pre * Mat4::from_cols_array_2d(&n.transform().matrix());
        current = children;
    }
    (current, pre)
}

/// Geometrically classify which part groups are spinning rotors and assign each
/// rotor vertex a 1-based id in `rotor_id`. A rotor group is roughly planar and
/// horizontal (a flat disc/blade set), sits well off the drone's vertical axis
/// (props live at the corners), and is a minor fraction of the airframe. No
/// asset-specific data or node names are used (the DJI glTF node names are
/// non-UTF-8 garbage), so this works on any quad without manual annotation.
fn detect_rotors(
    pos: &[Vec3],
    groups: &[u32],
    aabb_min: Vec3,
    aabb_max: Vec3,
    rotor_id: &mut [u32],
    model: &str,
) -> Vec<RotorSpec> {
    let ngroups = groups.iter().copied().max().map(|m| m as usize + 1).unwrap_or(0);
    if ngroups == 0 {
        return Vec::new();
    }
    let mut gmin = vec![Vec3::splat(f32::INFINITY); ngroups];
    let mut gmax = vec![Vec3::splat(f32::NEG_INFINITY); ngroups];
    let mut gcnt = vec![0usize; ngroups];
    for (i, p) in pos.iter().enumerate() {
        let g = groups[i] as usize;
        gmin[g] = gmin[g].min(*p);
        gmax[g] = gmax[g].max(*p);
        gcnt[g] += 1;
    }
    let whole = aabb_max - aabb_min;
    let horiz_radius = 0.5 * whole.x.max(whole.z);
    let total: usize = gcnt.iter().sum();

    // Candidate rotor groups + their hubs (AABB centre = symmetric blade hub).
    let mut cands: Vec<(usize, Vec3)> = Vec::new();
    for g in 0..ngroups {
        if gcnt[g] == 0 {
            continue;
        }
        let ext = gmax[g] - gmin[g];
        let center = (gmin[g] + gmax[g]) * 0.5;
        let planar = ext.y / ext.x.max(ext.z).max(1e-6);
        let horiz_off = (center.x * center.x + center.z * center.z).sqrt();
        let frac = gcnt[g] as f32 / total as f32;
        if planar < 0.5 && horiz_off > 0.35 * horiz_radius && frac < 0.6 {
            cands.push((g, center));
        }
    }

    // Gate: only treat it as a rotor set if it looks like a multirotor (a
    // symmetric ring of 3–8 discs). Anything else stays static (safe default).
    if cands.len() < 3 || cands.len() > 8 {
        if !cands.is_empty() {
            eprintln!(
                "[rotor] {model}: {} rotor-like group(s) — not a plausible multirotor set, spin disabled",
                cands.len()
            );
        }
        return Vec::new();
    }

    let mut specs = Vec::new();
    let mut max_tilt = 0.0f32;
    for (idx, (g, _aabb_center)) in cands.iter().enumerate() {
        let rid = idx as u32 + 1;
        // Gather this prop's vertices (and tag them) for hub + axis fitting.
        let mut gv = Vec::new();
        for (i, gi) in groups.iter().enumerate() {
            if *gi as usize == *g {
                rotor_id[i] = rid;
                gv.push(pos[i]);
            }
        }
        // Hub = centroid: it lies on the prop's rotational-symmetry (shaft) axis.
        let hub = gv.iter().copied().sum::<Vec3>() / gv.len().max(1) as f32;
        // Shaft axis is the real spin axis — these props are canted a few degrees
        // off vertical, so spinning about +Y would cone the blades off their disc
        // and clip the arms (verified ~29 mm tip error for the Mavic).
        let axis = shaft_axis(&gv, hub);
        max_tilt = max_tilt.max(axis.dot(Vec3::Y).clamp(-1.0, 1.0).acos().to_degrees());
        // Diagonal pairs share a spin direction (CW/CCW like a real quad).
        let dir = if hub.x * hub.z >= 0.0 { 1.0 } else { -1.0 };
        let phase0 = idx as f32 * std::f32::consts::FRAC_PI_2;
        specs.push(RotorSpec { hub, axis, dir, phase0 });
    }
    eprintln!(
        "[rotor] {model}: detected {} spinning rotors (per-prop shaft axis; max cant {max_tilt:.1} deg from vertical)",
        specs.len()
    );
    specs
}

/// Recover a propeller's shaft (spin) axis from its blade vertices: the axis
/// about which a 180-degree rotation best maps the 2-blade prop onto itself
/// (2-fold rotational symmetry). PCA can't find it (a pitched blade's
/// cross-section perpendicular to its span is near-isotropic, so the normal is
/// degenerate), so we grid-search axes near vertical and minimise the mean
/// nearest-neighbour self-distance after the 180-deg rotation. Deterministic
/// (fixed-stride subsample, no RNG). Falls back to +Y for tiny groups.
fn shaft_axis(verts: &[Vec3], hub: Vec3) -> Vec3 {
    let target = 320usize;
    let step = (verts.len() / target).max(1);
    let pts: Vec<Vec3> = verts.iter().step_by(step).map(|p| *p - hub).collect();
    if pts.len() < 16 {
        return Vec3::Y;
    }
    let mut best = (f32::INFINITY, Vec3::Y);
    // Cant is a few degrees; search 0..16 deg tilt (1 deg) x azimuth (12 deg).
    for ti in 0..=16 {
        let tilt = (ti as f32).to_radians();
        let az_n = if ti == 0 { 1 } else { 30 };
        for ai in 0..az_n {
            let az = (ai as f32) / (az_n as f32) * std::f32::consts::TAU;
            let axis = Vec3::new(tilt.sin() * az.cos(), tilt.cos(), tilt.sin() * az.sin());
            let r = Mat3::from_axis_angle(axis, std::f32::consts::PI);
            let resid = sym_residual(&pts, &r);
            if resid < best.0 {
                best = (resid, axis);
            }
        }
    }
    let axis = best.1;
    if axis.y < 0.0 {
        -axis
    } else {
        axis
    }
}

/// Mean nearest-neighbour distance between `pts` and `R*pts` (brute O(n^2); n is
/// the ~320-point subsample). Small when `R` is a symmetry of the point set.
fn sym_residual(pts: &[Vec3], r: &Mat3) -> f32 {
    let rot: Vec<Vec3> = pts.iter().map(|q| *r * *q).collect();
    let mut sum = 0.0;
    for p in pts {
        let mut md = f32::INFINITY;
        for q in &rot {
            md = md.min(p.distance_squared(*q));
        }
        sum += md.sqrt();
    }
    sum / pts.len() as f32
}

fn walk_node(
    node: &gltf::Node,
    parent: Mat4,
    buffers: &[gltf::buffer::Data],
    out: &mut DroneMesh,
    group: u32,
    groups: &mut Vec<u32>,
) -> Result<()> {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent * local;
    if let Some(m) = node.mesh() {
        let normal_mat = world.inverse().transpose();
        for prim in m.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()].0));
            let positions: Vec<Vec3> = match reader.read_positions() {
                Some(it) => it.map(Vec3::from_array).collect(),
                None => continue,
            };
            let normals: Vec<Vec3> = reader
                .read_normals()
                .map(|it| it.map(Vec3::from_array).collect())
                .unwrap_or_else(|| vec![Vec3::Y; positions.len()]);
            let uvs: Vec<Vec2> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().map(Vec2::from_array).collect())
                .unwrap_or_else(|| vec![Vec2::ZERO; positions.len()]);
            let idx: Vec<u32> = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());
            let tangents: Vec<Vec4> = reader
                .read_tangents()
                .map(|it| it.map(Vec4::from_array).collect())
                .unwrap_or_else(|| compute_tangents(&positions, &normals, &uvs, &idx));

            let base = out.positions.len() as u32;
            for (i, p) in positions.iter().enumerate() {
                out.positions.push(world.transform_point3(*p));
                let n = normal_mat.transform_vector3(normals[i]);
                out.normals.push(n.normalize_or_zero());
                let t = world.transform_vector3(tangents[i].truncate()).normalize_or_zero();
                out.tangents.push(Vec4::new(t.x, t.y, t.z, tangents[i].w));
                out.uvs.push(uvs[i]);
                groups.push(group);
            }
            let mat_idx = prim.material().index().unwrap_or(0) as u32;
            for tri in idx.chunks_exact(3) {
                out.indices.push([base + tri[0], base + tri[1], base + tri[2]]);
                out.tri_material.push(mat_idx);
            }
        }
    }
    for child in node.children() {
        walk_node(&child, world, buffers, out, group, groups)?;
    }
    Ok(())
}

/// Per-vertex tangents from positions + UVs (Lengyel) when the glTF omits them.
fn compute_tangents(positions: &[Vec3], normals: &[Vec3], uvs: &[Vec2], idx: &[u32]) -> Vec<Vec4> {
    let mut tan = vec![Vec3::ZERO; positions.len()];
    let mut bit = vec![Vec3::ZERO; positions.len()];
    for tri in idx.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let e1 = positions[i1] - positions[i0];
        let e2 = positions[i2] - positions[i0];
        let d1 = uvs[i1] - uvs[i0];
        let d2 = uvs[i2] - uvs[i0];
        let denom = d1.x * d2.y - d2.x * d1.y;
        if denom.abs() < 1e-12 {
            continue;
        }
        let r = 1.0 / denom;
        let t = (e1 * d2.y - e2 * d1.y) * r;
        let b = (e2 * d1.x - e1 * d2.x) * r;
        for &i in &[i0, i1, i2] {
            tan[i] += t;
            bit[i] += b;
        }
    }
    (0..positions.len())
        .map(|i| {
            let n = normals[i];
            // Gram-Schmidt orthonormalize the accumulated tangent against the normal.
            let tang = (tan[i] - n * n.dot(tan[i])).normalize_or_zero();
            let w = if n.cross(tang).dot(bit[i]) < 0.0 { -1.0 } else { 1.0 };
            Vec4::new(tang.x, tang.y, tang.z, w)
        })
        .collect()
}

fn decode_image(img: &gltf::image::Data, srgb: bool) -> Result<Texture> {
    use gltf::image::Format;
    let (w, h) = (img.width as usize, img.height as usize);
    let n = w * h;
    let mut data = vec![0.0f32; n * 4];
    let to_lin = |v: u8| -> f32 {
        let f = v as f32 / 255.0;
        if srgb {
            if f <= 0.04045 {
                f / 12.92
            } else {
                ((f + 0.055) / 1.055).powf(2.4)
            }
        } else {
            f
        }
    };
    match img.format {
        Format::R8G8B8 => {
            for i in 0..n {
                data[i * 4] = to_lin(img.pixels[i * 3]);
                data[i * 4 + 1] = to_lin(img.pixels[i * 3 + 1]);
                data[i * 4 + 2] = to_lin(img.pixels[i * 3 + 2]);
                data[i * 4 + 3] = 1.0;
            }
        }
        Format::R8G8B8A8 => {
            for i in 0..n {
                data[i * 4] = to_lin(img.pixels[i * 4]);
                data[i * 4 + 1] = to_lin(img.pixels[i * 4 + 1]);
                data[i * 4 + 2] = to_lin(img.pixels[i * 4 + 2]);
                data[i * 4 + 3] = img.pixels[i * 4 + 3] as f32 / 255.0;
            }
        }
        Format::R8 => {
            for i in 0..n {
                let v = to_lin(img.pixels[i]);
                data[i * 4] = v;
                data[i * 4 + 1] = v;
                data[i * 4 + 2] = v;
                data[i * 4 + 3] = 1.0;
            }
        }
        // PNG luminance+alpha (e.g. the DJI_FPV asset's masks).
        Format::R8G8 => {
            for i in 0..n {
                let v = to_lin(img.pixels[i * 2]);
                data[i * 4] = v;
                data[i * 4 + 1] = v;
                data[i * 4 + 2] = v;
                data[i * 4 + 3] = img.pixels[i * 2 + 1] as f32 / 255.0;
            }
        }
        other => bail!("unsupported glTF image format {other:?}"),
    }
    Ok(Texture::from_base(TexLevel { w, h, data }))
}
