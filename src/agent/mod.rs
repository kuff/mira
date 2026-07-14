//! Agent interface (the minimal core CM6, P0 §4.8 / WS7).
//!
//! The agent-first surface VISION calls a pillar: a declarative scenario schema
//! (`docs/schema/scenario.v0.json`, the canonical schema home) with neutral
//! names, strict validation (`deny_unknown_fields` — unknown input is an error,
//! never a guess), and **errors that teach** (`{code, message, hint, path}`),
//! plus five clap-free verbs:
//!
//! - [`schema`]  — print a committed JSON Schema (agents self-serve the contract).
//! - [`render`]  — resolve a scenario → render N frames → COCO + PNG + extras +
//!   manifest through the v2 [`crate::writers`] pipeline.
//! - [`preview`] — a capped `render` (≤512 px, ≤8 frames) for a seconds-scale look.
//! - [`inspect`] — a machine-readable scene report (per-target px size + range +
//!   class/is_target mix + band set + sensor summary + seed tree). For a run dir
//!   it reads the manifest + delivered GT (no re-render); for a spec it estimates.
//! - [`audit`]   — recompute label integrity from delivered bytes (manifest hash
//!   verify + box↔mask tightness re-derived from every RLE + replay-hardware
//!   flag); nonzero exit on any mismatch.
//!
//! The render path is **zero-external-asset** by default (procedural quadcopter +
//! procedural gradient sky), so a stranger renders `examples/smoke.json` in a
//! clean checkout with no downloads (the minimal core acceptance 5). glTF drones + HDRI
//! skies keep working via `--assets-root` (local only, never in the repo).
//!
//! The live-scenario schema section is DEFERRED (the minimal core §2 WS7).
//! Completed by: the spectral-core milestone §4.8 (live loop schema + MCP server).

use crate::gt::{self, Annotations, Class, ObjectAnn};
use crate::illum::sky::GradientSky;
use crate::kernel::manifest::{now_unix_ms, GpuIdentity, RunManifest};
use crate::kernel::splitmix64;
use crate::kernel::streams::Streams;
use crate::mathx::{basis, quat_euler_lh, DEG2RAD};
use crate::consts::OBJECT_INSTANCE_ID_BASE;
use crate::sensor::{
    BandPage, FocalPlaneStage, Psf as SensorPsf, SensorCtx, SensorError, SensorModel,
};
use crate::writers::{BandFrames, Writer};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The on-disk schema version stamped into agent reports (tracks the writer
/// [`crate::writers::SCHEMA_VERSION`]).
pub const SCHEMA_VERSION: &str = crate::writers::SCHEMA_VERSION;

/// Nominal drone silhouette diameter [m] used to *estimate* pixel size when
/// `inspect` runs on a scenario spec (no render). A real run reports the measured
/// mask extent instead; this is only the analytic estimate.
const NOMINAL_DRONE_DIAMETER_M: f32 = 0.30;

/// `preview` caps (P0 §4.8 / the minimal core §2): the long-side pixel budget and the
/// total-frame budget. Both are hard ceilings on the delivered output.
const PREVIEW_MAX_PX: usize = 512;
const PREVIEW_MAX_FRAMES: usize = 8;

// ---------------------------------------------------------------------------
// Structured, teaching errors ({code, message, hint, path}) — P0 §4.8.
// ---------------------------------------------------------------------------

/// An agent-facing error carrying a machine code, a human message, a teaching
/// `hint`, and the input `path` it concerns. Serializes to the `{code, message,
/// hint, path}` JSON contract in `--format json` mode.
#[derive(Debug, Clone, Serialize)]
pub struct AgentError {
    pub code: String,
    pub message: String,
    pub hint: String,
    pub path: String,
}

impl AgentError {
    pub fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
        path: impl Into<String>,
    ) -> Self {
        AgentError {
            code: code.into(),
            message: message.into(),
            hint: hint.into(),
            path: path.into(),
        }
    }

    fn to_value(&self) -> Value {
        json!({"error": {"code": self.code, "message": self.message, "hint": self.hint, "path": self.path}})
    }
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {} ({})\n  hint: {}", self.code, self.message, self.path, self.hint)
    }
}

impl std::error::Error for AgentError {}

type AgentResult<T> = std::result::Result<T, AgentError>;

// ---------------------------------------------------------------------------
// Sampled-parameter types — {fixed:x} | {uniform:[a,b]} | {choice:[...]}.
// ---------------------------------------------------------------------------

/// A number resolved from a seeded substream. Externally tagged so the JSON is
/// exactly `{"fixed": x}` / `{"uniform": [a,b]}` / `{"choice": [...]}`; an
/// unknown tag is a hard error (the schema's `oneOf`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplerNumber {
    Fixed(f32),
    Uniform([f32; 2]),
    Choice(Vec<f32>),
}

impl SamplerNumber {
    fn resolve(&self, s: &mut Streams, path: &str, field: &str) -> AgentResult<f32> {
        match self {
            SamplerNumber::Fixed(x) => Ok(*x),
            SamplerNumber::Uniform([a, b]) => Ok(s.range_f32(*a, *b)),
            SamplerNumber::Choice(v) => {
                if v.is_empty() {
                    return Err(AgentError::new(
                        "empty_choice",
                        format!("`{field}` has an empty choice list"),
                        "a `choice` sampler needs at least one option",
                        path,
                    ));
                }
                Ok(v[s.next_below(v.len() as u64) as usize])
            }
        }
    }
    fn fixed(x: f32) -> Self {
        SamplerNumber::Fixed(x)
    }
}

/// A string resolved from a seeded substream (fixed value or a choice list).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplerString {
    Fixed(String),
    Choice(Vec<String>),
}

impl SamplerString {
    fn resolve(&self, s: &mut Streams, path: &str, field: &str) -> AgentResult<String> {
        match self {
            SamplerString::Fixed(x) => Ok(x.clone()),
            SamplerString::Choice(v) => {
                if v.is_empty() {
                    return Err(AgentError::new(
                        "empty_choice",
                        format!("`{field}` has an empty choice list"),
                        "a `choice` sampler needs at least one option",
                        path,
                    ));
                }
                Ok(v[s.next_below(v.len() as u64) as usize].clone())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario schema v0 (mirrors docs/schema/scenario.v0.json).
// ---------------------------------------------------------------------------

fn default_schema_version() -> String {
    SCHEMA_VERSION.to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    pub name: String,
    pub seed: u64,
    pub output: Output,
    pub assets: Assets,
    pub sky: Sky,
    pub camera: Camera,
    pub object: ObjectSpec,
    #[serde(default)]
    pub sensor: Sensor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Stills,
    Clips,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub mode: Mode,
    pub count: u32,
    #[serde(default = "one")]
    pub clip_length: u32,
    #[serde(default = "fps_default")]
    pub fps: f32,
    pub width: u32,
    pub height: u32,
}
fn one() -> u32 {
    1
}
fn fps_default() -> f32 {
    30.0
}

impl Output {
    /// Frames per iteration (1 for stills).
    fn frames_per_iter(&self) -> u32 {
        match self.mode {
            Mode::Stills => 1,
            Mode::Clips => self.clip_length.max(1),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assets {
    pub drone: DroneAsset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DroneSource {
    Procedural,
    Gltf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DroneAsset {
    pub source: DroneSource,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub procgen_seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkySource {
    Procedural,
    Hdri,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sky {
    pub source: SkySource,
    #[serde(default)]
    pub hdri: Option<SamplerString>,
    #[serde(default = "exposure_default")]
    pub exposure_ev: SamplerNumber,
}
fn exposure_default() -> SamplerNumber {
    SamplerNumber::fixed(13.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    #[serde(default = "camera_position_default")]
    pub position_m: [f32; 3],
    pub pitch_up_deg: SamplerNumber,
    pub yaw_deg: SamplerNumber,
    pub vfov_deg: SamplerNumber,
}
fn camera_position_default() -> [f32; 3] {
    [0.0, 2.0, -3.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectSpec {
    #[serde(default = "class_default")]
    pub class: String,
    #[serde(default = "bool_true")]
    pub is_target: bool,
    pub range_m: SamplerNumber,
    #[serde(default = "zero_num")]
    pub azimuth_deg: SamplerNumber,
    #[serde(default = "zero_num")]
    pub elevation_deg: SamplerNumber,
    #[serde(default = "zero_num")]
    pub yaw_deg: SamplerNumber,
    #[serde(default = "zero_num")]
    pub pitch_deg: SamplerNumber,
    #[serde(default = "zero_num")]
    pub roll_deg: SamplerNumber,
}
fn class_default() -> String {
    "drone".into()
}
fn bool_true() -> bool {
    true
}
fn zero_num() -> SamplerNumber {
    SamplerNumber::fixed(0.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sensor {
    #[serde(default)]
    pub psf: Option<Psf>,
    #[serde(default = "fnum_default")]
    pub f_number: SamplerNumber,
    #[serde(default = "iso_default")]
    pub iso: SamplerNumber,
    #[serde(default = "shutter_default")]
    pub shutter_s: SamplerNumber,
    #[serde(default)]
    pub noise: bool,
}
fn fnum_default() -> SamplerNumber {
    SamplerNumber::fixed(8.0)
}
fn iso_default() -> SamplerNumber {
    SamplerNumber::fixed(200.0)
}
fn shutter_default() -> SamplerNumber {
    SamplerNumber::fixed(1.0 / 200.0)
}
impl Default for Sensor {
    fn default() -> Self {
        Sensor {
            psf: None,
            f_number: fnum_default(),
            iso: iso_default(),
            shutter_s: shutter_default(),
            noise: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsfKind {
    Gaussian,
    Airy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Psf {
    pub kind: PsfKind,
    #[serde(default)]
    pub sigma_px: Option<SamplerNumber>,
    #[serde(default)]
    pub defocus_waves: Option<SamplerNumber>,
}

impl Scenario {
    /// Parse + validate a scenario from JSON text, mapping serde failures to the
    /// teaching-error contract. `path` is only used for error reporting.
    pub fn parse(text: &str, path: &str) -> AgentResult<Scenario> {
        let text = text.trim_start_matches('\u{feff}');
        let sc: Scenario = serde_json::from_str(text).map_err(|e| {
            let msg = e.to_string();
            let hint = if msg.contains("unknown field") {
                "unknown fields are rejected; run `mira schema` to see every accepted field"
            } else if msg.contains("missing field") {
                "a required field is absent; run `mira schema` for the required set"
            } else {
                "the scenario is not valid v0 JSON; run `mira schema` for the contract"
            };
            AgentError::new("invalid_scenario", msg, hint, path)
        })?;
        sc.validate(path)?;
        Ok(sc)
    }

    fn validate(&self, path: &str) -> AgentResult<()> {
        if self.output.count == 0 {
            return Err(AgentError::new(
                "empty_output",
                "output.count must be >= 1",
                "set output.count to the number of stills or clips to render",
                path,
            ));
        }
        if matches!(self.assets.drone.source, DroneSource::Gltf) && self.assets.drone.model.is_none()
        {
            return Err(AgentError::new(
                "missing_model",
                "assets.drone.source is `gltf` but no `model` was given",
                "set assets.drone.model, or use source `procedural` for the zero-asset quadcopter",
                path,
            ));
        }
        if matches!(self.sky.source, SkySource::Hdri) && self.sky.hdri.is_none() {
            return Err(AgentError::new(
                "missing_hdri",
                "sky.source is `hdri` but no `hdri` selection was given",
                "set sky.hdri to a slug, or use source `procedural` for the zero-asset gradient sky",
                path,
            ));
        }
        Ok(())
    }

    /// A stable content hash of the canonicalized scenario (for the manifest's
    /// `scenario_spec_hash`). Order-independent, no heritage hash.
    fn spec_hash(&self) -> String {
        let v = serde_json::to_value(self).unwrap_or(Value::Null);
        hash_bytes(canonical_json(&v).as_bytes())
    }
}

/// Map a class string to the GT enum (validated by the scenario schema's enum).
fn class_of(name: &str) -> Class {
    match name {
        "bird" => Class::Bird,
        "person" => Class::Person,
        "vehicle" => Class::Vehicle,
        "drone" => Class::Drone,
        _ => Class::Unknown,
    }
}

// ---------------------------------------------------------------------------
// Verb dispatch.
// ---------------------------------------------------------------------------

/// Verb names this module owns (checked by `main` before the legacy flag parser).
pub const VERBS: &[&str] = &["schema", "render", "preview", "inspect", "audit"];

/// Common options parsed off the tail of a verb invocation.
struct Opts {
    json: bool,
    assets_root: PathBuf,
    cache_dir: PathBuf,
    out_root: Option<PathBuf>,
    run_id: Option<String>,
    positional: Vec<String>,
}

fn parse_opts(rest: &[String]) -> AgentResult<Opts> {
    let mut o = Opts {
        json: false,
        assets_root: PathBuf::from("assets"),
        cache_dir: PathBuf::from(".cache/hdri"),
        out_root: None,
        run_id: None,
        positional: Vec::new(),
    };
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--format" => {
                let v = it.next().ok_or_else(|| {
                    AgentError::new("bad_args", "--format needs a value", "use `--format json`", "")
                })?;
                o.json = v == "json";
            }
            "--json" => o.json = true,
            "--assets-root" => {
                o.assets_root = PathBuf::from(next_val(&mut it, "--assets-root")?);
            }
            "--cache-dir" => o.cache_dir = PathBuf::from(next_val(&mut it, "--cache-dir")?),
            "--out-root" => o.out_root = Some(PathBuf::from(next_val(&mut it, "--out-root")?)),
            "--run-id" => o.run_id = Some(next_val(&mut it, "--run-id")?),
            other if other.starts_with("--") => {
                return Err(AgentError::new(
                    "bad_args",
                    format!("unknown flag `{other}`"),
                    "run `mira <verb> --help` for accepted flags",
                    "",
                ));
            }
            _ => o.positional.push(a.clone()),
        }
    }
    Ok(o)
}

fn next_val(it: &mut std::slice::Iter<'_, String>, name: &str) -> AgentResult<String> {
    it.next()
        .cloned()
        .ok_or_else(|| AgentError::new("bad_args", format!("{name} needs a value"), "", ""))
}

/// Entry point called by `main` when `argv[1]` is one of [`VERBS`]. Returns the
/// process exit code. Prints structured JSON errors in `--format json` mode.
pub fn run(verb: &str, rest: &[String]) -> i32 {
    let opts = match parse_opts(rest) {
        Ok(o) => o,
        Err(e) => return emit_err(&e, false),
    };
    let result = match verb {
        "schema" => schema(&opts),
        "render" => render(&opts, false),
        "preview" => render(&opts, true),
        "inspect" => inspect(&opts),
        "audit" => return audit(&opts),
        _ => Err(AgentError::new("unknown_verb", format!("unknown verb `{verb}`"), "", "")),
    };
    match result {
        Ok(v) => {
            // Verbs already print on success; nothing more to do unless they
            // return a JSON value to echo.
            if !v.is_null() {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            }
            0
        }
        Err(e) => emit_err(&e, opts.json),
    }
}

fn emit_err(e: &AgentError, json: bool) -> i32 {
    if json {
        eprintln!("{}", serde_json::to_string_pretty(&e.to_value()).unwrap_or_default());
    } else {
        eprintln!("error: {e}");
    }
    1
}

// ---------------------------------------------------------------------------
// `schema` — print a committed JSON Schema.
// ---------------------------------------------------------------------------

const SCENARIO_SCHEMA: &str = include_str!("../../docs/schema/scenario.v0.json");
const EXTRAS_SCHEMA: &str = include_str!("../../docs/schema/extras.v0.json");
const INSPECT_SCHEMA: &str = include_str!("../../docs/schema/inspect.v0.json");
const AUDIT_SCHEMA: &str = include_str!("../../docs/schema/audit.v0.json");

fn schema(opts: &Opts) -> AgentResult<Value> {
    let which = opts.positional.first().map(String::as_str).unwrap_or("scenario");
    let s = match which {
        "scenario" => SCENARIO_SCHEMA,
        "extras" => EXTRAS_SCHEMA,
        "inspect" => INSPECT_SCHEMA,
        "audit" => AUDIT_SCHEMA,
        other => {
            return Err(AgentError::new(
                "unknown_schema",
                format!("no schema named `{other}`"),
                "known schemas: scenario, extras, inspect, audit",
                "",
            ))
        }
    };
    // The file is already JSON; print it verbatim so the committed schema is the
    // single source of truth (no hand-duplicated copy in code).
    print!("{s}");
    if !s.ends_with('\n') {
        println!();
    }
    Ok(Value::Null)
}

// ---------------------------------------------------------------------------
// `render` / `preview` — resolve a scenario and drive the v2 writer pipeline.
// ---------------------------------------------------------------------------

/// The scene backdrop: either the procedural gradient sky (zero-asset) or a
/// loaded HDRI env.
enum SkyBackend {
    Gradient(GradientSky),
    Hdri(crate::hdri::EnvMap),
}
impl SkyBackend {
    fn env(&self) -> &crate::hdri::EnvMap {
        match self {
            SkyBackend::Gradient(g) => g.env(),
            SkyBackend::Hdri(e) => e,
        }
    }
}

fn read_scenario(opts: &Opts) -> AgentResult<(Scenario, String)> {
    let path = opts.positional.first().ok_or_else(|| {
        AgentError::new(
            "missing_spec",
            "no scenario file given",
            "usage: mira render <scenario.json>",
            "",
        )
    })?;
    let text = std::fs::read_to_string(path).map_err(|e| {
        AgentError::new("read_failed", format!("cannot read scenario: {e}"), "check the path", path)
    })?;
    let sc = Scenario::parse(&text, path)?;
    Ok((sc, path.clone()))
}

fn render(opts: &Opts, preview: bool) -> AgentResult<Value> {
    let (sc, spec_path) = read_scenario(opts)?;

    // Preview caps (P0 §4.8 / the minimal core §2): ≤PREVIEW_MAX_PX on the long side
    // (aspect preserved) and ≤PREVIEW_MAX_FRAMES total frames.
    let (mut w, mut h) = (sc.output.width as usize, sc.output.height as usize);
    let mut iters = sc.output.count as usize;
    let mut frames_per_iter = sc.output.frames_per_iter() as usize;
    if preview {
        let long = w.max(h) as f32;
        if long > PREVIEW_MAX_PX as f32 {
            let s = PREVIEW_MAX_PX as f32 / long;
            w = ((w as f32 * s).round() as usize).max(1);
            h = ((h as f32 * s).round() as usize).max(1);
        }
        // Cap *total* delivered frames. The per-clip count is clamped first so a
        // single clip_length>PREVIEW_MAX_FRAMES clip is truncated (not rendered
        // in full), then the iteration count; both `register_video` and the
        // frame loop below read the clamped `frames_per_iter`, so the COCO video
        // metadata matches the frames actually written.
        frames_per_iter = frames_per_iter.min(PREVIEW_MAX_FRAMES).max(1);
        let cap = (PREVIEW_MAX_FRAMES / frames_per_iter).max(1);
        iters = iters.min(cap);
    }
    let aspect = w as f32 / h as f32;

    // Assets: procedural (zero-asset) by default, or local glTF/HDRI.
    let mesh = match sc.assets.drone.source {
        DroneSource::Procedural => crate::assets::procgen::quadcopter(sc.assets.drone.procgen_seed),
        DroneSource::Gltf => {
            let model = sc.assets.drone.model.as_deref().unwrap_or("");
            crate::assets::load_drone(&opts.assets_root, model).map_err(|e| {
                AgentError::new(
                    "asset_load_failed",
                    format!("loading glTF drone `{model}`: {e}"),
                    "pass --assets-root <dir> pointing at your local models, or use source `procedural`",
                    &spec_path,
                )
            })?
        }
    };

    // Root seed tree.
    let root = Streams::root(sc.seed);

    // Sky backend (built once; procedural is deterministic and asset-free).
    let sky_backend = match sc.sky.source {
        SkySource::Procedural => SkyBackend::Gradient(GradientSky::daylight().build()),
        SkySource::Hdri => {
            // Resolve the (fixed/choice) slug on the sky substream for iteration 0.
            let mut sky_s = root.fork("sky").fork_frame(0);
            let sel = sc.sky.hdri.as_ref().ok_or_else(|| {
                AgentError::new("missing_hdri", "sky.source=hdri needs `hdri`", "set sky.hdri", &spec_path)
            })?;
            let slug = sel.resolve(&mut sky_s, &spec_path, "sky.hdri")?;
            let path = crate::registry::hdr_path(&opts.assets_root, &slug);
            let env = crate::hdri::EnvMap::load(&path, &opts.cache_dir, &slug, crate::hdri::DEFAULT_BG_W)
                .map_err(|e| {
                    AgentError::new(
                        "asset_load_failed",
                        format!("loading HDRI `{slug}`: {e}"),
                        "pass --assets-root <dir>, or use sky.source `procedural`",
                        &spec_path,
                    )
                })?;
            SkyBackend::Hdri(env)
        }
    };

    // Run directory.
    let out_root = opts.out_root.clone().unwrap_or_else(|| PathBuf::from("data/runs"));
    let run_id = opts.run_id.clone().unwrap_or_else(|| {
        if preview {
            format!("{}-preview", sc.name)
        } else {
            sc.name.clone()
        }
    });
    let run_dir = out_root.join(&run_id);

    // Fixed-timestep clock (rational dt; rounds fps to an integer denominator).
    let fps = sc.output.fps;
    let fps_u = fps.round().max(1.0) as u32;
    let clock = crate::kernel::clock::SimClock::from_fps(fps_u).map_err(|e| {
        AgentError::new("bad_clock", format!("{e:?}"), "output.fps must be > 0", &spec_path)
    })?;

    // Sensor summary (resolved at iteration 0) for the manifest + inspect.
    let sensor_summary = sensor_summary(&sc, &root, &spec_path)?;

    // The v2 SensorModel, built from the scenario's sensor block and applied
    // CPU-side on the DisplayRgb readback (P0 §4.3; the minimal core CM4 — the identical
    // stack the batch path uses, so the flagship verb delivers modeled optics/gain
    // instead of raw render bytes). Under the v1-equivalence config (no lens PSF,
    // unit gains, DisplayRgb) `apply` is a byte-exact passthrough, so the
    // regression goldens are undisturbed; a non-trivial `sensor.psf` now actually
    // blurs the delivered image. Built once (params are per-run, iteration 0).
    let sensor_model = build_sensor_model(&sc, &root, &spec_path)?;
    let sensor_root = root.fork("sensor");

    // Manifest: root seed, spec hash, clock, headless (CPU) identity, radiometric
    // false (D13), band set (RGB+NIR, NIR zero-filled), sensor section.
    let mut manifest = RunManifest::new(sc.seed, sc.spec_hash(), clock);
    manifest.cli_args = std::env::args().skip(1).collect();
    manifest.radiometric = false;
    manifest.band_set = json!({"bands": ["R", "G", "B", "NIR"], "radiometric": false});
    manifest.sensor_model_hash = Some(hash_bytes(sensor_summary.to_string().as_bytes()));
    manifest.set_section("sensor", sensor_summary);
    manifest.set_section(
        "scenario",
        json!({"name": sc.name, "spec_path": spec_path, "preview": preview}),
    );
    manifest.wall_start_unix_ms = Some(now_unix_ms());

    // Writers: COCO (writes the manifest at finish) + PNG frames + extras sidecar.
    let mut coco = Box::new(crate::writers::coco::CocoWriter::new(&run_dir));
    let mut frames = Box::new(crate::writers::frames::FrameWriter::new(&run_dir).with_raw(false));
    let mut extras = Box::new(crate::writers::extras::ExtrasWriter::new(&run_dir));
    for wr in [
        &mut *coco as &mut dyn Writer,
        &mut *frames as &mut dyn Writer,
        &mut *extras as &mut dyn Writer,
    ] {
        wr.begin(&manifest).map_err(writer_err(&run_dir))?;
    }

    let is_clips = matches!(sc.output.mode, Mode::Clips);
    let mut frame_no: i32 = 0;
    for seq in 0..iters {
        if is_clips {
            coco.register_video(seq as i32, frames_per_iter as i32, fps);
        }
        // Resolve the (fixed/uniform/choice) scene once per iteration.
        let scene0 = resolve_scene(&sc, &root, seq, aspect, &spec_path)?;
        for step in 0..frames_per_iter {
            let fscene = scene0.to_frame_scene(seq as i32, aspect);
            let mut fb = crate::render::render(&fscene, &mesh, sky_backend.env(), &[], w, h);
            let mut rgb = crate::post::process(&mut fb.color, w, h, &fscene);
            // v2 sensor stage on the delivered readback (identity passthrough
            // under v1-equiv; real optics/gain otherwise).
            apply_sensor_stage(&sensor_model, &sensor_root, frame_no as u64, &mut rgb, w, h)
                .map_err(|e| {
                    AgentError::new(
                        "sensor_failed",
                        format!("sensor stage failed: {e}"),
                        "check the scenario `sensor` block (psf/f_number)",
                        &spec_path,
                    )
                })?;
            let ann = build_annotations(
                &sc,
                &fscene,
                &fb.instance,
                w,
                h,
                frame_no,
                seq as i32,
                step as i32,
                if is_clips { Some(seq as i32) } else { None },
                fps,
            );
            let band = BandFrames::display(w, h, rgb);
            for wr in [
                &mut *coco as &mut dyn Writer,
                &mut *frames as &mut dyn Writer,
                &mut *extras as &mut dyn Writer,
            ] {
                wr.frame(&ann, &band).map_err(writer_err(&run_dir))?;
            }
            frame_no += 1;
        }
    }

    coco.finish().map_err(writer_err(&run_dir))?;
    frames.finish().map_err(writer_err(&run_dir))?;
    extras.finish().map_err(writer_err(&run_dir))?;

    let summary = json!({
        "run_dir": run_dir.to_string_lossy(),
        "frames": frame_no,
        "sequences": iters,
        "width": w,
        "height": h,
        "preview": preview,
    });
    if opts.json {
        println!("{}", serde_json::to_string_pretty(&summary).unwrap_or_default());
    } else {
        eprintln!(
            "mira {}: {} frames ({} sequences) {}x{} → {}",
            if preview { "preview" } else { "render" },
            frame_no,
            iters,
            w,
            h,
            run_dir.display()
        );
    }
    Ok(Value::Null)
}

fn writer_err(run_dir: &Path) -> impl Fn(crate::writers::WriterError) -> AgentError + '_ {
    move |e| {
        AgentError::new(
            "writer_failed",
            format!("writer error: {e}"),
            "the run directory may be unwritable or a frame dimension disagreed",
            run_dir.to_string_lossy(),
        )
    }
}

/// A resolved (concrete-valued) scene for one iteration.
struct ResolvedScene {
    cam_pos: Vec3,
    cam_rot: Quat,
    vfov_deg: f32,
    iso: f32,
    shutter_s: f32,
    f_number: f32,
    exposure_ev: f32,
    hdri_slug: String,
    drone_pos: Vec3,
    drone_rot: Quat,
}

impl ResolvedScene {
    fn to_frame_scene(&self, iteration: i32, aspect: f32) -> crate::scene::FrameScene {
        let mut fs = crate::scene::FrameScene::new(iteration, aspect);
        fs.camera.position = self.cam_pos;
        fs.camera.rotation = self.cam_rot;
        fs.camera.vfov_deg = self.vfov_deg;
        fs.camera.aspect = aspect;
        fs.camera.iso = self.iso;
        fs.camera.shutter_sec = self.shutter_s;
        fs.camera.aperture = self.f_number;
        fs.drone.position = self.drone_pos;
        fs.drone.rotation = self.drone_rot;
        fs.sky.hdri_slug = self.hdri_slug.clone();
        fs.sky.exposure_ev = self.exposure_ev;
        fs
    }
}

fn resolve_scene(
    sc: &Scenario,
    root: &Streams,
    seq: usize,
    _aspect: f32,
    path: &str,
) -> AgentResult<ResolvedScene> {
    let mut cam_s = root.fork("camera").fork_frame(seq as u64);
    let mut obj_s = root.fork("object").fork_frame(seq as u64);
    let mut sky_s = root.fork("sky").fork_frame(seq as u64);

    let pitch_up = sc.camera.pitch_up_deg.resolve(&mut cam_s, path, "camera.pitch_up_deg")?;
    let yaw = sc.camera.yaw_deg.resolve(&mut cam_s, path, "camera.yaw_deg")?;
    let vfov = sc.camera.vfov_deg.resolve(&mut cam_s, path, "camera.vfov_deg")?;
    let cam_pos = Vec3::from(sc.camera.position_m);
    // Camera rotation: pitch the optical axis up (negative euler-x), yaw about +Y.
    let cam_rot = quat_euler_lh(-pitch_up, yaw, 0.0);

    let range = sc.object.range_m.resolve(&mut obj_s, path, "object.range_m")?;
    let az = sc.object.azimuth_deg.resolve(&mut obj_s, path, "object.azimuth_deg")?;
    let el = sc.object.elevation_deg.resolve(&mut obj_s, path, "object.elevation_deg")?;
    let oyaw = sc.object.yaw_deg.resolve(&mut obj_s, path, "object.yaw_deg")?;
    let opitch = sc.object.pitch_deg.resolve(&mut obj_s, path, "object.pitch_deg")?;
    let oroll = sc.object.roll_deg.resolve(&mut obj_s, path, "object.roll_deg")?;

    // Place the object along the optical axis, offset by azimuth/elevation, at range.
    let (right, up, forward) = basis(cam_rot);
    let dir = (Quat::from_axis_angle(up, az * DEG2RAD)
        * Quat::from_axis_angle(right, el * DEG2RAD))
        * forward;
    let drone_pos = cam_pos + dir.normalize_or_zero() * range.max(0.0);
    let drone_rot = quat_euler_lh(opitch, oyaw, oroll);

    let exposure = sc.sky.exposure_ev.resolve(&mut sky_s, path, "sky.exposure_ev")?;
    let hdri_slug = match (&sc.sky.source, &sc.sky.hdri) {
        (SkySource::Hdri, Some(sel)) => sel.resolve(&mut sky_s, path, "sky.hdri")?,
        _ => "procedural-gradient-sky".to_string(),
    };

    // Sensor knobs (resolved on a per-iteration sensor stream).
    let mut sensor_s = root.fork("sensor").fork_frame(seq as u64);
    let iso = sc.sensor.iso.resolve(&mut sensor_s, path, "sensor.iso")?;
    let shutter_s = sc.sensor.shutter_s.resolve(&mut sensor_s, path, "sensor.shutter_s")?;
    let f_number = sc.sensor.f_number.resolve(&mut sensor_s, path, "sensor.f_number")?;

    Ok(ResolvedScene {
        cam_pos,
        cam_rot,
        vfov_deg: vfov,
        iso,
        shutter_s,
        f_number,
        exposure_ev: exposure,
        hdri_slug,
        drone_pos,
        drone_rot,
    })
}

/// Round an `f32` to a clean `f64` decimal for the manifest summary. The
/// manifest's content hash canonicalizes numbers by their JSON text, and an
/// `f32`→`f64` widening leaves a long tail (`9.4f32` → `9.399999618530273`) whose
/// representation is fragile across the manifest's flattened-section round-trip;
/// quantizing the *summary* to 6 decimals keeps `audit` byte-stable without
/// touching the full-precision values the renderer actually uses.
fn clean(x: f32) -> f64 {
    ((x as f64) * 1e6).round() / 1e6
}

fn sensor_summary(sc: &Scenario, root: &Streams, path: &str) -> AgentResult<Value> {
    let mut s = root.fork("sensor").fork_frame(0);
    let iso = sc.sensor.iso.resolve(&mut s, path, "sensor.iso")?;
    let shutter = sc.sensor.shutter_s.resolve(&mut s, path, "sensor.shutter_s")?;
    let fnum = sc.sensor.f_number.resolve(&mut s, path, "sensor.f_number")?;
    let psf = match &sc.sensor.psf {
        Some(p) => {
            let mut j = json!({"kind": format!("{:?}", p.kind).to_lowercase()});
            if let Some(v) = &p.sigma_px {
                j["sigma_px"] = json!(clean(v.resolve(&mut s, path, "sensor.psf.sigma_px")?));
            }
            if let Some(v) = &p.defocus_waves {
                j["defocus_waves"] =
                    json!(clean(v.resolve(&mut s, path, "sensor.psf.defocus_waves")?));
            }
            j
        }
        None => Value::Null,
    };
    Ok(json!({
        "f_number": clean(fnum),
        "iso": clean(iso),
        "shutter_s": clean(shutter),
        "noise": sc.sensor.noise,
        "psf": psf,
        "applied": true,
        "note": "the minimal core applies the SensorModel CPU-side on the DisplayRgb readback (optics PSF + digital gain in linear light; noise is a RawDn-only path, OFF here). mira-p0 WS5 moves the identical apply into WGSL.",
    }))
}

/// Build the run's [`SensorModel`] from the scenario `sensor` block. Starts from
/// the committed v1-equivalence config (`fixtures/sensor_v1_equiv.json` — identity
/// lens, unit gains, `DisplayRgb`) and overrides the optics the scenario names, so
/// a scenario with no `psf` is a byte-exact passthrough (regression goldens hold)
/// while a real `sensor.psf` is actually applied. Params are resolved at iteration
/// 0 (matching [`sensor_summary`]).
fn build_sensor_model(sc: &Scenario, root: &Streams, path: &str) -> AgentResult<SensorModel> {
    let mut s = root.fork("sensor").fork_frame(0);
    let fnum = sc.sensor.f_number.resolve(&mut s, path, "sensor.f_number")?;
    let mut model = SensorModel::v1_equiv();
    model.optics.f_number = fnum;
    model.optics.psf = match &sc.sensor.psf {
        // No lens PSF ⇒ identity blur (D11: the only fixed AA/reconstruction blur
        // is owned by the renderer, not the lens).
        None => SensorPsf::Gaussian { sigma_px: 0.0 },
        Some(p) => match p.kind {
            PsfKind::Gaussian => {
                let sigma = match &p.sigma_px {
                    Some(v) => v.resolve(&mut s, path, "sensor.psf.sigma_px")?,
                    None => 0.0,
                };
                SensorPsf::Gaussian { sigma_px: sigma }
            }
            PsfKind::Airy => {
                let defocus = match &p.defocus_waves {
                    Some(v) => v.resolve(&mut s, path, "sensor.psf.defocus_waves")?,
                    None => 0.0,
                };
                SensorPsf::Airy { defocus_waves: defocus }
            }
        },
    };
    // Noise is only drawn in the RawDn electron chain; DisplayRgb never applies it,
    // but carry the scenario's intent so the model is honest. (Single-variant
    // until the P4 bolometer FPA lands — hence the irrefutable let.)
    let FocalPlaneStage::Electrons(fpa) = &mut model.fpa;
    fpa.enable_noise = sc.sensor.noise;
    Ok(model)
}

/// Run the [`SensorModel`] over a delivered 8-bit frame via the `BandPage` seam —
/// the identical call site the batch path uses (`dataset::apply_sensor_stage`).
/// Under v1-equiv this is byte-identity; a non-trivial lens PSF blurs the frame.
fn apply_sensor_stage(
    model: &SensorModel,
    root: &Streams,
    frame_idx: u64,
    rgb: &mut Vec<u8>,
    w: usize,
    h: usize,
) -> std::result::Result<(), SensorError> {
    let mut page = BandPage::from_display_rgb8(rgb, w, h);
    let mut ctx = SensorCtx::new(root.clone(), frame_idx);
    model.apply(&mut page, &mut ctx)?;
    *rgb = page.to_display_rgb8()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_annotations(
    sc: &Scenario,
    fscene: &crate::scene::FrameScene,
    instance: &[u32],
    w: usize,
    h: usize,
    frame_no: i32,
    seq: i32,
    step: i32,
    video_id: Option<i32>,
    fps: f32,
) -> Annotations {
    let derived = gt::derive::derive_from_instance(instance, w, h, OBJECT_INSTANCE_ID_BASE);
    let t_s = if fps > 0.0 { step as f32 / fps } else { 0.0 };
    let frame_meta = gt::FrameMeta::from_scene(fscene, frame_no, seq, step, video_id, t_s, w, h);
    let dp = fscene.drone.position;
    let range = (dp - fscene.camera.position).length();
    let (bbox_tight, mask_rle, px_area) = match &derived {
        Some(d) => (d.bbox_tight, d.rle.clone(), d.px_area),
        // Off-screen / no visible pixels: degenerate box + all-background mask, so
        // the extras sidecar still carries recoverable 3D GT (honest, not silent).
        None => ([0.0; 4], gt::Rle { counts: vec![(w * h) as u32], size: [h, w] }, 0.0),
    };
    let objects = vec![ObjectAnn {
        id: OBJECT_INSTANCE_ID_BASE,
        class: class_of(&sc.object.class),
        is_target: sc.object.is_target,
        bbox_tight,
        mask_rle,
        px_area,
        scr_measured: None,
        occlusion_fraction: 0.0,
        world_pos_m: [dp.x, dp.y, dp.z],
        range_m: range,
        // the minimal core v0 carries no trajectory (a P3 seam): a static object is an
        // honest zero velocity, never null.
        velocity_mps: [0.0, 0.0, 0.0],
        micro_motion: None,
    }];
    Annotations { frame: frame_meta, objects }
}

// ---------------------------------------------------------------------------
// `inspect` — machine-readable scene report.
// ---------------------------------------------------------------------------

fn inspect(opts: &Opts) -> AgentResult<Value> {
    let target = opts.positional.first().ok_or_else(|| {
        AgentError::new(
            "missing_target",
            "no run directory or scenario file given",
            "usage: mira inspect <run-dir|scenario.json>",
            "",
        )
    })?;
    let p = Path::new(target);
    let report = if p.is_dir() {
        inspect_run_dir(p)?
    } else {
        inspect_scenario(opts, target)?
    };
    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
    Ok(Value::Null)
}

fn inspect_run_dir(dir: &Path) -> AgentResult<Value> {
    let ann_path = dir.join("annotations.json");
    let ann: Value = read_json(&ann_path)?;
    let manifest = RunManifest::read(&dir.join("manifest.json")).ok();

    // category id → class name.
    let mut cat_name: std::collections::HashMap<i64, String> = Default::default();
    if let Some(cats) = ann.get("categories").and_then(Value::as_array) {
        for c in cats {
            if let (Some(id), Some(name)) = (c.get("id").and_then(Value::as_i64), c.get("name").and_then(Value::as_str)) {
                cat_name.insert(id, name.to_string());
            }
        }
    }

    let images = ann.get("images").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
    let mut class_mix: std::collections::BTreeMap<String, i64> = Default::default();
    let mut targets = Vec::new();
    let mut n_target = 0i64;
    let mut n_distractor = 0i64;
    if let Some(anns) = ann.get("annotations").and_then(Value::as_array) {
        for a in anns {
            let cat = a.get("category_id").and_then(Value::as_i64).unwrap_or(-1);
            let class = cat_name.get(&cat).cloned().unwrap_or_else(|| "unknown".into());
            *class_mix.entry(class.clone()).or_insert(0) += 1;
            let bbox = a.get("bbox").and_then(Value::as_array);
            let (pw, ph) = match bbox {
                Some(b) if b.len() == 4 => (
                    b[2].as_f64().unwrap_or(0.0),
                    b[3].as_f64().unwrap_or(0.0),
                ),
                _ => (0.0, 0.0),
            };
            let extras = a.get("extras");
            let is_target = extras
                .and_then(|e| e.get("is_target"))
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if is_target {
                n_target += 1;
            } else {
                n_distractor += 1;
            }
            let range = extras
                .and_then(|e| e.get("range_m"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let scr = extras.and_then(|e| e.get("scr_measured")).cloned().unwrap_or(Value::Null);
            targets.push(json!({
                "frame": a.get("image_id").and_then(Value::as_i64),
                "id": a.get("id").and_then(Value::as_i64).unwrap_or(0),
                "class": class,
                "is_target": is_target,
                "px_size": [pw, ph],
                "px_area": a.get("area").and_then(Value::as_f64),
                "range_m": range,
                "scr_measured": scr,
            }));
        }
    }

    let (band_set, radiometric, sensor, seed_tree) = match &manifest {
        Some(m) => {
            let bands = m
                .band_set
                .get("bands")
                .cloned()
                .unwrap_or_else(|| json!(["R", "G", "B", "NIR"]));
            let sensor = m.sections.get("sensor").cloned().unwrap_or(Value::Null);
            (
                bands,
                m.radiometric,
                sensor,
                json!({"root_seed": m.root_seed, "substreams": SUBSTREAMS}),
            )
        }
        None => (json!(["R", "G", "B", "NIR"]), false, Value::Null, Value::Null),
    };

    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "source": "run_dir",
        "path": dir.to_string_lossy(),
        "frame_count": images,
        "band_set": band_set,
        "radiometric": radiometric,
        "sensor": sensor,
        "seed_tree": seed_tree,
        "class_mix": class_mix,
        "is_target_mix": {"target": n_target, "distractor": n_distractor},
        "targets": targets,
    }))
}

/// The named substreams the render path forks (surfaced by `inspect` seed tree).
const SUBSTREAMS: &[&str] = &["assets.procgen", "sky", "camera", "object", "sensor"];

fn inspect_scenario(opts: &Opts, path: &str) -> AgentResult<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        AgentError::new("read_failed", format!("cannot read scenario: {e}"), "check the path", path)
    })?;
    let sc = Scenario::parse(&text, path)?;
    let root = Streams::root(sc.seed);
    let aspect = sc.output.width as f32 / sc.output.height as f32;
    let scene = resolve_scene(&sc, &root, 0, aspect, path)?;

    // Analytic pixel-size estimate: fx · diameter / range (pinhole, square pixels).
    let k = gt::K3x3::from_vfov(scene.vfov_deg, sc.output.width as usize, sc.output.height as usize);
    let range = (scene.drone_pos - scene.cam_pos).length().max(1e-3);
    let px = (k.fx * NOMINAL_DRONE_DIAMETER_M / range).max(0.0);
    let sensor = sensor_summary(&sc, &root, path)?;

    let frame_count = sc.output.count * sc.output.frames_per_iter();
    let is_t = sc.object.is_target;
    let class = sc.object.class.clone();
    let mut class_mix = serde_json::Map::new();
    class_mix.insert(class.clone(), json!(1));
    let _ = &opts.assets_root; // assets are irrelevant to an analytic spec inspect
    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "source": "scenario",
        "path": path,
        "frame_count": frame_count,
        "band_set": ["R", "G", "B", "NIR"],
        "radiometric": false,
        "sensor": sensor,
        "seed_tree": {"root_seed": sc.seed, "substreams": SUBSTREAMS},
        "class_mix": Value::Object(class_mix),
        "is_target_mix": {"target": if is_t {1} else {0}, "distractor": if is_t {0} else {1}},
        "targets": [json!({
            "id": OBJECT_INSTANCE_ID_BASE,
            "class": class,
            "is_target": is_t,
            "px_size": [px, px],
            "px_area": Value::Null,
            "range_m": range,
            "scr_measured": Value::Null,
            "estimated": true,
        })],
    }))
}

// ---------------------------------------------------------------------------
// `audit` — recompute label integrity from delivered bytes.
// ---------------------------------------------------------------------------

fn audit(opts: &Opts) -> i32 {
    let dir = match opts.positional.first() {
        Some(d) => PathBuf::from(d),
        None => {
            return emit_err(
                &AgentError::new(
                    "missing_target",
                    "no run directory given",
                    "usage: mira audit <run-dir>",
                    "",
                ),
                opts.json,
            )
        }
    };
    match audit_run_dir(&dir) {
        Ok((report, ok)) => {
            println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
            if ok {
                0
            } else {
                1
            }
        }
        Err(e) => emit_err(&e, opts.json),
    }
}

fn audit_run_dir(dir: &Path) -> AgentResult<(Value, bool)> {
    // 1. Manifest content-hash verification.
    let manifest_path = dir.join("manifest.json");
    let (manifest_check, manifest_gpu) = match RunManifest::read(&manifest_path) {
        Ok(m) => {
            let gpu = format!(
                "{} / {} / {}",
                m.gpu.adapter_name, m.gpu.driver, m.gpu.backend
            );
            let check = match &m.content_hash {
                Some(_) => match m.audit() {
                    Ok(()) => json!({"status": "ok"}),
                    Err(e) => json!({"status": "mismatch", "detail": format!("{e:?}")}),
                },
                None => json!({"status": "absent", "detail": "no content_hash stored"}),
            };
            (check, gpu)
        }
        // A non-kernel (legacy) or unreadable manifest: cannot verify, but not a
        // hard failure (v2 renders always write a kernel manifest).
        Err(e) => (
            json!({"status": "legacy", "detail": format!("not a kernel manifest: {e:?}")}),
            "unknown".to_string(),
        ),
    };
    let manifest_ok = manifest_check.get("status").and_then(Value::as_str) != Some("mismatch");

    // 2. Box↔mask tightness: re-derive each box from its delivered RLE mask.
    let ann: Value = read_json(&dir.join("annotations.json"))?;
    let mut checked = 0i64;
    let mut mismatches = Vec::new();
    if let Some(anns) = ann.get("annotations").and_then(Value::as_array) {
        for a in anns {
            let seg = match a.get("segmentation") {
                Some(s) => s,
                None => continue,
            };
            let counts: Vec<u64> = seg
                .get("counts")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            let size: Vec<u64> = seg
                .get("size")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            if counts.is_empty() || size.len() != 2 {
                continue;
            }
            let (h, w) = (size[0] as usize, size[1] as usize);
            let derived = bbox_from_rle(&counts, h, w);
            let stored: Vec<f64> = a
                .get("bbox")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            checked += 1;
            let matches = stored.len() == 4
                && (stored[0] as f32 - derived[0]).abs() < 1e-3
                && (stored[1] as f32 - derived[1]).abs() < 1e-3
                && (stored[2] as f32 - derived[2]).abs() < 1e-3
                && (stored[3] as f32 - derived[3]).abs() < 1e-3;
            if !matches {
                mismatches.push(json!({
                    "annotation_id": a.get("id").and_then(Value::as_i64).unwrap_or(-1),
                    "image_id": a.get("image_id").and_then(Value::as_i64),
                    "stored_bbox": stored,
                    "derived_bbox": derived,
                }));
            }
        }
    }
    let tightness_ok = mismatches.is_empty();

    // 3. Replay-hardware flag (informational).
    let current = GpuIdentity::headless();
    let current_gpu = format!("{} / {} / {}", current.adapter_name, current.driver, current.backend);
    let same_hardware = manifest_gpu == current_gpu;

    let ok = manifest_ok && tightness_ok;
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "run_dir": dir.to_string_lossy(),
        "ok": ok,
        "checks": {
            "manifest_hash": manifest_check,
            "bbox_tightness": {
                "status": if tightness_ok {"ok"} else {"fail"},
                "checked": checked,
                "mismatches": mismatches,
            },
            "replay_hardware": {
                "same_hardware": same_hardware,
                "manifest_gpu": manifest_gpu,
                "current_gpu": current_gpu,
            },
        },
    });
    Ok((report, ok))
}

/// Re-derive a tight `[x, y, w, h]` box from a COCO uncompressed RLE (column-major
/// runs, leading background run, `size = [h, w]`) — the inverse of
/// [`crate::gt::derive`]'s `rle_columns`. Returns `[0,0,0,0]` for an empty mask.
fn bbox_from_rle(counts: &[u64], h: usize, w: usize) -> [f32; 4] {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut any = false;
    let mut idx: usize = 0;
    let total = w * h;
    for (i, &c) in counts.iter().enumerate() {
        let fg = i % 2 == 1; // runs alternate bg, fg, bg, ...
        if fg {
            for k in idx..(idx + c as usize).min(total) {
                let x = k / h; // column-major: x outer, y inner
                let y = k % h;
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        idx += c as usize;
    }
    if !any {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [
            min_x as f32,
            min_y as f32,
            (max_x - min_x + 1) as f32,
            (max_y - min_y + 1) as f32,
        ]
    }
}

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------

fn read_json(path: &Path) -> AgentResult<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        AgentError::new(
            "read_failed",
            format!("cannot read {}: {e}", path.display()),
            "check the run directory contains this file",
            path.to_string_lossy(),
        )
    })?;
    serde_json::from_str(&text).map_err(|e| {
        AgentError::new(
            "invalid_json",
            format!("{}: {e}", path.display()),
            "the file is not valid JSON",
            path.to_string_lossy(),
        )
    })
}

/// Canonical, order-independent JSON string (recursively sorted keys) — matches
/// the manifest's canonicalization so hashes are stable across runs.
fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut sorted: Vec<(&String, &Value)> = map.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            let inner: Vec<String> = sorted
                .iter()
                .map(|(k, val)| format!("{}:{}", Value::String((*k).clone()), canonical_json(val)))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        Value::Array(arr) => format!("[{}]", arr.iter().map(canonical_json).collect::<Vec<_>>().join(",")),
        Value::String(s) => Value::String(s.clone()).to_string(),
        other => other.to_string(),
    }
}

/// A stable 128-bit hex hash built from the shared [`splitmix64`] primitive (no
/// external hash dependency, no heritage-named hash) — same construction as the
/// manifest's content hash.
fn hash_bytes(bytes: &[u8]) -> String {
    let mut a: u64 = 0x243F_6A88_85A3_08D3;
    let mut b: u64 = 0x1319_8A2E_0370_7344;
    for (i, chunk) in bytes.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let w = u64::from_le_bytes(word);
        a = splitmix64(a ^ w ^ i as u64);
        b = splitmix64(b.rotate_left(17) ^ a);
    }
    a = splitmix64(a ^ bytes.len() as u64);
    b = splitmix64(b ^ a);
    format!("{a:016x}{b:016x}")
}

#[cfg(test)]
mod tests;
