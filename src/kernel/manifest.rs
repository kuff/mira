//! Run manifests (P0 §4.5) — the bit-reproducibility record for a run.
//!
//! A [`RunManifest`] captures everything needed to reproduce and audit a run:
//! engine + git identity, the scenario spec hash, root seed, the fixed-timestep
//! clock, asset content hashes, CLI args, per-writer outputs, and **GPU/driver
//! identity** — because labels are bit-reproducible only per `(GPU, driver)`
//! pair, `audit` can flag a replay attempted on different hardware as
//! *explainably* non-identical rather than mysteriously broken.
//!
//! **Extensibility by design** (P0 §4.5): later phases add phase-namespaced
//! sections (`difficulty` in P2, `thermal` in P4, …). Unknown *sections* at the
//! top level are preserved on read (round-trip safe); unknown *fields within a
//! known section* stay hard errors (`deny_unknown_fields` on every section
//! struct). The manifest is written atomically (`manifest.json.tmp` → rename)
//! and re-verified by `audit` via a tamper-detecting content hash that excludes
//! the wall-clock timestamp fields.

use super::clock::SimClock;
use super::{splitmix64, KernelError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The manifest filename written into a run directory.
pub const MANIFEST_FILENAME: &str = "manifest.json";
/// Fields excluded from the content hash: the hash field itself and the
/// wall-clock timestamps (which vary between otherwise-identical replays, so
/// gate 5 / P0 criterion 5 excludes them).
const HASH_EXCLUDED_KEYS: &[&str] = &["content_hash", "wall_start_unix_ms", "wall_end_unix_ms"];
/// Bounded wait for the `git rev-parse` subprocess — a hang must never stall a
/// run (VISION engineering doctrine: every wait is bounded).
const GIT_HASH_TIMEOUT_MS: u64 = 3_000;

/// GPU / driver identity — labels are bit-reproducible only per `(GPU, driver)`.
/// Built from `wgpu::AdapterInfo` by the GPU layer (CM3/CM4); [`GpuIdentity::headless`]
/// records a CPU-only / no-adapter run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuIdentity {
    pub adapter_name: String,
    pub driver: String,
    pub driver_info: String,
    pub backend: String,
}

impl GpuIdentity {
    /// Identity for a run with no GPU adapter (CPU oracle / headless test).
    pub fn headless() -> Self {
        GpuIdentity {
            adapter_name: "none".into(),
            driver: "none".into(),
            driver_info: "cpu-oracle".into(),
            backend: "none".into(),
        }
    }
}

/// A single output emitted by a [`crate::…`] writer (COCO json, PNG frames,
/// extras sidecar, raw-DN, …). The `content_hash` is optional so the seam does
/// not force a hashing dependency in the minimal core.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriterOutput {
    /// Writer/format tag, e.g. `"coco"`, `"png_frames"`, `"extras"`, `"raw_dn"`.
    pub format: String,
    /// Path relative to the run directory.
    pub path: String,
    /// Optional content hash of the output, if the writer computed one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
}

/// The run manifest.
///
/// Note: this struct deliberately does **not** carry `deny_unknown_fields`,
/// because the flattened [`RunManifest::sections`] map captures phase-namespaced
/// sections that the minimal core does not know about. Field-level strictness lives on
/// the section structs (`GpuIdentity`, `WriterOutput`, `SimClock`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunManifest {
    /// Engine version (`CARGO_PKG_VERSION`).
    pub engine_version: String,
    /// Git commit hash of the engine build (or `"unknown"` if unavailable).
    pub git_hash: String,
    /// The run's root RNG seed (root of the SplitMix64-tree).
    pub root_seed: u64,
    /// Hash of the canonicalized scenario spec that produced this run.
    pub scenario_spec_hash: String,
    /// The fixed-timestep clock the run used.
    pub clock: SimClock,
    /// GPU / driver identity for the run.
    pub gpu: GpuIdentity,
    /// D13 radiometric-validity flag. `false` for every the minimal core / P0 run
    /// (interim `HDRI_TO_RADIANCE` scale); P1's analytic sky flips it.
    pub radiometric: bool,
    /// Content hashes of input assets, keyed by asset path/id.
    #[serde(default)]
    pub asset_hashes: BTreeMap<String, String>,
    /// The CLI args the run was invoked with.
    #[serde(default)]
    pub cli_args: Vec<String>,
    /// Per-writer outputs produced by the run.
    #[serde(default)]
    pub outputs: Vec<WriterOutput>,

    // ---- Seams populated by later workstreams (present, typed as flexible) --
    /// The run's `BandSet`, serialized. Seam: populated by CM2 / mira-p0 WS2
    /// (in the minimal core the band content is RGB-only, NIR zero-filled).
    /// Completed by: the spectral-core milestone §4.1 (bands + materials).
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub band_set: Value,
    /// Hash of the `SensorModel` config. Seam: populated by CM4 / mira-p0 WS5.
    /// Completed by: the spectral-core milestone §4.3 (SensorModel chain).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor_model_hash: Option<String>,

    // ---- Tamper-detection + wall clock (excluded from the content hash) -----
    /// Tamper-detection hash over every field except this one and the wall-clock
    /// timestamps. Set on [`RunManifest::write`]; verified by [`RunManifest::audit`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    /// Wall-clock start (unix ms). Excluded from the content hash so two replays
    /// hash identically (P0 criterion 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_start_unix_ms: Option<u64>,
    /// Wall-clock end (unix ms). Excluded from the content hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_end_unix_ms: Option<u64>,

    /// Phase-namespaced sections unknown to the minimal core (`difficulty`, `thermal`,
    /// …). Captured via flatten so they round-trip losslessly on read/write.
    /// Completed by: the structures-and-difficulty milestone, the thermal-IR milestone.
    #[serde(flatten)]
    pub sections: BTreeMap<String, Value>,
}

impl RunManifest {
    /// A new manifest with detected engine/git identity and the minimal core defaults
    /// (headless GPU identity, `radiometric = false`). Populate the remaining
    /// fields directly before writing.
    pub fn new(root_seed: u64, scenario_spec_hash: impl Into<String>, clock: SimClock) -> Self {
        RunManifest {
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            git_hash: detect_git_hash(),
            root_seed,
            scenario_spec_hash: scenario_spec_hash.into(),
            clock,
            gpu: GpuIdentity::headless(),
            radiometric: false,
            asset_hashes: BTreeMap::new(),
            cli_args: Vec::new(),
            outputs: Vec::new(),
            band_set: Value::Null,
            sensor_model_hash: None,
            content_hash: None,
            wall_start_unix_ms: None,
            wall_end_unix_ms: None,
            sections: BTreeMap::new(),
        }
    }

    /// Attach or replace a phase-namespaced section (e.g. `"difficulty"`).
    pub fn set_section(&mut self, name: impl Into<String>, value: Value) {
        self.sections.insert(name.into(), value);
    }

    /// The content hash over every field except the excluded wall-clock and
    /// hash fields — deterministic (keys sorted recursively) so identical runs
    /// hash identically regardless of map iteration order.
    pub fn content_hash(&self) -> Result<String> {
        let mut v = serde_json::to_value(self)
            .map_err(|e| KernelError::Parse(format!("serializing manifest for hash: {e}")))?;
        if let Value::Object(map) = &mut v {
            for k in HASH_EXCLUDED_KEYS {
                map.remove(*k);
            }
        }
        let canonical = canonical_json(&v);
        Ok(hash_bytes(canonical.as_bytes()))
    }

    /// Write the manifest atomically into `dir` as `manifest.json`.
    ///
    /// Sets [`RunManifest::content_hash`] first, then writes to a `.tmp` sibling
    /// and renames — a reader never observes a partial manifest.
    pub fn write(&mut self, dir: &Path) -> Result<PathBuf> {
        self.content_hash = None; // exclude any stale value from the recompute
        self.content_hash = Some(self.content_hash()?);
        let final_path = dir.join(MANIFEST_FILENAME);
        let tmp_path = dir.join(format!("{MANIFEST_FILENAME}.tmp"));
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| KernelError::Parse(format!("serializing manifest: {e}")))?;
        {
            let mut f = std::fs::File::create(&tmp_path)?;
            f.write_all(json.as_bytes())?;
            f.write_all(b"\n")?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp_path, &final_path)?;
        Ok(final_path)
    }

    /// Read a manifest from `path`, preserving unknown sections and rejecting
    /// unknown fields inside known sections.
    pub fn read(path: &Path) -> Result<RunManifest> {
        let text = std::fs::read_to_string(path)?;
        Self::from_str(&text)
    }

    /// Parse a manifest from a JSON string (unknown-section preserving).
    pub fn from_str(text: &str) -> Result<RunManifest> {
        serde_json::from_str(text)
            .map_err(|e| KernelError::Parse(format!("parsing manifest: {e}")))
    }

    /// Recompute the content hash and verify it matches the stored one.
    ///
    /// Returns `Ok(())` on match; [`KernelError::HashMismatch`] if the manifest
    /// was tampered with; [`KernelError::Parse`] if no hash was stored.
    pub fn audit(&self) -> Result<()> {
        let stored = self.content_hash.as_ref().ok_or_else(|| {
            KernelError::Parse("manifest has no content_hash to audit".into())
        })?;
        let recomputed = self.content_hash()?;
        if &recomputed != stored {
            return Err(KernelError::HashMismatch {
                expected: stored.clone(),
                actual: recomputed,
            });
        }
        Ok(())
    }

    /// Whether this manifest was produced on the same `(GPU, driver)` pair as
    /// `other` — `audit` uses this to explain non-identical replays across
    /// hardware rather than reporting them as corruption.
    pub fn same_hardware(&self, other: &GpuIdentity) -> bool {
        &self.gpu == other
    }
}

/// Unix-epoch milliseconds now (for the wall-clock fields).
pub fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Recursively sort object keys to produce a canonical, order-independent JSON
/// string suitable for content hashing.
fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut sorted: Vec<(&String, &Value)> = map.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            let inner: Vec<String> = sorted
                .iter()
                .map(|(k, val)| format!("{}:{}", escape_str(k), canonical_json(val)))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        Value::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(canonical_json).collect();
            format!("[{}]", inner.join(","))
        }
        Value::String(s) => escape_str(s),
        other => other.to_string(),
    }
}

fn escape_str(s: &str) -> String {
    // Reuse serde_json's string escaping for correctness (quotes, control chars).
    Value::String(s.to_string()).to_string()
}

/// A stable 128-bit content hash rendered as 32 lowercase hex chars, built from
/// the shared [`splitmix64`] primitive (no external hash dependency, no
/// heritage-named hash). Two accumulators give a 128-bit digest.
fn hash_bytes(bytes: &[u8]) -> String {
    let mut a: u64 = 0x243F_6A88_85A3_08D3; // arbitrary fixed IVs (π digits)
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

/// Detect the current git commit hash with a **bounded** subprocess wait.
///
/// Prefers `MIRA_GIT_HASH` if set at build time; otherwise runs
/// `git rev-parse HEAD` and kills it if it exceeds [`GIT_HASH_TIMEOUT_MS`]. A
/// hang here must never stall a run, so a timeout/error yields `"unknown"`.
pub fn detect_git_hash() -> String {
    if let Some(h) = option_env!("MIRA_GIT_HASH") {
        if !h.is_empty() {
            return h.to_string();
        }
    }
    run_bounded_stdout("git", &["rev-parse", "HEAD"], GIT_HASH_TIMEOUT_MS)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Run a command, returning its stdout as a `String`, killing it (and returning
/// `None`) if it does not finish within `timeout_ms`. On expiry the child is
/// killed and reaped (doctrine: kill + report on expiry, never leak a hung
/// subprocess) and the stdout-drain thread is joined once the closed pipe
/// unblocks it.
fn run_bounded_stdout(cmd: &str, args: &[&str], timeout_ms: u64) -> Option<String> {
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    /// How often the completion poll wakes to re-check the child and the deadline.
    const POLL_INTERVAL: Duration = Duration::from_millis(10);

    let mut child = Command::new(cmd)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .stdin(Stdio::null())
        .spawn()
        .ok()?;

    // Drain stdout on a helper thread so a full pipe can never deadlock the child;
    // the child stays owned by *this* thread so we can kill it on timeout.
    let mut stdout = child.stdout.take();
    let (tx, rx) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(out) = stdout.as_mut() {
            use std::io::Read;
            let _ = out.read_to_string(&mut buf);
        }
        let _ = tx.send(buf);
    });

    // Poll the child within a bounded deadline; on expiry kill and reap it so no
    // zombie or blocked-forever waiter is left behind.
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait(); // reap the killed child
                    break None;
                }
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(_) => break None,
        }
    };

    // The child has exited or been killed, so its stdout write end is closed and
    // the reader is unblocked; collect the buffer under a bounded wait, then join.
    let buf = rx.recv_timeout(Duration::from_millis(timeout_ms.max(1_000))).ok();
    let _ = reader.join();

    match status {
        Some(status) if status.success() => buf,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> RunManifest {
        let clock = SimClock::from_fps(30).unwrap();
        let mut m = RunManifest::new(42, "spec-hash-abc", clock);
        m.git_hash = "deadbeef".into(); // pin for deterministic tests
        m.cli_args = vec!["render".into(), "smoke.json".into()];
        m.asset_hashes
            .insert("drone.gltf".into(), "aa11".into());
        m.outputs.push(WriterOutput {
            format: "coco".into(),
            path: "annotations.json".into(),
            content_hash: Some("cc22".into()),
        });
        m
    }

    #[test]
    fn roundtrip_preserves_core_fields() {
        let m = sample();
        let json = serde_json::to_string(&m).unwrap();
        let back = RunManifest::from_str(&json).unwrap();
        assert_eq!(back.root_seed, 42);
        assert_eq!(back.scenario_spec_hash, "spec-hash-abc");
        assert_eq!(back.gpu, GpuIdentity::headless());
        assert_eq!(back.clock, m.clock);
        assert_eq!(back.outputs.len(), 1);
        assert!(!back.radiometric);
        // hashing does not depend on serialization run
        assert_eq!(m.content_hash().unwrap(), back.content_hash().unwrap());
    }

    #[test]
    fn unknown_section_preserved_on_roundtrip() {
        let mut m = sample();
        m.set_section("difficulty", json!({"scr_target": [2.0, 4.0]}));
        m.set_section("thermal", json!({"netd_k": 0.05}));
        let json = serde_json::to_string(&m).unwrap();
        let back = RunManifest::from_str(&json).unwrap();
        assert_eq!(back.sections.get("difficulty"), m.sections.get("difficulty"));
        assert_eq!(back.sections.get("thermal"), m.sections.get("thermal"));
    }

    #[test]
    fn unknown_field_in_known_section_is_error() {
        // A bogus field inside the GpuIdentity section must fail (deny_unknown_fields).
        let mut v = serde_json::to_value(sample()).unwrap();
        v["gpu"]["bogus_field"] = json!(1);
        let text = serde_json::to_string(&v).unwrap();
        assert!(RunManifest::from_str(&text).is_err());
    }

    #[test]
    fn gpu_identity_recorded() {
        let mut m = sample();
        m.gpu = GpuIdentity {
            adapter_name: "NVIDIA GB10".into(),
            driver: "580.00".into(),
            driver_info: "Vulkan 1.3".into(),
            backend: "vulkan".into(),
        };
        let json = serde_json::to_string(&m).unwrap();
        let back = RunManifest::from_str(&json).unwrap();
        assert_eq!(back.gpu.adapter_name, "NVIDIA GB10");
        assert!(!back.same_hardware(&GpuIdentity::headless()));
        assert!(back.same_hardware(&back.gpu.clone()));
    }

    #[test]
    fn atomic_write_and_read() {
        let dir = std::env::temp_dir().join(format!("mira_manifest_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut m = sample();
        let path = m.write(&dir).unwrap();
        assert_eq!(path.file_name().unwrap(), MANIFEST_FILENAME);
        // no leftover .tmp
        assert!(!dir.join(format!("{MANIFEST_FILENAME}.tmp")).exists());
        let back = RunManifest::read(&path).unwrap();
        assert_eq!(back.root_seed, 42);
        back.audit().expect("freshly written manifest audits clean");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn audit_detects_tampering() {
        let mut m = sample();
        m.content_hash = Some(m.content_hash().unwrap());
        m.audit().expect("untampered manifest audits clean");
        // Tamper with a field after the hash was fixed.
        m.root_seed = 43;
        assert!(matches!(m.audit(), Err(KernelError::HashMismatch { .. })));
    }

    #[test]
    fn wall_clock_excluded_from_hash() {
        let mut a = sample();
        let mut b = sample();
        a.wall_start_unix_ms = Some(1000);
        a.wall_end_unix_ms = Some(2000);
        b.wall_start_unix_ms = Some(9999);
        b.wall_end_unix_ms = Some(9999);
        assert_eq!(a.content_hash().unwrap(), b.content_hash().unwrap());
    }

    #[test]
    fn replay_hashes_identically() {
        // Two independently constructed manifests with the same inputs hash equal.
        let h1 = sample().content_hash().unwrap();
        let h2 = sample().content_hash().unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 32);
    }

    #[test]
    fn section_seam_doc_hashes_are_stable() {
        let mut m = sample();
        m.sensor_model_hash = Some("sensor-123".into());
        m.band_set = json!({"bands": ["R", "G", "B", "NIR"], "radiometric": false});
        let h = m.content_hash().unwrap();
        let back = RunManifest::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(back.content_hash().unwrap(), h);
    }

    #[cfg(unix)]
    #[test]
    fn run_bounded_stdout_captures_fast_child() {
        let out = run_bounded_stdout("echo", &["hello"], GIT_HASH_TIMEOUT_MS);
        assert_eq!(out.as_deref().map(str::trim), Some("hello"));
    }

    #[cfg(unix)]
    #[test]
    fn run_bounded_stdout_kills_slow_child_within_bound() {
        use std::time::{Duration, Instant};
        // `sleep 30` would block for 30s; a 200 ms bound must cut it off, kill
        // the child, and return None well within 2x the bound (no leaked waiter).
        let bound_ms = 200;
        let start = Instant::now();
        let out = run_bounded_stdout("sleep", &["30"], bound_ms);
        let elapsed = start.elapsed();
        assert!(out.is_none(), "a child exceeding the bound must yield None");
        assert!(
            elapsed < Duration::from_millis(2 * bound_ms),
            "must return within 2x the bound, took {elapsed:?}"
        );
    }
}
