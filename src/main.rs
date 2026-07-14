//! mira — a deterministic, multi-spectral observation engine for dynamic objects
//! in the air–ground domain.
//!
//! Mira renders what a specified sensor on a specified platform would observe of
//! targets and distractors — with exact ground truth and bit-exact replay. It
//! renders **observations for algorithms, not worlds for humans**.
//!
//! The command line is the agent-first verb surface (see `AGENTS.md`):
//!
//!   mira schema  [scenario|extras|inspect|audit]   print a JSON Schema
//!   mira render  <scenario.json>                    full run → PNG + COCO + extras + manifest
//!   mira preview <scenario.json>                    a capped render (≤512 px, ≤8 frames)
//!   mira inspect <run-dir|scenario.json>            machine-readable scene report
//!   mira audit   <run-dir>                          recompute label integrity from delivered bytes
//!
//! The render path is **zero-external-asset** by default (a procedural quadcopter
//! and a procedural gradient sky), so a stranger renders `examples/smoke.json`
//! in a clean checkout with no downloads. Real glTF drones and HDRI skies are
//! optional and local-only, selected with `--assets-root <dir>`.

mod agent; // scenario schema v0 + render/preview/inspect/audit/schema verbs.
mod assets;
mod bands;
mod consts;
mod gt; // ground-truth engine: single mask derivation + 3D ground truth.
mod hdri;
mod illum;
mod kernel; // determinism kernel: RNG tree, SimClock, RunManifest.
mod material;
mod mathx;
mod post;
mod registry;
mod render;
mod scene;
mod sensor; // SensorModel chain: optics → focal plane → ISP (CPU reference).
mod writers; // output writers: Writer trait + COCO / frames / extras.

fn usage() -> String {
    format!(
        "mira — deterministic observation engine\n\n\
         usage: mira <verb> [args]\n\n\
         verbs:\n\
         \x20 schema  [scenario|extras|inspect|audit]   print a JSON Schema\n\
         \x20 render  <scenario.json>                    full run → PNG + COCO + extras + manifest\n\
         \x20 preview <scenario.json>                    capped render (≤512 px, ≤8 frames)\n\
         \x20 inspect <run-dir|scenario.json>            machine-readable scene report\n\
         \x20 audit   <run-dir>                          recompute label integrity from delivered bytes\n\n\
         common flags: --format json  --assets-root <dir>  --cache-dir <dir>  --out-root <dir>  --run-id <id>\n\n\
         zero-asset demo:\n\
         \x20 cargo run --release -- render examples/smoke.json\n\
         known verbs: {:?}",
        agent::VERBS
    )
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    match raw.first().map(String::as_str) {
        Some("--help") | Some("-h") | None => {
            println!("{}", usage());
            std::process::exit(0);
        }
        Some(verb) if agent::VERBS.contains(&verb) => {
            std::process::exit(agent::run(verb, &raw[1..]));
        }
        Some(other) => {
            eprintln!("error: unknown verb `{other}`\n");
            eprintln!("{}", usage());
            std::process::exit(2);
        }
    }
}
