# AGENTS.md

Notes for coding agents and contributors working on mira, a deterministic
renderer for synthetic aerial CV data. The interface is a declarative scenario
schema with a published JSON Schema and strict validation, so it is usable
directly by automated tooling.

## Build & test

```sh
cargo build --release          # build the engine
cargo test                     # run the full test suite
cargo run --release -- render examples/smoke.json   # zero-asset demo render
```

The demo needs no external assets and no network: it uses a procedural
quadcopter and a procedural gradient sky. glTF drones and HDRI skies are
optional and local-only, selected with `--assets-root <dir>`. Assets are never
committed to the repository.

## CLI verbs

All verbs accept `--format json` for machine-readable output. Errors in JSON
mode are structured `{code, message, hint, path}`; the `hint` field says how
to fix the input.

| Verb | What it does |
|------|--------------|
| `mira schema [scenario\|extras\|inspect\|audit]` | Print the JSON Schema for a file format. |
| `mira render <scenario.json>` | Render a scenario: PNG frames + COCO + extras sidecar + manifest. |
| `mira preview <scenario.json>` | Quick low-res render (capped at 512 px and 8 frames). |
| `mira inspect <run-dir\|scenario.json>` | JSON report: per-target pixel size, range, class/target mix, band set, sensor summary, seed tree. For a run dir it reads the manifest + written ground truth (no re-render); for a scenario it estimates. |
| `mira audit <run-dir>` | Re-check label integrity from the files on disk: manifest content-hash verify, box/mask tightness re-derived from every mask, and a replay-hardware flag. Nonzero exit on any mismatch. |

Common flags: `--out-root <dir>`, `--run-id <id>`, `--assets-root <dir>`,
`--cache-dir <dir>`.

## Scenario schema (v0)

The canonical schemas live under `docs/schema/`. A scenario has the top-level
sections `output`, `assets`, `sky`, `camera`, `object`, `sensor`. Validation
is strict: an unknown field is an error, never a guess. Every sampled
parameter is one of:

```json
{ "fixed": 40.0 }            // an exact value
{ "uniform": [25.0, 60.0] }  // uniform draw from a seeded substream
{ "choice": ["a", "b"] }     // pick from a list
```

Sampling is deterministic. Parameters draw from named substreams forked off
the scenario `seed`, so a run is bit-reproducible and the substreams are
independent of draw order.

Minimal zero-asset example (`examples/smoke.json`):

```json
{
  "name": "smoke", "seed": 42,
  "output": { "mode": "stills", "count": 4, "width": 640, "height": 480 },
  "assets": { "drone": { "source": "procedural" } },
  "sky": { "source": "procedural" },
  "camera": { "pitch_up_deg": {"fixed": 3}, "yaw_deg": {"fixed": 0}, "vfov_deg": {"fixed": 40} },
  "object": { "range_m": {"fixed": 12} }
}
```

## Output layout

A run directory contains:

```
images/000000.png ...   # 8-bit sRGB DisplayRgb frames
annotations.json        # COCO: images / annotations / categories / videos
extras/000000.json ...  # full 3D ground truth (see docs/schema/extras.v0.json)
manifest.json           # reproducibility record; verified by `mira audit`
metrics.json            # frame / annotation / clip counts
raw/...                 # optional 16-bit RawDn pages (opt-in)
```

The extras sidecar carries, per frame, the camera intrinsics and the
`world_from_camera` extrinsics, and per object the world position, range and
velocity. That is enough to close the detection-to-3D loop in closed form.

## Conventions

- World convention: left-handed, +Y up, +Z forward. glTF import is the single
  coordinate-conversion site; a coordinate flip anywhere else is a review
  blocker.
- Ground truth is derived once, from the rendered mask pixels, never from an
  analytic size. Boxes are tight against the mask by construction, and
  `mira audit` re-checks this from the files on disk. Never emit a label you
  cannot defend from the written bytes.
- Determinism is a hard requirement. Same scenario + seed must give
  byte-identical frames, ground truth and manifest on the same hardware. A
  feature that cannot be made deterministic does not go in.
- Every wait (GPU polls, subprocesses, sockets) has an explicit timeout. A
  hang is a bug; a clear timeout error is the correct behavior.
- Unknown input is an error. Unimplemented stubs return a structured "not yet
  implemented" error naming the milestone that completes them; they never
  silently no-op or write a wrong label.
- One source of truth for any shared constant or physics/shading formula. No
  hand-synced CPU/GPU duplicates without a parity test.

## Radiometry

Band frames carry RGB + NIR pages end to end. In the current core the content
is RGB-only with NIR zero-filled, and runs are flagged `radiometric: false` in
the manifest, since sensor parameters (QE, full well, read noise) are not yet
on an absolute radiance scale. A later spectral-sky milestone puts scene
radiance on an absolute scale and flips the flag.

## Stubs completed by later milestones

Some types and traits are in place ahead of their implementations so that
later work lands against this core instead of around it. Each carries a doc
comment naming the milestone that completes it; find them with:

```sh
grep -rn "Completed by:" src/
```

Present stubs: the band/material types (multi-band shading, measured NIR
reflectance), the `SensorModel` chain (GPU-side application, focal-plane noise
validation, a bolometer variant for thermal IR), per-instance per-tick
emission (thermal state, nav-light blink), the illumination trait (analytic
spectral sky) and atmosphere model, the camera-rig trait (gimbal/PTZ
platforms), the exposure-accumulation hook, occlusion-fraction and
micro-motion ground truth, and the `Writer` trait (additional output formats).

## Repository layout

```
src/
  kernel/     seeded RNG tree, fixed-timestep clock, run manifests
  bands, material, illum/   radiometric bands, materials, illumination backends
  assets/     asset loading + the procedural quadcopter generator
  sensor/     optics -> focal plane -> ISP sensor chain (CPU reference)
  gt/         mask derivation -> boxes + RLE + 3D ground truth
  writers/    output writers (COCO / PNG / extras / raw)
  agent/      scenario schema + CLI verbs (render / preview / inspect / audit / schema)
docs/schema/  published JSON Schemas
examples/     runnable zero-asset scenarios
tests/        acceptance + regression tests
```
