# mira

mira generates synthetic image data for computer vision on small aerial
objects. It renders what a camera would see of a drone at a given range and
pose, and writes the frames together with COCO annotations and full 3D ground
truth. Runs are deterministic: the same scenario file and seed produce
byte-identical images, labels and manifest.

This repository is the minimal core. It renders a procedural quadcopter
against a procedural sky, so it builds and runs without downloading anything.
Terrain, distractor classes (birds, people, vehicles), motion models and
thermal IR are planned as later stages on top of this core.

## Quickstart

You need a stable Rust toolchain (edition 2021). On Linux you also need the
usual native build tools (`build-essential`, `pkg-config`).

```
cargo build --release
cargo run --release -- render examples/smoke.json
```

This renders four frames of the procedural quadcopter and writes them to
`data/runs/smoke/`:

```
data/runs/smoke/
  images/000000.png ...  8-bit sRGB frames
  annotations.json       COCO annotations
  extras/000000.json ... 3D ground truth per frame (docs/schema/extras.v0.json)
  manifest.json          reproducibility record, checked by `mira audit`
  metrics.json           frame and annotation counts
```

`cargo test` runs the test suite.

## CLI

| Verb | What it does |
|------|--------------|
| `mira schema [scenario\|extras\|inspect\|audit]` | Print the JSON Schema for a file format. |
| `mira render <scenario.json>` | Render a scenario: PNG frames + COCO + extras + manifest. |
| `mira preview <scenario.json>` | Quick low-res render (capped at 512 px and 8 frames). |
| `mira inspect <run-dir\|scenario.json>` | Report per-target pixel size, range and class mix as JSON. |
| `mira audit <run-dir>` | Re-check label integrity from the files on disk. |

A scenario is a small JSON file. The shipped example:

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

Sampled parameters are written as `{"fixed": x}`, `{"uniform": [a, b]}` or
`{"choice": [...]}` and drawn from named substreams of the scenario seed.
Runs are reproducible, and adding a parameter does not shift the draws of the
others. Validation is strict: an unknown field is an error, and error messages
say what a valid value would look like. See [`AGENTS.md`](AGENTS.md) for the
full format documentation.

glTF drone models and HDRI skies can be used instead of the procedural ones
via `--assets-root <dir>`. Assets are not committed to this repository.

## Design notes

The renderer is written from scratch rather than built on a game engine. That
costs visual fidelity at close range, which does not matter much for the
intended use: the targets of interest span roughly 3 to 200 pixels. In return
the pipeline is deterministic and the labels can be exact.

Ground truth is derived from the rendered mask pixels, not from projected
geometry, so boxes are tight against the mask by construction. `mira audit`
re-derives everything from the files on disk and exits nonzero if anything
does not match.

Frames carry RGB + NIR bands end to end, but in this core the NIR band is
zero-filled and the manifest flags runs as `radiometric: false`. Types and
traits for spectral sky, measured reflectance, focal-plane noise, thermal
emission and gimbal/PTZ platforms exist as documented stubs; find them with
`grep -rn "Completed by:" src/`.

## Layout

```
src/
  kernel/     seeded RNG tree, fixed-timestep clock, run manifests
  bands, material, illum/   radiometric bands, materials, illumination backends
  assets/     asset loading + the procedural quadcopter generator
  sensor/     optics -> focal plane -> ISP sensor chain (CPU reference)
  gt/         mask derivation -> boxes + RLE + 3D ground truth
  writers/    output writers (COCO / PNG / extras / raw)
  agent/      scenario schema + CLI verbs
docs/schema/  published JSON Schemas
examples/     runnable zero-asset scenarios
tests/        acceptance + regression tests
```

## License

MIT, see [`LICENSE`](LICENSE). The ACES tone-mapping fit is credited in
[`THIRD-PARTY.md`](THIRD-PARTY.md).
