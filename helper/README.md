# CopyCraft helper — `effectcraft-helper-copycraft`

The EffectCraft external helper that runs CopyCraft inference (CopyCat-style
shot-specific effect training + inference for EffectCraft). Speaks **helper
protocol v1** (JSON lines on stdin/stdout, `@ec-helper ` reply prefix, pixels
via the frame exchange file).

**Status.** M4 complete (2026-12-18): Temporal Smooth and Output Scale are
honored, the net's input is replicate-padded at the frame edge, and the full
6-gate sweep passes (smoke, model_parity, gate_headless, m4_gate, verify_real,
pipeline_smoke). f16 was measured and rejected (see below).

## The effect

Apply `io.copycraft.infer` (Effects & Presets ▸ Utility ▸ CopyCraft), then:

| Param | What it does |
|---|---|
| **Model File** | Path to a CopyCraft `*.safetensors`. Empty = passthrough (no-op). 4-channel models write premultiplied RGBA straight from the net (matte models); 3-channel legacy models only change color (alpha passes through). The model cache is keyed by path, so a retrained model drops in without restarting the helper. |
| **Output Scale** | Runs the net at floor(dim × scale), rounded to a multiple of 8 (the net's 3-pool structure requires it), then nearest-upsamples. The CPU escape hatch for long shots — fidelity trades down with the scale. |
| **Temporal Smooth** | Blends each output with the instance's last 8 outputs: `final = new·(1−s) + mean(history)·s`. Deterministic for forward playback; scrubbing backwards restarts the history. Kills per-frame shimmer on matte edges. |

### Edge padding

The net's input is replicate-padded 4 px per side, so conv borders see real
edge pixels instead of zeros (torch `mode="replicate"`, 4 = the smallest pad
that keeps the net's spatial dims ≡ 0 mod 8). The trainer's eval and the spike
share the convention, so parity gates stay exact. Measured influence on the
miniunet: ≤ 125 px from the frame border (the net's receptive field with the
8× nearest-upsample spread); deep pixels are bit-identical.

### f16 — measured, not shipped

`spike/src/bin/f16check.rs` runs the same frame through f32 and f16 weights:

```
greenscreen demo (4ch): max abs diff 2.30/255, f16 101 ms vs f32 117 ms
miniunet (3ch):          max abs diff 1.30/255, f16 89 ms vs f32  95 ms
```

2.3/255 on the demo model fails the render-identical bar and the speedup is
~13 % (no SIMD f16 in candle's CPU backend on this hardware). f32 is the ship
configuration; re-run `f16check` to revisit after hardware/library changes.

## Build, test, install

```sh
cargo build --release                      # target/release/effectcraft-helper-copycraft
cargo test --release                       # protocol serde round-trip tests
python3 smoke.py                           # wire protocol, passthrough (no EffectCraft needed)
python3 model_parity.py                    # wire protocol, real model vs fresh spike run
python3 m4_gate.py                         # temporal smooth + output scale + edge padding + e2e
install -m 0755 target/release/effectcraft-helper-copycraft \
    "$HOME/Library/Application Support/EffectCraft/helpers/"
```

The binary **must** be named `effectcraft-helper-*` and live in a searched
path: `helpers/` next to the executable, `helpers/` in the settings folder, or
`EFFECTCRAFT_HELPER_PATH`. The settings folder is the one EffectCraft's own
`effect.helpers.scan` reports under `paths`.

## Integration gate (re-run at every milestone)

```sh
../.venv/bin/python gate_headless.py
```

Two headless checks, both in one CLI session each (scan → renderQueue →
list). **M1 passthrough:** a comp with the effect and no Model File must be
pixel-identical to the same comp without the effect. **M2 inference:** a comp
whose frame is `training/test/gate_input.png` with the model set must match a
fresh spike run within 2/255 and differ from its input. The helper's render
log (`$EFFECTCRAFT_HELPER_STATE_DIR/render-log.jsonl`, which the host points
at the EffectCraft settings dir) is counted before/after, so nothing passes
vacuously.

## Protocol facts learned the hard way

- `EFFECTCRAFT_HELPERS=1` is honored by the **app**, not the CLI. Headless
  sessions must run `effect.helpers.scan` explicitly — and each CLI invocation
  is a fresh engine, so the scan must happen in the same `run` as the render.
- The host **overrides** `EFFECTCRAFT_HELPER_STATE_DIR` with its own state dir
  (where `helper_blocklist.txt` lives) when it starts a helper. Don't rely on
  your own value of that variable.
- `shutdown` gets **no reply** (and closing stdin means the same).
- The crate is edition 2021: no let-chains (`if cond && let Some(x) = ...`).
- No `layer.newFootage` engine command: create a solid and
  `layer.replaceSource` to the imported footage item.
- EffectCraft's PNG→f32 decode is plain /255 at 8 bpc — helper input for PNG
  footage matches the spike's input math (observed 1/255 end-to-end).
- The exchange file holds ONE image per offset and the host refills the frame
  region before every render — wire tests must do the same, or a second render
  reads the first render's output.
- The host's `Padding` request is for effects that sample beyond the layer;
  it is functionally redundant for a fully-convolutional net (the helper
  replicate-pads internally instead), and the helper answers `pixels: 0`.

## Layout

- `src/protocol.rs` — the wire contract, mirrored from EffectCraft 0.26.0's
  `crates/helper-host/src/protocol.rs`. Do not rename fields without
  re-checking the host source.
- `src/model.rs` — the MiniUNet forward in candle, ported from `spike/` (M0).
  Weight keys follow the torch module names 1:1.
- `src/main.rs` — the serve loop and `render()`: passthrough when the Model
  File text param is empty; otherwise unpremultiply → (optional downscale) →
  replicate-pad → infer → (optional upscale) → repremultiply, then the
  temporal blend. `flat[0]` = Output Scale, `flat[1]` = Temporal Smooth.
- `smoke.py` / `model_parity.py` / `m4_gate.py` / `gate_headless.py` — wire
  tests and the integration gates.

## Training

The trainer is `training/copycraft_train.py` (PC-side, CUDA). The helper loads
whatever safetensors the Model File parameter names, so a retrained model
drops in without code changes.
