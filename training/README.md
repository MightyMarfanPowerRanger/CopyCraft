# CopyCraft training (Python)

The CopyCat-shaped training side: build an artist's matched pairs into a
dataset, train the MiniUNet (weight keys = the Rust helper's contract), and
run the smoke test. Same scripts on Mac (MPS) and PC (CUDA) — torch picks the
device.

**Files**

- `copycraft_build.py` — validate + package matched PNG pairs (original frames
  vs the artist's fixed versions) into `out/{input,target}` + `pairs.json` +
  optional contact sheet.
- `copycraft_train.py` — train: random crops + flips, L1, Adam, LR halving,
  checkpoints, loss CSV + plot (PIL), held-out eval with PSNR. Writes
  `model.safetensors` + `config.json` — the helper loads them as-is.
- `make_synthetic_pairs.py` — synthetic deblur dataset (testing only).
- `pipeline_smoke.py` — the M3 gate: synthetic pairs → build → train (short)
  → the retrained model must reproduce torch's forward in the helper (≤1/255).
- `gen_data.py` / `train.py` / `verify.py` — the M0 spike scripts (kept for
  reference; `copycraft_*.py` are the supported path).

**PC setup (NVIDIA GPU, CUDA)**

```bat
py -m venv .venv
.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu128 numpy pillow safetensors
```

**Workflow (garbage-matte shot)**

1. Hand-fix 6–12 spread frames in EffectCraft; render originals and fixes as
   two matching-name PNG sequences.
2. `copycraft_build.py --input originals --target fixes --out real/<shot> --contact`
3. `copycraft_train.py --data real/<shot> --out runs/<shot> --steps 10000 --crop 256`
   — watch `runs/<shot>/loss.png`, stop when it plateaus (CopyCat's advice:
   overfit is the feature; keep checkpoints).
4. Point the CopyCraft effect's Model File at `runs/<shot>/model.safetensors`
   and re-run `helper/gate_headless.py` before trusting the result.
