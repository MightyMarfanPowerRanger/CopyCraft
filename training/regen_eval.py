#!/usr/bin/env python3
"""Regenerate a run's final eval output PNG with the current save semantics
(premultiplied invariant enforced). Needed when the helper/save conventions
change after a run has already trained — no retraining required.

Usage: .venv/bin/python training/regen_eval.py --run training/real/<shot>/run
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from copycraft_train import MiniUNet, PAD  # noqa: E402


def save_png(t, path):
    arr = t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    if arr.shape[-1] == 4:
        arr[:, :, :3] = np.minimum(arr[:, :, :3], arr[:, :, 3:4])
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run)
    model_path = os.path.join(run_dir, "model.safetensors")
    last = sorted(glob.glob(os.path.join(run_dir, "eval-*")),
                  key=lambda p: int(p.rsplit("-", 1)[1]))[-1]
    eval_input = os.path.join(last, "input.png")
    for f in (model_path, eval_input):
        if not os.path.exists(f):
            sys.exit(f"missing {f}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = MiniUNet().to(device)
    model.load_state_dict(load_file(model_path, device="cpu"))
    model.eval()

    img = np.asarray(Image.open(eval_input).convert("RGB"), np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1)[None].to(device)
    # Replicate-pad + crop the interior, like the trainer's eval and the helper.
    x = F.pad(x, (PAD, PAD, PAD, PAD), mode="replicate")
    with torch.no_grad():
        out = model(x)[:, :, PAD:-PAD, PAD:-PAD]
    save_png(out, os.path.join(last, "output.png"))
    print(f"regenerated {last}/output.png (premultiplied invariant + {PAD}px replicate pad)")


if __name__ == "__main__":
    main()
