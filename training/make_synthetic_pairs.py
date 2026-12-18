#!/usr/bin/env python3
"""Build a synthetic deblur paired dataset for pipeline testing.

Blurs training/data/clean/img_*.png (Gaussian sigma 1.8, the M0 recipe) into
input frames, clean images are the targets, packaged in the builder layout.
Not for real training — it exists so the builder/trainer/helper chain can be
smoke-tested without an artist's pairs.

Usage: make_synthetic_pairs.py --out training/real/synthetic_deblur [--sigma 1.8]
"""
import argparse
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "data", "clean")


def gaussian_kernel(sigma, k=7, device="cpu"):
    ax = torch.arange(k, dtype=torch.float32, device=device) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, k, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "real", "synthetic_deblur"))
    ap.add_argument("--sigma", type=float, default=1.8)
    args = ap.parse_args()

    in_dir = os.path.join(args.out, "raw_in")
    tgt_dir = os.path.join(args.out, "raw_tgt")
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(tgt_dir, exist_ok=True)

    names = sorted(n for n in os.listdir(CLEAN) if n.endswith(".png"))
    kernel = gaussian_kernel(args.sigma)
    for name in names:
        arr = np.asarray(Image.open(os.path.join(CLEAN, name)), np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)[None]
        blurred = F.conv2d(t, kernel.repeat(3, 1, 1, 1), padding=3, groups=3)[0]
        out = (blurred.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(in_dir, name))
        shutil.copyfile(os.path.join(CLEAN, name), os.path.join(tgt_dir, name))
    print(f"wrote {len(names)} blur/clean pairs to {args.out} (sigma {args.sigma})")


if __name__ == "__main__":
    main()
