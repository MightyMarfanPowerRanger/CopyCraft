#!/usr/bin/env python3
"""CopyCraft trainer — CopyCat-shaped training on matched pairs.

Trains the MiniUNet (module names enc1..out are the weight-key contract with
the Rust/candle helper — never rename) on random crops + flips of the pairs a
dataset folder holds (see copycraft_build.py). L1 loss, Adam, halving LR
schedule, checkpoints, loss CSV + a PIL-drawn loss plot, and held-out eval
with PSNR before/after. Writes model.safetensors + config.json — the helper
loads them as-is, no conversion.

Device is auto (CUDA > MPS > CPU); the same invocation runs on the PC's RTX
3070 and the MacBook.

Usage:
    copycraft_train.py --data training/real/<shot> --out runs/<shot> [--steps 10000]
    copycraft_train.py --data training/real/<shot> --out runs/<shot> --resume runs/<shot>/checkpoint.pt

Pairs are held in memory (few dozen shot frames at most); for footage-scale
datasets add a lazy loader. PNG only; EXR pairs are a later extension."""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))

# M4 edge padding: replicate-pad eval inputs by PAD px per side (mirrors the
# helper). 4 is the smallest pad that keeps every spatial dim ≡ 0 mod 8, which
# the net's 3-pool/upsample skip-connections require.
PAD = 4


# --------------------------------------------------------------------------
# The network (weight-key contract with helper/src/model.rs)
# --------------------------------------------------------------------------

class MiniUNet(nn.Module):
    """Small U-Net; out = premultiplied RGBA (the alpha channel IS the matte —
    trained on premultiplied pairs so transparent regions contribute no loss).
    Module names are the weight-key contract with the Rust helper."""

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(3, 16, 3, padding=1)
        self.enc2 = nn.Conv2d(16, 32, 3, padding=1)
        self.enc3 = nn.Conv2d(32, 64, 3, padding=1)
        self.mid = nn.Conv2d(64, 64, 3, padding=1)
        self.up1a = nn.Conv2d(64, 32, 3, padding=1)
        self.up1b = nn.Conv2d(96, 32, 3, padding=1)
        self.up2a = nn.Conv2d(32, 16, 3, padding=1)
        self.up2b = nn.Conv2d(48, 16, 3, padding=1)
        self.up3a = nn.Conv2d(16, 8, 3, padding=1)
        self.out = nn.Conv2d(24, 4, 3, padding=1)

    def forward(self, x):
        d1 = F.relu(self.enc1(x))
        d2 = F.relu(self.enc2(F.max_pool2d(d1, 2)))
        d3 = F.relu(self.enc3(F.max_pool2d(d2, 2)))
        m = F.relu(self.mid(F.max_pool2d(d3, 2)))
        u1 = F.relu(self.up1a(F.interpolate(m, scale_factor=2, mode="nearest")))
        u1 = F.relu(self.up1b(torch.cat([u1, d3], 1)))
        u2 = F.relu(self.up2a(F.interpolate(u1, scale_factor=2, mode="nearest")))
        u2 = F.relu(self.up2b(torch.cat([u2, d2], 1)))
        u3 = F.relu(self.up3a(F.interpolate(u2, scale_factor=2, mode="nearest")))
        return self.out(torch.cat([u3, d1], 1))


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

def load_pairs(data_dir, device):
    """Matched pairs: inputs as (N,3,H,W) straight RGB (the model's input is
    RGB, same as the helper feeds it), targets as (N,4,H,W) PREMULTIPLIED RGBA
    (target alpha is the artist's matte; premultiplying zeroes transparent
    regions so they contribute no loss)."""
    with open(os.path.join(data_dir, "pairs.json")) as f:
        meta = json.load(f)
    ins, tgt = [], []
    for p in meta["pairs"]:
        ins.append(np.asarray(Image.open(os.path.join(data_dir, p["input"])).convert("RGB"), np.float32) / 255.0)
        b = np.asarray(Image.open(os.path.join(data_dir, p["target"])).convert("RGBA"), np.float32) / 255.0
        b[:, :, :3] *= b[:, :, 3:4]
        tgt.append(b)
    def to_t(list_of_arrays):
        return torch.stack([torch.from_numpy(a).permute(2, 0, 1) for a in list_of_arrays]).to(device)
    return to_t(ins), to_t(tgt), meta


def crop_flip(x, t, n, crop, rng):
    """Random crops (same offset per pair) + random H/V flips. CopyCat-style."""
    h, w = x.shape[2], x.shape[3]
    if crop < h or crop < w:
        oy = rng.integers(0, h - crop + 1, (n,))
        ox = rng.integers(0, w - crop + 1, (n,))
        xs = torch.stack([x[i, :, y:y + crop, x0:x0 + crop] for i, (y, x0) in enumerate(zip(oy, ox))])
        ts = torch.stack([t[i, :, y:y + crop, x0:x0 + crop] for i, (y, x0) in enumerate(zip(oy, ox))])
    else:
        xs, ts = x, t
    fliph = rng.integers(0, 2, (n,)).astype(bool)
    flipv = rng.integers(0, 2, (n,)).astype(bool)
    xs = torch.stack([torch.flip(c, [2]) if h_ else c for c, h_ in zip(xs, fliph)])
    ts = torch.stack([torch.flip(c, [2]) if h_ else c for c, h_ in zip(ts, fliph)])
    xs = torch.stack([torch.flip(c, [1]) if v else c for c, v in zip(xs, flipv)])
    ts = torch.stack([torch.flip(c, [1]) if v else c for c, v in zip(ts, flipv)])
    return xs, ts


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * math.log10(1.0 / mse) if mse > 0 else float("inf")


def save_png(t, path):
    arr = t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    if arr.shape[-1] == 4:
        # Enforce the premultiplied invariant, same as the helper does.
        arr[:, :, :3] = np.minimum(arr[:, :, :3], arr[:, :, 3:4])
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


def loss_plot(losses, path):
    """Tiny loss curve drawn with PIL — no matplotlib dependency."""
    w, h = 640, 240
    img = Image.new("RGB", (w, h), (20, 20, 24))
    px = img.load()
    lo, hi = min(losses), max(losses)
    span = max(hi - lo, 1e-9)
    n = max(len(losses) - 1, 1)
    for i, v in enumerate(losses):
        x = int(i / n * (w - 1))
        y = int((1 - (v - lo) / span) * (h - 1))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if 0 <= x + dx < w and 0 <= y + dy < h:
                    px[x + dx, y + dy] = (120, 180, 255)
    img.save(path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Train the CopyCraft MiniUNet on matched pairs")
    ap.add_argument("--data", required=True, help="dataset folder (input/ + target/ + pairs.json)")
    ap.add_argument("--out", required=True, help="run folder for checkpoints, model, logs")
    ap.add_argument("--crop", type=int, default=256, help="random crop size (CopyCat default 256)")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-halve-every", type=int, default=3000, help="steps between LR halvings (0 = off)")
    ap.add_argument("--holdout", type=int, default=1, help="last N pairs kept for eval, never trained on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", help="checkpoint.pt to continue from")
    args = ap.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"device: {device}")

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    ins, tgt, meta = load_pairs(args.data, device)
    n_pairs = ins.shape[0]
    n_train = n_pairs - args.holdout
    if n_train < 1:
        raise SystemExit(f"holdout {args.holdout} leaves no training pairs (have {n_pairs})")
    print(f"pairs: {n_pairs} @ {ins.shape[2]}x{ins.shape[3]} (train {n_train}, eval {args.holdout})")

    model = MiniUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_step = 0
    losses = []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        losses = ck["losses"]
        print(f"resumed from step {start_step}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")
    csv_path = os.path.join(args.out, "loss.csv")
    csv_file = open(csv_path, "a", newline="")
    csv_w = csv.writer(csv_file)
    if start_step == 0:
        csv_w.writerow(["step", "loss"])

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    for step in range(start_step, args.steps):
        model.train()
        idx = rng.integers(0, n_train, (args.batch,))
        x, t = crop_flip(ins[idx], tgt[idx], args.batch, args.crop, rng)
        loss = F.l1_loss(model(x), t)
        opt.zero_grad()
        loss.backward()
        if args.lr_halve_every and step % args.lr_halve_every == 0:
            for g in opt.param_groups:
                g["lr"] *= 0.5
        opt.step()
        losses.append(loss.item())
        csv_w.writerow([step, loss.item()])
        if step % 100 == 0 or step == args.steps - 1:
            rate = (step - start_step + 1) / max(time.time() - t0, 1e-9)
            print(f"step {step:5d}  loss {loss.item():.5f}  ({rate:.1f} steps/s)")

        if (step + 1) % args.checkpoint_every == 0 or step == args.steps - 1:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "losses": losses},
                       os.path.join(args.out, "checkpoint.pt"))
            save_file(model.state_dict(), os.path.join(args.out, "model.safetensors"))
            with open(os.path.join(args.out, "config.json"), "w") as f:
                json.dump({"arch": "miniunet", "in": 3, "out": 4, "crop": args.crop,
                           "steps": step + 1, "final_loss": losses[-1],
                           "size": list(ins.shape[2:]), "source": meta.get("count"),
                           "safetensors": "model.safetensors"}, f, indent=2)

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                eval_dir = os.path.join(args.out, f"eval-{step + 1}")
                os.makedirs(eval_dir, exist_ok=True)
                # Replicate-pad the eval input like the helper does (M4 edge
                # padding, PAD px per side), then crop the interior — the eval
                # frame must equal what the helper produces in EffectCraft.
                x_eval = F.pad(ins[n_train:], (PAD, PAD, PAD, PAD), mode="replicate")
                out = model(x_eval)[:, :, PAD:-PAD, PAD:-PAD]
                p_in = psnr(ins[n_train:], tgt[n_train:, :3])
                p_out = psnr(out, tgt[n_train:])
                print(f"  eval {step + 1}: input {p_in:.2f} dB -> model {p_out:.2f} dB")
                if args.holdout:
                    save_png(ins[n_train:], os.path.join(eval_dir, "input.png"))
                    save_png(tgt[n_train:], os.path.join(eval_dir, "target.png"))
                    save_png(out, os.path.join(eval_dir, "output.png"))

    csv_file.close()
    loss_plot(losses, os.path.join(args.out, "loss.png"))
    print(f"saved {args.out}/model.safetensors ({n_params:,} params) + config.json + loss.png")


if __name__ == "__main__":
    main()
