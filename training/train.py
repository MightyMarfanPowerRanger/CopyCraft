#!/usr/bin/env python3
"""M0 spike: train a mini U-Net to deblur synthetic images (CopyCat-shaped recipe).

- Random 128px crops from 8 clean images, Gaussian blur sigma ~ U(1,2) applied
  in torch (so the blur is reproducible on any backend).
- L1 loss, Adam, 800 steps, batch 8.
- Saves models/miniunet.safetensors + models/config.json (module names match
  the Rust/candle mirror exactly: enc1, enc2, enc3, mid, up1a, up1b, up2a,
  up2b, up3a, out).
- Writes test frames: blurred input, clean target, torch model output (PNG).
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "clean")
MODELS = os.path.join(HERE, "models")
TEST = os.path.join(HERE, "test")
CROP = 128
STEPS = 1500
BATCH = 8

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {device}")


class MiniUNet(nn.Module):
    """Small U-Net with skip connections; module names are the weight-key contract."""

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
        self.out = nn.Conv2d(24, 3, 3, padding=1)

    def forward(self, x):
        d1 = F.relu(self.enc1(x))                       # 128
        d2 = F.relu(self.enc2(F.max_pool2d(d1, 2)))     # 64
        d3 = F.relu(self.enc3(F.max_pool2d(d2, 2)))     # 32
        m = F.relu(self.mid(F.max_pool2d(d3, 2)))       # 16
        u1 = F.relu(self.up1a(F.interpolate(m, scale_factor=2, mode="nearest")))
        u1 = F.relu(self.up1b(torch.cat([u1, d3], 1)))  # 32
        u2 = F.relu(self.up2a(F.interpolate(u1, scale_factor=2, mode="nearest")))
        u2 = F.relu(self.up2b(torch.cat([u2, d2], 1)))  # 64
        u3 = F.relu(self.up3a(F.interpolate(u2, scale_factor=2, mode="nearest")))
        return self.out(torch.cat([u3, d1], 1))         # 128


def gaussian_kernel(sigma, k=7):
    ax = torch.arange(k, dtype=torch.float32, device=device) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, k, k)


def load_clean():
    imgs = []
    for name in sorted(os.listdir(DATA)):
        if not name.endswith(".png"):
            continue
        arr = np.asarray(Image.open(os.path.join(DATA, name)), np.float32) / 255.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1).to(device))
    return torch.stack(imgs)  # (N, 3, 256, 256)


def make_batch(clean, train=True):
    n = clean.shape[0] - 1 if train else 1
    idx = torch.randint(0, n, (BATCH,))
    full = clean[idx]
    if train:
        oy = torch.randint(0, 256 - CROP + 1, (BATCH,))
        ox = torch.randint(0, 256 - CROP + 1, (BATCH,))
        crops = torch.stack([f[:, y:y + CROP, x:x + CROP]
                             for f, y, x in zip(full, oy, ox)])
        # random flips
        fliph = torch.randint(0, 2, (BATCH,)).bool()
        flipv = torch.randint(0, 2, (BATCH,)).bool()
        crops = torch.stack([torch.flip(c, [2]) if h else c for c, h in zip(crops, fliph)])
        crops = torch.stack([torch.flip(c, [1]) if v else c for c, v in zip(crops, flipv)])
        sigma = 1.0 + torch.rand(BATCH, device=device)
    else:
        crops = full
        sigma = torch.full((BATCH,), 1.5, device=device)
    blurred = torch.stack([
        F.conv2d(crops[i:i + 1], gaussian_kernel(s.item()).repeat(3, 1, 1, 1),
                 padding=3, groups=3)[0]
        for i, s in enumerate(sigma)
    ])
    return blurred, crops


def main():
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(TEST, exist_ok=True)
    clean = load_clean()
    print(f"loaded {clean.shape[0]} clean images, shape {tuple(clean.shape)}")

    model = MiniUNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(STEPS):
        blurred, target = make_batch(clean)
        out = model(blurred)
        loss = F.l1_loss(out, target)
        opt.zero_grad()
        loss.backward()
        opt.param_groups[0]["lr"] = 1e-3 * (0.5 ** (step // 500))
        opt.step()
        losses.append(loss.item())
        if step % 100 == 0 or step == STEPS - 1:
            print(f"step {step:4d}  loss {loss.item():.5f}")

    # ---- eval: gate frame (training distribution) + held-out image 8 ----
    model.eval()
    with torch.no_grad():

        def save(t, name):
            arr = t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            Image.fromarray((arr * 255).astype(np.uint8)).save(
                os.path.join(TEST, name))

        def run_pair(clean_img, sigma, prefix):
            blur = F.conv2d(clean_img,
                            gaussian_kernel(sigma).repeat(3, 1, 1, 1),
                            padding=3, groups=3)
            out = model(blur)
            save(clean_img, f"{prefix}_clean.png")
            save(blur, f"{prefix}_input.png")
            save(out, f"{prefix}_torch_out.png")
            mse_out = ((out - clean_img) ** 2).mean().item()
            psnr_out = 10 * math.log10(1.0 / mse_out) if mse_out > 0 else float("inf")
            mse_in = ((blur - clean_img) ** 2).mean().item()
            psnr_in = 10 * math.log10(1.0 / mse_in) if mse_in > 0 else float("inf")
            return psnr_in, psnr_out

        psnr_gate_in, psnr_gate_out = run_pair(clean[:1], 1.8, "gate")
        psnr_val_in, psnr_val_out = run_pair(clean[-1:], 1.5, "test")
        print(f"GATE PSNR (training img, sigma 1.8): "
              f"input {psnr_gate_in:.2f} dB -> model {psnr_gate_out:.2f} dB")
        print(f"VAL  PSNR (held-out img, sigma 1.5): "
              f"input {psnr_val_in:.2f} dB -> model {psnr_val_out:.2f} dB")

    # ---- save safetensors + config (names are the Rust-side contract) ----
    save_file(model.state_dict(), os.path.join(MODELS, "miniunet.safetensors"))
    with open(os.path.join(MODELS, "config.json"), "w") as f:
        json.dump({"arch": "miniunet", "in": 3, "out": 3, "crop": CROP,
                   "safetensors": "miniunet.safetensors",
                   "final_loss": losses[-1]}, f, indent=2)
    print(f"saved models/miniunet.safetensors ({n_params:,} params) + config.json")


if __name__ == "__main__":
    main()
