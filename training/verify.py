#!/usr/bin/env python3
"""M0 verify: torch-vs-candle parity + quality, plus a side-by-side montage."""
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "test")


def load(name):
    return np.asarray(Image.open(os.path.join(TEST, name)), np.float32) / 255.0


def psnr(a, b):
    mse = ((a - b) ** 2).mean()
    return 10 * math.log10(1.0 / mse) if mse > 0 else float("inf")


def main():
    torch_out = load("test_torch_out.png")
    candle_out = load("spike_out.png")
    clean = load("test_clean.png")
    blur = load("test_input.png")

    parity_psnr = psnr(torch_out, candle_out)
    parity_maxdiff = np.abs(torch_out - candle_out).max()
    quality_psnr = psnr(candle_out, clean)
    input_psnr = psnr(blur, clean)

    gate_clean = load("gate_clean.png")
    gate_torch = load("gate_torch_out.png")
    gate_psnr_torch = psnr(gate_torch, gate_clean)

    print(f"PARITY torch-vs-candle: PSNR {parity_psnr:.2f} dB, "
          f"max abs diff {parity_maxdiff:.6f}")
    print(f"QUALITY candle out vs clean: {quality_psnr:.2f} dB "
          f"(blurred input was {input_psnr:.2f} dB)")
    print(f"GATE   torch out vs clean (training img): {gate_psnr_torch:.2f} dB")

    # montage: rows = [gate, test], cols = [input, clean, torch, candle];
    # gate row has no candle column -> white pad to equal width.
    def row(prefix):
        inp = load(f"{prefix}_input.png")
        cln = load(f"{prefix}_clean.png")
        tor = load(f"{prefix}_torch_out.png")
        if prefix == "test":
            return np.concatenate([inp, cln, tor, candle_out], axis=1)
        pad = np.ones_like(tor)
        return np.concatenate([inp, cln, tor, pad], axis=1)

    montage = np.concatenate([row("gate"), row("test")], axis=0)
    Image.fromarray((np.clip(montage, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(TEST, "montage.png"))
    print("wrote test/montage.png "
          "(rows: gate/train, test/held-out | cols: input, clean, torch, candle)")
    verdict = "PASS" if parity_psnr > 50 and gate_psnr_torch > 35 else "FAIL"
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
