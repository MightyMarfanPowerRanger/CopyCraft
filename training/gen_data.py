#!/usr/bin/env python3
"""M0 spike: generate synthetic clean images for the blur/deblur dataset.

9 distinct 256x256 RGB patterns -> data/clean/img_00..08.png
Image 8 is held out for validation; the trainer never crops it.
"""
import os
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "clean")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(7)
SIZE = 256


def grad(direction="diag"):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / (SIZE - 1)
    if direction == "diag":
        c = (x + y) / 2
    elif direction == "h":
        c = x
    else:
        c = y
    r = np.sin(c * np.pi * 3) * 0.5 + 0.5
    g = np.cos(c * np.pi * 5) * 0.4 + 0.5
    b = np.sin(c * np.pi * 7 + 1.3) * 0.3 + 0.5
    return np.stack([r, g, b], -1)


def circles():
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    for cx, cy, rad, col in [(64, 64, 42, (0.9, 0.2, 0.2)),
                             (192, 88, 30, (0.2, 0.8, 0.3)),
                             (128, 200, 55, (0.2, 0.3, 0.9)),
                             (40, 200, 18, (0.9, 0.8, 0.2))]:
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        mask = (d < rad).astype(np.float32)
        # soft edge
        mask = np.clip((rad - d) / 2.0, 0, 1) ** 2
        img += mask[..., None] * np.array(col, np.float32)
    return np.clip(img + 0.1, 0, 1)


def rings():
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    d = np.sqrt((x - 128) ** 2 + (y - 128) ** 2) / 12
    v = 0.5 + 0.45 * np.sin(d)
    return np.stack([v, 1 - v, 0.5 + 0.4 * np.cos(d)], -1)


def checker():
    y, x = np.mgrid[0:SIZE, 0:SIZE] // 32
    v = ((x + y) % 2).astype(np.float32)
    v = 0.15 + 0.7 * v
    return np.stack([v, v * 0.6, 1 - v * 0.5], -1)


def blobs():
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    for _ in range(18):
        cx, cy = rng.integers(0, SIZE, 2)
        r = rng.integers(12, 40)
        col = rng.random(3)
        y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        img += np.clip((r - d) / 4, 0, 1)[..., None] * col
    return np.clip(img, 0, 1)


def bars():
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    for i, (x0, w, ang) in enumerate([(20, 14, 0.4), (90, 22, -0.3),
                                      (160, 10, 0.7), (230, 18, -0.5)]):
        y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
        d = np.abs((x - x0) + ang * (y - 128))
        img += np.clip((w - d) / 3, 0, 1)[..., None] * np.array(
            [0.8, 0.4, 0.6], np.float32) * (i % 2 + 1) / 2
    return np.clip(img, 0, 1)


def discs_grid():
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    for gx in range(64, SIZE, 64):
        for gy in range(64, SIZE, 64):
            d = np.sqrt((x - gx) ** 2 + (y - gy) ** 2)
            img += np.clip((16 - d) / 3, 0, 1)[..., None] * \
                np.array([0.3, 0.9, 0.9], np.float32)
    return np.clip(img, 0, 1)


def star():
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    ang = np.arctan2(y - 128, x - 128)
    r = np.sqrt((x - 128) ** 2 + (y - 128) ** 2)
    v = 0.5 + 0.45 * np.cos(ang * 5) * np.clip(1 - r / 130, 0, 1)
    return np.stack([v, 0.2 + 0.6 * np.clip(r / 130, 0, 1), 1 - v], -1)


def spiral():
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    ang = np.arctan2(y - 128, x - 128) + \
        np.sqrt((x - 128) ** 2 + (y - 128) ** 2) / 8
    v = 0.5 + 0.45 * np.sin(ang * 3)
    return np.stack([v, 0.5 + 0.4 * np.cos(ang * 5), 0.5 - 0.3 * v], -1)


GEN = [grad, circles, rings, checker, blobs, bars, discs_grid, star, spiral]

for i, fn in enumerate(GEN):
    img = (np.clip(fn(), 0, 1) * 255).astype(np.uint8)
    p = os.path.join(OUT, f"img_{i:02d}.png")
    Image.fromarray(img).save(p)
    print("wrote", p)
print("done: 9 images, img_08 is the held-out validation image")
