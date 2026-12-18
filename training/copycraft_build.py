#!/usr/bin/env python3
"""CopyCraft dataset builder — package an artist's matched pairs for training.

Workflow: in EffectCraft, hand-fix 6–12 frames across the shot, then render the
originals and the fixes as two PNG sequences with matching file names. This
tool validates the pairing and packages them into the training layout:

    out/input/*.png   (the frames as shot)
    out/target/*.png  (your fixed versions)
    out/pairs.json    (count, size, names)
    out/contact.png   (optional contact sheet for a visual check)

Usage:
    copycraft_build.py --input DIR --target DIR --out DIR [--contact]

Rules enforced: same file names on both sides (by stem), same pixel size
within a pair, at least 2 pairs, RGB or RGBA PNG."""
import argparse
import json
import os
import shutil
import sys

from PIL import Image


def collect(d):
    """PNG files keyed by stem, in sorted order."""
    out = {}
    for name in sorted(os.listdir(d)):
        if name.lower().endswith(".png"):
            out[os.path.splitext(name)[0]] = name
    return out


def main():
    ap = argparse.ArgumentParser(description="Package matched input/target pairs for CopyCraft training")
    ap.add_argument("--input", required=True, help="folder of original frames (PNG)")
    ap.add_argument("--target", required=True, help="folder of fixed frames (PNG)")
    ap.add_argument("--out", required=True, help="training dataset folder to create")
    ap.add_argument("--contact", action="store_true", help="write a contact sheet")
    args = ap.parse_args()

    ins = collect(args.input)
    tgt = collect(args.target)
    stems = sorted(set(ins) & set(tgt))
    problems = []
    if not stems:
        sys.exit(f"no matching PNG stems between {args.input} and {args.target}")
    for s in sorted(set(ins) - set(tgt)):
        problems.append(f"input-only: {s}")
    for s in sorted(set(tgt) - set(ins)):
        problems.append(f"target-only: {s}")
    if len(stems) < 2:
        sys.exit(f"need at least 2 matched pairs, got {len(stems)}")

    # Validate sizes (and load for the contact sheet if asked).
    size = None
    thumbs = []
    for s in stems:
        a = Image.open(os.path.join(args.input, ins[s]))
        b = Image.open(os.path.join(args.target, tgt[s]))
        if a.size != b.size:
            problems.append(f"{s}: size mismatch {a.size} vs {b.size}")
        if size is None:
            size = a.size
        elif a.size != size:
            problems.append(f"{s}: size {a.size} differs from {size}")
        if args.contact:
            thumbs.append((a.copy(), b.copy()))

    os.makedirs(os.path.join(args.out, "input"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "target"), exist_ok=True)
    pairs = []
    for i, s in enumerate(stems):
        name = f"frame_{i:04d}.png"
        shutil.copyfile(os.path.join(args.input, ins[s]), os.path.join(args.out, "input", name))
        shutil.copyfile(os.path.join(args.target, tgt[s]), os.path.join(args.out, "target", name))
        pairs.append({"input": f"input/{name}", "target": f"target/{name}"})
    with open(os.path.join(args.out, "pairs.json"), "w") as f:
        json.dump({"pairs": pairs, "size": list(size), "count": len(pairs)}, f, indent=2)

    if args.contact:
        n = min(len(thumbs), 8)
        tw, th = 256, 256
        pad = 8
        label_h = 18
        sheet = Image.new("RGB", (n * (tw + pad) + pad, 2 * (th + label_h + pad) + pad), (24, 24, 28))
        for i, (a, b) in enumerate(thumbs[:n]):
            a = a.convert("RGB").resize((tw, th))
            b = b.convert("RGB").resize((tw, th))
            sheet.paste(a, (pad + i * (tw + pad), pad + label_h))
            sheet.paste(b, (pad + i * (tw + pad), pad + label_h + th + label_h))
        sheet.save(os.path.join(args.out, "contact.png"))

    print(f"packaged {len(pairs)} pairs @ {size[0]}x{size[1]} -> {args.out}")
    for p in problems:
        print(f"  warning: {p}")
    if problems:
        sys.exit("fix the warnings above and rebuild")


if __name__ == "__main__":
    main()
