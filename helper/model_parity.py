#!/usr/bin/env python3
"""M2 parity test (no EffectCraft needed): drive the helper over the wire with
gate_input.png and the real model, and require the output to match a fresh
spike run on the same frame (identical code + weights + input math → the
comparison should be exact; tolerance 1/255 for safety).

Usage: python3 helper/model_parity.py"""
import json
import os
import subprocess
import sys
import tempfile

HELPER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HELPER_DIR)
HELPER = os.path.join(HELPER_DIR, "target", "release", "effectcraft-helper-copycraft")
SPIKE = os.path.join(REPO, "spike", "target", "release", "copycraft-spike")
MODEL = os.path.join(REPO, "training", "models", "miniunet.safetensors")
GATE_INPUT = os.path.join(REPO, "training", "test", "gate_input.png")
MAGIC = "@ec-helper "


def main():
    if not os.path.exists(HELPER):
        sys.exit(f"build first: {HELPER} missing")
    if not os.path.exists(SPIKE) or not os.path.exists(MODEL):
        sys.exit(f"missing spike binary or model ({SPIKE}, {MODEL})")

    with tempfile.TemporaryDirectory() as td:
        # Fresh expected output from the spike (deterministic). --pad 4 mirrors
        # the helper's M4 replicate edge padding.
        expected_png = os.path.join(td, "expected.png")
        r = subprocess.run([SPIKE, GATE_INPUT, expected_png, "--pad", "4"], capture_output=True)
        if r.returncode != 0:
            sys.exit(f"spike run failed: {r.stderr}")

        from PIL import Image
        import numpy as np
        img = np.asarray(Image.open(GATE_INPUT)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        # Premultiplied RGBA f32 (alpha 1), row 0 on top.
        rgba = np.dstack([img, np.ones((h, w), np.float32)])
        frame_bytes = rgba.astype(np.float32).tobytes()

        frames = os.path.join(td, "exchange.frames")
        with open(frames, "wb") as f:
            f.write(frame_bytes)

        p = subprocess.Popen([HELPER, "--effectcraft-helper"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        reqs = [
            {"op": "hello", "version": 1, "frames": frames},
            {"op": "render", "effect": "io.copycraft.infer", "instance": 1,
             "time": 0.0, "frame": {"offset": 0, "width": w, "height": h},
             "layer_size": [w, h], "flat": [1.0, 0.0], "texts": [MODEL],
             "frame_rate": 30.0},
            {"op": "shutdown"},
        ]
        out, err = p.communicate(
            b"".join(json.dumps(q).encode() + b"\n" for q in reqs), timeout=120)

        replies = []
        for line in out.decode().splitlines():
            if line.startswith(MAGIC):
                replies.append(json.loads(line[len(MAGIC):]))
        if p.returncode != 0:
            sys.exit(f"helper exited {p.returncode}: {err.decode()}")
        if not replies or replies[0].get("op") != "hello":
            sys.exit(f"no hello reply: {replies}")
        if replies[1].get("op") != "done":
            sys.exit(f"render failed: {replies[1]} {err.decode()}")

        with open(frames, "rb") as f:
            got = np.frombuffer(f.read(), np.float32).reshape(h, w, 4)
        got_rgb = got[:, :, :3]
        # Same truncation the spike uses when writing PNG: (v * 255) as u8.
        got_u8 = (np.clip(got_rgb, 0, 1) * 255).astype(np.uint8)
        exp_u8 = np.asarray(Image.open(expected_png))

        diff = np.abs(got_u8.astype(np.int32) - exp_u8.astype(np.int32))
        maxdiff = int(diff.max())
        print(f"helper-vs-spike max abs diff: {maxdiff}/255 ({(diff > 1).sum()} px > 1)")
        if maxdiff > 1:
            sys.exit("FAIL: helper output does not match the spike")

        in_u8 = (img * 255).astype(np.uint8)
        changed = int(np.abs(got_u8.astype(np.int32) - in_u8.astype(np.int32)).max())
        print(f"output-vs-input max abs diff: {changed}/255")
        if changed == 0:
            sys.exit("FAIL: model did not change the frame (passthrough?)")
        print("PASS: helper inference matches the spike, and the model actually ran")


if __name__ == "__main__":
    main()
