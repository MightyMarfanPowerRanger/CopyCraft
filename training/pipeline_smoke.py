#!/usr/bin/env python3
"""M3 pipeline smoke: synthetic pairs → build → train (short) → the trained
model must load in the helper and reproduce torch's forward within 1/255.

Usage: .venv/bin/python training/pipeline_smoke.py [--steps 600]
Requires the helper binary built. Runs a few minutes on MPS/CPU."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = sys.executable
HELPER = os.path.join(REPO, "helper", "target", "release", "effectcraft-helper-copycraft")
MAGIC = "@ec-helper "


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        sys.exit(f"FAILED: {' '.join(cmd)}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--skip-helper", action="store_true",
                    help="stop after training (e.g. on the training PC, which has no helper binary)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        synth = os.path.join(td, "synth")
        run([PY, os.path.join(HERE, "make_synthetic_pairs.py"), "--out", synth])
        run([PY, os.path.join(HERE, "copycraft_build.py"),
             "--input", os.path.join(synth, "raw_in"),
             "--target", os.path.join(synth, "raw_tgt"),
             "--out", os.path.join(synth, "dataset")])
        run_dir = os.path.join(td, "run")
        run([PY, os.path.join(HERE, "copycraft_train.py"),
             "--data", os.path.join(synth, "dataset"),
             "--out", run_dir,
             "--steps", str(args.steps),
             "--batch", str(args.batch),
             "--crop", "128",
             "--holdout", "1",
             "--eval-every", str(args.steps)], timeout=900)

        # The trainer's eval folder has input/target/output of the held-out pair
        # (torch's forward). The helper must reproduce `output` from `input`.
        eval_dir = os.path.join(run_dir, f"eval-{args.steps}")
        model = os.path.join(run_dir, "model.safetensors")
        for f in (model, os.path.join(eval_dir, "input.png"),
                  os.path.join(eval_dir, "output.png")):
            if not os.path.exists(f):
                sys.exit(f"missing artifact: {f}")

        if args.skip_helper:
            print(f"PASS: builder -> trainer round-trip on {args.steps} steps "
                  f"(helper check skipped)")
            return

        from PIL import Image
        import numpy as np
        img = np.asarray(Image.open(os.path.join(eval_dir, "input.png"))).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        rgba = np.dstack([img, np.ones((h, w), np.float32)])
        frames = os.path.join(td, "exchange.frames")
        open(frames, "wb").write(rgba.astype(np.float32).tobytes())

        p = subprocess.Popen([HELPER, "--effectcraft-helper"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        reqs = [
            {"op": "hello", "version": 1, "frames": frames},
            {"op": "render", "effect": "io.copycraft.infer", "instance": 1,
             "time": 0.0, "frame": {"offset": 0, "width": w, "height": h},
             "layer_size": [w, h], "flat": [1.0, 0.0], "texts": [model],
             "frame_rate": 30.0},
            {"op": "shutdown"},
        ]
        out, err = p.communicate(b"".join(json.dumps(q).encode() + b"\n" for q in reqs), timeout=120)
        replies = [json.loads(l[len(MAGIC):]) for l in out.decode().splitlines() if l.startswith(MAGIC)]
        if p.returncode != 0 or len(replies) < 2 or replies[1].get("op") != "done":
            sys.exit(f"helper render failed: {replies} {err.decode()}")

        got = np.frombuffer(open(frames, "rb").read(), np.float32).reshape(h, w, 4)
        got_u8 = (np.clip(got, 0, 1) * 255).astype(np.uint8)
        exp = np.asarray(Image.open(os.path.join(eval_dir, "output.png")))
        # The 4-channel trainer saves RGBA eval frames; compare every channel.
        diff = np.abs(got_u8.astype(np.int32) - exp.astype(np.int32))
        maxdiff = int(diff.max())
        print(f"helper vs torch eval output ({exp.shape}): max abs diff {maxdiff}/255")
        if maxdiff > 1:
            sys.exit("FAIL: retrained model diverges between helper and torch")
        print(f"PASS: builder → trainer → helper round-trip ({args.steps} steps)")


if __name__ == "__main__":
    main()
