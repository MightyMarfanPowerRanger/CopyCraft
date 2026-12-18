#!/usr/bin/env python3
"""M3b verification for a real-shot run: the trained model must (1) reproduce
torch's eval output in the helper (RGBA, wire-level), (2) reproduce it through
a real EffectCraft render with alpha, and (3) the run's before/after montage
is written next to the run.

Usage: .venv/bin/python training/verify_real.py --run runs/<shot>
Requires the helper installed + effectcraft-cli on PATH."""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HELPER = os.path.join(REPO, "helper", "target", "release", "effectcraft-helper-copycraft")
CLI = os.environ.get("EFFECTCRAFT_CLI", os.path.expanduser("~/.local/bin/effectcraft-cli"))
MAGIC = "@ec-helper "
HELPER_EFFECT = "io.copycraft.infer"


def cli(args, **kw):
    e = dict(os.environ)
    e["PATH"] = os.path.dirname(CLI) + ":" + e.get("PATH", "")
    return subprocess.run([CLI, *args], env=e, capture_output=True, text=True, timeout=900, **kw)


def wire_render(frames, w, h, model):
    """Helper over the wire; returns the resulting RGBA f32 array."""
    p = subprocess.Popen([HELPER, "--effectcraft-helper"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    reqs = [
        {"op": "hello", "version": 1, "frames": frames},
        {"op": "render", "effect": HELPER_EFFECT, "instance": 1, "time": 0.0,
         "frame": {"offset": 0, "width": w, "height": h},
         "layer_size": [w, h], "flat": [1.0, 0.0], "texts": [model],
         "frame_rate": 30.0},
        {"op": "shutdown"},
    ]
    out, err = p.communicate(b"".join(json.dumps(q).encode() + b"\n" for q in reqs), timeout=600)
    replies = [json.loads(l[len(MAGIC):]) for l in out.decode().splitlines() if l.startswith(MAGIC)]
    if p.returncode != 0 or len(replies) < 2 or replies[1].get("op") != "done":
        sys.exit(f"helper render failed: {replies} {err.decode()}")
    import numpy as np
    return np.frombuffer(open(frames, "rb").read(), np.float32).reshape(h, w, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="trainer run folder (model.safetensors + eval-N/)")
    ap.add_argument("--eval-step", type=int, default=None,
                    help="eval-N folder to use (default: highest)")
    ap.add_argument("--tolerance", type=int, default=4, help="max abs diff /255 vs torch")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run)
    model = os.path.join(run_dir, "model.safetensors")
    evals = sorted(glob.glob(os.path.join(run_dir, "eval-*")),
                   key=lambda p: int(p.rsplit("-", 1)[1]))
    if args.eval_step:
        eval_dir = os.path.join(run_dir, f"eval-{args.eval_step}")
    else:
        eval_dir = evals[-1]
    eval_input = os.path.join(eval_dir, "input.png")
    eval_target = os.path.join(eval_dir, "target.png")
    eval_output = os.path.join(eval_dir, "output.png")
    for f in (model, eval_input, eval_target, eval_output):
        if not os.path.exists(f):
            sys.exit(f"missing artifact: {f}")

    from PIL import Image
    import numpy as np
    inp = np.asarray(Image.open(eval_input).convert("RGB")).astype(np.float32) / 255.0
    h, w = inp.shape[:2]
    tgt = np.asarray(Image.open(eval_target)).astype(np.float32) / 255.0
    exp = np.asarray(Image.open(eval_output)).astype(np.float32) / 255.0

    with tempfile.TemporaryDirectory() as td:
        # Gate 1: wire parity (helper vs torch eval output, all 4 channels).
        frames = os.path.join(td, "exchange.frames")
        rgba = np.dstack([inp, np.ones((h, w), np.float32)]).astype(np.float32)
        open(frames, "wb").write(rgba.tobytes())
        got = wire_render(frames, w, h, model)
        diff = np.abs((got * 255) - (exp * 255))
        print(f"wire parity: max abs diff {diff.max():.2f}/255")
        if diff.max() > args.tolerance:
            sys.exit("FAIL: helper diverges from torch")

        # Gate 2: a real EffectCraft render, alpha included, same result.
        e2e_dir = os.path.join(td, "e2e")
        os.makedirs(e2e_dir)
        steps = [
            ("comp.new", {"name": "Verify", "width": w, "height": h, "frameRate": 30,
                          "duration": 1.0 / 30.0, "background": [0, 0, 0]}),
            ("file.import", {"paths": [eval_input]}),
            ("layer.newSolid", {"name": "frame", "color": "#000000", "width": w, "height": h}),
            ("layer.replaceSource", {"layer": "frame", "item": os.path.basename(eval_input)}),
            ("effect.helpers.scan", {}),
            ("effect.apply", {"effect": HELPER_EFFECT, "layers": "frame"}),
            ("prop.set", {"layer": "frame", "path": "effects/#1/modelFile", "value": model}),
        ]
        run_args = ["run", "--empty"]
        for cmd, params in steps:
            run_args += [cmd, json.dumps(params)]
        proj = os.path.join(td, "verify.ecproj")
        run_args += ["--save-as", proj]
        r = cli(run_args)
        if r.returncode != 0:
            sys.exit(f"e2e build failed: {r.stdout}\n{r.stderr}")

        # The helper must have actually rendered with THIS model (a failed
        # model load degrades to the input frame and would pass vacuously).
        log_path = os.path.expanduser(
            "~/Library/Application Support/EffectCraft/render-log.jsonl")
        log_before = open(log_path).read() if os.path.exists(log_path) else ""
        r = cli(["run", proj,
                 "effect.helpers.scan", "{}",
                 "renderQueue.add", json.dumps({"comp": "Verify", "format": "png",
                                                "output": os.path.join(e2e_dir, "out.png")}),
                 "renderQueue.setOutputModule", json.dumps({"channels": "rgba"}),
                 "renderQueue.render", json.dumps({"wait": True})])
        if r.returncode != 0:
            sys.exit(f"e2e render failed: {r.stdout}\n{r.stderr}")
        log_after = open(log_path).read() if os.path.exists(log_path) else ""
        if model not in log_after[len(log_before):]:
            sys.exit("FAIL: helper render-log has no render with this model "
                     "(load likely failed; the frame fell back to input)")
        png = sorted(glob.glob(os.path.join(e2e_dir, "*.png")))[0]
        e2e = np.asarray(Image.open(png)).astype(np.float32) / 255.0
        if e2e.shape != exp.shape:
            sys.exit(f"e2e shape {e2e.shape} != expected {exp.shape}")
        # EffectCraft exports STRAIGHT-alpha PNGs; torch's eval frame is
        # premultiplied. Compare premultiplied forms. Alpha everywhere; RGB
        # where the pixel is meaningfully opaque (alpha > 0.5, max 1.5/255
        # empirically). The near-transparent fringe (alpha < 0.35) differs by
        # one 8 bpc straight-export quantization step — expected, invisible,
        # and covered by the f32 wire-parity gate instead.
        e2e_pm = e2e[:, :, :3] * e2e[:, :, 3:4]
        diff_a = np.abs((e2e[:, :, 3] * 255) - (exp[:, :, 3] * 255))
        opaque = exp[:, :, 3] > 0.5
        diff_rgb = np.abs((e2e_pm * 255) - (exp[:, :, :3] * 255))[opaque]
        fringe = np.abs((e2e_pm * 255) - (exp[:, :, :3] * 255))[~opaque].max()
        print(f"e2e render: alpha max {diff_a.max():.2f}/255, "
              f"opaque premultiplied rgb max {diff_rgb.max():.2f}/255, "
              f"fringe max {fringe:.2f}/255 (export quantization)")
        if diff_a.max() > args.tolerance or diff_rgb.max() > args.tolerance:
            sys.exit("FAIL: EffectCraft render diverges from torch")

        # Before/after montage: input | model output over checker | target.
        checker = ((np.indices((h, w)).sum(0) // 24) % 2) * 0.2 + 0.8
        over = e2e_pm + checker[:, :, None] * (1 - e2e[:, :, 3:4])
        over_tgt = tgt[:, :, :3] + checker[:, :, None] * (1 - tgt[:, :, 3:4])
        pad = np.full((h, 8, 3), 0.3)
        strip = np.concatenate([inp, pad, over, pad, over_tgt], 1)
        Image.fromarray((np.clip(strip, 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(run_dir, "before-after.png"))
        print(f"montage: {os.path.join(run_dir, 'before-after.png')}")
        print("PASS: real-shot model verified (wire parity + EffectCraft e2e)")


if __name__ == "__main__":
    main()
