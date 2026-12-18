#!/usr/bin/env python3
"""Integration gate for the CopyCraft helper (re-runnable at every milestone).

Two checks, both headless through effectcraft-cli, both in-session
(scan → renderQueue → helpers.list in ONE `run` so the helper the render used
is the helper the listing shows):

1. Passthrough: a comp rendered through CopyCraft with no Model File must be
   pixel-identical to the same comp without the effect (M1 gate).
2. Inference: a comp whose frame is training/test/gate_input.png, with the
   model set, must (a) match a fresh spike run on the same frame within 2/255
   and (b) differ from its input — proving the model ran inside EffectCraft
   (M2 gate).

The helper's own render log ($EFFECTCRAFT_HELPER_STATE_DIR/render-log.jsonl —
the host points it at the EffectCraft settings dir) is checked before/after,
so nothing passes vacuously.

Usage: .venv/bin/python helper/gate_headless.py
Requires: effectcraft-cli on PATH (or ~/.local/bin), the helper installed in
EffectCraft's helpers dir, numpy + Pillow, and the spike binary built."""
import glob
import json
import os
import subprocess
import sys
import tempfile

HELPER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HELPER_DIR)
CLI = os.environ.get("EFFECTCRAFT_CLI", os.path.expanduser("~/.local/bin/effectcraft-cli"))
HELPER_EFFECT = "io.copycraft.infer"
ONE_FRAME = 1.0 / 30.0
MODEL = os.path.join(REPO, "training", "models", "miniunet.safetensors")
GATE_INPUT = os.path.join(REPO, "training", "test", "gate_input.png")
SPIKE = os.path.join(REPO, "spike", "target", "release", "copycraft-spike")
# The host overrides EFFECTCRAFT_HELPER_STATE_DIR with its own state dir
# (where helper_blocklist.txt lives), so the helper's render log lands there.
LOG_PATH = os.environ.get(
    "COPYCRAFT_HELPER_LOG",
    os.path.expanduser("~/Library/Application Support/EffectCraft/render-log.jsonl"))


def log_entries():
    if not os.path.exists(LOG_PATH):
        return []
    out = []
    for line in open(LOG_PATH):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def cli(args, **kw):
    e = dict(os.environ)
    e["PATH"] = os.path.dirname(CLI) + ":" + e.get("PATH", "")
    return subprocess.run([CLI, *args], env=e, capture_output=True,
                          text=True, timeout=600, **kw)


def run_steps(steps, save_as):
    args = ["run", "--empty"]
    for cmd, params in steps:
        args += [cmd, json.dumps(params)]
    args += ["--save-as", save_as]
    r = cli(args)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"run failed for {save_as}")
    return r


def render_project(project, out_dir, with_helper):
    """Render via the in-session render queue; returns the session stdout."""
    args = ["run", project]
    if with_helper:
        args += ["effect.helpers.scan", "{}"]
    args += [
        "renderQueue.add",
        json.dumps({"comp": "Gate", "format": "png",
                    "output": os.path.join(out_dir, "out.png")}),
        "renderQueue.render", json.dumps({"wait": True}),
    ]
    if with_helper:
        args += ["effect.helpers.list", "{}"]
    r = cli(args)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"render failed for {project}")
    return r.stdout


def spike_expected(out_png):
    """A fresh, deterministic spike run on gate_input.png (--pad 4 mirrors the
    helper's M4 replicate edge padding)."""
    r = subprocess.run([SPIKE, GATE_INPUT, out_png, "--pad", "4"], capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"spike run failed: {r.stderr}")


def m1_passthrough(td):
    """Comp w/ and w/o the effect, empty model → pixel-identical."""
    base_steps = [
        ("comp.new", {"name": "Gate", "width": 128, "height": 128,
                      "frameRate": 30, "duration": ONE_FRAME,
                      "background": [0.1, 0.1, 0.1]}),
        ("layer.newSolid", {"name": "red", "color": "#cc0000"}),
        ("layer.newSolid", {"name": "blue", "color": "#0033ff"}),
        ("prop.set", {"layer": "blue", "path": "transform/opacity", "value": 50}),
        ("prop.set", {"layer": "blue", "path": "transform/position", "value": [96, 96]}),
    ]
    with_ecproj = os.path.join(td, "with.ecproj")
    plain_ecproj = os.path.join(td, "plain.ecproj")
    with_dir, plain_dir = os.path.join(td, "with"), os.path.join(td, "plain")
    os.makedirs(with_dir)
    os.makedirs(plain_dir)

    run_steps(base_steps + [
        ("effect.helpers.scan", {}),
        ("effect.apply", {"effect": HELPER_EFFECT, "layers": "blue"}),
    ], with_ecproj)
    run_steps(base_steps, plain_ecproj)

    before = len(log_entries())
    with_stdout = render_project(with_ecproj, with_dir, with_helper=True)
    render_project(plain_ecproj, plain_dir, with_helper=False)
    after = log_entries()

    if "CopyCraft" not in with_stdout:
        print("FAIL (M1): helpers.list does not show CopyCraft in the render session")
        sys.exit(1)
    renders = [e for e in after[before:]
               if e.get("op") == "render" and e.get("effect") == HELPER_EFFECT]
    if not renders:
        print("FAIL (M1): helper render-log shows no render (vacuous pass)")
        sys.exit(1)

    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(sorted(glob.glob(os.path.join(with_dir, "*.png")))[0]))
    b = np.asarray(Image.open(sorted(glob.glob(os.path.join(plain_dir, "*.png")))[0]))
    maxdiff = int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())
    print(f"M1 passthrough: helper rendered {len(renders)} frame(s), max diff {maxdiff}/255")
    if maxdiff != 0:
        print("FAIL (M1): passthrough render is not pixel-identical")
        sys.exit(1)


def m2_inference(td):
    """gate_input.png through CopyCraft with the model → matches the spike."""
    m2_ecproj = os.path.join(td, "m2.ecproj")
    m2_dir = os.path.join(td, "m2")
    os.makedirs(m2_dir)
    run_steps([
        ("comp.new", {"name": "Gate", "width": 256, "height": 256,
                      "frameRate": 30, "duration": ONE_FRAME,
                      "background": [0, 0, 0]}),
        ("file.import", {"paths": [GATE_INPUT]}),
        ("layer.newSolid", {"name": "frame", "color": "#000000",
                            "width": 256, "height": 256}),
        ("layer.replaceSource", {"layer": "frame", "item": "gate_input.png"}),
        ("effect.helpers.scan", {}),
        ("effect.apply", {"effect": HELPER_EFFECT, "layers": "frame"}),
        ("prop.set", {"layer": "frame", "path": "effects/#1/modelFile",
                      "value": MODEL}),
    ], m2_ecproj)

    expected_png = os.path.join(td, "expected.png")
    spike_expected(expected_png)

    before = len(log_entries())
    render_project(m2_ecproj, m2_dir, with_helper=True)
    after = log_entries()

    import numpy as np
    from PIL import Image
    got = np.asarray(Image.open(sorted(glob.glob(os.path.join(m2_dir, "*.png")))[0])).astype(np.int32)
    exp = np.asarray(Image.open(expected_png)).astype(np.int32)
    inp = np.asarray(Image.open(GATE_INPUT)).astype(np.int32)

    models = [e for e in after[before:] if e.get("op") == "render" and e.get("model")]
    d_exp = np.abs(got - exp)
    d_inp = np.abs(got - inp)
    print(f"M2 inference: {len(models)} model render(s), vs spike max {d_exp.max()}, "
          f"vs input max {d_inp.max()}")
    if d_exp.max() > 2:
        print("FAIL (M2): render through EffectCraft diverges from the spike output")
        sys.exit(1)
    if d_inp.max() < 10:
        print("FAIL (M2): output equals the input — the model never ran")
        sys.exit(1)
    print("M2 inference: PASS (matches spike within 2/255; model demonstrably ran)")


def main():
    with tempfile.TemporaryDirectory() as td:
        m1_passthrough(td)
        m2_inference(td)
        print("PASS: CopyCraft integration gate (M1 passthrough + M2 inference)")


if __name__ == "__main__":
    main()
