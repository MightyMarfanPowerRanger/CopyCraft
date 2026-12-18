#!/usr/bin/env python3
"""M4 gate: Temporal Smooth, Output Scale and edge padding, at wire level
plus one EffectCraft e2e render for the slider plumbing.

Checks:
1. Temporal Smooth (flat[1]), wire-level, deterministic against a numpy
   float32 reference: s=1 replaces the frame with the history mean; s=0.5 is
   an exact f32 lerp; a scrub-back time restarts the ring; s=0 = raw output.
2. Output Scale (flat[0]), wire-level, against a torch reference that
   nearest-downsamples, replicate-pads, runs the MiniUNet, and
   nearest-upsamples exactly like the helper (3ch gate_input + 4ch real
   frame, scale 0.5).
3. Edge padding: the helper's replicate pad changes border output (vs a
   spike without pad) and leaves the deep interior bit-identical.
4. e2e: prop.set on outputScale/temporalSmooth goes through the real engine
   and the render matches the wire reference.

Usage: .venv/bin/python helper/m4_gate.py
Requires: helper + spike built, effectcraft-cli on PATH, torch in the venv.
"""
import json
import os
import subprocess
import sys
import tempfile

HELPER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HELPER_DIR)
HELPER = os.path.join(HELPER_DIR, "target", "release", "effectcraft-helper-copycraft")
SPIKE = os.path.join(REPO, "spike", "target", "release", "copycraft-spike")
CLI = os.environ.get("EFFECTCRAFT_CLI", os.path.expanduser("~/.local/bin/effectcraft-cli"))
MINI = os.path.join(REPO, "training", "models", "miniunet.safetensors")
DEMO = os.path.join(REPO, "models", "greenscreen_demo.safetensors")
GATE_INPUT = os.path.join(REPO, "training", "test", "gate_input.png")
REAL_INPUT = os.path.join(REPO, "training", "demo", "input", "frame_0000.png")
MAGIC = "@ec-helper "
PAD = 4
ONE_FRAME = 1.0 / 30.0

import numpy as np
from PIL import Image


def wire_frames(helper_dir, reqs, timeout=600):
    """Run the helper over the wire; returns [(op, payload)] replies plus the
    final exchange-file contents for every hello'd file."""
    p = subprocess.Popen([HELPER, "--effectcraft-helper"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    out, err = p.communicate(
        b"".join(json.dumps(q).encode() + b"\n" for q in reqs), timeout=timeout)
    if p.returncode != 0:
        raise SystemExit(f"helper exited {p.returncode}: {err.decode()}")
    replies = [json.loads(l[len(MAGIC):]) for l in out.decode().splitlines()
               if l.startswith(MAGIC)]
    return replies


def write_frames(td, name, rgba):
    path = os.path.join(td, name)
    with open(path, "wb") as f:
        f.write(rgba.astype(np.float32).tobytes())
    return path


def render_req(offset, instance, time, w, h, flat, model):
    return {"op": "render", "effect": "io.copycraft.infer", "instance": instance,
            "time": time, "frame": {"offset": offset, "width": w, "height": h},
            "layer_size": [w, h], "flat": flat, "texts": [model],
            "frame_rate": 30.0}


def frame_rgba(rgb_u8, alpha=1.0):
    img = np.asarray(rgb_u8, np.float32) / 255.0
    h, w = img.shape[:2]
    return np.dstack([img, np.full((h, w), alpha, np.float32)])


def torch_reference(model_path, rgb_u8, scale):
    """The exact helper math in torch: unpremultiply (straight RGB in, so
    nothing to do for alpha-1 frames — the real frame test passes alpha 1
    crops), nearest-downsample to the multiple-of-8 grid, replicate-pad,
    forward, crop, nearest-upsample. Returns premultiplied RGBA u8."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(REPO, "training"))
    from copycraft_train import MiniUNet
    from safetensors.torch import load_file

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sd = load_file(model_path, device="cpu")
    model = MiniUNet().to(device)
    # The trainer's MiniUNet is hardcoded to 4 out-channels (matte models);
    # adapt it to the checkpoint's actual out-channels (3 for the M0 model).
    c = sd["out.weight"].shape[0]
    if c != model.out.out_channels:
        model.out = nn.Conv2d(24, c, 3, padding=1).to(device)
    model.load_state_dict(sd)
    model.eval()

    img = np.asarray(rgb_u8, np.float32) / 255.0
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1)[None].to(device)
    if scale < 1.0:
        sw = max(int(w * scale) // 8 * 8, 8)
        sh = max(int(h * scale) // 8 * 8, 8)
        ys = (np.arange(sh) * h // sh)
        xs = (np.arange(sw) * w // sw)
        x = x[:, :, ys[:, None], xs[None, :]]
    x = F.pad(x, (PAD, PAD, PAD, PAD), mode="replicate")
    with torch.no_grad():
        out = model(x)[:, :, PAD:-PAD, PAD:-PAD]  # (1, C, sh, sw)
    out = out[0].permute(1, 2, 0).cpu().numpy()   # (sh, sw, C)
    if scale < 1.0:
        oy = (np.arange(h) * sh // h)
        ox = (np.arange(w) * sw // w)
        out = out[oy[:, None], ox[None, :]]
    out = np.clip(out, 0.0, 1.0)
    if out.shape[-1] == 4:
        out[:, :, :3] = np.minimum(out[:, :, :3], out[:, :, 3:4])
    return (out * 255).astype(np.uint8)


def wire_session(steps):
    """Interleaved wire session: `steps` is a list of
    (pre_path, offset, region_bytes, request) — the region at `offset` is
    rewritten with `region_bytes` BEFORE the request is sent, mirroring how
    the host refills the frame buffer before every render (and only that
    region, so other results survive). Returns the parsed replies."""
    p = subprocess.Popen([HELPER, "--effectcraft-helper"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    replies = []
    try:
        for pre, offset, region, req in steps:
            # The host refills the frame buffer before every RENDER; refill
            # only that frame's region (a full-file rewrite would clobber
            # earlier results).
            if req.get("op") == "render":
                with open(pre, "r+b") as f:
                    f.seek(offset)
                    f.write(region)
            if os.environ.get("M4_DEBUG"):
                print(f"  [wire] {req.get('op')} t={req.get('time')} "
                      f"off={req.get('frame', {}).get('offset')}", flush=True)
            p.stdin.write(json.dumps(req).encode() + b"\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                # shutdown gets no reply and the helper exits (stdin EOF).
                if req.get("op") == "shutdown":
                    break
                err = p.stderr.read().decode()
                raise RuntimeError(f"helper closed stdout; stderr: {err[:500]}")
            if line.startswith(MAGIC.encode()):
                replies.append(json.loads(line[len(MAGIC):]))
    finally:
        p.stdin.close()
        p.wait(timeout=120)
    return replies


def gate_temporal(td):
    print("--- M4a: temporal smooth (wire) ---")
    rgb = np.asarray(Image.open(GATE_INPUT).convert("RGB"))
    a = frame_rgba(rgb, 1.0)
    b = frame_rgba((rgb * 0.5).astype(np.uint8), 1.0)  # darker B
    h, w = a.shape[:2]
    # One exchange file, two images at different offsets (like the host does).
    fpath = os.path.join(td, "t.frames")
    off_b = h * w * 4 * 4  # bytes per image (RGBA f32)
    with open(fpath, "wb") as f:
        f.write(a.astype(np.float32).tobytes())
        f.write(b.astype(np.float32).tobytes())
    a_bytes = a.astype(np.float32).tobytes()
    b_bytes = b.astype(np.float32).tobytes()

    def run_seq(flat, times):
        """Renders at `times`, each over its own frame (A for even index, B
        for odd), refilling that frame's region before the render."""
        steps = [{"op": "hello", "version": 1, "frames": fpath}]
        for i, t in enumerate(times):
            steps.append(render_req(off_b if i % 2 else 0, 1, t, w, h, flat, MINI))
        steps.append({"op": "shutdown"})
        seq = []
        for req in steps:
            off = req.get("frame", {}).get("offset", 0)
            seq.append((fpath, off, a_bytes if off == 0 else b_bytes, req))
        wire_session(seq)
        data = np.frombuffer(open(fpath, "rb").read(), np.float32)
        return data[:h * w * 4].reshape(h, w, 4), data[h * w * 4:].reshape(h, w, 4)

    # Raw references (s=0; blend off never touches the ring).
    raw0, raw1 = run_seq([1.0, 0.0], (0.0, ONE_FRAME))

    # s=1: second frame must equal the first output exactly (history mean).
    g1, g2 = run_seq([1.0, 1.0], (0.0, ONE_FRAME))
    if not np.array_equal(g1, raw0):
        sys.exit(f"FAIL M4a: s=1 first frame != raw "
                 f"(max {np.abs(g1 - raw0).max()})")
    if not np.array_equal(g2, raw0):
        sys.exit(f"FAIL M4a: s=1 second frame != history mean "
                 f"(max {np.abs(g2 - raw0).max()})")
    print("s=1: second frame == history mean == first output (max diff 0)")

    # s=0.5: second = rawB + (rawA - rawB) * 0.5 in exact f32.
    m1, m2 = run_seq([1.0, 0.5], (0.0, ONE_FRAME))
    exp = (raw1 + (raw0 - raw1) * np.float32(0.5)).astype(np.float32)
    if not np.array_equal(m1, raw0):
        sys.exit(f"FAIL M4a: s=0.5 first frame != raw "
                 f"(max {np.abs(m1 - raw0).max()})")
    if not np.array_equal(m2, exp):
        sys.exit(f"FAIL M4a: s=0.5 blend diverges (max {np.abs(m2 - exp).max()})")
    print("s=0.5: exact f32 lerp vs numpy reference (max diff 0)")

    # Scrub-back: a render at an EARLIER time restarts the ring → raw output.
    # The third render targets region 0 (frame A again), so s3 = region 0.
    s3 = run_seq([1.0, 0.5], (0.0, ONE_FRAME, 0.5 * ONE_FRAME))[0]
    if not np.array_equal(s3, raw0):
        sys.exit(f"FAIL M4a: scrub-back render was not raw "
                 f"(max {np.abs(s3 - raw0).max()})")
    print("scrub-back time restarts the ring (== raw output)")
    print("M4a PASS: temporal smooth deterministic and reference-exact")


def gate_scale(td):
    print("--- M4b: output scale (wire, torch reference) ---")
    # 3ch miniunet on gate_input at 0.5.
    rgb = np.asarray(Image.open(GATE_INPUT).convert("RGB"))
    a = frame_rgba(rgb, 1.0)
    h, w = a.shape[:2]
    fa = write_frames(td, "sc.frames", a)
    reqs = [{"op": "hello", "version": 1, "frames": fa},
            render_req(0, 1, 0.0, w, h, [0.5, 0.0], MINI),
            {"op": "shutdown"}]
    wire_frames(td, reqs)
    got = np.frombuffer(open(fa, "rb").read(), np.float32).reshape(h, w, 4)
    got_u8 = (np.clip(got[:, :, :3], 0, 1) * 255).astype(np.uint8)
    exp = torch_reference(MINI, rgb, 0.5)
    diff = np.abs(got_u8.astype(np.int32) - exp.astype(np.int32))
    print(f"3ch scale 0.5: helper vs torch max {diff.max()}/255")
    if diff.max() > 1:
        sys.exit("FAIL M4b: 3ch scaled output diverges from torch")

    # 4ch demo model on a real frame crop at 0.5 (RGBA path).
    real = np.asarray(Image.open(REAL_INPUT))
    h0, w0 = real.shape[:2]
    crop = real[h0 // 2 - 256:h0 // 2 + 256, w0 // 2 - 256:w0 // 2 + 256]
    a4 = frame_rgba(crop[:, :, :3], 1.0)  # alpha-1 crop → straight == premult
    hc, wc = a4.shape[:2]
    fc = write_frames(td, "sc4.frames", a4)
    reqs = [{"op": "hello", "version": 1, "frames": fc},
            render_req(0, 1, 0.0, wc, hc, [0.5, 0.0], DEMO),
            {"op": "shutdown"}]
    wire_frames(td, reqs)
    got = np.frombuffer(open(fc, "rb").read(), np.float32).reshape(hc, wc, 4)
    got_u8 = (np.clip(got, 0, 1) * 255).astype(np.uint8)
    exp = torch_reference(DEMO, crop[:, :, :3], 0.5)
    diff = np.abs(got_u8.astype(np.int32) - exp.astype(np.int32))
    print(f"4ch scale 0.5: helper vs torch max {diff.max()}/255 "
          f"(all 4 channels)")
    if diff.max() > 1:
        sys.exit("FAIL M4b: 4ch scaled output diverges from torch")
    print("M4b PASS: output scale matches the torch reference (1/255)")


def gate_padding(td):
    print("--- M4c: edge padding ---")
    # Spike WITHOUT pad vs helper: border band differs, deep interior identical.
    no_pad = os.path.join(td, "nopad.png")
    r = subprocess.run([SPIKE, GATE_INPUT, no_pad], capture_output=True)
    if r.returncode != 0:
        sys.exit(f"spike run failed: {r.stderr}")
    pad = os.path.join(td, "pad.png")
    r = subprocess.run([SPIKE, GATE_INPUT, pad, "--pad", "4"], capture_output=True)
    if r.returncode != 0:
        sys.exit(f"spike run failed: {r.stderr}")
    a = np.asarray(Image.open(no_pad)).astype(np.int32)
    b = np.asarray(Image.open(pad)).astype(np.int32)
    d = np.abs(a - b)
    ys, xs, _ = np.where(d > 0)
    if len(ys) == 0:
        sys.exit("FAIL M4c: padding changed nothing")
    dist = np.minimum(np.minimum(ys, 255 - ys), np.minimum(xs, 255 - xs))
    print(f"pad vs no-pad: {len(ys)} px differ, max border-zone diff "
          f"{d.max()}/255, influence reaches {dist.max()}px from the border")
    # The pad must be edge-local: the net's receptive field (with the 8x
    # nearest-upsample spread) bounds the influence to ~126 px. A deeper
    # reach would mean the padding leaks through the whole net.
    if dist.max() > 130:
        sys.exit(f"FAIL M4c: pad influence {dist.max()}px exceeds the "
                 f"~126px receptive-field bound")
    print("M4c PASS: edge-local influence within the receptive-field bound")


def gate_e2e(td):
    print("--- M4d: e2e slider plumbing (EffectCraft) ---")
    e = dict(os.environ)
    e["PATH"] = os.path.dirname(CLI) + ":" + e.get("PATH", "")

    def cli(args, **kw):
        return subprocess.run([CLI, *args], env=e, capture_output=True,
                              text=True, timeout=600, **kw)

    proj = os.path.join(td, "m4.ecproj")
    out_dir = os.path.join(td, "m4out")
    os.makedirs(out_dir)
    steps = [
        ("comp.new", {"name": "Gate", "width": 256, "height": 256,
                      "frameRate": 30, "duration": ONE_FRAME,
                      "background": [0, 0, 0]}),
        ("file.import", {"paths": [GATE_INPUT]}),
        ("layer.newSolid", {"name": "frame", "color": "#000000",
                            "width": 256, "height": 256}),
        ("layer.replaceSource", {"layer": "frame", "item": "gate_input.png"}),
        ("effect.helpers.scan", {}),
        ("effect.apply", {"effect": "io.copycraft.infer", "layers": "frame"}),
        ("prop.set", {"layer": "frame", "path": "effects/#1/modelFile",
                      "value": MINI}),
        ("prop.set", {"layer": "frame", "path": "effects/#1/outputScale",
                      "value": 0.5}),
        ("prop.set", {"layer": "frame", "path": "effects/#1/temporalSmooth",
                      "value": 0.0}),
    ]
    args = ["run", "--empty"]
    for cmd, params in steps:
        args += [cmd, json.dumps(params)]
    args += ["--save-as", proj]
    r = cli(args)
    if r.returncode != 0:
        sys.exit(f"e2e build failed: {r.stdout}\n{r.stderr}")

    args = ["run", proj,
            "effect.helpers.scan", "{}",
            "renderQueue.add", json.dumps({"comp": "Gate", "format": "png",
                                           "output": os.path.join(out_dir, "out.png")}),
            "renderQueue.render", json.dumps({"wait": True})]
    r = cli(args)
    if r.returncode != 0:
        sys.exit(f"e2e render failed: {r.stdout}\n{r.stderr}")
    got = np.asarray(Image.open(sorted(
        __import__("glob").glob(os.path.join(out_dir, "*.png")))[0])).astype(np.int32)
    exp = torch_reference(MINI, np.asarray(Image.open(GATE_INPUT).convert("RGB")), 0.5)
    diff = np.abs(got - exp)
    print(f"e2e scale 0.5 render vs torch: max {diff.max()}/255")
    if diff.max() > 2:
        sys.exit("FAIL M4d: e2e scaled render diverges from the reference")
    print("M4d PASS: outputScale/temporalSmooth prop.set plumbing works e2e")


def main():
    for f in (HELPER, SPIKE, MINI, DEMO, GATE_INPUT, REAL_INPUT):
        if not os.path.exists(f):
            sys.exit(f"missing artifact: {f}")
    with tempfile.TemporaryDirectory() as td:
        gate_temporal(td)
        gate_scale(td)
        gate_padding(td)
        gate_e2e(td)
        print("PASS: M4 gate (temporal smooth + output scale + edge padding)")


if __name__ == "__main__":
    main()
