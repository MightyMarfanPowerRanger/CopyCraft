#!/usr/bin/env python3
"""Standalone smoke test for the CopyCraft helper: drives the binary over
stdin/stdout exactly as EffectCraft's helper-host would (protocol v1),
verifying hello/describe/ping/shutdown and the passthrough render round-trip."""
import json
import os
import struct
import subprocess
import sys
import tempfile

HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "target", "release", "effectcraft-helper-copycraft")
MAGIC = "@ec-helper "

def req(d):
    return json.dumps(d).encode() + b"\n"

def main():
    fails = []

    with tempfile.TemporaryDirectory() as td:
        frames = os.path.join(td, "exchange.frames")
        # 4x2 premultiplied RGBA f32 = 128 bytes of known data.
        original = bytes(range(128))
        with open(frames, "wb") as f:
            f.write(original)

        p = subprocess.Popen([HELPER, "--effectcraft-helper"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        script = [
            {"op": "hello", "version": 1, "frames": frames},
            {"op": "describe"},
            {"op": "render", "effect": "io.copycraft.infer", "instance": 1,
             "time": 0.0, "frame": {"offset": 0, "width": 4, "height": 2},
             "layer_size": [1920.0, 1080.0], "flat": [], "texts": [],
             "frame_rate": 30.0},
            {"op": "ping"},
            {"op": "shutdown"},
        ]
        out, err = p.communicate(b"".join(req(d) for d in script), timeout=15)

        replies = []
        for line in out.decode().splitlines():
            if not line.startswith(MAGIC):
                fails.append(f"non-protocol line on stdout: {line!r}")
                continue
            try:
                replies.append(json.loads(line[len(MAGIC):]))
            except json.JSONDecodeError as e:
                fails.append(f"bad reply json: {e}")

        def check(cond, msg):
            if not cond:
                fails.append(msg)

        check(p.returncode == 0, f"helper exited {p.returncode} (stderr: {err.decode()!r})")
        check(len(replies) == 4, f"expected 4 replies (shutdown gets none), got {len(replies)}: {replies}")

        if replies:
            h = replies[0]
            check(h.get("op") == "hello", f"reply 1 not hello: {h}")
            check(h.get("version") == 1, f"hello version != 1: {h}")
            check(h.get("name") == "CopyCraft", f"hello name wrong: {h}")
            check(h.get("helper_version") == "0.1.0", f"helper_version wrong: {h}")

        if len(replies) > 1:
            d = replies[1]
            check(d.get("op") == "effects", f"reply 2 not effects: {d}")
            fx = d.get("effects", [])
            check(len(fx) == 1, f"expected 1 effect, got {fx}")
            if fx:
                m = fx[0]["manifest"]
                check(m["id"] == "io.copycraft.infer", f"effect id wrong: {m}")
                check(m["name"] == "CopyCraft", f"effect name wrong: {m}")
                check(m["category"] == "Utility", f"category wrong: {m}")
                check(m["api"] == 2, f"api wrong: {m}")
                check(fx[0]["padding"] is False, "padding should be false")
                kinds = [p["type"] for p in m["params"]]
                check(kinds == ["text", "slider", "slider"], f"params wrong: {kinds}")

        if len(replies) > 2:
            check(replies[2].get("op") == "done", f"render reply not done: {replies[2]}")
        if len(replies) > 3:
            check(replies[3].get("op") == "pong", f"ping reply not pong: {replies[3]}")

        with open(frames, "rb") as f:
            after = f.read()
        check(after == original, "frame bytes changed in passthrough")

    if fails:
        print("FAIL")
        for m in fails:
            print(" -", m)
        sys.exit(1)
    print("PASS: hello/describe/render/ping/shutdown + passthrough round-trip OK")

if __name__ == "__main__":
    main()
