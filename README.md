# CopyCraft

CopyCraft is a clean-up effect for [EffectCraft](https://github.com/storytold/effectcraft): fix a few frames of a shot by hand, train a tiny model on your own fixes, and let the effect apply the same clean-up to every frame of the shot.

**Status**
- **Right now.** v0.2.0, released and verified. Grab it from Releases and it works.
- **Works on.** macOS (Apple Silicon) and Windows, EffectCraft 0.26 or newer.
- **Still early.** EffectCraft itself is alpha software. CopyCraft is tested on real shots, but it is a young tool.

## What it does

- **Fix a few frames, skip the rest.** Clean up 6–12 frames of a shot by hand in EffectCraft — roto, paint, edge work, whatever the shot needs.
- **Train a small model on your fixes.** The model is tiny on purpose: it learns what YOU did, on YOUR shot, and nothing else.
- **Run it on the whole shot.** The CopyCraft effect runs the model on every frame, so the clean-up carries through all the frames you never touched.

This is the CopyCat idea: the model is not generally smart. It is trained to repeat your fix on your shot. That narrowness is the whole point — and why it can train in minutes instead of hours.

## The demo

A green-screen presenter clip, keyed by hand on 12 frames, then applied to the
rest by a CopyCraft model. Left to right: an untouched frame, the model's
output over a checkerboard, the artist's fix it learned from.

![demo before/after](training/demo/before-after.png)

The training pairs and the trained model for this demo are in the repo:
`training/demo/` and `models/greenscreen_demo.safetensors`. Point the effect's
Model File at the model and run it on any green-screen footage to see what it
does — or follow the training steps below to make your own.

## Download

First time on GitHub? The **Releases** link lives on the right-hand side of this page. It lists finished, ready-to-download versions of the program — that is all you need.

- **Open Releases.** https://github.com/MightyMarfanPowerRanger/CopyCraft/releases
- **Pick the file for your machine.** Apple Silicon Mac: the file ending in `macos-arm64`. Windows: the one ending in `windows-x64.exe`.
- **Download it.** Your browser may warn that the file is from an unknown developer — normal for small tools like this.
- **Optional check.** `SHA256SUMS.txt` next to the files lists a long code per file, so you can confirm the download was not tampered with. Mac: `shasum -a 256 <file>` in Terminal. Windows: `certutil -hashfile <file> SHA256`.

## Install

The install is one file. No installer, no admin rights, nothing else to install.

- **Rename the file** to `effectcraft-helper-copycraft` — keep the `.exe` on Windows.
- **macOS.** Put it in `~/Library/Application Support/EffectCraft/helpers/`
- **Windows.** Put it in the helpers folder that EffectCraft reports when it scans for effects.
- **Done.** That folder is where EffectCraft looks for add-on programs like this one.

## Use it in EffectCraft

- **Find the effect.** Open EffectCraft and run a scan for effects (restart the app, or use the scan in Effects & Presets). CopyCraft appears under **Effects & Presets → Utility**.
- **Add it to a layer.** Drop it on the layer you want cleaned up, like any other effect.
- **Point it at a model.** In the effect controls, set **Model File** to a trained model file (a `.safetensors` — just a file of trained weights).
- **No model yet?** The effect is a pass-through until Model File names one, so an empty setting changes nothing.

The three controls, in plain words:

- **Model File.** Which trained model to run.
- **Output Scale.** Runs the model smaller for speed; fidelity drops with it. The escape hatch for long shots.
- **Temporal Smooth.** Blends each frame toward the ones around it, to stop edges shimmering frame to frame.

## Train a model for your shot (the advanced part)

You do not need this section to use the effect — only to make your own models.

- **What you need.** Two folders of PNG frames with matching names: the originals, and your hand-fixed versions. Six to twelve pairs, spread across the shot, worst areas included.
- **What runs it.** Python on any machine. A PC with a good graphics card trains in minutes; a Mac works too, just slower.

```
python training/copycraft_build.py --input originals --target fixes --out data --contact
python training/copycraft_train.py --data data --out run --steps 10000 --crop 256
```

Then set the effect's Model File to `run/model.safetensors`. Step-by-step detail lives in [training/README.md](training/README.md).

## What is and is not here yet

- **Works today.** Matte and roto clean-up on a real shot, color-only and matte models, all three controls, Mac and Windows builds.
- **Not yet.** EffectCraft's Plug-in Library currently ships only sandboxed web modules, so this helper is not listed there yet. When the Library supports native helpers, CopyCraft is ready to be listed.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.

## For developers

- **Gates prove it.** Four test scripts check the helper against independent references — protocol, parity, end-to-end render, and the M4 features. All pass on v0.2.0.
- **Deeper docs.** [helper/README.md](helper/README.md) covers the internals and the wire protocol; [training/README.md](training/README.md) covers the training side.
