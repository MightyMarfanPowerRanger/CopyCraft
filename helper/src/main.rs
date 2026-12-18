//! CopyCraft helper.
//!
//! Speaks EffectCraft external-helper protocol v1. The CopyCraft effect is a
//! passthrough until its Model File parameter names a model; from then on,
//! `render()` runs the candle MiniUNet forward on every frame (M2).
//!
//! M4: Output Scale (flat[0]) runs the net at a reduced resolution and
//! nearest-upsamples; Temporal Smooth (flat[1]) blends each output with the
//! instance's recent outputs (a small per-instance ring buffer). The net's
//! input is replicate-padded by PAD px per side so conv borders see edge
//! pixels instead of zeros (M4 edge padding).
//!
//! Logging: `eprintln!` only — stdout carries protocol replies and nothing else.

mod model;
mod protocol;

use std::collections::HashMap;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use protocol::{
    PluginManifest, PluginParam, PluginParamKind, RemoteEffect, RenderRequest, Reply, Request,
    MAGIC, PIXEL_BYTES, PROTOCOL_VERSION,
};

/// The helper's display name.
const NAME: &str = "CopyCraft";
/// Reverse-domain effect id (registered like a built-in plug-in effect).
const EFFECT_ID: &str = "io.copycraft.infer";
/// Replicate padding on each side of the net's input (M4 edge padding).
///
/// 4 is the smallest pad that keeps the net's spatial-dimension contract
/// intact: the MiniUNet pools 3×, so every dimension must stay ≡ 0 mod 8, and
/// `H + 2·PAD ≡ H (mod 8)` holds only when PAD is a multiple of 4. Zero-padded
/// conv borders at the frame edge otherwise see black, which the matte model
/// turns into dark edge artifacts; replicate padding feeds real edge pixels.
const PAD: usize = 4;
/// Outputs kept per instance for the temporal blend.
const RING: usize = 8;

fn main() {
    if let Err(e) = run() {
        eprintln!("copycraft helper: {e}");
        std::process::exit(1);
    }
}

/// Per-instance temporal-smooth history: recent final outputs, oldest first,
/// each `(layer time, premultiplied RGBA f32 frame)`.
struct TemporalState {
    ring: VecDeque<(f64, Vec<u8>)>,
}

fn run() -> Result<(), String> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut input = BufReader::new(stdin.lock());
    let mut output = stdout.lock();
    let mut exchange: Option<File> = None;
    let mut model_cache: Option<(PathBuf, model::MiniUNet)> = None;
    let mut temporal: HashMap<u64, TemporalState> = HashMap::new();

    loop {
        let mut line = Vec::new();
        let n = input
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            // EffectCraft closed the pipe — exit.
            return Ok(());
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(text) {
            Ok(r) => r,
            Err(e) => {
                send(&mut output, &Reply::Error { message: format!("bad request: {e}") })?;
                continue;
            }
        };
        match req {
            Request::Hello { version, frames } => {
                if version != PROTOCOL_VERSION {
                    send(&mut output, &Reply::Error { message: format!("this helper speaks protocol {PROTOCOL_VERSION}, not {version}") })?;
                    continue;
                }
                match open_exchange(&frames) {
                    Ok(f) => exchange = Some(f),
                    Err(e) => {
                        send(&mut output, &Reply::Error { message: format!("can't open the frame exchange file: {e}") })?;
                        continue;
                    }
                }
                send(
                    &mut output,
                    &Reply::Hello {
                        version: PROTOCOL_VERSION,
                        name: NAME.into(),
                        helper_version: env!("CARGO_PKG_VERSION").into(),
                        loads: vec![],
                    },
                )?;
            }
            Request::Describe => {
                let effects = vec![RemoteEffect { manifest: infer_manifest(), padding: false }];
                send(&mut output, &Reply::Effects { effects, errors: vec![] })?;
            }
            Request::Load { path } => {
                send(&mut output, &Reply::Error { message: format!("this helper does not load files (`{path}`)") })?;
            }
            Request::Padding { .. } => {
                // No host padding: the helper replicate-pads its input tensor
                // internally (M4 edge padding), which is equivalent for a
                // fully-convolutional net and keeps the wire path identical to
                // the EffectCraft path.
                send(&mut output, &Reply::Padding { pixels: 0 })?;
            }
            Request::Render(r) => match render(&mut exchange, &mut model_cache, &mut temporal, &r) {
                Ok(()) => send(&mut output, &Reply::Done)?,
                Err(message) => send(&mut output, &Reply::Error { message })?,
            },
            Request::Destroy { instance } => {
                temporal.remove(&instance);
            }
            Request::Ping => send(&mut output, &Reply::Pong)?,
            Request::Shutdown => return Ok(()),
            Request::Image { .. } | Request::Params { .. } => {
                send(&mut output, &Reply::Error { message: "no callback is waiting for an answer".into() })?;
            }
        }
    }
}

fn send(out: &mut impl Write, r: &Reply) -> Result<(), String> {
    let line = format!("{MAGIC}{}\n", serde_json::to_string(r).map_err(|e| e.to_string())?);
    out.write_all(line.as_bytes()).and_then(|_| out.flush()).map_err(|e| e.to_string())
}

fn open_exchange(path: &str) -> Result<File, String> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(Path::new(path))
        .map_err(|e| format!("{path}: {e}"))
}

/// The one effect CopyCraft offers, declared with its final v1 parameters
/// so the property surface is stable while the implementation grows in.
fn infer_manifest() -> PluginManifest {
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: NAME.into(),
        category: "Utility".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        author: "CopyCraft".into(),
        description: "Shot-specific neural effect, CopyCat-style: fix a few frames by hand, train a small net on those fixes, apply it to the whole shot.".into(),
        params: vec![
            PluginParam {
                id: "modelFile".into(),
                name: "Model File".into(),
                group: String::new(),
                kind: PluginParamKind::Text { default: String::new() },
            },
            PluginParam {
                id: "outputScale".into(),
                name: "Output Scale".into(),
                group: String::new(),
                kind: PluginParamKind::Slider {
                    default: 1.0,
                    min: 0.25,
                    max: 1.0,
                    slider_min: Some(0.25),
                    slider_max: Some(1.0),
                    decimals: 2,
                    integer: false,
                },
            },
            PluginParam {
                id: "temporalSmooth".into(),
                name: "Temporal Smooth".into(),
                group: String::new(),
                kind: PluginParamKind::Slider {
                    default: 0.0,
                    min: 0.0,
                    max: 1.0,
                    slider_min: None,
                    slider_max: None,
                    decimals: 2,
                    integer: false,
                },
            },
        ],
    }
}

/// Read the frame from the exchange file, transform it in place, write it back.
///
/// Empty Model File → faithful passthrough. Otherwise the frame's premultiplied
/// RGBA is unpremultiplied, the MiniUNet runs on straight RGB (replicate-padded
/// by [`PAD`] per side), and the result is repremultiplied (3ch models keep the
/// incoming alpha; 4ch matte models take alpha from the network).
///
/// `flat[0]` = Output Scale: below 1, the net runs at a reduced resolution and
/// the output is nearest-upsampled. `flat[1]` = Temporal Smooth: blends the
/// output toward the instance's recent outputs.
fn render(
    exchange: &mut Option<File>,
    model_cache: &mut Option<(PathBuf, model::MiniUNet)>,
    temporal: &mut HashMap<u64, TemporalState>,
    r: &RenderRequest,
) -> Result<(), String> {
    let file = exchange.as_mut().ok_or("no frame exchange file (hello first)")?;
    let pixels = r.frame.pixels().ok_or_else(|| {
        format!("image {}×{} is too large", r.frame.width, r.frame.height)
    })?;
    let bytes = (pixels as u64)
        .checked_mul(PIXEL_BYTES)
        .ok_or("image byte size overflow")?;
    let mut buf = vec![0u8; bytes as usize];
    file.seek(SeekFrom::Start(r.frame.offset)).map_err(frames_err)?;
    file.read_exact(&mut buf).map_err(frames_err)?;

    // Model File is the first text param (manifest order: modelFile, then the
    // two sliders). flat[0] = Output Scale, flat[1] = Temporal Smooth (M4).
    let model_path = r.texts.first().map(String::as_str).unwrap_or("").trim();
    if !model_path.is_empty() {
        let scale = r.flat.first().copied().unwrap_or(1.0).clamp(0.25, 1.0);
        let smooth = r.flat.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let cached = model_cache
            .as_ref()
            .map(|(p, _)| p.as_path())
            .map(|p| p == Path::new(model_path))
            .unwrap_or(false);
        if !cached {
            let net = model::MiniUNet::load(Path::new(model_path))?;
            eprintln!("copycraft: loaded model {model_path}");
            *model_cache = Some((PathBuf::from(model_path), net));
        }
        let net = model_cache
            .as_ref()
            .ok_or("internal error: model cache empty after load")?;
        infer(&net.1, &mut buf, r.frame.width as usize, r.frame.height as usize, scale)?;
        if smooth > 0.0 {
            blend(&mut buf, r.frame.width as usize, r.frame.height as usize, smooth, temporal, r)?;
        }
    }

    file.seek(SeekFrom::Start(r.frame.offset)).map_err(frames_err)?;
    file.write_all(&buf).map_err(frames_err)?;

    // Debug trace (opt-in): when the host sets a helper state dir, record each
    // render so integration tests can prove the helper actually ran (a
    // passthrough gate would otherwise pass vacuously).
    if let Ok(dir) = std::env::var("EFFECTCRAFT_HELPER_STATE_DIR") {
        let log_path = Path::new(&dir).join("render-log.jsonl");
        if std::fs::create_dir_all(&dir).is_ok() {
            if let Ok(mut log) = OpenOptions::new().create(true).append(true).open(&log_path) {
                let line = serde_json::json!({
                    "op": "render",
                    "effect": r.effect,
                    "instance": r.instance,
                    "time": r.time,
                    "width": r.frame.width,
                    "height": r.frame.height,
                    "model": model_path,
                });
                let _ = writeln!(log, "{line}");
            }
        }
    }
    Ok(())
}

/// Blend `buf` toward the instance's recent outputs (M4 temporal smooth).
///
/// Deterministic for forward playback: history is a ring of the last [`RING`]
/// final outputs at strictly earlier times. A render at a time at or before
/// the newest history entry restarts the ring (scrubbing back re-renders from
/// a fresh state). `final = new·(1 − s) + mean(history)·s`; the blend is a
/// convex combination of premultiplied RGBA, so the premultiplied invariant
/// (rgb ≤ alpha) is preserved.
fn blend(
    buf: &mut [u8],
    w: usize,
    h: usize,
    s: f64,
    temporal: &mut HashMap<u64, TemporalState>,
    r: &RenderRequest,
) -> Result<(), String> {
    let s = s as f32;
    let state = temporal.entry(r.instance).or_insert_with(|| TemporalState { ring: VecDeque::new() });
    let bytes_per = w * h * PIXEL_BYTES as usize;
    // Drop history at or after this time (scrub-back) and any wrong-size frame.
    while let Some(back) = state.ring.back() {
        if back.0 >= r.time || back.1.len() != bytes_per {
            state.ring.pop_back();
        } else {
            break;
        }
    }
    if !state.ring.is_empty() {
        let n = state.ring.len() as f32;
        let mut mean = vec![0f32; w * h * 4];
        for (_, frame) in state.ring.iter() {
            for (acc, chunk) in mean.chunks_exact_mut(4).zip(frame.chunks_exact(PIXEL_BYTES as usize)) {
                for (i, a) in acc.iter_mut().enumerate() {
                    *a += f32::from_ne_bytes(
                        chunk[i * 4..i * 4 + 4].try_into().map_err(|_| "bad history pixel buffer")?,
                    );
                }
            }
        }
        for (chunk, acc) in buf.chunks_exact_mut(PIXEL_BYTES as usize).zip(mean.chunks_exact(4)) {
            for (i, m) in acc.iter().enumerate() {
                let new = f32::from_ne_bytes(
                    chunk[i * 4..i * 4 + 4].try_into().map_err(|_| "bad pixel buffer")?,
                );
                let b = m / n;
                // s == 1 takes the history mean exactly (a + (b-a)·1 can
                // round 1 ulp away from b in f32).
                let v = if s >= 1.0 { b } else { new + (b - new) * s };
                chunk[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
    }
    state.ring.push_back((r.time, buf.to_vec()));
    while state.ring.len() > RING {
        state.ring.pop_front();
    }
    Ok(())
}

/// Run the model on a premultiplied RGBA f32 buffer (native byte order, row 0
/// on top), in place.
///
/// 4-channel (matte) models write premultiplied RGBA straight from the
/// network — alpha included. 3-channel (legacy) models only change color:
/// alpha is passed through unchanged.
///
/// `scale` < 1 (M4 Output Scale): the straight RGB is nearest-downsampled to
/// floor(dim · scale) — rounded down to a multiple of 8, which the net's
/// 3-pool structure requires — the net runs there, and the result is
/// nearest-upsampled back. The input is replicate-padded by [`PAD`] per side
/// in every path (M4 edge padding).
fn infer(net: &model::MiniUNet, buf: &mut [u8], w: usize, h: usize, scale: f64) -> Result<(), String> {
    use candle_core::Tensor;

    // Unpremultiply → straight RGB in [0,1], HWC layout.
    let mut data = Vec::with_capacity(w * h * 3);
    for chunk in buf.chunks_exact(PIXEL_BYTES as usize) {
        let f = |i: usize| -> Result<f32, String> {
            let b: [u8; 4] = chunk[i * 4..i * 4 + 4]
                .try_into()
                .map_err(|_| "bad pixel buffer".to_string())?;
            Ok(f32::from_ne_bytes(b))
        };
        let (r, g, b, a) = (f(0)?, f(1)?, f(2)?, f(3)?);
        let inv = if a > 0.0 { 1.0 / a } else { 0.0 };
        data.push((r * inv).clamp(0.0, 1.0));
        data.push((g * inv).clamp(0.0, 1.0));
        data.push((b * inv).clamp(0.0, 1.0));
    }

    let device = candle_core::Device::Cpu;
    // Dims the net actually runs at (a multiple of 8 on each side).
    let (nw, nh) = if scale < 1.0 {
        let s = scale as f64;
        let sw = ((w as f64 * s) as usize / 8 * 8).max(8);
        let sh = ((h as f64 * s) as usize / 8 * 8).max(8);
        (sw.min(w), sh.min(h))
    } else {
        (w, h)
    };

    // Nearest sample straight RGB onto the net's grid.
    let mut small = Vec::with_capacity(nw * nh * 3);
    for y in 0..nh {
        let sy = (y * h / nh).min(h - 1);
        for x in 0..nw {
            let sx = (x * w / nw).min(w - 1);
            for c in 0..3 {
                small.push(data[(sy * w + sx) * 3 + c]);
            }
        }
    }

    let x = Tensor::from_vec(small, (1, nh, nw, 3), &device)
        .and_then(|t| t.permute((0, 3, 1, 2)))
        .map_err(|e| e.to_string())?;
    let c = net.out_channels();
    let px = run_net(net, &x, nh, nw)?; // (nh, nw, C), replicate-padded forward

    // Nearest-upsample the net's output back to the frame grid (identity at
    // scale 1) and write the result back.
    for (i, chunk) in buf.chunks_exact_mut(PIXEL_BYTES as usize).enumerate() {
        let y = i / w;
        let x = i % w;
        let oy = if nh == h { y } else { (y * nh / h).min(nh - 1) };
        let ox = if nw == w { x } else { (x * nw / w).min(nw - 1) };
        let p = (oy * nw + ox) * c;
        if c == 4 {
            // Matte model: premultiplied RGBA straight from the network. Enforce
            // the premultiplied invariant (rgb <= alpha) so downstream
            // unpremultiply (straight-alpha export) never has to clamp.
            let a = px[p + 3];
            chunk[0..4].copy_from_slice(&px[p].min(a).to_ne_bytes());
            chunk[4..8].copy_from_slice(&px[p + 1].min(a).to_ne_bytes());
            chunk[8..12].copy_from_slice(&px[p + 2].min(a).to_ne_bytes());
            chunk[12..16].copy_from_slice(&a.to_ne_bytes());
        } else {
            // Legacy color-only model: repremultiply; alpha stays as it was.
            let a = f32::from_ne_bytes(chunk[12..16].try_into().map_err(|_| "bad pixel buffer")?);
            chunk[0..4].copy_from_slice(&(px[p] * a).to_ne_bytes());
            chunk[4..8].copy_from_slice(&(px[p + 1] * a).to_ne_bytes());
            chunk[8..12].copy_from_slice(&(px[p + 2] * a).to_ne_bytes());
        }
    }
    Ok(())
}

/// The net forward on `x` (NCHW straight RGB), replicate-padded by [`PAD`] per
/// side; returns the interior output as a flat `(h, w, c)` f32 vector.
fn run_net(net: &model::MiniUNet, x: &candle_core::Tensor, h: usize, w: usize) -> Result<Vec<f32>, String> {
    use candle_core::Tensor;
    let xp = replicate_pad(x, PAD).map_err(|e| e.to_string())?;
    let out = net
        .forward(&xp)?
        .clamp(0.0, 1.0)
        .and_then(|t| t.squeeze(0))
        .and_then(|t| t.permute((1, 2, 0))) // (h+2·PAD, w+2·PAD, c)
        .and_then(|t| t.narrow(0, PAD, h))
        .and_then(|t| t.narrow(1, PAD, w))
        .map_err(|e| e.to_string())?;
    out.flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())
}

/// Replicate-pad an NCHW tensor by `n` px per side (torch `mode="replicate"`).
fn replicate_pad(x: &candle_core::Tensor, n: usize) -> candle_core::Result<candle_core::Tensor> {
    use candle_core::Tensor;
    let (h, w) = (x.dim(2)?, x.dim(3)?);
    if n == 0 || h == 0 || w == 0 {
        return Ok(x.clone());
    }
    let top = x.narrow(2, 0, 1)?;
    let bottom = x.narrow(2, h - 1, 1)?;
    let mut v = Vec::with_capacity(2 * n + 1);
    for _ in 0..n {
        v.push(top.clone());
    }
    v.push(x.clone());
    for _ in 0..n {
        v.push(bottom.clone());
    }
    let v = Tensor::cat(&v, 2)?;
    let left = v.narrow(3, 0, 1)?;
    let right = v.narrow(3, w - 1, 1)?;
    let mut hz = Vec::with_capacity(2 * n + 1);
    for _ in 0..n {
        hz.push(left.clone());
    }
    hz.push(v.clone());
    for _ in 0..n {
        hz.push(right.clone());
    }
    Tensor::cat(&hz, 3)
}

fn frames_err(e: std::io::Error) -> String {
    format!("frame exchange: {e}")
}
