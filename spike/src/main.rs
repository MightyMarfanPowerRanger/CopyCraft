//! CopyCraft M0 spike: load a PyTorch-trained miniunet.safetensors with
//! candle and run the mirrored U-Net forward on one frame.
//!
//! Verified 2026-12-17: stage-by-stage parity with torch (MPS/CPU) to 1e-6.
//! NOTE: candle-core 0.9.2's CPU tiled conv2d returns SILENTLY WRONG values
//! for some shapes (e.g. 64-in @ 64x64) — pin candle-core/nn >= 0.11.
//!
//! Usage: copycraft-spike <input.png> <output.png> [--pad N]
//!   --pad N  replicate-pad the input by N px per side before the forward and
//!            crop the interior after (mirrors the helper's M4 edge padding).

use anyhow::{bail, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};

const C: usize = 3;
const H: usize = 256;
const W: usize = 256;

/// Replicate-pad an NCHW tensor by `n` px per side (torch `mode="replicate"`).
fn replicate_pad(x: &Tensor, n: usize) -> Result<Tensor> {
    if n == 0 {
        return Ok(x.clone());
    }
    let (h, w) = (x.dim(2)?, x.dim(3)?);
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
    Ok(Tensor::cat(&hz, 3)?)
}

fn conv2d_same(x: &Tensor, vb: &VarBuilder, name: &str, o: usize) -> Result<Tensor> {
    let cfg = Conv2dConfig {
        padding: 1,
        ..Default::default()
    };
    let conv = Conv2d::new(
        vb.get((o, x.dim(1)?, 3, 3), &format!("{name}.weight"))?,
        Some(vb.get((o,), &format!("{name}.bias"))?),
        cfg,
    );
    Ok(conv.forward(x)?)
}

/// Mirrors training/train.py MiniUNet.forward exactly (resolution-agnostic).
fn forward(x: &Tensor, vb: &VarBuilder) -> Result<Tensor> {
    let d1 = conv2d_same(x, vb, "enc1", 16)?.relu()?;
    let d2 = conv2d_same(&d1.max_pool2d((2, 2))?, vb, "enc2", 32)?.relu()?;
    let d3 = conv2d_same(&d2.max_pool2d((2, 2))?, vb, "enc3", 64)?.relu()?;
    let m = conv2d_same(&d3.max_pool2d((2, 2))?, vb, "mid", 64)?.relu()?;
    let (mh, mw) = (m.dim(2)?, m.dim(3)?);
    let u1 = conv2d_same(&m.upsample_nearest2d(mh * 2, mw * 2)?, vb, "up1a", 32)?.relu()?;
    let u1 = conv2d_same(&Tensor::cat(&[u1, d3], 1)?, vb, "up1b", 32)?.relu()?;
    let (u1h, u1w) = (u1.dim(2)?, u1.dim(3)?);
    let u2 = conv2d_same(&u1.upsample_nearest2d(u1h * 2, u1w * 2)?, vb, "up2a", 16)?.relu()?;
    let u2 = conv2d_same(&Tensor::cat(&[u2, d2], 1)?, vb, "up2b", 16)?.relu()?;
    let (u2h, u2w) = (u2.dim(2)?, u2.dim(3)?);
    let u3 = conv2d_same(&u2.upsample_nearest2d(u2h * 2, u2w * 2)?, vb, "up3a", 8)?.relu()?;
    conv2d_same(&Tensor::cat(&[u3, d1], 1)?, vb, "out", 3)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut pad = 0usize;
    if !(args.len() == 3 || args.len() == 5) {
        bail!("usage: copycraft-spike <input.png> <output.png> [--pad N]");
    }
    if args.len() == 5 {
        if args[3] != "--pad" {
            bail!("usage: copycraft-spike <input.png> <output.png> [--pad N]");
        }
        pad = args[4].parse().map_err(|_| anyhow::anyhow!("--pad takes a number of pixels"))?;
    }
    let device = Device::Cpu;

    // Load weights straight from the PyTorch safetensors file.
    let weights_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("training")
        .join("models")
        .join("miniunet.safetensors");
    // SAFETY: the safetensors file is a local, trusted artifact we trained.
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)?
    };
    println!("loaded weights: {}", vb.contains_tensor("out.weight"));

    // Input frame -> (1, 3, H, W) f32 in [0,1].
    let img = image::open(&args[1])?.to_rgb8();
    let (h, w) = (img.height() as usize, img.width() as usize);
    let data: Vec<f32> = img
        .pixels()
        .flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let x = Tensor::from_vec(data, (1, h, w, C), &device)?
        .permute((0, 3, 1, 2))?
        .to_dtype(DType::F32)?
        .affine(1.0 / 255.0, 0.0)?;

    let t0 = std::time::Instant::now();
    let xp = replicate_pad(&x, pad)?;
    let out = forward(&xp, &vb)?;
    let ms = t0.elapsed().as_millis();
    println!("forward: {} ms, out shape {:?}", ms, out.dims());

    let out = out.clamp(0.0, 1.0)?.squeeze(0)?.permute((1, 2, 0))?; // (H+2p,W+2p,3)
    let out = out.narrow(0, pad, h)?.narrow(1, pad, w)?; // (H,W,3) — interior
    let bytes: Vec<u8> = out
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .map(|v| (v * 255.0) as u8)
        .collect();
    image::save_buffer(&args[2], &bytes, W as u32, H as u32, image::ColorType::Rgb8)?;
    println!("wrote {}", args[2]);
    Ok(())
}
