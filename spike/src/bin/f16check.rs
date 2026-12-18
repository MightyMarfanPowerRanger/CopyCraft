//! f16 check for the CopyCraft MiniUNet: run the same frame through the net
//! with f32 and f16 weights (candle converts on load) and report the max abs
//! diff and both timings. Decides whether the helper may quantize its weights
//! (M4: "f16 with render-identical check").
//!
//! Usage: copycraft-f16check <input.png> <model.safetensors> <out.png>
//! The input must be a straight-RGB PNG (alpha ignored); the model's
//! out-channels (3 or 4) are read from the safetensors header. The f16 output
//! is written as RGBA PNG (4ch: premultiplied invariant enforced, like the
//! helper and the trainer's save).

use anyhow::{bail, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};

const PAD: usize = 4;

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

fn forward(x: &Tensor, vb: &VarBuilder, out_channels: usize) -> Result<Tensor> {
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
    conv2d_same(&Tensor::cat(&[u3, d1], 1)?, vb, "out", out_channels)
}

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

fn read_out_channels(path: &str) -> Result<usize> {
    let bytes = std::fs::read(path)?;
    let tensors = safetensors::tensor::SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("{path} is not a safetensors file: {e}"))?;
    let view = tensors
        .tensor("out.weight")
        .map_err(|_| anyhow::anyhow!("{path} is not a CopyCraft model (no out.weight)"))?;
    Ok(view.shape().first().copied().unwrap_or(0))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        bail!("usage: copycraft-f16check <input.png> <model.safetensors> <out.png>");
    }
    let (input_path, model_path, out_path) = (&args[1], &args[2], &args[3]);
    let c = read_out_channels(model_path)?;
    if c != 3 && c != 4 {
        bail!("{model_path}: out.weight has {c} channels (want 3 or 4)");
    }
    let device = Device::Cpu;

    // SAFETY: local, trusted artifacts (the M0 spike's trust model).
    let vb32 = unsafe { VarBuilder::from_mmaped_safetensors(&[model_path], DType::F32, &device)? };
    let vb16 = unsafe { VarBuilder::from_mmaped_safetensors(&[model_path], DType::F16, &device)? };

    let img = image::open(input_path)?.to_rgb8();
    let (h, w) = (img.height() as usize, img.width() as usize);
    let data: Vec<f32> = img
        .pixels()
        .flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    let run = |vb: &VarBuilder, dtype: DType| -> Result<(Tensor, u128)> {
        let x = Tensor::from_vec(data.clone(), (1, h, w, 3), &device)?
            .permute((0, 3, 1, 2))?
            .to_dtype(dtype)?
            .affine(1.0 / 255.0, 0.0)?;
        let xp = replicate_pad(&x, PAD)?;
        let t0 = std::time::Instant::now();
        let out = forward(&xp, vb, c)?;
        let ms = t0.elapsed().as_millis();
        let out = out.clamp(0.0, 1.0)?.squeeze(0)?.permute((1, 2, 0))?;
        let out = out.narrow(0, PAD, h)?.narrow(1, PAD, w)?.to_dtype(DType::F32)?;
        Ok((out, ms))
    };

    let (f32out, ms32) = run(&vb32, DType::F32)?;
    let (f16out, ms16) = run(&vb16, DType::F16)?;

    let v32 = f32out.flatten_all()?.to_vec1::<f32>()?;
    let v16 = f16out.flatten_all()?.to_vec1::<f32>()?;
    let diff: f32 = v32.iter().zip(v16.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("f32 forward: {ms32} ms   f16 forward: {ms16} ms");
    println!("max abs diff f32 vs f16: {diff:.6}  ({:.2}/255)", diff * 255.0);

    // Save the f16 output (RGBA, premultiplied invariant on 4ch models).
    let mut bytes: Vec<u8> = Vec::with_capacity(h * w * 4);
    for px in v16.chunks_exact(c) {
        if c == 4 {
            let a = px[3];
            bytes.push((px[0].min(a) * 255.0) as u8);
            bytes.push((px[1].min(a) * 255.0) as u8);
            bytes.push((px[2].min(a) * 255.0) as u8);
            bytes.push((a * 255.0) as u8);
        } else {
            bytes.push((px[0] * 255.0) as u8);
            bytes.push((px[1] * 255.0) as u8);
            bytes.push((px[2] * 255.0) as u8);
            bytes.push(255);
        }
    }
    image::save_buffer(out_path, &bytes, w as u32, h as u32, image::ColorType::Rgba8)?;
    println!("wrote {out_path}");
    Ok(())
}
