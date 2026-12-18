//! CopyCraft MiniUNet in candle — ported from `spike/src/main.rs` (M0).
//!
//! The forward mirrors `training/train.py`'s `MiniUNet.forward` exactly and
//! is resolution-agnostic: upsample targets are computed from the tensor's
//! own spatial dims (`dim(2) * 2`), never hardcoded. Weight keys follow the
//! PyTorch module names 1:1 (enc1/enc2/enc3/mid/up*/out).

use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};

/// The trained network: holds the mmap'd safetensors and runs the forward.
pub struct MiniUNet {
    vb: VarBuilder<'static>,
    /// Output channels of `out.weight` (3 = legacy color-only model, alpha is
    /// passed through; 4 = RGBA matte model, alpha comes from the network).
    out_channels: usize,
}

impl MiniUNet {
    /// Load weights straight from the PyTorch safetensors file.
    ///
    /// # Safety
    /// The safetensors file is memory-mapped, so it must stay reachable and
    /// unmodified for the lifetime of the builder. CopyCraft only ever loads
    /// files the artist pointed the Model File parameter at — the same trust
    /// model as the M0 spike.
    pub fn load(path: &Path) -> Result<Self, String> {
        let out_channels = read_out_channels(path)?;
        let device = Device::Cpu;
        // SAFETY: see above — a local, trusted artifact.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device) }
            .map_err(|e| format!("can't load {}: {e}", path.display()))?;
        Ok(Self { vb, out_channels })
    }

    /// Output channels of the loaded model (3 or 4).
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// `x`: NCHW f32. Returns NCHW f32 (logits; clamp to [0,1] yourself).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        forward(x, &self.vb, self.out_channels).map_err(|e| e.to_string())
    }
}

/// Read the first dim of `out.weight` from the safetensors header — the
/// model's output channels, and a cheap sanity check that this is a CopyCraft
/// MiniUNet at all.
fn read_out_channels(path: &Path) -> Result<usize, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
    let tensors = safetensors::tensor::SafeTensors::deserialize(&bytes)
        .map_err(|e| format!("{} is not a safetensors file: {e}", path.display()))?;
    let view = tensors
        .tensor("out.weight")
        .map_err(|_| format!("{} is not a CopyCraft model (no out.weight)", path.display()))?;
    let c = view.shape().first().copied().unwrap_or(0);
    if c != 3 && c != 4 {
        return Err(format!("{}: out.weight has {c} channels (want 3 or 4)", path.display()));
    }
    Ok(c)
}

fn conv2d_same(x: &Tensor, vb: &VarBuilder, name: &str, o: usize) -> candle_core::Result<Tensor> {
    let cfg = Conv2dConfig {
        padding: 1,
        ..Default::default()
    };
    let conv = Conv2d::new(
        vb.get((o, x.dim(1)?, 3, 3), &format!("{name}.weight"))?,
        Some(vb.get((o,), &format!("{name}.bias"))?),
        cfg,
    );
    conv.forward(x)
}

/// Mirrors `training/train.py` `MiniUNet.forward` exactly (resolution-agnostic).
/// `out_channels`: 3 or 4, read from the loaded `out.weight`.
fn forward(x: &Tensor, vb: &VarBuilder, out_channels: usize) -> candle_core::Result<Tensor> {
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
