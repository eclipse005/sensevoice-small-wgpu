use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::pt::{self, Tensor};

pub const EMBED_DIM: usize = 560;
pub const HIDDEN: usize = 512;
pub const FFN: usize = 2048;
pub const QKV: usize = 1536;
pub const CTC_ROWS: usize = 25055;
pub const CTC_PAD: usize = 25088;
pub const N_EMBED: usize = 16;

#[derive(Clone)]
pub struct Linear {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone)]
pub struct Layer {
    pub n1_w: Vec<f32>,
    pub n1_b: Vec<f32>,
    pub qkv: Linear,
    pub fsmn: Vec<f32>,
    pub out: Linear,
    pub n2_w: Vec<f32>,
    pub n2_b: Vec<f32>,
    pub w1: Linear,
    pub w2: Linear,
    pub in_dim: usize,
}

pub struct Weights {
    pub embed: Vec<f32>,
    pub layers: Vec<Layer>,
    pub tp: Vec<Layer>,
    pub after_w: Vec<f32>,
    pub after_b: Vec<f32>,
    pub tp_w: Vec<f32>,
    pub tp_b: Vec<f32>,
    pub ctc: Linear,
}

impl Weights {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let safe = model_dir.join("model.safetensors");
        if safe.exists() && !crate::tuning::use_pt() {
            return Self::load_safetensors(&safe);
        }
        let path = model_dir.join("model.pt");
        if !path.exists() {
            bail!("{} 不存在。把官方 model.pt 放在模型目录里", path.display());
        }
        let mut st = pt::load_state_dict(&path)?;
        let embed = matrix(&mut st, "embed.weight", &[N_EMBED, EMBED_DIM])?;
        let mut layers = vec![load_layer(&mut st, "encoder.encoders0.0")?];
        let mut i = 0usize;
        loop {
            let key = format!("encoder.encoders.{i}.norm1.weight");
            if !st.contains_key(&key) {
                break;
            }
            layers.push(load_layer(&mut st, &format!("encoder.encoders.{i}"))?);
            i += 1;
        }
        let mut tp = Vec::new();
        i = 0;
        loop {
            let key = format!("encoder.tp_encoders.{i}.norm1.weight");
            if !st.contains_key(&key) {
                break;
            }
            tp.push(load_layer(&mut st, &format!("encoder.tp_encoders.{i}"))?);
            i += 1;
        }
        if layers.len() != 50 || tp.len() != 20 {
            bail!(
                "编码器层数 {} + tp {}，期望 50 + 20",
                layers.len(),
                tp.len()
            );
        }
        if layers[0].in_dim != EMBED_DIM {
            bail!("第 0 层输入维 {}，期望 {EMBED_DIM}", layers[0].in_dim);
        }
        for (i, layer) in layers.iter().enumerate().skip(1) {
            if layer.in_dim != HIDDEN {
                bail!("第 {i} 层输入维 {}，期望 {HIDDEN}", layer.in_dim);
            }
        }
        Ok(Self {
            embed,
            layers,
            tp,
            after_w: vector(&mut st, "encoder.after_norm.weight", HIDDEN)?,
            after_b: vector(&mut st, "encoder.after_norm.bias", HIDDEN)?,
            tp_w: vector(&mut st, "encoder.tp_norm.weight", HIDDEN)?,
            tp_b: vector(&mut st, "encoder.tp_norm.bias", HIDDEN)?,
            ctc: linear(
                &mut st,
                "ctc.ctc_lo.weight",
                "ctc.ctc_lo.bias",
                CTC_ROWS,
                HIDDEN,
            )?,
        })
    }
    fn load_safetensors(path: &Path) -> Result<Self> {
        let mut f = crate::safetensors::SafetensorsFile::open(path)?;
        let mut embed = Vec::new();
        f.read_f32_into("embed.weight", &mut embed)?;
        if embed.len() != N_EMBED * EMBED_DIM {
            bail!(
                "embed.weight 长度 {}，期望 {}",
                embed.len(),
                N_EMBED * EMBED_DIM
            );
        }
        let mut layers = vec![load_layer_safe(&mut f, "encoder.encoders0.0")?];
        let mut i = 0usize;
        loop {
            let prefix = format!("encoder.encoders.{i}");
            if !f.contains(&format!("{prefix}.norm1.weight")) {
                break;
            }
            layers.push(load_layer_safe(&mut f, &prefix)?);
            i += 1;
        }
        let mut tp = Vec::new();
        i = 0;
        loop {
            let prefix = format!("encoder.tp_encoders.{i}");
            if !f.contains(&format!("{prefix}.norm1.weight")) {
                break;
            }
            tp.push(load_layer_safe(&mut f, &prefix)?);
            i += 1;
        }
        if layers.len() != 50 || tp.len() != 20 {
            bail!(
                "编码器层数 {} + tp {}，期望 50 + 20",
                layers.len(),
                tp.len()
            );
        }
        if layers[0].in_dim != EMBED_DIM {
            bail!("第 0 层输入维 {}，期望 {EMBED_DIM}", layers[0].in_dim);
        }
        for (i, layer) in layers.iter().enumerate().skip(1) {
            if layer.in_dim != HIDDEN {
                bail!("第 {i} 层输入维 {}，期望 {HIDDEN}", layer.in_dim);
            }
        }
        let mut after_w = Vec::new();
        let mut after_b = Vec::new();
        let mut tp_w = Vec::new();
        let mut tp_b = Vec::new();
        let mut ctc_w = Vec::new();
        let mut ctc_b = Vec::new();
        f.read_f32_into("encoder.after_norm.weight", &mut after_w)?;
        f.read_f32_into("encoder.after_norm.bias", &mut after_b)?;
        f.read_f32_into("encoder.tp_norm.weight", &mut tp_w)?;
        f.read_f32_into("encoder.tp_norm.bias", &mut tp_b)?;
        f.read_f32_into("ctc.ctc_lo.weight", &mut ctc_w)?;
        f.read_f32_into("ctc.ctc_lo.bias", &mut ctc_b)?;
        if after_w.len() != HIDDEN
            || after_b.len() != HIDDEN
            || tp_w.len() != HIDDEN
            || tp_b.len() != HIDDEN
        {
            bail!("norm 权重长度不是 {HIDDEN}");
        }
        if ctc_w.len() != CTC_ROWS * HIDDEN || ctc_b.len() != CTC_ROWS {
            bail!("ctc 权重 shape 不符");
        }
        Ok(Self {
            embed,
            layers,
            tp,
            after_w,
            after_b,
            tp_w,
            tp_b,
            ctc: Linear {
                w: ctc_w,
                b: ctc_b,
                rows: CTC_ROWS,
                cols: HIDDEN,
            },
        })
    }
}

fn load_layer_safe(f: &mut crate::safetensors::SafetensorsFile, prefix: &str) -> Result<Layer> {
    let mut n1_w = Vec::new();
    let mut n1_b = Vec::new();
    let mut qkv_w = Vec::new();
    let mut qkv_b = Vec::new();
    let mut fsmn = Vec::new();
    let mut out_w = Vec::new();
    let mut out_b = Vec::new();
    let mut n2_w = Vec::new();
    let mut n2_b = Vec::new();
    let mut w1_w = Vec::new();
    let mut w1_b = Vec::new();
    let mut w2_w = Vec::new();
    let mut w2_b = Vec::new();
    f.read_f32_into(&format!("{prefix}.norm1.weight"), &mut n1_w)?;
    f.read_f32_into(&format!("{prefix}.norm1.bias"), &mut n1_b)?;
    f.read_f32_into(
        &format!("{prefix}.self_attn.linear_q_k_v.weight"),
        &mut qkv_w,
    )?;
    f.read_f32_into(&format!("{prefix}.self_attn.linear_q_k_v.bias"), &mut qkv_b)?;
    f.read_f32_into(&format!("{prefix}.self_attn.fsmn_block.weight"), &mut fsmn)?;
    f.read_f32_into(&format!("{prefix}.self_attn.linear_out.weight"), &mut out_w)?;
    f.read_f32_into(&format!("{prefix}.self_attn.linear_out.bias"), &mut out_b)?;
    f.read_f32_into(&format!("{prefix}.norm2.weight"), &mut n2_w)?;
    f.read_f32_into(&format!("{prefix}.norm2.bias"), &mut n2_b)?;
    f.read_f32_into(&format!("{prefix}.feed_forward.w_1.weight"), &mut w1_w)?;
    f.read_f32_into(&format!("{prefix}.feed_forward.w_1.bias"), &mut w1_b)?;
    f.read_f32_into(&format!("{prefix}.feed_forward.w_2.weight"), &mut w2_w)?;
    f.read_f32_into(&format!("{prefix}.feed_forward.w_2.bias"), &mut w2_b)?;
    if !qkv_w.len().is_multiple_of(QKV) {
        bail!("{prefix} qkv 权重长度 {} 不是 {QKV} 的倍数", qkv_w.len());
    }
    let in_dim = qkv_w.len() / QKV;
    if out_w.len() != HIDDEN * HIDDEN {
        bail!("{prefix} out 权重 shape 不符");
    }
    if w1_w.len() != FFN * HIDDEN || w2_w.len() != HIDDEN * FFN {
        bail!("{prefix} FFN 权重 shape 不符");
    }
    if fsmn.len() != HIDDEN * 11 {
        bail!("{prefix} fsmn 长度 {}，期望 {}", fsmn.len(), HIDDEN * 11);
    }
    Ok(Layer {
        n1_w,
        n1_b,
        qkv: Linear {
            w: qkv_w,
            b: qkv_b,
            rows: QKV,
            cols: in_dim,
        },
        fsmn,
        out: Linear {
            w: out_w,
            b: out_b,
            rows: HIDDEN,
            cols: HIDDEN,
        },
        n2_w,
        n2_b,
        w1: Linear {
            w: w1_w,
            b: w1_b,
            rows: FFN,
            cols: HIDDEN,
        },
        w2: Linear {
            w: w2_w,
            b: w2_b,
            rows: HIDDEN,
            cols: FFN,
        },
        in_dim,
    })
}

fn load_layer(st: &mut HashMap<String, Tensor>, prefix: &str) -> Result<Layer> {
    let qkv = linear(
        st,
        &format!("{prefix}.self_attn.linear_q_k_v.weight"),
        &format!("{prefix}.self_attn.linear_q_k_v.bias"),
        QKV,
        0,
    )?;
    let in_dim = qkv.cols;
    let n1_w = vector(st, &format!("{prefix}.norm1.weight"), in_dim)?;
    let n1_b = vector(st, &format!("{prefix}.norm1.bias"), in_dim)?;
    let fsmn_t = tensor(st, &format!("{prefix}.self_attn.fsmn_block.weight"))?;
    if fsmn_t.data.len() != HIDDEN * 11 {
        bail!(
            "{prefix} fsmn 长度 {}，期望 {}",
            fsmn_t.data.len(),
            HIDDEN * 11
        );
    }
    let out = linear(
        st,
        &format!("{prefix}.self_attn.linear_out.weight"),
        &format!("{prefix}.self_attn.linear_out.bias"),
        HIDDEN,
        HIDDEN,
    )?;
    let n2_w = vector(st, &format!("{prefix}.norm2.weight"), HIDDEN)?;
    let n2_b = vector(st, &format!("{prefix}.norm2.bias"), HIDDEN)?;
    let w1 = linear(
        st,
        &format!("{prefix}.feed_forward.w_1.weight"),
        &format!("{prefix}.feed_forward.w_1.bias"),
        FFN,
        HIDDEN,
    )?;
    let w2 = linear(
        st,
        &format!("{prefix}.feed_forward.w_2.weight"),
        &format!("{prefix}.feed_forward.w_2.bias"),
        HIDDEN,
        FFN,
    )?;
    Ok(Layer {
        n1_w,
        n1_b,
        qkv,
        fsmn: fsmn_t.data,
        out,
        n2_w,
        n2_b,
        w1,
        w2,
        in_dim,
    })
}

struct Owned {
    data: Vec<f32>,
    shape: Vec<usize>,
}

fn tensor(st: &mut HashMap<String, Tensor>, name: &str) -> Result<Owned> {
    let t = st
        .remove(name)
        .with_context(|| format!("缺少权重 {name}"))?;
    Ok(Owned {
        data: t.data,
        shape: t.shape,
    })
}

fn vector(st: &mut HashMap<String, Tensor>, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = tensor(st, name)?;
    if t.data.len() != n {
        bail!("{name} 长度 {}，期望 {n}", t.data.len());
    }
    Ok(t.data)
}

fn matrix(st: &mut HashMap<String, Tensor>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = tensor(st, name)?;
    if t.shape != shape {
        bail!("{name} shape {:?}，期望 {shape:?}", t.shape);
    }
    Ok(t.data)
}

fn linear(
    st: &mut HashMap<String, Tensor>,
    wname: &str,
    bname: &str,
    rows: usize,
    cols: usize,
) -> Result<Linear> {
    let w = tensor(st, wname)?;
    if w.shape.len() != 2 || (rows != 0 && w.shape[0] != rows) || (cols != 0 && w.shape[1] != cols)
    {
        bail!("{wname} shape {:?}，期望 [{rows}, {cols}]", w.shape);
    }
    let b = vector(st, bname, w.shape[0])?;
    Ok(Linear {
        rows: w.shape[0],
        cols: w.shape[1],
        w: w.data,
        b,
    })
}
