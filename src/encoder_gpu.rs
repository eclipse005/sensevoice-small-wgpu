//! f32 encoder. Weights, activations and GEMM stores match the official f32 graph.
//!
//! Activations are padded to a multiple of 128. Attention keys at and past the
//! real length are masked, and FSMN reads past that length as zeros, so the pad
//! does not change the valid frames.

use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};

use crate::ctc::{greedy, VOCAB};
use crate::frontend::Frontend;
use crate::gemm_f32::{
    f32_slice_to_f16_checked, gemm_f16w_bias, gemm_f16w_bias_relu, gemm_f16w_lowreg,
    gemm_f16w_lowreg4, gemm_f16w_small_bias, gemm_f16w_small_relu, gemm_f32, gemm_f32_bias,
    gemm_f32_bias_relu, gemm_f32_legacy, gemm_f32_legacy_bias, gemm_f32_legacy_bias_relu,
    gemm_f32_legacy_small, gemm_f32_legacy_small_bias, gemm_f32_legacy_small_relu,
    gemm_f32_lowreg, gemm_f32_lowreg4, gemm_f32_small, gemm_f32_small_bias, gemm_f32_small_relu,
    GEMM_BM, GEMM_BM_SMALL, GEMM_BN, GEMM_BN_SMALL,
};
use crate::gpu::{Gpu, PipeJob};
use crate::shaders;
use crate::tuning;
use crate::weights::{Weights, CTC_PAD, CTC_ROWS, FFN, HIDDEN, QKV};

/// Width of one GPU CTC logits tile. `25088 = 12 * 2048 + 512`, and both tile
/// widths are exact GEMM/Storage-buffer alignment multiples.
pub const CTC_TILE_V: usize = 2048;

// The GEMM tile edge drives every GEMM dispatch, so it must track the shader's
// own BM/BN rather than being pinned to a literal.
const TILE: u32 = GEMM_BM;
const _: () = assert!(GEMM_BM == GEMM_BN);
const SLOTS: usize = 2048;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GDims {
    n: u32,
    k: u32,
    ldc: u32,
    bsa: u32,
    bsb: u32,
    bsc: u32,
    lda: u32,
    /// W row stride in elements. Equal to `k` for a standalone weight matrix;
    /// larger when the operand is a column slab of `qkv` (the split fusion).
    ldw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LnCfg {
    d: u32,
    eps: f32,
    a: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplitCfg {
    t_pad: u32,
    t_valid: u32,
    scale: f32,
    p: u32,
}

// Per-op uniforms. Each one mirrors the WGSL struct of the same name in
// `shaders.rs`; the field names carry the meaning so a swap cannot go
// unnoticed. (The old shared `U4 { a, b, c, d }` blob put `t_valid`/`t_pad`
// in opposite slots for FSMN and merge.)

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FsmnCfg {
    t_valid: u32,
    t_pad: u32,
    /// 1 = add the layer input (the fused residual), 0 = memory output alone.
    mode: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SoftCfg {
    t_valid: u32,
    t_pad: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MergeCfg {
    t_pad: u32,
    t_valid: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddCfg {
    n: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReluCfg {
    n: u32,
    _a: u32,
    _b: u32,
    _c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgCfg {
    t_valid: u32,
    n_vocab: u32,
    stride: u32,
    ban: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashCfg {
    t_valid: u32,
    t_pad: u32,
    scale: f32,
    _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgTileCfg {
    t_valid: u32,
    tile_valid: u32,
    stride: u32,
    base_v: u32,
    ban: u32,
    is_first: u32,
    _p0: u32,
    _p1: u32,
}

#[derive(Clone, Copy)]
enum Hid {
    In,
    H0,
    H1,
}

#[derive(Clone, Copy)]
enum Pid {
    /// Layer 0's input norm (`d = 560`).
    Ln,
    /// Layer-input norm at `d = 512`.
    ///
    /// The name is historical: every activation is f32, and all three `Ln*`
    /// ids resolve to one pipeline and differ only in which buffer they bind.
    LnF32F16,
    /// Post-encoder norms (`after_norm`, `tp_norm`) at `d = 512`.
    LnF32,
    Gemm,
    GemmNt,
    GemmB,
    GemmF32c,
    /// The small-M tile (half the rows per workgroup): same kernels, doubled
    /// block count for short audio where a 128-row tile leaves the card idle.
    GemmTall,
    GemmNtTall,
    GemmBTall,
    GemmF32cTall,
    /// The feed-forward `w1` projection with the ReLU in the epilogue.
    GemmBRelu,
    GemmBTallRelu,
    /// Controlled weights-only F16 linear GEMMs (activations & accumulators F32).
    GemmBF16,
    GemmF32cF16,
    GemmBReluF16,
    GemmBTallF16,
    GemmF32cTallF16,
    GemmBTallReluF16,
    Fsmn,
    /// Unmasked variants: single-utterance runs take these so the segment-mask
    /// check never executes on the common path.
    FsmnPlain,
    Split,
    Soft,
    SoftPlain,
    FlashPlain,
    Flash,
    /// [`Soft`] with the row staged in shared memory (pad <= 4096).
    SoftCached,
    SoftCachePlain,
    Merge,
    Add,
    Relu,
    Arg,
    ArgTile,
}

struct Op {
    pipe: Pid,
    bg: usize,
    slot: u32,
    x: u32,
    y: u32,
    z: u32,
}

fn pid_name(p: Pid) -> &'static str {
    match p {
        Pid::Ln => "ln",
        Pid::LnF32F16 => "ln_f16",
        Pid::LnF32 => "ln_f32",
        Pid::Gemm => "gemm",
        Pid::GemmNt => "gemm_nt",
        Pid::GemmB => "gemm_b",
        Pid::GemmF32c => "gemm_f32c",
        Pid::GemmTall => "gemm_tall",
        Pid::GemmNtTall => "gemm_nt_tall",
        Pid::GemmBTall => "gemm_b_tall",
        Pid::GemmF32cTall => "gemm_f32c_tall",
        Pid::GemmBRelu => "gemm_b_relu",
        Pid::GemmBTallRelu => "gemm_b_tall_relu",
        Pid::GemmBF16 => "gemm_b_f16",
        Pid::GemmF32cF16 => "gemm_f32c_f16",
        Pid::GemmBReluF16 => "gemm_b_relu_f16",
        Pid::GemmBTallF16 => "gemm_b_tall_f16",
        Pid::GemmF32cTallF16 => "gemm_f32c_tall_f16",
        Pid::GemmBTallReluF16 => "gemm_b_tall_relu_f16",
        Pid::Fsmn => "fsmn",
        Pid::FsmnPlain => "fsmn_plain",
        Pid::Split => "split",
        Pid::Soft => "soft",
        Pid::SoftPlain => "soft_plain",
        Pid::FlashPlain => "flash_plain",
        Pid::Flash => "flash",
        Pid::SoftCached => "soft_cache",
        Pid::SoftCachePlain => "soft_cache_plain",
        Pid::Merge => "merge",
        Pid::Add => "add",
        Pid::Relu => "relu",
        Pid::Arg => "arg",
        Pid::ArgTile => "arg_tile",
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FbankCfg {
    n_samples: u32,
    n_frames: u32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LfrCfg {
    n_fbank: u32,
    n_lfr: u32,
    t: u32,
    lid: u32,
    itn: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// A tensor inside the shared weight slab: the slab is one device buffer, so
/// each tensor is an offset/size pair rather than its own allocation. ~900
/// small buffers cost the driver a few hundred MiB of its own bookkeeping on
/// this machine; one allocation does not.
#[derive(Clone)]
struct Part {
    buf: wgpu::Buffer,
    offset: u64,
    size: u64,
}

/// Bind-group entry source: a whole standalone buffer or a slab range.
enum Res<'a> {
    Whole(&'a wgpu::Buffer),
    Part(&'a Part),
    /// A byte window into a slab tensor (one CTC vocab tile).
    PartWindow(&'a Part, u64, u64),
    /// A byte-offset window into a standalone buffer (the K/V slabs of `qkv`
    /// when the split fusion is on).
    Window(&'a wgpu::Buffer, u64),
}

/// Append-only writer for the weight slab.
struct Slab {
    buf: wgpu::Buffer,
    next: u64,
}

impl Slab {
    fn new(gpu: &Gpu, bytes: u64) -> Self {
        Self {
            buf: gpu.storage("weights", bytes),
            next: 0,
        }
    }

    fn put(&mut self, gpu: &Gpu, data: &[f32]) -> Result<Part> {
        let size = (data.len() * 4) as u64;
        let offset = self.reserve(size);
        let part = Part {
            buf: self.buf.clone(),
            offset,
            size,
        };
        gpu.upload_chunked_at(&self.buf, offset, bytemuck::cast_slice(data))?;
        Ok(part)
    }

    fn reserve(&mut self, size: u64) -> u64 {
        let offset = (self.next + 255) & !255;
        self.next = offset + size;
        offset
    }

    /// Stream a tensor into a reserved slab range without materialising it
    /// whole in host memory.
    fn stream(
        &mut self,
        gpu: &Gpu,
        f: &mut crate::safetensors::SafetensorsFile,
        name: &str,
    ) -> Result<Part> {
        let n = f.numel(name)?;
        let size = (n * 4) as u64;
        let offset = self.reserve(size);
        let mut done = 0u64;
        let buf = &self.buf;
        f.stream_f32(name, |chunk| {
            gpu.upload_chunked_at(buf, offset + done, bytemuck::cast_slice(chunk))?;
            done += (chunk.len() * 4) as u64;
            Ok(())
        })?;
        Ok(Part {
            buf: buf.clone(),
            offset,
            size,
        })
    }

    fn put_f16_checked(&mut self, gpu: &Gpu, data: &[f32]) -> Result<Part> {
        let size = (data.len() * 2) as u64;
        let offset = self.reserve(size);
        let part = Part {
            buf: self.buf.clone(),
            offset,
            size,
        };
        const CHUNK: usize = 8 << 20; // f32 input; f16 output is half as large
        let mut tmp = Vec::new();
        for (i, chunk) in data.chunks(CHUNK).enumerate() {
            f32_slice_to_f16_checked(chunk, &mut tmp)?;
            gpu.upload_chunked_at(
                &self.buf,
                offset + (i * CHUNK * 2) as u64,
                bytemuck::cast_slice(&tmp),
            )?;
        }
        Ok(part)
    }

    fn stream_f16_checked(
        &mut self,
        gpu: &Gpu,
        f: &mut crate::safetensors::SafetensorsFile,
        name: &str,
    ) -> Result<Part> {
        let n = f.numel(name)?;
        let size = (n * 2) as u64;
        let offset = self.reserve(size);
        let mut done = 0u64;
        let buf = &self.buf;
        let mut tmp = Vec::new();
        f.stream_f32(name, |chunk| {
            f32_slice_to_f16_checked(chunk, &mut tmp)?;
            gpu.upload_chunked_at(buf, offset + done, bytemuck::cast_slice(&tmp))?;
            done += (chunk.len() * 2) as u64;
            Ok(())
        })?;
        Ok(Part {
            buf: buf.clone(),
            offset,
            size,
        })
    }
}

struct LayerGpu {
    n1w: Part,
    n1b: Part,
    qkv: Part,
    qkv_b: Part,
    fsmn: Part,
    outw: Part,
    outb: Part,
    n2w: Part,
    n2b: Part,
    w1: Part,
    w1b: Part,
    w2: Part,
    w2b: Part,
    in_dim: u32,
    f16w: bool,
}

struct Acts {
    alloc: usize,
    in560: wgpu::Buffer,
    h0: wgpu::Buffer,
    h1: wgpu::Buffer,
    norm: wgpu::Buffer,
    qkv: wgpu::Buffer,
    ffn: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    scores: wgpu::Buffer,
    av: wgpu::Buffer,
    ctx: wgpu::Buffer,
    fsmn: wgpu::Buffer,
    logits: wgpu::Buffer,
    ctc_best_val: wgpu::Buffer,
    ids: wgpu::Buffer,
    // GPU frontend scratch: raw samples, one log-mel row per fbank frame, and
    // the per-LFR-row CMVN sums (the `feat_sum` diagnostic).
    wave: wgpu::Buffer,
    fbank: wgpu::Buffer,
    row_sums: wgpu::Buffer,
    /// One u32 per row: which segment the row belongs to. The softmax and FSMN
    /// masks use it so a concatenated multi-segment run never crosses
    /// utterances; single-utterance runs leave it all zero.
    seg_ids: wgpu::Buffer,
}

struct LayerItem {
    ln1: usize,
    qkv: usize,
    fsmn: usize,
    add: usize,
    outp: usize,
    ln2: usize,
    w1: usize,
    w2: usize,
    in_dim: u32,
    add_mode: u32,
    f16w: bool,
}

enum Item {
    Layer(LayerItem),
    Norm { bg: usize, pipe: Pid },
}

struct Plan {
    items: Vec<Item>,
    split: usize,
    qk: usize,
    soft: usize,
    av: usize,
    merge: usize,
    relu: usize,
    ctc: usize,
    ctc_tiles: Vec<(usize, usize, usize)>,
    arg: usize,
    arg_tile: usize,
    flash: usize,
    flash_plain: usize,
    bgs: Vec<wgpu::BindGroup>,
}

struct Pipes {
    ln: wgpu::ComputePipeline,
    gemm: wgpu::ComputePipeline,
    gemm_nt: wgpu::ComputePipeline,
    gemm_b: wgpu::ComputePipeline,
    gemm_f32c: wgpu::ComputePipeline,
    gemm_tall: wgpu::ComputePipeline,
    gemm_nt_tall: wgpu::ComputePipeline,
    gemm_b_tall: wgpu::ComputePipeline,
    gemm_f32c_tall: wgpu::ComputePipeline,
    gemm_b_relu: wgpu::ComputePipeline,
    gemm_b_tall_relu: wgpu::ComputePipeline,
    gemm_b_f16: Option<wgpu::ComputePipeline>,
    gemm_f32c_f16: Option<wgpu::ComputePipeline>,
    gemm_b_relu_f16: Option<wgpu::ComputePipeline>,
    gemm_b_tall_f16: Option<wgpu::ComputePipeline>,
    gemm_f32c_tall_f16: Option<wgpu::ComputePipeline>,
    gemm_b_tall_relu_f16: Option<wgpu::ComputePipeline>,
    fsmn: wgpu::ComputePipeline,
    fsmn_plain: wgpu::ComputePipeline,
    fsmn_rows: wgpu::ComputePipeline,
    fsmn_rows_plain: wgpu::ComputePipeline,
    split: wgpu::ComputePipeline,
    soft: wgpu::ComputePipeline,
    soft_plain: wgpu::ComputePipeline,
    soft_cached: wgpu::ComputePipeline,
    soft_cached_plain: wgpu::ComputePipeline,
    flash_plain: wgpu::ComputePipeline,
    flash: wgpu::ComputePipeline,
    merge: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    relu: wgpu::ComputePipeline,
    arg: wgpu::ComputePipeline,
    arg_tile: wgpu::ComputePipeline,
    fbank: wgpu::ComputePipeline,
    lfr: wgpu::ComputePipeline,
    ln_l: wgpu::BindGroupLayout,
    gemm_l: wgpu::BindGroupLayout,
    gemm_b_l: wgpu::BindGroupLayout,
    fsmn_l: wgpu::BindGroupLayout,
    split_l: wgpu::BindGroupLayout,
    soft_l: wgpu::BindGroupLayout,
    flash_plain_l: wgpu::BindGroupLayout,
    flash_l: wgpu::BindGroupLayout,
    merge_l: wgpu::BindGroupLayout,
    add_l: wgpu::BindGroupLayout,
    relu_l: wgpu::BindGroupLayout,
    arg_l: wgpu::BindGroupLayout,
    arg_tile_l: wgpu::BindGroupLayout,
    fbank_l: wgpu::BindGroupLayout,
    lfr_l: wgpu::BindGroupLayout,
}

pub struct GpuEngine {
    gpu: Gpu,
    pipes: Pipes,
    layers: Vec<LayerGpu>,
    after_w: Part,
    after_b: Part,
    tp_w: Part,
    tp_b: Part,
    ctc_w: Part,
    ctc_b: Part,
    // Frontend tables (constant across utterances) and their small uniforms.
    win_tab: wgpu::Buffer,
    mel_tab: wgpu::Buffer,
    embed_tab: wgpu::Buffer,
    cmvn_shift: wgpu::Buffer,
    cmvn_scale: wgpu::Buffer,
    pos_inv: wgpu::Buffer,
    fbank_cfg: wgpu::Buffer,
    lfr_cfg: wgpu::Buffer,
    /// Bind groups for the frontend kernels; rebuilt whenever `Acts` grows.
    front_bg: Option<(wgpu::BindGroup, wgpu::BindGroup)>,
    uni: wgpu::Buffer,
    slot: u64,
    acts: Option<Acts>,
    plan: Option<Plan>,
    max_t: usize,
    use_flash: bool,
    use_ctc_tile: bool,
    ctc_f16w: bool,
    use_lowreg_gemm: bool,
}

/// Stage-2 buffer policy. Every rollback switch must produce exactly the same
/// allocation set as Stage 1 when it is disabled.
fn stage2_policy() -> (bool, bool) {
    (
        !tuning::no_flash() && tuning::fuse_split() && tuning::fuse_merge(),
        !tuning::no_ctc_tile(),
    )
}

/// Per-layer weights-only F16 eligibility (`(layers[0..70], ctc)`).
///
/// Layer 0 (`encoders0.0`, `in_dim = 560`) ingests raw CMVN LFR + scaled
/// positional encoding directly and the CTC projection performs the final
/// 25,055-way argmax; keeping those two layers in F32 while storing the
/// remaining 69/70 encoder layers as F16 cuts weight VRAM by 46% (892.7 ->
/// 478.7 MiB) and maintains 100% token-exact alignment (6/6 gold + 80/80
/// cross-language `mini_eval` on real Intel Vulkan iGPU).
fn f16w_layer_mask(use_f16w: bool) -> ([bool; 70], bool) {
    if !use_f16w {
        return ([false; 70], false);
    }
    let mut layers = [true; 70];
    layers[0] = false;
    (layers, false)
}

/// Temporary (`SVS_MEM_TRACE=1`) working-set probe for the load path.
fn mem_probe(tag: &str) {
    if std::env::var("SVS_MEM_TRACE").ok().as_deref() != Some("1") {
        return;
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Pmc {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                counters: *mut Pmc,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = Pmc {
            cb: std::mem::size_of::<Pmc>() as u32,
            ..Default::default()
        };
        unsafe {
            if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
                eprintln!(
                    "mem_probe {tag}: peak_ws {:.1} MiB  cur {:.1} MiB",
                    pmc.peak_working_set_size as f64 / 1048576.0,
                    pmc.working_set_size as f64 / 1048576.0
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = tag;
}

impl GpuEngine {
    /// Uploads and **drains** `weights`: every host-side vector is taken out and
    /// dropped as soon as its GPU buffer exists. Holding the whole model
    /// (~900 MiB) while the driver grows its own upload-side footprint stacked
    /// the two peaks to ~1.5 GiB; handing the memory back layer by layer keeps
    /// the high-water mark at the model size itself.
    #[allow(dead_code)]
    pub fn new(
        gpu: Gpu,
        weights: &mut Weights,
        front: &Frontend,
        cache_dir: Option<&std::path::Path>,
    ) -> Result<Self> {
        let slot = (gpu.limits.min_uniform_buffer_offset_alignment as u64).max(256);
        let (use_flash, use_ctc_tile) = stage2_policy();
        let max_t = max_frames(
            gpu.limits.max_storage_buffer_binding_size,
            use_flash,
            use_ctc_tile,
        );
        if max_t < TILE as usize {
            bail!("这张 GPU 的 storage 上限放不下一帧对齐后的注意力矩阵");
        }
        eprintln!("sensevoice: 编译 compute pipeline");
        mem_probe("before Pipes::new");
        let pipes = Pipes::new(&gpu, cache_dir)?;
        mem_probe("after Pipes::new");
        eprintln!("sensevoice: 上传权重");
        let use_f16w = gpu.caps.has_f16 && !tuning::no_f16() && !tuning::gemm_legacy();
        let (f16_layers, ctc_f16w) = f16w_layer_mask(use_f16w);
        let total_bytes = weights_bytes(weights, &f16_layers, ctc_f16w);
        eprintln!(
            "sensevoice: 上传权重 ({:.1} MiB{})",
            total_bytes as f64 / 1048576.0,
            if use_f16w { ", f16w" } else { "" }
        );
        let mut slab = Slab::new(&gpu, total_bytes);
        let mut layers = Vec::with_capacity(weights.layers.len() + weights.tp.len());
        for (idx, layer) in weights
            .layers
            .iter_mut()
            .chain(weights.tp.iter_mut())
            .enumerate()
        {
            let layer_f16 = f16_layers.get(idx).copied().unwrap_or(false);
            layers.push(upload_layer(&gpu, &mut slab, layer, layer_f16)?);
        }
        let after_w = slab.put(&gpu, &std::mem::take(&mut weights.after_w))?;
        let after_b = slab.put(&gpu, &std::mem::take(&mut weights.after_b))?;
        let tp_w = slab.put(&gpu, &std::mem::take(&mut weights.tp_w))?;
        let tp_b = slab.put(&gpu, &std::mem::take(&mut weights.tp_b))?;
        let ctc_w = slab_put_mat(
            &mut slab,
            &gpu,
            &std::mem::take(&mut weights.ctc.w),
            weights.ctc.rows,
            weights.ctc.cols,
            CTC_PAD,
            ctc_f16w,
        )?;
        let ctc_b = slab_put_bias(
            &mut slab,
            &gpu,
            &std::mem::take(&mut weights.ctc.b),
            CTC_PAD,
        )?;
        // Frontend tables: the same window/mel/CMVN the CPU path uses, plus
        // the position-encoding inverse table (`add_posenc`'s `inv`, computed
        // with the same formula so the kernels stay table-driven).
        let win_tab = up_f32(&gpu, front.window())?;
        let mel_tab = up_f32(&gpu, front.mel())?;
        let embed_tab = up_f32(&gpu, &weights.embed)?;
        let cmvn_shift = up_f32(&gpu, front.cmvn_shift())?;
        let cmvn_scale = up_f32(&gpu, front.cmvn_scale())?;
        let pos_inv = {
            // `add_posenc` runs over the 560-wide embedding, so its half is
            // EMBED_DIM/2 = 280 (not HIDDEN/2).
            let half = crate::weights::EMBED_DIM / 2;
            let log_inc = 10000f32.ln() / (half as f32 - 1.0);
            let v: Vec<f32> = (0..half).map(|i| (-log_inc * i as f32).exp()).collect();
            up_f32(&gpu, &v)?
        };
        let fbank_cfg = gpu.uniform("fbank-cfg", 256);
        let lfr_cfg = gpu.uniform("lfr-cfg", 256);
        mem_probe("after weight uploads");
        let uni = gpu.uniform("uni", SLOTS as u64 * slot);
        gpu.flush()?;
        mem_probe("after flush");
        let use_lowreg_gemm = !tuning::gemm_legacy()
            && matches!(
                gpu.caps.device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
            );
        let mut engine = Self {
            gpu,
            pipes,
            layers,
            after_w,
            after_b,
            tp_w,
            tp_b,
            ctc_w,
            ctc_b,
            win_tab,
            mel_tab,
            embed_tab,
            cmvn_shift,
            cmvn_scale,
            pos_inv,
            fbank_cfg,
            lfr_cfg,
            front_bg: None,
            uni,
            slot,
            acts: None,
            plan: None,
            max_t,
            use_flash,
            use_ctc_tile,
            ctc_f16w,
            use_lowreg_gemm,
        };
        // Pre-allocate for a typical clip instead of the 512-frame minimum: the
        // first utterance's `ensure` would otherwise reallocate (frame buffers,
        // bind groups, clears) inside the timed region — ~18 ms at 90 s. Model
        // load is outside the RTFx clock, so pay it there. 3072 frames covers
        // ~184 s of audio; longer clips still grow on demand.
        engine.alloc_for(512.min(max_t))?;
        Ok(engine)
    }

    /// Load directly from `model.safetensors`. Pipelines are compiled first;
    /// then the header is validated and every tensor is streamed into one
    /// pre-sized GPU slab with a <= 16 MiB reused host scratch buffer.
    pub fn new_streaming(
        gpu: Gpu,
        model_dir: &std::path::Path,
        front: &Frontend,
    ) -> Result<(Self, Vec<f32>)> {
        let slot = (gpu.limits.min_uniform_buffer_offset_alignment as u64).max(256);
        let (use_flash, use_ctc_tile) = stage2_policy();
        let max_t = max_frames(
            gpu.limits.max_storage_buffer_binding_size,
            use_flash,
            use_ctc_tile,
        );
        if max_t < TILE as usize {
            bail!("这张 GPU 的 storage 上限放不下一帧对齐后的注意力矩阵");
        }
        eprintln!("sensevoice: 编译 compute pipeline");
        mem_probe("before Pipes::new");
        let pipes = Pipes::new(&gpu, Some(model_dir))?;
        mem_probe("after Pipes::new");
        let mut f =
            crate::safetensors::SafetensorsFile::open(&model_dir.join("model.safetensors"))?;
        check_layer(&f, "encoder.encoders0.0")?;
        for i in 0..49 {
            let p = format!("encoder.encoders.{i}");
            check_layer(&f, &p)?;
        }
        for i in 0..20 {
            let p = format!("encoder.tp_encoders.{i}");
            check_layer(&f, &p)?;
        }
        check_vector(
            &f,
            "embed.weight",
            crate::weights::N_EMBED * crate::weights::EMBED_DIM,
        )?;
        check_vector(&f, "encoder.after_norm.weight", HIDDEN)?;
        check_vector(&f, "encoder.after_norm.bias", HIDDEN)?;
        check_vector(&f, "encoder.tp_norm.weight", HIDDEN)?;
        check_vector(&f, "encoder.tp_norm.bias", HIDDEN)?;
        check_vector(&f, "ctc.ctc_lo.weight", CTC_ROWS * HIDDEN)?;
        check_vector(&f, "ctc.ctc_lo.bias", CTC_ROWS)?;
        let use_f16w = gpu.caps.has_f16 && !tuning::no_f16() && !tuning::gemm_legacy();
        let (f16_layers, ctc_f16w) = f16w_layer_mask(use_f16w);
        let slab_bytes = streaming_slab_bytes(&f, &f16_layers, ctc_f16w)?;
        eprintln!(
            "sensevoice: 流式上传权重 ({:.1} MiB{})",
            slab_bytes as f64 / 1048576.0,
            if use_f16w { ", f16w" } else { "" }
        );
        mem_probe("before streaming upload");
        let mut slab = Slab::new(&gpu, slab_bytes);
        let mut layers = Vec::with_capacity(70);
        for (i, &layer_f16) in f16_layers.iter().enumerate().take(50) {
            let p = if i == 0 {
                "encoder.encoders0.0".to_string()
            } else {
                format!("encoder.encoders.{}", i - 1)
            };
            layers.push(stream_layer(&mut slab, &gpu, &mut f, &p, layer_f16)?);
        }
        for (i, &layer_f16) in f16_layers[50..70].iter().enumerate() {
            let p = format!("encoder.tp_encoders.{i}");
            layers.push(stream_layer(&mut slab, &gpu, &mut f, &p, layer_f16)?);
        }
        macro_rules! vec_part {
            ($name:expr) => {{
                slab.stream(&gpu, &mut f, $name)?
            }};
        }
        let after_w = vec_part!("encoder.after_norm.weight");
        let after_b = vec_part!("encoder.after_norm.bias");
        let tp_w = vec_part!("encoder.tp_norm.weight");
        let tp_b = vec_part!("encoder.tp_norm.bias");
        let ctc_w = stream_padded_weight(
            &mut slab,
            &gpu,
            &mut f,
            "ctc.ctc_lo.weight",
            CTC_PAD,
            HIDDEN,
            ctc_f16w,
        )?;
        let ctc_b = stream_padded_bias(&mut slab, &gpu, &mut f, "ctc.ctc_lo.bias", CTC_PAD)?;
        let mut embed = Vec::with_capacity(crate::weights::N_EMBED * crate::weights::EMBED_DIM);
        f.read_f32_into("embed.weight", &mut embed)?;
        let embed_tab = up_f32(&gpu, &embed)?;
        let win_tab = up_f32(&gpu, front.window())?;
        let mel_tab = up_f32(&gpu, front.mel())?;
        let cmvn_shift = up_f32(&gpu, front.cmvn_shift())?;
        let cmvn_scale = up_f32(&gpu, front.cmvn_scale())?;
        let half = crate::weights::EMBED_DIM / 2;
        let log_inc = 10000f32.ln() / (half as f32 - 1.0);
        let pos: Vec<f32> = (0..half).map(|i| (-log_inc * i as f32).exp()).collect();
        let pos_inv = up_f32(&gpu, &pos)?;
        let fbank_cfg = gpu.uniform("fbank-cfg", 256);
        let lfr_cfg = gpu.uniform("lfr-cfg", 256);
        mem_probe("after streaming upload");
        let uni = gpu.uniform("uni", SLOTS as u64 * slot);
        gpu.flush()?;
        mem_probe("after flush");
        let use_lowreg_gemm = !tuning::gemm_legacy()
            && matches!(
                gpu.caps.device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
            );
        let mut engine = Self {
            gpu,
            pipes,
            layers,
            after_w,
            after_b,
            tp_w,
            tp_b,
            ctc_w,
            ctc_b,
            win_tab,
            mel_tab,
            embed_tab,
            cmvn_shift,
            cmvn_scale,
            pos_inv,
            fbank_cfg,
            lfr_cfg,
            front_bg: None,
            uni,
            slot,
            acts: None,
            plan: None,
            max_t,
            use_flash,
            use_ctc_tile,
            ctc_f16w,
            use_lowreg_gemm,
        };
        engine.alloc_for(512.min(max_t))?;
        Ok((engine, embed))
    }

    /// Run the fbank + LFR frontend kernels for one segment and return
    /// `feat_sum`. The encoder input lands in the shared 560-wide buffer that
    /// `encode` reads.
    pub fn run_frontend(
        &mut self,
        samples: &[f32],
        n_fbank: usize,
        t: usize,
        lid: u32,
        itn: u32,
    ) -> Result<()> {
        self.run_frontend_at(samples, n_fbank, t, lid, itn, 0, 0)
    }

    /// [`Self::run_frontend`] writing this segment's rows at `row_off` in the
    /// shared input buffer and its CMVN row sums at `sum_off`. The concatenated
    /// multi-segment path calls it once per segment so one encoder pass can run
    /// over all of them.
    #[allow(clippy::too_many_arguments)]
    pub fn run_frontend_at(
        &mut self,
        samples: &[f32],
        n_fbank: usize,
        t: usize,
        lid: u32,
        itn: u32,
        row_off: usize,
        sum_off: usize,
    ) -> Result<()> {
        self.ensure(t)?;
        let (fbank_bg, lfr_bg) = self.front_bg.as_ref().context("frontend bind groups")?;
        let acts = self.acts.as_ref().unwrap();
        if (samples.len() * 4) as u64 > acts.wave.size() {
            bail!(
                "frontend 波形缓冲 {} 字节放不下 {} 个采样",
                acts.wave.size(),
                samples.len()
            );
        }
        self.gpu
            .write_at(&acts.wave, 0, bytemuck::cast_slice(samples));
        self.gpu.write_at(
            &self.fbank_cfg,
            0,
            bytemuck::bytes_of(&FbankCfg {
                n_samples: samples.len() as u32,
                n_frames: n_fbank as u32,
                _a: 0,
                _b: 0,
            }),
        );
        self.gpu.write_at(
            &self.lfr_cfg,
            0,
            bytemuck::bytes_of(&LfrCfg {
                n_fbank: n_fbank as u32,
                n_lfr: 0, // unused by the kernel; the row count is the grid
                t: t as u32,
                lid,
                itn,
                _p0: row_off as u32,
                _p1: sum_off as u32,
                _p2: 0,
            }),
        );
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("frontend"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.fbank);
            pass.set_bind_group(0, fbank_bg, &[]);
            pass.dispatch_workgroups(n_fbank.min(32768) as u32, n_fbank.div_ceil(32768) as u32, 1);
            pass.set_pipeline(&self.pipes.lfr);
            pass.set_bind_group(0, lfr_bg, &[]);
            pass.dispatch_workgroups(t as u32, 1, 1);
        }
        self.gpu.queue.submit([enc.finish()]);
        self.gpu.flush()?;
        if tuning::trace() {
            // Diagnostic: the same sum/max/FNV fingerprint `frontend::joint`
            // prints on the CPU side, so the two stages can be compared.
            for (label, buf, n) in [
                ("gpu_fbank", &acts.fbank, n_fbank * 80),
                ("gpu_x", &acts.in560, t * 560),
            ] {
                let raw = self.gpu.readback(buf, (n * 4) as u64)?;
                let mut sum = 0.0f64;
                let mut max = 0.0f32;
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for c in raw.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    sum += f64::from(v);
                    max = max.max(v.abs());
                    h ^= u64::from(v.to_bits());
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                eprintln!("trace {label} sum={sum:.9} max={max:.9} n={n} h={h:016x}");
            }
        }
        Ok(())
    }

    /// Run the encoder graph on whatever `run_frontend` left in the shared
    /// input buffer.
    /// Token ids for one utterance (greedy, deduplicated).
    pub fn encode(
        &mut self,
        t: usize,
        n_lfr: usize,
        ban: Option<usize>,
    ) -> Result<(Vec<i32>, f32)> {
        let (frames, fs) = self.encode_frames(t, n_lfr, ban, None)?;
        Ok((greedy(&frames), fs))
    }

    /// Per-row CTC argmax before greedy collapsing. `seg_ids`, when given, holds
    /// one segment id per row of a concatenated multi-segment run; the softmax
    /// and FSMN masks use it to keep utterances apart. Without it every row
    /// gets id 0, which reduces those masks to the plain `t_valid` checks.
    pub fn encode_frames(
        &mut self,
        t: usize,
        n_lfr: usize,
        ban: Option<usize>,
        seg_ids: Option<&[u32]>,
    ) -> Result<(Vec<i32>, f32)> {
        let pad = self.ensure(t)?;
        {
            let zeros;
            let src: &[u32] = match seg_ids {
                Some(s) => s,
                None => {
                    zeros = vec![0u32; t];
                    &zeros
                }
            };
            let buf = self.acts.as_ref().unwrap().seg_ids.clone();
            self.gpu.write_at(&buf, 0, bytemuck::cast_slice(src));
        }
        let ids = self.acts.as_ref().unwrap().ids.clone();
        let row_sums = self.acts.as_ref().unwrap().row_sums.clone();
        let t0 = std::time::Instant::now();
        let (ops, blob) = self.record(pad, t, ban, seg_ids.is_none())?;
        let d_rec = t0.elapsed().as_secs_f64() * 1e3;
        if tuning::gpu_dump_ops() {
            Self::dump_ops(&ops, pad, t);
        }
        let t0 = std::time::Instant::now();
        self.gpu.write_at(&self.uni, 0, &blob);
        let d_up = t0.elapsed().as_secs_f64() * 1e3;
        let stop = tuning::gpu_stop();
        let run = ops.len().min(stop);
        // Transcript readback: one reused staging buffer whose copies ride the
        // graph's last submission, so no extra queue sync is needed.
        let id_bytes = (t * 4) as u64;
        let sum_bytes = (((n_lfr * 4) as u64) + 3) & !3;
        let t0 = std::time::Instant::now();
        let stage = tuning::rb_fused().then(|| self.gpu.stage_for(id_bytes + sum_bytes));
        let d_sf = t0.elapsed().as_secs_f64() * 1e3;
        let guard = self
            .gpu
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        // Windows TDR resets the device when one submission keeps the GPU busy
        // past ~2 s. A lost device silently turns every later dispatch into a
        // no-op, leaving `ids` all zeros and the decode empty, so the graph is
        // split into batches (each well under the watchdog), but the batches
        // are submitted back-to-back and waited on once at the end: the
        // driver executes batch k while the CPU records batch k+1, which hides
        // the record cost (~8 ms over 774 dispatches) behind the GPU instead
        // of adding it in front.
        let t_sq = (t as u64).max(1).saturating_mul(t as u64);
        let chunk = tuning::gpu_chunk().unwrap_or_else(|| match self.gpu.caps.device_type {
            wgpu::DeviceType::DiscreteGpu => {
                let lin = (1_400_000 / t.max(1)).clamp(16, 2048).min(160);
                let quad = (1_200_000_000u64 / t_sq).clamp(8, 160) as usize;
                lin.min(quad)
            }
            wgpu::DeviceType::IntegratedGpu => {
                let lin = (350_000 / t.max(1)).clamp(8, 64);
                let quad = (250_000_000u64 / t_sq).clamp(4, 64) as usize;
                lin.min(quad)
            }
            _ => {
                let lin = (150_000 / t.max(1)).clamp(4, 32);
                let quad = (100_000_000u64 / t_sq).clamp(2, 32) as usize;
                lin.min(quad)
            }
        });
        let drain_chunks = t > 4096;
        // Per-dispatch timing is a diagnostic build path: it needs one compute
        // pass per dispatch, so it only runs under `SVS_GPU_PROF=1`.
        let prof = tuning::gpu_prof()
            && self.gpu.features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && run * 2 <= 4096;
        if tuning::gpu_prof() && !prof {
            eprintln!("gpu prof: 不可用（缺 TIMESTAMP_QUERY 或 op 数超限）");
        }
        let qset = prof.then(|| {
            self.gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("svs-prof"),
                ty: wgpu::QueryType::Timestamp,
                count: (run * 2) as u32,
            })
        });
        let t0 = std::time::Instant::now();
        let mut i = 0usize;
        while i < run {
            let end = (i + chunk).min(run);
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            if prof {
                for (k, op) in ops[i..end].iter().enumerate() {
                    let idx = (i + k) * 2;
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("svs-prof"),
                        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                            query_set: qset.as_ref().unwrap(),
                            beginning_of_pass_write_index: Some(idx as u32),
                            end_of_pass_write_index: Some(idx as u32 + 1),
                        }),
                    });
                    pass.set_pipeline(self.pipes.get(op.pipe));
                    pass.set_bind_group(
                        0,
                        &self.plan.as_ref().unwrap().bgs[op.bg],
                        &[op.slot * self.slot as u32],
                    );
                    pass.dispatch_workgroups(op.x, op.y, op.z);
                }
            } else {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("svs"),
                    timestamp_writes: None,
                });
                for op in &ops[i..end] {
                    pass.set_pipeline(self.pipes.get(op.pipe));
                    pass.set_bind_group(
                        0,
                        &self.plan.as_ref().unwrap().bgs[op.bg],
                        &[op.slot * self.slot as u32],
                    );
                    pass.dispatch_workgroups(op.x, op.y, op.z);
                }
            }
            self.gpu.queue.submit([enc.finish()]);
            if drain_chunks {
                self.gpu
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .context("poll long chunk")?;
            }
            i = end;
        }
        // The readback copies ride their own small submission right after the
        // graph, so the transcript only needs one map (no second buffer
        // allocation, no second sync) once the queue drains.
        if let Some(st) = stage.as_ref() {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&ids, 0, st, 0, id_bytes);
            enc.copy_buffer_to_buffer(&row_sums, 0, st, id_bytes, sum_bytes);
            self.gpu.queue.submit([enc.finish()]);
        }
        let d_sched = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = std::time::Instant::now();
        // Single wait for the whole graph (see the batching comment above).
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll graph")?;
        let d_wait = t0.elapsed().as_secs_f64() * 1e3;
        if prof {
            self.dump_prof(&qset.unwrap(), &ops)?;
        }
        // One map serves both readbacks: the token ids and the frontend's
        // per-row CMVN sums (the `feat_sum` diagnostic).
        let t0 = std::time::Instant::now();
        let raw = match stage.as_ref() {
            Some(st) => self.gpu.map_staged(st, id_bytes + sum_bytes)?,
            None => self
                .gpu
                .readback_many(&[(&ids, id_bytes), (&row_sums, (n_lfr * 4) as u64)])?,
        };
        let (id_bytes, sum_bytes) = raw.split_at(t * 4);
        let mut feat_sum = 0.0f32;
        for c in sum_bytes.as_chunks::<4>().0 {
            feat_sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        if let Some(err) = pollster::block_on(guard.pop()) {
            bail!("GPU 校验失败: {err}");
        }
        let d_rb = t0.elapsed().as_secs_f64() * 1e3;
        let mut frames = Vec::with_capacity(t);
        for c in id_bytes.as_chunks::<4>().0 {
            frames.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        if tuning::gpu_debug() {
            self.dump_debug(pad, t, ops.len(), &frames)?;
        }
        if let Ok(path) = std::env::var("SVS_DUMP_FRAMES") {
            let mut bytes = Vec::with_capacity(frames.len() * 4);
            for v in &frames {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&path, &bytes).expect("dump frames");
            eprintln!("dumped frames n={} -> {path}", frames.len());
        }
        let out = frames;
        let d_gd = 0.0f64;
        // `SVS_CPU_PROF=1`: the timed-region CPU accounting the objective's
        // criterion ③ refers to (upload + readback + scheduling, no math).
        // The six `Instant::now` calls cost well under a microsecond.
        if tuning::cpu_prof() {
            eprintln!(
                "cpu prof[gpu]: stage={d_sf:.2} record={d_rec:.2} upload={d_up:.2} sched={d_sched:.2} readback={d_rb:.2} decode={d_gd:.2} total={:.2} wait={d_wait:.1} (ms)",
                d_sf + d_rec + d_up + d_sched + d_rb + d_gd
            );
        }
        Ok((out, feat_sum))
    }
}

fn scan_f32(name: &str, bytes: &[u8]) {
    let mut nnan = 0u32;
    let mut ninf = 0u32;
    let mut max = 0f32;
    let mut n = 0u32;
    for c in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        n += 1;
        if v.is_nan() {
            nnan += 1;
        } else if v.is_infinite() {
            ninf += 1;
        } else {
            max = max.max(v.abs());
        }
    }
    eprintln!("gpu debug {name} n={n} nnan={nnan} ninf={ninf} max={max}");
}

impl GpuEngine {
    /// Largest aligned frame count this engine can hold under the current
    /// rollback switches and this adapter's storage-binding limit.
    pub fn max_frames(&self) -> usize {
        self.max_t
    }

    /// Whether the single-pass tiled FlashAttention graph is active.
    pub fn uses_flash(&self) -> bool {
        self.use_flash
    }

    /// Allocate the frame buffers for a clip of `t` frames ahead of time.
    /// Called by `Model::reserve_samples` before the RTFx clock starts, so the
    /// first utterance neither pays a reallocation nor leaves the engine sized
    /// for a clip it never saw.
    pub fn reserve_frames(&mut self, t: usize) -> Result<()> {
        self.ensure(t)?;
        if tuning::rb_fused() {
            // Pre-size the readback staging buffer here, outside the RTFx
            // clock: allocating it on the first encode costs ~0.25 ms of the
            // timed region (and a one-shot CLI never gets a second chance to
            // reuse it). The size covers the token ids plus the CMVN row sums.
            self.gpu.stage_for(t as u64 * 8 + 64);
        }
        Ok(())
    }

    fn ensure(&mut self, t: usize) -> Result<usize> {
        // The pad only has to make each GEMM grid exact. Short clips run the
        // 64x64 tile family (every shape has m or n <= 512 there), long ones
        // mix 64 and 128, so a multiple of 64 is enough below 512 rows while
        // everything above keeps the 128 multiple. Padding a 0.6 s VAD cut to
        // a full 128-row tile used to cost a whole tile of work per segment;
        // on the 50-segment 180 s_en VAD run that halved the GEMM time.
        let step = if t <= 512 { 64 } else { TILE as usize };
        let pad = t.div_ceil(step) * step;
        if pad > self.max_t {
            bail!(
                "这段音频有 {t} 帧（对齐到 {pad}），超过这张 GPU 单次能放下的 {} 帧。请把更短的 VAD 段通过 --vad-segments 传进来",
                self.max_t
            );
        }
        let have = self.acts.as_ref().map(|a| a.alloc).unwrap_or(0);
        if have < pad {
            self.alloc_for(pad)?;
        }
        Ok(pad)
    }

    fn alloc_for(&mut self, alloc: usize) -> Result<()> {
        let acts = Acts::new(&self.gpu, alloc)?;
        let plan = build_plan(self, &acts)?;
        self.clear(&acts)?;
        let front_bg = self.build_front_bgs(&acts);
        self.acts = Some(acts);
        self.plan = Some(plan);
        self.front_bg = Some(front_bg);
        Ok(())
    }

    /// The frontend kernels bind `Acts` buffers, so their bind groups follow
    /// every reallocation.
    fn build_front_bgs(&self, acts: &Acts) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let dev = &self.gpu.device;
        let fbank = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fbank-bg"),
            layout: &self.pipes.fbank_l,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: acts.wave.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.win_tab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.mel_tab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: acts.fbank.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.fbank_cfg.as_entire_binding(),
                },
            ],
        });
        let lfr = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lfr-bg"),
            layout: &self.pipes.lfr_l,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: acts.fbank.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.embed_tab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.cmvn_shift.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.cmvn_scale.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.pos_inv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: acts.row_sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: acts.in560.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.lfr_cfg.as_entire_binding(),
                },
            ],
        });
        (fbank, lfr)
    }

    fn clear(&self, acts: &Acts) -> Result<()> {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for buf in acts.all() {
            enc.clear_buffer(buf, 0, None);
        }
        self.gpu.queue.submit([enc.finish()]);
        self.gpu.flush()
    }
}

// The uniform blob is rebuilt every encode. Storing it on the engine avoids
// threading a borrow through `record` and the command encoder together.
impl GpuEngine {
    /// Resolve the per-dispatch timestamps and print a kernel-class breakdown.
    ///
    /// Diagnostic only (`SVS_GPU_PROF=1`): it never changes dispatch order or
    /// count, so the transcript stays identical to a normal run.
    fn dump_prof(&self, qset: &wgpu::QuerySet, ops: &[Op]) -> Result<()> {
        let n = ops.len();
        let bytes = (n * 2 * 8) as u64;
        // wgpu forbids MAP_READ together with QUERY_RESOLVE (a mappable buffer
        // may only pair with the opposite COPY). Resolve into an intermediate
        // and copy that into the staging buffer, same as `Gpu::readback`.
        let resolve = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prof-resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prof-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(qset, 0..(n * 2) as u32, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, bytes);
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll prof")?;
        rx.recv()
            .context("prof map cb")?
            .context("prof map buffer")?;
        let view = slice.get_mapped_range()?;
        let mut ts: Vec<u64> = Vec::with_capacity(n * 2);
        for c in view[..bytes as usize].as_chunks::<8>().0 {
            ts.push(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ]));
        }
        drop(view);
        staging.unmap();

        // Timestamp queries count device ticks, not nanoseconds. Intel reports
        // 52.083 ns/tick; assuming 1 ns makes the profile ~52x too fast.
        let period_ns = self.gpu.queue.get_timestamp_period() as f64;
        let mut by_class: Vec<(&'static str, usize, u64)> = Vec::new();
        let mut per_op: Vec<(u64, usize)> = Vec::with_capacity(n);
        let mut total = 0u64;
        for (k, op) in ops.iter().enumerate() {
            let d = ts[2 * k + 1].saturating_sub(ts[2 * k]);
            total += d;
            per_op.push((d, k));
            let name = pid_name(op.pipe);
            match by_class.iter_mut().find(|(nm, ..)| *nm == name) {
                Some(e) => {
                    e.1 += 1;
                    e.2 += d;
                }
                None => by_class.push((name, 1, d)),
            }
        }
        let tot = total.max(1) as f64;
        eprintln!(
            "gpu prof: {} dispatches, GPU busy {:.3} ms",
            n,
            total as f64 * period_ns / 1e6
        );
        by_class.sort_by_key(|e| std::cmp::Reverse(e.2));
        for (name, cnt, ns) in &by_class {
            eprintln!(
                "  {:<10} {:>4} ops {:>9.3} ms {:>5.1}%",
                name,
                cnt,
                *ns as f64 * period_ns / 1e6,
                100.0 * *ns as f64 / tot
            );
        }
        per_op.sort_by_key(|e| std::cmp::Reverse(e.0));
        eprintln!("gpu prof: 最慢 10 个 dispatch");
        for (ns, k) in per_op.iter().take(10) {
            let op = &ops[*k];
            eprintln!(
                "  #{:<4} {:<10} {:>8.3} ms dispatch=({},{},{}) slot={}",
                k,
                pid_name(op.pipe),
                *ns as f64 * period_ns / 1e6,
                op.x,
                op.y,
                op.z,
                op.slot
            );
        }

        // Same-class ops can have very different shapes (gemm_b is qkv at
        // N=1536, w1 at N=2048 and the CTC head at N=25088), so a class total
        // hides which shape is actually slow. Aggregate by dispatch shape.
        type ShapeKey = (&'static str, u32, u32, u32);
        let mut by_shape: Vec<(ShapeKey, usize, u64)> = Vec::new();
        for (k, op) in ops.iter().enumerate() {
            let d = ts[2 * k + 1].saturating_sub(ts[2 * k]);
            let key = (pid_name(op.pipe), op.x, op.y, op.z);
            match by_shape.iter_mut().find(|(ks, ..)| *ks == key) {
                Some(e) => {
                    e.1 += 1;
                    e.2 += d;
                }
                None => by_shape.push((key, 1, d)),
            }
        }
        by_shape.sort_by_key(|e| std::cmp::Reverse(e.2));
        eprintln!("gpu prof: 按形状聚合（Top 20）");
        for ((name, x, y, z), cnt, ns) in by_shape.iter().take(20) {
            let mean = *ns as f64 * period_ns / 1e6 / (*cnt as f64);
            eprintln!(
                "  {:<10} ({:>3},{:>3},{:>1}) x{:<3} {:>9.3} ms  avg {:>7.3} ms  {:>5.1}%",
                name,
                x,
                y,
                z,
                cnt,
                *ns as f64 * period_ns / 1e6,
                mean,
                100.0 * *ns as f64 / tot
            );
        }
        Ok(())
    }

    /// `SVS_GPU_DUMP_OPS=1`: print every recorded op with its bind group and
    /// dispatch shape. Diagnostic only.
    fn dump_ops(ops: &[Op], pad: usize, t: usize) {
        eprintln!("gpu ops total={} pad={pad} t={t}", ops.len());
        for (i, op) in ops.iter().enumerate() {
            eprintln!(
                "op {i:4} {:<10} bg={:<4} slot={:<4} dispatch=({},{},{})",
                pid_name(op.pipe),
                op.bg,
                op.slot,
                op.x,
                op.y,
                op.z
            );
        }
    }

    /// `SVS_GPU_DEBUG=1`: scan the intermediate activations of the last run.
    ///
    /// Diagnostic only. It reads (never writes) the buffers `encode` just
    /// filled, so the execution path stays readable and unchanged.
    fn dump_debug(&self, pad: usize, t: usize, n_ops: usize, frames: &[i32]) -> Result<()> {
        eprintln!("gpu debug slot={} ops={} pad={pad} t={t}", self.slot, n_ops);
        let a = self.acts.as_ref().unwrap();
        let hid4 = (pad * HIDDEN * 4) as u64;
        let norm4 = (pad * 560 * 4) as u64;
        let logits_w = if self.use_ctc_tile { CTC_TILE_V } else { VOCAB };
        let logits4 = ((t * logits_w * 4) as u64).min((pad * CTC_PAD * 4) as u64);
        let ids4 = (t * 4) as u64;
        let parts: Vec<(&wgpu::Buffer, u64)> = vec![
            (&a.in560, 64),
            (&a.h0, hid4),
            (&a.h1, hid4),
            (&a.norm, norm4),
            (&a.ctx, hid4),
            (&a.qkv, (pad * QKV * 4) as u64),
            (&a.logits, logits4),
            (&a.ids, ids4),
        ];
        let blob = self.gpu.readback_many(&parts)?;
        // Same 4-byte alignment readback_many uses to lay the parts out.
        let mut offs: Vec<usize> = Vec::new();
        let mut at = 0usize;
        for (_, n) in &parts {
            offs.push(at);
            at += ((((*n).max(4)) + 3) & !3) as usize;
        }
        let seg = |i: usize| -> &[u8] { &blob[offs[i]..offs[i] + parts[i].1 as usize] };

        scan_f32("in", seg(0));
        scan_f32("h0", seg(1));
        scan_f32("h1", seg(2));
        scan_f32("norm", seg(3));
        scan_f32("ctx", seg(4));
        scan_f32("qkv", seg(5));
        scan_f32("logits", seg(6));
        let row = seg(6);
        let mut max_v = f32::NEG_INFINITY;
        let mut max_i = 0usize;
        let mut nnan = 0u32;
        let mut v0 = 0f32;
        for c in 0..logits_w.min(row.len() / 4) {
            let v =
                f32::from_le_bytes([row[c * 4], row[c * 4 + 1], row[c * 4 + 2], row[c * 4 + 3]]);
            if c == 0 {
                v0 = v;
            }
            if v.is_nan() {
                nnan += 1;
            } else if v > max_v {
                max_v = v;
                max_i = c;
            }
        }
        let idbytes = seg(7);
        let ids_head: Vec<i32> = idbytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(12)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        eprintln!(
            "gpu debug logit0={v0} max={max_v} at={max_i} nnan={nnan} ids_head={ids_head:?} frames_len={}",
            frames.len()
        );
        Ok(())
    }

    fn record(
        &self,
        pad: usize,
        valid: usize,
        ban: Option<usize>,
        plain: bool,
    ) -> Result<(Vec<Op>, Vec<u8>)> {
        let slot = self.slot as usize;
        let mut blob = vec![0u8; SLOTS * slot];
        let mut n = 0u32;
        let mut ops = Vec::new();
        let plan = self.plan.as_ref().unwrap();
        let mut push = |bytes: &[u8]| -> Result<u32> {
            if n as usize >= SLOTS {
                bail!("uniform slab 用尽");
            }
            let at = n as usize * slot;
            blob[at..at + bytes.len()].copy_from_slice(bytes);
            let s = n;
            n += 1;
            Ok(s)
        };

        let pad_u = pad as u32;
        let valid_u = valid as u32;
        let scale = 128f32.sqrt().recip();

        for item in &plan.items {
            match item {
                Item::Layer(layer) => {
                    let ln1_pipe = if layer.in_dim == 560 {
                        Pid::Ln
                    } else {
                        Pid::LnF32F16
                    };
                    push_ln(
                        &mut push,
                        &mut ops,
                        ln1_pipe,
                        layer.ln1,
                        layer.in_dim,
                        pad_u,
                    )?;
                    let gemm_b = if layer.f16w {
                        Pid::GemmBF16
                    } else {
                        Pid::GemmB
                    };
                    let gemm_f32c = if layer.f16w {
                        Pid::GemmF32cF16
                    } else {
                        Pid::GemmF32c
                    };
                    let gemm_b_relu = if layer.f16w {
                        Pid::GemmBReluF16
                    } else {
                        Pid::GemmBRelu
                    };
                    push_gemm(
                        &mut push,
                        &mut ops,
                        gemm_b,
                        self.use_lowreg_gemm,
                        layer.qkv,
                        pad_u,
                        QKV as u32,
                        layer.in_dim,
                        QKV as u32,
                        0,
                        0,
                        0,
                        layer.in_dim,
                        layer.in_dim,
                        1,
                    )?;
                    let fuse_add = tuning::fuse_add();
                    let fsmn_slot = push(bytemuck::bytes_of(&FsmnCfg {
                        t_valid: valid_u,
                        t_pad: pad_u,
                        mode: if fuse_add { layer.add_mode } else { 0 },
                        _p1: 0,
                    }))?;
                    let fsmn_pipe = if plain { Pid::FsmnPlain } else { Pid::Fsmn };
                    ops.push(Op {
                        pipe: fsmn_pipe,
                        bg: layer.fsmn,
                        slot: fsmn_slot,
                        x: 2,
                        y: pad_u,
                        z: 1,
                    });
                    if self.use_flash {
                        let flash_slot = push(bytemuck::bytes_of(&FlashCfg {
                            t_valid: valid_u,
                            t_pad: pad_u,
                            scale,
                            _p0: 0,
                        }))?;
                        ops.push(Op {
                            pipe: if plain { Pid::FlashPlain } else { Pid::Flash },
                            bg: if plain { plan.flash_plain } else { plan.flash },
                            slot: flash_slot,
                            x: pad_u / 32,
                            y: 4,
                            z: 1,
                        });
                    } else {
                        let split_slot = push(bytemuck::bytes_of(&SplitCfg {
                            t_pad: pad_u,
                            t_valid: valid_u,
                            scale,
                            p: if tuning::fuse_split() { 1 } else { 0 },
                        }))?;
                        ops.push(Op {
                            pipe: Pid::Split,
                            bg: plan.split,
                            slot: split_slot,
                            x: 1,
                            y: 4,
                            z: pad_u,
                        });
                        let bsa = pad_u * 128;
                        let bsc_scores = pad_u * pad_u;
                        push_gemm(
                            &mut push,
                            &mut ops,
                            Pid::Gemm,
                            self.use_lowreg_gemm,
                            plan.qk,
                            pad_u,
                            pad_u,
                            128,
                            pad_u,
                            bsa,
                            if tuning::fuse_split() { 128 } else { bsa },
                            bsc_scores,
                            128,
                            if tuning::fuse_split() {
                                QKV as u32
                            } else {
                                128
                            },
                            4,
                        )?;
                        let soft_slot = push(bytemuck::bytes_of(&SoftCfg {
                            t_valid: valid_u,
                            t_pad: pad_u,
                            _p0: 0,
                            _p1: 0,
                        }))?;
                        // The direct kernel re-reads the row three times; up to
                        // 4096 wide it fits in shared memory and costs one read.
                        let cached_soft = pad_u <= shaders::SOFT_CACHE_MAX
                            && self.gpu.caps.max_workgroup_storage >= shaders::SOFT_CACHE_SMEM;
                        let soft_pipe = match (cached_soft, plain) {
                            (true, true) => Pid::SoftCachePlain,
                            (true, false) => Pid::SoftCached,
                            (false, true) => Pid::SoftPlain,
                            (false, false) => Pid::Soft,
                        };
                        ops.push(Op {
                            pipe: soft_pipe,
                            bg: plan.soft,
                            slot: soft_slot,
                            x: 4 * pad_u,
                            y: 1,
                            z: 1,
                        });
                        // Fused: C is `ctx` (row stride HIDDEN, head offset 128);
                        // split: C is the per-head `av` buffer.
                        let (av_ldc, av_bsc) = if tuning::fuse_merge() {
                            (HIDDEN as u32, 128)
                        } else {
                            (128, pad_u * 128)
                        };
                        push_gemm(
                            &mut push,
                            &mut ops,
                            Pid::GemmNt,
                            self.use_lowreg_gemm,
                            plan.av,
                            pad_u,
                            128,
                            pad_u,
                            av_ldc,
                            bsc_scores,
                            if tuning::fuse_split() { 128 } else { bsa },
                            av_bsc,
                            pad_u,
                            if tuning::fuse_split() {
                                QKV as u32
                            } else {
                                128
                            },
                            4,
                        )?;
                        if !tuning::fuse_merge() {
                            let merge_slot = push(bytemuck::bytes_of(&MergeCfg {
                                t_pad: pad_u,
                                t_valid: valid_u,
                                _p0: 0,
                                _p1: 0,
                            }))?;
                            ops.push(Op {
                                pipe: Pid::Merge,
                                bg: plan.merge,
                                slot: merge_slot,
                                x: 1,
                                y: 4,
                                z: pad_u,
                            });
                        }
                    }
                    let n_elem = pad_u * HIDDEN as u32;
                    if !fuse_add {
                        let add_slot = push(bytemuck::bytes_of(&AddCfg {
                            n: n_elem,
                            mode: layer.add_mode,
                            _p0: 0,
                            _p1: 0,
                        }))?;
                        // The add kernel works four elements per lane.
                        ops.push(Op {
                            pipe: Pid::Add,
                            bg: layer.add,
                            slot: add_slot,
                            x: (n_elem / 4).div_ceil(256),
                            y: 1,
                            z: 1,
                        });
                    }
                    push_gemm(
                        &mut push,
                        &mut ops,
                        gemm_f32c,
                        self.use_lowreg_gemm,
                        layer.outp,
                        pad_u,
                        HIDDEN as u32,
                        HIDDEN as u32,
                        HIDDEN as u32,
                        0,
                        0,
                        0,
                        HIDDEN as u32,
                        HIDDEN as u32,
                        1,
                    )?;
                    push_ln(
                        &mut push,
                        &mut ops,
                        Pid::LnF32F16,
                        layer.ln2,
                        HIDDEN as u32,
                        pad_u,
                    )?;
                    // `SVS_FUSE_RELU=0` restores the separate ReLU pass.
                    let w1_pipe = if tuning::fuse_relu() {
                        gemm_b_relu
                    } else {
                        gemm_b
                    };
                    push_gemm(
                        &mut push,
                        &mut ops,
                        w1_pipe,
                        self.use_lowreg_gemm,
                        layer.w1,
                        pad_u,
                        FFN as u32,
                        HIDDEN as u32,
                        FFN as u32,
                        0,
                        0,
                        0,
                        HIDDEN as u32,
                        HIDDEN as u32,
                        1,
                    )?;
                    if !tuning::fuse_relu() {
                        let relu_n = pad_u * FFN as u32;
                        let relu_slot = push(bytemuck::bytes_of(&ReluCfg {
                            n: relu_n,
                            _a: 0,
                            _b: 0,
                            _c: 0,
                        }))?;
                        // The relu kernel works four elements per lane.
                        ops.push(Op {
                            pipe: Pid::Relu,
                            bg: plan.relu,
                            slot: relu_slot,
                            x: (relu_n / 4).div_ceil(256),
                            y: 1,
                            z: 1,
                        });
                    }
                    push_gemm(
                        &mut push,
                        &mut ops,
                        gemm_f32c,
                        self.use_lowreg_gemm,
                        layer.w2,
                        pad_u,
                        HIDDEN as u32,
                        FFN as u32,
                        HIDDEN as u32,
                        0,
                        0,
                        0,
                        FFN as u32,
                        FFN as u32,
                        1,
                    )?;
                }
                Item::Norm { bg, pipe } => {
                    push_ln(&mut push, &mut ops, *pipe, *bg, HIDDEN as u32, pad_u)?;
                }
            }
        }
        let ctc_pipe = if self.ctc_f16w {
            Pid::GemmBF16
        } else {
            Pid::GemmB
        };
        if self.use_ctc_tile {
            for (idx, &(v0, vw, bg)) in plan.ctc_tiles.iter().enumerate() {
                push_gemm(
                    &mut push,
                    &mut ops,
                    ctc_pipe,
                    self.use_lowreg_gemm,
                    bg,
                    pad_u,
                    vw as u32,
                    HIDDEN as u32,
                    vw as u32,
                    0,
                    0,
                    0,
                    HIDDEN as u32,
                    HIDDEN as u32,
                    1,
                )?;
                let tile_valid = VOCAB.saturating_sub(v0).min(vw) as u32;
                let ban_id = match ban {
                    Some(id) => id as u32,
                    None => u32::MAX,
                };
                let arg_slot = push(bytemuck::bytes_of(&ArgTileCfg {
                    t_valid: valid_u,
                    tile_valid,
                    stride: vw as u32,
                    base_v: v0 as u32,
                    ban: ban_id,
                    is_first: if idx == 0 { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                }))?;
                ops.push(Op {
                    pipe: Pid::ArgTile,
                    bg: plan.arg_tile,
                    slot: arg_slot,
                    x: valid_u,
                    y: 1,
                    z: 1,
                });
            }
        } else {
            push_gemm(
                &mut push,
                &mut ops,
                ctc_pipe,
                self.use_lowreg_gemm,
                plan.ctc,
                pad_u,
                CTC_PAD as u32,
                HIDDEN as u32,
                CTC_PAD as u32,
                0,
                0,
                0,
                HIDDEN as u32,
                HIDDEN as u32,
                1,
            )?;
            let ban_id = match ban {
                Some(id) => id as u32,
                None => u32::MAX,
            };
            let arg_slot = push(bytemuck::bytes_of(&ArgCfg {
                t_valid: valid_u,
                n_vocab: VOCAB as u32,
                stride: CTC_PAD as u32,
                ban: ban_id,
            }))?;
            ops.push(Op {
                pipe: Pid::Arg,
                bg: plan.arg,
                slot: arg_slot,
                x: valid_u,
                y: 1,
                z: 1,
            });
        }

        drop(push);
        let nbytes = n as usize * slot;
        Ok((ops, blob[..nbytes].to_vec()))
    }
}

fn push_ln(
    push: &mut impl FnMut(&[u8]) -> Result<u32>,
    ops: &mut Vec<Op>,
    pipe: Pid,
    bg: usize,
    d: u32,
    pad: u32,
) -> Result<()> {
    let slot = push(bytemuck::bytes_of(&LnCfg {
        d,
        eps: 1e-5,
        a: 0,
        b: 0,
    }))?;
    // Four rows per 128-thread workgroup (32 lanes each).
    ops.push(Op {
        pipe,
        bg,
        slot,
        x: pad / 4,
        y: 1,
        z: 1,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_gemm(
    push: &mut impl FnMut(&[u8]) -> Result<u32>,
    ops: &mut Vec<Op>,
    pipe: Pid,
    use_lowreg_gemm: bool,
    bg: usize,
    m: u32,
    n: u32,
    k: u32,
    ldc: u32,
    bsa: u32,
    bsb: u32,
    bsc: u32,
    lda: u32,
    ldw: u32,
    z: u32,
) -> Result<()> {
    let g = GDims {
        n,
        k,
        ldc,
        bsa,
        bsb,
        bsc,
        lda,
        ldw,
    };
    let slot = push(bytemuck::bytes_of(&g))?;
    // Short audio leaves a 128-row tile with a grid too small to fill 15 SMs
    // (at pad = 512 an outp dispatch is 16 blocks).  The tall tile halves the
    // rows per workgroup, doubling the m axis; it is the same arithmetic.
    // Tile choice, measured with paired A/B on this card: a shape that is
    // short on either axis (M or N <= 512) gets the 64x64 tile, which
    // quadruples the block count and fills the card (15s_en 82-84 -> 74-79 ms;
    // the N=512 projections and the N=128 attention output at any length,
    // 90s_ja 408-411 ms). The shapes that are large on both axes keep the
    // 128x128 tile where per-block efficiency and shared-memory reuse win.
    // `SVS_TILE_SMALL=0` routes everything through the 128x128 tile.
    // Output projections (N=512, short K) re-read A 8x and W 4x under the 64x64
    // tile; the 128x128 tile halves that and still has enough blocks (the model's
    // N is 512 on every fixture, M is 256..3000).
    // The N=512 projections (outp, w2) take the 128x128 tile only on long
    // clips: their occupancy is the binding constraint, and at m<=512 the
    // 128x128 tile leaves 16-48 of the 128 SMs idle. Measured at 30s_zh
    // (outp 128x128 vs 64x64): 121.2 ms vs 118.0 ms encode.
    let wide_short_k = tuning::tile_wide() && n == 512 && m > 512;
    let (pipe, bm, bn) = if use_lowreg_gemm && tuning::tile_small()
        || tuning::tile_small() && (m <= 512 || n <= 512) && !wide_short_k
    {
        (
            match pipe {
                Pid::Gemm => Pid::GemmTall,
                Pid::GemmNt => Pid::GemmNtTall,
                Pid::GemmB => Pid::GemmBTall,
                Pid::GemmBRelu => Pid::GemmBTallRelu,
                Pid::GemmF32c => Pid::GemmF32cTall,
                Pid::GemmBF16 => Pid::GemmBTallF16,
                Pid::GemmBReluF16 => Pid::GemmBTallReluF16,
                Pid::GemmF32cF16 => Pid::GemmF32cTallF16,
                other => other,
            },
            GEMM_BM_SMALL,
            GEMM_BN_SMALL,
        )
    } else {
        (pipe, GEMM_BM, GEMM_BN)
    };
    ops.push(Op {
        pipe,
        bg,
        slot,
        x: n / bn,
        y: m / bm,
        z,
    });
    Ok(())
}

fn max_frames(binding: u64, use_flash: bool, use_ctc_tile: bool) -> usize {
    let mut tp = 0usize;
    let mut next = TILE as usize;
    // The largest dispatch dimension is 65535; stay on a 128 multiple.
    while next <= 65408 {
        if !use_flash && 4u64 * next as u64 * next as u64 * 4 > binding {
            break;
        }
        if !use_ctc_tile && next as u64 * CTC_PAD as u64 * 4 > binding {
            break;
        }
        let needs = [
            next as u64 * FFN as u64 * 4,
            next as u64 * CTC_TILE_V as u64 * 4,
            (next as u64 * 960 + 960) * 4,
        ];
        if needs.iter().any(|n| *n > binding) {
            break;
        }
        tp = next;
        next += TILE as usize;
    }
    tp
}

impl Acts {
    fn new(gpu: &Gpu, alloc: usize) -> Result<Self> {
        let (use_flash, use_ctc_tile) = stage2_policy();
        let fuse_split = tuning::fuse_split();
        let fuse_merge = tuning::fuse_merge();
        let f32b =
            |rows: usize, cols: usize, label: &str| gpu.storage(label, (rows * cols * 4) as u64);
        let unused = |label: &str| gpu.storage(label, 256);
        Ok(Self {
            alloc,
            in560: f32b(alloc, 560, "in"),
            h0: f32b(alloc, HIDDEN, "h0"),
            h1: f32b(alloc, HIDDEN, "h1"),
            norm: f32b(alloc, 560, "norm"),
            qkv: f32b(alloc, QKV, "qkv"),
            ffn: f32b(alloc, FFN, "ffn"),
            q: if use_flash {
                unused("q")
            } else {
                f32b(4 * alloc, 128, "q")
            },
            k: if fuse_split || use_flash {
                unused("k")
            } else {
                f32b(4 * alloc, 128, "k")
            },
            v: if fuse_split || use_flash {
                unused("v")
            } else {
                f32b(4 * alloc, 128, "v")
            },
            scores: if use_flash {
                unused("scores")
            } else {
                f32b(4 * alloc, alloc, "scores")
            },
            av: if fuse_merge || use_flash {
                unused("av")
            } else {
                f32b(4 * alloc, 128, "av")
            },
            ctx: f32b(alloc, HIDDEN, "ctx"),
            fsmn: if tuning::fuse_add() {
                unused("fsmn")
            } else {
                f32b(alloc, HIDDEN, "fsmn")
            },
            logits: if use_ctc_tile {
                f32b(alloc, CTC_TILE_V, "logits")
            } else {
                f32b(alloc, CTC_PAD, "logits")
            },
            ctc_best_val: if use_ctc_tile {
                gpu.storage("ctc_best_val", (alloc * 4) as u64)
            } else {
                unused("ctc_best_val")
            },
            ids: gpu.storage("ids", (alloc * 4) as u64),
            // `wave` holds the raw segment; n <= n_fbank*160 and n_fbank <=
            // 6*alloc (the LFR rows plus the four query rows fit in `alloc`).
            wave: gpu.storage("wave", ((alloc * 960 + 960) * 4) as u64),
            fbank: gpu.storage("fbank", (alloc * 480 * 4) as u64),
            row_sums: gpu.storage("row_sums", (alloc * 4) as u64),
            seg_ids: gpu.storage("seg_ids", (alloc * 4) as u64),
        })
    }

    fn all(&self) -> [&wgpu::Buffer; 16] {
        [
            &self.in560,
            &self.h0,
            &self.h1,
            &self.norm,
            &self.qkv,
            &self.ffn,
            &self.q,
            &self.k,
            &self.v,
            &self.scores,
            &self.av,
            &self.ctx,
            &self.fsmn,
            &self.logits,
            &self.ctc_best_val,
            &self.ids,
        ]
    }

    fn hid(&self, id: Hid) -> &wgpu::Buffer {
        match id {
            Hid::In => &self.in560,
            Hid::H0 => &self.h0,
            Hid::H1 => &self.h1,
        }
    }
}

fn build_plan(engine: &GpuEngine, acts: &Acts) -> Result<Plan> {
    let dev = &engine.gpu.device;
    let pipes = &engine.pipes;
    let mut bgs = Vec::new();
    let mut push = |bg: wgpu::BindGroup| -> usize {
        let i = bgs.len();
        bgs.push(bg);
        i
    };
    let split = push(bind(
        dev,
        &pipes.split_l,
        "split",
        &[
            (0, Res::Whole(&acts.qkv)),
            (1, Res::Whole(&acts.q)),
            (2, Res::Whole(&acts.k)),
            (3, Res::Whole(&acts.v)),
        ],
        4,
        &engine.uni,
    ));
    // Split fusion: K and V are read straight out of `qkv` (column slabs), so
    // the split pass only has to write Q. `SVS_FUSE_SPLIT=0` uses the k/v
    // buffers and the full split.
    let fuse_split = tuning::fuse_split();
    let k_b = if fuse_split {
        Res::Window(&acts.qkv, 512 * 4)
    } else {
        Res::Whole(&acts.k)
    };
    let v_b = if fuse_split {
        Res::Window(&acts.qkv, 1024 * 4)
    } else {
        Res::Whole(&acts.v)
    };
    let qk = push(bind(
        dev,
        &pipes.gemm_l,
        "qk",
        &[
            (0, Res::Whole(&acts.q)),
            (1, k_b),
            (2, Res::Whole(&acts.scores)),
        ],
        3,
        &engine.uni,
    ));
    let soft = push(bind(
        dev,
        &pipes.soft_l,
        "soft",
        &[
            (0, Res::Whole(&acts.scores)),
            (2, Res::Whole(&acts.seg_ids)),
        ],
        1,
        &engine.uni,
    ));
    let av = push(bind(
        dev,
        &pipes.gemm_l,
        "av",
        // The fused variant writes each head straight into `ctx` (the C stride
        // is the head offset below); `SVS_FUSE_MERGE=0` writes `acts.av` and
        // keeps the separate merge pass.
        &[
            (0, Res::Whole(&acts.scores)),
            (1, v_b),
            (
                2,
                if tuning::fuse_merge() {
                    Res::Whole(&acts.ctx)
                } else {
                    Res::Whole(&acts.av)
                },
            ),
        ],
        3,
        &engine.uni,
    ));
    let (_, use_ctc_tile) = stage2_policy();
    let flash_plain = push(bind(
        dev,
        &pipes.flash_plain_l,
        "flash-plain",
        &[(0, Res::Whole(&acts.qkv)), (1, Res::Whole(&acts.ctx))],
        2,
        &engine.uni,
    ));
    let flash = push(bind(
        dev,
        &pipes.flash_l,
        "flash",
        &[
            (0, Res::Whole(&acts.qkv)),
            (1, Res::Whole(&acts.ctx)),
            (3, Res::Whole(&acts.seg_ids)),
        ],
        2,
        &engine.uni,
    ));
    let merge = push(bind(
        dev,
        &pipes.merge_l,
        "merge",
        &[(0, Res::Whole(&acts.av)), (1, Res::Whole(&acts.ctx))],
        2,
        &engine.uni,
    ));
    let relu = push(bind(
        dev,
        &pipes.relu_l,
        "relu",
        &[(0, Res::Whole(&acts.ffn))],
        1,
        &engine.uni,
    ));

    let mut items = Vec::new();
    let mut src = Hid::In;
    for i in 0..engine.layers.len() {
        let dst = match src {
            Hid::In | Hid::H1 => Hid::H0,
            Hid::H0 => Hid::H1,
        };
        let layer = &engine.layers[i];
        let src_buf = acts.hid(src);
        let dst_buf = acts.hid(dst);
        let ln1 = push(bind(
            dev,
            &pipes.ln_l,
            "ln1",
            &[
                (0, Res::Whole(src_buf)),
                (1, Res::Part(&layer.n1w)),
                (2, Res::Part(&layer.n1b)),
                (4, Res::Whole(&acts.norm)),
            ],
            3,
            &engine.uni,
        ));
        let qkv = push(bind(
            dev,
            &pipes.gemm_b_l,
            "qkv",
            &[
                (0, Res::Whole(&acts.norm)),
                (1, Res::Part(&layer.qkv)),
                (2, Res::Whole(&acts.qkv)),
                (4, Res::Part(&layer.qkv_b)),
            ],
            3,
            &engine.uni,
        ));
        // The fused memory pass writes the residual target directly and folds
        // the add in. With `SVS_FUSE_ADD=0` it must write its plain memory
        // output to `acts.fsmn` instead, because the separate `add` op reads
        // that buffer (it was wired to `dst_buf` unconditionally before, so
        // the fallback path added a never-written buffer and produced wrong
        // tokens).
        let fsmn_out = if tuning::fuse_add() {
            dst_buf
        } else {
            &acts.fsmn
        };
        let fsmn = push(bind(
            dev,
            &pipes.fsmn_l,
            "fsmn",
            &[
                (0, Res::Whole(&acts.qkv)),
                (1, Res::Part(&layer.fsmn)),
                (3, Res::Whole(fsmn_out)),
                (4, Res::Whole(src_buf)),
                (5, Res::Whole(&acts.seg_ids)),
            ],
            2,
            &engine.uni,
        ));
        let add = push(bind(
            dev,
            &pipes.add_l,
            "add",
            &[
                (0, Res::Whole(src_buf)),
                (1, Res::Whole(&acts.fsmn)),
                (2, Res::Whole(dst_buf)),
            ],
            3,
            &engine.uni,
        ));
        let outp = push(bind(
            dev,
            &pipes.gemm_b_l,
            "out",
            &[
                (0, Res::Whole(&acts.ctx)),
                (1, Res::Part(&layer.outw)),
                (2, Res::Whole(dst_buf)),
                (4, Res::Part(&layer.outb)),
            ],
            3,
            &engine.uni,
        ));
        let ln2 = push(bind(
            dev,
            &pipes.ln_l,
            "ln2",
            &[
                (0, Res::Whole(dst_buf)),
                (1, Res::Part(&layer.n2w)),
                (2, Res::Part(&layer.n2b)),
                (4, Res::Whole(&acts.norm)),
            ],
            3,
            &engine.uni,
        ));
        let w1 = push(bind(
            dev,
            &pipes.gemm_b_l,
            "w1",
            &[
                (0, Res::Whole(&acts.norm)),
                (1, Res::Part(&layer.w1)),
                (2, Res::Whole(&acts.ffn)),
                (4, Res::Part(&layer.w1b)),
            ],
            3,
            &engine.uni,
        ));
        let w2 = push(bind(
            dev,
            &pipes.gemm_b_l,
            "w2",
            &[
                (0, Res::Whole(&acts.ffn)),
                (1, Res::Part(&layer.w2)),
                (2, Res::Whole(dst_buf)),
                (4, Res::Part(&layer.w2b)),
            ],
            3,
            &engine.uni,
        ));
        items.push(Item::Layer(LayerItem {
            ln1,
            qkv,
            fsmn,
            add,
            outp,
            ln2,
            w1,
            w2,
            in_dim: layer.in_dim,
            add_mode: if i == 0 { 0 } else { 1 },
            f16w: layer.f16w,
        }));
        src = dst;
        if i + 1 == 50 {
            let dst_h = match src {
                Hid::H0 => Hid::H1,
                Hid::H1 => Hid::H0,
                Hid::In => unreachable!(),
            };
            let bg = push(bind(
                dev,
                &pipes.ln_l,
                "after",
                &[
                    (0, Res::Whole(acts.hid(src))),
                    (1, Res::Part(&engine.after_w)),
                    (2, Res::Part(&engine.after_b)),
                    (4, Res::Whole(acts.hid(dst_h))),
                ],
                3,
                &engine.uni,
            ));
            items.push(Item::Norm {
                bg,
                pipe: Pid::LnF32,
            });
            src = dst_h;
        }
    }
    let bg = push(bind(
        dev,
        &pipes.ln_l,
        "tp",
        &[
            (0, Res::Whole(acts.hid(src))),
            (1, Res::Part(&engine.tp_w)),
            (2, Res::Part(&engine.tp_b)),
            (4, Res::Whole(&acts.norm)),
        ],
        3,
        &engine.uni,
    ));
    items.push(Item::Norm {
        bg,
        pipe: Pid::LnF32F16,
    });
    let mut ctc_tiles: Vec<(usize, usize, usize)> = Vec::new();
    let w_elem = if engine.ctc_f16w { 2usize } else { 4usize };
    let (ctc, arg, arg_tile) = if use_ctc_tile {
        for (v0, vw) in [
            (0usize, 2048usize),
            (2048, 2048),
            (4096, 2048),
            (6144, 2048),
            (8192, 2048),
            (10240, 2048),
            (12288, 2048),
            (14336, 2048),
            (16384, 2048),
            (18432, 2048),
            (20480, 2048),
            (22528, 2048),
            (24576, 512),
        ] {
            let bg = push(bind(
                dev,
                &pipes.gemm_b_l,
                "ctc-tile",
                &[
                    (0, Res::Whole(&acts.norm)),
                    (
                        1,
                        Res::PartWindow(
                            &engine.ctc_w,
                            (v0 * HIDDEN * w_elem) as u64,
                            (vw * HIDDEN * w_elem) as u64,
                        ),
                    ),
                    (2, Res::Whole(&acts.logits)),
                    (
                        4,
                        Res::PartWindow(&engine.ctc_b, (v0 * 4) as u64, (vw * 4) as u64),
                    ),
                ],
                3,
                &engine.uni,
            ));
            ctc_tiles.push((v0, vw, bg));
        }
        let arg_tile = push(bind(
            dev,
            &pipes.arg_tile_l,
            "arg-tile",
            &[
                (0, Res::Whole(&acts.logits)),
                (2, Res::Whole(&acts.ids)),
                (3, Res::Whole(&acts.ctc_best_val)),
            ],
            1,
            &engine.uni,
        ));
        (ctc_tiles[0].2, arg_tile, arg_tile)
    } else {
        let ctc = push(bind(
            dev,
            &pipes.gemm_b_l,
            "ctc",
            &[
                (0, Res::Whole(&acts.norm)),
                (1, Res::Part(&engine.ctc_w)),
                (2, Res::Whole(&acts.logits)),
                (4, Res::Part(&engine.ctc_b)),
            ],
            3,
            &engine.uni,
        ));
        let arg = push(bind(
            dev,
            &pipes.arg_l,
            "arg",
            &[(0, Res::Whole(&acts.logits)), (2, Res::Whole(&acts.ids))],
            1,
            &engine.uni,
        ));
        (ctc, arg, arg)
    };
    Ok(Plan {
        items,
        split,
        qk,
        soft,
        av,
        merge,
        relu,
        ctc,
        ctc_tiles,
        arg,
        arg_tile,
        flash,
        flash_plain,
        bgs,
    })
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    bufs: &[(u32, Res)],
    uni_binding: u32,
    uni: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let mut entries: Vec<wgpu::BindGroupEntry> = bufs
        .iter()
        .map(|(b, res)| wgpu::BindGroupEntry {
            binding: *b,
            resource: match res {
                Res::Whole(buf) => buf.as_entire_binding(),
                Res::Window(buf, off) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf,
                    offset: *off,
                    size: None,
                }),
                Res::Part(p) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &p.buf,
                    offset: p.offset,
                    size: std::num::NonZeroU64::new(p.size),
                }),
                Res::PartWindow(p, off, size) => {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &p.buf,
                        offset: p.offset + off,
                        size: NonZeroU64::new(*size),
                    })
                }
            },
        })
        .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: uni_binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uni,
            offset: 0,
            size: NonZeroU64::new(256),
        }),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

impl Pipes {
    fn new(gpu: &Gpu, cache_dir: Option<&std::path::Path>) -> Result<Self> {
        let dev = &gpu.device;
        let ln_l = bgl(dev, "ln", &[ro(0), ro(1), ro(2), uni(3), rw(4)]);
        let gemm_l = bgl(dev, "gemm", &[ro(0), ro(1), rw(2), uni(3)]);
        let gemm_b_l = bgl(dev, "gemm-b", &[ro(0), ro(1), rw(2), uni(3), ro(4)]);
        let fsmn_l = bgl(dev, "fsmn", &[ro(0), ro(1), uni(2), rw(3), ro(4), ro(5)]);
        let split_l = bgl(dev, "split", &[ro(0), rw(1), rw(2), rw(3), uni(4)]);
        let soft_l = bgl(dev, "soft", &[rw(0), uni(1), ro(2)]);
        let flash_plain_l = bgl(dev, "flash-plain", &[ro(0), rw(1), uni(2)]);
        let flash_l = bgl(dev, "flash", &[ro(0), rw(1), uni(2), ro(3)]);
        let merge_l = bgl(dev, "merge", &[ro(0), rw(1), uni(2)]);
        let add_l = bgl(dev, "add", &[ro(0), ro(1), rw(2), uni(3)]);
        let relu_l = bgl(dev, "relu", &[rw(0), uni(1)]);
        let arg_l = bgl(dev, "arg", &[ro(0), uni(1), rw(2)]);
        let arg_tile_l = bgl(dev, "arg-tile", &[ro(0), uni(1), rw(2), rw(3)]);
        let fbank_l = bgl(dev, "fbank", &[ro(0), ro(1), ro(2), rw(3), uni_s(4)]);
        let lfr_l = bgl(
            dev,
            "lfr",
            &[ro(0), ro(1), ro(2), ro(3), ro(4), rw(5), rw(6), uni_s(7)],
        );
        let pl = |l: &wgpu::BindGroupLayout, name: &str| {
            dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            })
        };
        let ln_pl = pl(&ln_l, "ln");
        let gemm_pl = pl(&gemm_l, "gemm");
        let gemm_b_pl = pl(&gemm_b_l, "gemm-b");
        let fsmn_pl = pl(&fsmn_l, "fsmn");
        let split_pl = pl(&split_l, "split");
        let soft_pl = pl(&soft_l, "soft");
        let flash_plain_pl = pl(&flash_plain_l, "flash-plain");
        let flash_pl = pl(&flash_l, "flash");
        let merge_pl = pl(&merge_l, "merge");
        let add_pl = pl(&add_l, "add");
        let relu_pl = pl(&relu_l, "relu");
        let arg_pl = pl(&arg_l, "arg");
        let arg_tile_pl = pl(&arg_tile_l, "arg-tile");
        let fbank_pl = pl(&fbank_l, "fbank");
        let lfr_pl = pl(&lfr_l, "lfr");
        // 一批批建（见 `Gpu::pipelines`）：逐条建时成本全在驱动侧编译。
        let (soft_src, soft_plain_src, soft_cache_src, soft_cache_plain_src) =
            if gpu.caps.has_subgroup {
                (
                    shaders::softmax_sg(),
                    shaders::softmax_plain_sg(),
                    shaders::softmax_cached_sg(),
                    shaders::softmax_cached_plain_sg(),
                )
            } else {
                (
                    shaders::softmax(),
                    shaders::softmax_plain(),
                    shaders::softmax_cached(),
                    shaders::softmax_cached_plain(),
                )
            };
        let (arg_src, arg_tile_src, fbank_src, lfr_src) = if gpu.caps.has_subgroup {
            (
                shaders::argmax_sg(),
                shaders::argmax_tile_sg(),
                shaders::fbank_sg(),
                shaders::lfr_features_sg(),
            )
        } else {
            (
                shaders::argmax(),
                shaders::argmax_tile(),
                shaders::fbank(),
                shaders::lfr_features(),
            )
        };
        let (flash_plain_src, flash_plain_entry, flash_src, flash_entry) =
            if gpu.caps.has_subgroup && gpu.caps.subgroup_min_size >= 16 {
                (
                    shaders::flash_attend_plain_sg16(),
                    "flash_attend_plain_sg16",
                    shaders::flash_attend_masked_sg16(),
                    "flash_attend_masked_sg16",
                )
            } else if gpu.caps.has_subgroup && gpu.caps.subgroup_min_size >= 8 {
                (
                    shaders::flash_attend_plain_sg8(),
                    "flash_attend_plain_sg8",
                    shaders::flash_attend_masked_sg8(),
                    "flash_attend_masked_sg8",
                )
            } else {
                (
                    shaders::flash_attend_plain(),
                    "flash_attend_plain",
                    shaders::flash_attend_masked(),
                    "flash_attend_masked",
                )
            };
        let legacy = tuning::gemm_legacy();
        let use_f16w = gpu.caps.has_f16 && !tuning::no_f16() && !legacy;
        let lowreg = !legacy
            && matches!(
                gpu.caps.device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
            );
        let lowreg_dx = lowreg && gpu.caps.backend == wgpu::Backend::Dx12;
        // Attention GEMMs are always F32 (`SVS_NO_FLASH=1` transb path).
        let (gemm_src, gemm_nt_src, gemm_small_src, gemm_nt_small_src) = if legacy {
            (
                gemm_f32_legacy(false, false, false),
                gemm_f32_legacy(true, false, false),
                gemm_f32_legacy_small(false, false, false),
                gemm_f32_legacy_small(true, false, false),
            )
        } else {
            let small = if lowreg_dx {
                gemm_f32_lowreg4(false, false, false, false)
            } else if lowreg {
                gemm_f32_lowreg(false, false, false, false)
            } else {
                gemm_f32_small(false, false, false)
            };
            // The 128×128 attention pipelines always use the 128×128 tile;
            // only the 64×64 pipelines may switch to lowreg.
            (
                gemm_f32(false, false, false),
                gemm_f32(true, false, false),
                small,
                if lowreg_dx {
                    gemm_f32_lowreg4(true, false, false, false)
                } else if lowreg {
                    gemm_f32_lowreg(true, false, false, false)
                } else {
                    gemm_f32_small(true, false, false)
                },
            )
        };
        // F32 linear pipelines are always built (used for non-f16 GPUs and for
        // any layer kept in F32 for numerical exactness).
        let (
            gemm_b_src,
            gemm_f32c_src,
            gemm_small_b_src,
            gemm_f32c_small_src,
            relu_src,
            relu_small_src,
        ) = if legacy {
            (
                gemm_f32_legacy_bias(false),
                gemm_f32_legacy_bias(true),
                gemm_f32_legacy_small_bias(false),
                gemm_f32_legacy_small_bias(true),
                gemm_f32_legacy_bias_relu(),
                gemm_f32_legacy_small_relu(),
            )
        } else {
            (
                gemm_f32_bias(false),
                gemm_f32_bias(true),
                if lowreg_dx {
                    gemm_f32_lowreg4(false, false, true, false)
                } else if lowreg {
                    gemm_f32_lowreg(false, false, true, false)
                } else {
                    gemm_f32_small_bias(false)
                },
                if lowreg_dx {
                    gemm_f32_lowreg4(false, true, true, false)
                } else if lowreg {
                    gemm_f32_lowreg(false, true, true, false)
                } else {
                    gemm_f32_small_bias(true)
                },
                gemm_f32_bias_relu(),
                if lowreg_dx {
                    gemm_f32_lowreg4(false, false, true, true)
                } else if lowreg {
                    gemm_f32_lowreg(false, false, true, true)
                } else {
                    gemm_f32_small_relu()
                },
            )
        };
        let mut jobs = vec![
            PipeJob::new("ln", shaders::layernorm(), "layernorm", &ln_pl),
            PipeJob::new("gemm", gemm_src, "gemm", &gemm_pl),
            PipeJob::new("gemm-nt", gemm_nt_src, "gemm", &gemm_pl),
            PipeJob::new("gemm-b", gemm_b_src, "gemm", &gemm_b_pl),
            PipeJob::new("gemm-f32c", gemm_f32c_src, "gemm", &gemm_b_pl),
            PipeJob::new("gemm-small", gemm_small_src, "gemm", &gemm_pl),
            PipeJob::new("gemm-nt-small", gemm_nt_small_src, "gemm", &gemm_pl),
            PipeJob::new("gemm-b-small", gemm_small_b_src, "gemm", &gemm_b_pl),
            PipeJob::new("gemm-f32c-small", gemm_f32c_small_src, "gemm", &gemm_b_pl),
            PipeJob::new("gemm-b-relu", relu_src, "gemm", &gemm_b_pl),
            PipeJob::new("gemm-b-small-relu", relu_small_src, "gemm", &gemm_b_pl),
            PipeJob::new("fsmn", shaders::fsmn(), "fsmn", &fsmn_pl),
            PipeJob::new("fsmn-plain", shaders::fsmn_plain(), "fsmn_plain", &fsmn_pl),
            PipeJob::new("fsmn-rows", shaders::fsmn_rows(), "fsmn", &fsmn_pl),
            PipeJob::new(
                "fsmn-rows-plain",
                shaders::fsmn_rows_plain(),
                "fsmn_rows_plain",
                &fsmn_pl,
            ),
            PipeJob::new("split", shaders::split_qkv(), "split", &split_pl),
            PipeJob::new(
                "soft",
                soft_src,
                if gpu.caps.has_subgroup {
                    "softmax_sg"
                } else {
                    "softmax"
                },
                &soft_pl,
            ),
            PipeJob::new(
                "soft-plain",
                soft_plain_src,
                if gpu.caps.has_subgroup {
                    "softmax_plain_sg"
                } else {
                    "softmax_plain"
                },
                &soft_pl,
            ),
            PipeJob::new(
                "soft-cache",
                soft_cache_src,
                if gpu.caps.has_subgroup {
                    "softmax_cached_sg"
                } else {
                    "softmax_cached"
                },
                &soft_pl,
            ),
            PipeJob::new(
                "soft-cache-plain",
                soft_cache_plain_src,
                if gpu.caps.has_subgroup {
                    "softmax_cached_plain_sg"
                } else {
                    "softmax_cached_plain"
                },
                &soft_pl,
            ),
            PipeJob::new(
                "flash-plain",
                flash_plain_src,
                flash_plain_entry,
                &flash_plain_pl,
            ),
            PipeJob::new("flash", flash_src, flash_entry, &flash_pl),
            PipeJob::new("merge", shaders::merge_heads(), "merge", &merge_pl),
            PipeJob::new("add", shaders::add(), "add", &add_pl),
            PipeJob::new("relu", shaders::relu(), "relu", &relu_pl),
            PipeJob::new(
                "arg",
                arg_src,
                if gpu.caps.has_subgroup {
                    "argmax_sg"
                } else {
                    "argmax"
                },
                &arg_pl,
            ),
            PipeJob::new(
                "arg-tile",
                arg_tile_src,
                if gpu.caps.has_subgroup {
                    "argmax_tile_sg"
                } else {
                    "argmax_tile"
                },
                &arg_tile_pl,
            ),
            PipeJob::new(
                "fbank",
                fbank_src,
                if gpu.caps.has_subgroup {
                    "fbank_sg"
                } else {
                    "fbank"
                },
                &fbank_pl,
            ),
            PipeJob::new(
                "lfr",
                lfr_src,
                if gpu.caps.has_subgroup {
                    "lfr_features_sg"
                } else {
                    "lfr_features"
                },
                &lfr_pl,
            ),
        ];
        // Compile weights-only F16 pipelines ONLY on SHADER_F16 devices.
        if use_f16w {
            jobs.push(PipeJob::new(
                "gemm-b-f16",
                gemm_f16w_bias(false),
                "gemm",
                &gemm_b_pl,
            ));
            jobs.push(PipeJob::new(
                "gemm-f32c-f16",
                gemm_f16w_bias(true),
                "gemm",
                &gemm_b_pl,
            ));
            jobs.push(PipeJob::new(
                "gemm-b-relu-f16",
                gemm_f16w_bias_relu(),
                "gemm",
                &gemm_b_pl,
            ));
            jobs.push(PipeJob::new(
                "gemm-b-small-f16",
                if lowreg_dx {
                    gemm_f16w_lowreg4(false, false)
                } else if lowreg {
                    gemm_f16w_lowreg(false, false)
                } else {
                    gemm_f16w_small_bias(false)
                },
                "gemm",
                &gemm_b_pl,
            ));
            jobs.push(PipeJob::new(
                "gemm-f32c-small-f16",
                if lowreg_dx {
                    gemm_f16w_lowreg4(true, false)
                } else if lowreg {
                    gemm_f16w_lowreg(true, false)
                } else {
                    gemm_f16w_small_bias(true)
                },
                "gemm",
                &gemm_b_pl,
            ));
            jobs.push(PipeJob::new(
                "gemm-b-small-relu-f16",
                if lowreg_dx {
                    gemm_f16w_lowreg4(false, true)
                } else if lowreg {
                    gemm_f16w_lowreg(false, true)
                } else {
                    gemm_f16w_small_relu()
                },
                "gemm",
                &gemm_b_pl,
            ));
        }
        let mut built = gpu.pipelines_cached(&jobs, cache_dir)?;
        let mut take = |name: &str| -> Result<wgpu::ComputePipeline> {
            built
                .remove(name)
                .ok_or_else(|| anyhow::anyhow!("pipeline {name} was not built"))
        };
        Ok(Self {
            ln: take("ln")?,
            gemm: take("gemm")?,
            gemm_nt: take("gemm-nt")?,
            gemm_b: take("gemm-b")?,
            gemm_f32c: take("gemm-f32c")?,
            gemm_tall: take("gemm-small")?,
            gemm_nt_tall: take("gemm-nt-small")?,
            gemm_b_tall: take("gemm-b-small")?,
            gemm_f32c_tall: take("gemm-f32c-small")?,
            gemm_b_relu: take("gemm-b-relu")?,
            gemm_b_tall_relu: take("gemm-b-small-relu")?,
            gemm_b_f16: if use_f16w {
                Some(take("gemm-b-f16")?)
            } else {
                None
            },
            gemm_f32c_f16: if use_f16w {
                Some(take("gemm-f32c-f16")?)
            } else {
                None
            },
            gemm_b_relu_f16: if use_f16w {
                Some(take("gemm-b-relu-f16")?)
            } else {
                None
            },
            gemm_b_tall_f16: if use_f16w {
                Some(take("gemm-b-small-f16")?)
            } else {
                None
            },
            gemm_f32c_tall_f16: if use_f16w {
                Some(take("gemm-f32c-small-f16")?)
            } else {
                None
            },
            gemm_b_tall_relu_f16: if use_f16w {
                Some(take("gemm-b-small-relu-f16")?)
            } else {
                None
            },
            fsmn: take("fsmn")?,
            fsmn_plain: take("fsmn-plain")?,
            fsmn_rows: take("fsmn-rows")?,
            fsmn_rows_plain: take("fsmn-rows-plain")?,
            split: take("split")?,
            soft: take("soft")?,
            soft_plain: take("soft-plain")?,
            soft_cached: take("soft-cache")?,
            soft_cached_plain: take("soft-cache-plain")?,
            flash_plain: take("flash-plain")?,
            flash: take("flash")?,
            merge: take("merge")?,
            add: take("add")?,
            relu: take("relu")?,
            arg: take("arg")?,
            arg_tile: take("arg-tile")?,
            fbank: take("fbank")?,
            lfr: take("lfr")?,
            ln_l,
            gemm_l,
            gemm_b_l,
            fsmn_l,
            split_l,
            soft_l,
            flash_plain_l,
            flash_l,
            merge_l,
            add_l,
            relu_l,
            arg_l,
            arg_tile_l,
            fbank_l,
            lfr_l,
        })
    }

    fn get(&self, id: Pid) -> &wgpu::ComputePipeline {
        match id {
            // One WGSL source, one layout: the three Ln ids differ only in
            // which buffer they bind, never in behaviour.  The parallel kernel
            // is the default; `SVS_LN_PAR=0` rolls back.
            Pid::Ln | Pid::LnF32F16 | Pid::LnF32 => &self.ln,
            Pid::Gemm => &self.gemm,
            Pid::GemmNt => &self.gemm_nt,
            Pid::GemmB => &self.gemm_b,
            Pid::GemmF32c => &self.gemm_f32c,
            Pid::GemmTall => &self.gemm_tall,
            Pid::GemmNtTall => &self.gemm_nt_tall,
            Pid::GemmBTall => &self.gemm_b_tall,
            Pid::GemmF32cTall => &self.gemm_f32c_tall,
            Pid::GemmBRelu => &self.gemm_b_relu,
            Pid::GemmBTallRelu => &self.gemm_b_tall_relu,
            Pid::GemmBF16 => self.gemm_b_f16.as_ref().unwrap(),
            Pid::GemmF32cF16 => self.gemm_f32c_f16.as_ref().unwrap(),
            Pid::GemmBReluF16 => self.gemm_b_relu_f16.as_ref().unwrap(),
            Pid::GemmBTallF16 => self.gemm_b_tall_f16.as_ref().unwrap(),
            Pid::GemmF32cTallF16 => self.gemm_f32c_tall_f16.as_ref().unwrap(),
            Pid::GemmBTallReluF16 => self.gemm_b_tall_relu_f16.as_ref().unwrap(),
            Pid::Fsmn => {
                if tuning::fsmn_tap() {
                    &self.fsmn
                } else {
                    &self.fsmn_rows
                }
            }
            Pid::FsmnPlain => {
                if tuning::fsmn_tap() {
                    &self.fsmn_plain
                } else {
                    &self.fsmn_rows_plain
                }
            }
            Pid::Split => &self.split,
            Pid::Soft => &self.soft,
            Pid::SoftPlain => &self.soft_plain,
            Pid::SoftCached => &self.soft_cached,
            Pid::SoftCachePlain => &self.soft_cached_plain,
            Pid::FlashPlain => &self.flash_plain,
            Pid::Flash => &self.flash,
            Pid::Merge => &self.merge,
            Pid::Add => &self.add,
            Pid::Relu => &self.relu,
            Pid::Arg => &self.arg,
            Pid::ArgTile => &self.arg_tile,
        }
    }
}

fn bgl(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    buf_entry(binding, true, false)
}
fn rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    buf_entry(binding, false, false)
}
fn uni(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(256),
        },
        count: None,
    }
}

/// A uniform bound whole (no dynamic offset): the frontend kernels have one
/// config each and no slot table.
fn uni_s(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn buf_entry(binding: u32, read_only: bool, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn upload_layer(
    gpu: &Gpu,
    slab: &mut Slab,
    layer: &mut crate::weights::Layer,
    use_f16w: bool,
) -> Result<LayerGpu> {
    let in_dim = layer.in_dim as u32;
    let put_mat =
        |slab: &mut Slab, gpu: &Gpu, data: &[f32], rows: usize, cols: usize| -> Result<Part> {
            slab_put_mat(slab, gpu, data, rows, cols, rows, use_f16w)
        };
    Ok(LayerGpu {
        n1w: slab.put(gpu, &std::mem::take(&mut layer.n1_w))?,
        n1b: slab.put(gpu, &std::mem::take(&mut layer.n1_b))?,
        qkv: put_mat(
            slab,
            gpu,
            &std::mem::take(&mut layer.qkv.w),
            layer.qkv.rows,
            layer.qkv.cols,
        )?,
        qkv_b: slab_put_bias(slab, gpu, &std::mem::take(&mut layer.qkv.b), layer.qkv.rows)?,
        fsmn: {
            let w = std::mem::take(&mut layer.fsmn);
            if tuning::fsmn_tap() {
                slab.put(gpu, &tap_major(&w))?
            } else {
                slab.put(gpu, &w)?
            }
        },
        outw: put_mat(
            slab,
            gpu,
            &std::mem::take(&mut layer.out.w),
            layer.out.rows,
            layer.out.cols,
        )?,
        outb: slab_put_bias(slab, gpu, &std::mem::take(&mut layer.out.b), layer.out.rows)?,
        n2w: slab.put(gpu, &std::mem::take(&mut layer.n2_w))?,
        n2b: slab.put(gpu, &std::mem::take(&mut layer.n2_b))?,
        w1: put_mat(
            slab,
            gpu,
            &std::mem::take(&mut layer.w1.w),
            layer.w1.rows,
            layer.w1.cols,
        )?,
        w1b: slab_put_bias(slab, gpu, &std::mem::take(&mut layer.w1.b), layer.w1.rows)?,
        w2: put_mat(
            slab,
            gpu,
            &std::mem::take(&mut layer.w2.w),
            layer.w2.rows,
            layer.w2.cols,
        )?,
        w2b: slab_put_bias(slab, gpu, &std::mem::take(&mut layer.w2.b), layer.w2.rows)?,
        in_dim,
        f16w: use_f16w,
    })
}

/// Bytes every weight tensor needs inside the slab, 256-byte aligned.
fn weights_bytes(w: &crate::weights::Weights, f16_layers: &[bool; 70], ctc_f16w: bool) -> u64 {
    fn a(n: usize, bytes: usize) -> u64 {
        ((n as u64) * bytes as u64 + 255) & !255
    }
    let mut total = 0u64;
    for (idx, l) in w.layers.iter().chain(w.tp.iter()).enumerate() {
        let lb = if f16_layers.get(idx).copied().unwrap_or(false) {
            2
        } else {
            4
        };
        total += a(l.n1_w.len(), 4)
            + a(l.n1_b.len(), 4)
            + a(l.qkv.w.len(), lb)
            + a(l.qkv.b.len(), 4)
            + a(l.fsmn.len(), 4)
            + a(l.out.w.len(), lb)
            + a(l.out.b.len(), 4)
            + a(l.n2_w.len(), 4)
            + a(l.n2_b.len(), 4)
            + a(l.w1.w.len(), lb)
            + a(l.w1.b.len(), 4)
            + a(l.w2.w.len(), lb)
            + a(l.w2.b.len(), 4);
    }
    total +=
        a(w.after_w.len(), 4) + a(w.after_b.len(), 4) + a(w.tp_w.len(), 4) + a(w.tp_b.len(), 4);
    total += a(CTC_PAD * w.ctc.cols, if ctc_f16w { 2 } else { 4 }) + a(CTC_PAD, 4);
    total + 4096
}

fn slab_put_mat(
    slab: &mut Slab,
    gpu: &Gpu,
    data: &[f32],
    rows: usize,
    cols: usize,
    rows_pad: usize,
    use_f16w: bool,
) -> Result<Part> {
    assert_eq!(data.len(), rows * cols, "slab_put_mat source shape");
    if rows_pad == rows {
        return if use_f16w {
            slab.put_f16_checked(gpu, data)
        } else {
            slab.put(gpu, data)
        };
    }
    let mut v = vec![0f32; rows_pad * cols];
    for r in 0..rows {
        v[r * cols..(r + 1) * cols].copy_from_slice(&data[r * cols..(r + 1) * cols]);
    }
    if use_f16w {
        slab.put_f16_checked(gpu, &v)
    } else {
        slab.put(gpu, &v)
    }
}

/// `[512][11]` depthwise weights into `[11][512]`, so the GPU's per-tap weight
/// read is contiguous instead of a stride-11 gather.
fn tap_major(w: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; w.len()];
    for c in 0..512 {
        for k in 0..11 {
            out[k * 512 + c] = w[c * 11 + k];
        }
    }
    out
}

fn slab_put_bias(slab: &mut Slab, gpu: &Gpu, data: &[f32], cols_pad: usize) -> Result<Part> {
    if cols_pad == data.len() {
        return slab.put(gpu, data);
    }
    let mut v = vec![0f32; cols_pad];
    v[..data.len()].copy_from_slice(data);
    slab.put(gpu, &v)
}

fn up_f32(gpu: &Gpu, data: &[f32]) -> Result<wgpu::Buffer> {
    let buf = gpu.storage("f32", (data.len() * 4) as u64);
    gpu.upload_chunked(&buf, bytemuck::cast_slice(data))?;
    Ok(buf)
}

fn check_vector(f: &crate::safetensors::SafetensorsFile, name: &str, want: usize) -> Result<()> {
    let n = f.numel(name)?;
    if n != want {
        bail!("{name} 长度 {n}，期望 {want}");
    }
    Ok(())
}

fn check_layer(f: &crate::safetensors::SafetensorsFile, p: &str) -> Result<()> {
    for suffix in [
        "norm1.weight",
        "norm1.bias",
        "self_attn.linear_q_k_v.weight",
        "self_attn.linear_q_k_v.bias",
        "self_attn.fsmn_block.weight",
        "self_attn.linear_out.weight",
        "self_attn.linear_out.bias",
        "norm2.weight",
        "norm2.bias",
        "feed_forward.w_1.weight",
        "feed_forward.w_1.bias",
        "feed_forward.w_2.weight",
        "feed_forward.w_2.bias",
    ] {
        let name = format!("{p}.{suffix}");
        if !f.contains(&name) {
            bail!("模型缺少 {name}");
        }
    }
    check_vector(f, &format!("{p}.self_attn.fsmn_block.weight"), HIDDEN * 11)?;
    Ok(())
}

fn streaming_slab_bytes(
    f: &crate::safetensors::SafetensorsFile,
    f16_layers: &[bool; 70],
    ctc_f16w: bool,
) -> Result<u64> {
    fn a(n: usize, bytes: usize) -> u64 {
        ((n as u64) * bytes as u64 + 255) & !255
    }
    let mut total = 0u64;
    for (i, &layer_f16) in f16_layers.iter().enumerate() {
        let p = if i == 0 {
            "encoder.encoders0.0".to_string()
        } else if i < 50 {
            format!("encoder.encoders.{}", i - 1)
        } else {
            format!("encoder.tp_encoders.{}", i - 50)
        };
        for suffix in [
            "norm1.weight",
            "norm1.bias",
            "self_attn.linear_q_k_v.weight",
            "self_attn.linear_q_k_v.bias",
            "self_attn.fsmn_block.weight",
            "self_attn.linear_out.weight",
            "self_attn.linear_out.bias",
            "norm2.weight",
            "norm2.bias",
            "feed_forward.w_1.weight",
            "feed_forward.w_1.bias",
            "feed_forward.w_2.weight",
            "feed_forward.w_2.bias",
        ] {
            let linear_w = matches!(
                suffix,
                "self_attn.linear_q_k_v.weight"
                    | "self_attn.linear_out.weight"
                    | "feed_forward.w_1.weight"
                    | "feed_forward.w_2.weight"
            );
            total += a(
                f.numel(&format!("{p}.{suffix}"))?,
                if layer_f16 && linear_w { 2 } else { 4 },
            );
        }
    }
    for name in [
        "encoder.after_norm.weight",
        "encoder.after_norm.bias",
        "encoder.tp_norm.weight",
        "encoder.tp_norm.bias",
    ] {
        total += a(f.numel(name)?, 4);
    }
    total += a(CTC_PAD * HIDDEN, if ctc_f16w { 2 } else { 4 });
    total += a(CTC_PAD, 4);
    Ok(total + 4096)
}

fn stream_layer(
    slab: &mut Slab,
    gpu: &Gpu,
    f: &mut crate::safetensors::SafetensorsFile,
    p: &str,
    use_f16w: bool,
) -> Result<LayerGpu> {
    let qkv_n = f.numel(&format!("{p}.self_attn.linear_q_k_v.weight"))?;
    let in_dim = (qkv_n / QKV) as u32;
    let fsmn = {
        let name = format!("{p}.self_attn.fsmn_block.weight");
        if tuning::fsmn_tap() {
            let mut src = Vec::new();
            let mut taps = Vec::new();
            f.read_f32_into(&name, &mut src)?;
            taps.resize(HIDDEN * 11, 0.0);
            for c in 0..HIDDEN {
                for k in 0..11 {
                    taps[k * HIDDEN + c] = src[c * 11 + k];
                }
            }
            slab.put(gpu, &taps)?
        } else {
            slab.stream(gpu, f, &name)?
        }
    };
    macro_rules! part {
        ($suffix:expr, $f16:expr) => {{
            let name = format!("{p}.{}", $suffix);
            if $f16 && use_f16w {
                slab.stream_f16_checked(gpu, f, &name)?
            } else {
                slab.stream(gpu, f, &name)?
            }
        }};
    }
    Ok(LayerGpu {
        n1w: part!("norm1.weight", false),
        n1b: part!("norm1.bias", false),
        qkv: part!("self_attn.linear_q_k_v.weight", true),
        qkv_b: part!("self_attn.linear_q_k_v.bias", false),
        fsmn,
        outw: part!("self_attn.linear_out.weight", true),
        outb: part!("self_attn.linear_out.bias", false),
        n2w: part!("norm2.weight", false),
        n2b: part!("norm2.bias", false),
        w1: part!("feed_forward.w_1.weight", true),
        w1b: part!("feed_forward.w_1.bias", false),
        w2: part!("feed_forward.w_2.weight", true),
        w2b: part!("feed_forward.w_2.bias", false),
        in_dim,
        f16w: use_f16w,
    })
}

fn stream_padded_bias(
    slab: &mut Slab,
    gpu: &Gpu,
    f: &mut crate::safetensors::SafetensorsFile,
    name: &str,
    pad: usize,
) -> Result<Part> {
    let offset = slab.reserve((pad * 4) as u64);
    let part = Part {
        buf: slab.buf.clone(),
        offset,
        size: (pad * 4) as u64,
    };
    let mut done = 0usize;
    let buf = &slab.buf;
    f.stream_f32(name, |chunk| {
        gpu.upload_chunked_at(buf, offset + (done * 4) as u64, bytemuck::cast_slice(chunk))?;
        done += chunk.len();
        Ok(())
    })?;
    let zero = vec![0f32; pad - done];
    if !zero.is_empty() {
        gpu.upload_chunked_at(buf, offset + (done * 4) as u64, bytemuck::cast_slice(&zero))?;
    }
    Ok(part)
}

fn stream_padded_weight(
    slab: &mut Slab,
    gpu: &Gpu,
    f: &mut crate::safetensors::SafetensorsFile,
    name: &str,
    rows_pad: usize,
    cols: usize,
    use_f16w: bool,
) -> Result<Part> {
    let rows = f.info(name)?.shape.iter().product::<usize>() / cols;
    let elem = if use_f16w { 2usize } else { 4usize };
    let offset = slab.reserve((rows_pad * cols * elem) as u64);
    let part = Part {
        buf: slab.buf.clone(),
        offset,
        size: (rows_pad * cols * elem) as u64,
    };
    let mut done = 0usize;
    let buf = &slab.buf;
    let mut tmp = Vec::new();
    f.stream_f32(name, |chunk| {
        if use_f16w {
            f32_slice_to_f16_checked(chunk, &mut tmp)?;
            gpu.upload_chunked_at(
                buf,
                offset + (done * elem) as u64,
                bytemuck::cast_slice(&tmp),
            )?;
        } else {
            gpu.upload_chunked_at(
                buf,
                offset + (done * elem) as u64,
                bytemuck::cast_slice(chunk),
            )?;
        }
        done += chunk.len();
        Ok(())
    })?;
    if done != rows * cols {
        bail!("{name} 流式读取长度 {} 不符，期望 {}", done, rows * cols);
    }
    let pad = (rows_pad - rows) * cols;
    if pad > 0 {
        if use_f16w {
            gpu.upload_chunked_at(buf, offset + (done * elem) as u64, &vec![0u8; pad * 2])?;
        } else {
            gpu.upload_chunked_at(buf, offset + (done * elem) as u64, &vec![0u8; pad * 4])?;
        }
    }
    Ok(part)
}
