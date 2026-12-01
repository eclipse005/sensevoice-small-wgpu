//! Deterministic GPU-vs-CPU reference checks for the crate's compute kernels.
//!
//! No model weights are needed except the frontend tables. Every check builds
//! a standalone pipeline from the same WGSL the encoder uses.

use std::path::Path;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};

use crate::ctc::VOCAB;
use crate::frontend::{Frontend, LFR_N, SHIFT, WINDOW};
use crate::gemm_f32::{self, GEMM_BM, GEMM_BM_SMALL, GEMM_BN, GEMM_BN_SMALL};
use crate::gpu::Gpu;
use crate::shaders;
use crate::weights::{EMBED_DIM, HIDDEN, QKV};

const MODEL_DIR: &str = r"D:\SenseVoiceSmall\model\SenseVoiceSmall";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct U4 {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LfrCfg {
    n_fbank: u32,
    n_lfr: u32,
    t: u32,
    lid: u32,
    itn: u32,
    p0: u32,
    p1: u32,
    p2: u32,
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
    p0: u32,
    p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Gdims {
    n: u32,
    k: u32,
    ldc: u32,
    bsa: u32,
    bsb: u32,
    bsc: u32,
    lda: u32,
    ldw: u32,
}

enum Bind<'a> {
    Ro(&'a wgpu::Buffer),
    Rw(&'a wgpu::Buffer),
    Uni(&'a wgpu::Buffer),
}

fn storage_bytes(gpu: &Gpu, label: &str, bytes: &[u8]) -> Result<wgpu::Buffer> {
    let buf = gpu.storage(label, bytes.len() as u64);
    gpu.write_at(&buf, 0, bytes);
    Ok(buf)
}

fn storage_f32(gpu: &Gpu, label: &str, data: &[f32]) -> Result<wgpu::Buffer> {
    storage_bytes(gpu, label, bytemuck::cast_slice(data))
}

fn storage_u32(gpu: &Gpu, label: &str, data: &[u32]) -> Result<wgpu::Buffer> {
    storage_bytes(gpu, label, bytemuck::cast_slice(data))
}

fn uniform(gpu: &Gpu, bytes: &[u8]) -> Result<wgpu::Buffer> {
    let buf = gpu.uniform("cfg", 256);
    gpu.write_at(&buf, 0, bytes);
    Ok(buf)
}

fn read_f32(gpu: &Gpu, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
    let raw = gpu.readback(buf, (n * 4) as u64)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_u32(gpu: &Gpu, buf: &wgpu::Buffer, n: usize) -> Result<Vec<u32>> {
    let raw = gpu.readback(buf, (n * 4) as u64)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn dispatch(
    gpu: &Gpu,
    label: &str,
    wgsl: String,
    entry: &str,
    binds: &[(u32, Bind<'_>)],
    groups: (u32, u32, u32),
) -> Result<()> {
    let device = &gpu.device;
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let entries: Vec<wgpu::BindGroupLayoutEntry> = binds
        .iter()
        .map(|(binding, b)| wgpu::BindGroupLayoutEntry {
            binding: *binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: match b {
                Bind::Ro(_) => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                Bind::Rw(_) => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                Bind::Uni(_) => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            },
            count: None,
        })
        .collect();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipe_layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg_entries: Vec<wgpu::BindGroupEntry> = binds
        .iter()
        .map(|(binding, b)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match b {
                Bind::Ro(buf) | Bind::Rw(buf) | Bind::Uni(buf) => buf.as_entire_binding(),
            },
        })
        .collect();
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &layout,
        entries: &bg_entries,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }
    gpu.queue.submit([enc.finish()]);
    gpu.flush()?;
    if let Some(e) = pollster::block_on(guard.pop()) {
        bail!("{label} ({entry}): GPU validation failed: {e}");
    }
    Ok(())
}

fn assert_close(name: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) -> Result<()> {
    if got.len() != want.len() {
        bail!("{name}: length {} vs {}", got.len(), want.len());
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            bail!("{name}[{i}]: non-finite got={g} want={w}");
        }
        let tol = atol + rtol * w.abs();
        if (g - w).abs() > tol {
            bail!("{name}[{i}]: got {g} want {w} (tol {tol})");
        }
    }
    Ok(())
}

fn pattern(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((s >> 8) as f32) / 16_777_216.0 - 0.5) * scale
        })
        .collect()
}

fn cpu_layernorm(src: &[f32], w: &[f32], b: &[f32], d: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * d];
    for row in 0..t {
        let base = row * d;
        let mut mean = 0f32;
        for v in &src[base..base + d] {
            mean += *v;
        }
        mean /= d as f32;
        let mut var = 0f32;
        for v in &src[base..base + d] {
            let z = *v - mean;
            var += z * z;
        }
        let inv = 1.0 / (var / d as f32 + 1e-5).sqrt();
        for j in 0..d {
            out[base + j] = (src[base + j] - mean) * inv * w[j] + b[j];
        }
    }
    out
}

fn check_layernorm(gpu: &Gpu) -> Result<()> {
    for (d, scale) in [(EMBED_DIM, 1.0f32), (HIDDEN, 78_505.48f32)] {
        let t = 8usize;
        let mut src = pattern(0x1234 + d as u32, t * d, scale);
        if scale > 1.0 {
            src[d + 17] = 78_505.48;
            src[5 * d + 3] = -78_505.48;
        }
        let w = pattern(0x77, d, 0.5);
        let b = pattern(0x99, d, 0.1);
        let src_buf = storage_f32(gpu, "ln-src", &src)?;
        let w_buf = storage_f32(gpu, "ln-w", &w)?;
        let b_buf = storage_f32(gpu, "ln-b", &b)?;
        let dst = gpu.storage("ln-dst", (t * d * 4) as u64);
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&U4 {
                a: d as u32,
                b: 1e-5f32.to_bits(),
                c: 0,
                d: 0,
            }),
        )?;
        dispatch(
            gpu,
            "layernorm",
            shaders::layernorm(),
            "layernorm",
            &[
                (0, Bind::Ro(&src_buf)),
                (1, Bind::Ro(&w_buf)),
                (2, Bind::Ro(&b_buf)),
                (3, Bind::Uni(&cfg)),
                (4, Bind::Rw(&dst)),
            ],
            (t as u32 / 4, 1, 1),
        )?;
        let got = read_f32(gpu, &dst, t * d)?;
        let want = cpu_layernorm(&src, &w, &b, d, t);
        assert_close(&format!("layernorm d={d}"), &got, &want, 1.0e-3, 1.0e-4)?;
    }
    Ok(())
}

fn check_split_qkv(gpu: &Gpu) -> Result<()> {
    let t = 5usize;
    let qkv = pattern(0x21, t * QKV, 2.0);
    let scale = 128f32.sqrt().recip();
    for skip_kv in [0u32, 1u32] {
        let qkv_buf = storage_f32(gpu, "split-qkv", &qkv)?;
        let q = gpu.storage("split-q", (t * HIDDEN * 4) as u64);
        let k = gpu.storage("split-k", (t * HIDDEN * 4) as u64);
        let v = gpu.storage("split-v", (t * HIDDEN * 4) as u64);
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&U4 {
                a: t as u32,
                b: t as u32,
                c: scale.to_bits(),
                d: skip_kv,
            }),
        )?;
        dispatch(
            gpu,
            "split_qkv",
            shaders::split_qkv(),
            "split",
            &[
                (0, Bind::Ro(&qkv_buf)),
                (1, Bind::Rw(&q)),
                (2, Bind::Rw(&k)),
                (3, Bind::Rw(&v)),
                (4, Bind::Uni(&cfg)),
            ],
            (1, 4, t as u32),
        )?;
        let got_q = read_f32(gpu, &q, t * HIDDEN)?;
        let mut want_q = vec![0f32; t * HIDDEN];
        let mut want_k = vec![0f32; t * HIDDEN];
        let mut want_v = vec![0f32; t * HIDDEN];
        for row in 0..t {
            for h in 0..4 {
                for d4 in 0..32 {
                    let dst = (h * t + row) * 32 + d4;
                    let base = row * QKV + h * 128 + d4 * 4;
                    for j in 0..4 {
                        want_q[dst * 4 + j] = qkv[base + j] * scale;
                        want_k[dst * 4 + j] = qkv[base + 512 + j];
                        want_v[dst * 4 + j] = qkv[base + 1024 + j];
                    }
                }
            }
        }
        assert_close(
            &format!("split q skip={skip_kv}"),
            &got_q,
            &want_q,
            1e-6,
            0.0,
        )?;
        if skip_kv == 0 {
            assert_close(
                "split k",
                &read_f32(gpu, &k, t * HIDDEN)?,
                &want_k,
                1e-6,
                0.0,
            )?;
            assert_close(
                "split v",
                &read_f32(gpu, &v, t * HIDDEN)?,
                &want_v,
                1e-6,
                0.0,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cpu_fsmn(
    qkv: &[f32],
    w: &[f32],
    src: &[f32],
    ids: Option<&[u32]>,
    t_valid: usize,
    t_pad: usize,
    mode: u32,
    tap_major: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; t_pad * HIDDEN];
    for t in 0..t_pad {
        for c in 0..HIDDEN {
            let at = t * HIDDEN + c;
            if t >= t_valid {
                out[at] = if mode == 1 { src[at] } else { 0.0 };
                continue;
            }
            let mut acc = 0f32;
            for k in 0..11 {
                let s = t as i32 + k as i32 - 5;
                if s >= 0 && (s as usize) < t_valid && ids.is_none_or(|x| x[s as usize] == x[t]) {
                    let v = qkv[s as usize * QKV + 1024 + c];
                    let wi = if tap_major {
                        k * HIDDEN + c
                    } else {
                        c * 11 + k
                    };
                    acc += v * w[wi];
                }
            }
            let mem = acc + qkv[t * QKV + 1024 + c];
            out[at] = if mode == 1 { src[at] + mem } else { mem };
        }
    }
    out
}

fn check_fsmn(gpu: &Gpu) -> Result<()> {
    let t_valid = 7usize;
    let t_pad = 8usize;
    let qkv = pattern(0x31, t_pad * QKV, 0.3);
    let src = pattern(0x32, t_pad * HIDDEN, 0.2);
    let ids = vec![0u32, 0, 0, 0, 1, 1, 1, 1];
    for mode in [0u32, 1u32] {
        for (tap_major, source, entry) in [
            (true, shaders::fsmn(), "fsmn"),
            (false, shaders::fsmn_rows(), "fsmn"),
            (true, shaders::fsmn_plain(), "fsmn_plain"),
            (false, shaders::fsmn_rows_plain(), "fsmn_rows_plain"),
        ] {
            let plain = entry.ends_with("plain");
            let mut w = pattern(0x77, HIDDEN * 11, 0.4);
            if tap_major {
                let mut transposed = vec![0f32; HIDDEN * 11];
                for c in 0..HIDDEN {
                    for k in 0..11 {
                        transposed[k * HIDDEN + c] = w[c * 11 + k];
                    }
                }
                w = transposed;
            }
            let qkv_buf = storage_f32(gpu, "fsmn-qkv", &qkv)?;
            let w_buf = storage_f32(gpu, "fsmn-w", &w)?;
            let src_buf = storage_f32(gpu, "fsmn-src", &src)?;
            let out = gpu.storage("fsmn-out", (t_pad * HIDDEN * 4) as u64);
            let cfg = uniform(
                gpu,
                bytemuck::bytes_of(&U4 {
                    a: t_valid as u32,
                    b: t_pad as u32,
                    c: mode,
                    d: 0,
                }),
            )?;
            let mut binds = vec![
                (0u32, Bind::Ro(&qkv_buf)),
                (1, Bind::Ro(&w_buf)),
                (2, Bind::Uni(&cfg)),
                (3, Bind::Rw(&out)),
                (4, Bind::Ro(&src_buf)),
            ];
            let ids_buf;
            if !plain {
                ids_buf = storage_u32(gpu, "fsmn-ids", &ids)?;
                binds.push((5, Bind::Ro(&ids_buf)));
            }
            dispatch(gpu, entry, source, entry, &binds, (2, t_pad as u32, 1))?;
            let got = read_f32(gpu, &out, t_pad * HIDDEN)?;
            let want = cpu_fsmn(
                &qkv,
                &w,
                &src,
                if plain { None } else { Some(&ids) },
                t_valid,
                t_pad,
                mode,
                tap_major,
            );
            assert_close(
                &format!("{entry} tap_major={tap_major} mode={mode}"),
                &got,
                &want,
                1e-5,
                1.0e-5,
            )?;
        }
    }
    Ok(())
}

fn cpu_softmax(scores: &[f32], ids: &[u32], pad: usize, valid: usize, plain: bool) -> Vec<f32> {
    let mut out = vec![0f32; scores.len()];
    for row in 0..scores.len() / pad {
        let me = ids[row % pad];
        let mut m = f32::NEG_INFINITY;
        for j in 0..valid {
            if plain || ids[j] == me {
                m = m.max(scores[row * pad + j]);
            }
        }
        let mut sum = 0f32;
        for j in 0..valid {
            if plain || ids[j] == me {
                sum += (scores[row * pad + j] - m).exp();
            }
        }
        let inv = 1.0 / sum;
        for j in 0..pad {
            out[row * pad + j] = if j < valid && (plain || ids[j] == me) {
                (scores[row * pad + j] - m).exp() * inv
            } else {
                0.0
            };
        }
    }
    out
}

fn check_softmax(gpu: &Gpu) -> Result<()> {
    let pad = 256usize;
    let valid = pad;
    let rows = 4 * pad;
    let base = pattern(0x51, rows * pad, 2.0);
    let mut scores = base.clone();
    for i in 0..rows {
        scores[i * pad + (i * 37) % pad] = 78_505.48;
        scores[i * pad + (i * 91) % pad] = -78_505.48;
    }
    let ids: Vec<u32> = (0..pad).map(|i| (i / 64) as u32).collect();
    for (name, source, entry, masked) in [
        ("softmax", shaders::softmax(), "softmax", true),
        (
            "softmax_cached",
            shaders::softmax_cached(),
            "softmax_cached",
            true,
        ),
        (
            "softmax_plain",
            shaders::softmax_plain(),
            "softmax_plain",
            false,
        ),
        (
            "softmax_cached_plain",
            shaders::softmax_cached_plain(),
            "softmax_cached_plain",
            false,
        ),
    ] {
        // T = 256 repeated 8x: catches the shared-memory race that produced
        // NaN on DX12 when lane 0 overwrote red[0] before other lanes read it.
        for repeat in 0..8 {
            let mut input = scores.clone();
            input[repeat * 13] += 0.001 * repeat as f32;
            let score_buf = storage_f32(gpu, "soft-src", &input)?;
            let cfg = uniform(
                gpu,
                bytemuck::bytes_of(&U4 {
                    a: valid as u32,
                    b: pad as u32,
                    c: 0,
                    d: 0,
                }),
            )?;
            let ids_buf = storage_u32(gpu, "soft-ids", &ids)?;
            let mut binds = vec![(0u32, Bind::Rw(&score_buf)), (1, Bind::Uni(&cfg))];
            if masked {
                binds.push((2, Bind::Ro(&ids_buf)));
            }
            dispatch(
                gpu,
                name,
                source.clone(),
                entry,
                &binds,
                (rows as u32, 1, 1),
            )?;
            let got = read_f32(gpu, &score_buf, rows * pad)?;
            let want = cpu_softmax(&input, &ids, pad, valid, !masked);
            assert_close(&format!("{name} repeat={repeat}"), &got, &want, 2e-5, 1e-4)?;
        }
    }
    Ok(())
}

fn cpu_attention(
    q: &[f32],
    qkv: &[f32],
    ids: &[u32],
    t_valid: usize,
    t_pad: usize,
    scale: f32,
    masked: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; t_pad * HIDDEN];
    for t in 0..t_valid {
        for h in 0..4 {
            let mut scores = vec![f32::NEG_INFINITY; t_valid];
            for j in 0..t_valid {
                if !masked || ids[j] == ids[t] {
                    let mut dot = 0.0;
                    for c in 0..128 {
                        dot += (q[t * QKV + h * 128 + c] * scale)
                            * qkv[j * QKV + HIDDEN + h * 128 + c];
                    }
                    scores[j] = dot;
                }
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in &mut scores {
                *s = if *s > -0.5e30 { (*s - m).exp() } else { 0.0 };
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for c in 0..128 {
                let mut acc = 0.0;
                for j in 0..t_valid {
                    acc += scores[j] * qkv[j * QKV + 2 * HIDDEN + h * 128 + c];
                }
                out[t * HIDDEN + h * 128 + c] = acc * inv;
            }
        }
    }
    out
}

fn check_flash_attend(gpu: &Gpu) -> Result<()> {
    for &(t_valid, t_pad) in &[(70usize, 128usize), (254, 256)] {
        let mut qkv = pattern(0xa1 + t_valid as u32, t_pad * QKV, 1.0);
        for v in &mut qkv {
            *v = ((*v * 64.0).round() / 64.0) * 0.25;
        }
        for t in t_valid..t_pad {
            for c in 0..QKV {
                qkv[t * QKV + c] = 123.0;
            }
        }
        // Extreme values exercise the online softmax without making the
        // small reference fixture lose all its low-order information.
        qkv[0] = 3200.0;
        qkv[1] = -3200.0;
        let ids: Vec<u32> = (0..t_valid).map(|t| (t / 24) as u32).collect();
        let qkv_buf = storage_f32(gpu, "flash-qkv", &qkv)?;
        let ctx = gpu.storage("flash-ctx", (t_pad * HIDDEN * 4) as u64);
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&U4 {
                a: t_valid as u32,
                b: t_pad as u32,
                c: 128f32.sqrt().recip().to_bits(),
                d: 0,
            }),
        )?;
        let ids_buf = storage_u32(gpu, "flash-ids", &ids)?;
        for (name, src, entry, masked) in [
            (
                "flash_attend_plain",
                shaders::flash_attend_plain(),
                "flash_attend_plain",
                false,
            ),
            (
                "flash_attend_masked",
                shaders::flash_attend_masked(),
                "flash_attend_masked",
                true,
            ),
        ] {
            let mut binds = vec![
                (0u32, Bind::Ro(&qkv_buf)),
                (1, Bind::Rw(&ctx)),
                (2, Bind::Uni(&cfg)),
            ];
            if masked {
                binds.push((3, Bind::Ro(&ids_buf)));
            }
            dispatch(gpu, name, src, entry, &binds, (t_pad as u32 / 32, 4, 1))?;
            let got = read_f32(gpu, &ctx, t_pad * HIDDEN)?;
            let scale = 128f32.sqrt().recip();
            let want = cpu_attention(&qkv, &qkv, &ids, t_valid, t_pad, scale, masked);
            let name = format!("{name} t_valid={t_valid}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                if !g.is_finite() || (g - w).abs() > 3e-4 + 1e-3 * w.abs() {
                    let row = i / HIDDEN;
                    let h = (i % HIDDEN) / 128;
                    let c = i % 128;
                    let mut ds = Vec::new();
                    for j in 0..t_valid.min(8) {
                        let mut dot = 0.0;
                        for x in 0..128 {
                            dot += (qkv[row * QKV + h * 128 + x] * scale)
                                * qkv[j * QKV + HIDDEN + h * 128 + x];
                        }
                        ds.push(dot);
                    }
                    let pg = read_f32(gpu, &qkv_buf, qkv.len()).unwrap();
                    bail!("{name}[{i}] row={row} h={h} c={c}: got {g} want {w} scores={ds:?} q0={:?} k0={:?}",
                          &pg[row * QKV + h * 128..row * QKV + h * 128 + 8],
                          &pg[HIDDEN + h * 128..HIDDEN + h * 128 + 8]);
                }
            }
        }
    }
    Ok(())
}

fn check_argmax_tile(gpu: &Gpu) -> Result<()> {
    // Three tiles, stride equal to the tile width: the second and third
    // dispatches chain into BestVal/Ids. A banned index ties the per-tile
    // maximum, and the winner is the lower cross-tile index.
    let rows = 2usize;
    const VW: usize = 2048;
    let mut logits = vec![0f32; rows * 3 * VW];
    for row in 0..rows {
        for c in 0..3 * VW {
            logits[row * 3 * VW + c] = c as f32 * 0.001;
        }
        logits[row * 3 * VW + 1234] = 100.0; // banned in tile 0, maps to 4302 in tile 1
        logits[row * 3 * VW + VW + 1234] = 100.0; // global 3282, tie winner
        logits[row * 3 * VW + 2 * VW + 1234] = 100.0; // global 5330, tie loser
    }
    let logits_buf = storage_f32(gpu, "argtile-logits", &logits)?;
    let ids = gpu.storage("argtile-ids", (rows * 4) as u64);
    let best_val = gpu.storage("argtile-best", (rows * 4) as u64);
    for (base, is_first) in [(0usize, 1u32), (VW, 0), (2 * VW, 0)] {
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&ArgTileCfg {
                t_valid: rows as u32,
                tile_valid: VW as u32,
                stride: (3 * VW) as u32,
                base_v: base as u32,
                ban: 1234,
                is_first,
                p0: 0,
                p1: 0,
            }),
        )?;
        let (src, entry) = if gpu.caps.has_subgroup {
            (shaders::argmax_tile_sg(), "argmax_tile_sg")
        } else {
            (shaders::argmax_tile(), "argmax_tile")
        };
        dispatch(
            gpu,
            "argmax_tile",
            src,
            entry,
            &[
                (0, Bind::Ro(&logits_buf)),
                (1, Bind::Uni(&cfg)),
                (2, Bind::Rw(&ids)),
                (3, Bind::Rw(&best_val)),
            ],
            (rows as u32, 1, 1),
        )?;
    }
    let got = read_u32(gpu, &ids, rows)?;
    let want = vec![3282u32; rows];
    if got != want {
        bail!("argmax_tile chained probe: got {got:?} want {want:?}");
    }
    Ok(())
}

fn check_merge_heads(gpu: &Gpu) -> Result<()> {
    let t_pad = 8usize;
    let t_valid = 5usize;
    // Av is array<vec4<f32>>: (head, frame) owns 32 vec4s = 128 f32.
    let mut av = pattern(0x61, 4 * t_pad * 128, 1.0);
    for h in 0..4 {
        for t in t_valid..t_pad {
            for i in 0..128 {
                av[(h * t_pad + t) * 128 + i] = 123.0;
            }
        }
    }
    let av_buf = storage_f32(gpu, "merge-av", &av)?;
    let ctx = gpu.storage("merge-ctx", (t_pad * HIDDEN * 4) as u64);
    let cfg = uniform(
        gpu,
        bytemuck::bytes_of(&U4 {
            a: t_pad as u32,
            b: t_valid as u32,
            c: 0,
            d: 0,
        }),
    )?;
    dispatch(
        gpu,
        "merge_heads",
        shaders::merge_heads(),
        "merge",
        &[
            (0, Bind::Ro(&av_buf)),
            (1, Bind::Rw(&ctx)),
            (2, Bind::Uni(&cfg)),
        ],
        (32, 4, t_pad as u32),
    )?;
    let got = read_f32(gpu, &ctx, t_pad * HIDDEN)?;
    let mut want = vec![0f32; t_pad * HIDDEN];
    for t in 0..t_pad {
        for h in 0..4 {
            for i in 0..128 {
                let src = (h * t_pad + t) * 128 + i;
                want[t * HIDDEN + h * 128 + i] = if t < t_valid { av[src] } else { 0.0 };
            }
        }
    }
    assert_close("merge_heads", &got, &want, 1e-6, 0.0)
}

fn check_add_relu(gpu: &Gpu) -> Result<()> {
    let n = 1024usize;
    let a = pattern(0x71, n, 0.5);
    let b = pattern(0x72, n, 1.0);
    for mode in [0u32, 1u32] {
        let a_buf = storage_f32(gpu, "add-a", &a)?;
        let b_buf = storage_f32(gpu, "add-b", &b)?;
        let dst = gpu.storage("add-dst", (n * 4) as u64);
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&U4 {
                a: n as u32,
                b: mode,
                c: 0,
                d: 0,
            }),
        )?;
        dispatch(
            gpu,
            "add",
            shaders::add(),
            "add",
            &[
                (0, Bind::Ro(&a_buf)),
                (1, Bind::Ro(&b_buf)),
                (2, Bind::Rw(&dst)),
                (3, Bind::Uni(&cfg)),
            ],
            ((n / 4 / 256) as u32, 1, 1),
        )?;
        let got = read_f32(gpu, &dst, n)?;
        let want: Vec<f32> = b
            .iter()
            .enumerate()
            .map(|(i, v)| if mode == 1 { a[i] + *v } else { *v })
            .collect();
        assert_close(&format!("add mode={mode}"), &got, &want, 1e-6, 0.0)?;
    }
    let mut x = pattern(0x73, n, 2.0);
    for i in (0..n).step_by(17) {
        x[i] = -x[i].abs();
    }
    let x_buf = storage_f32(gpu, "relu-x", &x)?;
    let cfg = uniform(
        gpu,
        bytemuck::bytes_of(&U4 {
            a: n as u32,
            b: 0,
            c: 0,
            d: 0,
        }),
    )?;
    dispatch(
        gpu,
        "relu",
        shaders::relu(),
        "relu",
        &[(0, Bind::Rw(&x_buf)), (1, Bind::Uni(&cfg))],
        ((n / 4 / 256) as u32, 1, 1),
    )?;
    let got = read_f32(gpu, &x_buf, n)?;
    let want: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
    assert_close("relu", &got, &want, 0.0, 0.0)
}

fn check_argmax(gpu: &Gpu) -> Result<()> {
    let t = 8usize;
    let n = 64usize;
    let mut logits = pattern(0x81, t * n, 3.0);
    for row in 0..t {
        logits[row * n + 11] = 5.0;
        logits[row * n + 11 + (row & 1)] = 5.0; // tie: first index wins
        logits[row * n + 41] = 4.5;
    }
    for ban in [None, Some(11usize), Some(41usize)] {
        let logits_buf = storage_f32(gpu, "arg-logits", &logits)?;
        let ids = gpu.storage("arg-ids", (t * 4) as u64);
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&U4 {
                a: t as u32,
                b: n as u32,
                c: n as u32,
                d: ban.map_or(u32::MAX, |b| b as u32),
            }),
        )?;
        dispatch(
            gpu,
            "argmax",
            shaders::argmax(),
            "argmax",
            &[
                (0, Bind::Ro(&logits_buf)),
                (1, Bind::Uni(&cfg)),
                (2, Bind::Rw(&ids)),
            ],
            (t as u32, 1, 1),
        )?;
        let got = read_u32(gpu, &ids, t)?;
        let want: Vec<u32> = (0..t)
            .map(|row| {
                let mut best = (f32::NEG_INFINITY, 0usize);
                for c in 0..n {
                    if Some(c) == ban {
                        continue;
                    }
                    let v = logits[row * n + c];
                    if v > best.0 {
                        best = (v, c);
                    }
                }
                best.1 as u32
            })
            .collect();
        if got != want {
            bail!("argmax ban={ban:?}: got {got:?} want {want:?}");
        }
    }
    Ok(())
}

fn check_frontend(gpu: &Gpu) -> Result<()> {
    let dir = Path::new(MODEL_DIR);
    let front = match Frontend::load(dir) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("gpu_check: frontend tables unavailable ({e}), skipping frontend comparison");
            return Ok(());
        }
    };
    let wave = pattern(0x91, 400 + 160 * 12, 0.01);
    let n_fbank = 1 + (wave.len() - WINDOW) / SHIFT;
    let n_lfr = n_fbank.div_ceil(LFR_N);
    let t = n_lfr + 4;
    let embed = vec![0f32; 16 * EMBED_DIM];
    let prep = front
        .prepare(&wave, &embed, 0, 14)
        .context("CPU frontend reference")?;
    let wave_buf = storage_f32(gpu, "fbank-wave", &wave)?;
    let win_buf = storage_f32(gpu, "fbank-window", front.window())?;
    let mel_buf = storage_f32(gpu, "fbank-mel", front.mel())?;
    let fbank_out = gpu.storage("fbank-out", (n_fbank * 80 * 4) as u64);
    let fbank_cfg = uniform(
        gpu,
        bytemuck::bytes_of(&U4 {
            a: wave.len() as u32,
            b: n_fbank as u32,
            c: 0,
            d: 0,
        }),
    )?;
    dispatch(
        gpu,
        "fbank",
        if gpu.caps.has_subgroup {
            shaders::fbank_sg()
        } else {
            shaders::fbank()
        },
        if gpu.caps.has_subgroup {
            "fbank_sg"
        } else {
            "fbank"
        },
        &[
            (0, Bind::Ro(&wave_buf)),
            (1, Bind::Ro(&win_buf)),
            (2, Bind::Ro(&mel_buf)),
            (3, Bind::Rw(&fbank_out)),
            (4, Bind::Uni(&fbank_cfg)),
        ],
        (n_fbank as u32, 1, 1),
    )?;
    let embed_buf = storage_f32(gpu, "lfr-embed", &embed)?;
    let shift_buf = storage_f32(gpu, "lfr-shift", front.cmvn_shift())?;
    let scale_buf = storage_f32(gpu, "lfr-scale", front.cmvn_scale())?;
    let half = EMBED_DIM / 2;
    let log_inc = 10000f32.ln() / (half as f32 - 1.0);
    let pos: Vec<f32> = (0..half).map(|i| (-log_inc * i as f32).exp()).collect();
    let pos_buf = storage_f32(gpu, "lfr-pos", &pos)?;
    let sums = gpu.storage("lfr-sums", (n_lfr * 4) as u64);
    let x = gpu.storage("lfr-x", (t * EMBED_DIM * 4) as u64);
    let lfr_cfg = uniform(
        gpu,
        bytemuck::bytes_of(&LfrCfg {
            n_fbank: n_fbank as u32,
            n_lfr: n_lfr as u32,
            t: t as u32,
            lid: 0,
            itn: 14,
            p0: 0,
            p1: 0,
            p2: 0,
        }),
    )?;
    dispatch(
        gpu,
        "lfr_features",
        if gpu.caps.has_subgroup {
            shaders::lfr_features_sg()
        } else {
            shaders::lfr_features()
        },
        if gpu.caps.has_subgroup {
            "lfr_features_sg"
        } else {
            "lfr_features"
        },
        &[
            (0, Bind::Ro(&fbank_out)),
            (1, Bind::Ro(&embed_buf)),
            (2, Bind::Ro(&shift_buf)),
            (3, Bind::Ro(&scale_buf)),
            (4, Bind::Ro(&pos_buf)),
            (5, Bind::Rw(&sums)),
            (6, Bind::Rw(&x)),
            (7, Bind::Uni(&lfr_cfg)),
        ],
        (t as u32, 1, 1),
    )?;
    let got_x = read_f32(gpu, &x, t * EMBED_DIM)?;
    let got_sums = read_f32(gpu, &sums, n_lfr)?;
    assert_close("lfr_features x", &got_x, &prep.x, 0.5, 1.0e-3)?;
    let got_sum: f64 = got_sums.iter().map(|v| f64::from(*v)).sum();
    let delta = (got_sum - f64::from(prep.feat_sum)).abs();
    if delta > 0.2 {
        bail!("frontend feat_sum delta {delta}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_gemm(
    gpu: &Gpu,
    label: &str,
    wgsl: String,
    transb: bool,
    beta: bool,
    bias: bool,
    relu: bool,
    m: usize,
    n: usize,
    k: usize,
    batches: usize,
    ldw_pad: usize,
    scale: f32,
) -> Result<()> {
    let lda = k;
    let ldw = if transb { n + ldw_pad } else { k + ldw_pad };
    let ldc = n;
    let mut a = Vec::with_capacity(batches * m * k);
    let mut c0 = Vec::with_capacity(batches * m * n);
    for b in 0..batches {
        a.extend_from_slice(&pattern(0xA00 + b as u32, m * k, scale));
        c0.extend_from_slice(&pattern(0xC00 + b as u32, m * n, scale * 0.01));
    }
    let mut w = vec![0f32; if transb { k * ldw } else { n * ldw }];
    let mut s = 0x1234u32;
    for v in &mut w {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = (((s >> 8) as f32) / 16_777_216.0 - 0.5) * scale * 0.01;
    }
    let bias_v = pattern(0xB00, n, scale * 0.001);
    let a_buf = storage_f32(gpu, "gemm-a", &a)?;
    let w_buf = storage_f32(gpu, "gemm-w", &w)?;
    let c_buf = storage_f32(gpu, "gemm-c", &c0)?;
    let bias_buf = storage_f32(gpu, "gemm-bias", &bias_v)?;
    let gd = Gdims {
        n: n as u32,
        k: k as u32,
        ldc: ldc as u32,
        bsa: (m * k) as u32,
        bsb: (w.len()) as u32,
        bsc: (m * n) as u32,
        lda: lda as u32,
        ldw: ldw as u32,
    };
    let cfg = uniform(gpu, bytemuck::bytes_of(&gd))?;
    let mut binds = vec![
        (0u32, Bind::Ro(&a_buf)),
        (1, Bind::Ro(&w_buf)),
        (2, Bind::Rw(&c_buf)),
        (3, Bind::Uni(&cfg)),
    ];
    if bias {
        binds.push((4, Bind::Ro(&bias_buf)));
    }
    let (bm, bn) = if m == GEMM_BM_SMALL as usize && n == GEMM_BN_SMALL as usize {
        (GEMM_BM_SMALL, GEMM_BN_SMALL)
    } else {
        (GEMM_BM, GEMM_BN)
    };
    dispatch(
        gpu,
        label,
        wgsl,
        "gemm",
        &binds,
        (
            (n / bn as usize) as u32,
            (m / bm as usize) as u32,
            batches as u32,
        ),
    )?;
    let got = read_f32(gpu, &c_buf, batches * m * n)?;
    let mut want = vec![0f32; batches * m * n];
    for b in 0..batches {
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0f32;
                for kk in 0..k {
                    let av = a[b * m * k + row * lda + kk];
                    let wv = if transb {
                        w[kk * ldw + col]
                    } else {
                        w[col * ldw + kk]
                    };
                    acc += av * wv;
                }
                if bias {
                    acc += bias_v[col];
                }
                if beta {
                    acc += c0[b * m * n + row * n + col];
                }
                if relu {
                    acc = acc.max(0.0);
                }
                want[b * m * n + row * n + col] = acc;
            }
        }
    }
    let atol = 0.05 * scale + 1e-3;
    assert_close(label, &got, &want, atol, 2.0e-4)
}

fn check_gemms(gpu: &Gpu) -> Result<()> {
    let cases = [
        (
            "gemm128",
            gemm_f32::gemm_f32(false, false, false),
            false,
            false,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm128-transb",
            gemm_f32::gemm_f32(true, false, false),
            true,
            false,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm128-beta",
            gemm_f32::gemm_f32(false, true, false),
            false,
            true,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm128-bias",
            gemm_f32::gemm_f32_bias(false),
            false,
            false,
            true,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm128-bias-beta",
            gemm_f32::gemm_f32_bias(true),
            false,
            true,
            true,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm128-bias-relu",
            gemm_f32::gemm_f32_bias_relu(),
            false,
            false,
            true,
            true,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm128-batch",
            gemm_f32::gemm_f32(false, false, false),
            false,
            false,
            false,
            false,
            128,
            128,
            64,
            4,
            0,
            1.0,
        ),
        (
            "gemm128-ldw",
            gemm_f32::gemm_f32(false, false, false),
            false,
            false,
            false,
            false,
            128,
            128,
            64,
            1,
            8,
            1.0,
        ),
        (
            "gemm128-l49",
            gemm_f32::gemm_f32(false, false, false),
            false,
            false,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            78_505.48,
        ),
        (
            "gemm64",
            gemm_f32::gemm_f32_small(false, false, false),
            false,
            false,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm64-transb",
            gemm_f32::gemm_f32_small(true, false, false),
            true,
            false,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm64-beta",
            gemm_f32::gemm_f32_small(false, true, false),
            false,
            true,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm64-bias",
            gemm_f32::gemm_f32_small_bias(false),
            false,
            false,
            true,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm64-bias-beta",
            gemm_f32::gemm_f32_small_bias(true),
            false,
            true,
            true,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm64-relu",
            gemm_f32::gemm_f32_small_relu(),
            false,
            false,
            true,
            true,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-lowreg",
            gemm_f32::gemm_f32_lowreg(false, false, false, false),
            false,
            false,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-lowreg-beta",
            gemm_f32::gemm_f32_lowreg(false, true, false, false),
            false,
            true,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-lowreg-bias",
            gemm_f32::gemm_f32_lowreg(false, false, true, false),
            false,
            false,
            true,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-lowreg-bias-beta",
            gemm_f32::gemm_f32_lowreg(false, true, true, false),
            false,
            true,
            true,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-lowreg-relu",
            gemm_f32::gemm_f32_lowreg(false, false, true, true),
            false,
            false,
            true,
            true,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-lowreg-transb",
            gemm_f32::gemm_f32_lowreg(true, false, false, false),
            true,
            false,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy",
            gemm_f32::gemm_f32_legacy(false, false, false),
            false,
            false,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-transb",
            gemm_f32::gemm_f32_legacy(true, false, false),
            true,
            false,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-beta",
            gemm_f32::gemm_f32_legacy(false, true, false),
            false,
            true,
            false,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-bias",
            gemm_f32::gemm_f32_legacy_bias(false),
            false,
            false,
            true,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-bias-beta",
            gemm_f32::gemm_f32_legacy_bias(true),
            false,
            true,
            true,
            false,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-bias-relu",
            gemm_f32::gemm_f32_legacy_bias_relu(),
            false,
            false,
            true,
            true,
            128,
            128,
            64,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-small",
            gemm_f32::gemm_f32_legacy_small(false, false, false),
            false,
            false,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-small-transb",
            gemm_f32::gemm_f32_legacy_small(true, false, false),
            true,
            false,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-small-beta",
            gemm_f32::gemm_f32_legacy_small(false, true, false),
            false,
            true,
            false,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-small-bias",
            gemm_f32::gemm_f32_legacy_small_bias(false),
            false,
            false,
            true,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-small-bias-beta",
            gemm_f32::gemm_f32_legacy_small_bias(true),
            false,
            true,
            true,
            false,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
        (
            "gemm-legacy-small-relu",
            gemm_f32::gemm_f32_legacy_small_relu(),
            false,
            false,
            true,
            true,
            64,
            64,
            32,
            1,
            0,
            1.0,
        ),
    ];
    for (label, src, transb, beta, bias, relu, m, n, k, batches, ldw_pad, scale) in cases {
        check_gemm(
            gpu, label, src, transb, beta, bias, relu, m, n, k, batches, ldw_pad, scale,
        )?;
    }
    Ok(())
}

fn check_f16_widen(gpu: &Gpu) -> Result<()> {
    if !gpu.caps.has_f16 {
        eprintln!("gpu_check: SHADER_F16 unavailable, skipping f16 widening check");
        return Ok(());
    }
    let src = r#"
enable f16;
struct Cfg { n: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> W: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> cfg: Cfg;
@compute @workgroup_size(64)
fn widen(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cfg.n) { return; }
    let w = vec4<f32>(W[gid.x]);
    Y[gid.x] = X[gid.x] * w;
}
"#;
    let n = 16usize;
    let wf = pattern(0xF00, n * 4, 0.5);
    let mut wbits = Vec::with_capacity(n * 4);
    for v in &wf {
        wbits.push(gemm_f32::f32_to_f16_checked(*v)?);
    }
    let mut wbytes = Vec::with_capacity(n * 8);
    for b in &wbits {
        wbytes.extend_from_slice(&b.to_le_bytes());
    }
    let w_buf = storage_bytes(gpu, "f16-w", &wbytes)?;
    let x = pattern(0xF01, n * 4, 1.0);
    let x_buf = storage_f32(gpu, "f16-x", &x)?;
    let y = gpu.storage("f16-y", (n * 16) as u64);
    let cfg = uniform(
        gpu,
        bytemuck::bytes_of(&U4 {
            a: n as u32,
            b: 0,
            c: 0,
            d: 0,
        }),
    )?;
    dispatch(
        gpu,
        "f16-widen",
        src.to_string(),
        "widen",
        &[
            (0, Bind::Ro(&w_buf)),
            (1, Bind::Ro(&x_buf)),
            (2, Bind::Rw(&y)),
            (3, Bind::Uni(&cfg)),
        ],
        (1, 1, 1),
    )?;
    let got = read_f32(gpu, &y, n * 4)?;
    let want: Vec<f32> = (0..n * 4)
        .map(|i| x[i] * gemm_f32::f16_bits_to_f32(wbits[i]))
        .collect();
    assert_close("f16 widening", &got, &want, 1e-4, 1.0e-3)?;
    check_f16w_gemms(gpu)
}

#[allow(clippy::too_many_arguments)]
fn check_f16w_gemm(
    gpu: &Gpu,
    label: &str,
    wgsl: String,
    beta: bool,
    bias: bool,
    relu: bool,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let lda = k;
    let ldw = k;
    let ldc = n;
    let scale = 0.5f32;
    let mut a = pattern(0xA10, m * k, scale);
    for row in 0..m {
        for col in 0..k {
            if (row + col) % 17 == 0 {
                let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
                a[row * k + col] = sign * 78_505.48;
            }
        }
    }
    let w = pattern(0xB10, n * k, scale);
    let mut wbits = Vec::with_capacity(w.len());
    gemm_f32::f32_slice_to_f16_checked(&w, &mut wbits)?;
    let c0 = pattern(0xC10, m * n, scale * 0.01);
    let bias_v = pattern(0xD10, n, scale * 0.001);
    let a_buf = storage_f32(gpu, "f16w-gemm-a", &a)?;
    let w_buf = storage_bytes(gpu, "f16w-gemm-w", bytemuck::cast_slice::<u16, u8>(&wbits))?;
    let c_buf = storage_f32(gpu, "f16w-gemm-c", &c0)?;
    let bias_buf = storage_f32(gpu, "f16w-gemm-bias", &bias_v)?;
    let gd = Gdims {
        n: n as u32,
        k: k as u32,
        ldc: ldc as u32,
        bsa: (m * k) as u32,
        bsb: (n * k * 2) as u32,
        bsc: (m * n) as u32,
        lda: lda as u32,
        ldw: ldw as u32,
    };
    let cfg = uniform(gpu, bytemuck::bytes_of(&gd))?;
    let mut binds = vec![
        (0u32, Bind::Ro(&a_buf)),
        (1, Bind::Ro(&w_buf)),
        (2, Bind::Rw(&c_buf)),
        (3, Bind::Uni(&cfg)),
    ];
    if bias {
        binds.push((4, Bind::Ro(&bias_buf)));
    }
    let (bm, bn) = if n == 64 && m == 64 {
        (64, 64)
    } else {
        (128, 128)
    };
    dispatch(
        gpu,
        label,
        wgsl,
        "gemm",
        &binds,
        ((n / bn) as u32, (m / bm) as u32, 1),
    )?;
    let got = read_f32(gpu, &c_buf, m * n)?;
    let mut want = vec![0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0f32;
            for kk in 0..k {
                acc += a[row * k + kk] * gemm_f32::f16_bits_to_f32(wbits[col * k + kk]);
            }
            if bias {
                acc += bias_v[col];
            }
            if beta {
                acc += c0[row * n + col];
            }
            if relu {
                acc = acc.max(0.0);
            }
            want[row * n + col] = acc;
        }
    }
    let max_want = want.iter().copied().fold(0f32, f32::max);
    if m == 128 && k == 64 {
        assert!(
            max_want > 65_504.0,
            "{label}: reference never exceeds f16 range"
        );
    }
    assert_close(label, &got, &want, 8.0, 2.0e-4)
}

fn check_f16w_gemms(gpu: &Gpu) -> Result<()> {
    let cases = [
        (
            "gemm-f16w-bias",
            gemm_f32::gemm_f16w_bias(false),
            false,
            true,
            false,
            128,
            128,
            64,
        ),
        (
            "gemm-f16w-bias-beta",
            gemm_f32::gemm_f16w_bias(true),
            true,
            true,
            false,
            128,
            128,
            64,
        ),
        (
            "gemm-f16w-bias-relu",
            gemm_f32::gemm_f16w_bias_relu(),
            false,
            true,
            true,
            128,
            128,
            64,
        ),
        (
            "gemm-f16w-small-bias",
            gemm_f32::gemm_f16w_small_bias(false),
            false,
            true,
            false,
            64,
            64,
            32,
        ),
        (
            "gemm-f16w-small-bias-beta",
            gemm_f32::gemm_f16w_small_bias(true),
            true,
            true,
            false,
            64,
            64,
            32,
        ),
        (
            "gemm-f16w-small-relu",
            gemm_f32::gemm_f16w_small_relu(),
            false,
            true,
            true,
            64,
            64,
            32,
        ),
        (
            "gemm-f16w-lowreg",
            gemm_f32::gemm_f16w_lowreg(false, false),
            false,
            true,
            false,
            64,
            64,
            32,
        ),
        (
            "gemm-f16w-lowreg-beta",
            gemm_f32::gemm_f16w_lowreg(true, false),
            true,
            true,
            false,
            64,
            64,
            32,
        ),
        (
            "gemm-f16w-lowreg-relu",
            gemm_f32::gemm_f16w_lowreg(false, true),
            false,
            true,
            true,
            64,
            64,
            32,
        ),
    ];
    for (label, src, beta, bias, relu, m, n, k) in cases {
        check_f16w_gemm(gpu, label, src, beta, bias, relu, m, n, k)?;
    }
    Ok(())
}

fn check_subgroup_ops(gpu: &Gpu) -> Result<()> {
    if !gpu.caps.has_subgroup {
        eprintln!("gpu_check: subgroup unavailable, skipping subgroup op checks");
        return Ok(());
    }
    let pad = 256usize;
    let valid = pad;
    let rows = 4 * pad;
    let base = pattern(0x51, rows * pad, 2.0);
    let mut scores = base.clone();
    for i in 0..rows {
        scores[i * pad + (i * 37) % pad] = 78_505.48;
        scores[i * pad + (i * 91) % pad] = -78_505.48;
    }
    let ids: Vec<u32> = (0..pad).map(|i| (i / 64) as u32).collect();
    for (name, source, entry, masked) in [
        ("softmax_sg", shaders::softmax_sg(), "softmax_sg", true),
        (
            "softmax_cached_sg",
            shaders::softmax_cached_sg(),
            "softmax_cached_sg",
            true,
        ),
        (
            "softmax_plain_sg",
            shaders::softmax_plain_sg(),
            "softmax_plain_sg",
            false,
        ),
        (
            "softmax_cached_plain_sg",
            shaders::softmax_cached_plain_sg(),
            "softmax_cached_plain_sg",
            false,
        ),
    ] {
        let score_buf = storage_f32(gpu, "sg-soft-src", &scores)?;
        let cfg = uniform(
            gpu,
            bytemuck::bytes_of(&U4 {
                a: valid as u32,
                b: pad as u32,
                c: 0,
                d: 0,
            }),
        )?;
        let ids_buf = storage_u32(gpu, "sg-soft-ids", &ids)?;
        let mut binds = vec![(0u32, Bind::Rw(&score_buf)), (1, Bind::Uni(&cfg))];
        if masked {
            binds.push((2, Bind::Ro(&ids_buf)));
        }
        dispatch(gpu, name, source, entry, &binds, (rows as u32, 1, 1))?;
        let got = read_f32(gpu, &score_buf, rows * pad)?;
        let want = cpu_softmax(&scores, &ids, pad, valid, !masked);
        assert_close(name, &got, &want, 2e-5, 1e-4)?;
    }
    // argmax_sg uses the same tie-breaking as argmax_tile_sg: equal maxima
    // resolve to the lower vocabulary index.
    let t = 8usize;
    let n = 64usize;
    let mut logits = pattern(0x82, t * n, 3.0);
    for row in 0..t {
        logits[row * n + 11] = 5.0;
        logits[row * n + 12] = 5.0;
    }
    let logits_buf = storage_f32(gpu, "sg-arg-logits", &logits)?;
    let ids = gpu.storage("sg-arg-ids", (t * 4) as u64);
    let cfg = uniform(
        gpu,
        bytemuck::bytes_of(&U4 {
            a: t as u32,
            b: n as u32,
            c: n as u32,
            d: u32::MAX,
        }),
    )?;
    dispatch(
        gpu,
        "argmax_sg",
        shaders::argmax_sg(),
        "argmax_sg",
        &[
            (0, Bind::Ro(&logits_buf)),
            (1, Bind::Uni(&cfg)),
            (2, Bind::Rw(&ids)),
        ],
        (t as u32, 1, 1),
    )?;
    let got = read_u32(gpu, &ids, t)?;
    if got != vec![11u32; t] {
        bail!("argmax_sg: got {got:?}");
    }
    // FlashAttention subgroup variants (sg8 for min_size >= 8, sg16 for >= 16).
    let (t_valid, t_pad) = (70usize, 128usize);
    let mut qkv = pattern(0xa1 + t_valid as u32, t_pad * QKV, 1.0);
    for v in &mut qkv {
        *v = ((*v * 64.0).round() / 64.0) * 0.25;
    }
    qkv[0] = 3200.0;
    qkv[1] = -3200.0;
    let fids: Vec<u32> = (0..t_valid).map(|i| (i / 24) as u32).collect();
    let qkv_buf = storage_f32(gpu, "sg-flash-qkv", &qkv)?;
    let ctx = gpu.storage("sg-flash-ctx", (t_pad * HIDDEN * 4) as u64);
    let fcfg = uniform(
        gpu,
        bytemuck::bytes_of(&U4 {
            a: t_valid as u32,
            b: t_pad as u32,
            c: 128f32.sqrt().recip().to_bits(),
            d: 0,
        }),
    )?;
    let fids_buf = storage_u32(gpu, "sg-flash-ids", &fids)?;
    let mut variants: Vec<(&str, String, &str, bool)> = Vec::new();
    if gpu.caps.subgroup_min_size >= 8 {
        variants.push((
            "flash_attend_plain_sg8",
            shaders::flash_attend_plain_sg8(),
            "flash_attend_plain_sg8",
            false,
        ));
        variants.push((
            "flash_attend_masked_sg8",
            shaders::flash_attend_masked_sg8(),
            "flash_attend_masked_sg8",
            true,
        ));
    }
    if gpu.caps.subgroup_min_size >= 16 {
        variants.push((
            "flash_attend_plain_sg16",
            shaders::flash_attend_plain_sg16(),
            "flash_attend_plain_sg16",
            false,
        ));
        variants.push((
            "flash_attend_masked_sg16",
            shaders::flash_attend_masked_sg16(),
            "flash_attend_masked_sg16",
            true,
        ));
    }
    let scale = 128f32.sqrt().recip();
    for (name, src, entry, masked) in variants {
        let mut binds = vec![
            (0u32, Bind::Ro(&qkv_buf)),
            (1, Bind::Rw(&ctx)),
            (2, Bind::Uni(&fcfg)),
        ];
        if masked {
            binds.push((3, Bind::Ro(&fids_buf)));
        }
        dispatch(gpu, name, src, entry, &binds, (t_pad as u32 / 32, 4, 1))?;
        let got = read_f32(gpu, &ctx, t_pad * HIDDEN)?;
        let want = cpu_attention(&qkv, &qkv, &fids, t_valid, t_pad, scale, masked);
        assert_close(name, &got, &want, 3e-4, 1e-3)?;
    }
    Ok(())
}

/// Run every deterministic GPU operator check.
pub fn run_all(gpu: &Gpu) -> Result<()> {
    type Check = (&'static str, fn(&Gpu) -> Result<()>);
    let checks: [Check; 16] = [
        ("layernorm", check_layernorm),
        ("split_qkv", check_split_qkv),
        ("fsmn", check_fsmn),
        ("softmax", check_softmax),
        ("merge_heads", check_merge_heads),
        ("add/relu", check_add_relu),
        ("argmax", check_argmax),
        ("flash_attend", check_flash_attend),
        ("argmax_tile", check_argmax_tile),
        ("subgroup ops", check_subgroup_ops),
        ("fbank/lfr_features", check_frontend),
        ("gemm_f32", check_gemms),
        ("f16 widening", check_f16_widen),
        ("softmax repeated", check_softmax),
        ("fsmn repeated", check_fsmn),
        ("layernorm repeated", check_layernorm),
    ];
    for (name, f) in checks {
        eprintln!("gpu_check: {name}");
        f(gpu).with_context(|| format!("check {name}"))?;
    }
    Ok(())
}

// Keep the front-end/vocab constants referenced even if the test set changes.
const _: usize = VOCAB;
