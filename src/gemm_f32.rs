//! f32 GEMM matching the official PyTorch linear: C = A @ Wᵀ, f32 accumulate.
//!
//! Two workgroup tiles share one body:
//!
//! - **[`gemm_f32`]`: 128×128**, 16×16 threads, 8×8 micro-tile (64 named-scalar
//!   accumulators).  The workhorse for the long-sequence shapes.
//! - **[`gemm_f32_tall`]: 64×128**, 16×8 threads, same micro-tile.  When M is
//!   small (short audio), a 128-row tile yields only a handful of blocks —
//!   `outp` at `M=512` is 16 blocks for 15 SMs — and the card idles in wave
//!   quantization.  Halving the row tile doubles the block count.
//!
//! Tiles are staged through shared memory in **k-major 16-byte chunks** — a
//! chunk is four rows at one k, stored as `vec4<f32>` — so a thread's eight A
//! values and eight B values are two `vec4` loads each instead of sixteen
//! scalar ones.  On this card (P104-100) the shared-load *count* is what
//! prices the inner loop: the same bytes through 16 scalar loads run at 2.66
//! TFLOP/s and through 4 `vec4` loads at 3.80.  Two details are load-bearing:
//!
//! - **A needs no permutation, B does.**  `A4[q*AQ + 2*ty]` depends only on
//!   `ty`, so the sixteen `tx` lanes of a phase all want the same sixteen
//!   bytes — a broadcast.  B's sixteen lanes would stride two chunks each and
//!   land on 2 bank groups per phase, so the row *groups* are permuted:
//!   `pos(g, s) = (g & 7) + 8*s + 16*(g >> 3)` spreads them over eight groups,
//!   the two-phase minimum for 16-byte loads.
//! - A `f32` array cannot be read as `vec4` in WGSL, so the slabs are declared
//!   `array<vec4<f32>, ..>` and every store writes a whole chunk.  That forces
//!   the global load stage to gather four rows at one k, which costs some
//!   coalescing; these GEMMs are compute-bound by ~150 FLOP/byte, so the trade
//!   is free here and would not be for a memory-bound shape.
//!
//! The micro-tile accumulators are emitted as **named scalars, not an array**.
//! A `array<array<f32, TM>, TN>` indexed by loop variables is legal WGSL but
//! naga/DXIL are free to place it in private (scratch) memory, which on NVIDIA
//! is backed by device memory — every FMA then costs a load and a store.
//!
//! Values, accumulation order and FMA count are unchanged from the scalar form:
//! each accumulator still takes its k contributions in ascending order, so the
//! result is bit-identical.  The k loop is unrolled four steps at a time only so
//! the compiler can hoist the next step's shared loads above the current step's
//! FMAs.

pub const GEMM_TM: usize = 8;
pub const GEMM_TN: usize = 8;
pub const GEMM_BK: usize = 8;
/// Thread grid inside a workgroup for the 128×128 tile.
pub const GEMM_TX: usize = 16;
pub const GEMM_TY: usize = 16;

/// Rows of A / cols of C handled by the default workgroup tile. `tid = ty*TX +
/// tx`, so `ty` walks rows and `tx` walks columns — swapping these overwrites
/// neighbouring tiles and silently corrupts the result.
pub const GEMM_BM: u32 = (GEMM_TY * GEMM_TM) as u32;
pub const GEMM_BN: u32 = (GEMM_TX * GEMM_TN) as u32;
/// Rows/cols of the small-M tile (`gemm_f32_small`): both `TY` and `TX` are 8.
pub const GEMM_BM_SMALL: u32 = (8 * GEMM_TM) as u32;
pub const GEMM_BN_SMALL: u32 = (8 * GEMM_TN) as u32;

/// Four `vec4` chunk loads per unrolled k step.
const UNROLL_Q: usize = 4;

/// Shared-memory bytes the default tile's double buffer needs: two alternating
/// `BM×BK/4` / `BN×BK/4` chunk pairs at 16 bytes each.
/// The largest slab pair any variant allocates (the tall/BK=16 tile), kept as
/// the conservative number for the device-limit check in `gpu.rs`.
pub const GEMM_SMEM: u32 = {
    let normal = 2 * (GEMM_BM as usize + GEMM_BN as usize) * GEMM_BK / 4 * 16;
    let tall = 2 * (GEMM_BM_SMALL as usize + GEMM_BN_SMALL as usize) * 16 / 4 * 16;
    if normal > tall {
        normal as u32
    } else {
        tall as u32
    }
};

pub fn gemm_f32_legacy(transb: bool, beta: bool, bias: bool) -> String {
    gemm_f32_legacy_tiled(transb, beta, bias, GEMM_TX, GEMM_TY, GEMM_BK, false)
}

fn gemm_f32_legacy_tiled(
    transb: bool,
    beta: bool,
    bias: bool,
    txn: usize,
    tyn: usize,
    bk: usize,
    relu_out: bool,
) -> String {
    let bm = tyn * GEMM_TM;
    let bn = txn * GEMM_TN;
    let nthr = txn * tyn;
    let aq = bm / 4; // chunks per k row of A
    let bq = bn / 4;
    let asm = bm * bk / 4; // chunks per slab
    let bsm = bn * bk / 4;
    assert_eq!(asm % nthr, 0, "A slab must divide evenly over the threads");
    assert_eq!(bsm % nthr, 0, "B slab must divide evenly over the threads");
    assert_eq!(bk % UNROLL_Q, 0, "BK must be a multiple of the unroll");
    let n_a = asm / nthr;
    let n_b = bsm / nthr;
    let trans = if transb { "1" } else { "0" };
    let beta_s = if beta { "1" } else { "0" };
    let bias_s = if bias {
        "@group(0) @binding(4) var<storage, read> Bias: array<vec4<f32>>;\n"
    } else {
        ""
    };

    // Named-scalar accumulators.
    let mut decl = String::new();
    let mut init = String::new();
    for i in 0..GEMM_TM {
        for j in 0..GEMM_TN {
            decl.push_str(&format!("    var c{i}{j}: f32;\n"));
            init.push_str(&format!("    c{i}{j} = 0.0;\n"));
        }
    }

    // Chunk coordinates live at function scope: both the load blocks and the
    // store blocks (which are in different `if (more)` scopes) need them.
    // Chunk `tid + c*NTHR` is `(k, group) = (id / AQ, id % AQ)` for A and
    // `(k, chunk) = (id / BQ, id % BQ)` for B; the B chunk's physical slot is
    // the permutation `(g&7) + 8*s + 16*(g>>3)` with `g = chunk >> 1`.
    let mut coords = String::new();
    for c in 0..n_a {
        let n = nthr;
        coords.push_str(&format!(
            "    let aid{c} = tid + {c}u * {n}u;
                 let ak{c} = aid{c} / AQ;
                 let ag{c} = aid{c} % AQ;
"
        ));
    }
    for c in 0..n_b {
        let n = nthr;
        coords.push_str(&format!(
            "    let bid{c} = tid + {c}u * {n}u;
                 let bk{c} = bid{c} / BQ;
                 let bc{c} = bid{c} % BQ;
                 let bg{c} = bc{c} >> 1u;
                 let bs{c} = bc{c} & 1u;
                 let bp{c} = (bg{c} & 7u) + 8u * bs{c} + 16u * (bg{c} >> 3u);
"
        ));
    }
    // Global load stage: each thread gathers whole chunks (four rows at one k).
    let a_load = |kx: &str| -> String {
        let mut t = String::new();
        for c in 0..n_a {
            for r in 0..4 {
                t.push_str(&format!(
                    "        pfa{c}_{r} = A[abase + (m0 + 4u * ag{c} + {r}u) * gd.lda + {kx} + ak{c}];
"
                ));
            }
        }
        t
    };
    let b_load = |kx: &str| -> String {
        let mut t = String::new();
        for c in 0..n_b {
            for r in 0..4 {
                let line = if transb {
                    format!(
                        "        pfb{c}_{r} = W[bbase + ({kx} + bk{c}) * gd.ldw + n0 + 4u * bc{c} + {r}u];
"
                    )
                } else {
                    format!(
                        "        pfb{c}_{r} = W[bbase + (n0 + 4u * bc{c} + {r}u) * gd.ldw + {kx} + bk{c}];
"
                    )
                };
                t.push_str(&line);
            }
        }
        t
    };
    let store = |abuf: &str, bbuf: &str| -> String {
        let mut t = String::new();
        for c in 0..n_a {
            t.push_str(&format!(
                "        A4[{abuf} + aid{c}] = vec4<f32>(pfa{c}_0, pfa{c}_1, pfa{c}_2, pfa{c}_3);
"
            ));
        }
        for c in 0..n_b {
            t.push_str(&format!(
                "        B4[{bbuf} + bk{c} * BQ + bp{c}] = vec4<f32>(pfb{c}_0, pfb{c}_1, pfb{c}_2, pfb{c}_3);
"
            ));
        }
        t
    };

    // Register declarations for the staging values.
    let mut staged = String::new();
    for c in 0..n_a {
        for r in 0..4 {
            staged.push_str(&format!("    var pfa{c}_{r}: f32;\n"));
        }
    }
    for c in 0..n_b {
        for r in 0..4 {
            staged.push_str(&format!("    var pfb{c}_{r}: f32;\n"));
        }
    }

    // Compute: 4 k-steps per loop iteration, each thread reading two A chunks
    // (rows 8*ty..+7) and two B chunks (cols 8*tx..+7).
    let mut compute = String::new();
    for u in 0..UNROLL_Q {
        compute.push_str(&format!(
            "        let av{u} = A4[abase4 + (q0 + {u}u) * AQ + ty * 2u];\n\
             \x20       let aw{u} = A4[abase4 + (q0 + {u}u) * AQ + ty * 2u + 1u];\n\
             \x20       let bv{u} = B4[bbase4 + (q0 + {u}u) * BQ + (tx & 7u) + 16u * (tx >> 3u)];\n\
             \x20       let bw{u} = B4[bbase4 + (q0 + {u}u) * BQ + (tx & 7u) + 8u + 16u * (tx >> 3u)];\n"
        ));
        for i in 0..GEMM_TM {
            let a = if i < 4 {
                format!("av{u}[{i}]")
            } else {
                format!("aw{u}[{}]", i - 4)
            };
            for j in 0..GEMM_TN {
                let b = if j < 4 {
                    format!("bv{u}[{j}]")
                } else {
                    format!("bw{u}[{}]", j - 4)
                };
                compute.push_str(&format!("        c{i}{j} = c{i}{j} + {a} * {b};\n"));
            }
        }
    }

    // Epilogue: accumulate, add bias, add C when beta, store — four columns
    // at a time. The thread’s TN columns are contiguous and `ldc`, the tile
    // origins and the bias lengths are all multiples of four, so the bias fetch
    // and the C store/read are `vec4` accesses: sixteen of each per thread
    // instead of sixty-four. Same values, same operations, same order.
    assert_eq!(GEMM_TN % 4, 0, "the vec4 epilogue assumes TN % 4 == 0");
    let mut epilogue = String::new();
    for i in 0..GEMM_TM {
        epilogue.push_str(&format!("    let row{i} = m0 + ty * TM + {i}u;\n"));
    }
    for i in 0..GEMM_TM {
        for g in 0..GEMM_TN / 4 {
            let j0 = g * 4;
            let bias_line = if bias {
                format!("    o{i}_{g} = o{i}_{g} + Bias[(n0 + tx * TN + {j0}u) / 4u];\n")
            } else {
                String::new()
            };
            let sv = if relu_out {
                format!("max(o{i}_{g}, vec4<f32>(0.0))")
            } else {
                format!("o{i}_{g}")
            };
            epilogue.push_str(&format!(
                "    let col{i}_{g} = n0 + tx * TN + {j0}u;\n\
                 var o{i}_{g} = vec4<f32>(c{i}{j0}, c{i}{j1}, c{i}{j2}, c{i}{j3});\n\
                 {bias_line}\
                 let dst{i}_{g} = cbase + row{i} * gd.ldc + col{i}_{g};\n\
                 if (BETA == 1u) {{ o{i}_{g} = o{i}_{g} + C[dst{i}_{g} / 4u]; }}\n\
                 C[dst{i}_{g} / 4u] = {sv};\n",
                j1 = j0 + 1,
                j2 = j0 + 2,
                j3 = j0 + 3,
            ));
        }
    }
    let store0 = store("0u", "0u");
    let store1 = store("nbuf * ASM", "nbuf * BSM");

    format!(
        r#"struct GDims {{
    n: u32, k: u32, ldc: u32,
    bsa: u32, bsb: u32, bsc: u32, lda: u32, ldw: u32,
}};
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> gd: GDims;
{bias_s}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const TM: u32 = {tm}u;
const TN: u32 = {tn}u;
const AQ: u32 = {aq}u;
const BQ: u32 = {bq}u;
const ASM: u32 = {asm}u;
const BSM: u32 = {bsm}u;
const TRANSB: u32 = {trans}u;
const BETA: u32 = {beta_s}u;
var<workgroup> A4: array<vec4<f32>, {asm2}>;
var<workgroup> B4: array<vec4<f32>, {bsm2}>;

@compute @workgroup_size({txn}, {tyn}, 1)
fn gemm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * {txn}u + tx;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let abase = wid.z * gd.bsa;
    let bbase = wid.z * gd.bsb;
    let cbase = wid.z * gd.bsc;
{decl}{init}{staged}{coords}
{a_load0}{b_load0}{store0}
    var buf: u32 = 0u;
    for (var k0: u32 = 0u; k0 < gd.k; k0 = k0 + BK) {{
        let more = (k0 + BK) < gd.k;
        let knext = k0 + BK;
        workgroupBarrier();
        if (more) {{
{a_load1}{b_load1}        }}
        let abase4 = buf * ASM;
        let bbase4 = buf * BSM;
        var q0: u32 = 0u;
        loop {{
            if (q0 >= BK) {{ break; }}
{compute}            q0 = q0 + {unroll}u;
        }}
        if (more) {{
            let nbuf = 1u - buf;
            {store1}
            buf = nbuf;
        }}
    }}
{epilogue}}}
"#,
        bm = bm,
        bn = bn,
        bk = bk,
        tm = GEMM_TM,
        tn = GEMM_TN,
        aq = aq,
        bq = bq,
        asm = asm,
        bsm = bsm,
        txn = txn,
        tyn = tyn,
        asm2 = 2 * asm,
        bsm2 = 2 * bsm,
        unroll = UNROLL_Q,
        staged = staged,
        coords = coords,
        a_load0 = a_load("0u"),
        b_load0 = b_load("0u"),
        a_load1 = a_load("knext"),
        b_load1 = b_load("knext"),
        store0 = store0,
        store1 = store1,
    )
}

pub fn gemm_f32_legacy_bias(beta: bool) -> String {
    gemm_f32_legacy(false, beta, true)
}

pub fn gemm_f32_legacy_bias_relu() -> String {
    gemm_f32_legacy_tiled(false, false, true, GEMM_TX, GEMM_TY, GEMM_BK, true)
}

pub fn gemm_f32_legacy_small(transb: bool, beta: bool, bias: bool) -> String {
    gemm_f32_legacy_tiled(transb, beta, bias, 8, 8, 8, false)
}

pub fn gemm_f32_legacy_small_bias(beta: bool) -> String {
    gemm_f32_legacy_tiled(false, beta, true, 8, 8, 8, false)
}

pub fn gemm_f32_legacy_small_relu() -> String {
    gemm_f32_legacy_tiled(false, false, true, 8, 8, 8, true)
}

// ---------------------------------------------------------------------------
// Stage 3: coalesced vec4 GEMM (f32 weights or weights-only f16)
// ---------------------------------------------------------------------------

// Low-register tile: 4×4 micro-tile, 16×16 threads, BK=16.
pub const GEMM_LOWREG_TM: usize = 4;
pub const GEMM_LOWREG_TN: usize = 4;
pub const GEMM_LOWREG_BK: usize = 16;
pub const GEMM_LOWREG_TX: usize = 16;
pub const GEMM_LOWREG_TY: usize = 16;

/// Checked IEEE-754 RNE f32 → f16 conversion. Rejects non-finite values,
/// anything above the f16 maximum and any value that rounds to infinity.
pub fn f32_to_f16_checked(x: f32) -> anyhow::Result<u16> {
    if x.is_nan() {
        anyhow::bail!("f16 conversion: NaN");
    }
    if x.is_infinite() {
        anyhow::bail!("f16 conversion: infinity");
    }
    if x.abs() > 65504.0 {
        anyhow::bail!("f16 conversion: {} exceeds f16 max 65504", x);
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x7f_ffff;
    if exp == -127 && frac == 0 {
        return Ok(sign); // ±0.0
    }
    let e = exp + 15;
    if e >= 31 {
        anyhow::bail!("f16 conversion: {} rounds to infinity", x);
    }
    if e > 0 {
        let mut h = sign | ((e as u16) << 10) | ((frac >> 13) as u16);
        let round = (frac >> 12) & 1 != 0;
        let sticky = frac & 0x0fff != 0;
        if round && (sticky || ((frac >> 13) & 1) != 0) {
            h += 1;
            if h & 0x7c00 == 0x7c00 {
                anyhow::bail!("f16 conversion: {} rounds to infinity", x);
            }
        }
        return Ok(h);
    }
    // Subnormal: value = (1.frac)_2 × 2^(exp-23). Scaling to f16's 2^-24
    // quantum gives significand / 2^(14-e).
    let shift = (14 - e) as u32;
    if shift >= 25 {
        return Ok(sign); // rounds to signed zero
    }
    let mant = (1u64 << 23) | frac as u64;
    let q = (mant >> shift) as u16;
    let rem = mant & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let up = rem > half || (rem == half && q & 1 != 0);
    Ok(sign | (q + u16::from(up)))
}

pub fn f32_slice_to_f16_checked(src: &[f32], dst: &mut Vec<u16>) -> anyhow::Result<()> {
    dst.clear();
    dst.reserve(src.len());
    for &v in src {
        dst.push(f32_to_f16_checked(v)?);
    }
    Ok(())
}

/// Decode an IEEE-754 half for reference checks.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        return sign * (frac as f32) * 2.0f32.powi(-24);
    }
    if exp == 31 {
        return if frac == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    sign * (1.0 + frac as f32 / 1024.0) * 2.0f32.powi(exp - 15)
}

/// Generator for the coalesced `vec4` GEMM. A and W are read as consecutive
/// 4-element `vec4`s along k, so each global load fetches 16 contiguous bytes
/// and each thread loads a small fixed number of them. Accumulation stays
/// scalar f32 in strictly ascending k order, matching the legacy kernel.
///
/// `tm`/`tn`: micro-tile; `txn`/`tyn`: workgroup threads; `bk`: k block
/// (a multiple of 4). `f16w` declares W as `array<vec4<f16>>` and widens each
/// value to f32 before staging it into the f32 workgroup slab.
#[allow(clippy::too_many_arguments)]
fn gemm_coalesced(
    beta: bool,
    bias: bool,
    tm: usize,
    tn: usize,
    txn: usize,
    tyn: usize,
    bk: usize,
    f16w: bool,
    relu_out: bool,
) -> String {
    let bm = tyn * tm;
    let bn = txn * tn;
    let nthr = txn * tyn;
    let k4 = bk / 4;
    let asm = bm * k4; // vec4s per A slab
    let bsm = bn * k4;
    assert!((2..=4).contains(&k4), "unsupported BK");
    assert!(
        asm.is_multiple_of(nthr),
        "A slab must divide evenly over threads"
    );
    assert!(
        bsm.is_multiple_of(nthr),
        "B slab must divide evenly over threads"
    );
    assert_eq!(bm % 4, 0);
    assert_eq!(bn % 4, 0);
    // XOR masks must be keyed by BK/4: k4=2 covers 128×128 and the 8-thread
    // 64×64 tile; k4=4 covers the 16-thread lowreg tile. Both are bijections,
    // so staging and reading use the exact same index formula.
    let (ax, bx, bsh, brot) = if k4 == 2 {
        ("4u", "4u", "3u", "7u")
    } else {
        ("2u", "2u", "3u", "3u")
    };

    let mut decl = String::new();
    let mut init = String::new();
    for i in 0..tm {
        for j in 0..tn {
            decl.push_str(&format!("    var c{i}{j}: f32;\n"));
            init.push_str(&format!("    c{i}{j} = 0.0;\n"));
        }
    }

    // Global loads. For each slab entry the thread index maps to (row, k4):
    //   128 tile (256 threads, k4=2):  row=tid/2, c4=tid%2
    //   64x64 small (64 threads, k4=2): two passes row=tid/2 + p*32
    //   lowreg (256 threads, k4=4):     row=tid/4, c4=tid%4
    // The `kb` WGSL variable is the k-tile number, so `abase`/`bbase` are
    // byte/vec4 offsets into the operand and `kb * k4` selects the k chunk.
    let (ar_expr, ac_expr, a_passes) = if k4 == 4 {
        ("tid / 4u".to_string(), "tid % 4u".to_string(), 1)
    } else if asm == nthr {
        ("tid / 2u".to_string(), "tid % 2u".to_string(), 1)
    } else {
        ("tid / 2u".to_string(), "tid % 2u".to_string(), 2)
    };
    let w_open = if f16w { "vec4<f32>(W[" } else { "W[" };
    let w_close = if f16w { "])" } else { "]" };
    let mut ac = String::new();
    for p in 0..a_passes {
        ac.push_str(&format!("    let ac{p} = {ac_expr};\n"));
    }
    let mut load = String::new();
    let mut store = String::new();
    for p in 0..a_passes {
        let r = if a_passes == 1 {
            ar_expr.clone()
        } else {
            format!("({ar_expr} + {}u)", p * (bm / 2))
        };
        let acv = format!("ac{p}");
        load.push_str(&format!(
            "        p{p}a = A[abase + (m0 + {r}) * lda4 + kb * {k4}u + {acv}];\n"
        ));
        // transb is rejected by the public wrappers; this generator is the
        // W: [N, K] row-major layout only, with a vec4 along K.
        load.push_str(&format!(
            "        p{p}b = {w_open}bbase + (n0 + {r}) * ldw4 + kb * {k4}u + {acv}{w_close};\n"
        ));
        store.push_str(&format!(
            "        A4[sbase + ac{p} * {bm}u + (({r}) ^ (ac{p} * {ax}))] = p{p}a;\n\
             \x20       B4[sbase + ac{p} * {bn}u + ((({r}) ^ ((({r}) >> {bsh}) & {brot})) ^ (ac{p} * {bx}))] = p{p}b;\n"
        ));
    }
    let mut staged = String::new();
    for p in 0..a_passes {
        staged.push_str(&format!(
            "    var p{p}a: vec4<f32>;\n    var p{p}b: vec4<f32>;\n"
        ));
    }

    // Each c4 iteration executes four scalar FMAs per accumulator in ascending
    // k order. On the 4×8 low-register iGPU tile, split B into two 4-col halves
    // to keep GRF pressure minimal; on 8×8 discrete tiles load all 8 B vec4s
    // once and pipeline A row loads one row ahead.
    let mut compute = String::new();
    let j_halves: &[(usize, usize)] = if tm == 4 && tn == 8 {
        &[(0, 4), (4, 8)]
    } else {
        &[(0, tn)]
    };
    for c4 in 0..k4 {
        for (h, &(j_start, j_end)) in j_halves.iter().enumerate() {
            for j in j_start..j_end {
                let r = format!("{tn}u * tx + {j}u");
                compute.push_str(&format!(
                    "        let b{c4}_{j} = B4[boff + {c4}u * {bn}u + (({r} ^ (({r} >> {bsh}) & {brot})) ^ ({c4}u * {bx}))];\n"
                ));
            }
            compute.push_str(&format!(
                "        let a{c4}_h{h}_0 = A4[aoff + {c4}u * {bm}u + (({tm}u * ty + 0u) ^ ({c4}u * {ax}))];\n"
            ));
            for i in 0..tm {
                if i + 1 < tm {
                    compute.push_str(&format!(
                        "        let a{c4}_h{h}_{next} = A4[aoff + {c4}u * {bm}u + (({tm}u * ty + {next}u) ^ ({c4}u * {ax}))];\n",
                        next = i + 1
                    ));
                }
                for q in 0..4 {
                    let axis = ["x", "y", "z", "w"][q];
                    for j in j_start..j_end {
                        compute.push_str(&format!(
                            "        c{i}{j} = fma(a{c4}_h{h}_{i}.{axis}, b{c4}_{j}.{axis}, c{i}{j});\n"
                        ));
                    }
                }
            }
        }
    }

    // Epilogue, vec4 stores using the same C layout as the legacy kernel.
    let mut epi = String::new();
    for i in 0..tm {
        epi.push_str(&format!("    let row{i} = m0 + ty * TM + {i}u;\n"));
    }
    for i in 0..tm {
        for g in 0..tn / 4 {
            let j0 = g * 4;
            let bias_line = if bias {
                format!("    o{i}_{g} = o{i}_{g} + Bias[(n0 + tx * TN + {j0}u) / 4u];\n")
            } else {
                String::new()
            };
            let sv = if relu_out {
                format!("max(o{i}_{g}, vec4<f32>(0.0))")
            } else {
                format!("o{i}_{g}")
            };
            epi.push_str(&format!(
                "    let col{i}_{g} = n0 + tx * TN + {j0}u;\n\
                 var o{i}_{g} = vec4<f32>(c{i}{j0}, c{i}{j1}, c{i}{j2}, c{i}{j3});\n\
                 {bias_line}\
                 let dst{i}_{g} = cbase + row{i} * gd.ldc + col{i}_{g};\n\
                 if (BETA == 1u) {{ o{i}_{g} = o{i}_{g} + C[dst{i}_{g} / 4u]; }}\n\
                 C[dst{i}_{g} / 4u] = {sv};\n",
                j1 = j0 + 1,
                j2 = j0 + 2,
                j3 = j0 + 3,
            ));
        }
    }

    let w_type = if f16w {
        "array<vec4<f16>>"
    } else {
        "array<vec4<f32>>"
    };
    let enable = if f16w { "enable f16;\n" } else { "" };
    let bias_s = if bias {
        "@group(0) @binding(4) var<storage, read> Bias: array<vec4<f32>>;\n"
    } else {
        ""
    };
    let beta_s = if beta { 1 } else { 0 };
    format!(
        r#"{enable}struct GDims {{
    n: u32, k: u32, ldc: u32,
    bsa: u32, bsb: u32, bsc: u32, lda: u32, ldw: u32,
}};
@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> W: {w_type};
@group(0) @binding(2) var<storage, read_write> C: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> gd: GDims;
{bias_s}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const TM: u32 = {tm}u;
const TN: u32 = {tn}u;
const BETA: u32 = {beta_s}u;
const K4: u32 = {k4}u;
var<workgroup> A4: array<vec4<f32>, {asm2}>;
var<workgroup> B4: array<vec4<f32>, {bsm2}>;

@compute @workgroup_size({txn}, {tyn}, 1)
fn gemm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * {txn}u + tx;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let abase = wid.z * gd.bsa / 4u;
    let bbase = wid.z * gd.bsb / 4u;
    let cbase = wid.z * gd.bsc;
    let lda4 = gd.lda / 4u;
    let ldw4 = gd.ldw / 4u;
{staged}{ac}{decl}{init}
    // Prefetch tile 0 into buffer 0 while no other workgroup thread is reading it.
    {{
        let kb = 0u;
        let sbase = 0u;
{load}{store}    }}
    var buf: u32 = 0u;
    for (var kb: u32 = 0u; kb * BK < gd.k; kb = kb + 1u) {{
        let more = (kb + 1u) * BK < gd.k;
        let nk = kb + 1u;
        workgroupBarrier();
        if (more) {{
            let kb = nk;
{load}        }}
        let aoff = buf * {asm}u;
        let boff = buf * {bsm}u;
{compute}
        if (more) {{
            let nb = 1u - buf;
            let sbase = nb * {asm}u;
{store}            buf = nb;
        }}
    }}
{epi}}}
"#,
        enable = enable,
        w_type = w_type,
        bias_s = bias_s,
        bm = bm,
        bn = bn,
        bk = bk,
        k4 = k4,
        tm = tm,
        tn = tn,
        txn = txn,
        tyn = tyn,
        beta_s = beta_s,
        asm = asm,
        bsm = bsm,
        asm2 = 2 * asm,
        bsm2 = 2 * bsm,
        staged = staged,
        ac = ac,
        decl = decl,
        init = init,
        load = load,
        store = store,
        compute = compute,
        epi = epi,
    )
}

/// Coalesced `vec4` global loads with in-register 4×4 transpose into the
/// K-major 128×128 double-buffered shared-memory layout (`16,384 B`).
/// Warps 0..1 load A (`64` 4×4 blocks of `vec4<f32>`), warps 2..3 load W
/// (`64` 4×4 blocks of `vec4<f32>` or `vec4<f16>` widened immediately to
/// `vec4<f32>`), and the inner compute loop reuses the proven 4-`LDS.128` /
/// 64-FMA K-major schedule so register count stays well below 128 per thread.
fn gemm_coalesced_kmajor_128(beta: bool, bias: bool, f16w: bool, relu_out: bool) -> String {
    let bm = 128usize;
    let bn = 128usize;
    let bk = 8usize;
    let aq = bm / 4; // 32
    let bq = bn / 4; // 32
    let asm = bm * bk / 4; // 256 vec4s
    let bsm = bn * bk / 4; // 256 vec4s
    let enable = if f16w { "enable f16;\n" } else { "" };
    let w_type = if f16w {
        "array<vec4<f16>>"
    } else {
        "array<vec4<f32>>"
    };
    let w_open = if f16w { "vec4<f32>(W[" } else { "W[" };
    let w_close = if f16w { "])" } else { "]" };
    let bias_s = if bias {
        "@group(0) @binding(4) var<storage, read> Bias: array<vec4<f32>>;\n"
    } else {
        ""
    };
    let beta_s = if beta { 1u32 } else { 0u32 };

    let mut decl = String::new();
    let mut init = String::new();
    for i in 0..8 {
        for j in 0..8 {
            decl.push_str(&format!("    var c{i}{j}: f32;\n"));
            init.push_str(&format!("    c{i}{j} = 0.0;\n"));
        }
    }

    let mut compute = String::new();
    for u in 0..UNROLL_Q {
        compute.push_str(&format!(
            "        let av{u} = A4[abase4 + (q0 + {u}u) * AQ + ty * 2u];\n\
             \x20       let aw{u} = A4[abase4 + (q0 + {u}u) * AQ + ty * 2u + 1u];\n\
             \x20       let bv{u} = B4[bbase4 + (q0 + {u}u) * BQ + (tx & 7u) + 16u * (tx >> 3u)];\n\
             \x20       let bw{u} = B4[bbase4 + (q0 + {u}u) * BQ + (tx & 7u) + 8u + 16u * (tx >> 3u)];\n"
        ));
        for i in 0..8 {
            let a = if i < 4 {
                format!("av{u}[{i}]")
            } else {
                format!("aw{u}[{}]", i - 4)
            };
            for j in 0..8 {
                let b = if j < 4 {
                    format!("bv{u}[{j}]")
                } else {
                    format!("bw{u}[{}]", j - 4)
                };
                compute.push_str(&format!("        c{i}{j} = fma({a}, {b}, c{i}{j});\n"));
            }
        }
    }

    let mut epi = String::new();
    for i in 0..8 {
        epi.push_str(&format!("    let row{i} = m0 + ty * 8u + {i}u;\n"));
    }
    for i in 0..8 {
        for g in 0..2 {
            let j0 = g * 4;
            let bias_line = if bias {
                format!("    o{i}_{g} = o{i}_{g} + Bias[(n0 + tx * 8u + {j0}u) / 4u];\n")
            } else {
                String::new()
            };
            let sv = if relu_out {
                format!("max(o{i}_{g}, vec4<f32>(0.0))")
            } else {
                format!("o{i}_{g}")
            };
            epi.push_str(&format!(
                "    let col{i}_{g} = n0 + tx * 8u + {j0}u;\n\
                 var o{i}_{g} = vec4<f32>(c{i}{j0}, c{i}{j1}, c{i}{j2}, c{i}{j3});\n\
                 {bias_line}\
                 let dst{i}_{g} = cbase + row{i} * gd.ldc + col{i}_{g};\n\
                 if (BETA == 1u) {{ o{i}_{g} = o{i}_{g} + C[dst{i}_{g} / 4u]; }}\n\
                 C[dst{i}_{g} / 4u] = {sv};\n",
                j1 = j0 + 1,
                j2 = j0 + 2,
                j3 = j0 + 3,
            ));
        }
    }

    let load_body = |kb: &str| {
        format!(
            "        if (tid < 64u) {{\n\
             \x20           let r_off = abase_v + (m0 + 4u * ag) * lda4 + {kb} * 2u + ak4;\n\
             \x20           pf0 = A[r_off];\n\
             \x20           pf1 = A[r_off + lda4];\n\
             \x20           pf2 = A[r_off + 2u * lda4];\n\
             \x20           pf3 = A[r_off + 3u * lda4];\n\
             \x20       }} else if (tid < 128u) {{\n\
             \x20           let w_off = bbase_v + (n0 + 4u * bc) * ldw4 + {kb} * 2u + bk4;\n\
             \x20           pf0 = {w_open}w_off{w_close};\n\
             \x20           pf1 = {w_open}w_off + ldw4{w_close};\n\
             \x20           pf2 = {w_open}w_off + 2u * ldw4{w_close};\n\
             \x20           pf3 = {w_open}w_off + 3u * ldw4{w_close};\n\
             \x20       }}\n"
        )
    };
    let store_body = |sbase: &str| {
        format!(
            "        if (tid < 64u) {{\n\
             \x20           let ks = 4u * ak4;\n\
             \x20           A4[{sbase} + (ks + 0u) * AQ + ag] = vec4<f32>(pf0.x, pf1.x, pf2.x, pf3.x);\n\
             \x20           A4[{sbase} + (ks + 1u) * AQ + ag] = vec4<f32>(pf0.y, pf1.y, pf2.y, pf3.y);\n\
             \x20           A4[{sbase} + (ks + 2u) * AQ + ag] = vec4<f32>(pf0.z, pf1.z, pf2.z, pf3.z);\n\
             \x20           A4[{sbase} + (ks + 3u) * AQ + ag] = vec4<f32>(pf0.w, pf1.w, pf2.w, pf3.w);\n\
             \x20       }} else if (tid < 128u) {{\n\
             \x20           let ks = 4u * bk4;\n\
             \x20           B4[{sbase} + (ks + 0u) * BQ + bp] = vec4<f32>(pf0.x, pf1.x, pf2.x, pf3.x);\n\
             \x20           B4[{sbase} + (ks + 1u) * BQ + bp] = vec4<f32>(pf0.y, pf1.y, pf2.y, pf3.y);\n\
             \x20           B4[{sbase} + (ks + 2u) * BQ + bp] = vec4<f32>(pf0.z, pf1.z, pf2.z, pf3.z);\n\
             \x20           B4[{sbase} + (ks + 3u) * BQ + bp] = vec4<f32>(pf0.w, pf1.w, pf2.w, pf3.w);\n\
             \x20       }}\n"
        )
    };

    format!(
        r#"{enable}struct GDims {{
    n: u32, k: u32, ldc: u32,
    bsa: u32, bsb: u32, bsc: u32, lda: u32, ldw: u32,
}};
@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> W: {w_type};
@group(0) @binding(2) var<storage, read_write> C: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> gd: GDims;
{bias_s}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const AQ: u32 = {aq}u;
const BQ: u32 = {bq}u;
const ASM: u32 = {asm}u;
const BSM: u32 = {bsm}u;
const BETA: u32 = {beta_s}u;
var<workgroup> A4: array<vec4<f32>, {asm2}>;
var<workgroup> B4: array<vec4<f32>, {bsm2}>;

@compute @workgroup_size(16, 16, 1)
fn gemm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let abase_v = wid.z * gd.bsa / 4u;
    let bbase_v = wid.z * gd.bsb / 4u;
    let cbase = wid.z * gd.bsc;
    let lda4 = gd.lda / 4u;
    let ldw4 = gd.ldw / 4u;
    let ag = tid & 31u;
    let ak4 = tid >> 5u;
    let bid = tid & 63u;
    let bc = bid & 31u;
    let bk4 = bid >> 5u;
    let bg = bc >> 1u;
    let bs = bc & 1u;
    let bp = (bg & 7u) + 8u * bs + 16u * (bg >> 3u);
    var pf0: vec4<f32>;
    var pf1: vec4<f32>;
    var pf2: vec4<f32>;
    var pf3: vec4<f32>;
{decl}{init}{load0}{store0}    var buf: u32 = 0u;
    for (var kb: u32 = 0u; kb * BK < gd.k; kb = kb + 1u) {{
        let more = (kb + 1u) * BK < gd.k;
        let nk = kb + 1u;
        workgroupBarrier();
        if (more) {{
{load1}        }}
        let abase4 = buf * ASM;
        let bbase4 = buf * BSM;
        var q0: u32 = 0u;
        loop {{
            if (q0 >= BK) {{ break; }}
{compute}            q0 = q0 + {unroll}u;
        }}
        if (more) {{
            let nb = 1u - buf;
{store1}            buf = nb;
        }}
    }}
{epi}}}
"#,
        enable = enable,
        w_type = w_type,
        bias_s = bias_s,
        bm = bm,
        bn = bn,
        bk = bk,
        aq = aq,
        bq = bq,
        asm = asm,
        bsm = bsm,
        asm2 = 2 * asm,
        bsm2 = 2 * bsm,
        beta_s = beta_s,
        unroll = UNROLL_Q,
        decl = decl,
        init = init,
        load0 = load_body("0u"),
        store0 = store_body("0u"),
        load1 = load_body("nk"),
        store1 = store_body("nb * ASM"),
        compute = compute,
        epi = epi,
    )
}

pub fn gemm_f32(transb: bool, beta: bool, bias: bool) -> String {
    if transb {
        gemm_f32_legacy_tiled(true, beta, bias, GEMM_TX, GEMM_TY, GEMM_BK, false)
    } else {
        gemm_coalesced_kmajor_128(beta, bias, false, false)
    }
}

pub fn gemm_f32_bias(beta: bool) -> String {
    gemm_f32(false, beta, true)
}

/// [`gemm_f32_bias`] with the ReLU folded into the epilogue.
pub fn gemm_f32_bias_relu() -> String {
    gemm_coalesced_kmajor_128(false, true, false, true)
}

pub fn gemm_f32_small(transb: bool, beta: bool, bias: bool) -> String {
    if transb {
        gemm_f32_legacy_tiled(true, beta, bias, 8, 8, 8, false)
    } else {
        gemm_coalesced(beta, bias, 8, 8, 8, 8, 8, false, false)
    }
}

pub fn gemm_f32_small_bias(beta: bool) -> String {
    gemm_f32_small(false, beta, true)
}

pub fn gemm_f32_small_relu() -> String {
    gemm_coalesced(false, true, 8, 8, 8, 8, 8, false, true)
}

/// 64×64 / 4×8 micro-tile / 8×16 threads, BK=8 (8,192 B smem, 32 accumulators).
pub fn gemm_f32_lowreg(transb: bool, beta: bool, bias: bool, relu_out: bool) -> String {
    if transb {
        gemm_f32_legacy_tiled(true, beta, bias, 8, 8, 8, relu_out)
    } else {
        gemm_coalesced(beta, bias, 4, 8, 8, 16, 8, false, relu_out)
    }
}

/// 64×64 / 4×4 micro-tile / 16×16 threads, BK=16 (16,384 B smem, 16 accumulators)
/// for DX12 iGPU compilers that spill 32-accumulator tiles.
pub fn gemm_f32_lowreg4(transb: bool, beta: bool, bias: bool, relu_out: bool) -> String {
    if transb {
        gemm_f32_legacy_tiled(true, beta, bias, 8, 8, 8, relu_out)
    } else {
        gemm_coalesced(beta, bias, 4, 4, 16, 16, 16, false, relu_out)
    }
}

pub fn gemm_f16w_bias(beta: bool) -> String {
    gemm_coalesced_kmajor_128(beta, true, true, false)
}

pub fn gemm_f16w_bias_relu() -> String {
    gemm_coalesced_kmajor_128(false, true, true, true)
}

pub fn gemm_f16w_small_bias(beta: bool) -> String {
    gemm_coalesced(beta, true, 8, 8, 8, 8, 8, true, false)
}

pub fn gemm_f16w_small_relu() -> String {
    gemm_coalesced(false, true, 8, 8, 8, 8, 8, true, true)
}

pub fn gemm_f16w_lowreg(beta: bool, relu_out: bool) -> String {
    gemm_coalesced(beta, true, 4, 8, 8, 16, 8, true, relu_out)
}

pub fn gemm_f16w_lowreg4(beta: bool, relu_out: bool) -> String {
    gemm_coalesced(beta, true, 4, 4, 16, 16, 16, true, relu_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_normal_and_signed_zero() {
        assert_eq!(f32_to_f16_checked(1.0).unwrap(), 0x3c00);
        assert_eq!(f32_to_f16_checked(-2.0).unwrap(), 0xc000);
        assert_eq!(f32_to_f16_checked(0.0).unwrap(), 0);
        assert_eq!(f32_to_f16_checked(-0.0).unwrap(), 0x8000);
        assert_eq!(f32_to_f16_checked(65504.0).unwrap(), 0x7bff);
        assert_eq!(f32_to_f16_checked(-65504.0).unwrap(), 0xfbff);
    }

    #[test]
    fn f16_rne_ties_to_even() {
        // Half-way between 1.0 and the next f16 (1 + 2^-10): keep even.
        assert_eq!(f32_to_f16_checked(1.0 + 2f32.powi(-11)).unwrap(), 0x3c00);
        // Half-way between 1+2^-10 and 1+2^-9: round up to even.
        assert_eq!(
            f32_to_f16_checked(1.0 + 3.0 * 2f32.powi(-11)).unwrap(),
            0x3c02
        );
        assert_eq!(f32_to_f16_checked(1.0 + 2f32.powi(-12)).unwrap(), 0x3c00);
        assert_eq!(
            f32_to_f16_checked(1.0 + 3.0 * 2f32.powi(-12)).unwrap(),
            0x3c01
        );
    }

    #[test]
    fn f16_subnormal_and_underflow() {
        let min_sub = 2f32.powi(-24);
        assert_eq!(f32_to_f16_checked(min_sub).unwrap(), 1);
        assert_eq!(f32_to_f16_checked(-min_sub).unwrap(), 0x8001);
        assert_eq!(f32_to_f16_checked(min_sub * 0.5).unwrap(), 0);
        assert_eq!(f32_to_f16_checked(min_sub * 1.5).unwrap(), 2); // tie to even
        assert_eq!(f32_to_f16_checked(min_sub * 2.5).unwrap(), 2);
        // Largest subnormal and the smallest normal.
        assert_eq!(f32_to_f16_checked(1023.0 * min_sub).unwrap(), 0x03ff);
        assert_eq!(f32_to_f16_checked(1024.0 * min_sub).unwrap(), 0x0400);
        let tiny = f32::from_bits(1); // smallest f32 subnormal
        assert_eq!(f32_to_f16_checked(tiny).unwrap(), 0);
        assert_eq!(f32_to_f16_checked(-tiny).unwrap(), 0x8000);
    }

    #[test]
    fn f16_rejects_out_of_range() {
        for x in [
            65520.0f32,
            78_505.48,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert!(f32_to_f16_checked(x).is_err(), "{x} must be rejected");
        }
    }

    #[test]
    fn f16_slice_and_round_trip() {
        let src = [0.0f32, -0.0, 1.0, -2.5, 0.125, 78_504.0 / 1000.0, 1024.0];
        let mut bits = Vec::new();
        f32_slice_to_f16_checked(&src, &mut bits).unwrap();
        assert_eq!(bits.len(), src.len());
        let mut again = vec![0xffffu16];
        f32_slice_to_f16_checked(&src[..2], &mut again).unwrap();
        assert_eq!(again, vec![0, 0x8000]);
        let back: Vec<f32> = bits.iter().map(|&h| f16_bits_to_f32(h)).collect();
        for (a, b) in src.iter().zip(back) {
            let tol = a.abs() * 2f32.powi(-11);
            assert!((a - b).abs() <= tol, "{a} -> {b}");
        }
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }
}
