//! Same-binary A/B switches and diagnostic flags.
//!
//! Every knob is an environment variable, read once per process into a
//! `OnceLock` so hot loops never touch the environment. The value is fixed at
//! first use: an A/B comparison must run two processes that each saw the same
//! configuration for their whole lifetime.
//!
//! The default is always the validated path, and every switch has a rollback
//! value that restores the older behaviour bit-for-bit. That is what lets the
//! timing scripts compare one binary instead of two builds on a machine whose
//! timings drift between runs.

use std::sync::OnceLock;

use crate::ctc::VOCAB;

// ---- CPU encoder ----

/// Same-binary rollback switch for the FSMN loop-nest swap. Both settings are
/// bit-identical — `_scratch` runs diff the full `SVS_TRACE` output — so this
/// exists only for paired A/B timing.
pub fn fsmn_flat() -> bool {
    static FLAT: OnceLock<bool> = OnceLock::new();
    *FLAT.get_or_init(|| std::env::var("SVS_FSMN_FLAT").map_or(true, |v| v != "0"))
}

/// Vocab tile width for the fused CTC projection + argmax.
///
/// `SVS_CTC_TILE=<n>` picks the width; `0` restores the monolithic t × VOCAB
/// logits buffer as the same-binary rollback. Both are bit-identical — k = 512
/// is one `kc` block at any width, so the per-logit reduction is unchanged and
/// the bias fold only reorders an addition — and the `SVS_TRACE` gate diffs the
/// two settings against each other. The default is 2048 (12 MB of tile at
/// t = 1504): a width sweep on 90s_en was monotone from 2048 to 16384 and
/// 2048 won 4/6 paired runs against 4096.
pub fn ctc_tile() -> usize {
    static W: OnceLock<usize> = OnceLock::new();
    let w = *W.get_or_init(|| {
        std::env::var("SVS_CTC_TILE")
            .ok()
            .filter(|v| !v.is_empty())
            .and_then(|v| v.parse().ok())
            .unwrap_or(2048)
    });
    if w == 0 {
        VOCAB
    } else {
        w.min(VOCAB)
    }
}

/// How many work chunks the `gemm` crate splits each GEMM into.
///
/// The default is two chunks per rayon thread rather than one. On a
/// heterogeneous CPU (here 8 P-cores + 12 E-cores) one chunk per thread leaves
/// every core holding exactly one chunk, so the slow E-cores dictate the finish
/// and the P-cores idle. Two each lets the P-cores steal the extra work.
/// Paired A/B on 90s_en, 6 interleaved rounds: 1145 ms vs 1223 ms, and the
/// faster setting won every one of the 6 pairs.
///
/// Only `m`/`n` are ever split, never `k`, so the f32 reduction order — and
/// therefore every output bit — is unchanged (verified against the 77-line
/// `SVS_TRACE` gate at 0 / 40 / 48). `SVS_GEMM_THREADS` overrides the default;
/// `0` asks for the crate's own "one per thread" behaviour. `_scratch/gbench
/// thr` sweeps the value.
pub fn gemm_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        // An empty value must count as "unset": shells make it easy to export a
        // variable as `""`, and `"".parse()` failing into `unwrap_or(0)` would
        // silently pick the crate default instead of the tuned one.
        std::env::var("SVS_GEMM_THREADS")
            .ok()
            .filter(|v| !v.is_empty())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| {
                let n = rayon::current_num_threads();
                // Two chunks per thread lets the P-cores steal from the E-cores
                // on a big hybrid (8P+12E: 40 chunks beat 20 by 6%). Apple
                // silicon saturates its shared memory system earlier: on an M4
                // (4P+6E, 10 rayon threads) 12 chunks beat 20 by 6.2% -- 393.8
                // vs 419.9 ms, 12 wins in 8/8 paired 15 s_en runs -- and 15 by
                // 1.6%. So macOS gets one and a bit chunks per thread; other
                // hosts keep the measured 2n.
                #[cfg(target_os = "macos")]
                {
                    n + 2
                }
                #[cfg(not(target_os = "macos"))]
                {
                    2 * n
                }
            })
    })
}

/// Same-binary rollback switch for the bias-folding experiment.
///
/// `SVS_BIAS_FOLD=1` (default) folds each bias into an elementwise pass that
/// had to run anyway; `SVS_BIAS_FOLD=0` falls back to the reference path of
/// pre-filling `dst` and letting the GEMM accumulate onto it. Both are
/// bit-identical (`_scratch/gbench bits`), so flipping this is a pure
/// performance A/B — and it lets a paired comparison run against one binary
/// instead of two builds on a machine whose timings drift 10% between runs.
pub fn bias_fold() -> bool {
    static FOLD: OnceLock<bool> = OnceLock::new();
    *FOLD.get_or_init(|| std::env::var("SVS_BIAS_FOLD").map_or(true, |v| v != "0"))
}

/// `SVS_GEMM_CACHE=max|min|off`: which core class's L1d geometry the `gemm`
/// tiling parameters are frozen to (`off` skips the freeze). See
/// `encoder_cpu::freeze_gemm_tiling` for why the value must be fixed before
/// the first GEMM.
pub fn gemm_cache_mode() -> Option<String> {
    std::env::var("SVS_GEMM_CACHE")
        .ok()
        .filter(|v| !v.is_empty())
}

/// `SVS_FUSE_RELU=0` falls back to the separate ReLU pass after `w1`
/// (the epilogue variant computes the same `max(acc + bias, 0)`).
pub fn fuse_relu() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("SVS_FUSE_RELU").map_or(true, |v| v != "0"))
}

/// `SVS_FUSE_MERGE=0` writes each attention head to its own buffer and runs the
/// separate merge pass (the fused form writes straight into `ctx`).
pub fn fuse_merge() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("SVS_FUSE_MERGE").map_or(true, |v| v != "0"))
}

/// `SVS_TILE_WIDE=0` puts the N=512/short-K projections back on the 64x64
/// tile (they otherwise use the 128x128 one, which halves their A/W re-reads).
pub fn tile_wide() -> bool {
    static W: OnceLock<bool> = OnceLock::new();
    *W.get_or_init(|| std::env::var("SVS_TILE_WIDE").map_or(true, |v| v != "0"))
}

/// `SVS_SEG_CONCAT=0` runs VAD segments one at a time instead of
/// concatenating them into one encoder pass (the pre-optimization behaviour,
/// and the paired A/B control for it).
pub fn seg_concat() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::var("SVS_SEG_CONCAT").map_or(true, |v| v != "0"))
}

/// `SVS_RB_FUSED=0` reads the transcript back through the one-shot
/// `readback_many` path (fresh staging buffer, extra queue sync) instead of the
/// reused staging buffer whose copies ride the graph's last submission.
pub fn rb_fused() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("SVS_RB_FUSED").map_or(true, |v| v != "0"))
}

/// `SVS_FSMN_TAP=0` uses the checkpoint's `[512][11]` weight layout instead of
/// the host-transposed tap-major copy.
pub fn fsmn_tap() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("SVS_FSMN_TAP").map_or(true, |v| v != "0"))
}

/// `SVS_FUSE_SPLIT=0` restores the full split pass (fused: K/V are read
/// straight from `qkv`, the split only writes Q).
pub fn fuse_split() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("SVS_FUSE_SPLIT").map_or(true, |v| v != "0"))
}

/// `SVS_TILE_SMALL=0` routes every GEMM through the 128×128 tile (the 64×64
/// short-clip tile is the default for `M <= 512`).
pub fn tile_small() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| std::env::var("SVS_TILE_SMALL").map_or(true, |v| v != "0"))
}

/// `SVS_FUSE_ADD=0` falls back to the separate residual `add` pass after the
/// memory block (the fused form does the same `src + mem` in that kernel).
pub fn fuse_add() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("SVS_FUSE_ADD").map_or(true, |v| v != "0"))
}

/// `SVS_CPU_PROF=1`: per-phase wall-clock accounting in the CPU encoder.
pub fn cpu_prof() -> bool {
    env_eq1("SVS_CPU_PROF")
}

/// `SVS_TRACE=1`: layered `{:.9}` + FNV hash trace, the bit-exactness gate.
pub fn trace() -> bool {
    env_eq1("SVS_TRACE")
}

/// `SVS_TRACE_FINE=1`: per-stage trace inside a layer, for bisecting drift.
pub fn trace_fine() -> bool {
    env_eq1("SVS_TRACE_FINE")
}

// ---- GPU encoder ----

/// `SVS_GPU_PROF=1`: per-dispatch timestamps (needs TIMESTAMP_QUERY).
pub fn gpu_prof() -> bool {
    env_eq1("SVS_GPU_PROF")
}

/// `SVS_GPU_CHUNK=N`: override the TDR batch size.
pub fn gpu_chunk() -> Option<usize> {
    std::env::var("SVS_GPU_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|c| *c > 0)
}

/// `SVS_GPU_STOP=N`: run only the first N recorded ops.
pub fn gpu_stop() -> usize {
    std::env::var("SVS_GPU_STOP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(usize::MAX)
}

/// `SVS_GPU_DUMP_OPS=1`: print every recorded op.
pub fn gpu_dump_ops() -> bool {
    env_eq1("SVS_GPU_DUMP_OPS")
}

/// `SVS_NO_PIPE_CACHE=1`: do not request `Features::PIPELINE_CACHE` or load a
/// persisted cache. Pipelines are still compiled exactly as before.
pub fn no_pipe_cache() -> bool {
    env_eq1("SVS_NO_PIPE_CACHE")
}

/// `SVS_NO_SUBGROUP=1`: do not request `Features::SUBGROUP`.
pub fn no_subgroup() -> bool {
    env_eq1("SVS_NO_SUBGROUP")
}

/// `SVS_NO_FLASH=1`: roll back to the split + QK + softmax + PV path.
pub fn no_flash() -> bool {
    env_eq1("SVS_NO_FLASH")
}

/// `SVS_NO_CTC_TILE=1`: restore the monolithic `[pad, CTC_PAD]` logits and argmax.
pub fn no_ctc_tile() -> bool {
    env_eq1("SVS_NO_CTC_TILE")
}

/// `SVS_NO_F16=1`: do not request `Features::SHADER_F16`.
pub fn no_f16() -> bool {
    env_eq1("SVS_NO_F16")
}

/// Roll back Stage 3 coalesced `vec4` GEMM (and low-register iGPU tile) to the
/// legacy scalar-gather GEMM for same-binary A/B comparison.
pub fn gemm_legacy() -> bool {
    env_eq1("SVS_GEMM_LEGACY")
}

/// `SVS_USE_PT=1`: force the legacy `model.pt` loader even when a
/// `model.safetensors` is present.
pub fn use_pt() -> bool {
    env_eq1("SVS_USE_PT")
}

/// `SVS_GPU_DEBUG=1`: scan the intermediate activations after the run.
pub fn gpu_debug() -> bool {
    env_eq1("SVS_GPU_DEBUG")
}

fn env_eq1(name: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some("1")
}
