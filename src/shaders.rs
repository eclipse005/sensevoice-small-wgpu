//! Small compute shaders. The GEMM itself lives in `gemm_f32`.

/// Source by shader name, for the offline naga/barrier regression tests.
pub fn source(name: &str) -> String {
    match name {
        "layernorm" => layernorm(),
        "split_qkv" => split_qkv(),
        "merge_heads" => merge_heads(),
        "fsmn" => fsmn(),
        "fsmn_rows" => fsmn_rows(),
        "fsmn_plain" => fsmn_plain(),
        "fsmn_rows_plain" => fsmn_rows_plain(),
        "softmax" => softmax(),
        "softmax_sg" => softmax_sg(),
        "softmax_cached" => softmax_cached(),
        "softmax_cached_sg" => softmax_cached_sg(),
        "softmax_plain" => softmax_plain(),
        "softmax_plain_sg" => softmax_plain_sg(),
        "softmax_cached_plain" => softmax_cached_plain(),
        "softmax_cached_plain_sg" => softmax_cached_plain_sg(),
        "add" => add(),
        "relu" => relu(),
        "argmax" => argmax(),
        "argmax_sg" => argmax_sg(),
        "argmax_tile" => argmax_tile(),
        "argmax_tile_sg" => argmax_tile_sg(),
        "fbank" => fbank(),
        "fbank_sg" => fbank_sg(),
        "lfr_features" => lfr_features(),
        "lfr_features_sg" => lfr_features_sg(),
        other => panic!("unknown shader {other}"),
    }
}

/// Largest row the cached-softmax workgroup staging can hold.
/// `red[256] + row[3584]` is 15,360 bytes, below the 16 KiB WebGPU floor.
pub const SOFT_CACHE_MAX: u32 = 3584;
pub const SOFT_CACHE_SMEM: u32 = (256 + SOFT_CACHE_MAX) * 4;

/// A warp-per-row form (registers plus `subgroupShuffleXor`, no shared
/// staging and no barriers) was implemented and measured: it passes the gold
/// token gate but is neutral end-to-end (127.2 vs 127.3 ms encode on 15 s_en,
/// six interleaved runs), and replaying the shipped kernel twice costs what
/// replaying a GEMM twice does. The serial one-lane chain is therefore not what
/// limits this kernel, so the validated association stays.
pub fn layernorm() -> String {
    // One row is 128–140 vec4s. Four rows share a 128-thread workgroup whose
    // 32-lane row groups stage the row into shared memory with coalesced
    // loads, then **one lane** per row accumulates it in element order — the
    // exact sequential association the one-thread-per-row form used, so the
    // result is bit-identical — while the other 31 lanes go idle for those two
    // loops and rejoin for the elementwise write. Staging is what buys the
    // parallelism: without it every row is a chain of scalar-latency loads
    // with one warp per SM to hide them.
    "struct LnCfg { d: u32, eps: f32, _a: u32, _b: u32 };

@group(0) @binding(0) var<storage, read>       Src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       Wgt: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       Bia: array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             cfg: LnCfg;
@group(0) @binding(4) var<storage, read_write> Dst: array<vec4<f32>>;

const ROWQ: u32 = 140u;
var<workgroup> tile: array<vec4<f32>, 560>;
var<workgroup> stats: array<f32, 8>;

@compute @workgroup_size(128)
fn layernorm(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    let g = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 4u + g;
    let d = cfg.d;
    let dv = d / 4u;
    let base = row * dv;
    for (var c: u32 = lane; c < dv; c = c + 32u) {
        tile[g * ROWQ + c] = Src[base + c];
    }
    workgroupBarrier();
    if (lane == 0u) {
        var mean = 0.0;
        let full = dv / 4u;
        for (var i: u32 = 0u; i < full; i = i + 1u) {
            let c = i * 4u;
            let v0 = tile[g * ROWQ + c];
            let v1 = tile[g * ROWQ + c + 1u];
            let v2 = tile[g * ROWQ + c + 2u];
            let v3 = tile[g * ROWQ + c + 3u];
            mean = mean + v0.x;
            mean = mean + v0.y;
            mean = mean + v0.z;
            mean = mean + v0.w;
            mean = mean + v1.x;
            mean = mean + v1.y;
            mean = mean + v1.z;
            mean = mean + v1.w;
            mean = mean + v2.x;
            mean = mean + v2.y;
            mean = mean + v2.z;
            mean = mean + v2.w;
            mean = mean + v3.x;
            mean = mean + v3.y;
            mean = mean + v3.z;
            mean = mean + v3.w;
        }
        for (var c: u32 = full * 4u; c < dv; c = c + 1u) {
            let v = tile[g * ROWQ + c];
            mean = mean + v.x;
            mean = mean + v.y;
            mean = mean + v.z;
            mean = mean + v.w;
        }
        stats[g * 2u] = mean / f32(d);
    }
    workgroupBarrier();
    let mean = stats[g * 2u];
    if (lane == 0u) {
        var var_ = 0.0;
        let full = dv / 4u;
        for (var i: u32 = 0u; i < full; i = i + 1u) {
            let c = i * 4u;
            let z0 = tile[g * ROWQ + c] - vec4<f32>(mean);
            let z1 = tile[g * ROWQ + c + 1u] - vec4<f32>(mean);
            let z2 = tile[g * ROWQ + c + 2u] - vec4<f32>(mean);
            let z3 = tile[g * ROWQ + c + 3u] - vec4<f32>(mean);
            var_ = var_ + z0.x * z0.x;
            var_ = var_ + z0.y * z0.y;
            var_ = var_ + z0.z * z0.z;
            var_ = var_ + z0.w * z0.w;
            var_ = var_ + z1.x * z1.x;
            var_ = var_ + z1.y * z1.y;
            var_ = var_ + z1.z * z1.z;
            var_ = var_ + z1.w * z1.w;
            var_ = var_ + z2.x * z2.x;
            var_ = var_ + z2.y * z2.y;
            var_ = var_ + z2.z * z2.z;
            var_ = var_ + z2.w * z2.w;
            var_ = var_ + z3.x * z3.x;
            var_ = var_ + z3.y * z3.y;
            var_ = var_ + z3.z * z3.z;
            var_ = var_ + z3.w * z3.w;
        }
        for (var c: u32 = full * 4u; c < dv; c = c + 1u) {
            let z = tile[g * ROWQ + c] - vec4<f32>(mean);
            var_ = var_ + z.x * z.x;
            var_ = var_ + z.y * z.y;
            var_ = var_ + z.z * z.z;
            var_ = var_ + z.w * z.w;
        }
        stats[g * 2u + 1u] = 1.0 / sqrt(var_ / f32(d) + cfg.eps);
    }
    workgroupBarrier();
    let inv = stats[g * 2u + 1u];
    for (var c: u32 = lane; c < dv; c = c + 32u) {
        Dst[base + c] = (tile[g * ROWQ + c] - vec4<f32>(mean)) * vec4<f32>(inv) * Wgt[c] + Bia[c];
    }
}
"
    .to_string()
}
pub fn split_qkv() -> String {
    "struct SplitCfg { t_pad: u32, t_valid: u32, scale: f32, skip_kv: u32 };
@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> cfg: SplitCfg;

@compute @workgroup_size(128, 1, 1)
fn split(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d4 = gid.x;
    let h = gid.y;
    let t = gid.z;
    if (d4 >= 32u || h >= 4u || t >= cfg.t_pad) { return; }
    let dst = (h * cfg.t_pad + t) * 32u + d4;
    if (t >= cfg.t_valid) {
        Q[dst] = vec4<f32>(0.0);
        if (cfg.skip_kv == 0u) {
            K[dst] = vec4<f32>(0.0);
            V[dst] = vec4<f32>(0.0);
        }
        return;
    }
    let base = t * 1536u + h * 128u + d4 * 4u;
    Q[dst] = vec4<f32>(
        Qkv[base] * cfg.scale,
        Qkv[base + 1u] * cfg.scale,
        Qkv[base + 2u] * cfg.scale,
        Qkv[base + 3u] * cfg.scale,
    );
    if (cfg.skip_kv == 0u) {
        K[dst] = vec4<f32>(Qkv[base + 512u], Qkv[base + 513u], Qkv[base + 514u], Qkv[base + 515u]);
        V[dst] = vec4<f32>(Qkv[base + 1024u], Qkv[base + 1025u], Qkv[base + 1026u], Qkv[base + 1027u]);
    }
}
"
    .to_string()
}

pub fn merge_heads() -> String {
    "struct MergeCfg { t_pad: u32, t_valid: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> Av: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> Ctx: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> cfg: MergeCfg;

@compute @workgroup_size(128, 1, 1)
fn merge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d4 = gid.x;
    let h = gid.y;
    let t = gid.z;
    if (d4 >= 32u || h >= 4u || t >= cfg.t_pad) { return; }
    var val = vec4<f32>(0.0);
    if (t < cfg.t_valid) {
        val = Av[(h * cfg.t_pad + t) * 32u + d4];
    }
    Ctx[t * 128u + h * 32u + d4] = val;
}
"
    .to_string()
}

pub fn fsmn() -> String {
    // `cfg._p0` is the residual mode: 1 adds the layer input (`Src`) to the
    // memory output and stores the sum directly, which is what the separate
    // `add` pass used to do — the same `src + (acc + v)` association, one pass
    // fewer. 0 stores the memory output alone (layer 0).
    "struct FsmnCfg { t_valid: u32, t_pad: u32, mode: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
/// Tap-major, `[11][512]`: the host transposes the `[512][11]` checkpoint so
/// the per-tap weight read walks `c` contiguously.
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<uniform> cfg: FsmnCfg;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<storage, read> Src: array<f32>;
/// Concatenated-segment runs put several utterances in one sequence; every
/// row carries its segment id and this pass only crosses rows that share it.
/// Single-utterance runs fill the buffer with one id, which reproduces the
/// plain `t_valid` masking exactly.
@group(0) @binding(5) var<storage, read> Ids: array<u32>;

@compute @workgroup_size(256)
fn fsmn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let t = gid.y;
    let at = t * 512u + c;
    if (c >= 512u || t >= cfg.t_pad) { return; }
    if (t >= cfg.t_valid) {
        Out[at] = select(0.0, Src[at], cfg.mode == 1u);
        return;
    }
    var acc = 0.0;
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        let src = i32(t + k) - 5;
        if (src >= 0 && u32(src) < cfg.t_valid && Ids[u32(src)] == Ids[t]) {
            let v = Qkv[u32(src) * 1536u + 1024u + c];
            acc = acc + v * W[k * 512u + c];
        }
    }
    let v = Qkv[t * 1536u + 1024u + c];
    let mem = acc + v;
    Out[at] = select(mem, Src[at] + mem, cfg.mode == 1u);
}
"
    .to_string()
}

/// The original `[512][11]` weight layout (the same kernel indexed at a
/// stride-11 gather); `SVS_FSMN_TAP=0` selects this and the host uploads the
/// untransposed weights.
pub fn fsmn_rows() -> String {
    "struct FsmnCfg { t_valid: u32, t_pad: u32, mode: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<uniform> cfg: FsmnCfg;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<storage, read> Src: array<f32>;
@group(0) @binding(5) var<storage, read> Ids: array<u32>;

@compute @workgroup_size(256)
fn fsmn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let t = gid.y;
    let at = t * 512u + c;
    if (c >= 512u || t >= cfg.t_pad) { return; }
    if (t >= cfg.t_valid) {
        Out[at] = select(0.0, Src[at], cfg.mode == 1u);
        return;
    }
    var acc = 0.0;
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        let src = i32(t + k) - 5;
        if (src >= 0 && u32(src) < cfg.t_valid && Ids[u32(src)] == Ids[t]) {
            let v = Qkv[u32(src) * 1536u + 1024u + c];
            acc = acc + v * W[c * 11u + k];
        }
    }
    let v = Qkv[t * 1536u + 1024u + c];
    let mem = acc + v;
    Out[at] = select(mem, Src[at] + mem, cfg.mode == 1u);
}
"
    .to_string()
}

pub fn softmax() -> String {
    "struct SoftCfg { t_valid: u32, t_pad: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<uniform> cfg: SoftCfg;
@group(0) @binding(2) var<storage, read> Ids: array<u32>;
var<workgroup> red: array<f32, 256>;

fn score_at(row: u32, j: u32) -> f32 {
    return S[row * cfg.t_pad + j];
}

@compute @workgroup_size(256)
fn softmax(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let lane = lid.x;
    let n = cfg.t_pad;
    let valid = cfg.t_valid;
    // `wid.x` is head-major over the (head, frame) grid; the segment id is
    // indexed by frame, so fold the head back out.
    let me_id = Ids[row % n];
    var m = -1.0e30;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        if (Ids[j] == me_id) { m = max(m, score_at(row, j)); }
    }
    red[lane] = m;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = max(red[lane], red[lane + off]); }
        workgroupBarrier();
    }
    let maxv = red[0];
    // All lanes must finish reading `red[0]` before lane 0 overwrites it
    // with the partial sum. Without this, late lanes can read `sum` as
    // `maxv` and produce inf/NaN on DX12.
    workgroupBarrier();
    var sum = 0.0;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        if (Ids[j] == me_id) { sum = sum + exp(score_at(row, j) - maxv); }
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = red[lane] + red[lane + off]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    for (var j: u32 = lane; j < n; j = j + 256u) {
        var v = 0.0;
        if (j < valid && Ids[j] == me_id) { v = exp(score_at(row, j) - maxv) * inv; }
        S[row * n + j] = v;
    }
}
"
    .to_string()
}

/// [`softmax`] with the row staged in shared memory: one coalesced global read
/// and one write instead of three reads and a write. Used for rows up to
/// `SOFT_CACHE` wide; longer rows take the direct kernel. The lane-strided
/// scan and the tree are the same, so the values are unchanged.
pub fn softmax_cached() -> String {
    "struct SoftCfg { t_valid: u32, t_pad: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<uniform> cfg: SoftCfg;
@group(0) @binding(2) var<storage, read> Ids: array<u32>;
var<workgroup> red: array<f32, 256>;
var<workgroup> row: array<f32, 3584>;

@compute @workgroup_size(256)
fn softmax_cached(@builtin(workgroup_id) wid: vec3<u32>,
                  @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wid.x;
    let lane = lid.x;
    let n = cfg.t_pad;
    let valid = cfg.t_valid;
    // Head-major grid: the id array is indexed by frame.
    let me_id = Ids[r % n];
    for (var j: u32 = lane; j < n; j = j + 256u) {
        row[j] = S[r * n + j];
    }
    var m = -1.0e30;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        if (Ids[j] == me_id) { m = max(m, row[j]); }
    }
    red[lane] = m;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = max(red[lane], red[lane + off]); }
        workgroupBarrier();
    }
    let maxv = red[0];
    // All lanes must finish reading `red[0]` before lane 0 overwrites it
    // with the partial sum. Without this, late lanes can read `sum` as
    // `maxv` and produce inf/NaN on DX12.
    workgroupBarrier();
    var sum = 0.0;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        if (Ids[j] == me_id) { sum = sum + exp(row[j] - maxv); }
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = red[lane] + red[lane + off]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    for (var j: u32 = lane; j < n; j = j + 256u) {
        var v = 0.0;
        if (j < valid && Ids[j] == me_id) { v = exp(row[j] - maxv) * inv; }
        S[r * n + j] = v;
    }
}
"
    .to_string()
}

pub fn add() -> String {
    "struct AddCfg { n: u32, mode: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> D: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> cfg: AddCfg;

@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i * 4u >= cfg.n) { return; }
    var o = B[i];
    if (cfg.mode == 1u) {
        o = A[i] + B[i];
    }
    D[i] = o;
}
"
    .to_string()
}

pub fn relu() -> String {
    "struct NCfg { n: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> cfg: NCfg;

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i * 4u >= cfg.n) { return; }
    X[i] = max(X[i], vec4<f32>(0.0));
}
"
    .to_string()
}

pub fn argmax() -> String {
    "struct ArgCfg { t_valid: u32, n_vocab: u32, stride: u32, ban: u32 };
@group(0) @binding(0) var<storage, read> Logits: array<f32>;
@group(0) @binding(1) var<uniform> cfg: ArgCfg;
@group(0) @binding(2) var<storage, read_write> Ids: array<u32>;
var<workgroup> bestv: array<f32, 256>;
var<workgroup> besti: array<u32, 256>;
var<workgroup> seen: array<u32, 256>;

@compute @workgroup_size(256)
fn argmax(@builtin(workgroup_id) wid: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let lane = lid.x;
    let n = cfg.n_vocab;
    var bv = -1.0e30;
    var bi = 0u;
    var sn = 0u;
    for (var c: u32 = lane; c < n; c = c + 256u) {
        if (c != cfg.ban) {
        let v = Logits[row * cfg.stride + c];
        if (sn == 0u || v > bv) {
            bv = v;
            bi = c;
            sn = 1u;
        }
        }
    }
    bestv[lane] = bv;
    besti[lane] = bi;
    seen[lane] = sn;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) {
            let os = seen[lane + off];
            let ov = bestv[lane + off];
            let oi = besti[lane + off];
            if (os == 1u && (seen[lane] == 0u || ov > bestv[lane] || (ov == bestv[lane] && oi < besti[lane]))) {
                bestv[lane] = ov;
                besti[lane] = oi;
                seen[lane] = 1u;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        Ids[row] = besti[0];
    }
}
"
    .to_string()
}

// WGSL subgroup builtins are available without `enable subgroups;` in
// naga/wgpu; the directive itself is unimplemented. Each `_sg` variant below
// replaces only the classic tree reduction with a two-level subgroup form:
// each subgroup reduces its own lanes, lane 0 publishes into `red`, then every
// lane folds the per-subgroup values using strided subgroup-wide lanes. This
// works for any subgroup size from 4 through 128 and keeps all collectives in
// uniform control flow.
fn sg_entry_args() -> &'static str {
    ",\n           @builtin(subgroup_size) sg_size: u32,\n           @builtin(subgroup_invocation_id) sg_lane: u32,\n           @builtin(subgroup_id) sg_id: u32,\n           @builtin(num_subgroups) num_sg: u32"
}

fn rename_entry_with_sg(src: &mut String, name: &str) {
    let needle = format!("fn {name}(");
    let at = src
        .find(&needle)
        .unwrap_or_else(|| panic!("{name}: entry not found"));
    let brace = src[at..]
        .find('{')
        .unwrap_or_else(|| panic!("{name}: signature end not found"))
        + at;
    let close = src[at..brace]
        .rfind(')')
        .unwrap_or_else(|| panic!("{name}: signature close not found"))
        + at;
    src.replace_range(close..close, sg_entry_args());
    src.replace_range(at + 3..at + 3 + name.len(), &format!("{name}_sg"));
}

fn sg_softmax(kernel: &str, name: &str) -> String {
    let tree_max = "    red[lane] = m;\n    workgroupBarrier();\n    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {\n        if (lane < off) { red[lane] = max(red[lane], red[lane + off]); }\n        workgroupBarrier();\n    }\n    let maxv = red[0];\n    // All lanes must finish reading `red[0]` before lane 0 overwrites it\n    // with the partial sum. Without this, late lanes can read `sum` as\n    // `maxv` and produce inf/NaN on DX12.\n    workgroupBarrier();";
    let tree_sum = "    red[lane] = sum;\n    workgroupBarrier();\n    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {\n        if (lane < off) { red[lane] = red[lane] + red[lane + off]; }\n        workgroupBarrier();\n    }\n    let inv = 1.0 / red[0];";
    let sg_max = "    let sg_m = subgroupMax(m);\n    if (sg_lane == 0u) { red[sg_id] = sg_m; }\n    workgroupBarrier();\n    var mv = -1.0e30;\n    for (var k: u32 = sg_lane; k < num_sg; k = k + sg_size) {\n        mv = max(mv, red[k]);\n    }\n    let maxv = subgroupMax(mv);\n    workgroupBarrier();";
    let sg_sum = "    let sg_s = subgroupAdd(sum);\n    if (sg_lane == 0u) { red[sg_id] = sg_s; }\n    workgroupBarrier();\n    var sv = 0.0;\n    for (var k: u32 = sg_lane; k < num_sg; k = k + sg_size) {\n        sv = sv + red[k];\n    }\n    let inv = 1.0 / subgroupAdd(sv);";
    let mut src = kernel.to_string();
    assert!(src.contains(tree_max), "{name}: max tree not found");
    assert!(src.contains(tree_sum), "{name}: sum tree not found");
    src = src.replace(tree_max, sg_max).replace(tree_sum, sg_sum);
    src = src.replace(
        "var<workgroup> red: array<f32, 256>;",
        "var<workgroup> red: array<f32, 64>;",
    );
    rename_entry_with_sg(&mut src, name);
    src
}

pub fn softmax_sg() -> String {
    sg_softmax(&softmax(), "softmax")
}
pub fn softmax_plain_sg() -> String {
    sg_softmax(&softmax_plain(), "softmax_plain")
}
pub fn softmax_cached_sg() -> String {
    sg_softmax(&softmax_cached(), "softmax_cached")
}
pub fn softmax_cached_plain_sg() -> String {
    sg_softmax(&softmax_cached_plain(), "softmax_cached_plain")
}

fn sg_lane_add(src: &mut String, name: &str) {
    let tree = "    red[lid.x] = part;\n    workgroupBarrier();\n    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {\n        if (lid.x < off) { red[lid.x] = red[lid.x] + red[lid.x + off]; }\n        workgroupBarrier();\n    }";
    let sg = "    let sg_part = subgroupAdd(part);\n    if (sg_lane == 0u) { red[sg_id] = sg_part; }\n    workgroupBarrier();\n    var total = 0.0;\n    for (var k: u32 = sg_lane; k < num_sg; k = k + sg_size) {\n        total = total + red[k];\n    }\n    let mean_total = subgroupAdd(total);";
    assert!(src.contains(tree), "{name}: add tree not found");
    *src = src.replace(tree, sg);
    rename_entry_with_sg(src, name);
    *src = src.replace(
        "var<workgroup> red: array<f32, 128>;",
        "var<workgroup> red: array<f32, 32>;",
    );
    *src = src.replace(
        "let mean = red[0] / 400.0;",
        "let mean = mean_total / 400.0;",
    );
    *src = src.replace(
        "if (lid.x == 0u) { RowSum[cfg._p1 + lr] = red[0]; }",
        "if (sg_id == 0u && sg_lane == 0u) { RowSum[cfg._p1 + lr] = mean_total; }",
    );
}

pub fn fbank_sg() -> String {
    let mut src = fbank();
    sg_lane_add(&mut src, "fbank");
    src
}

pub fn lfr_features_sg() -> String {
    let mut src = lfr_features();
    sg_lane_add(&mut src, "lfr_features");
    src
}

/// Subgroup variant of [`argmax`], with the same max-value / lower-index
/// tie-breaking as [`argmax_tile_sg`].
pub fn argmax_sg() -> String {
    let src = argmax();
    let tree = "    bestv[lane] = bv;\n    besti[lane] = bi;\n    seen[lane] = sn;\n    workgroupBarrier();\n    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {\n        if (lane < off) {\n            let os = seen[lane + off];\n            let ov = bestv[lane + off];\n            let oi = besti[lane + off];\n            if (os == 1u && (seen[lane] == 0u || ov > bestv[lane] || (ov == bestv[lane] && oi < besti[lane]))) {\n                bestv[lane] = ov;\n                besti[lane] = oi;\n                seen[lane] = 1u;\n            }\n        }\n        workgroupBarrier();\n    }\n    if (lane == 0u) {\n        Ids[row] = besti[0];\n    }";
    let sg = "    let sg_v = subgroupMax(bv);\n    let sg_cand = select(0xffffffffu, bi, sn == 1u && bv == sg_v);\n    let sg_i = subgroupMin(sg_cand);\n    let sg_seen = subgroupMax(sn);\n    if (sg_lane == 0u) {\n        bestv[sg_id] = sg_v;\n        besti[sg_id] = sg_i;\n        seen[sg_id] = sg_seen;\n    }\n    workgroupBarrier();\n    var tv = -1.0e30;\n    var ti = 0xffffffffu;\n    var ts = 0u;\n    for (var k: u32 = sg_lane; k < num_sg; k = k + sg_size) {\n        if (seen[k] == 1u && (ts == 0u || bestv[k] > tv ||\n                              (bestv[k] == tv && besti[k] < ti))) {\n            tv = bestv[k];\n            ti = besti[k];\n            ts = 1u;\n        }\n    }\n    let total_v = subgroupMax(tv);\n    let total_cand = select(0xffffffffu, ti, ts == 1u && tv == total_v);\n    let total_i = subgroupMin(total_cand);\n    if (sg_id == 0u && sg_lane == 0u) {\n        Ids[row] = total_i;\n    }";
    assert!(src.contains(tree), "argmax: tree not found");
    let mut src = src.replace(tree, sg);
    rename_entry_with_sg(&mut src, "argmax");
    src.replace("var<workgroup> bestv: array<f32, 256>;\nvar<workgroup> besti: array<u32, 256>;\nvar<workgroup> seen: array<u32, 256>;", "var<workgroup> bestv: array<f32, 64>;\nvar<workgroup> besti: array<u32, 64>;\nvar<workgroup> seen: array<u32, 64>;")
}

/// GPU frontend stage 1: one workgroup per frame. Applies the same window and
/// pre-emphasis as `frontend.rs`, runs a 512-point radix-2 FFT in shared
/// memory (bit-reversed input, natural output, the same negative-exponent
/// convention as rustfft), and reduces the power spectrum through the mel
/// filterbank to one log-mel row.
pub fn fbank() -> String {
    "struct FbankCfg { n_samples: u32, n_frames: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> Wave: array<f32>;
@group(0) @binding(1) var<storage, read> Window: array<f32>;
@group(0) @binding(2) var<storage, read> Mel: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<uniform> cfg: FbankCfg;

var<workgroup> spec: array<vec2<f32>, 512>;
var<workgroup> pw: array<f32, 257>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn fbank(@builtin(workgroup_id) wid: vec3<u32>,
         @builtin(local_invocation_id) lid: vec3<u32>) {
    let f = wid.y * 32768u + wid.x;
    if (f >= cfg.n_frames) { return; }
    let start = f * 160u;
    var part = 0.0;
    for (var i: u32 = lid.x; i < 400u; i = i + 128u) {
        part = part + Wave[start + i] * 32768.0;
    }
    red[lid.x] = part;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (lid.x < off) { red[lid.x] = red[lid.x] + red[lid.x + off]; }
        workgroupBarrier();
    }
    let mean = red[0] / 400.0;
    for (var i: u32 = lid.x; i < 512u; i = i + 128u) {
        var re = 0.0;
        if (i < 400u) {
            let cur = Wave[start + i] * 32768.0 - mean;
            if (i == 0u) {
                re = (cur - 0.97 * cur) * Window[0];
            } else {
                re = (cur - 0.97 * (Wave[start + i - 1u] * 32768.0 - mean)) * Window[i];
            }
        }
        spec[i] = vec2<f32>(re, 0.0);
    }
    workgroupBarrier();
    for (var e: u32 = 0u; e < 4u; e = e + 1u) {
        let i = lid.x + e * 128u;
        var r = 0u;
        var v = i;
        for (var b: u32 = 0u; b < 9u; b = b + 1u) {
            r = (r << 1u) | (v & 1u);
            v = v >> 1u;
        }
        if (i < r) {
            let t = spec[i];
            spec[i] = spec[r];
            spec[r] = t;
        }
    }
    workgroupBarrier();
    for (var s: u32 = 1u; s <= 9u; s = s + 1u) {
        let m = 1u << s;
        let half = m >> 1u;
        for (var e: u32 = 0u; e < 2u; e = e + 1u) {
            let b = lid.x + e * 128u;
            let grp = b / half;
            let j = b % half;
            let i0 = grp * m + j;
            let i1 = i0 + half;
            let ang = -6.283185307179586 * f32(j) / f32(m);
            let w = vec2<f32>(cos(ang), sin(ang));
            let u = spec[i0];
            let t = vec2<f32>(w.x * spec[i1].x - w.y * spec[i1].y,
                              w.x * spec[i1].y + w.y * spec[i1].x);
            spec[i0] = u + t;
            spec[i1] = u - t;
        }
        workgroupBarrier();
    }
    // The power spectrum is computed once into shared memory: every mel bin
    // needs all 257 bins, so deriving it inside the mel loop would repeat the
    // same 514 multiplies eighty times.
    for (var k: u32 = lid.x; k < 257u; k = k + 128u) {
        let c = spec[k];
        pw[k] = c.x * c.x + c.y * c.y;
    }
    workgroupBarrier();
    if (lid.x < 80u) {
        var acc = 0.0;
        for (var k: u32 = 0u; k < 257u; k = k + 1u) {
            acc = acc + pw[k] * Mel[lid.x * 257u + k];
        }
        Out[f * 80u + lid.x] = log(max(acc, 1.1920929e-7));
    }
}
"
    .to_string()
}

/// GPU frontend stage 2: one workgroup per output row. Rows `0..4` are the
/// query embeddings (language / event / itn), the rest gather their LFR window
/// out of the fbank rows (`clamp(lr*6 + m - 3)`, which reproduces the CPU's
/// prefix/suffix padding because both are copies of the boundary frame), apply
/// CMVN, then add the sinusoidal positions encoding and the `sqrt(512)` scale
/// in the same order as `frontend.rs`. LFR rows also write their CMVN sum, the
/// `feat_sum` diagnostic.
pub fn lfr_features() -> String {
    "struct LfrCfg { n_fbank: u32, n_lfr: u32, t: u32, lid: u32, itn: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> Fbank: array<f32>;
@group(0) @binding(1) var<storage, read> Embed: array<f32>;
@group(0) @binding(2) var<storage, read> Shift: array<f32>;
@group(0) @binding(3) var<storage, read> Scale: array<f32>;
@group(0) @binding(4) var<storage, read> PosInv: array<f32>;
@group(0) @binding(5) var<storage, read_write> RowSum: array<f32>;
@group(0) @binding(6) var<storage, read_write> X: array<f32>;
@group(0) @binding(7) var<uniform> cfg: LfrCfg;

var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn lfr_features(@builtin(workgroup_id) wid: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let xrow = cfg._p0 + row;
    let scale = sqrt(512.0);
    if (row < 4u) {
        let ids = array<u32, 4>(cfg.lid, 1u, 2u, cfg.itn);
        let base = ids[row] * 560u;
        for (var j: u32 = lid.x; j < 560u; j = j + 128u) {
            var v = Embed[base + j] * scale;
            let pos = f32(row + 1u);
            if (j < 280u) {
                v = v + sin(pos * PosInv[j]);
            } else {
                v = v + cos(pos * PosInv[j - 280u]);
            }
            X[xrow * 560u + j] = v;
        }
        return;
    }
    let lr = row - 4u;
    var part = 0.0;
    for (var j: u32 = lid.x; j < 560u; j = j + 128u) {
        let m = j / 80u;
        let c = j % 80u;
        var idx = i32(lr * 6u + m) - 3;
        if (idx < 0) { idx = 0; }
        let last = i32(cfg.n_fbank) - 1;
        if (idx > last) { idx = last; }
        var v = (Fbank[u32(idx) * 80u + c] + Shift[j]) * Scale[j];
        part = part + v;
        v = v * scale;
        let pos = f32(row + 1u);
        if (j < 280u) {
            v = v + sin(pos * PosInv[j]);
        } else {
            v = v + cos(pos * PosInv[j - 280u]);
        }
        X[xrow * 560u + j] = v;
    }
    red[lid.x] = part;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (lid.x < off) { red[lid.x] = red[lid.x] + red[lid.x + off]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { RowSum[cfg._p1 + lr] = red[0]; }
}
"
    .to_string()
}

/// Pre-segment-mask variant: single-utterance runs take this one, so the
/// per-element mask check never runs on the plain path.
pub fn softmax_plain() -> String {
    "struct SoftCfg { t_valid: u32, t_pad: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<uniform> cfg: SoftCfg;
var<workgroup> red: array<f32, 256>;

fn score_at(row: u32, j: u32) -> f32 {
    return S[row * cfg.t_pad + j];
}

@compute @workgroup_size(256)
fn softmax_plain(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let lane = lid.x;
    let n = cfg.t_pad;
    let valid = cfg.t_valid;
    var m = -1.0e30;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        m = max(m, score_at(row, j));
    }
    red[lane] = m;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = max(red[lane], red[lane + off]); }
        workgroupBarrier();
    }
    let maxv = red[0];
    // All lanes must finish reading `red[0]` before lane 0 overwrites it
    // with the partial sum. Without this, late lanes can read `sum` as
    // `maxv` and produce inf/NaN on DX12.
    workgroupBarrier();
    var sum = 0.0;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        sum = sum + exp(score_at(row, j) - maxv);
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = red[lane] + red[lane + off]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    for (var j: u32 = lane; j < n; j = j + 256u) {
        var v = 0.0;
        if (j < valid) { v = exp(score_at(row, j) - maxv) * inv; }
        S[row * n + j] = v;
    }
}
"
    .to_string()
}

/// Pre-segment-mask variant: single-utterance runs take this one, so the
/// per-element mask check never runs on the plain path.
pub fn softmax_cached_plain() -> String {
    "struct SoftCfg { t_valid: u32, t_pad: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<uniform> cfg: SoftCfg;
var<workgroup> red: array<f32, 256>;
var<workgroup> row: array<f32, 3584>;

@compute @workgroup_size(256)
fn softmax_cached_plain(@builtin(workgroup_id) wid: vec3<u32>,
                  @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wid.x;
    let lane = lid.x;
    let n = cfg.t_pad;
    let valid = cfg.t_valid;
    for (var j: u32 = lane; j < n; j = j + 256u) {
        row[j] = S[r * n + j];
    }
    var m = -1.0e30;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        m = max(m, row[j]);
    }
    red[lane] = m;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = max(red[lane], red[lane + off]); }
        workgroupBarrier();
    }
    let maxv = red[0];
    // All lanes must finish reading `red[0]` before lane 0 overwrites it
    // with the partial sum. Without this, late lanes can read `sum` as
    // `maxv` and produce inf/NaN on DX12.
    workgroupBarrier();
    var sum = 0.0;
    for (var j: u32 = lane; j < valid; j = j + 256u) {
        sum = sum + exp(row[j] - maxv);
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) { red[lane] = red[lane] + red[lane + off]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    for (var j: u32 = lane; j < n; j = j + 256u) {
        var v = 0.0;
        if (j < valid) { v = exp(row[j] - maxv) * inv; }
        S[r * n + j] = v;
    }
}
"
    .to_string()
}

/// Pre-segment-mask variant: single-utterance runs take this one, so the
/// per-element mask check never runs on the plain path.
pub fn fsmn_plain() -> String {
    // `cfg._p0` is the residual mode: 1 adds the layer input (`Src`) to the
    // memory output and stores the sum directly, which is what the separate
    // `add` pass used to do — the same `src + (acc + v)` association, one pass
    // fewer. 0 stores the memory output alone (layer 0).
    "struct FsmnCfg { t_valid: u32, t_pad: u32, mode: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
/// Tap-major, `[11][512]`: the host transposes the `[512][11]` checkpoint so
/// the per-tap weight read walks `c` contiguously.
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<uniform> cfg: FsmnCfg;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<storage, read> Src: array<f32>;

@compute @workgroup_size(256)
fn fsmn_plain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let t = gid.y;
    let at = t * 512u + c;
    if (c >= 512u || t >= cfg.t_pad) { return; }
    if (t >= cfg.t_valid) {
        Out[at] = select(0.0, Src[at], cfg.mode == 1u);
        return;
    }
    var acc = 0.0;
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        let src = i32(t + k) - 5;
        if (src >= 0 && u32(src) < cfg.t_valid) {
            let v = Qkv[u32(src) * 1536u + 1024u + c];
            acc = acc + v * W[k * 512u + c];
        }
    }
    let v = Qkv[t * 1536u + 1024u + c];
    let mem = acc + v;
    Out[at] = select(mem, Src[at] + mem, cfg.mode == 1u);
}
"
    .to_string()
}

/// Pre-segment-mask variant: single-utterance runs take this one, so the
/// per-element mask check never runs on the plain path.
pub fn fsmn_rows_plain() -> String {
    "struct FsmnCfg { t_valid: u32, t_pad: u32, mode: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<uniform> cfg: FsmnCfg;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<storage, read> Src: array<f32>;

@compute @workgroup_size(256)
fn fsmn_rows_plain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let t = gid.y;
    let at = t * 512u + c;
    if (c >= 512u || t >= cfg.t_pad) { return; }
    if (t >= cfg.t_valid) {
        Out[at] = select(0.0, Src[at], cfg.mode == 1u);
        return;
    }
    var acc = 0.0;
    for (var k: u32 = 0u; k < 11u; k = k + 1u) {
        let src = i32(t + k) - 5;
        if (src >= 0 && u32(src) < cfg.t_valid) {
            let v = Qkv[u32(src) * 1536u + 1024u + c];
            acc = acc + v * W[c * 11u + k];
        }
    }
    let v = Qkv[t * 1536u + 1024u + c];
    let mem = acc + v;
    Out[at] = select(mem, Src[at] + mem, cfg.mode == 1u);
}
"
    .to_string()
}

/// Fused double-buffered register-tiled FlashAttention: Br = 32, Bc = 64,
/// D = 128, workgroup_size(128), f32 only.
/// - Phase 1 (`Q @ K^T`): double-buffered Bk = 16 (`sB[256]` for Q + `sA[512]`
///   for K), XOR-swizzled for zero shared-memory bank conflicts, scale applied
///   once after the K loop.
/// - Phase 2 (Online Softmax): `ty = 0..7` is shared across Phases 1/2/3 so
///   `m_prev`/`l_prev` stay in registers (no `sStat` buffer). Supports three
///   reduction modes: portable (`sg_mode=0`), `subgroup_min_size >= 8`
///   (`sg_mode=1`), and `subgroup_min_size >= 16` (`sg_mode=2`, zero Phase-2
///   reduction barriers).
/// - Phase 3 (`P @ V`): K-major XOR-swizzled `P` in `sA[0..512]`, double-
///   buffered `Bv = 4` coalesced `V` in `sB[0..256]`, 32 output registers/thread.
///
/// Total workgroup storage: 8192 + 4096 = 12,288 B (<= 16,384 B).
pub fn flash_attend_plain() -> String {
    flash_attend(false, 0)
}

/// [`flash_attend_plain`] with workgroup-uniform skipping of off-diagonal
/// segment blocks. Concatenated `Ids` are monotonically non-decreasing.
pub fn flash_attend_masked() -> String {
    flash_attend(true, 0)
}

/// Subgroup (`subgroup_min_size >= 8`) variant of [`flash_attend_plain`].
pub fn flash_attend_plain_sg8() -> String {
    flash_attend(false, 1)
}

/// Subgroup (`subgroup_min_size >= 8`) variant of [`flash_attend_masked`].
pub fn flash_attend_masked_sg8() -> String {
    flash_attend(true, 1)
}

/// Subgroup (`subgroup_min_size >= 16`) variant of [`flash_attend_plain`].
pub fn flash_attend_plain_sg16() -> String {
    flash_attend(false, 2)
}

/// Subgroup (`subgroup_min_size >= 16`) variant of [`flash_attend_masked`].
pub fn flash_attend_masked_sg16() -> String {
    flash_attend(true, 2)
}

fn flash_attend(masked: bool, sg_mode: u32) -> String {
    let entry = match (masked, sg_mode) {
        (false, 0) => "flash_attend_plain",
        (true, 0) => "flash_attend_masked",
        (false, 1) => "flash_attend_plain_sg8",
        (true, 1) => "flash_attend_masked_sg8",
        (false, 2) => "flash_attend_plain_sg16",
        (true, 2) => "flash_attend_masked_sg16",
        _ => unreachable!(),
    };
    let (ids_binding, q_ids, skip, load_kids, mask_expr) = if masked {
        (
            "@group(0) @binding(3) var<storage, read> Ids: array<u32>;\n",
            "    let q_lo = Ids[min(m0, vlast)];\n    let q_hi = Ids[min(m0 + 31u, vlast)];\n    let id0 = Ids[min(q0_row, vlast)];\n    let id1 = Ids[min(q1_row, vlast)];\n    let id2 = Ids[min(q2_row, vlast)];\n    let id3 = Ids[min(q3_row, vlast)];\n",
            "        let k_lo = Ids[j0];\n        let k_hi = Ids[min(j0 + 63u, vlast)];\n        if (k_hi < q_lo || k_lo > q_hi) { continue; }\n",
            "        let kid0 = Ids[min(k_idx0, vlast)];\n        let kid1 = Ids[min(k_idx1, vlast)];\n        let kid2 = Ids[min(k_idx2, vlast)];\n        let kid3 = Ids[min(k_idx3, vlast)];\n        let kids = vec4<u32>(kid0, kid1, kid2, kid3);\n",
            "        let ok0 = k_ok & vec4<bool>(q0_row < valid) & (kids == vec4<u32>(id0));\n        let ok1 = k_ok & vec4<bool>(q1_row < valid) & (kids == vec4<u32>(id1));\n        let ok2 = k_ok & vec4<bool>(q2_row < valid) & (kids == vec4<u32>(id2));\n        let ok3 = k_ok & vec4<bool>(q3_row < valid) & (kids == vec4<u32>(id3));\n",
        )
    } else {
        (
            "",
            "",
            "",
            "",
            "        let ok0 = k_ok & vec4<bool>(q0_row < valid);\n        let ok1 = k_ok & vec4<bool>(q1_row < valid);\n        let ok2 = k_ok & vec4<bool>(q2_row < valid);\n        let ok3 = k_ok & vec4<bool>(q3_row < valid);\n",
        )
    };
    let (red_max, red_sum, pre_v_barrier) = match sg_mode {
        2 => (
            r#"        var m_tile = max(lm, subgroupShuffleXor(lm, 8u));
        m_tile = max(m_tile, subgroupShuffleXor(m_tile, 4u));
        m_tile = max(m_tile, subgroupShuffleXor(m_tile, 2u));
        m_tile = max(m_tile, subgroupShuffleXor(m_tile, 1u));"#,
            r#"        var l_tile = lsum + subgroupShuffleXor(lsum, 8u);
        l_tile = l_tile + subgroupShuffleXor(l_tile, 4u);
        l_tile = l_tile + subgroupShuffleXor(l_tile, 2u);
        l_tile = l_tile + subgroupShuffleXor(l_tile, 1u);"#,
            "",
        ),
        1 => (
            r#"        var rm = max(lm, subgroupShuffleXor(lm, 4u));
        rm = max(rm, subgroupShuffleXor(rm, 2u));
        rm = max(rm, subgroupShuffleXor(rm, 1u));
        if ((tx & 7u) == 0u) { sB[ty * 2u + (tx >> 3u)] = rm; }
        workgroupBarrier();
        let m_tile = max(sB[ty * 2u], sB[ty * 2u + 1u]);"#,
            r#"        var rl = lsum + subgroupShuffleXor(lsum, 4u);
        rl = rl + subgroupShuffleXor(rl, 2u);
        rl = rl + subgroupShuffleXor(rl, 1u);
        if ((tx & 7u) == 0u) { sB[16u + ty * 2u + (tx >> 3u)] = rl; }
        workgroupBarrier();
        let l_tile = sB[16u + ty * 2u] + sB[16u + ty * 2u + 1u];"#,
            "        workgroupBarrier();\n",
        ),
        _ => (
            r#"        sB[ty * 16u + tx] = lm;
        workgroupBarrier();
        if (tx < 8u) { sB[ty * 16u + tx] = max(sB[ty * 16u + tx], sB[ty * 16u + tx + 8u]); }
        workgroupBarrier();
        if (tx < 4u) { sB[ty * 16u + tx] = max(sB[ty * 16u + tx], sB[ty * 16u + tx + 4u]); }
        workgroupBarrier();
        let m_tile = max(
            max(sB[ty * 16u + 0u], sB[ty * 16u + 1u]),
            max(sB[ty * 16u + 2u], sB[ty * 16u + 3u]),
        );"#,
            r#"        sB[128u + ty * 16u + tx] = lsum;
        workgroupBarrier();
        if (tx < 8u) { sB[128u + ty * 16u + tx] = sB[128u + ty * 16u + tx] + sB[128u + ty * 16u + tx + 8u]; }
        workgroupBarrier();
        if (tx < 4u) { sB[128u + ty * 16u + tx] = sB[128u + ty * 16u + tx] + sB[128u + ty * 16u + tx + 4u]; }
        workgroupBarrier();
        let l_tile = (sB[128u + ty * 16u + 0u] + sB[128u + ty * 16u + 1u])
                   + (sB[128u + ty * 16u + 2u] + sB[128u + ty * 16u + 3u]);"#,
            "        workgroupBarrier();\n",
        ),
    };
    let src = r#"struct FlashCfg { t_valid: u32, t_pad: u32, scale: f32, _p0: u32 };
@group(0) @binding(0) var<storage, read> Qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> Ctx: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> cfg: FlashCfg;
@IDS_BINDING@
// 8192 + 4096 = 12,288 B (<= 16,384 B).
var<workgroup> sA: array<vec4<f32>, 512>;
var<workgroup> sB: array<vec4<f32>, 256>;

@compute @workgroup_size(128, 1, 1)
fn @ENTRY@(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let m0 = wid.x * 32u;
    let h = wid.y;
    let valid = cfg.t_valid;
    let vlast = max(valid, 1u) - 1u;
    let qbase = h * 32u;
    let kbase = 128u + h * 32u;
    let vbase = 256u + h * 32u;

    // Shared across Phases 1, 2, and 3: 8 row-groups (4 rows each) x 16 lanes.
    let ty = tid / 16u;
    let tx = tid % 16u;
    // Precompute swizzled base indices (4 u32s instead of 24; low bits of 4*ty and 16*k are 0).
    let rbase = 4u * ty;
    let rbase4 = rbase ^ 4u;
    let q0_row = m0 + rbase;
    let q1_row = q0_row + 1u;
    let q2_row = q0_row + 2u;
    let q3_row = q0_row + 3u;
    let tx2 = tx ^ 2u;
    let tx4 = tx ^ 4u;
    let tx6 = tx ^ 6u;

    // Phase 1 coalesced load coordinates + bank-conflict-free XOR slots.
    let qr = tid / 4u;
    let qc = tid % 4u;
    let q_in = (m0 + qr) < valid;
    let q_row_off = (m0 + qr) * 384u + qbase + qc;
    let q_slot = qc * 32u + (qr ^ (qc * 2u));
    let kr0 = qr;
    let kr1 = qr + 32u;
    let k0_slot = qc * 64u + (kr0 ^ (qc * 2u));
    let k1_slot = qc * 64u + (kr1 ^ (qc * 2u));

    // Phase 3 coalesced V load coordinates.
    let vr = tid / 32u;
    let vc = tid % 32u;
    let v_col_off = vbase + vc;
    let scale_log2 = cfg.scale * 1.4426950408889634;

    // Persistent online-softmax state (in log2 domain) and 4x8 = 32 output regs.
    var m_prev = vec4<f32>(-1.0e30);
    var l_prev = vec4<f32>(0.0);
    var o0_0 = vec4<f32>(0.0); var o0_1 = vec4<f32>(0.0);
    var o1_0 = vec4<f32>(0.0); var o1_1 = vec4<f32>(0.0);
    var o2_0 = vec4<f32>(0.0); var o2_1 = vec4<f32>(0.0);
    var o3_0 = vec4<f32>(0.0); var o3_1 = vec4<f32>(0.0);
@Q_IDS@
    for (var j0: u32 = 0u; j0 < valid; j0 = j0 + 64u) {
@SKIP@
        // Phase 1: double-buffered Q[32, 128] @ K[j0..j0+64, 128]^T, Bk = 16.
        var c0 = vec4<f32>(0.0);
        var c1 = vec4<f32>(0.0);
        var c2 = vec4<f32>(0.0);
        var c3 = vec4<f32>(0.0);

        let k0_in = (j0 + kr0) < valid;
        let k1_in = (j0 + kr1) < valid;
        let k0_off = (j0 + kr0) * 384u + kbase + qc;
        let k1_off = (j0 + kr1) * 384u + kbase + qc;

        var pq = vec4<f32>(0.0);
        if (q_in) { pq = Qkv[q_row_off]; }
        var pk0 = vec4<f32>(0.0);
        if (k0_in) { pk0 = Qkv[k0_off]; }
        var pk1 = vec4<f32>(0.0);
        if (k1_in) { pk1 = Qkv[k1_off]; }
        sB[q_slot] = pq;
        sA[k0_slot] = pk0;
        sA[k1_slot] = pk1;

        var buf: u32 = 0u;
        for (var k4: u32 = 0u; k4 < 32u; k4 = k4 + 4u) {
            let more = (k4 + 4u) < 32u;
            let knext = k4 + 4u;
            workgroupBarrier();
            if (more) {
                pq = vec4<f32>(0.0);
                if (q_in) { pq = Qkv[q_row_off + knext]; }
                pk0 = vec4<f32>(0.0);
                if (k0_in) { pk0 = Qkv[k0_off + knext]; }
                pk1 = vec4<f32>(0.0);
                if (k1_in) { pk1 = Qkv[k1_off + knext]; }
            }
            let qoff = buf * 128u;
            let koff = buf * 256u;
            // u = 0 (swizzle 0) — pure FFMA outer products across 4 keys.
            let q00 = sB[qoff + rbase];      let q01 = sB[qoff + rbase + 1u];
            let q02 = sB[qoff + rbase + 2u]; let q03 = sB[qoff + rbase + 3u];
            let k00 = sA[koff + tx];         let k01 = sA[koff + tx + 16u];
            let k02 = sA[koff + tx + 32u];   let k03 = sA[koff + tx + 48u];
            let kx0 = vec4<f32>(k00.x, k01.x, k02.x, k03.x);
            let ky0 = vec4<f32>(k00.y, k01.y, k02.y, k03.y);
            let kz0 = vec4<f32>(k00.z, k01.z, k02.z, k03.z);
            let kw0 = vec4<f32>(k00.w, k01.w, k02.w, k03.w);
            c0 = fma(vec4<f32>(q00.x), kx0, c0); c0 = fma(vec4<f32>(q00.y), ky0, c0);
            c0 = fma(vec4<f32>(q00.z), kz0, c0); c0 = fma(vec4<f32>(q00.w), kw0, c0);
            c1 = fma(vec4<f32>(q01.x), kx0, c1); c1 = fma(vec4<f32>(q01.y), ky0, c1);
            c1 = fma(vec4<f32>(q01.z), kz0, c1); c1 = fma(vec4<f32>(q01.w), kw0, c1);
            c2 = fma(vec4<f32>(q02.x), kx0, c2); c2 = fma(vec4<f32>(q02.y), ky0, c2);
            c2 = fma(vec4<f32>(q02.z), kz0, c2); c2 = fma(vec4<f32>(q02.w), kw0, c2);
            c3 = fma(vec4<f32>(q03.x), kx0, c3); c3 = fma(vec4<f32>(q03.y), ky0, c3);
            c3 = fma(vec4<f32>(q03.z), kz0, c3); c3 = fma(vec4<f32>(q03.w), kw0, c3);
            // u = 1 (swizzle 2)
            let q10 = sB[qoff + 32u + rbase + 2u]; let q11 = sB[qoff + 32u + rbase + 3u];
            let q12 = sB[qoff + 32u + rbase];      let q13 = sB[qoff + 32u + rbase + 1u];
            let k10 = sA[koff + 64u + tx2];        let k11 = sA[koff + 64u + tx2 + 16u];
            let k12 = sA[koff + 64u + tx2 + 32u];  let k13 = sA[koff + 64u + tx2 + 48u];
            let kx1 = vec4<f32>(k10.x, k11.x, k12.x, k13.x);
            let ky1 = vec4<f32>(k10.y, k11.y, k12.y, k13.y);
            let kz1 = vec4<f32>(k10.z, k11.z, k12.z, k13.z);
            let kw1 = vec4<f32>(k10.w, k11.w, k12.w, k13.w);
            c0 = fma(vec4<f32>(q10.x), kx1, c0); c0 = fma(vec4<f32>(q10.y), ky1, c0);
            c0 = fma(vec4<f32>(q10.z), kz1, c0); c0 = fma(vec4<f32>(q10.w), kw1, c0);
            c1 = fma(vec4<f32>(q11.x), kx1, c1); c1 = fma(vec4<f32>(q11.y), ky1, c1);
            c1 = fma(vec4<f32>(q11.z), kz1, c1); c1 = fma(vec4<f32>(q11.w), kw1, c1);
            c2 = fma(vec4<f32>(q12.x), kx1, c2); c2 = fma(vec4<f32>(q12.y), ky1, c2);
            c2 = fma(vec4<f32>(q12.z), kz1, c2); c2 = fma(vec4<f32>(q12.w), kw1, c2);
            c3 = fma(vec4<f32>(q13.x), kx1, c3); c3 = fma(vec4<f32>(q13.y), ky1, c3);
            c3 = fma(vec4<f32>(q13.z), kz1, c3); c3 = fma(vec4<f32>(q13.w), kw1, c3);
            // u = 2 (swizzle 4)
            let q20 = sB[qoff + 64u + rbase4];      let q21 = sB[qoff + 64u + rbase4 + 1u];
            let q22 = sB[qoff + 64u + rbase4 + 2u]; let q23 = sB[qoff + 64u + rbase4 + 3u];
            let k20 = sA[koff + 128u + tx4];        let k21 = sA[koff + 128u + tx4 + 16u];
            let k22 = sA[koff + 128u + tx4 + 32u];  let k23 = sA[koff + 128u + tx4 + 48u];
            let kx2 = vec4<f32>(k20.x, k21.x, k22.x, k23.x);
            let ky2 = vec4<f32>(k20.y, k21.y, k22.y, k23.y);
            let kz2 = vec4<f32>(k20.z, k21.z, k22.z, k23.z);
            let kw2 = vec4<f32>(k20.w, k21.w, k22.w, k23.w);
            c0 = fma(vec4<f32>(q20.x), kx2, c0); c0 = fma(vec4<f32>(q20.y), ky2, c0);
            c0 = fma(vec4<f32>(q20.z), kz2, c0); c0 = fma(vec4<f32>(q20.w), kw2, c0);
            c1 = fma(vec4<f32>(q21.x), kx2, c1); c1 = fma(vec4<f32>(q21.y), ky2, c1);
            c1 = fma(vec4<f32>(q21.z), kz2, c1); c1 = fma(vec4<f32>(q21.w), kw2, c1);
            c2 = fma(vec4<f32>(q22.x), kx2, c2); c2 = fma(vec4<f32>(q22.y), ky2, c2);
            c2 = fma(vec4<f32>(q22.z), kz2, c2); c2 = fma(vec4<f32>(q22.w), kw2, c2);
            c3 = fma(vec4<f32>(q23.x), kx2, c3); c3 = fma(vec4<f32>(q23.y), ky2, c3);
            c3 = fma(vec4<f32>(q23.z), kz2, c3); c3 = fma(vec4<f32>(q23.w), kw2, c3);
            // u = 3 (swizzle 6)
            let q30 = sB[qoff + 96u + rbase4 + 2u]; let q31 = sB[qoff + 96u + rbase4 + 3u];
            let q32 = sB[qoff + 96u + rbase4];      let q33 = sB[qoff + 96u + rbase4 + 1u];
            let k30 = sA[koff + 192u + tx6];        let k31 = sA[koff + 192u + tx6 + 16u];
            let k32 = sA[koff + 192u + tx6 + 32u];  let k33 = sA[koff + 192u + tx6 + 48u];
            let kx3 = vec4<f32>(k30.x, k31.x, k32.x, k33.x);
            let ky3 = vec4<f32>(k30.y, k31.y, k32.y, k33.y);
            let kz3 = vec4<f32>(k30.z, k31.z, k32.z, k33.z);
            let kw3 = vec4<f32>(k30.w, k31.w, k32.w, k33.w);
            c0 = fma(vec4<f32>(q30.x), kx3, c0); c0 = fma(vec4<f32>(q30.y), ky3, c0);
            c0 = fma(vec4<f32>(q30.z), kz3, c0); c0 = fma(vec4<f32>(q30.w), kw3, c0);
            c1 = fma(vec4<f32>(q31.x), kx3, c1); c1 = fma(vec4<f32>(q31.y), ky3, c1);
            c1 = fma(vec4<f32>(q31.z), kz3, c1); c1 = fma(vec4<f32>(q31.w), kw3, c1);
            c2 = fma(vec4<f32>(q32.x), kx3, c2); c2 = fma(vec4<f32>(q32.y), ky3, c2);
            c2 = fma(vec4<f32>(q32.z), kz3, c2); c2 = fma(vec4<f32>(q32.w), kw3, c2);
            c3 = fma(vec4<f32>(q33.x), kx3, c3); c3 = fma(vec4<f32>(q33.y), ky3, c3);
            c3 = fma(vec4<f32>(q33.z), kz3, c3); c3 = fma(vec4<f32>(q33.w), kw3, c3);
            if (more) {
                let nbuf = 1u - buf;
                sB[nbuf * 128u + q_slot] = pq;
                sA[nbuf * 256u + k0_slot] = pk0;
                sA[nbuf * 256u + k1_slot] = pk1;
                buf = nbuf;
            }
        }
        // Finish all Phase 1 reads of sA/sB before Phase 2 reuses them.
        workgroupBarrier();

        // Phase 2: Online softmax in log2 domain for 32 rows x 64 keys.
        c0 = c0 * scale_log2;
        c1 = c1 * scale_log2;
        c2 = c2 * scale_log2;
        c3 = c3 * scale_log2;
        let k_idx0 = j0 + tx;
        let k_idx1 = j0 + tx + 16u;
        let k_idx2 = j0 + tx + 32u;
        let k_idx3 = j0 + tx + 48u;
        let k_ok = vec4<bool>(k_idx0 < valid, k_idx1 < valid, k_idx2 < valid, k_idx3 < valid);
@LOAD_KIDS@@MASK_EXPR@        let neg = vec4<f32>(-1.0e30);
        let sc0 = select(neg, c0, ok0);
        let sc1 = select(neg, c1, ok1);
        let sc2 = select(neg, c2, ok2);
        let sc3 = select(neg, c3, ok3);
        let lm = vec4<f32>(
            max(max(sc0.x, sc0.y), max(sc0.z, sc0.w)),
            max(max(sc1.x, sc1.y), max(sc1.z, sc1.w)),
            max(max(sc2.x, sc2.y), max(sc2.z, sc2.w)),
            max(max(sc3.x, sc3.y), max(sc3.z, sc3.w)),
        );
@RED_MAX@
        let has_v = m_tile > vec4<f32>(-0.5e30);
        let has_prev = l_prev > vec4<f32>(0.0);
        let m_new = select(m_prev, select(m_tile, max(m_prev, m_tile), has_prev), has_v);
        let alpha = select(vec4<f32>(1.0), select(vec4<f32>(0.0), exp2(m_prev - m_new), has_prev), has_v);

        let p0 = select(vec4<f32>(0.0), exp2(sc0 - vec4<f32>(m_new.x)), ok0 & vec4<bool>(has_v.x));
        let p1 = select(vec4<f32>(0.0), exp2(sc1 - vec4<f32>(m_new.y)), ok1 & vec4<bool>(has_v.y));
        let p2 = select(vec4<f32>(0.0), exp2(sc2 - vec4<f32>(m_new.z)), ok2 & vec4<bool>(has_v.z));
        let p3 = select(vec4<f32>(0.0), exp2(sc3 - vec4<f32>(m_new.w)), ok3 & vec4<bool>(has_v.w));
        // Store K-major XOR-swizzled P[64 keys][8 row-groups] into sA[0..512].
        let p_sw = ty ^ (tx & 7u);
        sA[(tx + 0u)  * 8u + p_sw] = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
        sA[(tx + 16u) * 8u + p_sw] = vec4<f32>(p0.y, p1.y, p2.y, p3.y);
        sA[(tx + 32u) * 8u + p_sw] = vec4<f32>(p0.z, p1.z, p2.z, p3.z);
        sA[(tx + 48u) * 8u + p_sw] = vec4<f32>(p0.w, p1.w, p2.w, p3.w);

        let lsum = vec4<f32>(
            (p0.x + p0.y) + (p0.z + p0.w),
            (p1.x + p1.y) + (p1.z + p1.w),
            (p2.x + p2.y) + (p2.z + p2.w),
            (p3.x + p3.y) + (p3.z + p3.w),
        );
@RED_SUM@
        m_prev = m_new;
        l_prev = l_prev * alpha + l_tile;
        o0_0 = o0_0 * alpha.x; o0_1 = o0_1 * alpha.x;
        o1_0 = o1_0 * alpha.y; o1_1 = o1_1 * alpha.y;
        o2_0 = o2_0 * alpha.z; o2_1 = o2_1 * alpha.z;
        o3_0 = o3_0 * alpha.w; o3_1 = o3_1 * alpha.w;
@PRE_V_BARRIER@
        // Phase 3: double-buffered P[32, 64] @ V[j0..j0+64, 128], Bv = 4 rows/step.
        var v_row = j0 + vr;
        var v_off = v_row * 384u + v_col_off;
        var pv_load = vec4<f32>(0.0);
        if (v_row < valid) { pv_load = Qkv[v_off]; }
        sB[tid] = pv_load;
        var vbuf: u32 = 0u;
        for (var c0: u32 = 0u; c0 < 64u; c0 = c0 + 4u) {
            let vmore = (c0 + 4u) < 64u;
            workgroupBarrier();
            if (vmore) {
                v_row = v_row + 4u;
                v_off = v_off + 1536u;
                pv_load = vec4<f32>(0.0);
                if (v_row < valid) { pv_load = Qkv[v_off]; }
            }
            let voff = vbuf * 128u;
            let sw0 = ty ^ (c0 & 7u);
            let sw1 = ty ^ ((c0 + 1u) & 7u);
            let sw2 = ty ^ ((c0 + 2u) & 7u);
            let sw3 = ty ^ ((c0 + 3u) & 7u);
            // c = 0
            let pa0 = sA[(c0 + 0u) * 8u + sw0];
            let va0 = sB[voff + tx]; let vb0 = sB[voff + tx + 16u];
            o0_0 = fma(vec4<f32>(pa0.x), va0, o0_0); o0_1 = fma(vec4<f32>(pa0.x), vb0, o0_1);
            o1_0 = fma(vec4<f32>(pa0.y), va0, o1_0); o1_1 = fma(vec4<f32>(pa0.y), vb0, o1_1);
            o2_0 = fma(vec4<f32>(pa0.z), va0, o2_0); o2_1 = fma(vec4<f32>(pa0.z), vb0, o2_1);
            o3_0 = fma(vec4<f32>(pa0.w), va0, o3_0); o3_1 = fma(vec4<f32>(pa0.w), vb0, o3_1);
            // c = 1
            let pa1 = sA[(c0 + 1u) * 8u + sw1];
            let va1 = sB[voff + 32u + tx]; let vb1 = sB[voff + 32u + tx + 16u];
            o0_0 = fma(vec4<f32>(pa1.x), va1, o0_0); o0_1 = fma(vec4<f32>(pa1.x), vb1, o0_1);
            o1_0 = fma(vec4<f32>(pa1.y), va1, o1_0); o1_1 = fma(vec4<f32>(pa1.y), vb1, o1_1);
            o2_0 = fma(vec4<f32>(pa1.z), va1, o2_0); o2_1 = fma(vec4<f32>(pa1.z), vb1, o2_1);
            o3_0 = fma(vec4<f32>(pa1.w), va1, o3_0); o3_1 = fma(vec4<f32>(pa1.w), vb1, o3_1);
            // c = 2
            let pa2 = sA[(c0 + 2u) * 8u + sw2];
            let va2 = sB[voff + 64u + tx]; let vb2 = sB[voff + 64u + tx + 16u];
            o0_0 = fma(vec4<f32>(pa2.x), va2, o0_0); o0_1 = fma(vec4<f32>(pa2.x), vb2, o0_1);
            o1_0 = fma(vec4<f32>(pa2.y), va2, o1_0); o1_1 = fma(vec4<f32>(pa2.y), vb2, o1_1);
            o2_0 = fma(vec4<f32>(pa2.z), va2, o2_0); o2_1 = fma(vec4<f32>(pa2.z), vb2, o2_1);
            o3_0 = fma(vec4<f32>(pa2.w), va2, o3_0); o3_1 = fma(vec4<f32>(pa2.w), vb2, o3_1);
            // c = 3
            let pa3 = sA[(c0 + 3u) * 8u + sw3];
            let va3 = sB[voff + 96u + tx]; let vb3 = sB[voff + 96u + tx + 16u];
            o0_0 = fma(vec4<f32>(pa3.x), va3, o0_0); o0_1 = fma(vec4<f32>(pa3.x), vb3, o0_1);
            o1_0 = fma(vec4<f32>(pa3.y), va3, o1_0); o1_1 = fma(vec4<f32>(pa3.y), vb3, o1_1);
            o2_0 = fma(vec4<f32>(pa3.z), va3, o2_0); o2_1 = fma(vec4<f32>(pa3.z), vb3, o2_1);
            o3_0 = fma(vec4<f32>(pa3.w), va3, o3_0); o3_1 = fma(vec4<f32>(pa3.w), vb3, o3_1);
            if (vmore) {
                let nvbuf = 1u - vbuf;
                sB[nvbuf * 128u + tid] = pv_load;
                vbuf = nvbuf;
            }
        }
        workgroupBarrier();
    }

    let inv = select(vec4<f32>(0.0), vec4<f32>(1.0) / max(l_prev, vec4<f32>(1.0e-30)), l_prev > vec4<f32>(0.0));
    let d0 = h * 32u + tx;
    let d1 = d0 + 16u;
    if (q0_row < cfg.t_pad) { let s = select(0.0, inv.x, q0_row < valid); Ctx[q0_row * 128u + d0] = o0_0 * s; Ctx[q0_row * 128u + d1] = o0_1 * s; }
    if (q1_row < cfg.t_pad) { let s = select(0.0, inv.y, q1_row < valid); Ctx[q1_row * 128u + d0] = o1_0 * s; Ctx[q1_row * 128u + d1] = o1_1 * s; }
    if (q2_row < cfg.t_pad) { let s = select(0.0, inv.z, q2_row < valid); Ctx[q2_row * 128u + d0] = o2_0 * s; Ctx[q2_row * 128u + d1] = o2_1 * s; }
    if (q3_row < cfg.t_pad) { let s = select(0.0, inv.w, q3_row < valid); Ctx[q3_row * 128u + d0] = o3_0 * s; Ctx[q3_row * 128u + d1] = o3_1 * s; }
}
"#;
    src.replace("@IDS_BINDING@", ids_binding)
        .replace("@ENTRY@", entry)
        .replace("@Q_IDS@", q_ids)
        .replace("@SKIP@", skip)
        .replace("@LOAD_KIDS@", load_kids)
        .replace("@MASK_EXPR@", mask_expr)
        .replace("@RED_MAX@", red_max)
        .replace("@RED_SUM@", red_sum)
        .replace("@PRE_V_BARRIER@", pre_v_barrier)
}

/// GPU chunked CTC argmax: one workgroup per frame folds one vocab tile into
/// the running `(BestVal, Ids)`. Bias is folded into the tile's GEMM epilogue.
pub fn argmax_tile() -> String {
    argmax_tile_impl(false)
}

/// Subgroup variant of [`argmax_tile`].
pub fn argmax_tile_sg() -> String {
    argmax_tile_impl(true)
}

fn argmax_tile_impl(sg: bool) -> String {
    let src = r#"struct ArgTileCfg { t_valid: u32, tile_valid: u32, stride: u32, base_v: u32, ban: u32, is_first: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> Logits: array<f32>;
@group(0) @binding(1) var<uniform> cfg: ArgTileCfg;
@group(0) @binding(2) var<storage, read_write> Ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> BestVal: array<f32>;
@SHARED@

@compute @workgroup_size(256)
fn @ENTRY@(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>@SG_ARGS@) {
    let row = wid.x;
    let lane = lid.x;
    let n = cfg.tile_valid;
    var bv = -1.0e30;
    var bi = 0xffffffffu;
    var sn = 0u;
    for (var c: u32 = lane; c < n; c = c + 256u) {
        let gv = cfg.base_v + c;
        if (gv != cfg.ban) {
            let v = Logits[row * cfg.stride + c];
            if (sn == 0u || v > bv || (v == bv && gv < bi)) {
                bv = v;
                bi = gv;
                sn = 1u;
            }
        }
    }
@REDUCE@
    if (@FINAL@) {
        if (cfg.is_first == 1u) {
            BestVal[row] = total_v;
            Ids[row] = total_i;
        } else if (total_v > BestVal[row] ||
                   (total_v == BestVal[row] && total_i < Ids[row])) {
            BestVal[row] = total_v;
            Ids[row] = total_i;
        }
    }
}
"#;
    if sg {
        src.replace("@SHARED@", "var<workgroup> bestv: array<f32, 64>;\nvar<workgroup> besti: array<u32, 64>;\nvar<workgroup> seen: array<u32, 64>;")
            .replace("@ENTRY@", "argmax_tile_sg")
            .replace("@SG_ARGS@", ",\n           @builtin(subgroup_size) sg_size: u32,\n           @builtin(subgroup_invocation_id) sg_lane: u32,\n           @builtin(subgroup_id) sg_id: u32,\n           @builtin(num_subgroups) num_sg: u32")
            .replace("@REDUCE@", r#"    let sg_v = subgroupMax(bv);
    let cand = select(0xffffffffu, bi, sn == 1u && bv == sg_v);
    let sg_i = subgroupMin(cand);
    let sg_seen = subgroupMax(sn);
    if (sg_lane == 0u) {
        bestv[sg_id] = sg_v;
        besti[sg_id] = sg_i;
        seen[sg_id] = sg_seen;
    }
    workgroupBarrier();
    var tv = -1.0e30;
    var ti = 0xffffffffu;
    var ts = 0u;
    for (var k: u32 = sg_lane; k < num_sg; k = k + sg_size) {
        if (seen[k] == 1u && (ts == 0u || bestv[k] > tv ||
                              (bestv[k] == tv && besti[k] < ti))) {
            tv = bestv[k];
            ti = besti[k];
            ts = 1u;
        }
    }
    let total_v = subgroupMax(tv);
    let tcand = select(0xffffffffu, ti, ts == 1u && tv == total_v);
    let total_i = subgroupMin(tcand);"#)
            .replace("@FINAL@", "sg_id == 0u && sg_lane == 0u")
    } else {
        src.replace("@SHARED@", "var<workgroup> bestv: array<f32, 256>;\nvar<workgroup> besti: array<u32, 256>;\nvar<workgroup> seen: array<u32, 256>;")
            .replace("@ENTRY@", "argmax_tile")
            .replace("@SG_ARGS@", "")
            .replace("@REDUCE@", r#"    bestv[lane] = bv;
    besti[lane] = bi;
    seen[lane] = sn;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (lane < off) {
            let os = seen[lane + off];
            let ov = bestv[lane + off];
            let oi = besti[lane + off];
            if (os == 1u && (seen[lane] == 0u || ov > bestv[lane] ||
                             (ov == bestv[lane] && oi < besti[lane]))) {
                bestv[lane] = ov;
                besti[lane] = oi;
                seen[lane] = 1u;
            }
        }
        workgroupBarrier();
    }
    let total_v = bestv[0];
    let total_i = besti[0];"#)
            .replace("@FINAL@", "lane == 0u")
    }
}
