//! Offline naga validation for every WGSL shader in the crate.
//!
//! This runs on a headless CI machine: no adapter, no device, no GPU process.

use sensevoice_small_wgpu::gemm_f32;
use sensevoice_small_wgpu::gpu::DeviceSelector;
use sensevoice_small_wgpu::safetensors::SafetensorsFile;
use sensevoice_small_wgpu::shaders::{self, SOFT_CACHE_SMEM};
use wgpu::naga::front::wgsl;
use wgpu::naga::proc::Layouter;
use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

fn all_shaders() -> Vec<(&'static str, String)> {
    vec![
        ("layernorm", shaders::layernorm()),
        ("split_qkv", shaders::split_qkv()),
        ("merge_heads", shaders::merge_heads()),
        ("fsmn", shaders::fsmn()),
        ("fsmn_rows", shaders::fsmn_rows()),
        ("fsmn_plain", shaders::fsmn_plain()),
        ("fsmn_rows_plain", shaders::fsmn_rows_plain()),
        ("softmax", shaders::softmax()),
        ("softmax_cached", shaders::softmax_cached()),
        ("softmax_plain", shaders::softmax_plain()),
        ("softmax_cached_plain", shaders::softmax_cached_plain()),
        ("add", shaders::add()),
        ("relu", shaders::relu()),
        ("argmax", shaders::argmax()),
        ("argmax_tile", shaders::argmax_tile()),
        ("fbank", shaders::fbank()),
        ("lfr_features", shaders::lfr_features()),
        ("flash_attend_plain", shaders::flash_attend_plain()),
        ("flash_attend_masked", shaders::flash_attend_masked()),
        ("gemm_f32", gemm_f32::gemm_f32(false, false, false)),
        ("gemm_f32_transb", gemm_f32::gemm_f32(true, false, false)),
        ("gemm_f32_beta", gemm_f32::gemm_f32(false, true, false)),
        ("gemm_f32_bias", gemm_f32::gemm_f32_bias(false)),
        ("gemm_f32_bias_beta", gemm_f32::gemm_f32_bias(true)),
        ("gemm_f32_bias_relu", gemm_f32::gemm_f32_bias_relu()),
        (
            "gemm_f32_small",
            gemm_f32::gemm_f32_small(false, false, false),
        ),
        (
            "gemm_f32_small_transb",
            gemm_f32::gemm_f32_small(true, false, false),
        ),
        (
            "gemm_f32_small_beta",
            gemm_f32::gemm_f32_small(false, true, false),
        ),
        ("gemm_f32_small_bias", gemm_f32::gemm_f32_small_bias(false)),
        (
            "gemm_f32_small_bias_beta",
            gemm_f32::gemm_f32_small_bias(true),
        ),
        ("gemm_f32_small_relu", gemm_f32::gemm_f32_small_relu()),
    ]
}

fn f16_widen_shader() -> &'static str {
    "enable f16;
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
"
}

#[test]
fn all_shaders_parse_and_validate_offline() {
    for (name, src) in all_shaders() {
        let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn all_subgroup_shaders_validate_offline_without_enable_subgroups() {
    for (name, src) in [
        ("softmax_sg", shaders::softmax_sg()),
        ("softmax_plain_sg", shaders::softmax_plain_sg()),
        ("softmax_cached_sg", shaders::softmax_cached_sg()),
        ("softmax_cached_plain_sg", shaders::softmax_cached_plain_sg()),
        ("argmax_sg", shaders::argmax_sg()),
        ("argmax_tile_sg", shaders::argmax_tile_sg()),
        ("fbank_sg", shaders::fbank_sg()),
        ("lfr_features_sg", shaders::lfr_features_sg()),
        ("flash_attend_plain_sg8", shaders::flash_attend_plain_sg8()),
        ("flash_attend_masked_sg8", shaders::flash_attend_masked_sg8()),
        ("flash_attend_plain_sg16", shaders::flash_attend_plain_sg16()),
        ("flash_attend_masked_sg16", shaders::flash_attend_masked_sg16()),
    ] {
        assert!(
            !src.contains("enable subgroups;"),
            "{name} emits subgroup extension"
        );
        let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut layouter = Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, gv)| gv.space == wgpu::naga::AddressSpace::WorkGroup)
            .map(|(_, gv)| layouter[gv.ty].size)
            .sum();
        assert!(
            bytes <= 16_384,
            "{name} uses {bytes} bytes of workgroup storage"
        );
    }
}

#[test]
fn no_subgroup_extension_and_workgroup_storage_within_16k() {
    for (name, src) in all_shaders() {
        assert!(
            !src.contains("enable subgroups;"),
            "{name} emits subgroup extension"
        );
        let module = wgsl::parse_str(&src).unwrap();
        let mut layouter = Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, gv)| gv.space == wgpu::naga::AddressSpace::WorkGroup)
            .map(|(_, gv)| layouter[gv.ty].size)
            .sum();
        assert!(
            bytes <= 16_384,
            "{name} uses {bytes} bytes of workgroup storage"
        );
    }
    assert_eq!(SOFT_CACHE_SMEM, 15_360);
}

#[test]
fn softmax_barriers_prevent_red0_reuse_race() {
    for name in [
        "softmax",
        "softmax_cached",
        "softmax_plain",
        "softmax_cached_plain",
    ] {
        let src = shaders::source(name);
        let maxv = src
            .find("let maxv = red[0];")
            .unwrap_or_else(|| panic!("{name} has no maxv read"));
        let write = src
            .find("red[lane] = sum;")
            .unwrap_or_else(|| panic!("{name} has no sum write"));
        assert!(maxv < write, "{name}: maxv read must precede sum write");
        let between = &src[maxv..write];
        assert!(
            between.contains("workgroupBarrier();"),
            "{name}: missing barrier between maxv read and red[lane] = sum"
        );
    }
}

#[test]
fn f16_weight_widening_helper_is_valid_and_f32_only() {
    let src = f16_widen_shader();
    let module = wgsl::parse_str(src).unwrap();
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
        .validate(&module)
        .unwrap();
    assert!(src.contains("enable f16;"));
    assert!(!src.contains("var<workgroup>"));
    assert!(!src.contains("var<private>"));
    assert!(
        !src.contains("var<workgroup>"),
        "no f16 workgroup accumulator"
    );
    assert!(!src.contains("var<private>"), "no f16 private accumulator");
    assert_eq!(
        src.matches("f16").count(),
        2,
        "f16 appears only in enable and W type"
    );
}

#[test]
fn device_selector_parse() {
    use sensevoice_small_wgpu::gpu::DeviceSelector as D;
    assert_eq!(DeviceSelector::parse("igpu").unwrap(), D::Igpu);
    assert_eq!(DeviceSelector::parse("DGPU").unwrap(), D::Dgpu);
    assert_eq!(DeviceSelector::parse("auto").unwrap(), D::Auto);
    assert_eq!(DeviceSelector::parse("cpu").unwrap(), D::Cpu);
    assert_eq!(DeviceSelector::parse("#3").unwrap(), D::Index(3));
    assert_eq!(
        DeviceSelector::parse("vulkan:1").unwrap(),
        D::Runtime {
            api: wgpu::Backend::Vulkan,
            index: 1
        }
    );
    assert_eq!(
        DeviceSelector::parse("gl").unwrap(),
        D::Runtime {
            api: wgpu::Backend::Gl,
            index: 0
        }
    );
    assert_eq!(
        DeviceSelector::parse("P104").unwrap(),
        D::Name("p104".into())
    );
}

#[test]
fn safetensors_round_trip() {
    let dir = std::env::temp_dir().join(format!("svs-safetensors-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.safetensors");
    let header = r#"{"__metadata__":{},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[3],"data_offsets":[16,28]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    for v in [1.0f32, -2.0, 3.5, 4.25, 10.0, 20.0, 30.0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    let mut f = SafetensorsFile::open(&path).unwrap();
    let mut out = Vec::new();
    f.read_f32_into("a", &mut out).unwrap();
    assert_eq!(out, vec![1.0, -2.0, 3.5, 4.25]);
    let mut chunks = Vec::new();
    f.stream_f32("b", |c| {
        chunks.extend_from_slice(c);
        Ok(())
    })
    .unwrap();
    assert_eq!(chunks, vec![10.0, 20.0, 30.0]);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
