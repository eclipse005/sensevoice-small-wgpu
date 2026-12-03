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
        (
            "gemm_f32_lowreg",
            gemm_f32::gemm_f32_lowreg(false, false, false, false),
        ),
        (
            "gemm_f32_lowreg_bias",
            gemm_f32::gemm_f32_lowreg(false, false, true, false),
        ),
        (
            "gemm_f32_lowreg_bias_beta",
            gemm_f32::gemm_f32_lowreg(false, true, true, false),
        ),
        (
            "gemm_f32_lowreg_bias_relu",
            gemm_f32::gemm_f32_lowreg(false, false, true, true),
        ),
        (
            "gemm_f32_lowreg4",
            gemm_f32::gemm_f32_lowreg4(false, false, false, false),
        ),
        (
            "gemm_f32_lowreg4_bias",
            gemm_f32::gemm_f32_lowreg4(false, false, true, false),
        ),
        (
            "gemm_f32_lowreg4_beta",
            gemm_f32::gemm_f32_lowreg4(false, true, true, false),
        ),
        (
            "gemm_f32_lowreg4_bias_relu",
            gemm_f32::gemm_f32_lowreg4(false, false, true, true),
        ),
        (
            "gemm_f32_lowreg_transb",
            gemm_f32::gemm_f32_lowreg(true, false, false, false),
        ),
        (
            "gemm_f32_legacy",
            gemm_f32::gemm_f32_legacy(false, false, false),
        ),
        (
            "gemm_f32_legacy_transb",
            gemm_f32::gemm_f32_legacy(true, false, false),
        ),
        (
            "gemm_f32_legacy_beta",
            gemm_f32::gemm_f32_legacy(false, true, false),
        ),
        (
            "gemm_f32_legacy_bias",
            gemm_f32::gemm_f32_legacy_bias(false),
        ),
        (
            "gemm_f32_legacy_bias_beta",
            gemm_f32::gemm_f32_legacy_bias(true),
        ),
        (
            "gemm_f32_legacy_bias_relu",
            gemm_f32::gemm_f32_legacy_bias_relu(),
        ),
        (
            "gemm_f32_legacy_small",
            gemm_f32::gemm_f32_legacy_small(false, false, false),
        ),
        (
            "gemm_f32_legacy_small_transb",
            gemm_f32::gemm_f32_legacy_small(true, false, false),
        ),
        (
            "gemm_f32_legacy_small_beta",
            gemm_f32::gemm_f32_legacy_small(false, true, false),
        ),
        (
            "gemm_f32_legacy_small_bias",
            gemm_f32::gemm_f32_legacy_small_bias(false),
        ),
        (
            "gemm_f32_legacy_small_bias_beta",
            gemm_f32::gemm_f32_legacy_small_bias(true),
        ),
        (
            "gemm_f32_legacy_small_relu",
            gemm_f32::gemm_f32_legacy_small_relu(),
        ),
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

fn verify_backends(name: &str, module: &wgpu::naga::Module, info: &wgpu::naga::valid::ModuleInfo) {
    // Offline SPIR-V 1.3 (Vulkan) + HLSL SM 6.6 (DX12) lowering so any Naga
    // backend codegen bug on Turing+/RDNA+/Xe/DX12 is caught on headless CI.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let spv_opts = wgpu::naga::back::spv::Options {
            lang_version: (1, 3),
            ..Default::default()
        };
        wgpu::naga::back::spv::write_vec(module, info, &spv_opts, None)
            .unwrap_or_else(|e| panic!("{name}: SPIR-V 1.3 lowering failed: {e}"));
    }
    #[cfg(target_os = "windows")]
    {
        let mut hlsl = String::new();
        let hlsl_opts = wgpu::naga::back::hlsl::Options {
            shader_model: wgpu::naga::back::hlsl::ShaderModel::V6_6,
            ..Default::default()
        };
        let pipe_opts = wgpu::naga::back::hlsl::PipelineOptions::default();
        let mut writer = wgpu::naga::back::hlsl::Writer::new(&mut hlsl, &hlsl_opts, &pipe_opts);
        writer
            .write(module, info, None)
            .unwrap_or_else(|e| panic!("{name}: HLSL SM 6.6 lowering failed: {e}"));
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut msl = String::new();
        let msl_opts = wgpu::naga::back::msl::Options::default();
        let pipe_opts = wgpu::naga::back::msl::PipelineOptions::default();
        wgpu::naga::back::msl::write_string(module, info, &msl_opts, &pipe_opts)
            .unwrap_or_else(|e| panic!("{name}: MSL lowering failed: {e}"));
        let _ = msl;
    }
}

#[test]
fn all_shaders_parse_and_validate_offline() {
    for (name, src) in all_shaders() {
        let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        verify_backends(name, &module, &info);
    }
}

#[test]
fn all_subgroup_shaders_validate_offline_without_enable_subgroups() {
    for (name, src) in [
        ("softmax_sg", shaders::softmax_sg()),
        ("softmax_plain_sg", shaders::softmax_plain_sg()),
        ("softmax_cached_sg", shaders::softmax_cached_sg()),
        (
            "softmax_cached_plain_sg",
            shaders::softmax_cached_plain_sg(),
        ),
        ("argmax_sg", shaders::argmax_sg()),
        ("argmax_tile_sg", shaders::argmax_tile_sg()),
        ("fbank_sg", shaders::fbank_sg()),
        ("lfr_features_sg", shaders::lfr_features_sg()),
        ("flash_attend_plain_sg8", shaders::flash_attend_plain_sg8()),
        (
            "flash_attend_masked_sg8",
            shaders::flash_attend_masked_sg8(),
        ),
        (
            "flash_attend_plain_sg16",
            shaders::flash_attend_plain_sg16(),
        ),
        (
            "flash_attend_masked_sg16",
            shaders::flash_attend_masked_sg16(),
        ),
    ] {
        assert!(
            !src.contains("enable subgroups;"),
            "{name} emits subgroup extension"
        );
        let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let info = Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        verify_backends(name, &module, &info);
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

fn type_contains_f16(
    module: &wgpu::naga::Module,
    ty: wgpu::naga::Handle<wgpu::naga::Type>,
) -> bool {
    fn walk(
        module: &wgpu::naga::Module,
        ty: wgpu::naga::Handle<wgpu::naga::Type>,
        seen: &mut std::collections::HashSet<wgpu::naga::Handle<wgpu::naga::Type>>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        use wgpu::naga::TypeInner as T;
        match &module.types[ty].inner {
            T::Scalar(scalar) => scalar.kind == wgpu::naga::ScalarKind::Float && scalar.width == 2,
            T::Vector { scalar, .. } | T::Atomic(scalar) => {
                scalar.kind == wgpu::naga::ScalarKind::Float && scalar.width == 2
            }
            T::Matrix { scalar, .. } | T::CooperativeMatrix { scalar, .. } => {
                scalar.kind == wgpu::naga::ScalarKind::Float && scalar.width == 2
            }
            T::Pointer { base, .. } | T::Array { base, .. } | T::BindingArray { base, .. } => {
                walk(module, *base, seen)
            }
            T::Struct { members, .. } => members.iter().any(|member| walk(module, member.ty, seen)),
            _ => false,
        }
    }
    let mut seen = std::collections::HashSet::new();
    walk(module, ty, &mut seen)
}

#[test]
fn all_f16w_gemm_shaders_validate_offline_and_f32_accum_only() {
    use wgpu::naga::AddressSpace as A;
    let shaders = [
        ("bias0", gemm_f32::gemm_f16w_bias(false)),
        ("bias1", gemm_f32::gemm_f16w_bias(true)),
        ("bias_relu", gemm_f32::gemm_f16w_bias_relu()),
        ("small_bias0", gemm_f32::gemm_f16w_small_bias(false)),
        ("small_bias1", gemm_f32::gemm_f16w_small_bias(true)),
        ("small_relu", gemm_f32::gemm_f16w_small_relu()),
        ("lowreg0", gemm_f32::gemm_f16w_lowreg(false, false)),
        ("lowreg1", gemm_f32::gemm_f16w_lowreg(true, false)),
        ("lowreg_relu", gemm_f32::gemm_f16w_lowreg(false, true)),
        ("lowreg4_0", gemm_f32::gemm_f16w_lowreg4(false, false)),
        ("lowreg4_1", gemm_f32::gemm_f16w_lowreg4(true, false)),
        ("lowreg4_relu", gemm_f32::gemm_f16w_lowreg4(false, true)),
    ];
    for (name, src) in shaders {
        assert!(src.contains("enable f16;"), "{name}: missing f16 enable");
        assert!(
            !src.contains("enable subgroups;"),
            "{name}: emits subgroup extension"
        );
        let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let info = Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        verify_backends(name, &module, &info);
        let mut layouter = Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, gv)| gv.space == A::WorkGroup)
            .map(|(_, gv)| layouter[gv.ty].size)
            .sum();
        assert!(
            bytes <= 16_384,
            "{name} uses {bytes} bytes of workgroup storage"
        );
        for (_, gv) in module.global_variables.iter() {
            let has_f16 = type_contains_f16(&module, gv.ty);
            match gv.space {
                A::WorkGroup | A::Private => {
                    assert!(!has_f16, "{name}: f16 in workgroup/private global");
                }
                A::Uniform | A::Storage { .. } => {
                    let binding = gv
                        .binding
                        .expect("{name}: resource without binding")
                        .binding;
                    if binding == 1 {
                        assert!(has_f16, "{name}: binding 1 must contain f16");
                    } else {
                        assert!(!has_f16, "{name}: f16 in resource binding {binding}");
                    }
                }
                _ => {}
            }
        }
    }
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
