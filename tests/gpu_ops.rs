//! Serial GPU integration test. Headless environments with no adapter pass.

use std::sync::Mutex;

use sensevoice_small_wgpu::gpu::{DeviceSelector, Gpu};

static GPU_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn gpu_ops_match_cpu_references() {
    let _guard = GPU_LOCK.lock().unwrap();
    let sel = match DeviceSelector::parse("auto") {
        Ok(s) => s,
        Err(_) => return,
    };
    let gpu = match pollster::block_on(Gpu::new_with(sel)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("gpu_ops: no GPU adapter available, skipping: {e}");
            return;
        }
    };
    if let Err(e) = sensevoice_small_wgpu::gpu_self_test::run_all(&gpu) {
        panic!("gpu self test failed: {e:#}");
    }
}

#[test]
fn multi_request_and_long_audio_over_8192_frames() {
    let _guard = GPU_LOCK.lock().unwrap();
    let model_dir = std::path::Path::new(r"D:\SenseVoiceSmall\model\SenseVoiceSmall");
    let wav_short = std::path::Path::new(r"D:\SenseVoiceSmall\fixtures\15s_en.wav");
    let wav_long = std::path::Path::new(r"D:\SenseVoiceSmall\fixtures\90s_en.wav");
    if !model_dir.exists() || !wav_short.exists() || !wav_long.exists() {
        eprintln!("gpu_ops: fixtures or model unavailable, skipping model integration tests");
        return;
    }
    let mut model = match sensevoice_small_wgpu::Model::load(model_dir, "auto") {
        Ok(m) => m,
        Err(e) => {
            eprintln!("gpu_ops: no GPU adapter available, skipping model integration tests: {e}");
            return;
        }
    };
    let s_short = sensevoice_small_wgpu::load_audio(wav_short).unwrap();
    let s_long = sensevoice_small_wgpu::load_audio(wav_long).unwrap();
    let opt = sensevoice_small_wgpu::Options::default();

    // 1. Multi-request buffer reuse: short -> long -> short.
    let r1 = model.transcribe(&s_short, &opt).unwrap();
    let r2 = model.transcribe(&s_long, &opt).unwrap();
    let r3 = model.transcribe(&s_short, &opt).unwrap();

    assert_eq!(
        r1.raw, r3.raw,
        "short->long->short changed short raw transcript"
    );
    assert_eq!(r1.text, r3.text, "short->long->short changed short text");
    assert_eq!(
        r1.segments[0].token_ids, r3.segments[0].token_ids,
        "short->long->short changed token_ids"
    );
    assert!(
        !r2.segments[0].token_ids.is_empty(),
        "long clip produced empty tokens"
    );

    // 2. Single continuous audio > 8192 frames (~9 minutes).
    let long_samples = vec![0.0f32; 9 * 60 * 16_000];
    let t = model.transcribe(&long_samples, &opt).unwrap();
    assert!(t.n_input > 8192, "expected >8192 frames, got {}", t.n_input);

    // 3. Re-transcribe short clip after 9-minute peak allocation to confirm clean reuse.
    let r4 = model.transcribe(&s_short, &opt).unwrap();
    assert_eq!(
        r1.segments[0].token_ids, r4.segments[0].token_ids,
        "short->long->9min->short changed token_ids"
    );
}
