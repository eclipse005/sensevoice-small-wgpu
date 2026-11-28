//! Quick cross-device GPU correctness check.
//!
//! Usage: gpu_check [--device SPEC] [--list-devices]

use std::process::ExitCode;

use anyhow::{bail, Result};

use sensevoice_small_wgpu::gpu::{list_devices, DeviceSelector, Gpu};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gpu_check: {e:#}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<()> {
    let mut device = "auto".to_string();
    let mut list = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--device" => {
                device = it
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--device 缺少值"))?;
            }
            "--list-devices" => list = true,
            other => bail!("未知参数 {other}，用 --device SPEC 或 --list-devices"),
        }
    }
    if list {
        for line in list_devices()? {
            println!("{line}");
        }
        return Ok(());
    }
    let sel = DeviceSelector::parse(&device)?;
    let gpu = pollster::block_on(Gpu::new_with(sel))?;
    eprintln!("gpu_check: {}", gpu.describe());
    sensevoice_small_wgpu::gpu_self_test::run_all(&gpu)?;
    eprintln!("ALL CHECKS PASSED");
    Ok(())
}
