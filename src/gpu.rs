use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

/// The capabilities that actually matter to the encoder, copied from the
/// opened device (not guessed from the adapter name or `has_f16()`).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub vendor: u32,
    pub device_id: u32,
    pub name: String,
    pub driver: String,
    pub driver_info: String,
    pub max_storage_binding: u64,
    pub max_workgroup_storage: u32,
    pub has_subgroup: bool,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub has_f16: bool,
    pub has_pipeline_cache: bool,
    pub has_timestamp: bool,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
    #[allow(dead_code)]
    pub caps: DeviceCaps,
    /// Bytes staged by `write_buffer` since the last drain. It is cumulative
    /// across calls on purpose: `write_buffer` keeps the host copy until the
    /// queue drains, and a per-call counter lets the small per-tensor writes
    /// accumulate the whole model (~900 MiB) before anything is polled.
    pending: std::cell::Cell<usize>,
    /// Reused MAP_READ staging buffer for the per-utterance transcript
    /// readback: a fresh buffer per call cost an allocation plus a second
    /// queue round-trip on every encode.
    stage: std::cell::RefCell<Option<wgpu::Buffer>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DeviceSelector {
    #[default]
    Auto,
    Runtime {
        api: wgpu::Backend,
        index: usize,
    },
    Cpu,
    Index(usize),
    Name(String),
    Igpu,
    Dgpu,
}

const RUNTIMES: &[(&str, wgpu::Backend)] = &[
    ("vulkan", wgpu::Backend::Vulkan),
    ("metal", wgpu::Backend::Metal),
    ("dx12", wgpu::Backend::Dx12),
    ("d3d12", wgpu::Backend::Dx12),
    ("gl", wgpu::Backend::Gl),
];

/// Most preferred API first. Metal is the OS compute API on Apple platforms,
/// where Vulkan only exists through a portability layer (MoltenVK), so the
/// order is platform-specific; everywhere else Vulkan is the native one.
const API_RANK_ORDER: [wgpu::Backend; 4] = if cfg!(any(target_os = "macos", target_os = "ios")) {
    [
        wgpu::Backend::Metal,
        wgpu::Backend::Vulkan,
        wgpu::Backend::Dx12,
        wgpu::Backend::Gl,
    ]
} else {
    [
        wgpu::Backend::Vulkan,
        wgpu::Backend::Metal,
        wgpu::Backend::Dx12,
        wgpu::Backend::Gl,
    ]
};

impl DeviceSelector {
    pub fn parse(spec: &str) -> Result<Self> {
        let s = spec.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if s.eq_ignore_ascii_case("cpu") {
            return Ok(Self::Cpu);
        }
        if s.eq_ignore_ascii_case("igpu") {
            return Ok(Self::Igpu);
        }
        if s.eq_ignore_ascii_case("dgpu") {
            return Ok(Self::Dgpu);
        }
        if s.eq_ignore_ascii_case("gpu") {
            bail!("`gpu` 不是适配器名字。用 auto、igpu、dgpu、vulkan、dx12，或适配器名称的一部分");
        }
        if let Some(rest) = s.strip_prefix('#') {
            return Ok(Self::Index(rest.trim().parse().context("device index")?));
        }
        if let Ok(i) = s.parse::<usize>() {
            return Ok(Self::Index(i));
        }
        let (name, index) = match s.split_once(':') {
            Some((n, i)) => (n, i.trim().parse().context("runtime device index")?),
            None => (s, 0usize),
        };
        if let Some((_, api)) = RUNTIMES.iter().find(|(n, _)| name.eq_ignore_ascii_case(n)) {
            return Ok(Self::Runtime { api: *api, index });
        }
        Ok(Self::Name(s.to_lowercase()))
    }

    fn matches(&self, info: &wgpu::AdapterInfo) -> bool {
        match self {
            Self::Auto => true,
            Self::Name(n) => info.name.to_lowercase().contains(n),
            Self::Igpu => info.device_type == wgpu::DeviceType::IntegratedGpu,
            Self::Dgpu => info.device_type == wgpu::DeviceType::DiscreteGpu,
            Self::Index(_) | Self::Cpu => true,
            Self::Runtime { api, .. } => info.backend == *api,
        }
    }
}

fn device_class(kind: wgpu::DeviceType) -> u8 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

fn rank(info: &wgpu::AdapterInfo) -> (u8, u8) {
    let class = device_class(info.device_type);
    let api = match info.backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 1,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    };
    (class, api)
}

fn instance_for(backends: wgpu::Backends) -> wgpu::Instance {
    if backends == wgpu::Backends::all() {
        return wgpu::Instance::default();
    }
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    wgpu::Instance::new(desc)
}

async fn adapters_for(selector: &DeviceSelector) -> Vec<wgpu::Adapter> {
    match selector {
        DeviceSelector::Runtime { api, .. } => {
            let b = wgpu::Backends::from(*api);
            instance_for(b).enumerate_adapters(b).await
        }
        // A name/class match tries Vulkan first: creating an instance over
        // *every* backend costs ~585 MiB of driver working set on this machine
        // (DX12/GL bring up their own runtimes), against ~55 MiB for Vulkan
        // alone. If nothing matches on Vulkan the caller falls back below.
        DeviceSelector::Name(_) | DeviceSelector::Igpu | DeviceSelector::Dgpu => {
            let vulkan = instance_for(wgpu::Backends::VULKAN)
                .enumerate_adapters(wgpu::Backends::VULKAN)
                .await;
            if vulkan
                .iter()
                .any(|a| selector.matches(&a.get_info()) && device_class(a.get_info().device_type) <= 2)
            {
                vulkan
            } else {
                instance_for(wgpu::Backends::all())
                    .enumerate_adapters(wgpu::Backends::all())
                    .await
            }
        }
        DeviceSelector::Index(_) => {
            instance_for(wgpu::Backends::all())
                .enumerate_adapters(wgpu::Backends::all())
                .await
        }
        DeviceSelector::Auto => {
            let mut all = Vec::new();
            for api in API_RANK_ORDER {
                let b = wgpu::Backends::from(api);
                let mut found = instance_for(b).enumerate_adapters(b).await;
                let discrete = found
                    .iter()
                    .any(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu);
                all.append(&mut found);
                if discrete {
                    break;
                }
            }
            all
        }
        DeviceSelector::Cpu => Vec::new(),
    }
}

fn list_names(adapters: &[wgpu::Adapter]) -> String {
    adapters
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let info = a.get_info();
            format!(
                "#{i} {} ({:?}, {:?})",
                info.name, info.backend, info.device_type
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn list_devices() -> Result<Vec<String>> {
    pollster::block_on(async {
        let adapters = instance_for(wgpu::Backends::all())
            .enumerate_adapters(wgpu::Backends::all())
            .await;
        if adapters.is_empty() {
            bail!("没有可见的 wgpu 适配器");
        }
        Ok(adapters
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let info = a.get_info();
                let lim = a.limits();
                let af = a.features();
                let sg = if af.contains(wgpu::Features::SUBGROUP) {
                    format!("{}..{}", info.subgroup_min_size, info.subgroup_max_size)
                } else {
                    "off".to_string()
                };
                format!(
                    "#{i} {} ({:?}, {:?}) binding {} MiB | f16={} subgroup={} smem={} cache={}",
                    info.name,
                    info.backend,
                    info.device_type,
                    lim.max_storage_buffer_binding_size / (1024 * 1024),
                    af.contains(wgpu::Features::SHADER_F16),
                    sg,
                    lim.max_compute_workgroup_storage_size,
                    af.contains(wgpu::Features::PIPELINE_CACHE),
                )
            })
            .collect())
    })
}

impl Gpu {
    pub async fn new_with(selector: DeviceSelector) -> Result<Self> {
        if selector == DeviceSelector::Cpu {
            bail!("cpu 是主机后端，不是 wgpu 设备");
        }
        let adapters = adapters_for(&selector).await;
        if adapters.is_empty() {
            bail!("没有 wgpu 适配器（{selector:?}）");
        }
        let candidates: Vec<&wgpu::Adapter> = match &selector {
            DeviceSelector::Index(i) => vec![adapters.get(*i).ok_or_else(|| {
                anyhow::anyhow!(
                    "设备 #{i} 不存在（可见 {} 个：{}）",
                    adapters.len(),
                    list_names(&adapters)
                )
            })?],
            sel => {
                let mut hits: Vec<(usize, &wgpu::Adapter)> = adapters
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| sel.matches(&a.get_info()))
                    .filter(|(_, a)| {
                        !matches!(sel, DeviceSelector::Auto)
                            || device_class(a.get_info().device_type) <= 2
                    })
                    .collect();
                if hits.is_empty() {
                    bail!(
                        "没有匹配 {sel:?} 的适配器（可见：{}）",
                        list_names(&adapters)
                    );
                }
                hits.sort_by_key(|(orig_idx, a)| {
                    let info = a.get_info();
                    (
                        rank(&info),
                        info.vendor,
                        info.device,
                        info.name.clone(),
                        *orig_idx,
                    )
                });
                let hits: Vec<&wgpu::Adapter> = hits.into_iter().map(|(_, a)| a).collect();
                match sel {
                    DeviceSelector::Runtime { index, .. } => {
                        vec![hits.get(*index).copied().ok_or_else(|| {
                            anyhow::anyhow!("该后端有 {} 个设备，下标 {index} 越界", hits.len())
                        })?]
                    }
                    DeviceSelector::Auto => hits,
                    _ => vec![hits[0]],
                }
            }
        };

        let mut opened = None;
        let mut skipped: Option<anyhow::Error> = None;
        // Per-dispatch GPU timing is diagnostic only, so the optional feature is
        // requested just for `SVS_GPU_PROF=1` runs and stays empty otherwise.
        let want_prof = crate::tuning::gpu_prof();
        for adapter in &candidates {
            let info = adapter.get_info();
            let limits = adapter.limits();
            let af = adapter.features();
            let timestamp = want_prof && af.contains(wgpu::Features::TIMESTAMP_QUERY);
            let required = if timestamp {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };
            let mut features = required;
            if !crate::tuning::no_pipe_cache() && af.contains(wgpu::Features::PIPELINE_CACHE) {
                features |= wgpu::Features::PIPELINE_CACHE;
            }
            if !crate::tuning::no_subgroup() && af.contains(wgpu::Features::SUBGROUP) {
                features |= wgpu::Features::SUBGROUP;
            }
            if !crate::tuning::no_f16() && af.contains(wgpu::Features::SHADER_F16) {
                features |= wgpu::Features::SHADER_F16;
            }
            let fallback = required;
            let mut attempts = vec![features];
            if features != fallback {
                // One retry with only the diagnostic feature (or none) before
                // discarding an otherwise usable adapter.
                attempts.push(fallback);
            }
            let mut failed = None;
            for feats in attempts {
                match adapter
                    .request_device(&wgpu::DeviceDescriptor {
                        label: Some("sensevoice-small-wgpu"),
                        required_features: feats,
                        required_limits: limits.clone(),
                        memory_hints: wgpu::MemoryHints::MemoryUsage,
                        ..Default::default()
                    })
                    .await
                {
                    Ok((device, queue)) => {
                        opened = Some((info, limits, device, queue));
                        break;
                    }
                    Err(e) => failed = Some(e.into()),
                }
            }
            if let Some(e) = failed {
                skipped = Some(e);
            }
            if opened.is_some() {
                break;
            }
        }
        let Some((info, limits, device, queue)) = opened else {
            return Err(skipped.context("request_device")?);
        };
        if limits.max_compute_workgroup_storage_size < crate::gemm_f32::GEMM_SMEM {
            bail!(
                "{} 的 workgroup 共享内存上限 {} 字节，GEMM 需要 {}",
                info.name,
                limits.max_compute_workgroup_storage_size,
                crate::gemm_f32::GEMM_SMEM
            );
        }
        let feats = device.features();
        let caps = DeviceCaps {
            backend: info.backend,
            device_type: info.device_type,
            vendor: info.vendor,
            device_id: info.device,
            name: info.name.clone(),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            max_storage_binding: limits.max_storage_buffer_binding_size,
            max_workgroup_storage: limits.max_compute_workgroup_storage_size,
            has_subgroup: feats.contains(wgpu::Features::SUBGROUP),
            subgroup_min_size: info.subgroup_min_size,
            subgroup_max_size: info.subgroup_max_size,
            has_f16: feats.contains(wgpu::Features::SHADER_F16),
            has_pipeline_cache: feats.contains(wgpu::Features::PIPELINE_CACHE),
            has_timestamp: feats.contains(wgpu::Features::TIMESTAMP_QUERY),
        };
        Ok(Self {
            device,
            queue,
            info,
            limits,
            features: feats,
            caps,
            pending: std::cell::Cell::new(0),
            stage: std::cell::RefCell::new(None),
        })
    }

    pub fn describe(&self) -> String {
        let c = &self.caps;
        let sg = if c.has_subgroup {
            format!("{}..{}", c.subgroup_min_size, c.subgroup_max_size)
        } else {
            "off".to_string()
        };
        format!(
            "{} ({:?}, {:?}) | {} {} | binding {} MiB | f16={} subgroup={} smem={} cache={}",
            c.name,
            c.backend,
            c.device_type,
            c.driver,
            c.driver_info,
            c.max_storage_binding / (1024 * 1024),
            c.has_f16,
            sg,
            c.max_workgroup_storage,
            c.has_pipeline_cache,
        )
    }

    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 255) & !255;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(256),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 255) & !255;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(256),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn write_at(&self, buf: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.queue.write_buffer(buf, offset, data);
    }

    pub fn upload_chunked(&self, buf: &wgpu::Buffer, data: &[u8]) -> Result<()> {
        self.upload_chunked_at(buf, 0, data)
    }

    /// [`Self::upload_chunked`] into a byte offset of a larger buffer (the
    /// weight slab).
    pub fn upload_chunked_at(&self, buf: &wgpu::Buffer, at: u64, data: &[u8]) -> Result<()> {
        const CHUNK: usize = 32 << 20;
        for (i, piece) in data.chunks(CHUNK).enumerate() {
            self.queue.write_buffer(buf, at + (i * CHUNK) as u64, piece);
            let pending = self.pending.get() + piece.len();
            if pending >= CHUNK {
                // Poll, not just submit: `write_buffer` stages host memory and
                // the copy only retires when the queue drains. Uploading is a
                // load-time cost, so the wait is free and bounds the staging.
                self.flush()?;
                self.pending.set(0);
            } else {
                self.pending.set(pending);
            }
        }
        Ok(())
    }

    pub fn pump(&self) -> Result<()> {
        let enc = self.device.create_command_encoder(&Default::default());
        self.queue.submit([enc.finish()]);
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        self.pump()?;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll")?;
        Ok(())
    }

    pub fn readback(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let size = (bytes + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size.max(4));
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll readback")?;
        rx.recv().context("map callback")?.context("map buffer")?;
        let data = slice.get_mapped_range()?;
        let out = data[..bytes as usize].to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Size the reusable readback staging buffer for `size` bytes and return
    /// it. The buffer grows to the largest clip seen and is mapped/unmapped per
    /// utterance by [`Self::map_staged`].
    pub fn stage_for(&self, size: u64) -> wgpu::Buffer {
        let need = size.max(4);
        let mut slot = self.stage.borrow_mut();
        if !slot.as_ref().map(|b| b.size() >= need).unwrap_or(false) {
            *slot = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-stage"),
                size: need,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        slot.clone().unwrap()
    }

    /// Map the first `size` bytes of `buf` (already filled by the graph's last
    /// submission) and copy them out. The caller must [`wgpu::Buffer::unmap`]
    /// ... which this does before returning.
    pub fn map_staged(&self, buf: &wgpu::Buffer, size: u64) -> Result<Vec<u8>> {
        let slice = buf.slice(..size.max(4));
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll stage")?;
        rx.recv().context("map callback")?.context("map buffer")?;
        let data = slice.get_mapped_range()?;
        let out = data.to_vec();
        drop(data);
        buf.unmap();
        Ok(out)
    }

    /// Copy several buffer prefixes into one staging buffer and map it once.
    ///
    /// Chaining several [`Self::readback`] calls submits and maps repeatedly;
    /// some drivers refuse the later maps ("failed to async map a buffer").
    /// One encoder plus one map avoids that and is what the debug dump uses.
    pub fn readback_many(&self, parts: &[(&wgpu::Buffer, u64)]) -> Result<Vec<u8>> {
        let sizes: Vec<u64> = parts
            .iter()
            .map(|(_, n)| (((*n).max(4)) + 3) & !3)
            .collect();
        let total: u64 = sizes.iter().sum();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-many"),
            size: total.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut off = 0u64;
        for ((buf, _), size) in parts.iter().zip(sizes.iter()) {
            enc.copy_buffer_to_buffer(buf, 0, &staging, off, *size);
            off += *size;
        }
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll readback-many")?;
        rx.recv().context("map callback")?.context("map buffer")?;
        let data = slice.get_mapped_range()?;
        let out = data.to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Build all pipelines, optionally reusing a persisted Vulkan pipeline
    /// cache. `cache_dir` is the model directory; the cache lives in its
    /// `.pipeline_cache` subdirectory.
    #[allow(dead_code)]
    pub fn pipelines(
        &self,
        jobs: &[PipeJob<'_>],
    ) -> Result<HashMap<String, wgpu::ComputePipeline>> {
        self.pipelines_cached(jobs, None)
    }

    pub fn pipelines_cached(
        &self,
        jobs: &[PipeJob<'_>],
        cache_dir: Option<&Path>,
    ) -> Result<HashMap<String, wgpu::ComputePipeline>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        if jobs.is_empty() {
            return Ok(HashMap::new());
        }
        let device = self.device.clone();
        // wgpu-hal's GLES backend has one non-reentrant context lock; creating
        // pipelines from several threads panics there. Other backends keep the
        // measured parallel build.
        let workers = if self.info.backend == wgpu::Backend::Gl {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(jobs.len())
        };
        let (pipe_cache, cache_path, existing) = if self.caps.has_pipeline_cache
            && !crate::tuning::no_pipe_cache()
            && cache_dir.is_some()
        {
            let hash = self.pipeline_hash(jobs);
            let name = format!(
                "svs_{}_{:04x}_{:04x}_{:016x}.bin",
                format!("{:?}", self.caps.backend).to_lowercase(),
                self.caps.vendor,
                self.caps.device_id,
                hash
            );
            let dir = cache_dir.map(|p| p.join(".pipeline_cache"));
            let dir = ensure_cache_dir(dir);
            let path = dir.join(name);
            let existing = std::fs::read(&path).ok().filter(|b| !b.is_empty());
            let cache = unsafe {
                self.device
                    .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                        label: Some("svs-pipe-cache"),
                        data: existing.as_deref(),
                        fallback: true,
                    })
            };
            (Some(cache), Some(path), existing)
        } else {
            (None, None, None)
        };
        let cache = pipe_cache.as_ref();
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::OnceLock<Result<wgpu::ComputePipeline>>> = (0..jobs.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let built =
                        build_pipeline(&device, job.label, &job.wgsl, job.entry, job.layout, cache);
                    let _ = slots[i].set(built);
                });
            }
        });
        let mut out = HashMap::with_capacity(jobs.len());
        for (slot, job) in slots.into_iter().zip(jobs) {
            let pipe = slot
                .into_inner()
                .expect("every job is picked up by a worker")?;
            if out.insert(job.label.to_string(), pipe).is_some() {
                anyhow::bail!("duplicate pipeline label {:?}", job.label);
            }
        }
        if let (Some(cache), Some(path)) = (pipe_cache.as_ref(), cache_path.as_ref()) {
            if let Some(data) = cache.get_data() {
                if !data.is_empty() && existing.as_deref() != Some(data.as_slice()) {
                    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
                    if std::fs::write(&tmp, &data)
                        .and_then(|()| std::fs::rename(&tmp, path))
                        .is_err()
                    {
                        let _ = std::fs::remove_file(&tmp);
                    }
                }
            }
        }
        Ok(out)
    }

    fn pipeline_hash(&self, jobs: &[PipeJob<'_>]) -> u64 {
        let c = &self.caps;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&(c.vendor as u64).to_le_bytes());
        mix(&(c.device_id as u64).to_le_bytes());
        mix(format!("{:?}", c.backend).as_bytes());
        mix(c.driver.as_bytes());
        mix(c.driver_info.as_bytes());
        mix(env!("CARGO_PKG_VERSION").as_bytes());
        for job in jobs {
            mix(&(job.label.len() as u64).to_le_bytes());
            mix(job.label.as_bytes());
            mix(&(job.entry.len() as u64).to_le_bytes());
            mix(job.entry.as_bytes());
            mix(&(job.wgsl.len() as u64).to_le_bytes());
            mix(job.wgsl.as_bytes());
        }
        hash
    }
}

fn ensure_cache_dir(dir: Option<std::path::PathBuf>) -> std::path::PathBuf {
    let fallback = std::env::temp_dir().join("svs-pipeline-cache");
    for candidate in dir.into_iter().chain(std::iter::once(fallback)) {
        if std::fs::create_dir_all(&candidate).is_err() {
            continue;
        }
        let probe = candidate.join(format!("svs-write-test-{}", std::process::id()));
        if std::fs::write(&probe, b"").is_ok() {
            let _ = std::fs::remove_file(&probe);
            return candidate;
        }
    }
    std::env::temp_dir().join("svs-pipeline-cache")
}

/// Build one pipeline on the calling thread.
fn build_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    entry: &str,
    layout: &wgpu::PipelineLayout,
    cache: Option<&wgpu::PipelineCache>,
) -> Result<wgpu::ComputePipeline> {
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache,
    });
    if let Some(e) = pollster::block_on(guard.pop()) {
        bail!("pipeline {label} 校验失败: {e}");
    }
    Ok(pipe)
}

/// [`Gpu::pipelines`] 的一条作业。
///
/// WGSL 是 owned 的：生成器每次返回新的 `String`，而这批作业比生成它的表达式
/// 活得久。layout 是必需的（这个 crate 的每条管线都用显式布局）。
pub struct PipeJob<'a> {
    pub label: &'a str,
    pub wgsl: String,
    pub entry: &'a str,
    pub layout: &'a wgpu::PipelineLayout,
}

impl<'a> PipeJob<'a> {
    pub fn new(
        label: &'a str,
        wgsl: String,
        entry: &'a str,
        layout: &'a wgpu::PipelineLayout,
    ) -> Self {
        Self {
            label,
            wgsl,
            entry,
            layout,
        }
    }
}
