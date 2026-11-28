//! Minimal `model.safetensors` reader: one `File`, a JSON header, and a
//! reusable scratch buffer. No mmap: on Windows mapping a 893 MiB file charges
//! that whole range to `WorkingSet64` peak, which is exactly what we avoid.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, Context, Result};
use bytemuck::cast_slice_mut;

const MAX_HEADER: u64 = 64 << 20;
const STREAM_CHUNK: usize = 16 << 20; // bytes, <= 16 MiB per scratch fill

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

pub struct SafetensorsFile {
    file: File,
    len: u64,
    data_start: u64,
    tensors: HashMap<String, TensorInfo>,
    scratch: Vec<u8>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("打开 {}", path.display()))?;
        let len = file.metadata()?.len();
        let mut head = [0u8; 8];
        file.read_exact(&mut head)
            .with_context(|| format!("{} 缺少 safetensors 头", path.display()))?;
        let header_len = u64::from_le_bytes(head);
        if header_len == 0 || header_len > MAX_HEADER {
            bail!("safetensors 头长 {} 越界", header_len);
        }
        if 8 + header_len > len {
            bail!("safetensors 头被截断（{} > {}）", 8 + header_len, len);
        }
        let mut raw = vec![0u8; header_len as usize];
        file.read_exact(&mut raw).context("读取 safetensors 头")?;
        let json: serde_json::Value =
            serde_json::from_slice(&raw).context("解析 safetensors 头")?;
        let obj = json.as_object().context("safetensors 头不是对象")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, value) in obj {
            if name == "__metadata__" {
                continue;
            }
            let v = value
                .as_object()
                .with_context(|| format!("{name} 不是张量条目"))?;
            let dtype = v
                .get("dtype")
                .and_then(|x| x.as_str())
                .with_context(|| format!("{name} 缺 dtype"))?
                .to_string();
            let shape = v
                .get("shape")
                .and_then(|x| x.as_array())
                .with_context(|| format!("{name} 缺 shape"))?
                .iter()
                .map(|x| x.as_u64().map(|n| n as usize))
                .collect::<Option<Vec<usize>>>()
                .with_context(|| format!("{name} shape 不是整数数组"))?;
            let off = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .with_context(|| format!("{name} 缺 data_offsets"))?;
            if off.len() != 2 {
                bail!("{name} data_offsets 不是二元组");
            }
            let data_offsets = [
                off[0].as_u64().context("data_offsets[0]")?,
                off[1].as_u64().context("data_offsets[1]")?,
            ];
            let numel = shape.iter().product::<usize>();
            let want = if dtype == "F32" {
                (numel as u64) * 4
            } else {
                // The rest of this crate only consumes F32 tensors.
                bail!("{name} 的 dtype {dtype} 不是 F32");
            };
            if data_offsets[1] < data_offsets[0] || data_offsets[1] - data_offsets[0] != want {
                bail!("{name} data_offsets 长度与 {dtype} {shape:?} 不符");
            }
            if data_offsets[1] > len - (8 + header_len) {
                bail!("{name} data_offsets 超出文件末尾");
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    data_offsets,
                },
            );
        }
        Ok(Self {
            file,
            len,
            data_start: 8 + header_len,
            tensors,
            scratch: Vec::new(),
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("safetensors 缺少权重 {name}"))
    }

    #[allow(dead_code)]
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn numel(&self, name: &str) -> Result<usize> {
        Ok(self.info(name)?.shape.iter().product())
    }

    /// Read an F32 tensor into a caller-reused buffer. `out` is resized to the
    /// tensor's exact element count.
    pub fn read_f32_into(&mut self, name: &str, out: &mut Vec<f32>) -> Result<()> {
        let t = self.info(name)?;
        if t.dtype != "F32" {
            bail!("{name} 的 dtype {} 不是 F32", t.dtype);
        }
        let n = self.numel(name)?;
        out.resize(n, 0.0);
        self.file
            .seek(SeekFrom::Start(self.data_start + t.data_offsets[0]))
            .with_context(|| format!("seek {name}"))?;
        self.file
            .read_exact(cast_slice_mut(out.as_mut_slice()))
            .with_context(|| format!("读取 {name}"))?;
        Ok(())
    }

    /// Stream an F32 tensor in <= 16 MiB chunks, with one reused byte scratch
    /// buffer. The callback receives a borrowed `&[f32]` view; no weight-sized
    /// host allocation is made.
    pub fn stream_f32(
        &mut self,
        name: &str,
        mut f: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let (start, end) = {
            let t = self.info(name)?;
            if t.dtype != "F32" {
                bail!("{name} 的 dtype {} 不是 F32", t.dtype);
            }
            (t.data_offsets[0], t.data_offsets[1])
        };
        let total = (end - start) as usize;
        if !total.is_multiple_of(4) {
            bail!("{name} 的字节数不是 4 的倍数");
        }
        if self.len < self.data_start + end {
            bail!("{name} 超出 safetensors 数据区");
        }
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .with_context(|| format!("seek {name}"))?;
        let mut done = 0usize;
        while done < total {
            let take = STREAM_CHUNK.min(total - done);
            // Over-allocate 3 bytes and choose an aligned subslice, so
            // `cast_slice` is valid for any allocator alignment.
            if self.scratch.len() < take + 3 {
                self.scratch.resize(take + 3, 0);
            }
            let shift = (4 - (self.scratch.as_ptr() as usize & 3)) & 3;
            let buf = &mut self.scratch[shift..shift + take];
            self.file
                .read_exact(buf)
                .with_context(|| format!("流式读取 {name}"))?;
            let words: &[f32] = bytemuck::cast_slice(buf);
            f(words)?;
            done += take;
        }
        Ok(())
    }
}
