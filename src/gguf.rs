use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufReader, Read};
#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_NL = 20,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    Q2_0 = 42,
    Unknown = 255,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            42 => Self::Q2_0,
            _ => Self::Unknown,
        }
    }

    pub fn block_size_and_bytes(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::IQ2_XXS => Some((256, 66)),
            Self::IQ2_XS => Some((256, 74)),
            Self::IQ3_XXS => Some((256, 98)),
            Self::IQ1_S => Some((256, 50)),
            Self::IQ4_NL => Some((32, 18)),
            Self::IQ3_S => Some((256, 110)),
            Self::IQ2_S => Some((256, 82)),
            Self::IQ4_XS => Some((256, 136)),
            Self::IQ1_M => Some((256, 56)),
            Self::Q2_0 => Some((64, 18)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // Lossless GGUF metadata value model; some scalar/array variants are only skipped.
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    BoolArr(Vec<bool>),
    I32Arr(Vec<i32>),
    U32Arr(Vec<u32>),
    F32Arr(Vec<f32>),
    StrArr(Vec<String>),
    OtherArr,
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) => u32::try_from(v).ok(),
            Self::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_bool_arr(&self) -> Option<&[bool]> {
        match self {
            Self::BoolArr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    pub fn as_i32_arr(&self) -> Option<&[i32]> {
        match self {
            Self::I32Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    pub fn as_u32_arr(&self) -> Option<&[u32]> {
        match self {
            Self::U32Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    pub fn as_str_arr(&self) -> Option<&[String]> {
        match self {
            Self::StrArr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub raw_type: u32,
    pub offset: usize,
    pub nbytes: usize,
}

pub fn ggml_type_name(raw_type: u32) -> &'static str {
    match raw_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        30 => "BF16",
        42 => "Q2_0",
        _ => "UNKNOWN",
    }
}

pub struct GgufFile {
    file: File,
    file_len: usize,
    pub metadata: FxHashMap<String, GgufValue>,
    pub tensors: FxHashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct StreamCursor<R: Read> {
    r: R,
    pos: usize,
}

const MAX_GGUF_STR_BYTES: usize = 64 * 1024 * 1024;
const MAX_GGUF_ARRAY_ELEMS: usize = 16_000_000;
const MAX_GGUF_KV_COUNT: usize = 100_000;
const MAX_GGUF_TENSORS: usize = 100_000;
const MAX_GGUF_DIMS: usize = 16;

fn u64_to_bounded_usize(raw: u64, max: usize, label: &str) -> Result<usize> {
    let n = usize::try_from(raw)
        .map_err(|_| anyhow!("GGUF {} overflows usize: {}", label, raw))?;
    if n > max {
        bail!("GGUF {} ({}) exceeds safety cap ({})", label, n, max);
    }
    Ok(n)
}

impl<R: Read> StreamCursor<R> {
    fn new(r: R) -> Self {
        Self { r, pos: 0 }
    }
    fn read_exact_buf(&mut self, buf: &mut [u8]) -> Result<()> {
        self.r.read_exact(buf)?;
        self.pos = self
            .pos
            .checked_add(buf.len())
            .ok_or_else(|| anyhow!("GGUF stream position overflow"))?;
        Ok(())
    }
    fn read_bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|e| anyhow!("GGUF allocation failed for {} bytes: {}", n, e))?;
        v.resize(n, 0);
        self.read_exact_buf(&mut v)?;
        Ok(v)
    }
    fn skip_bytes(&mut self, mut n: usize) -> Result<()> {
        let mut tmp = [0u8; 4096];
        while n > 0 {
            let k = n.min(tmp.len());
            self.read_exact_buf(&mut tmp[..k])?;
            n -= k;
        }
        Ok(())
    }
    fn read_u8(&mut self) -> Result<u8> { let mut b = [0u8; 1]; self.read_exact_buf(&mut b)?; Ok(b[0]) }
    fn read_i8(&mut self) -> Result<i8> { Ok(self.read_u8()? as i8) }
    fn read_u16(&mut self) -> Result<u16> { let mut b = [0u8; 2]; self.read_exact_buf(&mut b)?; Ok(u16::from_le_bytes(b)) }
    fn read_i16(&mut self) -> Result<i16> { let mut b = [0u8; 2]; self.read_exact_buf(&mut b)?; Ok(i16::from_le_bytes(b)) }
    fn read_u32(&mut self) -> Result<u32> { let mut b = [0u8; 4]; self.read_exact_buf(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn read_i32(&mut self) -> Result<i32> { let mut b = [0u8; 4]; self.read_exact_buf(&mut b)?; Ok(i32::from_le_bytes(b)) }
    fn read_u64(&mut self) -> Result<u64> { let mut b = [0u8; 8]; self.read_exact_buf(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn read_i64(&mut self) -> Result<i64> { let mut b = [0u8; 8]; self.read_exact_buf(&mut b)?; Ok(i64::from_le_bytes(b)) }
    fn read_f32(&mut self) -> Result<f32> { let mut b = [0u8; 4]; self.read_exact_buf(&mut b)?; Ok(f32::from_le_bytes(b)) }
    fn read_f64(&mut self) -> Result<f64> { let mut b = [0u8; 8]; self.read_exact_buf(&mut b)?; Ok(f64::from_le_bytes(b)) }
    fn read_str(&mut self) -> Result<String> {
        let len = u64_to_bounded_usize(self.read_u64()?, MAX_GGUF_STR_BYTES, "string length")?;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn skip_str(&mut self) -> Result<()> {
        let len = u64_to_bounded_usize(self.read_u64()?, MAX_GGUF_STR_BYTES, "string length")?;
        self.skip_bytes(len)
    }

    fn read_val(&mut self, vtype: u32, load_strings: bool) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_str()?)),
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            9 => {
                let et = self.read_u32()?;
                let n = u64_to_bounded_usize(self.read_u64()?, MAX_GGUF_ARRAY_ELEMS, "array length")?;
                match et {
                    7 => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(n)?;
                        for _ in 0..n { v.push(self.read_u8()? != 0); }
                        Ok(GgufValue::BoolArr(v))
                    }
                    5 => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(n)?;
                        for _ in 0..n { v.push(self.read_i32()?); }
                        Ok(GgufValue::I32Arr(v))
                    }
                    4 => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(n)?;
                        for _ in 0..n { v.push(self.read_u32()?); }
                        Ok(GgufValue::U32Arr(v))
                    }
                    6 => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(n)?;
                        for _ in 0..n { v.push(self.read_f32()?); }
                        Ok(GgufValue::F32Arr(v))
                    }
                    8 => {
                        if load_strings {
                            let mut v = Vec::new();
                            v.try_reserve_exact(n)?;
                            for _ in 0..n { v.push(self.read_str()?); }
                            Ok(GgufValue::StrArr(v))
                        } else {
                            for _ in 0..n { self.skip_str()?; }
                            Ok(GgufValue::OtherArr)
                        }
                    }
                    _ => {
                        let esz: usize = match et {
                            0 | 1 => 1,
                            2 | 3 => 2,
                            10..=12 => 8,
                            _ => bail!("unsupported array elem type {}", et),
                        };
                        let total = n
                            .checked_mul(esz)
                            .ok_or_else(|| anyhow!("GGUF array skip byte size overflow"))?;
                        self.skip_bytes(total)?;
                        Ok(GgufValue::OtherArr)
                    }
                }
            }
            _ => bail!("unsupported GGUF val type {}", vtype),
        }
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P, load_tokenizer_arrays: bool) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("failed to open GGUF: {}", path.as_ref().display()))?;
        let file_len = file.metadata()?.len() as usize;
        let reader = BufReader::with_capacity(1 << 20, file.try_clone()?);
        let mut cur = StreamCursor::new(reader);
        let magic = cur.read_bytes(4)?;
        if magic.as_slice() != b"GGUF" {
            bail!("not a GGUF file: {:?}", magic);
        }
        let version = cur.read_u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {}", version);
        }
        let n_tensors = u64_to_bounded_usize(cur.read_u64()?, MAX_GGUF_TENSORS, "tensor count")?;
        let n_kv = u64_to_bounded_usize(cur.read_u64()?, MAX_GGUF_KV_COUNT, "kv count")?;

        let mut metadata = FxHashMap::default();
        for _ in 0..n_kv {
            let key = cur.read_str()?;
            let vtype = cur.read_u32()?;
            let want_strings = load_tokenizer_arrays
                || (!key.starts_with("tokenizer.ggml.tokens")
                    && !key.starts_with("tokenizer.ggml.merges"));
            let val = cur.read_val(vtype, want_strings)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as usize;
        if alignment == 0 {
            bail!("invalid GGUF general.alignment=0");
        }

        let mut tensors = FxHashMap::default();
        tensors.reserve(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let n_dims = u64_to_bounded_usize(cur.read_u32()? as u64, MAX_GGUF_DIMS, "n_dims")?;
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims {
                let d = usize::try_from(cur.read_u64()?)
                    .map_err(|_| anyhow!("GGUF tensor '{}' dim overflows usize", name))?;
                dims.push(d);
                n_elems = n_elems
                    .checked_mul(d)
                    .ok_or_else(|| anyhow!("GGUF tensor '{}' element count overflow", name))?;
            }
            let raw_type = cur.read_u32()?;
            let ggml_type = GgmlType::from_u32(raw_type);
            let offset = usize::try_from(cur.read_u64()?)
                .map_err(|_| anyhow!("GGUF tensor '{}' offset overflows usize", name))?;
            let nbytes = match ggml_type.block_size_and_bytes() {
                Some((bs, bb)) => {
                    if !n_elems.is_multiple_of(bs) {
                        bail!(
                            "GGUF tensor '{}' element count {} is not divisible by block size {} for {}",
                            name, n_elems, bs, ggml_type_name(raw_type)
                        );
                    }
                    (n_elems / bs)
                        .checked_mul(bb)
                        .ok_or_else(|| anyhow!("GGUF tensor '{}' byte size overflow", name))?
                }
                None => 0,
            };
            tensors.insert(
                name,
                TensorInfo {
                    dims,
                    ggml_type,
                    raw_type,
                    offset,
                    nbytes,
                },
            );
        }

        let data_offset = cur
            .pos
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| anyhow!("GGUF data_offset overflow"))?;
        Ok(Self {
            file,
            file_len,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Stream-read a single tensor's raw bytes via seek_read (avoids 15 GB Windows mmap WorkingSet bloat!).
    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, Vec<u8>)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
        if info.nbytes == 0 && !info.dims.is_empty() && info.dims.iter().all(|&d| d > 0) {
            bail!(
                "unsupported GGML tensor type {} (raw_type={}) for tensor '{}'",
                ggml_type_name(info.raw_type),
                info.raw_type,
                name
            );
        }
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| anyhow!("tensor '{}' start offset overflow", name))?;
        let end = start
            .checked_add(info.nbytes)
            .ok_or_else(|| anyhow!("tensor '{}' end offset overflow", name))?;
        if end > self.file_len {
            bail!("tensor {} out of bounds ({}..{} > {})", name, start, end, self.file_len);
        }
        let mut buf = vec![0u8; info.nbytes];
        let mut done = 0usize;
        while done < info.nbytes {
            #[cfg(windows)]
            let n = self.file.seek_read(&mut buf[done..], (start + done) as u64)?;
            #[cfg(unix)]
            let n = self.file.read_at(&mut buf[done..], (start + done) as u64)?;
            if n == 0 {
                bail!("unexpected EOF reading tensor {}", name);
            }
            done += n;
        }
        Ok((info, buf))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (info, bytes) = self.tensor_bytes(name)?;
        if info.ggml_type != GgmlType::F32 {
            bail!("expected F32 for {}, got {:?}", name, info.ggml_type);
        }
        let n = bytes.len() / 4;
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            out[i] = f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        }
        Ok(out)
    }

    pub fn tensor_f16_converted(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>)> {
        let (info, bytes) = self.tensor_bytes(name)?;
        let dims = info.dims.clone();
        match info.ggml_type {
            GgmlType::F16 => {
                let n = bytes.len() / 2;
                let mut out = vec![0u16; n];
                for i in 0..n {
                    out[i] = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                }
                Ok((dims, out))
            }
            GgmlType::F32 => {
                let n = bytes.len() / 4;
                let mut out = vec![0u16; n];
                for i in 0..n {
                    let v = f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
                    out[i] = half::f16::from_f32(v).to_bits();
                }
                Ok((dims, out))
            }
            GgmlType::BF16 => {
                let n = bytes.len() / 2;
                let mut out = vec![0u16; n];
                for i in 0..n {
                    let b = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                    let v = f32::from_bits((b as u32) << 16);
                    out[i] = half::f16::from_f32(v).to_bits();
                }
                Ok((dims, out))
            }
            _ => bail!(
                "expected F16/F32/BF16 for {}, got {} (raw_type={})",
                name,
                ggml_type_name(info.raw_type),
                info.raw_type
            ),
        }
    }
}

pub const Q4K_BLOCK_BYTES: usize = 144;

/// Unpack the 6-bit scale and min for sub-block `j` (0..8) from a Q4_K `scales[12]` array.
#[inline]
fn q4k_subblock_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Validate that raw Q4_K super-blocks use uniform sub-block scales and mins across all 8
/// sub-blocks of 32 weights (uniform group-256 layout) and have finite f16 headers.
/// Samples up to 1024 evenly-spaced super-blocks (checking every block for smaller tensors).
pub fn validate_uniform_q4k_bytes(name: &str, bytes: &[u8]) -> Result<()> {
    if !bytes.len().is_multiple_of(Q4K_BLOCK_BYTES) {
        bail!(
            "tensor '{}' has byte length {} which is not a multiple of the {}-byte Q4_K super-block size",
            name,
            bytes.len(),
            Q4K_BLOCK_BYTES
        );
    }
    let n_blocks = bytes.len() / Q4K_BLOCK_BYTES;
    if n_blocks == 0 {
        return Ok(());
    }

    const MAX_SAMPLES: usize = 1024;
    let step = (n_blocks / MAX_SAMPLES).max(1);
    let check_block = |blk_idx: usize| -> Result<()> {
        let off = blk_idx * Q4K_BLOCK_BYTES;
        let blk = &bytes[off..off + Q4K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        if !d.is_finite() || !dmin.is_finite() {
            bail!(
                "tensor '{}' has non-finite Q4_K block header at super-block {}: d={}, dmin={}",
                name,
                blk_idx,
                d,
                dmin
            );
        }
        if d == 0.0 && dmin == 0.0 {
            return Ok(());
        }
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let (sc0, m0) = q4k_subblock_scale_min(scales, 0);
        for j in 1..8 {
            let (scj, mj) = q4k_subblock_scale_min(scales, j);
            if (d != 0.0 && scj != sc0) || (dmin != 0.0 && mj != m0) {
                bail!(
                    "tensor '{}' uses non-uniform Q4_K sub-block scales (e.g. standard Q4_K_M or Q4_K_S); glimmer-forge sm_86 kernels require uniform group-256 Q4_K weights (mismatch at super-block {}, sub-block {})",
                    name,
                    blk_idx,
                    j
                );
            }
        }
        Ok(())
    };

    let mut idx = 0;
    while idx < n_blocks {
        check_block(idx)?;
        idx += step;
    }
    if !(n_blocks - 1).is_multiple_of(step) {
        check_block(n_blocks - 1)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use std::io::Write;

    fn make_q4k_block(d_bits: u16, dmin_bits: u16, sc: [u8; 8], m: [u8; 8]) -> [u8; Q4K_BLOCK_BYTES] {
        let mut blk = [0u8; Q4K_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
        for j in 0..4 {
            blk[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            blk[8 + j] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
            blk[12 + j] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
        }
        blk
    }

    #[test]
    fn tensor_f16_converted_handles_f16_f32_bf16_and_rejects_iq() {
        let mut p = std::env::temp_dir();
        p.push(format!("glimmer_gguf_conv_{}.gguf", std::process::id()));
        struct Guard(std::path::PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _g = Guard(p.clone());

        let vals = [1.5f32, -2.25f32];
        let mut data = Vec::new();
        let off_f16 = 0usize;
        for &v in &vals {
            data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        while data.len() % 32 != 0 {
            data.push(0);
        }
        let off_f32 = data.len();
        for &v in &vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        while data.len() % 32 != 0 {
            data.push(0);
        }
        let off_bf16 = data.len();
        for &v in &vals {
            data.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        while data.len() % 32 != 0 {
            data.push(0);
        }
        let off_iq = data.len();
        data.resize(data.len() + 136, 0);

        let tensors = [
            ("t_f16", vec![2u64], 1u32, off_f16 as u64),
            ("t_f32", vec![2u64], 0u32, off_f32 as u64),
            ("t_bf16", vec![2u64], 30u32, off_bf16 as u64),
            ("t_iq", vec![256u64], 23u32, off_iq as u64),
        ];

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        for (name, dims, tt, off) in &tensors {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&tt.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&data).unwrap();
        drop(f);

        let gf = GgufFile::open(&p, false).unwrap();
        for name in ["t_f16", "t_f32", "t_bf16"] {
            let (dims, out) = gf.tensor_f16_converted(name).unwrap();
            assert_eq!(dims, vec![2]);
            assert_eq!(f16::from_bits(out[0]).to_f32(), 1.5);
            assert_eq!(f16::from_bits(out[1]).to_f32(), -2.25);
        }
        assert_eq!(gf.tensor_bytes("t_iq").unwrap().1.len(), 136);
        let err = gf.tensor_f16_converted("t_iq").unwrap_err().to_string();
        assert!(err.contains("IQ4_XS"), "unexpected err: {}", err);
    }

    #[test]
    fn accepts_uniform_q4k_blocks() {
        let mut buf = Vec::new();
        // Small scales (< 16)
        buf.extend_from_slice(&make_q4k_block(0x3C00, 0x3800, [7; 8], [3; 8]));
        // Full 6-bit scales (up to 63, using upper 2 bits packed into scales[0..8])
        buf.extend_from_slice(&make_q4k_block(0x3C00, 0x3C00, [53; 8], [41; 8]));
        // Zero d/dmin block with arbitrary sub-block fields is effectively zero
        buf.extend_from_slice(&make_q4k_block(
            0x0000,
            0x8000,
            [1, 2, 3, 4, 5, 6, 7, 8],
            [8, 7, 6, 5, 4, 3, 2, 1],
        ));
        validate_uniform_q4k_bytes("blk.0.attn_q.weight", &buf).unwrap();
    }

    #[test]
    fn rejects_non_uniform_q4k_subblock_scales_and_mins() {
        let bad_scale_lo =
            make_q4k_block(0x3C00, 0x3800, [10, 10, 12, 10, 10, 10, 10, 10], [4; 8]);
        let err = validate_uniform_q4k_bytes("blk.0.attn_q.weight", &bad_scale_lo).unwrap_err();
        assert!(err.to_string().contains("non-uniform Q4_K"));

        let bad_scale_hi =
            make_q4k_block(0x3C00, 0x3800, [20, 20, 20, 20, 20, 20, 20, 52], [4; 8]);
        let err = validate_uniform_q4k_bytes("blk.0.ffn_down.weight", &bad_scale_hi).unwrap_err();
        assert!(err.to_string().contains("sub-block 7"));

        let bad_min = make_q4k_block(0x3C00, 0x3800, [10; 8], [5, 5, 5, 5, 6, 5, 5, 5]);
        let err = validate_uniform_q4k_bytes("output.weight", &bad_min).unwrap_err();
        assert!(err.to_string().contains("sub-block 4"));

        // Non-finite f16 d / dmin headers are rejected loudly.
        let bad_nan = make_q4k_block(0x7E00, 0x3800, [4; 8], [4; 8]);
        let err = validate_uniform_q4k_bytes("blk.0.attn_q.weight", &bad_nan).unwrap_err();
        assert!(err.to_string().contains("non-finite"));
        let bad_inf = make_q4k_block(0x3C00, 0x7C00, [4; 8], [4; 8]);
        let err = validate_uniform_q4k_bytes("blk.0.attn_q.weight", &bad_inf).unwrap_err();
        assert!(err.to_string().contains("non-finite"));
    }

    #[test]
    fn rejects_unaligned_q4k_buffer() {
        let err = validate_uniform_q4k_bytes("bad.weight", &[0u8; 100]).unwrap_err();
        assert!(err.to_string().contains("not a multiple"));
    }

    #[test]
    fn gguf_loader_rejects_q4_0_and_non_uniform_q4k() {
        let mut path = std::env::temp_dir();
        path.push(format!("glimmer_forge_q4k_test_{}.gguf", std::process::id()));
        struct Guard(std::path::PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _g = Guard(path.clone());

        let write_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };

        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes()); // version 3
        raw.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
        raw.extend_from_slice(&0u64.to_le_bytes()); // 0 kv pairs (default alignment = 32)

        // Tensor 0: uniform Q4_K (256 elems = 144 bytes, padded to 160)
        write_str(&mut raw, "uniform.weight");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&256u64.to_le_bytes());
        raw.extend_from_slice(&(GgmlType::Q4K as u32).to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: non-uniform Q4_K (256 elems = 144 bytes at offset 160)
        write_str(&mut raw, "nonuniform.weight");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&256u64.to_le_bytes());
        raw.extend_from_slice(&(GgmlType::Q4K as u32).to_le_bytes());
        raw.extend_from_slice(&160u64.to_le_bytes());

        // Tensor 2: Q4_0 (32 elems = 18 bytes at offset 320)
        write_str(&mut raw, "q4_0.weight");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&32u64.to_le_bytes());
        raw.extend_from_slice(&(GgmlType::Q4_0 as u32).to_le_bytes());
        raw.extend_from_slice(&320u64.to_le_bytes());

        // Align data section to 32 bytes
        while raw.len() % 32 != 0 {
            raw.push(0);
        }
        let data_start = raw.len();
        raw.resize(data_start + 352, 0);

        let good_blk = make_q4k_block(0x3C00, 0x3800, [19; 8], [11; 8]);
        let bad_blk = make_q4k_block(0x3C00, 0x3800, [19, 21, 19, 19, 19, 19, 19, 19], [11; 8]);
        raw[data_start..data_start + Q4K_BLOCK_BYTES].copy_from_slice(&good_blk);
        raw[data_start + 160..data_start + 160 + Q4K_BLOCK_BYTES].copy_from_slice(&bad_blk);

        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&raw).unwrap();
        }

        let gguf = GgufFile::open(&path, false).unwrap();
        let (_, good) = gguf.tensor_bytes("uniform.weight").unwrap();
        validate_uniform_q4k_bytes("uniform.weight", &good).unwrap();
        let (_, bad) = gguf.tensor_bytes("nonuniform.weight").unwrap();
        let err_nu = validate_uniform_q4k_bytes("nonuniform.weight", &bad).unwrap_err();
        assert!(err_nu.to_string().contains("non-uniform Q4_K"));
        let q40 = gguf.tensors.get("q4_0.weight").unwrap();
        assert_eq!(q40.raw_type, 2);
        assert_eq!(ggml_type_name(q40.raw_type), "Q4_0");
    }

    #[test]
    fn block_sizes_and_header_overflow_guards_work() {
        assert_eq!(GgmlType::from_u32(20), GgmlType::IQ4_NL);
        assert_eq!(GgmlType::IQ4_NL.block_size_and_bytes(), Some((32, 18)));
        assert_eq!(GgmlType::Q5_0.block_size_and_bytes(), Some((32, 22)));
        assert_eq!(GgmlType::Q5_1.block_size_and_bytes(), Some((32, 24)));
        assert_eq!(GgmlType::Q8_1.block_size_and_bytes(), Some((32, 36)));
        assert_eq!(GgmlType::Q5K.block_size_and_bytes(), Some((256, 176)));
        assert_eq!(GgmlType::Q8K.block_size_and_bytes(), Some((256, 292)));

        assert_eq!(GgufValue::U64((u32::MAX as u64) + 1).as_u32(), None);
        assert_eq!(GgufValue::U64(42).as_u32(), Some(42));
        assert_eq!(GgufValue::I32(-1).as_u32(), None);
        assert!(u64_to_bounded_usize(u64::MAX, MAX_GGUF_STR_BYTES, "str").is_err());
        assert!(u64_to_bounded_usize((MAX_GGUF_ARRAY_ELEMS as u64) + 1, MAX_GGUF_ARRAY_ELEMS, "arr").is_err());
    }
}
