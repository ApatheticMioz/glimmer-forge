use anyhow::{anyhow, bail, Context, Result};
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufReader, Read};
#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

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
    BF16 = 30,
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
            30 => Self::BF16,
            _ => Self::Unknown,
        }
    }

    pub fn block_size_and_bytes(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q4K => Some((256, 144)),
            Self::Q6K => Some((256, 210)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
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
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => Some(v as u32),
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
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    pub nbytes: usize,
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

impl<R: Read> StreamCursor<R> {
    fn new(r: R) -> Self {
        Self { r, pos: 0 }
    }
    fn read_exact_buf(&mut self, buf: &mut [u8]) -> Result<()> {
        self.r.read_exact(buf)?;
        self.pos += buf.len();
        Ok(())
    }
    fn read_bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut v = vec![0u8; n];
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
        let len = self.read_u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn skip_str(&mut self) -> Result<()> {
        let len = self.read_u64()? as usize;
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
                let n = self.read_u64()? as usize;
                match et {
                    7 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u8()? != 0); }
                        Ok(GgufValue::BoolArr(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_i32()?); }
                        Ok(GgufValue::I32Arr(v))
                    }
                    4 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u32()?); }
                        Ok(GgufValue::U32Arr(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_f32()?); }
                        Ok(GgufValue::F32Arr(v))
                    }
                    8 => {
                        if load_strings {
                            let mut v = Vec::with_capacity(n);
                            for _ in 0..n { v.push(self.read_str()?); }
                            Ok(GgufValue::StrArr(v))
                        } else {
                            for _ in 0..n { self.skip_str()?; }
                            Ok(GgufValue::OtherArr)
                        }
                    }
                    _ => {
                        let esz = match et {
                            0 | 1 => 1,
                            2 | 3 => 2,
                            10 | 11 | 12 => 8,
                            _ => bail!("unsupported array elem type {}", et),
                        };
                        self.skip_bytes(n * esz)?;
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
        if version < 2 || version > 3 {
            bail!("unsupported GGUF version {}", version);
        }
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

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

        let mut tensors = FxHashMap::default();
        tensors.reserve(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims {
                let d = cur.read_u64()? as usize;
                dims.push(d);
                n_elems *= d;
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?);
            let offset = cur.read_u64()? as usize;
            let nbytes = match ggml_type.block_size_and_bytes() {
                Some((bs, bb)) => (n_elems / bs) * bb,
                None => 0,
            };
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    nbytes,
                },
            );
        }

        let data_offset = ((cur.pos + alignment - 1) / alignment) * alignment;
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
        let start = self.data_offset + info.offset;
        let end = start + info.nbytes;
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
}
