//! GGUF reader: header parsing from bytes, memory-mapped files, multi-file sets.
//!
//! Layout of a GGUF file (version 2 or 3, little endian):
//!   magic "GGUF", u32 version, u64 tensor_count, u64 kv_count,
//!   kv_count x (string key, u32 value type, value),
//!   tensor_count x (string name, u32 n_dims, n_dims x u64 dims, u32 type, u64 offset),
//!   padding up to `general.alignment` (default 32), then the tensor data.
//! Tensor offsets are relative to the start of the data section.
//! Dimension 0 is the contiguous one (a row has `dims[0]` weights).
//!
//! Everything is lazy: opening a 48 GB shard maps it and reads only the header pages. Tensor bytes are
//! returned as slices of the mapping (zero copy), pages are loaded by the OS when touched.

use crate::error::{invalid, Error, Result};
use crate::types::GgmlType;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------ metadata values

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Array),
}

/// Arrays are stored typed so that the 129,280 token strings or ids do not become 129,280 enum values.
#[derive(Clone, Debug, PartialEq)]
pub enum Array {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    /// Arrays of arrays (not used by our model, kept so any file parses).
    Nested(Vec<Value>),
}

impl Array {
    pub fn len(&self) -> usize {
        match self {
            Array::U8(v) => v.len(),
            Array::I8(v) => v.len(),
            Array::U16(v) => v.len(),
            Array::I16(v) => v.len(),
            Array::U32(v) => v.len(),
            Array::I32(v) => v.len(),
            Array::U64(v) => v.len(),
            Array::I64(v) => v.len(),
            Array::F32(v) => v.len(),
            Array::F64(v) => v.len(),
            Array::Bool(v) => v.len(),
            Array::Str(v) => v.len(),
            Array::Nested(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            Array::U8(_) => "u8",
            Array::I8(_) => "i8",
            Array::U16(_) => "u16",
            Array::I16(_) => "i16",
            Array::U32(_) => "u32",
            Array::I32(_) => "i32",
            Array::U64(_) => "u64",
            Array::I64(_) => "i64",
            Array::F32(_) => "f32",
            Array::F64(_) => "f64",
            Array::Bool(_) => "bool",
            Array::Str(_) => "string",
            Array::Nested(_) => "array",
        }
    }
    /// Integer arrays as u64 (negative values are an error).
    pub fn to_u64s(&self) -> Option<Vec<u64>> {
        fn conv<T: Copy + TryInto<u64>>(v: &[T]) -> Option<Vec<u64>> {
            v.iter().map(|x| (*x).try_into().ok()).collect()
        }
        match self {
            Array::U8(v) => conv(v),
            Array::I8(v) => conv(v),
            Array::U16(v) => conv(v),
            Array::I16(v) => conv(v),
            Array::U32(v) => conv(v),
            Array::I32(v) => conv(v),
            Array::U64(v) => Some(v.clone()),
            Array::I64(v) => conv(v),
            _ => None,
        }
    }
    pub fn to_f64s(&self) -> Option<Vec<f64>> {
        match self {
            Array::F32(v) => Some(v.iter().map(|x| *x as f64).collect()),
            Array::F64(v) => Some(v.clone()),
            other => other.to_u64s().map(|v| v.into_iter().map(|x| x as f64).collect()),
        }
    }
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::U8(_) => "u8",
            Value::I8(_) => "i8",
            Value::U16(_) => "u16",
            Value::I16(_) => "i16",
            Value::U32(_) => "u32",
            Value::I32(_) => "i32",
            Value::U64(_) => "u64",
            Value::I64(_) => "i64",
            Value::F32(_) => "f32",
            Value::F64(_) => "f64",
            Value::Bool(_) => "bool",
            Value::Str(_) => "string",
            Value::Array(_) => "array",
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            Value::Bool(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::I8(v) => Some(v as i64),
            Value::I16(v) => Some(v as i64),
            Value::I32(v) => Some(v as i64),
            Value::I64(v) => Some(v),
            ref other => other.as_u64().and_then(|v| i64::try_from(v).ok()),
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            ref other => other.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            Value::U8(v) => Some(v != 0),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
    /// Short human description that never prints a giant array.
    pub fn summary(&self, max_chars: usize) -> String {
        match self {
            Value::Str(s) => {
                let one_line = s.replace('\n', "\\n");
                if one_line.chars().count() > max_chars {
                    format!("\"{}...\" ({} chars)", one_line.chars().take(max_chars).collect::<String>(), s.chars().count())
                } else {
                    format!("\"{one_line}\"")
                }
            }
            Value::Array(a) => {
                let head: Vec<String> = match a {
                    Array::Str(v) => v.iter().take(4).map(|s| format!("{s:?}")).collect(),
                    Array::U32(v) => v.iter().take(8).map(|x| x.to_string()).collect(),
                    Array::I32(v) => v.iter().take(8).map(|x| x.to_string()).collect(),
                    Array::U64(v) => v.iter().take(8).map(|x| x.to_string()).collect(),
                    Array::F32(v) => v.iter().take(8).map(|x| x.to_string()).collect(),
                    _ => vec![],
                };
                format!("{}[{}] [{}{}]", a.type_name(), a.len(), head.join(", "), if a.len() > head.len() { ", ..." } else { "" })
            }
            Value::F32(v) => format!("{v}"),
            Value::F64(v) => format!("{v}"),
            Value::Bool(v) => format!("{v}"),
            other => match other.as_i64() {
                Some(v) => v.to_string(),
                None => other.as_u64().map(|v| v.to_string()).unwrap_or_default(),
            },
        }
    }
}

/// Ordered key/value store (order of the file is kept, lookups are by hash).
#[derive(Clone, Debug, Default)]
pub struct Metadata {
    entries: Vec<(String, Value)>,
    index: HashMap<String, usize>,
}

impl Metadata {
    pub fn insert(&mut self, key: String, value: Value) {
        if let Some(&i) = self.index.get(&key) {
            self.entries[i].1 = value;
        } else {
            self.index.insert(key.clone(), self.entries.len());
            self.entries.push((key, value));
        }
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }
    pub fn contains(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn require(&self, key: &str) -> Result<&Value> {
        self.get(key).ok_or_else(|| Error::MissingKey(key.to_string()))
    }
    pub fn u64(&self, key: &str) -> Result<u64> {
        self.require(key)?.as_u64().ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "unsigned integer" })
    }
    pub fn u32(&self, key: &str) -> Result<u32> {
        let v = self.u64(key)?;
        u32::try_from(v).map_err(|_| Error::WrongKeyType { key: key.into(), expected: "u32" })
    }
    pub fn f64(&self, key: &str) -> Result<f64> {
        self.require(key)?.as_f64().ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "number" })
    }
    pub fn f32(&self, key: &str) -> Result<f32> {
        self.f64(key).map(|v| v as f32)
    }
    pub fn bool(&self, key: &str) -> Result<bool> {
        self.require(key)?.as_bool().ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "bool" })
    }
    pub fn str(&self, key: &str) -> Result<&str> {
        self.require(key)?.as_str().ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "string" })
    }
    pub fn array(&self, key: &str) -> Result<&Array> {
        self.require(key)?.as_array().ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "array" })
    }
    pub fn u64_array(&self, key: &str) -> Result<Vec<u64>> {
        self.array(key)?.to_u64s().ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "integer array" })
    }
    pub fn u32_array(&self, key: &str) -> Result<Vec<u32>> {
        self.u64_array(key)?
            .into_iter()
            .map(|v| u32::try_from(v).map_err(|_| Error::WrongKeyType { key: key.into(), expected: "u32 array" }))
            .collect()
    }
    pub fn f32_array(&self, key: &str) -> Result<Vec<f32>> {
        self.array(key)?
            .to_f64s()
            .map(|v| v.into_iter().map(|x| x as f32).collect())
            .ok_or_else(|| Error::WrongKeyType { key: key.into(), expected: "number array" })
    }
    pub fn str_array(&self, key: &str) -> Result<&[String]> {
        match self.array(key)? {
            Array::Str(v) => Ok(v),
            _ => Err(Error::WrongKeyType { key: key.into(), expected: "string array" }),
        }
    }
}

// ------------------------------------------------------------------ tensor descriptors

#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// `dims[0]` is the fastest varying (a row). Up to 4 entries.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset from the start of the data section of the file that holds this tensor.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    /// Weights in one row.
    pub fn row_len(&self) -> u64 {
        self.dims.first().copied().unwrap_or(1)
    }
    /// Number of rows (all dims but the first).
    pub fn n_rows(&self) -> u64 {
        self.dims.iter().skip(1).product()
    }
    pub fn row_bytes(&self) -> Result<u64> {
        Ok(self.ty.row_bytes(self.row_len() as usize)? as u64)
    }
    /// Stored size in bytes. Zero for unknown types.
    pub fn n_bytes(&self) -> u64 {
        match self.ty.row_bytes(self.row_len() as usize) {
            Ok(rb) => rb as u64 * self.n_rows(),
            Err(_) => 0,
        }
    }
    /// For stacked expert tensors `[in, out, n_experts]`: the number of experts.
    pub fn n_experts(&self) -> Option<u64> {
        if self.dims.len() == 3 {
            Some(self.dims[2])
        } else {
            None
        }
    }
    /// Bytes of one expert slice of a 3-D stacked tensor.
    pub fn expert_bytes(&self) -> Option<u64> {
        self.n_experts().map(|e| self.n_bytes() / e)
    }
    /// `blk.12.ffn_gate_exps.weight` -> (Some(12), "ffn_gate_exps.weight"). Non-layer tensors -> (None, name).
    pub fn layer_and_role(&self) -> (Option<u32>, &str) {
        split_layer_name(&self.name)
    }
}

pub fn split_layer_name(name: &str) -> (Option<u32>, &str) {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((n, role)) = rest.split_once('.') {
            if let Ok(l) = n.parse::<u32>() {
                return (Some(l), role);
            }
        }
    }
    (None, name)
}

// ------------------------------------------------------------------ header parsing

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or(Error::Truncated { needed: u64::MAX, have: self.b.len() as u64 })?;
        if end > self.b.len() {
            return Err(Error::Truncated { needed: end as u64, have: self.b.len() as u64 });
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > (self.b.len() - self.p.min(self.b.len())) as u64 {
            return Err(Error::Truncated { needed: self.p as u64 + n, have: self.b.len() as u64 });
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
    fn remaining(&self) -> u64 {
        (self.b.len() - self.p) as u64
    }
}

fn scalar_size(t: u32) -> Option<u64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

fn read_scalar(c: &mut Cursor, t: u32) -> Result<Value> {
    Ok(match t {
        0 => Value::U8(c.u8()?),
        1 => Value::I8(c.u8()? as i8),
        2 => Value::U16(c.u16()?),
        3 => Value::I16(c.u16()? as i16),
        4 => Value::U32(c.u32()?),
        5 => Value::I32(c.u32()? as i32),
        6 => Value::F32(f32::from_bits(c.u32()?)),
        7 => Value::Bool(c.u8()? != 0),
        8 => Value::Str(c.string()?),
        10 => Value::U64(c.u64()?),
        11 => Value::I64(c.u64()? as i64),
        12 => Value::F64(f64::from_bits(c.u64()?)),
        other => return invalid(format!("unknown metadata value type {other}")),
    })
}

fn read_array(c: &mut Cursor) -> Result<Array> {
    let et = c.u32()?;
    let n = c.u64()?;
    // refuse absurd lengths before allocating: every element takes at least one byte (strings take 8)
    let min_each = scalar_size(et).unwrap_or(if et == 8 { 8 } else { 4 });
    if n.saturating_mul(min_each) > c.remaining() {
        return Err(Error::Truncated { needed: c.p as u64 + n.saturating_mul(min_each), have: c.b.len() as u64 });
    }
    let n = n as usize;
    macro_rules! typed {
        ($variant:ident, $read:expr) => {{
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push($read);
            }
            Array::$variant(v)
        }};
    }
    Ok(match et {
        0 => typed!(U8, c.u8()?),
        1 => typed!(I8, c.u8()? as i8),
        2 => typed!(U16, c.u16()?),
        3 => typed!(I16, c.u16()? as i16),
        4 => typed!(U32, c.u32()?),
        5 => typed!(I32, c.u32()? as i32),
        6 => typed!(F32, f32::from_bits(c.u32()?)),
        7 => typed!(Bool, c.u8()? != 0),
        8 => typed!(Str, c.string()?),
        10 => typed!(U64, c.u64()?),
        11 => typed!(I64, c.u64()? as i64),
        12 => typed!(F64, f64::from_bits(c.u64()?)),
        9 => {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(Value::Array(read_array(c)?));
            }
            Array::Nested(v)
        }
        other => return invalid(format!("unknown array element type {other}")),
    })
}

/// Everything in a GGUF file before the tensor data.
#[derive(Clone, Debug)]
pub struct Header {
    pub version: u32,
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
    /// Alignment of the data section (`general.alignment`, default 32).
    pub alignment: u64,
    /// Byte offset of the tensor data section from the start of the file.
    pub data_offset: u64,
}

impl Header {
    /// Parse a header from the start of a file. `bytes` may be a truncated copy of the file (for
    /// example the first few MB fetched with an HTTP range request) as long as it covers the header.
    pub fn parse(bytes: &[u8]) -> Result<Header> {
        let mut c = Cursor { b: bytes, p: 0 };
        let magic: [u8; 4] = c.take(4)?.try_into().unwrap();
        if &magic != b"GGUF" {
            return Err(Error::BadMagic(magic));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(Error::UnsupportedVersion(version));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        if n_kv > c.remaining() || n_tensors > c.remaining() {
            return Err(Error::Truncated { needed: c.p as u64 + n_kv.max(n_tensors), have: bytes.len() as u64 });
        }
        let mut metadata = Metadata::default();
        for _ in 0..n_kv {
            let key = c.string()?;
            let t = c.u32()?;
            let v = if t == 9 { Value::Array(read_array(&mut c)?) } else { read_scalar(&mut c, t)? };
            metadata.insert(key, v);
        }
        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()?;
            if nd == 0 || nd > 4 {
                return invalid(format!("tensor `{name}` has {nd} dimensions (1 to 4 allowed)"));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ty = GgmlType::from_u32(c.u32()?);
            let offset = c.u64()?;
            let mut prod: u64 = 1;
            for &d in &dims {
                prod = prod.checked_mul(d).ok_or_else(|| Error::Invalid(format!("tensor `{name}` size overflows")))?;
            }
            if ty.is_known() {
                ty.row_bytes(dims[0] as usize).map_err(|e| Error::Invalid(format!("tensor `{name}`: {e}")))?;
            }
            tensors.push(TensorInfo { name, dims, ty, offset });
        }
        let alignment = match metadata.get("general.alignment") {
            Some(v) => v.as_u64().filter(|a| *a > 0 && a.is_power_of_two()).ok_or_else(|| Error::Invalid("bad general.alignment".into()))?,
            None => 32,
        };
        let data_offset = (c.p as u64).div_ceil(alignment) * alignment;
        Ok(Header { version, metadata, tensors, alignment, data_offset })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Total stored bytes of all tensors.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.n_bytes()).sum()
    }
}

// ------------------------------------------------------------------ mapped file

#[derive(Clone, Copy, Debug, Default)]
pub struct OpenOptions {
    /// Do not fail when tensor data lies beyond the end of the file. Used for header-only copies.
    pub allow_truncated: bool,
}

/// One GGUF file mapped into memory.
pub struct GgufFile {
    pub path: PathBuf,
    pub header: Header,
    map: Mmap,
    name_index: HashMap<String, usize>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<GgufFile> {
        Self::open_with(path, OpenOptions::default())
    }

    pub fn open_with(path: impl AsRef<Path>, opts: OpenOptions) -> Result<GgufFile> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // SAFETY: the mapping is read-only. If another process truncates the file while mapped, reads of
        // missing pages would fault. Model files are immutable during a run, which is the engine's contract.
        let map = unsafe { Mmap::map(&file)? };
        let header = Header::parse(&map)?;
        let len = map.len() as u64;
        if !opts.allow_truncated {
            for t in &header.tensors {
                let end = header.data_offset.checked_add(t.offset).and_then(|s| s.checked_add(t.n_bytes()));
                match end {
                    Some(e) if e <= len => {}
                    _ => {
                        return invalid(format!(
                            "{}: tensor `{}` ends beyond the end of the file (file has {len} bytes). Is the file complete?",
                            path.display(),
                            t.name
                        ))
                    }
                }
            }
        }
        let name_index = header.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(GgufFile { path, header, map, name_index })
    }

    pub fn len(&self) -> u64 {
        self.map.len() as u64
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    /// Raw pointer and byte length of the underlying read-only mmap (for `cudaHostRegister`).
    pub fn mmap_region(&self) -> (*const u8, usize) {
        (self.map.as_ptr(), self.map.len())
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.name_index.get(name).map(|&i| &self.header.tensors[i])
    }

    fn range(&self, t: &TensorInfo) -> Result<(usize, usize)> {
        if !t.ty.is_known() {
            return Err(Error::UnsupportedType(format!("tensor `{}` has unknown type {}", t.name, t.ty)));
        }
        let start = self.header.data_offset + t.offset;
        let end = start + t.n_bytes();
        if end > self.len() {
            return invalid(format!("tensor `{}` data is not present in this file (truncated copy?)", t.name));
        }
        Ok((start as usize, end as usize))
    }

    /// Raw stored bytes of a tensor, zero copy.
    pub fn tensor_data(&self, t: &TensorInfo) -> Result<&[u8]> {
        let (s, e) = self.range(t)?;
        Ok(&self.map[s..e])
    }

    /// Bytes of one expert of a stacked `[in, out, n_experts]` tensor.
    pub fn expert_data(&self, t: &TensorInfo, expert: u64) -> Result<&[u8]> {
        let n = t.n_experts().ok_or_else(|| Error::Invalid(format!("tensor `{}` is not a stacked expert tensor", t.name)))?;
        if expert >= n {
            return invalid(format!("expert {expert} out of range 0..{n} for `{}`", t.name));
        }
        let eb = t.n_bytes() / n;
        let (s, _) = self.range(t)?;
        Ok(&self.map[s + (expert * eb) as usize..s + ((expert + 1) * eb) as usize])
    }

    /// Bytes of rows `[first, first + count)` of a tensor.
    pub fn rows_data(&self, t: &TensorInfo, first: u64, count: u64) -> Result<&[u8]> {
        if first + count > t.n_rows() {
            return invalid(format!("rows {first}+{count} out of range 0..{} for `{}`", t.n_rows(), t.name));
        }
        let rb = t.row_bytes()?;
        let (s, _) = self.range(t)?;
        Ok(&self.map[s + (first * rb) as usize..s + ((first + count) * rb) as usize])
    }

    /// Hint the OS about how a tensor will be read (unix). Never fails the caller.
    pub fn advise(&self, t: &TensorInfo, advice: Advice) {
        #[cfg(unix)]
        if let Ok((s, e)) = self.range(t) {
            let a = match advice {
                Advice::WillNeed => memmap2::Advice::WillNeed,
                Advice::Sequential => memmap2::Advice::Sequential,
                Advice::Random => memmap2::Advice::Random,
            };
            let page = 16384usize; // covers 4 KiB and 16 KiB page systems
            let s_al = s / page * page;
            let _ = self.map.advise_range(a, s_al, e - s_al);
        }
        #[cfg(not(unix))]
        let _ = (t, advice);
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Advice {
    WillNeed,
    Sequential,
    Random,
}

// ------------------------------------------------------------------ multi-file set

/// Position of a tensor inside a [`GgufSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorRef {
    pub file: usize,
    pub index: usize,
}

/// Several GGUF files that together hold one model. Our model is shards 1,2,4..8 of the AtomicChat
/// Q2_K split plus one separate Engram file, so the set accepts any list of files and does not require
/// shard numbers to be contiguous. Metadata lookups use the first file that has the key.
pub struct GgufSet {
    pub files: Vec<GgufFile>,
    index: HashMap<String, TensorRef>,
    /// Shard numbers (1 based) that the `split.count` metadata promises but that were not opened.
    pub missing_shards: Vec<u32>,
    merged: Metadata,
}

impl GgufSet {
    pub fn open_paths<P: AsRef<Path>>(paths: &[P], opts: OpenOptions) -> Result<GgufSet> {
        let mut files = Vec::new();
        for p in paths {
            files.push(GgufFile::open_with(p, opts)?);
        }
        Self::from_files(files)
    }

    /// Open `first` and every sibling whose name follows `<stem>-NNNNN-of-MMMMM.gguf` and exists next to it.
    /// Missing shards are recorded in `missing_shards`, not an error.
    pub fn open_shards(first: impl AsRef<Path>, opts: OpenOptions) -> Result<GgufSet> {
        let first = first.as_ref();
        let name = first.file_name().and_then(|s| s.to_str()).ok_or_else(|| Error::Invalid("bad path".into()))?;
        let dir = first.parent().unwrap_or_else(|| Path::new("."));
        let paths = match parse_shard_name(name) {
            Some((stem, _, total)) => {
                let mut v = vec![];
                for i in 1..=total {
                    let p = dir.join(format!("{stem}-{i:05}-of-{total:05}.gguf"));
                    if p.exists() {
                        v.push(p);
                    }
                }
                // Auto-include sibling Engram GGUF (e.g. DeepSeek-V4.1-*-engram-*.gguf) when present
                if let Ok(rd) = std::fs::read_dir(dir) {
                    let mut extra: Vec<PathBuf> = rd
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| {
                            p.extension().and_then(|s| s.to_str()) == Some("gguf")
                                && p.file_name()
                                    .and_then(|s| s.to_str())
                                    .map(|s| s.to_ascii_lowercase().contains("engram"))
                                    .unwrap_or(false)
                                && !v.contains(p)
                        })
                        .collect();
                    extra.sort();
                    v.extend(extra);
                }
                v
            }
            None => vec![first.to_path_buf()],
        };
        Self::open_paths(&paths, opts)
    }

    pub fn from_files(files: Vec<GgufFile>) -> Result<GgufSet> {
        let mut index = HashMap::new();
        let mut merged = Metadata::default();
        let mut have = std::collections::BTreeSet::new();
        let mut expected = 0u32;
        for (fi, f) in files.iter().enumerate() {
            for (ti, t) in f.header.tensors.iter().enumerate() {
                if index.insert(t.name.clone(), TensorRef { file: fi, index: ti }).is_some() {
                    return invalid(format!("tensor `{}` appears in more than one file", t.name));
                }
            }
            for (k, v) in f.header.metadata.iter() {
                if !merged.contains(k) {
                    merged.insert(k.to_string(), v.clone());
                }
            }
            if let (Ok(no), Ok(cnt)) = (f.header.metadata.u32("split.no"), f.header.metadata.u32("split.count")) {
                if cnt > 1 {
                    have.insert(no + 1);
                    expected = expected.max(cnt);
                }
            }
        }
        let missing_shards = (1..=expected).filter(|i| !have.contains(i)).collect();
        Ok(GgufSet { files, index, missing_shards, merged })
    }

    /// Merged metadata (first file wins).
    pub fn metadata(&self) -> &Metadata {
        &self.merged
    }
    pub fn tensor_ref(&self, name: &str) -> Option<TensorRef> {
        self.index.get(name).copied()
    }
    pub fn info(&self, r: TensorRef) -> &TensorInfo {
        &self.files[r.file].header.tensors[r.index]
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_ref(name).map(|r| self.info(r))
    }
    pub fn data(&self, r: TensorRef) -> Result<&[u8]> {
        self.files[r.file].tensor_data(self.info(r))
    }
    pub fn expert_data(&self, r: TensorRef, expert: u64) -> Result<&[u8]> {
        self.files[r.file].expert_data(self.info(r), expert)
    }
    /// All tensors with their location, in file order.
    pub fn tensors(&self) -> impl Iterator<Item = (TensorRef, &TensorInfo)> {
        self.files.iter().enumerate().flat_map(|(fi, f)| {
            f.header.tensors.iter().enumerate().map(move |(ti, t)| (TensorRef { file: fi, index: ti }, t))
        })
    }
    pub fn n_tensors(&self) -> usize {
        self.index.len()
    }
}

/// `name-00004-of-00008.gguf` -> ("name", 4, 8)
pub fn parse_shard_name(file_name: &str) -> Option<(&str, u32, u32)> {
    let base = file_name.strip_suffix(".gguf")?;
    let (rest, total) = base.rsplit_once("-of-")?;
    let (stem, no) = rest.rsplit_once('-')?;
    if no.len() != 5 || total.len() != 5 {
        return None;
    }
    Some((stem, no.parse().ok()?, total.parse().ok()?))
}

// ------------------------------------------------------------------ writer for tests and fixtures

/// Minimal GGUF v3 writer, used by tests and by tools that build tiny synthetic models.
/// Not meant for big files.
pub struct Builder {
    kv: Vec<(String, Value)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
    alignment: u64,
}

impl Default for Builder {
    fn default() -> Self {
        Builder { kv: vec![], tensors: vec![], alignment: 32 }
    }
}

impl Builder {
    pub fn new() -> Builder {
        Builder::default()
    }
    pub fn kv(mut self, key: &str, v: Value) -> Self {
        self.kv.push((key.to_string(), v));
        self
    }
    pub fn tensor(mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) -> Self {
        self.tensors.push((name.to_string(), dims.to_vec(), ty, data));
        self
    }
    pub fn build(&self) -> Vec<u8> {
        fn s(out: &mut Vec<u8>, x: &str) {
            out.extend((x.len() as u64).to_le_bytes());
            out.extend(x.as_bytes());
        }
        fn scalar(out: &mut Vec<u8>, v: &Value) {
            match v {
                Value::U8(x) => out.push(*x),
                Value::I8(x) => out.push(*x as u8),
                Value::U16(x) => out.extend(x.to_le_bytes()),
                Value::I16(x) => out.extend(x.to_le_bytes()),
                Value::U32(x) => out.extend(x.to_le_bytes()),
                Value::I32(x) => out.extend(x.to_le_bytes()),
                Value::U64(x) => out.extend(x.to_le_bytes()),
                Value::I64(x) => out.extend(x.to_le_bytes()),
                Value::F32(x) => out.extend(x.to_le_bytes()),
                Value::F64(x) => out.extend(x.to_le_bytes()),
                Value::Bool(x) => out.push(*x as u8),
                Value::Str(x) => s(out, x),
                Value::Array(_) => unreachable!(),
            }
        }
        fn tid(v: &Value) -> u32 {
            match v {
                Value::U8(_) => 0,
                Value::I8(_) => 1,
                Value::U16(_) => 2,
                Value::I16(_) => 3,
                Value::U32(_) => 4,
                Value::I32(_) => 5,
                Value::F32(_) => 6,
                Value::Bool(_) => 7,
                Value::Str(_) => 8,
                Value::Array(_) => 9,
                Value::U64(_) => 10,
                Value::I64(_) => 11,
                Value::F64(_) => 12,
            }
        }
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            s(&mut out, k);
            out.extend(tid(v).to_le_bytes());
            match v {
                Value::Array(a) => {
                    let (et, n, body): (u32, usize, Vec<u8>) = match a {
                        Array::U32(x) => (4, x.len(), x.iter().flat_map(|v| v.to_le_bytes()).collect()),
                        Array::I32(x) => (5, x.len(), x.iter().flat_map(|v| v.to_le_bytes()).collect()),
                        Array::U64(x) => (10, x.len(), x.iter().flat_map(|v| v.to_le_bytes()).collect()),
                        Array::F32(x) => (6, x.len(), x.iter().flat_map(|v| v.to_le_bytes()).collect()),
                        Array::Str(x) => {
                            let mut b = vec![];
                            for t in x {
                                s(&mut b, t);
                            }
                            (8, x.len(), b)
                        }
                        _ => panic!("Builder supports u32/i32/u64/f32/string arrays only"),
                    };
                    out.extend(et.to_le_bytes());
                    out.extend((n as u64).to_le_bytes());
                    out.extend(body);
                }
                other => scalar(&mut out, other),
            }
        }
        let mut off = 0u64;
        let mut offs = vec![];
        for (_, _, _, data) in &self.tensors {
            offs.push(off);
            off += (data.len() as u64).div_ceil(self.alignment) * self.alignment;
        }
        for ((name, dims, ty, _), o) in self.tensors.iter().zip(&offs) {
            s(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(ty.to_u32().to_le_bytes());
            out.extend(o.to_le_bytes());
        }
        while out.len() as u64 % self.alignment != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &self.tensors {
            out.extend(data);
            while out.len() as u64 % self.alignment != 0 {
                out.push(0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Vec<u8> {
        let mut q8 = vec![];
        for blk in 0..2 {
            q8.extend(crate::quant::f32_to_f16(0.5).to_le_bytes());
            q8.extend((0..32).map(|i| (i + blk) as u8));
        }
        Builder::new()
            .kv("general.architecture", Value::Str("tiny".into()))
            .kv("tiny.block_count", Value::U32(2))
            .kv("tiny.rope", Value::F32(10000.0))
            .kv("tiny.flags", Value::Bool(true))
            .kv("tiny.list", Value::Array(Array::U32(vec![1, 2, 3])))
            .kv("tiny.names", Value::Array(Array::Str(vec!["a".into(), "bb".into()])))
            .tensor("blk.1.w", &[32, 2], GgmlType::Q8_0, q8)
            .tensor("norm.weight", &[4], GgmlType::F32, [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect())
            .build()
    }

    #[test]
    fn parses_builder_output() {
        let bytes = tiny();
        let h = Header::parse(&bytes).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(h.metadata.str("general.architecture").unwrap(), "tiny");
        assert_eq!(h.metadata.u32("tiny.block_count").unwrap(), 2);
        assert_eq!(h.metadata.f32("tiny.rope").unwrap(), 10000.0);
        assert!(h.metadata.bool("tiny.flags").unwrap());
        assert_eq!(h.metadata.u32_array("tiny.list").unwrap(), vec![1, 2, 3]);
        assert_eq!(h.metadata.str_array("tiny.names").unwrap(), ["a", "bb"]);
        assert_eq!(h.tensors.len(), 2);
        let t = h.tensor("blk.1.w").unwrap();
        assert_eq!(t.dims, vec![32, 2]);
        assert_eq!(t.n_bytes(), 68);
        assert_eq!(t.layer_and_role(), (Some(1), "w"));
        assert_eq!(h.data_offset % 32, 0);
        assert!(matches!(h.metadata.u32("nope"), Err(Error::MissingKey(_))));
        assert!(matches!(h.metadata.u32("general.architecture"), Err(Error::WrongKeyType { .. })));
    }

    #[test]
    fn truncated_header_is_an_error_with_a_size_hint() {
        let bytes = tiny();
        let h = Header::parse(&bytes).unwrap();
        for cut in [0usize, 3, 10, 30, 100, h.data_offset as usize - 40] {
            match Header::parse(&bytes[..cut]) {
                Err(Error::Truncated { .. }) | Err(Error::BadMagic(_)) => {}
                other => panic!("cut {cut}: {other:?}"),
            }
        }
        // header-only slice (no tensor data at all) still parses
        assert!(Header::parse(&bytes[..h.data_offset as usize]).is_ok());
    }

    #[test]
    fn rejects_garbage_and_huge_counts() {
        assert!(matches!(Header::parse(b"NOPE...."), Err(Error::BadMagic(_))));
        let mut b = b"GGUF".to_vec();
        b.extend(9u32.to_le_bytes());
        b.extend([0u8; 16]);
        assert!(matches!(Header::parse(&b), Err(Error::UnsupportedVersion(9))));
        // claims 2^60 metadata entries
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((1u64 << 60).to_le_bytes());
        assert!(Header::parse(&b).is_err());
        // an array that claims 2^40 elements must not allocate
        let mut b = Builder::new().kv("x", Value::Array(Array::U32(vec![1]))).build();
        let pos = b.windows(8).position(|w| w == 1u64.to_le_bytes()).unwrap();
        b[pos..pos + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert!(Header::parse(&b).is_err());
    }

    #[test]
    fn mmap_file_zero_copy_access() {
        let dir = std::env::temp_dir().join(format!("pym_gguf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        std::fs::write(&p, tiny()).unwrap();
        let f = GgufFile::open(&p).unwrap();
        let t = f.tensor("blk.1.w").unwrap().clone();
        let d = f.tensor_data(&t).unwrap();
        assert_eq!(d.len(), 68);
        let w = crate::quant::dequantize_vec(GgmlType::Q8_0, d, 64).unwrap();
        assert_eq!(w[1], 0.5);
        assert_eq!(w[32], 0.5 * 1.0);
        // second row via rows_data
        assert_eq!(f.rows_data(&t, 1, 1).unwrap(), &d[34..68]);
        assert!(f.rows_data(&t, 1, 2).is_err());
        let n = f.tensor("norm.weight").unwrap().clone();
        assert_eq!(f.tensor_data(&n).unwrap().len(), 16);
        f.advise(&t, Advice::WillNeed);
        // chopping the file makes strict open fail but lenient open work
        let cut = dir.join("cut.gguf");
        std::fs::write(&cut, &tiny()[..tiny().len() - 40]).unwrap();
        assert!(GgufFile::open(&cut).is_err());
        let lenient = GgufFile::open_with(&cut, OpenOptions { allow_truncated: true }).unwrap();
        assert!(lenient.tensor_data(lenient.tensor("norm.weight").unwrap()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expert_slices() {
        let mut data = vec![];
        for e in 0..3u8 {
            data.extend(std::iter::repeat(e).take(34 * 2)); // 2 rows of one Q8_0 block, 3 experts
        }
        let bytes = Builder::new().tensor("blk.0.ffn_gate_exps.weight", &[32, 2, 3], GgmlType::Q8_0, data).build();
        let dir = std::env::temp_dir().join(format!("pym_gguf_exp_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("e.gguf");
        std::fs::write(&p, bytes).unwrap();
        let f = GgufFile::open(&p).unwrap();
        let t = f.tensor("blk.0.ffn_gate_exps.weight").unwrap().clone();
        assert_eq!(t.expert_bytes(), Some(68));
        assert!(f.expert_data(&t, 2).unwrap().iter().all(|&b| b == 2));
        assert!(f.expert_data(&t, 3).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn open_shards_finds_siblings_and_reports_missing_ones() {
        let dir = std::env::temp_dir().join(format!("pym_gguf_shards_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mk = |no: u32, name: &str| {
            Builder::new()
                .kv("split.no", Value::U32(no))
                .kv("split.count", Value::U32(4))
                .kv("general.architecture", Value::Str("x".into()))
                .tensor(name, &[4], GgmlType::F32, vec![0u8; 16])
                .build()
        };
        std::fs::write(dir.join("m-00001-of-00004.gguf"), mk(0, "a")).unwrap();
        std::fs::write(dir.join("m-00002-of-00004.gguf"), mk(1, "b")).unwrap();
        std::fs::write(dir.join("m-00004-of-00004.gguf"), mk(3, "d")).unwrap();
        let set = GgufSet::open_shards(dir.join("m-00001-of-00004.gguf"), OpenOptions::default()).unwrap();
        assert_eq!(set.files.len(), 3);
        assert_eq!(set.missing_shards, vec![3]);
        assert!(set.tensor("d").is_some() && set.tensor("c").is_none());
        let r = set.tensor_ref("b").unwrap();
        assert_eq!(set.data(r).unwrap().len(), 16);
        // the same tensor in two files is refused
        std::fs::write(dir.join("dup.gguf"), mk(0, "a")).unwrap();
        assert!(GgufSet::open_paths(&[dir.join("m-00001-of-00004.gguf"), dir.join("dup.gguf")], OpenOptions::default()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shard_name_parsing() {
        assert_eq!(parse_shard_name("a-b-00004-of-00008.gguf"), Some(("a-b", 4, 8)));
        assert_eq!(parse_shard_name("model.gguf"), None);
    }

    #[test]
    fn layer_names() {
        assert_eq!(split_layer_name("blk.39.ffn_down_exps.weight"), (Some(39), "ffn_down_exps.weight"));
        assert_eq!(split_layer_name("token_embd.weight"), (None, "token_embd.weight"));
        assert_eq!(split_layer_name("blk.x.y"), (None, "blk.x.y"));
    }
}
