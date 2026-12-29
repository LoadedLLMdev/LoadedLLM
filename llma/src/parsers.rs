use crate::format::TensorDtype;
use serde_json::Value;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSpan {
    pub offset: u64,
    pub len: u64,
    pub dtype: TensorDtype,
    pub tensor_name: Option<String>,
}

pub fn detect_format(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("safetensors") => "SafeTensors",
        Some("gguf") => "GGUF",
        Some("onnx") => "ONNX",
        Some("json") => "JSON",
        _ => "Binary",
    }
}

/// Partition `[0, file_len)` into contiguous, non-overlapping spans with exact dtype metadata.
/// If a header is malformed or unrecognized, gracefully falls back to a single `Raw` span so
/// lossless archiving never fails on unusual files.
pub fn plan_file_spans(file: &mut File, format: &str) -> io::Result<Vec<FileSpan>> {
    let file_len = file.metadata()?.len();
    if file_len == 0 {
        return Ok(Vec::new());
    }
    file.seek(SeekFrom::Start(0))?;
    let parsed = match format {
        "SafeTensors" => parse_safetensors_spans(file, file_len).ok(),
        "GGUF" => parse_gguf_spans(file, file_len).ok(),
        _ => None,
    };
    let spans = match parsed {
        Some(s) if validate_partition(&s, file_len) => s,
        _ => vec![FileSpan {
            offset: 0,
            len: file_len,
            dtype: TensorDtype::Raw,
            tensor_name: None,
        }],
    };
    Ok(spans)
}

fn validate_partition(spans: &[FileSpan], file_len: u64) -> bool {
    let mut cursor = 0u64;
    for s in spans {
        if s.offset != cursor || s.len == 0 {
            return false;
        }
        let Some(end) = s.offset.checked_add(s.len) else {
            return false;
        };
        if end > file_len {
            return false;
        }
        cursor = end;
    }
    cursor == file_len
}

fn build_spans_from_tensors(
    file_len: u64,
    data_start: u64,
    mut tensors: Vec<(u64, u64, TensorDtype, String)>,
) -> io::Result<Vec<FileSpan>> {
    tensors.sort_by_key(|t| (t.0, t.1));
    let mut spans = Vec::with_capacity(tensors.len() * 2 + 2);
    let mut cursor = 0u64;

    if data_start > file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "data_start past EOF",
        ));
    }
    if data_start > 0 {
        spans.push(FileSpan {
            offset: 0,
            len: data_start,
            dtype: TensorDtype::Raw,
            tensor_name: None,
        });
        cursor = data_start;
    }

    for (start, end, dtype, name) in tensors {
        if start == end {
            continue;
        }
        if start < cursor || end < start || end > file_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Overlapping or out-of-range tensor span",
            ));
        }
        if start > cursor {
            spans.push(FileSpan {
                offset: cursor,
                len: start - cursor,
                dtype: TensorDtype::Raw,
                tensor_name: None,
            });
        }
        spans.push(FileSpan {
            offset: start,
            len: end - start,
            dtype,
            tensor_name: Some(name),
        });
        cursor = end;
    }

    if cursor < file_len {
        spans.push(FileSpan {
            offset: cursor,
            len: file_len - cursor,
            dtype: TensorDtype::Raw,
            tensor_name: None,
        });
    }

    Ok(spans)
}

fn parse_safetensors_spans(file: &mut File, file_len: u64) -> io::Result<Vec<FileSpan>> {
    if file_len < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Truncated SafeTensors header",
        ));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SafeTensors header length out of bounds",
        ));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Header past EOF"))?;

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let root: Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let obj = root
        .as_object()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Non-object header"))?;

    let data_len = file_len - data_start;
    let mut tensors = Vec::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = val["dtype"].as_str().unwrap_or("");
        let offsets = val["data_offsets"]
            .as_array()
            .filter(|a| a.len() == 2)
            .and_then(|a| a[0].as_u64().zip(a[1].as_u64()))
            .filter(|&(s, e)| s <= e && e <= data_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid data_offsets"))?;
        let mut dtype = TensorDtype::from_safetensors(dtype_str);
        // Heuristic for MXFP4 packed tensors stored as U8 in SafeTensors
        if dtype == TensorDtype::U8
            && (name.ends_with("_blocks") || name.contains("mxfp4"))
            && (offsets.1 - offsets.0) % 17 == 0
        {
            dtype = TensorDtype::MXFP4;
        }
        tensors.push((
            data_start + offsets.0,
            data_start + offsets.1,
            dtype,
            name.clone(),
        ));
    }

    build_spans_from_tensors(file_len, data_start, tensors)
}

// ---- GGUF v2 / v3 streaming header parser ----

struct GgufReader<R: Read + Seek> {
    reader: BufReader<R>,
    pos: u64,
    limit: u64,
    big: bool,
}

impl<R: Read + Seek> GgufReader<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self {
            reader: BufReader::with_capacity(64 * 1024, inner),
            pos: 0,
            limit,
            big: false,
        }
    }

    fn advance(&mut self, n: u64) -> io::Result<()> {
        self.pos = self
            .pos
            .checked_add(n)
            .filter(|&p| p <= self.limit)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "GGUF header truncated"))?;
        Ok(())
    }

    fn read_fixed<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        self.advance(N as u64)?;
        let mut buf = [0u8; N];
        self.reader.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_u64_n<const N: usize>(&mut self) -> io::Result<u64> {
        let mut raw = self.read_fixed::<N>()?;
        if self.big {
            raw.reverse();
        }
        let mut out = [0u8; 8];
        out[..N].copy_from_slice(&raw);
        Ok(u64::from_le_bytes(out))
    }

    fn skip(&mut self, n: u64) -> io::Result<()> {
        self.advance(n)?;
        let delta = i64::try_from(n)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Skip overflow"))?;
        self.reader.seek_relative(delta)
    }

    fn read_string(&mut self, max_len: u64) -> io::Result<String> {
        let len = self.read_u64_n::<8>()?;
        if len > max_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF string exceeds limit",
            ));
        }
        self.advance(len)?;
        let mut buf = vec![0u8; len as usize];
        self.reader.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn skip_gguf_value(&mut self, kind: u32, want_u64: bool) -> io::Result<Option<u64>> {
        match kind {
            0 => {
                let v = self.read_u64_n::<1>()?;
                Ok(want_u64.then_some(v))
            }
            1 | 7 => {
                self.skip(1)?;
                Ok(None)
            }
            2 => {
                let v = self.read_u64_n::<2>()?;
                Ok(want_u64.then_some(v))
            }
            3 => {
                self.skip(2)?;
                Ok(None)
            }
            4 => {
                let v = self.read_u64_n::<4>()?;
                Ok(want_u64.then_some(v))
            }
            5 | 6 => {
                self.skip(4)?;
                Ok(None)
            }
            8 => {
                let len = self.read_u64_n::<8>()?;
                self.skip(len)?;
                Ok(None)
            }
            9 => {
                let elem_type = self.read_u64_n::<4>()? as u32;
                let count = self.read_u64_n::<8>()?;
                if count > 8_000_000 || elem_type == 9 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Unsupported GGUF array",
                    ));
                }
                let scalar_width = match elem_type {
                    0 | 1 | 7 => Some(1u64),
                    2 | 3 => Some(2),
                    4 | 5 | 6 => Some(4),
                    10 | 11 | 12 => Some(8),
                    _ => None,
                };
                if let Some(w) = scalar_width {
                    let total = w
                        .checked_mul(count)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Overflow"))?;
                    self.skip(total)?;
                } else if elem_type == 8 {
                    for _ in 0..count {
                        let len = self.read_u64_n::<8>()?;
                        self.skip(len)?;
                    }
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Unknown GGUF array element type",
                    ));
                }
                Ok(None)
            }
            10 => {
                let v = self.read_u64_n::<8>()?;
                Ok(want_u64.then_some(v))
            }
            11 | 12 => {
                self.skip(8)?;
                Ok(None)
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown GGUF value type {kind}"),
            )),
        }
    }
}

/// Official ggml `(block_elements, block_bytes)` table for byte-size verification.
fn ggml_type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        0 => Some((1, 4)),     // F32
        1 => Some((1, 2)),     // F16
        2 => Some((32, 18)),   // Q4_0
        3 => Some((32, 20)),   // Q4_1
        6 => Some((32, 22)),   // Q5_0
        7 => Some((32, 24)),   // Q5_1
        8 => Some((32, 34)),   // Q8_0
        9 => Some((32, 36)),   // Q8_1
        10 => Some((256, 84)), // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)), // IQ2_XXS
        17 => Some((256, 74)), // IQ2_XS
        18 => Some((256, 98)), // IQ3_XXS
        19 => Some((256, 50)), // IQ1_S
        20 => Some((32, 18)),  // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)), // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),    // I8
        25 => Some((1, 2)),    // I16
        26 => Some((1, 4)),    // I32
        27 => Some((1, 8)),    // I64
        28 => Some((1, 8)),    // F64
        29 => Some((256, 56)), // IQ1_M
        30 => Some((1, 2)),    // BF16
        34 => Some((256, 54)), // TQ1_0
        35 => Some((256, 66)), // TQ2_0
        39 => Some((32, 17)),  // MXFP4
        _ => None,
    }
}

fn align_up(pos: u64, align: u64) -> io::Result<u64> {
    if align <= 1 {
        return Ok(pos);
    }
    let rem = pos % align;
    if rem == 0 {
        Ok(pos)
    } else {
        pos.checked_add(align - rem)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Alignment overflow"))
    }
}

/// Validate generated output without the lossless archiver's raw fallback.
pub fn validate_quantized_gguf(file: &mut File) -> io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    let len = file.metadata()?.len();
    parse_gguf(file, len, true).map(|_| ())
}

fn parse_gguf_spans(file: &mut File, file_len: u64) -> io::Result<Vec<FileSpan>> {
    parse_gguf(file, file_len, false)
}

fn parse_gguf(file: &mut File, file_len: u64, strict: bool) -> io::Result<Vec<FileSpan>> {
    let limit = file_len.min(MAX_HEADER_BYTES);
    let mut r = GgufReader::new(file, limit);
    let magic = r.read_fixed::<4>()?;
    if &magic != b"GGUF" && &magic != b"FUGG" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Not GGUF"));
    }
    let raw_version = r.read_u64_n::<4>()? as u32;
    r.big = matches!(raw_version.swap_bytes(), 2 | 3);
    let version = if r.big {
        raw_version.swap_bytes()
    } else {
        raw_version
    };
    if !matches!(version, 2 | 3) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unsupported GGUF version",
        ));
    }
    let tensor_count = r.read_u64_n::<8>()?;
    let kv_count = r.read_u64_n::<8>()?;
    if tensor_count > 250_000 || kv_count > 100_000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF header record count exceeds limit",
        ));
    }

    let mut alignment: u64 = 32;
    for _ in 0..kv_count {
        let key = r.read_string(16 * 1024)?;
        let kind = r.read_u64_n::<4>()? as u32;
        let is_align = key == "general.alignment";
        if let Some(val) = r.skip_gguf_value(kind, is_align)? {
            if val > 0 && val <= 65536 {
                alignment = val;
            }
        }
    }

    struct RawTensor {
        name: String,
        elements: u64,
        ggml_type: u32,
        rel_offset: u64,
    }
    let mut raw_tensors = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let name = r.read_string(16 * 1024)?;
        let n_dims = r.read_u64_n::<4>()?;
        if n_dims > 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GGUF dims",
            ));
        }
        let mut elements: u64 = 1;
        for _ in 0..n_dims {
            let d = r.read_u64_n::<8>()?;
            elements = elements
                .checked_mul(d)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Dim overflow"))?;
        }
        let ggml_type = r.read_u64_n::<4>()? as u32;
        let rel_offset = r.read_u64_n::<8>()?;
        raw_tensors.push(RawTensor {
            name,
            elements,
            ggml_type,
            rel_offset,
        });
    }

    let header_end = r.pos;
    if strict && raw_tensors.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "No GGUF tensors"));
    }
    if raw_tensors.is_empty() {
        return Ok(vec![FileSpan {
            offset: 0,
            len: file_len,
            dtype: TensorDtype::Raw,
            tensor_name: None,
        }]);
    }
    let data_start = align_up(header_end, alignment)?.min(file_len);
    raw_tensors.sort_by_key(|t| t.rel_offset);

    let mut tensors = Vec::with_capacity(raw_tensors.len());
    for i in 0..raw_tensors.len() {
        let t = &raw_tensors[i];
        let start = data_start
            .checked_add(t.rel_offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Offset overflow"))?;
        let next_start = if i + 1 < raw_tensors.len() {
            data_start
                .checked_add(raw_tensors[i + 1].rel_offset)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Offset overflow"))?
        } else {
            file_len
        };
        if start > file_len || next_start > file_len || next_start < start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF tensor offset out of bounds",
            ));
        }
        let max_avail = next_start - start;
        if strict && (max_avail == 0 || t.elements == 0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty GGUF tensor"));
        }
        let byte_len = if let Some((blk_elems, blk_bytes)) = ggml_type_layout(t.ggml_type) {
            if t.elements % blk_elems == 0 {
                let exact = (t.elements / blk_elems)
                    .checked_mul(blk_bytes)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Size overflow"))?;
                if strict && exact > max_avail {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated GGUF tensor"));
                }
                if exact <= max_avail {
                    exact
                } else {
                    max_avail
                }
            } else {
                max_avail
            }
        } else {
            max_avail
        };
        let dtype = if ggml_type_layout(t.ggml_type).is_some()
            && byte_len % (TensorDtype::from_ggml_type(t.ggml_type).block_bytes() as u64) == 0
        {
            TensorDtype::from_ggml_type(t.ggml_type)
        } else {
            TensorDtype::Raw
        };
        tensors.push((start, start + byte_len, dtype, t.name.clone()));
    }

    build_spans_from_tensors(file_len, data_start, tensors)
}

/// Parse only the GGUF v2/v3 header from an in-memory byte slice (e.g. a 2 MiB HTTP Range response)
/// and return `(tensor_name, ggml_type)` for every tensor declared in that header.
pub fn parse_gguf_header_tensors(bytes: &[u8]) -> io::Result<Vec<(String, u32)>> {
    let limit = (bytes.len() as u64).min(MAX_HEADER_BYTES);
    let mut r = GgufReader::new(io::Cursor::new(bytes), limit);
    let magic = r.read_fixed::<4>()?;
    if &magic != b"GGUF" && &magic != b"FUGG" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a GGUF header"));
    }
    let raw_version = r.read_u64_n::<4>()? as u32;
    r.big = matches!(raw_version.swap_bytes(), 2 | 3);
    let version = if r.big {
        raw_version.swap_bytes()
    } else {
        raw_version
    };
    if !matches!(version, 2 | 3) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unsupported GGUF version",
        ));
    }
    let tensor_count = r.read_u64_n::<8>()?;
    let kv_count = r.read_u64_n::<8>()?;
    if tensor_count > 250_000 || kv_count > 100_000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF header record count exceeds limit",
        ));
    }
    for _ in 0..kv_count {
        let _key = r.read_string(16 * 1024)?;
        let kind = r.read_u64_n::<4>()? as u32;
        r.skip_gguf_value(kind, false)?;
    }
    let mut out = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let name = r.read_string(16 * 1024)?;
        let n_dims = r.read_u64_n::<4>()?;
        if n_dims > 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GGUF dims",
            ));
        }
        for _ in 0..n_dims {
            let _ = r.read_u64_n::<8>()?;
        }
        let ggml_type = r.read_u64_n::<4>()? as u32;
        let _rel_offset = r.read_u64_n::<8>()?;
        out.push((name, ggml_type));
    }
    Ok(out)
}
