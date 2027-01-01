use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Component, Path};

pub const FORMAT_VERSION: u32 = 1;
pub const DEFAULT_CHUNK_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (cuts NTFS file/flush overhead in half)
pub const MAX_CHUNK_BYTES: usize = 64 * 1024 * 1024; // 64 MiB hard cap
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_SEGMENTS_PER_FILE: usize = 500_000;
pub const MAX_TOTAL_SEGMENTS: usize = 1_000_000;
pub const MAX_DELTA_DEPTH: u8 = 1;
pub const INLINE_THRESHOLD: usize = 4096;

pub const CHUNK_MAGIC: [u8; 4] = *b"LLMC";
pub const CHUNK_HEADER_LEN: usize = 80; // 4 + 1 + 1 + 2 + 4 + 4 + 32 + 32
pub const EXPORT_MAGIC: [u8; 8] = *b"LLMAv001";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CodecId {
    RawStore = 0,
    Zstd = 1,
    Bf16Plane = 2,
    Fp16Plane = 3,
    Fp32Plane = 4,
    Fp8Plane = 5,
    MxfpBlock = 6,
    Bf16OrderedDelta = 10,
    Bf16XorDelta = 11,
    Fp16OrderedDelta = 12,
    Fp32OrderedDelta = 13,
    Fp8XorDelta = 14,
    GgufQ4KDelta = 20,
    GgufQ5KDelta = 21,
    GgufQ6KDelta = 22,
    GgufQ8_0Delta = 23,
    GgufQ4_0Delta = 24,
    GenericXorDelta = 25,
}

impl CodecId {
    pub fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(Self::RawStore),
            1 => Ok(Self::Zstd),
            2 => Ok(Self::Bf16Plane),
            3 => Ok(Self::Fp16Plane),
            4 => Ok(Self::Fp32Plane),
            5 => Ok(Self::Fp8Plane),
            6 => Ok(Self::MxfpBlock),
            10 => Ok(Self::Bf16OrderedDelta),
            11 => Ok(Self::Bf16XorDelta),
            12 => Ok(Self::Fp16OrderedDelta),
            13 => Ok(Self::Fp32OrderedDelta),
            14 => Ok(Self::Fp8XorDelta),
            20 => Ok(Self::GgufQ4KDelta),
            21 => Ok(Self::GgufQ5KDelta),
            22 => Ok(Self::GgufQ6KDelta),
            23 => Ok(Self::GgufQ8_0Delta),
            24 => Ok(Self::GgufQ4_0Delta),
            25 => Ok(Self::GenericXorDelta),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported LLMA codec id: {v}"),
            )),
        }
    }

    pub fn is_delta(self) -> bool {
        (self as u8) >= 10
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RawStore => "RawStore",
            Self::Zstd => "Zstd",
            Self::Bf16Plane => "BF16-Plane",
            Self::Fp16Plane => "FP16-Plane",
            Self::Fp32Plane => "FP32-Plane",
            Self::Fp8Plane => "FP8-Plane",
            Self::MxfpBlock => "MXFP4-Block",
            Self::Bf16OrderedDelta => "BF16-OrderedDelta",
            Self::Bf16XorDelta => "BF16-XorDelta",
            Self::Fp16OrderedDelta => "FP16-OrderedDelta",
            Self::Fp32OrderedDelta => "FP32-OrderedDelta",
            Self::Fp8XorDelta => "FP8-XorDelta",
            Self::GgufQ4KDelta => "GGUF-Q4K-Delta",
            Self::GgufQ5KDelta => "GGUF-Q5K-Delta",
            Self::GgufQ6KDelta => "GGUF-Q6K-Delta",
            Self::GgufQ8_0Delta => "GGUF-Q8_0-Delta",
            Self::GgufQ4_0Delta => "GGUF-Q4_0-Delta",
            Self::GenericXorDelta => "XOR-Delta",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorDtype {
    BF16,
    F16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
    I8,
    U8,
    I16,
    I32,
    I64,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    MXFP4,
    Raw,
}

impl TensorDtype {
    pub fn from_safetensors(s: &str) -> Self {
        match s.to_ascii_uppercase().as_str() {
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "F8_E4M3" | "FP8_E4M3" | "F8_E4M3FN" => Self::F8E4M3,
            "F8_E5M2" | "FP8_E5M2" => Self::F8E5M2,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "I16" => Self::I16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            _ => Self::Raw,
        }
    }

    pub fn from_ggml_type(t: u32) -> Self {
        match t {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            30 => Self::BF16,
            39 => Self::MXFP4,
            _ => Self::Raw,
        }
    }

    /// Block alignment in bytes so chunk boundaries never split an element or quant super-block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::BF16 | Self::F16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::MXFP4 => 17, // 1B ue8m0 scale + 16B (32 x 4-bit)
            _ => 1,
        }
    }

    pub fn chunk_size(self, target: usize) -> usize {
        let blk = self.block_bytes();
        let target = target.clamp(blk, MAX_CHUNK_BYTES);
        (target / blk) * blk
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CompressionMode {
    Fast,
    #[default]
    Balanced,
    Max,
}

impl CompressionMode {
    pub fn zstd_level(self) -> i32 {
        match self {
            Self::Fast => 1,
            Self::Balanced => 3,
            Self::Max => 9,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelManifest {
    pub format_version: u32,
    pub model_id: String,
    pub title: String,
    pub created_utc: u64,
    pub source_root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    pub mode: CompressionMode,
    pub original_bytes: u64,
    pub stored_bytes_at_archive: u64,
    pub deduped_bytes: u64,
    pub delta_chunks: u64,
    pub total_chunks: u64,
    pub base_models: Vec<String>,
    pub verified_sha256: bool,
    pub files: Vec<ArchivedFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchivedFile {
    pub rel_path: String,
    pub original_path: String,
    pub format: String,
    pub byte_len: u64,
    pub sha256: String,
    pub segments: Vec<SegmentRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum SegmentRef {
    Inline {
        /// Hex-encoded small segment (headers / alignment padding <= 4 KiB).
        hex_bytes: String,
    },
    Chunk {
        /// BLAKE3 hex digest of the uncompressed segment bytes.
        blob_id: String,
        uncompressed_len: u32,
        stored_len: u64,
        codec: CodecId,
        dtype: TensorDtype,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tensor_name: Option<String>,
        #[serde(default)]
        chunk_index: u32,
        /// Present only for depth-1 delta blobs.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_blob_id: Option<String>,
    },
}

/// Binary header for an on-disk `.llmc` blob file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkHeader {
    pub codec: CodecId,
    pub has_base: bool,
    pub uncompressed_len: u32,
    pub payload_len: u32,
    pub raw_blake3: [u8; 32],
    pub base_blake3: [u8; 32],
}

impl ChunkHeader {
    pub fn encode(&self) -> [u8; CHUNK_HEADER_LEN] {
        let mut out = [0u8; CHUNK_HEADER_LEN];
        out[0..4].copy_from_slice(&CHUNK_MAGIC);
        out[4] = FORMAT_VERSION as u8;
        out[5] = self.codec as u8;
        let flags: u16 = if self.has_base { 1 } else { 0 };
        out[6..8].copy_from_slice(&flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.uncompressed_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out[16..48].copy_from_slice(&self.raw_blake3);
        out[48..80].copy_from_slice(&self.base_blake3);
        out
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < CHUNK_HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Truncated LLMA chunk header",
            ));
        }
        if buf[0..4] != CHUNK_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid LLMA chunk magic",
            ));
        }
        let version = buf[4] as u32;
        if version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported LLMA chunk version: {version}"),
            ));
        }
        let codec = CodecId::from_u8(buf[5])?;
        let flags = u16::from_le_bytes([buf[6], buf[7]]);
        let has_base = (flags & 1) != 0;
        if has_base != codec.is_delta() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "LLMA chunk delta flag mismatch",
            ));
        }
        let uncompressed_len = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let payload_len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if (uncompressed_len as usize) > MAX_CHUNK_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Chunk uncompressed size {uncompressed_len} exceeds safety limit"),
            ));
        }
        if (payload_len as usize) > MAX_CHUNK_BYTES + 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Chunk payload size {payload_len} exceeds safety limit"),
            ));
        }
        let mut raw_blake3 = [0u8; 32];
        let mut base_blake3 = [0u8; 32];
        raw_blake3.copy_from_slice(&buf[16..48]);
        base_blake3.copy_from_slice(&buf[48..80]);
        Ok(Self {
            codec,
            has_base,
            uncompressed_len,
            payload_len,
            raw_blake3,
            base_blake3,
        })
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn hex_decode(hex: &str) -> io::Result<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Odd-length hex string",
        ));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    let nibble = |c: u8| -> io::Result<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid hex character",
            )),
        }
    };
    for pair in bytes.chunks_exact(2) {
        out.push((nibble(pair[0])? << 4) | nibble(pair[1])?);
    }
    Ok(out)
}

pub fn hex_to_hash32(hex: &str) -> io::Result<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Expected 64-character lowercase hex hash",
        ));
    }
    let v = hex_decode(hex)?;
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&v);
    Ok(arr)
}

/// Strictly validate a single path component for cross-platform & Windows safety.
pub fn validate_path_component(s: &str) -> io::Result<()> {
    let base = s
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    let reserved = matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ["COM", "LPT"].iter().any(|prefix| {
        base.strip_prefix(prefix).is_some_and(|suffix| {
            (suffix.len() == 1 && suffix.bytes().all(|b| b.is_ascii_digit()))
                || matches!(suffix, "¹" | "²" | "³")
        })
    });
    if s.is_empty()
        || s == "."
        || s == ".."
        || s.encode_utf16().count() > 255
        || s.starts_with(' ')
        || s.ends_with([' ', '.'])
        || s.chars()
            .any(|c| c.is_control() || r#"<>:"/\|?*"#.contains(c))
        || reserved
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Unsafe relative path component: {s:?}"),
        ));
    }
    Ok(())
}

/// Normalize and strictly validate a manifest relative path (always forward-slash separated).
pub fn sanitize_rel_path(rel: &str) -> io::Result<String> {
    if rel.is_empty() || rel.len() > 2048 || rel.starts_with('/') || rel.starts_with('\\') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid relative path: {rel:?}"),
        ));
    }
    let normalized = rel.replace('\\', "/");
    let mut parts = Vec::new();
    for raw_part in normalized.split('/') {
        validate_path_component(raw_part)?;
        parts.push(raw_part);
    }
    if parts.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Empty relative path",
        ));
    }
    // Double-check via std::path::Path
    let joined = parts.join("/");
    for comp in Path::new(&joined).components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Non-normal path component in {joined:?}"),
            ));
        }
    }
    Ok(joined)
}

/// Validate all manifest invariants before allocating or trusting any entries.
pub fn validate_manifest(m: &ModelManifest) -> io::Result<()> {
    if m.format_version != FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported manifest format version: {}", m.format_version),
        ));
    }
    validate_path_component(&m.model_id)?;
    if m.files.is_empty() || m.files.len() > 50_000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Manifest file count out of bounds",
        ));
    }
    let mut total_bytes: u64 = 0;
    let mut total_segments: usize = 0;
    let mut seen_paths: std::collections::HashSet<String> =
        std::collections::HashSet::with_capacity(m.files.len());
    let mut seen_dirs: std::collections::HashSet<String> = std::collections::HashSet::new();
    for f in &m.files {
        let clean_rel = sanitize_rel_path(&f.rel_path)?;
        let norm_lower = clean_rel.to_ascii_lowercase();
        if !seen_paths.insert(norm_lower.clone()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Duplicate file path in manifest: {}", f.rel_path),
            ));
        }
        let mut prefix = String::new();
        let parts: Vec<&str> = norm_lower.split('/').collect();
        for dir_part in &parts[..parts.len().saturating_sub(1)] {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(dir_part);
            seen_dirs.insert(prefix.clone());
        }
        if f.segments.len() > MAX_SEGMENTS_PER_FILE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Manifest segment count exceeds limit",
            ));
        }
        total_segments = total_segments
            .checked_add(f.segments.len())
            .filter(|&n| n <= MAX_TOTAL_SEGMENTS)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Manifest total segment count exceeds limit",
                )
            })?;
        let _ = hex_to_hash32(&f.sha256)?;
        let mut file_sum: u64 = 0;
        for seg in &f.segments {
            match seg {
                SegmentRef::Inline { hex_bytes } => {
                    if hex_bytes.len() > INLINE_THRESHOLD * 2 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Inline segment exceeds threshold",
                        ));
                    }
                    let len = (hex_bytes.len() / 2) as u64;
                    file_sum = file_sum.checked_add(len).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "Segment length overflow")
                    })?;
                }
                SegmentRef::Chunk {
                    blob_id,
                    uncompressed_len,
                    codec,
                    base_blob_id,
                    ..
                } => {
                    let _ = hex_to_hash32(blob_id)?;
                    if (*uncompressed_len as usize) > MAX_CHUNK_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Segment chunk uncompressed_len exceeds limit",
                        ));
                    }
                    if codec.is_delta() {
                        let base = base_blob_id.as_deref().ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "Delta segment missing base_blob_id",
                            )
                        })?;
                        let _ = hex_to_hash32(base)?;
                        if base == blob_id {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "Self-referential delta segment",
                            ));
                        }
                    } else if base_blob_id.is_some() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Non-delta segment cannot specify base_blob_id",
                        ));
                    }
                    file_sum = file_sum
                        .checked_add(u64::from(*uncompressed_len))
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "Segment length overflow")
                        })?;
                }
            }
        }
        if file_sum != f.byte_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Segment sum ({file_sum}) does not match declared byte_len ({}) for {}",
                    f.byte_len, f.rel_path
                ),
            ));
        }
        total_bytes = total_bytes.checked_add(f.byte_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Manifest total bytes overflow")
        })?;
    }
    for path in &seen_paths {
        if seen_dirs.contains(path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Manifest path collides with a directory prefix: {path}"),
            ));
        }
    }
    if total_bytes != m.original_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Manifest original_bytes mismatch",
        ));
    }
    Ok(())
}
