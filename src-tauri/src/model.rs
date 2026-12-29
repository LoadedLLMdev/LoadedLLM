use crate::secure_fs::FileId;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, time::UNIX_EPOCH};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Facts {
    pub name: Option<String>,
    pub organization: Option<String>,
    pub family: Option<String>,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub parameters: Option<u64>,
    pub parameter_note: Option<String>,
    pub elements: Option<u64>,
    pub context: Option<u64>,
    pub license: Option<String>,
    pub description: Option<String>,
    pub uses: Option<String>,
    pub strengths: Option<String>,
    pub limitations: Option<String>,
    pub inputs: Option<String>,
    pub outputs: Option<String>,
    pub kind: Option<String>,
    pub capabilities: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Record {
    pub path: String,
    pub root: String,
    pub filename: String,
    pub format: String,
    pub size: u64,
    pub modified: u64,
    pub write_stamp: u64,
    pub file_id: Option<FileId>,
    pub root_id: Option<FileId>,
    pub added: u64,
    pub group: String,
    pub title: String,
    pub variant: String,
    pub shard: Option<(u32, u32)>,
    pub facts: Facts,
    pub embedded_repo: Option<String>,
    pub search_name: String,
    pub sample: Option<String>,
    pub hash: Option<String>,
    pub issue: Option<String>,
    pub sidecar: Option<u64>,
    pub sidecar_id: Option<FileId>,
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Profile {
    pub favorite: bool,
    pub notes: String,
    pub tags: Vec<String>,
    pub collections: Vec<String>,
    pub repo: Option<String>,
    pub facts: Facts,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Card {
    pub id: String,
    pub revision: String,
    pub facts: Facts,
    pub readme: String,
    pub related: Vec<RemoteFile>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct RemoteFile {
    pub name: String,
    pub size: Option<u64>,
    pub hash: Option<String>,
    pub git_blob: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Root {
    pub path: String,
    pub issue: Option<String>,
    pub skipped: usize,
    pub identity: Option<FileId>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Download {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub file: RemoteFile,
    pub root: String,
    pub state: String,
    pub received: u64,
    pub total: Option<u64>,
    pub speed: u64,
    pub error: Option<String>,
    pub local_path: Option<String>,
    pub staging_name: Option<String>,
    pub staging_id: Option<FileId>,
    pub staging_parent: Option<FileId>,
    pub root_id: Option<FileId>,
    pub recovery_tracked: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Catalog {
    pub roots: Vec<Root>,
    pub files: BTreeMap<String, Record>,
    pub profiles: BTreeMap<String, Profile>,
    pub cards: BTreeMap<String, Card>,
    pub automatic: BTreeMap<String, String>,
    pub lookups: BTreeMap<String, u64>,
    pub collections: Vec<String>,
    pub downloads: BTreeMap<String, Download>,
    pub offline: bool,
    pub auto_lookup: bool,
    pub archive_store: Option<String>,
}

pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn modified(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |m| m.as_millis() as u64)
}

pub fn file_format(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "gguf" => Some("GGUF"),
        "safetensors" => Some("SafeTensors"),
        "onnx" => Some("ONNX"),
        _ => None,
    }
}

pub fn display_path(path: &str) -> String {
    if let Some(path) = path.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{path}");
    }
    path.strip_prefix(r"\\?\").unwrap_or(path).to_owned()
}

pub fn write_stamp(meta: &fs::Metadata) -> u64 {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.last_write_time()
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (meta.mtime() as u64)
            .wrapping_mul(1_000_000_000)
            .wrapping_add(meta.mtime_nsec() as u64)
    }
}

pub fn same_path(a: &str, b: &str) -> bool {
    if cfg!(target_os = "linux") { a == b } else { a.eq_ignore_ascii_case(b) }
}

pub fn drive_key(path: &str) -> String {
    #[cfg(target_os = "linux")]
    if path.starts_with('/') {
        use std::os::unix::fs::MetadataExt;
        // Discover the filesystem boundary for a selected root, including
        // custom mount locations. Never send the machine's full mount table.
        let mut mount = Path::new(path);
        let mut device = None;
        for ancestor in Path::new(path).ancestors() {
            let Ok(meta) = fs::symlink_metadata(ancestor) else { continue };
            if meta.is_symlink() || device.is_some_and(|dev| dev != meta.dev()) { break; }
            device = Some(meta.dev());
            mount = ancestor;
        }
        return mount.to_string_lossy().into_owned();
    }
    let clean = display_path(path);
    let bytes = clean.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return clean[..2].to_ascii_uppercase();
    }
    if let Some(rest) = clean.strip_prefix("/Volumes/") {
        if let Some(vol) = rest.split('/').next().filter(|s| !s.is_empty()) {
            return vol.to_owned();
        }
    }
    if clean.starts_with('/') {
        return "Macintosh HD".into();
    }
    "Other".into()
}

pub fn is_reparse(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(unix)]
    {
        meta.file_type().is_symlink()
    }
}

pub fn path_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

pub fn valid_repo(input: &str) -> Result<String, String> {
    let clean = input.trim().trim_end_matches('/');
    let clean = clean
        .strip_prefix("https://huggingface.co/")
        .unwrap_or(clean);
    let parts: Vec<_> = clean.split('/').collect();
    if parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && part.len() <= 96
                && !part.starts_with(['.', '-'])
                && !part.ends_with(['.', '-'])
                && !part.contains("..")
                && !part.contains("--")
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
    {
        Ok(clean.to_owned())
    } else {
        Err("Enter a Hugging Face repository as owner/model or its repository URL.".into())
    }
}

pub fn json_string(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|value| value.chars().take(1536).collect())
}
