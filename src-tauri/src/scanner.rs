use crate::{
    formats, metadata,
    model::{file_format, modified, now, path_key, write_stamp, Record, Root},
    secure_fs::{file_id, Directory, FileAccess, FileId},
};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
    sync::{Arc, LazyLock},
};

static SHARD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[-_.](\d{1,5})-of-(\d{1,5})$").unwrap());
static QUANT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
    r"(?i)[-_.](?P<quant>(?:UD-)?(?:IQ[1-8][A-Z0-9_]*|Q[1-8][A-Z0-9_]*(?:-XL)?)|TQ[12]_[01]|BF16|F(?:16|32)|FP(?:8|16|32)|INT[48]|AWQ|GPTQ)$"
).unwrap()
});
static GENERIC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(model|pytorch_model|diffusion_pytorch_model|onnx|weights)$").unwrap()
});

fn base_name(stem: &str) -> (&str, Option<String>) {
    if let Some(captures) = QUANT.captures(stem) {
        let full = captures.get(0).unwrap();
        return (
            &stem[..full.start()],
            Some(captures["quant"].to_ascii_uppercase()),
        );
    }
    (stem, None)
}

fn identity(
    path: &Path,
    format: &str,
) -> (String, String, String, Option<(u32, u32)>, Option<String>) {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let shard = SHARD.captures(&stem).and_then(|caps| {
        let index: u32 = caps[1].parse().ok()?;
        let total: u32 = caps[2].parse().ok()?;
        (total > 1 && index > 0 && index <= total)
            .then(|| (caps.get(0).unwrap().start(), (index, total)))
    });
    let variant = &stem[..shard.map_or(stem.len(), |(start, _)| start)];
    let (base, quant) = base_name(variant);
    let parent = path.parent().unwrap_or(path);
    let folder = parent.file_name().unwrap_or_default().to_string_lossy();
    let search = if GENERIC.is_match(base) && !folder.is_empty() {
        folder.as_ref()
    } else {
        base
    };
    static FORMAT_SUFFIX: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)(?:[-_.](?:GGUF|ONNX|SafeTensors))$").unwrap());
    let search = FORMAT_SUFFIX.replace(search, "");
    let title = search.trim().replace('_', " ");
    let title = if title.is_empty() {
        stem.to_string()
    } else {
        title
    };
    (
        format!("{}::{base}", parent.to_string_lossy()),
        title,
        format!("{format}::{variant}"),
        shard.map(|(_, index)| index),
        quant,
    )
}

pub(crate) fn download_group(path: &str) -> Option<String> {
    let path = Path::new(path);
    file_format(path).map(|format| identity(path, format).0)
}

fn cache_repo(path: &Path) -> Option<String> {
    path.ancestors().find_map(|parent| {
        let folder = parent.file_name()?.to_str()?.strip_prefix("models--")?;
        let (owner, model) = folder.split_once("--")?;
        crate::model::valid_repo(&format!("{owner}/{model}")).ok()
    })
}

pub const INITIAL_INDEX_BUDGET: usize = 24 * 1024 * 1024;
const MAX_DIRECTORY_ENTRIES: usize = 25_000;
const MAX_SCAN_ENTRIES: usize = 150_000;
const MAX_SCAN_DEPTH: usize = 64;

#[derive(Default)]
pub struct ScanResult {
    pub records: Vec<Record>,
    pub issue: Option<String>,
    pub identity: Option<FileId>,
    pub space: Option<(u64, u64)>,
}

struct Scan<'a> {
    archive: Option<&'a Path>,
    root: &'a Root,
    root_id: FileId,
    known: &'a BTreeMap<String, Record>,
    budget: &'a mut usize,
    remaining: usize,
    records: Vec<Record>,
    unreadable: usize,
}

impl Scan<'_> {
    fn visit(&mut self, dir: &Arc<Directory>, depth: usize) -> io::Result<()> {
        if depth > MAX_SCAN_DEPTH || self.remaining == 0 || *self.budget == 0 {
            return Err(io::Error::other("Library traversal budget exceeded"));
        }
        let entries = dir.entries(self.remaining.min(MAX_DIRECTORY_ENTRIES))?;
        self.remaining -= entries.len();
        let sidecar = formats::read_sidecar(dir);
        let stamp = sidecar.as_ref().map(|(_, stamp, _)| *stamp);
        let sidecar_id = sidecar.as_ref().map(|(_, _, id)| *id);
        let config = sidecar
            .as_ref()
            .map(|(value, _, _)| value)
            .unwrap_or(&serde_json::Value::Null);
        for entry in entries {
            if entry.directory {
                let path = dir.path().join(&entry.name);
                if self.archive.is_some_and(|archive| {
                    crate::model::display_path(&path.to_string_lossy())
                        .eq_ignore_ascii_case(&archive.to_string_lossy())
                }) || entry.name.to_string_lossy().starts_with(".llma-quant-tmp-") {
                    continue;
                }
                if dir
                    .child(&entry.name, false)
                    .and_then(|child| self.visit(&child, depth + 1))
                    .is_err()
                {
                    self.unreadable += 1;
                }
                continue;
            }
            let path = dir.path().join(&entry.name);
            let Some(format) = file_format(&path) else {
                continue;
            };
            let Ok(file) = dir.file(&entry.name, FileAccess::Read) else {
                self.unreadable += 1;
                continue;
            };
            let (Ok(meta), Ok(id)) = (file.metadata(), file_id(&file)) else {
                self.unreadable += 1;
                continue;
            };
            let key = path_key(&path);
            let write_stamp = write_stamp(&meta);
            let existing = self.known.get(&key);
            let record = if let Some(record) = existing.filter(|record| {
                record.file_id == Some(id)
                    && record.root_id == Some(self.root_id)
                    && record.write_stamp == write_stamp
                    && record.size == meta.len()
                    && record.sidecar == stamp
                    && record.sidecar_id == sidecar_id
            }) {
                let mut record = record.clone();
                record.root.clone_from(&self.root.path);
                record
            } else {
                let (mut facts, repo, mut metadata, issue) = formats::extract(file, format, config);
                let (group, title, variant, shard, quant) = identity(&path, format);
                let prefer_filename_quant = quant.as_deref().is_some_and(|q| {
                    let q_is_quant = !matches!(q, "BF16" | "F16" | "F32" | "FP16" | "FP32");
                    match facts.quantization.as_deref() {
                        None => true,
                        Some(f) if q_is_quant && matches!(f, "BF16" | "F16" | "F32" | "FP16" | "FP32") => true,
                        Some(_) if q.starts_with("UD-") => true,
                        _ => false,
                    }
                });
                if prefer_filename_quant {
                    metadata.insert("loadedllm.quantization_source".into(), "Filename".into());
                    facts.quantization = quant;
                }
                Record {
                    path: key,
                    root: self.root.path.clone(),
                    filename: entry.name.to_string_lossy().into_owned(),
                    format: format.into(),
                    size: meta.len(),
                    modified: modified(&meta),
                    write_stamp,
                    file_id: Some(id),
                    root_id: Some(self.root_id),
                    added: existing.map_or_else(now, |r| r.added),
                    group,
                    title: title.clone(),
                    variant,
                    shard,
                    facts,
                    embedded_repo: repo.or_else(|| cache_repo(&path)),
                    search_name: title.replace(' ', "-"),
                    issue,
                    sidecar: stamp,
                    sidecar_id,
                    metadata,
                    ..Record::default()
                }
            };
            let size = metadata::encode(&record, *self.budget)?.len();
            *self.budget -= size;
            self.records.push(record);
        }
        Ok(())
    }
}

#[cfg(test)]
pub fn scan_root(root: &Root, known: &BTreeMap<String, Record>, budget: &mut usize) -> ScanResult {
    scan_root_excluding(root, known, budget, None)
}

pub fn scan_root_excluding(root: &Root, known: &BTreeMap<String, Record>, budget: &mut usize, archive: Option<&Path>) -> ScanResult {
    let directory = match Directory::open(Path::new(&root.path)) {
        Ok(directory) => directory,
        Err(error) => {
            return ScanResult {
                issue: Some(format!("This folder is unavailable or unsafe: {error}")),
                ..ScanResult::default()
            }
        }
    };
    let id = match directory.id() {
        Ok(id) if root.identity.is_none_or(|expected| expected == id) => id,
        _ => {
            return ScanResult {
                issue: Some(
                    "This folder's identity changed. Re-add it to authorize the new location."
                        .into(),
                ),
                ..ScanResult::default()
            }
        }
    };
    let mut scan = Scan {
        archive,
        root,
        root_id: id,
        known,
        budget,
        remaining: MAX_SCAN_ENTRIES,
        records: Vec::new(),
        unreadable: 0,
    };
    let error = scan.visit(&directory, 0).err();
    let issue = error.map(|e| e.to_string()).or_else(|| {
        (scan.unreadable > 0).then(|| {
            format!(
                "Skipped {} inaccessible, linked, or out-of-budget entries.",
                scan.unreadable
            )
        })
    });
    ScanResult {
        records: scan.records,
        issue,
        identity: Some(id),
        space: directory.space().ok(),
    }
}

pub fn checked_file(record: &Record, access: FileAccess) -> io::Result<(Arc<Directory>, File)> {
    let path = Path::new(&record.path);
    let root_path = Path::new(&record.root);
    let relative = path
        .strip_prefix(root_path)
        .map_err(|_| io::Error::other("The file is outside its indexed root"))?;
    let name = relative
        .file_name()
        .ok_or_else(|| io::Error::other("Missing indexed filename"))?;
    if name != std::ffi::OsStr::new(&record.filename) {
        return Err(io::Error::other("The indexed filename does not match its path"));
    }
    if file_format(path).is_none()
        || relative
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
    {
        return Err(io::Error::other("The indexed filename is invalid"));
    }
    let mut directory = Directory::open(root_path)?;
    if Some(directory.id()?) != record.root_id {
        return Err(io::Error::other("The library root identity changed"));
    }
    if let Some(parent) = relative.parent() {
        for member in parent.components() {
            directory = directory.child(member.as_os_str(), false)?;
        }
    }
    let file = directory.file(name, access)?;
    let meta = file.metadata()?;
    if Some(file_id(&file)?) != record.file_id
        || meta.len() != record.size
        || write_stamp(&meta) != record.write_stamp
    {
        return Err(io::Error::other(
            "The file changed. Scan the library and try again.",
        ));
    }
    Ok((directory, file))
}

pub fn sha256(file: &mut File) -> io::Result<String> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 256 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            return Ok(format!("{:x}", hash.finalize()));
        }
        hash.update(&buffer[..count]);
    }
}

fn sample(file: &mut File, size: u64) -> io::Result<String> {
    let mut hash = Sha256::new();
    let width = 16_384u64.min(size);
    let mut buffer = vec![0u8; width as usize];
    for offset in [0, (size - width) / 2, size - width] {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buffer)?;
        hash.update(&buffer);
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub fn detect_duplicates(files: &mut BTreeMap<String, Record>) {
    let mut sizes: HashMap<u64, Vec<String>> = HashMap::new();
    for file in files.values() {
        if file.size > 0 {
            sizes.entry(file.size).or_default().push(file.path.clone());
        }
    }
    for (size, paths) in sizes.into_iter().filter(|(_, paths)| paths.len() > 1) {
        let mut samples: HashMap<String, Vec<String>> = HashMap::new();
        for path in paths {
            let record = files.get_mut(&path).unwrap();
            if record.sample.is_none() {
                record.sample = checked_file(record, FileAccess::Read)
                    .and_then(|(_directory, mut f)| sample(&mut f, size))
                    .ok();
            }
            if let Some(value) = &record.sample {
                samples.entry(value.clone()).or_default().push(path);
            }
        }
        for path in samples
            .into_values()
            .filter(|paths| paths.len() > 1)
            .flatten()
        {
            let record = files.get_mut(&path).unwrap();
            if record.hash.is_some() {
                continue;
            }
            record.hash = checked_file(record, FileAccess::Read)
                .and_then(|(_directory, mut f)| {
                    let hash = sha256(&mut f)?;
                    let metadata = f.metadata()?;
                    if write_stamp(&metadata) != record.write_stamp
                        || metadata.len() != record.size
                    {
                        return Err(io::Error::other("File changed during hashing"));
                    }
                    Ok(hash)
                })
                .ok();
        }
    }
}
