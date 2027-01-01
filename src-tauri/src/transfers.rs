use crate::{
    hub,
    library::Library,
    model::{path_key, valid_repo, Download, RemoteFile},
    scanner,
    secure_fs::{self, file_id, Directory, FileAccess, FileId},
};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024 * 1024;
const MAX_GIT_BLOB_BYTES: u64 = 4 * 1024 * 1024;
const DISK_RESERVE: u64 = 256 * 1024 * 1024;
const PARALLEL_MIN_BYTES: u64 = 32 * 1024 * 1024;
const PARALLEL_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
const PARALLEL_STREAMS: usize = 6;
const RECOVERY_VERSION: u32 = 1;
const RECOVERY_CHECKPOINT_CHUNKS: usize = 4;
const RECOVERY_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(5);
const RECOVERY_SINGLE_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RECOVERY_FILE_BYTES: u64 = 1024 * 1024;

static RECOVERY_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct DownloadRecovery {
    version: u32,
    job_id: String,
    repo: String,
    revision: String,
    file_name: String,
    total_size: u64,
    digest: String,
    staging_name: String,
    staging_id: FileId,
    staging_parent: FileId,
    chunk_size: u64,
    contiguous_bytes: u64,
    chunk_count: usize,
    completed_hex: String,
}

fn expected_digest_tag(expected: &RemoteFile) -> Result<String, String> {
    if let Some(hash) = &expected.hash {
        Ok(format!("sha256:{}", hash.to_ascii_lowercase()))
    } else if let Some(blob) = &expected.git_blob {
        Ok(format!("git:{}", blob.to_ascii_lowercase()))
    } else {
        Err("Missing integrity metadata".into())
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

impl DownloadRecovery {
    #[allow(clippy::too_many_arguments)]
    fn new(
        job: &Download,
        expected: &RemoteFile,
        total_size: u64,
        staged_name: &str,
        staging_id: FileId,
        staging_parent: FileId,
        chunk_size: u64,
        contiguous_bytes: u64,
    ) -> Result<Self, String> {
        let digest = expected_digest_tag(expected)?;
        let chunk_size = chunk_size.max(1);
        let chunk_count = if total_size == 0 {
            0
        } else {
            total_size.div_ceil(chunk_size) as usize
        };
        let mut bitmap = vec![0u8; chunk_count.div_ceil(8)];
        let contiguous = contiguous_bytes.min(total_size);
        for idx in 0..chunk_count {
            let end = Self::bounds_for(idx, chunk_size, total_size).1;
            if end.saturating_add(1) <= contiguous {
                bitmap[idx / 8] |= 1u8 << (idx % 8);
            }
        }
        Ok(Self {
            version: RECOVERY_VERSION,
            job_id: job.id.clone(),
            repo: job.repo.clone(),
            revision: job.revision.clone(),
            file_name: expected.name.clone(),
            total_size,
            digest,
            staging_name: staged_name.to_owned(),
            staging_id,
            staging_parent,
            chunk_size,
            contiguous_bytes: contiguous,
            chunk_count,
            completed_hex: encode_hex(&bitmap),
        })
    }

    fn bounds_for(idx: usize, chunk_size: u64, total_size: u64) -> (u64, u64) {
        let start = (idx as u64).saturating_mul(chunk_size);
        let end = start
            .saturating_add(chunk_size)
            .saturating_sub(1)
            .min(total_size.saturating_sub(1));
        (start, end)
    }

    fn chunk_bounds(&self, idx: usize) -> (u64, u64) {
        Self::bounds_for(idx, self.chunk_size, self.total_size)
    }

    fn bitmap(&self) -> Option<Vec<u8>> {
        let bytes = decode_hex(&self.completed_hex)?;
        let expected_len = self.chunk_count.div_ceil(8);
        if bytes.len() != expected_len {
            return None;
        }
        // Reject stray trailing bits beyond `chunk_count`.
        let rem = self.chunk_count % 8;
        if rem != 0 {
            let mask = (1u8 << rem) - 1;
            if let Some(&last) = bytes.last() {
                if last & !mask != 0 {
                    return None;
                }
            }
        }
        Some(bytes)
    }

    fn is_chunk_complete_in(bits: &[u8], idx: usize) -> bool {
        bits.get(idx / 8)
            .is_some_and(|byte| (byte & (1u8 << (idx % 8))) != 0)
    }

    fn mark_complete(&mut self, idx: usize) {
        if idx >= self.chunk_count {
            return;
        }
        let Some(mut bits) = self.bitmap() else {
            return;
        };
        bits[idx / 8] |= 1u8 << (idx % 8);
        self.completed_hex = encode_hex(&bits);
        self.recompute_contiguous(&bits);
    }

    fn set_contiguous(&mut self, contiguous: u64) {
        let clamped = contiguous.min(self.total_size);
        if clamped <= self.contiguous_bytes {
            return;
        }
        self.contiguous_bytes = clamped;
        if let Some(mut bits) = self.bitmap() {
            for idx in 0..self.chunk_count {
                let end = self.chunk_bounds(idx).1;
                if end.saturating_add(1) <= clamped {
                    bits[idx / 8] |= 1u8 << (idx % 8);
                }
            }
            self.completed_hex = encode_hex(&bits);
            self.recompute_contiguous(&bits);
        }
    }

    fn recompute_contiguous(&mut self, bits: &[u8]) {
        let mut prefix_chunks = 0usize;
        while prefix_chunks < self.chunk_count && Self::is_chunk_complete_in(bits, prefix_chunks) {
            prefix_chunks += 1;
        }
        let chunk_prefix_bytes = (prefix_chunks as u64)
            .saturating_mul(self.chunk_size)
            .min(self.total_size);
        if chunk_prefix_bytes > self.contiguous_bytes {
            self.contiguous_bytes = chunk_prefix_bytes;
        }
    }

    fn completed_bytes(&self) -> u64 {
        if self.total_size == 0 {
            return 0;
        }
        let Some(bits) = self.bitmap() else {
            return 0;
        };
        let mut total = 0u64;
        for idx in 0..self.chunk_count {
            let (start, end) = self.chunk_bounds(idx);
            let len = end - start + 1;
            if Self::is_chunk_complete_in(&bits, idx) {
                total = total.saturating_add(len);
            } else if self.contiguous_bytes > start {
                total = total.saturating_add((self.contiguous_bytes - start).min(len));
            }
        }
        total.min(self.total_size)
    }

    /// Returns `(chunk_idx, fetch_start, fetch_end)` for every incomplete chunk.
    fn missing_chunks(&self) -> Vec<(usize, u64, u64)> {
        if self.total_size == 0 {
            return Vec::new();
        }
        let Some(bits) = self.bitmap() else {
            return Vec::new();
        };
        let mut missing = Vec::new();
        for idx in 0..self.chunk_count {
            if !Self::is_chunk_complete_in(&bits, idx) {
                let (start, end) = self.chunk_bounds(idx);
                let fetch_start = start.max(self.contiguous_bytes);
                if fetch_start <= end {
                    missing.push((idx, fetch_start, end));
                }
            }
        }
        missing
    }

    fn has_gaps(&self) -> bool {
        let Some(bits) = self.bitmap() else {
            return false;
        };
        let mut saw_missing = false;
        for idx in 0..self.chunk_count {
            if Self::is_chunk_complete_in(&bits, idx) {
                if saw_missing {
                    return true;
                }
            } else {
                saw_missing = true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn validate(
        &self,
        job: &Download,
        expected: &RemoteFile,
        total_size: u64,
        staged_name: &str,
        staging_id: FileId,
        staging_parent: FileId,
        file_len: u64,
    ) -> bool {
        if self.version != RECOVERY_VERSION
            || self.job_id != job.id
            || self.repo != job.repo
            || self.revision != job.revision
            || self.file_name != expected.name
            || self.total_size != total_size
            || self.staging_name != staged_name
            || self.staging_id != staging_id
            || self.staging_parent != staging_parent
            || self.chunk_size == 0
            || self.chunk_size > 64 * 1024 * 1024
        {
            return false;
        }
        let Ok(digest) = expected_digest_tag(expected) else {
            return false;
        };
        if self.digest != digest {
            return false;
        }
        let expected_chunks = if total_size == 0 {
            0
        } else {
            total_size.div_ceil(self.chunk_size) as usize
        };
        if self.chunk_count != expected_chunks {
            return false;
        }
        if self.contiguous_bytes > total_size || self.contiguous_bytes > file_len {
            return false;
        }
        let Some(bits) = self.bitmap() else {
            return false;
        };
        for idx in 0..self.chunk_count {
            let end = self.chunk_bounds(idx).1;
            let chunk_done = Self::is_chunk_complete_in(&bits, idx);
            if chunk_done && end.saturating_add(1) > file_len {
                // Metadata claims a chunk beyond actual file length on disk — refuse to trust it.
                return false;
            }
            if end.saturating_add(1) <= self.contiguous_bytes && !chunk_done {
                return false;
            }
        }
        true
    }
}

fn recovery_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("download-recovery")
}

fn recovery_key(job_id: &str) -> String {
    format!("{:x}", Sha256::digest(job_id.as_bytes()))
}

fn recovery_path(data_dir: &Path, job_id: &str) -> PathBuf {
    recovery_dir(data_dir).join(format!("{}.json", recovery_key(job_id)))
}

fn atomic_replace_path(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(
                lp_existing_file_name: *const u16,
                lp_new_file_name: *const u16,
                dw_flags: u32,
            ) -> i32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(Some(0)).collect();
        let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(Some(0)).collect();
        if unsafe {
            MoveFileExW(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        } == 0
        {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
    }
}

fn save_recovery(data_dir: &Path, state: &DownloadRecovery) -> Result<(), String> {
    let dir = recovery_dir(data_dir);
    if !dir.is_dir() {
        fs::create_dir_all(&dir).map_err(|e| format!("Failed to create recovery dir: {e}"))?;
    }
    let key = recovery_key(&state.job_id);
    let seq = RECOVERY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{key}.{}.{seq}.tmp", std::process::id()));
    let target = dir.join(format!("{key}.json"));
    let payload = serde_json::to_vec(state).map_err(|e| e.to_string())?;
    let write_res: io::Result<()> = (|| {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(&payload)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Failed to write download recovery metadata: {e}"));
    }
    if let Err(e) = atomic_replace_path(&tmp, &target) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Failed to commit download recovery metadata: {e}"));
    }
    Ok(())
}

fn load_recovery(data_dir: &Path, job_id: &str) -> Option<DownloadRecovery> {
    let path = recovery_path(data_dir, job_id);
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_RECOVERY_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > MAX_RECOVERY_FILE_BYTES {
        return None;
    }
    serde_json::from_slice(&buf).ok()
}

fn remove_recovery(data_dir: &Path, job_id: &str) {
    let dir = recovery_dir(data_dir);
    let key = recovery_key(job_id);
    let _ = fs::remove_file(dir.join(format!("{key}.json")));
    let prefix = format!("{key}.");
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with(&prefix) && name.ends_with(".tmp") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

pub fn validate_segment(name: &str) -> Result<(), String> {
    #[cfg(unix)]
    secure_fs::validate_portable_segment(name).map_err(|error| error.to_string())?;
    secure_fs::validate_segment(OsStr::new(name)).map_err(|error| error.to_string())
}

fn destination(job: &Download, create: bool) -> Result<(Arc<Directory>, &str), String> {
    let mut directory = Directory::open(Path::new(&job.root)).map_err(|e| e.to_string())?;
    if Some(directory.id().map_err(|e| e.to_string())?) != job.root_id {
        return Err("The original download folder changed. Re-add the library folder and queue the file again.".into());
    }
    let repo = valid_repo(&job.repo)?;
    let mut names: Vec<_> = job.file.name.split('/').collect();
    let filename = names.pop().unwrap_or_default();
    if names.len() > 30 {
        return Err("The repository file path is too deeply nested.".into());
    }
    for segment in repo
        .split('/')
        .chain(names.iter().copied())
        .chain([filename])
    {
        validate_segment(segment)?;
    }
    for segment in ["Hugging Face"]
        .into_iter()
        .chain(repo.split('/'))
        .chain(names)
    {
        directory = directory
            .child(OsStr::new(segment), create)
            .map_err(|e| e.to_string())?;
    }
    Ok((directory, filename))
}

pub fn enqueue(
    library: &Arc<Library>,
    repo: String,
    selection: Vec<String>,
    root: String,
) -> Result<usize, String> {
    if crate::updates::is_updating() {
        return Err("An update is being installed. Wait for the restart.".into());
    }
    let repo = valid_repo(&repo)?;
    if selection.is_empty() || selection.len() > 512 {
        return Err("Select between 1 and 512 repository files.".into());
    }
    let queued = library.edit(|cat| {
        if cat.offline {
            return Err("Turn off offline mode to download files.".into());
        }
        let root_id = cat
            .roots
            .iter()
            .find(|candidate| candidate.path == root && candidate.issue.is_none())
            .and_then(|candidate| candidate.identity)
            .ok_or("Select an available, verified library folder for the download.")?;
        let card = cat
            .cards
            .get(&repo)
            .ok_or("Load the repository before downloading.")?;
        let mut entries = Vec::new();
        for filename in selection {
            if !hub::allowed_file(&filename) {
                return Err("This file type is unsupported.".into());
            }
            let file = card
                .related
                .iter()
                .find(|file| file.name == filename)
                .ok_or("A selected file is unavailable in this repository.")?;
            for segment in filename.split('/') {
                validate_segment(segment)?;
            }
            hub::download_url(&repo, &card.revision, &file.name)?;
            let key = format!(
                "{root}\n{root_id:?}\n{repo}\n{}\n{}",
                card.revision, file.name
            );
            let id = format!("{:x}", Sha256::digest(key));
            if entries.iter().any(|job: &Download| job.id == id) {
                continue;
            }
            if let Some(existing) = cat.downloads.get(&id) {
                if existing.state != "complete" {
                    continue;
                }
                let still_on_disk = existing
                    .local_path
                    .as_deref()
                    .is_some_and(|p| Path::new(p).is_file())
                    || destination(existing, false)
                        .and_then(|(dir, fname)| {
                            dir.file(OsStr::new(fname), FileAccess::Read)
                                .map_err(|e| e.to_string())
                        })
                        .is_ok();
                if still_on_disk {
                    continue;
                }
            }
            entries.push(Download {
                id,
                repo: repo.clone(),
                revision: card.revision.clone(),
                file: file.clone(),
                root: root.clone(),
                root_id: Some(root_id),
                state: "queued".into(),
                ..Download::default()
            });
        }
        if cat
            .downloads
            .values()
            .filter(|job| job.state != "complete")
            .count()
            + entries.len()
            > 1024
        {
            return Err("The download queue supports up to 1024 pending files.".into());
        }
        let count = entries.len();
        let should_prefetch_recipes = entries.iter().any(|job| {
            let l = job.file.name.to_ascii_lowercase();
            l.ends_with(".gguf")
                && !l.contains("mmproj")
                && !l.contains("dflash")
                && !l.contains("dspark")
                && !l.contains("imatrix")
                && !l.starts_with("mtp/")
                && !l.contains("/mtp-")
                && (l.contains("bf16") || l.contains("f16") || l.contains("fp16") || l.contains("f32"))
        });
        cat.downloads
            .extend(entries.into_iter().map(|job| (job.id.clone(), job)));
        Ok((count, should_prefetch_recipes))
    })?;
    let (queued, should_prefetch_recipes) = queued;
    if should_prefetch_recipes {
        crate::quantize::prefetch_recipes_bg(Arc::clone(library), repo);
    }
    pump(library);
    Ok(queued)
}

pub fn pump(library: &Arc<Library>) {
    if crate::updates::is_updating() {
        return;
    }
    let mut workers = library.workers.lock().unwrap();
    let mut inner = library.inner.lock().unwrap();
    if inner.catalog.offline {
        return;
    }
    let available = 2usize.saturating_sub(workers.len());
    let incoming: Vec<_> = inner
        .catalog
        .downloads
        .values_mut()
        .filter(|job| job.state == "queued" && !workers.contains(&job.id))
        .take(available)
        .map(|job| {
            job.state = "running".into();
            job.clone()
        })
        .collect();
    for job in incoming {
        workers.insert(job.id.clone());
        let library = Arc::clone(library);
        thread::spawn(move || {
            let outcome = transfer(&library, &job);
            let complete = matches!(outcome, Ok(Some(_)));
            let mut workers = library.workers.lock().unwrap();
            let result = library.edit(|cat| {
                if let Some(job) = cat.downloads.get_mut(&job.id) {
                    if job.state == "cancelling" {
                        return Ok(Some(job.clone()));
                    }
                    job.speed = 0;
                    match outcome {
                        Ok(Some(path)) => {
                            job.state = "complete".into();
                            job.error = None;
                            job.local_path = Some(path);
                        }
                        Ok(None) => {
                            job.state = "paused".into();
                        }
                        Err(error) if job.state != "paused" && !cat.offline => {
                            job.state = "failed".into();
                            job.error = Some(error);
                        }
                        Err(_) => {
                            job.state = "paused".into();
                        }
                    }
                }
                Ok(None)
            });
            workers.remove(&job.id);
            drop(workers);
            match result {
                Ok(Some(job)) => finish_cancel(&library, &job),
                Ok(None) => {}
                Err(error) => library.set_error(Some(error)),
            }
            if complete {
                library.request_scan(true);
            }
            pump(&library);
        });
    }
}

pub fn set_state(library: &Arc<Library>, ids: &[String], pause: bool) -> Result<(), String> {
    if !pause && crate::updates::is_updating() {
        return Err("An update is being installed. Wait for the restart.".into());
    }
    let workers = library.workers.lock().unwrap();
    library.edit(|cat| {
        if !pause && cat.offline {
            return Err("Turn off offline mode to resume this download.".into());
        }
        for id in ids {
            let Some(job) = cat.downloads.get_mut(id) else {
                continue;
            };
            if pause && matches!(job.state.as_str(), "queued" | "running") {
                job.state = "paused".into();
                job.speed = 0;
            } else if !pause && matches!(job.state.as_str(), "paused" | "failed") {
                if workers.contains(id) {
                    return Err("The transfer is pausing. Try again in a moment.".into());
                }
                if job.root_id.is_none() {
                    job.root_id = cat
                        .roots
                        .iter()
                        .find(|root| root.path == job.root && root.issue.is_none())
                        .and_then(|root| root.identity);
                    if job.root_id.is_none() {
                        return Err("Re-add this download's folder before resuming.".into());
                    }
                }
                job.state = "queued".into();
                job.error = None;
            }
        }
        Ok(())
    })?;
    drop(workers);
    if !pause {
        pump(library);
    }
    Ok(())
}

pub fn remove(library: &Arc<Library>, ids: &[String], cancel: bool) -> Result<(), String> {
    let workers = library.workers.lock().unwrap();
    let idle = library.edit(|cat| {
        let mut idle = Vec::new();
        for id in ids {
            let Some(job) = cat.downloads.get_mut(id) else {
                continue;
            };
            if job.state == "complete" && !cancel {
                // Keep the repository link if history is cleared before the next scan.
                if let Some(group) = job.local_path.as_deref().and_then(scanner::download_group) {
                    cat.automatic
                        .entry(group)
                        .or_insert_with(|| job.repo.clone());
                }
                cat.downloads.remove(id);
            } else if cancel && !matches!(job.state.as_str(), "complete" | "cancelling") {
                job.state = "cancelling".into();
                job.speed = 0;
                if !workers.contains(id) {
                    idle.push(job.clone());
                }
            }
        }
        Ok(idle)
    })?;
    drop(workers);
    for job in idle {
        finish_cancel(library, &job);
    }
    Ok(())
}

fn staging_name(name: &str) -> bool {
    name.strip_prefix(".loadedllm-")
        .and_then(|name| name.strip_suffix(".partial"))
        .is_some_and(|nonce| nonce.len() == 32 && nonce.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn discard_partial(job: &Download) -> Result<(), String> {
    let Some(name) = &job.staging_name else {
        return Ok(());
    };
    let (directory, _) = destination(job, false)?;
    if !staging_name(name) || job.staging_parent != Some(directory.id().map_err(|e| e.to_string())?)
    {
        return Err("The staging location changed.".into());
    }
    let file = match directory.file(OsStr::new(name), FileAccess::Delete) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.to_string()),
    };
    if job.staging_id != Some(file_id(&file).map_err(|e| e.to_string())?) {
        return Err("The partial file was replaced.".into());
    }
    directory
        .delete_file(&file, OsStr::new(name))
        .map_err(|e| e.to_string())
}

fn finish_cancel(library: &Library, job: &Download) {
    remove_recovery(&library.data_dir, &job.id);
    if let Err(error) = discard_partial(job) {
        library.set_error(Some(format!(
            "Download canceled. The partial file was left in place: {error}"
        )));
    }
    if let Err(error) = library.edit(|cat| {
        cat.downloads.remove(&job.id);
        Ok(())
    }) {
        library.set_error(Some(error));
    }
}

pub fn finish_interrupted_cancellations(library: &Library) {
    let cancelled: Vec<_> = library
        .inner
        .lock()
        .unwrap()
        .catalog
        .downloads
        .values()
        .filter(|job| job.state == "cancelling")
        .cloned()
        .collect();
    for job in cancelled {
        finish_cancel(library, &job);
    }
}

fn is_running(catalog: &crate::model::Catalog, job: &Download) -> bool {
    !catalog.offline
        && catalog
            .roots
            .iter()
            .any(|root| root.path == job.root && root.identity == job.root_id)
        && catalog
            .downloads
            .get(&job.id)
            .is_some_and(|job| job.state == "running")
}

fn still_running(library: &Library, job: &Download) -> bool {
    is_running(&library.inner.lock().unwrap().catalog, job)
}

fn progress(library: &Library, id: &str, received: u64, total: Option<u64>, speed: u64) {
    if let Some(job) = library.inner.lock().unwrap().catalog.downloads.get_mut(id) {
        job.received = received;
        job.total = total;
        if job.state == "running" {
            job.speed = speed;
        }
    }
}

fn range(response: &reqwest::blocking::Response, offset: u64) -> Result<u64, String> {
    let header = response
        .headers()
        .get("content-range")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("bytes "))
        .and_then(|value| value.split_once('/'));
    let Some((span, total)) = header else {
        return Err("Hugging Face returned an invalid download range.".into());
    };
    let (start, end) = span
        .split_once('-')
        .and_then(|(start, end)| start.parse::<u64>().ok().zip(end.parse::<u64>().ok()))
        .ok_or("Hugging Face returned an invalid download range.")?;
    let total = total
        .parse::<u64>()
        .map_err(|_| "Hugging Face did not provide the total download size.")?;
    if start != offset || end < start || end.checked_add(1) != Some(total) {
        return Err("Hugging Face returned a different range than the one requested.".into());
    }
    Ok(total)
}

fn range_chunk(
    response: &reqwest::blocking::Response,
    expected_start: u64,
    expected_end: u64,
    expected_total: u64,
) -> Result<(), String> {
    let header = response
        .headers()
        .get("content-range")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("bytes "))
        .and_then(|value| value.split_once('/'));
    let Some((span, total)) = header else {
        return Err("Hugging Face returned an invalid download range.".into());
    };
    let (start, end) = span
        .split_once('-')
        .and_then(|(start, end)| start.parse::<u64>().ok().zip(end.parse::<u64>().ok()))
        .ok_or("Hugging Face returned an invalid download range.")?;
    let total = total
        .parse::<u64>()
        .map_err(|_| "Hugging Face did not provide the total download size.")?;
    if start != expected_start || end != expected_end || total != expected_total {
        return Err("Hugging Face returned a different range than the one requested.".into());
    }
    Ok(())
}

fn verify_file(file: &mut File, expected: &RemoteFile, size: u64, running: impl Fn() -> bool) -> Result<bool, String> {
    if file.metadata().map_err(|e| e.to_string())?.len() != size {
        return Ok(false);
    }
    secure_fs::require_single_link(file).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    if let Some(digest) = &expected.hash {
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            if !running() { return Err("Download verification interrupted.".into()); }
            let n = file.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 { break; }
            hash.update(&buf[..n]);
        }
        let actual = format!("{:x}", hash.finalize());
        return Ok(actual.eq_ignore_ascii_case(digest));
    }
    let digest = expected
        .git_blob
        .as_ref()
        .ok_or("Missing integrity metadata")?;
    let mut hash = Sha1::new();
    hash.update(format!("blob {size}\0").as_bytes());
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()).eq_ignore_ascii_case(digest))
}

fn is_binary_weight_file(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.ends_with(".gguf")
        || low.ends_with(".safetensors")
        || low.ends_with(".onnx")
        || low.ends_with(".onnx_data")
        || low.ends_with(".onnx.data")
}

fn verified_size(expected: &RemoteFile) -> Result<u64, String> {
    let size = expected
        .size
        .filter(|&size| size <= MAX_FILE_BYTES)
        .ok_or("A trusted size below the 256 GiB per-file limit is required.")?;
    if expected.hash.is_none()
        && (is_binary_weight_file(&expected.name)
            || size > MAX_GIT_BLOB_BYTES
            || expected.git_blob.is_none())
    {
        return Err(
            "Hugging Face did not publish the integrity information required for this file.".into(),
        );
    }
    Ok(size)
}

fn check_disk(directory: &Directory, remaining: u64) -> Result<(), String> {
    let (available, _) = directory.space().map_err(|error| error.to_string())?;
    if available < remaining.saturating_add(DISK_RESERVE) {
        return Err("The selected drive does not have enough free space for this download.".into());
    }
    Ok(())
}

fn stage(
    library: &Library,
    job: &Download,
    directory: &Directory,
    expected: RemoteFile,
) -> Result<(File, String), String> {
    let parent_id = directory.id().map_err(|e| e.to_string())?;
    if let Some(name) = &job.staging_name {
        if !staging_name(name) || job.staging_parent != Some(parent_id) || job.file != expected {
            return Err("The staging location or pinned metadata changed. The partial file was left untouched.".into());
        }
        let file = directory
            .file(OsStr::new(name), FileAccess::ResumeStage)
            .map_err(|e| e.to_string())?;
        if Some(file_id(&file).map_err(|e| e.to_string())?) != job.staging_id {
            return Err("The partial file was replaced. It was left untouched.".into());
        }
        return Ok((file, name.clone()));
    }
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|error| error.to_string())?;
    let nonce: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
    let name = format!(".loadedllm-{nonce}.partial");
    let file = directory
        .file(OsStr::new(&name), FileAccess::CreateStage)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        let id = file_id(&file).map_err(|e| e.to_string())?;
        library.edit(|cat| {
            let job = cat
                .downloads
                .get_mut(&job.id)
                .ok_or("This download is no longer queued.")?;
            if cat.offline || job.state != "running" {
                return Err("Download paused.".into());
            }
            job.staging_name = Some(name.clone());
            job.staging_id = Some(id);
            job.staging_parent = Some(parent_id);
            job.total = expected.size;
            job.received = 0;
            job.file = expected;
            job.recovery_tracked = true;
            Ok(())
        })
    })();
    if let Err(error) = result {
        let _ = directory.delete_file(&file, OsStr::new(&name));
        return Err(error);
    }
    Ok((file, name))
}

enum ParallelOutcome {
    Done,
    Paused,
    FallbackSingle,
}

enum RangeFetchError {
    Retryable(String),
    Fatal(String),
}

enum ChunkResponse {
    Partial(Box<dyn Read + Send>),
    FallbackFull,
}

enum SingleResponse {
    Partial(Box<dyn Read + Send>),
    Full(Box<dyn Read + Send>),
}

trait RangeWorker: Send {
    fn fetch_range(
        &mut self,
        start: u64,
        end: u64,
        expected_total: u64,
    ) -> Result<ChunkResponse, RangeFetchError>;
}

trait DownloadTransport: Send + Sync {
    fn open_worker(&self) -> Result<Box<dyn RangeWorker>, String>;
    fn fetch_single(
        &self,
        start: Option<u64>,
        expected_total: u64,
    ) -> Result<SingleResponse, String>;
}

struct HubTransport {
    url: reqwest::Url,
}

struct HubRangeWorker {
    client: reqwest::blocking::Client,
    url: reqwest::Url,
}

impl RangeWorker for HubRangeWorker {
    fn fetch_range(
        &mut self,
        start: u64,
        end: u64,
        expected_total: u64,
    ) -> Result<ChunkResponse, RangeFetchError> {
        let resp = hub::get_range(
            &self.client,
            self.url.clone(),
            None, // Blocking client bounds each read. A request override also caps total transfer time.
            start,
            end,
        )
        .map_err(RangeFetchError::Retryable)?;
        if resp
            .headers()
            .get("content-encoding")
            .is_some_and(|value| value.as_bytes() != b"identity")
        {
            return Err(RangeFetchError::Fatal(
                "Unexpected content encoding in the model download.".into(),
            ));
        }
        if resp.status() == StatusCode::OK {
            return Ok(ChunkResponse::FallbackFull);
        }
        if resp.status() != StatusCode::PARTIAL_CONTENT {
            let msg = hub::response_error(&resp);
            if matches!(resp.status().as_u16(), 401 | 403 | 404) {
                return Err(RangeFetchError::Fatal(msg));
            }
            return Err(RangeFetchError::Retryable(msg));
        }
        range_chunk(&resp, start, end, expected_total).map_err(RangeFetchError::Fatal)?;
        Ok(ChunkResponse::Partial(Box::new(resp)))
    }
}

impl DownloadTransport for HubTransport {
    fn open_worker(&self) -> Result<Box<dyn RangeWorker>, String> {
        Ok(Box::new(HubRangeWorker {
            client: hub::client()?,
            url: self.url.clone(),
        }))
    }

    fn fetch_single(
        &self,
        start: Option<u64>,
        expected_total: u64,
    ) -> Result<SingleResponse, String> {
        let client = hub::client()?;
        let response = hub::get(
            &client,
            self.url.clone(),
            None, // Blocking client bounds each read. A request override also caps total transfer time.
            start,
        )?;
        if response
            .headers()
            .get("content-encoding")
            .is_some_and(|value| value.as_bytes() != b"identity")
        {
            return Err("Unexpected content encoding in the model download.".into());
        }
        if response.status() == StatusCode::PARTIAL_CONTENT {
            if range(&response, start.unwrap_or(0))? != expected_total {
                return Err("The remote range did not match the verified size.".into());
            }
            Ok(SingleResponse::Partial(Box::new(response)))
        } else if response.status() == StatusCode::OK {
            if response
                .content_length()
                .is_some_and(|length| length != expected_total)
            {
                return Err("The response did not match the verified size.".into());
            }
            Ok(SingleResponse::Full(Box::new(response)))
        } else {
            Err(hub::response_error(&response))
        }
    }
}

fn write_all_at(file: &Mutex<&mut File>, mut offset: u64, mut data: &[u8]) -> io::Result<()> {
    let guard = file.lock().unwrap();
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !data.is_empty() {
            let n = guard.seek_write(data, offset)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "short write"));
            }
            offset += n as u64;
            data = &data[n..];
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let _ = &mut offset;
        let _ = &mut data;
        guard.write_all_at(data, offset)
    }
}

fn sleep_interruptible(duration: Duration, stop: &AtomicBool, library: &Library, job: &Download) -> bool {
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline {
        if stop.load(Ordering::Acquire) || !still_running(library, job) {
            stop.store(true, Ordering::Release);
            return false;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        thread::sleep(rem.min(Duration::from_millis(50)));
    }
    !stop.load(Ordering::Acquire) && still_running(library, job)
}

fn read_error_message(err: &io::Error) -> String {
    if matches!(
        err.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    ) {
        "Download stalled (no data received). Resume to continue downloading.".into()
    } else {
        "Connection interrupted. Resume to continue downloading.".into()
    }
}

/// Download missing chunks in `recovery` using up to `PARALLEL_STREAMS` concurrent HTTP Range
/// workers. Completed chunks are synced to disk before atomically updating recovery metadata so
/// unexpected termination never mistakes unwritten sparse gaps for valid data, while preserving
/// already-completed chunks across crashes and pauses.
fn download_parallel(
    library: &Library,
    job: &Download,
    directory: &Directory,
    file: &mut File,
    recovery: &mut DownloadRecovery,
    transport: &dyn DownloadTransport,
    size: u64,
) -> Result<ParallelOutcome, String> {
    let missing = recovery.missing_chunks();
    if missing.is_empty() {
        return Ok(ParallelOutcome::Done);
    }

    // Persist initial tracked state BEFORE any parallel out-of-order writes begin.
    save_recovery(&library.data_dir, recovery)?;

    let workers = PARALLEL_STREAMS.min(missing.len());
    let next_task = AtomicUsize::new(0);
    let initial_done = recovery.completed_bytes();
    let total_received = AtomicU64::new(initial_done);
    let stop = AtomicBool::new(false);
    let fallback = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let file_lock = Mutex::new(file);
    let recovery_lock = Mutex::new(recovery.clone());
    let dirty_chunks = AtomicUsize::new(0);
    let checkpoint_lock = Mutex::new(Instant::now());

    let set_err = |msg: String| {
        stop.store(true, Ordering::Release);
        let mut g = first_err.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
    };

    let flush_checkpoint = |force: bool| -> Result<(), String> {
        let dirty = dirty_chunks.load(Ordering::Acquire);
        if !force {
            if dirty == 0 {
                return Ok(());
            }
            let due = dirty >= RECOVERY_CHECKPOINT_CHUNKS
                || checkpoint_lock.lock().unwrap().elapsed() >= RECOVERY_CHECKPOINT_INTERVAL;
            if !due {
                return Ok(());
            }
        } else if dirty == 0 {
            return Ok(());
        }
        let mut cp_time = checkpoint_lock.lock().unwrap();
        // Re-check under lock to avoid redundant concurrent syncs.
        let dirty_now = dirty_chunks.load(Ordering::Acquire);
        if dirty_now == 0
            || (!force
                && dirty_now < RECOVERY_CHECKPOINT_CHUNKS
                && cp_time.elapsed() < RECOVERY_CHECKPOINT_INTERVAL)
        {
            return Ok(());
        }
        let snapshot = recovery_lock.lock().unwrap().clone();
        // Crash-consistency barrier: flush staging file data BEFORE recording chunk bits on disk.
        file_lock
            .lock()
            .unwrap()
            .sync_data()
            .map_err(|e| format!("Failed to sync partial download file: {e}"))?;
        save_recovery(&library.data_dir, &snapshot)?;
        dirty_chunks.fetch_sub(dirty_now, Ordering::AcqRel);
        *cp_time = Instant::now();
        Ok(())
    };

    let progress_done = AtomicBool::new(false);
    thread::scope(|scope| {
        // Progress reporter thread: updates speed/received every 500ms while workers stream
        let p_done_ref = &progress_done;
        let stop_ref = &stop;
        let rx_ref = &total_received;
        scope.spawn(move || {
            let mut tick = Instant::now();
            let mut last = initial_done;
            let mut smooth_speed = 0.0f64;
            while !p_done_ref.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(200));
                if !still_running(library, job) {
                    stop_ref.store(true, Ordering::Release);
                    break;
                }
                if tick.elapsed() >= Duration::from_millis(500) {
                    let cur = rx_ref.load(Ordering::Relaxed).min(size);
                    let elapsed = tick.elapsed().as_secs_f64();
                    let instant = if elapsed > 0.0 && cur >= last {
                        (cur - last) as f64 / elapsed
                    } else {
                        0.0
                    };
                    smooth_speed = if smooth_speed <= 0.0 {
                        instant
                    } else {
                        smooth_speed * 0.65 + instant * 0.35
                    };
                    progress(library, &job.id, cur, Some(size), smooth_speed as u64);
                    tick = Instant::now();
                    last = cur;
                }
            }
        });

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let missing_ref = &missing;
            let next_ref = &next_task;
            let rx_ref = &total_received;
            let stop_ref = &stop;
            let fallback_ref = &fallback;
            let file_ref = &file_lock;
            let rec_ref = &recovery_lock;
            let dirty_ref = &dirty_chunks;
            let set_err_ref = &set_err;
            let flush_ref = &flush_checkpoint;
            handles.push(scope.spawn(move || {
                let mut worker = match transport.open_worker() {
                    Ok(w) => w,
                    Err(e) => {
                        set_err_ref(e);
                        return;
                    }
                };
                let mut buf = vec![0u8; 256 * 1024];
                loop {
                    if stop_ref.load(Ordering::Acquire) || !still_running(library, job) {
                        stop_ref.store(true, Ordering::Release);
                        return;
                    }
                    let task_i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if task_i >= missing_ref.len() {
                        return;
                    }
                    let (idx, start, end) = missing_ref[task_i];
                    let expected_len = end - start + 1;

                    let mut ok = false;
                    let mut last_err = String::new();
                    for attempt in 0..3 {
                        if stop_ref.load(Ordering::Acquire) || !still_running(library, job) {
                            stop_ref.store(true, Ordering::Release);
                            return;
                        }
                        if attempt > 0 {
                            let backoff_ms = match attempt {
                                1 => 350,
                                2 => 1000,
                                _ => 2500,
                            };
                            if !sleep_interruptible(
                                Duration::from_millis(backoff_ms),
                                stop_ref,
                                library,
                                job,
                            ) {
                                return;
                            }
                        }
                        let mut reader = match worker.fetch_range(start, end, size) {
                            Ok(ChunkResponse::Partial(r)) => r,
                            Ok(ChunkResponse::FallbackFull) => {
                                fallback_ref.store(true, Ordering::Release);
                                stop_ref.store(true, Ordering::Release);
                                return;
                            }
                            Err(RangeFetchError::Fatal(e)) => {
                                set_err_ref(e);
                                return;
                            }
                            Err(RangeFetchError::Retryable(e)) => {
                                last_err = e;
                                continue;
                            }
                        };

                        let mut written = 0u64;
                        let mut disk_budget = 0u64;
                        let mut chunk_failed = false;
                        while written < expected_len {
                            if stop_ref.load(Ordering::Acquire) || !still_running(library, job) {
                                stop_ref.store(true, Ordering::Release);
                                rx_ref.fetch_sub(written, Ordering::Relaxed);
                                return;
                            }
                            let max_read = (expected_len - written).min(buf.len() as u64) as usize;
                            let n = match reader.read(&mut buf[..max_read]) {
                                Ok(0) => {
                                    last_err =
                                        "Connection interrupted. Resume to continue downloading."
                                            .into();
                                    chunk_failed = true;
                                    break;
                                }
                                Ok(n) => n,
                                Err(err) => {
                                    last_err = read_error_message(&err);
                                    chunk_failed = true;
                                    break;
                                }
                            };
                            if disk_budget < n as u64 {
                                disk_budget =
                                    (8 * 1024 * 1024u64).min(expected_len.saturating_sub(written));
                                if let Err(e) = check_disk(directory, disk_budget) {
                                    set_err_ref(e);
                                    return;
                                }
                            }
                            if let Err(e) = write_all_at(file_ref, start + written, &buf[..n]) {
                                set_err_ref(e.to_string());
                                return;
                            }
                            disk_budget = disk_budget.saturating_sub(n as u64);
                            written += n as u64;
                            rx_ref.fetch_add(n as u64, Ordering::Relaxed);
                        }
                        if !chunk_failed && written == expected_len {
                            ok = true;
                            break;
                        }
                        rx_ref.fetch_sub(written, Ordering::Relaxed);
                    }
                    if !ok {
                        set_err_ref(if last_err.is_empty() {
                            "Connection interrupted. Resume to continue downloading.".into()
                        } else {
                            last_err
                        });
                        return;
                    }
                    rec_ref.lock().unwrap().mark_complete(idx);
                    dirty_ref.fetch_add(1, Ordering::AcqRel);
                    if let Err(e) = flush_ref(false) {
                        set_err_ref(e);
                        return;
                    }
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }
        progress_done.store(true, Ordering::Release);
    });

    if fallback.load(Ordering::Acquire) {
        let f = file_lock.lock().unwrap();
        f.set_len(0)
            .map_err(|e| format!("Failed to reset partial download file: {e}"))?;
        *recovery = DownloadRecovery::new(
            job,
            &RemoteFile {
                name: recovery.file_name.clone(),
                size: Some(size),
                hash: recovery
                    .digest
                    .strip_prefix("sha256:")
                    .map(str::to_owned),
                git_blob: recovery.digest.strip_prefix("git:").map(str::to_owned),
            },
            size,
            &recovery.staging_name,
            recovery.staging_id,
            recovery.staging_parent,
            recovery.chunk_size,
            0,
        )?;
        save_recovery(&library.data_dir, recovery)?;
        return Ok(ParallelOutcome::FallbackSingle);
    }

    // Flush any remaining newly completed chunks to recovery metadata (data synced first!).
    let checkpoint_err = flush_checkpoint(true).err();
    *recovery = recovery_lock.into_inner().unwrap();
    let done_bytes = recovery.completed_bytes();

    if let Some(err) = first_err.into_inner().unwrap().or(checkpoint_err) {
        progress(library, &job.id, done_bytes, Some(size), 0);
        return Err(err);
    }

    if !recovery.missing_chunks().is_empty() {
        progress(library, &job.id, done_bytes, Some(size), 0);
        return Ok(ParallelOutcome::Paused);
    }

    progress(library, &job.id, size, Some(size), 0);
    Ok(ParallelOutcome::Done)
}

#[allow(clippy::too_many_arguments)]
fn prepare_recovery(
    library: &Library,
    job: &Download,
    expected: &RemoteFile,
    size: u64,
    staged_name: &str,
    staging_id: FileId,
    parent_id: FileId,
    file: &mut File,
    parallel_min_bytes: u64,
    chunk_size: u64,
) -> Result<DownloadRecovery, String> {
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if file_len > size {
        return Err(
            "The partial file is larger than the verified model. It was left untouched.".into(),
        );
    }

    if let Some(existing) = load_recovery(&library.data_dir, &job.id) {
        if existing.validate(
            job,
            expected,
            size,
            staged_name,
            staging_id,
            parent_id,
            file_len,
        ) {
            return Ok(existing);
        }
        // Invalid, corrupted, stale, or mismatched recovery metadata: never trust sparse bytes!
        remove_recovery(&library.data_dir, &job.id);
        file.set_len(0).map_err(|e| e.to_string())?;
        let fresh = DownloadRecovery::new(
            job,
            expected,
            size,
            staged_name,
            staging_id,
            parent_id,
            chunk_size,
            0,
        )?;
        save_recovery(&library.data_dir, &fresh)?;
        return Ok(fresh);
    }

    // No recovery file on disk.
    let safe_contiguous = if job.recovery_tracked {
        // Tracked download lost its recovery metadata (e.g. crash before first save or deleted file).
        // Never assume OS file length equals valid downloaded data!
        if file_len > 0 {
            file.set_len(0).map_err(|e| e.to_string())?;
        }
        0
    } else if file_len == 0 {
        0
    } else if size < parallel_min_bytes {
        // Legacy single-stream partial file: sequential writes only, safe to migrate directly.
        file_len.min(size)
    } else if job.received > 0 && job.received <= file_len && job.received <= size {
        // Legacy partial file with a persisted contiguous progress watermark.
        // If a crash left a sparse tail past `job.received`, truncate back to `job.received`.
        if file_len > job.received {
            file.set_len(job.received).map_err(|e| e.to_string())?;
        }
        job.received
    } else {
        // Legacy parallel partial file with no reliable contiguous watermark — fail safe to 0.
        file.set_len(0).map_err(|e| e.to_string())?;
        0
    };

    let fresh = DownloadRecovery::new(
        job,
        expected,
        size,
        staged_name,
        staging_id,
        parent_id,
        chunk_size,
        safe_contiguous,
    )?;
    save_recovery(&library.data_dir, &fresh)?;

    if !job.recovery_tracked {
        library.edit(|cat| {
            let j = cat.downloads.get_mut(&job.id).ok_or("Download removed.")?;
            j.recovery_tracked = true;
            Ok(())
        })?;
    }
    Ok(fresh)
}

fn transfer(library: &Library, job: &Download) -> Result<Option<String>, String> {
    if !still_running(library, job) {
        return Ok(None);
    }
    if !hub::allowed_file(&job.file.name) {
        return Err("Unsupported download file type.".into());
    }
    // A catalog or imported archive can describe a repository but cannot authorize file bytes.
    let expected = hub::verified_download_file(&job.repo, &job.revision, &job.file.name, &|| {
        still_running(library, job)
    })?;
    let url = hub::download_url(&job.repo, &job.revision, &job.file.name)?;
    let transport = HubTransport { url };
    transfer_with_transport(
        library,
        job,
        expected,
        &transport,
        PARALLEL_MIN_BYTES,
        PARALLEL_CHUNK_BYTES,
    )
}

fn transfer_with_transport(
    library: &Library,
    job: &Download,
    expected: RemoteFile,
    transport: &dyn DownloadTransport,
    parallel_min_bytes: u64,
    parallel_chunk_bytes: u64,
) -> Result<Option<String>, String> {
    let size = verified_size(&expected)?;
    if !still_running(library, job) {
        return Ok(None);
    }
    let (directory, filename) = destination(job, true)?;
    let output = path_key(&directory.path().join(filename));
    match directory.file(OsStr::new(filename), FileAccess::Read) {
        Ok(mut published) => {
            // Reuse an existing file if it passes full size, single-link, and cryptographic hash
            // verification (e.g. shared mmproj/dspark/config files from an earlier quant download).
            if verify_file(&mut published, &expected, size, || still_running(library, job))? {
                let _ = discard_partial(job);
                remove_recovery(&library.data_dir, &job.id);
                progress(library, &job.id, size, Some(size), 0);
                return Ok(Some(output));
            }
            return Err("A file already exists at the destination. It was left untouched.".into());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "The existing destination could not be verified: {error}"
            ))
        }
    }
    let parent_id = directory.id().map_err(|e| e.to_string())?;
    let (mut file, staged_name) = stage(library, job, &directory, expected.clone())?;
    let staging_id = file_id(&file).map_err(|e| e.to_string())?;
    // Re-read latest `recovery_tracked` & `received` after `stage()`.
    let live_job = library
        .inner
        .lock()
        .unwrap()
        .catalog
        .downloads
        .get(&job.id)
        .cloned()
        .unwrap_or_else(|| job.clone());
    let mut recovery = prepare_recovery(
        library,
        &live_job,
        &expected,
        size,
        &staged_name,
        staging_id,
        parent_id,
        &mut file,
        parallel_min_bytes,
        parallel_chunk_bytes,
    )?;

    let mut received = recovery.completed_bytes();
    let current_disk_len = file.metadata().map_err(|e| e.to_string())?.len();
    check_disk(&directory, size.saturating_sub(received))?;
    progress(library, &job.id, received, Some(size), 0);

    if received < size || (size == 0 && current_disk_len != 0) {
        if !still_running(library, job) {
            return Ok(None);
        }
        let mut used_parallel_done = false;
        let use_parallel =
            size >= parallel_min_bytes || recovery.has_gaps();
        if use_parallel && !recovery.missing_chunks().is_empty() {
            match download_parallel(
                library,
                job,
                &directory,
                &mut file,
                &mut recovery,
                transport,
                size,
            )? {
                ParallelOutcome::Done => {
                    received = size;
                    used_parallel_done = true;
                }
                ParallelOutcome::Paused => return Ok(None),
                ParallelOutcome::FallbackSingle => {
                    received = 0;
                }
            }
        }
        if !used_parallel_done && received < size {
            let mut single_offset = recovery.contiguous_bytes;
            let mut buffer = vec![0u8; 256 * 1024];
            let mut single_attempt = 0u32;
            let single_stop = AtomicBool::new(false);
            loop {
                if !still_running(library, job) {
                    progress(library, &job.id, single_offset, Some(size), 0);
                    return Ok(None);
                }
                if single_attempt > 0 {
                    let backoff_ms = match single_attempt {
                        1 => 350,
                        2 => 1000,
                        _ => 2500,
                    };
                    if !sleep_interruptible(
                        Duration::from_millis(backoff_ms),
                        &single_stop,
                        library,
                        job,
                    ) {
                        progress(library, &job.id, single_offset, Some(size), 0);
                        return Ok(None);
                    }
                }
                let mut reader = match transport.fetch_single(
                    (single_offset != 0).then_some(single_offset),
                    size,
                ) {
                    Ok(SingleResponse::Partial(r)) => r,
                    Ok(SingleResponse::Full(r)) => {
                        check_disk(&directory, size.saturating_sub(single_offset))?;
                        file.set_len(0).map_err(|e| e.to_string())?;
                        single_offset = 0;
                        recovery = DownloadRecovery::new(
                            &live_job,
                            &expected,
                            size,
                            &staged_name,
                            staging_id,
                            parent_id,
                            parallel_chunk_bytes,
                            0,
                        )?;
                        save_recovery(&library.data_dir, &recovery)?;
                        r
                    }
                    Err(e) => {
                        single_attempt += 1;
                        if single_attempt >= 3 {
                            return Err(e);
                        }
                        continue;
                    }
                };
                file.seek(SeekFrom::Start(single_offset))
                    .map_err(|e| e.to_string())?;
                received = single_offset;
                progress(library, &job.id, received, Some(size), 0);
                let mut tick = Instant::now();
                let mut last = received;
                let mut last_cp_bytes = received;
                let mut last_cp_at = Instant::now();
                let mut disk_budget = 0;
                let mut retry_err: Option<String> = None;
                loop {
                    if !still_running(library, job) {
                        file.sync_data().map_err(|e| e.to_string())?;
                        recovery.set_contiguous(received);
                        save_recovery(&library.data_dir, &recovery)?;
                        progress(library, &job.id, received, Some(size), 0);
                        return Ok(None);
                    }
                    let count = match reader.read(&mut buffer) {
                        Ok(c) => c,
                        Err(err) => {
                            file.sync_data().map_err(|e| e.to_string())?;
                            recovery.set_contiguous(received);
                            save_recovery(&library.data_dir, &recovery)?;
                            retry_err = Some(read_error_message(&err));
                            break;
                        }
                    };
                    if count == 0 {
                        break;
                    }
                    let new_count = received
                        .checked_add(count as u64)
                        .filter(|&count| count <= size)
                        .ok_or("The download exceeded its verified size.")?;
                    if disk_budget < count as u64 {
                        disk_budget = (8 * 1024 * 1024u64).min(size - received);
                        check_disk(&directory, disk_budget)?;
                    }
                    file.write_all(&buffer[..count])
                        .map_err(|e| e.to_string())?;
                    disk_budget -= count as u64;
                    received = new_count;
                    if received.saturating_sub(last_cp_bytes) >= RECOVERY_SINGLE_CHECKPOINT_BYTES
                        || (received > last_cp_bytes
                            && last_cp_at.elapsed() >= RECOVERY_CHECKPOINT_INTERVAL)
                    {
                        file.sync_data().map_err(|e| e.to_string())?;
                        recovery.set_contiguous(received);
                        save_recovery(&library.data_dir, &recovery)?;
                        last_cp_bytes = received;
                        last_cp_at = Instant::now();
                    }
                    if tick.elapsed() >= Duration::from_millis(500) {
                        let speed = ((received - last) as f64 / tick.elapsed().as_secs_f64()) as u64;
                        progress(library, &job.id, received, Some(size), speed);
                        tick = Instant::now();
                        last = received;
                    }
                }
                single_offset = received;
                if let Some(err) = retry_err {
                    single_attempt += 1;
                    if single_attempt >= 3 {
                        return Err(err);
                    }
                    continue;
                }
                if received != size {
                    file.sync_data().map_err(|e| e.to_string())?;
                    recovery.set_contiguous(received);
                    save_recovery(&library.data_dir, &recovery)?;
                    single_attempt += 1;
                    if single_attempt >= 3 {
                        return Err("The download ended early. Resume to continue downloading.".into());
                    }
                    continue;
                }
                break;
            }
        }
    }
    progress(library, &job.id, received, Some(size), 0);
    if !verify_file(&mut file, &expected, size, || still_running(library, job))? {
        remove_recovery(&library.data_dir, &job.id);
        file.set_len(0).map_err(|e| e.to_string())?;
        progress(library, &job.id, 0, Some(size), 0);
        return Err(
            "Downloaded content did not match the published digest. Resume to restart.".into(),
        );
    }
    file.sync_all().map_err(|e| e.to_string())?;
    let inner = library.inner.lock().unwrap();
    if !is_running(&inner.catalog, job) {
        return Ok(None);
    }
    directory
        .publish_file(&file, OsStr::new(&staged_name), OsStr::new(filename))
        .map_err(|e| format!("Could not publish the verified file: {e}"))?;
    drop(inner);
    remove_recovery(&library.data_dir, &job.id);
    Ok(Some(output))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_pinned_size_and_integrity_metadata() {
        let mut file = RemoteFile {
            size: Some(123),
            ..RemoteFile::default()
        };
        assert!(verified_size(&file).is_err());
        file.git_blob = Some("f".repeat(40));
        assert_eq!(verified_size(&file).unwrap(), 123);
        file.size = Some(MAX_GIT_BLOB_BYTES + 1);
        assert!(verified_size(&file).is_err());
        file.hash = Some("f".repeat(64));
        assert_eq!(verified_size(&file).unwrap(), MAX_GIT_BLOB_BYTES + 1);
        file.size = Some(MAX_FILE_BYTES + 1);
        assert!(verified_size(&file).is_err());
    }

    struct MockRangeTransport {
        payload: Arc<Vec<u8>>,
        /// Ranges requested (start, end)
        requested: Arc<Mutex<Vec<(u64, u64)>>>,
        /// Optional failure predicate: returns Err on matching chunk start offset
        fail_starts: Arc<Mutex<std::collections::HashSet<u64>>>,
        /// Count of non-failing chunks served so failing chunks can wait deterministically
        served_ok: Arc<AtomicUsize>,
        /// Minimum non-failing chunks to serve before returning failure (eliminates sleep flakiness)
        fail_after_ok: AtomicUsize,
        /// Simulate server ignoring Range header (returns 200 OK full body)
        force_fallback_full: AtomicBool,
    }

    impl MockRangeTransport {
        fn new(payload: Vec<u8>) -> Self {
            Self {
                payload: Arc::new(payload),
                requested: Arc::new(Mutex::new(Vec::new())),
                fail_starts: Arc::new(Mutex::new(std::collections::HashSet::new())),
                served_ok: Arc::new(AtomicUsize::new(0)),
                fail_after_ok: AtomicUsize::new(0),
                force_fallback_full: AtomicBool::new(false),
            }
        }
    }

    struct MockWorker {
        payload: Arc<Vec<u8>>,
        requested: Arc<Mutex<Vec<(u64, u64)>>>,
        fail_starts: Arc<Mutex<std::collections::HashSet<u64>>>,
        served_ok: Arc<AtomicUsize>,
        fail_after_ok: usize,
        force_fallback_full: bool,
    }

    impl RangeWorker for MockWorker {
        fn fetch_range(
            &mut self,
            start: u64,
            end: u64,
            expected_total: u64,
        ) -> Result<ChunkResponse, RangeFetchError> {
            assert_eq!(expected_total, self.payload.len() as u64);
            self.requested.lock().unwrap().push((start, end));
            if self.force_fallback_full {
                return Ok(ChunkResponse::FallbackFull);
            }
            if self.fail_starts.lock().unwrap().contains(&start) {
                let deadline = Instant::now() + Duration::from_secs(2);
                while self.served_ok.load(Ordering::Acquire) < self.fail_after_ok
                    && Instant::now() < deadline
                {
                    thread::sleep(Duration::from_millis(5));
                }
                // Give sibling workers a brief moment to finish writing their in-memory chunks to disk
                if self.fail_after_ok > 0 {
                    thread::sleep(Duration::from_millis(30));
                }
                return Err(RangeFetchError::Fatal(format!(
                    "Simulated network drop at offset {start}"
                )));
            }
            self.served_ok.fetch_add(1, Ordering::Release);
            let slice = self.payload[start as usize..=end as usize].to_vec();
            Ok(ChunkResponse::Partial(Box::new(io::Cursor::new(slice))))
        }
    }

    impl DownloadTransport for MockRangeTransport {
        fn open_worker(&self) -> Result<Box<dyn RangeWorker>, String> {
            Ok(Box::new(MockWorker {
                payload: Arc::clone(&self.payload),
                requested: Arc::clone(&self.requested),
                fail_starts: Arc::clone(&self.fail_starts),
                served_ok: Arc::clone(&self.served_ok),
                fail_after_ok: self.fail_after_ok.load(Ordering::Acquire),
                force_fallback_full: self.force_fallback_full.load(Ordering::Acquire),
            }))
        }

        fn fetch_single(
            &self,
            start: Option<u64>,
            expected_total: u64,
        ) -> Result<SingleResponse, String> {
            assert_eq!(expected_total, self.payload.len() as u64);
            match start {
                Some(s) if !self.force_fallback_full.load(Ordering::Acquire) => {
                    Ok(SingleResponse::Partial(Box::new(io::Cursor::new(
                        self.payload[s as usize..].to_vec(),
                    ))))
                }
                _ => Ok(SingleResponse::Full(Box::new(io::Cursor::new(
                    (*self.payload).clone(),
                )))),
            }
        }
    }

    fn synthetic_payload(len: usize, seed: u8) -> (Vec<u8>, RemoteFile) {
        let mut data = vec![0u8; len];
        for (i, b) in data.iter_mut().enumerate() {
            // Non-zero deterministic pattern so any unwritten zero hole fails SHA-256!
            *b = ((i.wrapping_mul(31).wrapping_add(seed as usize)) % 251 + 1) as u8;
        }
        let sha = format!("{:x}", Sha256::digest(&data));
        let remote = RemoteFile {
            name: "model-Q4_K_M.gguf".into(),
            size: Some(len as u64),
            hash: Some(sha),
            git_blob: None,
        };
        (data, remote)
    }

    fn setup_download_job(
        temp: &crate::verification::TestDirectory,
        remote: &RemoteFile,
    ) -> (Arc<Library>, Download) {
        let data_dir = temp.0.join("profile");
        let root_dir = temp.0.join("models");
        fs::create_dir_all(&root_dir).unwrap();
        let library = Library::open(data_dir).unwrap();
        let dir = Directory::open(&root_dir).unwrap();
        let root_id = dir.id().unwrap();
        let root_key = path_key(dir.path());
        let rev = "a".repeat(40);
        let id = format!(
            "{:x}",
            Sha256::digest(format!("{root_key}\n{rev}\n{}", remote.name).as_bytes())
        );
        let job = Download {
            id: id.clone(),
            repo: "Owner/Model".into(),
            revision: rev,
            file: remote.clone(),
            root: root_key.clone(),
            root_id: Some(root_id),
            state: "running".into(),
            total: remote.size,
            ..Download::default()
        };
        library
            .edit(|cat| {
                cat.roots.push(crate::model::Root {
                    path: root_key,
                    issue: None,
                    skipped: 0,
                    identity: Some(root_id),
                });
                cat.downloads.insert(id, job.clone());
                Ok(())
            })
            .unwrap();
        (library, job)
    }

    #[test]
    fn large_shard_batch_is_atomic_and_idempotent() {
        let tmp = crate::verification::TestDirectory::new();
        let (_, file) = synthetic_payload(1024, 7);
        let (lib, job) = setup_download_job(&tmp, &file);
        // Fill both worker slots so the test never opens a network connection.
        lib.workers.lock().unwrap().extend(["busy-a".into(), "busy-b".into()]);
        let names: Vec<_> = (1..=512).map(|i| format!("model-{i:05}-of-00512.safetensors")).collect();
        lib.edit(|cat| {
            cat.cards.insert(job.repo.clone(), crate::model::Card {
                id: job.repo.clone(), revision: job.revision.clone(),
                related: names.iter().map(|n| RemoteFile { name: n.clone(), ..file.clone() }).collect(),
                ..Default::default()
            });
            Ok(())
        }).unwrap();
        let submit = |files| enqueue(&lib, job.repo.clone(), files, job.root.clone());
        assert!(submit(vec![names[0].clone(); 513]).is_err());
        assert_eq!(submit(names.clone()).unwrap(), 512);
        assert_eq!(submit(names).unwrap(), 0);
    }

    #[test]
    #[ignore = "public Hugging Face integration, no credentials"]
    fn public_hub_verified_download() {
        assert!(!hub::has_token());
        let repo = "hf-internal-testing/tiny-random-LlamaForCausalLM";
        let (rev, files) = hub::list_repo_files(repo).unwrap();
        for name in ["config.json", "model.safetensors"] {
            let remote = files.iter().find(|f| f.name == name).unwrap();
            assert!(remote.size.unwrap() < 4 * 1024 * 1024);
            let tmp = crate::verification::TestDirectory::new();
            let (lib, mut job) = setup_download_job(&tmp, remote);
            job.repo = repo.into();
            job.revision = rev.clone();
            lib.edit(|c| { c.downloads.insert(job.id.clone(), job.clone()); Ok(()) }).unwrap();
            if name.ends_with(".json") {
                let path = transfer(&lib, &job).unwrap().unwrap();
                assert_eq!(fs::metadata(path).unwrap().len(), remote.size.unwrap());
                continue;
            }
            let expected = hub::verified_download_file(repo, &rev, name, &|| true).unwrap();
            let transport = HubTransport { url: hub::download_url(repo, &rev, name).unwrap() };
            let path = transfer_with_transport(&lib, &job, expected, &transport, 1, 1024 * 1024)
                .unwrap().unwrap();
            let store = llma::store::PackStore::open(tmp.0.join("store")).unwrap();
            let input = llma::store::ArchiveInput {
                model_id: "tiny".into(), title: "tiny".into(), source_root: String::new(),
                source_repo: None,
                files: vec![(PathBuf::from(&path), name.into())],
            };
            let result = store.archive_model(&input, llma::format::CompressionMode::Balanced, None, |_| {}).unwrap();
            let files = store.restore_model(&result.model_id, tmp.0.join("restored"), false, None, |_| {}).unwrap();
            assert_eq!(fs::read(&files[0]).unwrap(), fs::read(path).unwrap());
            eprintln!("Real SafeTensors roundtrip {} bytes, {} new bytes", result.original_bytes, result.new_physical_bytes);
        }
    }

    fn reload_job(library: &Library, id: &str) -> Download {
        library
            .inner
            .lock()
            .unwrap()
            .catalog
            .downloads
            .get(id)
            .unwrap()
            .clone()
    }

    #[test]
    fn parallel_recovery_handles_missing_first_middle_and_final_chunks_individually() {
        use crate::verification::TestDirectory;
        let chunk_sz: u64 = 64 * 1024; // 64 KiB test chunks
        let total_len: usize = (chunk_sz as usize) * 8 + 12345; // 9 chunks (uneven final chunk)
        let (payload, remote) = synthetic_payload(total_len, 7);

        for (label, missing_indices) in [
            ("missing_first", vec![0usize]),
            ("missing_middle", vec![2usize, 5usize]),
            ("missing_final", vec![8usize]),
        ] {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            let parent_id = dest_dir.id().unwrap();

            // Pre-create staging file containing ONLY the non-missing chunks (leaving zero holes!)
            let (mut stage_file, staged_name) =
                stage(&library, &job, &dest_dir, remote.clone()).unwrap();
            let staging_id = file_id(&stage_file).unwrap();
            let mut rec = DownloadRecovery::new(
                &job,
                &remote,
                total_len as u64,
                &staged_name,
                staging_id,
                parent_id,
                chunk_sz,
                0,
            )
            .unwrap();
            let file_mutex = Mutex::new(&mut stage_file);
            for idx in 0..rec.chunk_count {
                if !missing_indices.contains(&idx) {
                    let (start, end) = rec.chunk_bounds(idx);
                    write_all_at(&file_mutex, start, &payload[start as usize..=end as usize])
                        .unwrap();
                    rec.mark_complete(idx);
                }
            }
            file_mutex.lock().unwrap().sync_all().unwrap();
            let _ = file_mutex;
            drop(stage_file);
            save_recovery(&library.data_dir, &rec).unwrap();

            // Resume via transfer_with_transport: MUST fetch ONLY the missing chunks and pass SHA-256!
            let transport = MockRangeTransport::new(payload.clone());
            let live = reload_job(&library, &job.id);
            let out = transfer_with_transport(
                &library,
                &live,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap()
            .expect("Expected completed path");

            let reqs = transport.requested.lock().unwrap();
            let expected_reqs: Vec<(u64, u64)> = missing_indices
                .iter()
                .map(|&i| rec.chunk_bounds(i))
                .collect();
            let mut actual_sorted = reqs.clone();
            actual_sorted.sort();
            assert_eq!(
                actual_sorted, expected_reqs,
                "Case {label} fetched unexpected ranges"
            );
            assert_eq!(fs::read(dest_dir.path().join(filename)).unwrap(), payload);
            assert!(!recovery_path(&library.data_dir, &job.id).exists());
            assert!(out.ends_with(filename));
        }
    }

    #[test]
    fn parallel_recovery_handles_out_of_order_crash_repeated_interrupts_and_corrupt_metadata() {
        use crate::verification::TestDirectory;
        let chunk_sz: u64 = 64 * 1024;
        let total_len: usize = (chunk_sz as usize) * 8; // 8 chunks
        let (payload, remote) = synthetic_payload(total_len, 19);

        // 1. Out-of-order completion + repeated interruption and resumption
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let transport = MockRangeTransport::new(payload.clone());
            // Wait until >= 4 healthy chunks are served out-of-order BEFORE chunks 0 & 3 fail!
            transport.fail_after_ok.store(4, Ordering::Release);
            transport.fail_starts.lock().unwrap().insert(0);
            transport.fail_starts.lock().unwrap().insert(chunk_sz * 3);

            let err = transfer_with_transport(
                &library,
                &job,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap_err();
            assert!(err.contains("Simulated network drop"));

            // Pass 2: unblock chunk 0, fail chunk 3 -> should NOT re-fetch already-completed chunks!
            let rec_after_1 = load_recovery(&library.data_dir, &job.id).unwrap();
            assert!(
                rec_after_1.completed_bytes() > 0,
                "Expected out-of-order completed chunks to be preserved"
            );
            transport.requested.lock().unwrap().clear();
            transport.served_ok.store(0, Ordering::Release);
            transport.fail_after_ok.store(1, Ordering::Release);
            transport.fail_starts.lock().unwrap().remove(&0);
            let live = reload_job(&library, &job.id);
            let err2 = transfer_with_transport(
                &library,
                &live,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap_err();
            assert!(err2.contains("Simulated network drop"));

            // Pass 3: unblock chunk 3 -> finishes cleanly and matches SHA-256!
            transport.fail_starts.lock().unwrap().clear();
            let live2 = reload_job(&library, &job.id);
            let done = transfer_with_transport(
                &library,
                &live2,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap();
            assert!(done.is_some());
            let (dest_dir, filename) = destination(&live2, false).unwrap();
            assert_eq!(fs::read(dest_dir.path().join(filename)).unwrap(), payload);
        }

        // 2. Simulated abrupt crash (sparse file written at chunk 5 with chunk 0..4 all zeros,
        //    AND interrupted recovery metadata update leaving truncated JSON + leftover .tmp file)
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            let (mut stage_file, _staged_name) =
                stage(&library, &job, &dest_dir, remote.clone()).unwrap();
            // Simulate abrupt kill after chunk 5 wrote out-of-order (OS file len = 6 * chunk_sz,
            // chunks 0..5 are unwritten zero holes!)
            let file_mutex = Mutex::new(&mut stage_file);
            let c5_start = chunk_sz * 5;
            write_all_at(
                &file_mutex,
                c5_start,
                &payload[c5_start as usize..(c5_start + chunk_sz) as usize],
            )
            .unwrap();
            let _ = file_mutex;
            drop(stage_file);

            // Corrupt the recovery JSON (simulating interrupted/damaged metadata) + leave stray .tmp
            let rec_dir = recovery_dir(&library.data_dir);
            fs::create_dir_all(&rec_dir).unwrap();
            fs::write(recovery_path(&library.data_dir, &job.id), b"{corrupt json").unwrap();
            fs::write(rec_dir.join("stray.tmp"), b"half-written").unwrap();

            // Resume MUST detect invalid metadata, NOT trust sparse EOF, re-download cleanly & pass SHA-256!
            let transport = MockRangeTransport::new(payload.clone());
            let live = reload_job(&library, &job.id);
            let done = transfer_with_transport(
                &library,
                &live,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap();
            assert!(done.is_some());
            assert_eq!(fs::read(dest_dir.path().join(filename)).unwrap(), payload);
        }
    }

    #[test]
    fn parallel_recovery_handles_remote_change_existing_complete_and_legacy_partials() {
        use crate::verification::TestDirectory;
        let chunk_sz: u64 = 64 * 1024;
        let total_len: usize = (chunk_sz as usize) * 6;
        let (payload, remote) = synthetic_payload(total_len, 42);

        // 1. Remote file changes between sessions -> refuses to mix chunks from old & new remote file
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, _) = destination(&job, true).unwrap();
            let (_stage_file, _) = stage(&library, &job, &dest_dir, remote.clone()).unwrap();
            let mut changed_remote = remote.clone();
            changed_remote.hash = Some("1".repeat(64));
            let transport = MockRangeTransport::new(payload.clone());
            let live = reload_job(&library, &job.id);
            let err = transfer_with_transport(
                &library,
                &live,
                changed_remote,
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap_err();
            assert!(err.contains("pinned metadata changed"));
        }

        // 2. Existing valid completed destination is never replaced by an incomplete download
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            fs::write(dest_dir.path().join(filename), b"existing valid user model").unwrap();
            let transport = MockRangeTransport::new(payload.clone());
            let err = transfer_with_transport(
                &library,
                &job,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap_err();
            assert!(err.contains("already exists"));
            assert_eq!(
                fs::read(dest_dir.path().join(filename)).unwrap(),
                b"existing valid user model"
            );
        }

        // 3. Backward compatibility: legacy crashed parallel partial file (`recovery_tracked == false`,
        //    sparse hole below EOF) MUST NOT trust EOF, truncates safely to `job.received` and succeeds!
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            let (mut stage_file, _staged_name) =
                stage(&library, &job, &dest_dir, remote.clone()).unwrap();
            // Write valid chunk 0 (simulating previous graceful pause at 1 chunk = 64 KiB)
            // PLUS out-of-order chunk 4 (simulating legacy crash leaving zero holes at chunks 1..3!)
            let file_mutex = Mutex::new(&mut stage_file);
            write_all_at(&file_mutex, 0, &payload[0..chunk_sz as usize]).unwrap();
            let c4 = chunk_sz * 4;
            write_all_at(&file_mutex, c4, &payload[c4 as usize..(c4 + chunk_sz) as usize]).unwrap();
            let _ = file_mutex;
            drop(stage_file);

            // Simulate legacy catalog entry (`recovery_tracked = false`, `received = chunk_sz`, no recovery file)
            library
                .edit(|cat| {
                    let j = cat.downloads.get_mut(&job.id).unwrap();
                    j.recovery_tracked = false;
                    j.received = chunk_sz;
                    Ok(())
                })
                .unwrap();

            let transport = MockRangeTransport::new(payload.clone());
            let live = reload_job(&library, &job.id);
            let done = transfer_with_transport(
                &library,
                &live,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap();
            assert!(done.is_some());
            // Chunk 0 (already valid in `job.received`) should NOT be re-downloaded!
            let reqs = transport.requested.lock().unwrap();
            assert!(
                !reqs.iter().any(|&(s, _)| s == 0),
                "Legacy verified prefix chunk 0 was needlessly re-downloaded"
            );
            // Chunks 1..5 MUST be downloaded (overwriting zero holes!) and pass SHA-256!
            assert_eq!(fs::read(dest_dir.path().join(filename)).unwrap(), payload);
        }

        // 4. Final SHA-256 mismatch detection (corrupted data on disk before verify) resets cleanly
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            let mut bad_payload = payload.clone();
            bad_payload[chunk_sz as usize + 7] ^= 0xFF; // flip 1 byte in chunk 1
            let transport = MockRangeTransport::new(bad_payload);
            let err = transfer_with_transport(
                &library,
                &job,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap_err();
            assert!(err.contains("did not match the published digest"));
            assert!(!dest_dir.path().join(filename).exists());
            assert!(!recovery_path(&library.data_dir, &job.id).exists());
        }

        // 5. Fallback to single-stream when server returns 200 OK instead of 206 Partial Content
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            let transport = MockRangeTransport::new(payload.clone());
            transport.force_fallback_full.store(true, Ordering::Release);
            let done = transfer_with_transport(
                &library,
                &job,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap();
            assert!(done.is_some());
            assert_eq!(fs::read(dest_dir.path().join(filename)).unwrap(), payload);
        }

        // 6. Regression for L-4: reusing an already-complete destination cleans up any prior .partial file
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let (dest_dir, filename) = destination(&job, true).unwrap();
            let (stage_file, staged_name) =
                stage(&library, &job, &dest_dir, remote.clone()).unwrap();
            drop(stage_file);
            assert!(dest_dir.path().join(&staged_name).is_file());
            // Destination is completed externally with matching verified bytes
            fs::write(dest_dir.path().join(filename), &payload).unwrap();
            let transport = MockRangeTransport::new(payload.clone());
            let live = reload_job(&library, &job.id);
            let done = transfer_with_transport(
                &library,
                &live,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap();
            assert!(done.is_some());
            assert!(
                !dest_dir.path().join(&staged_name).exists(),
                "Orphaned .partial file should be removed when reusing verified destination"
            );
        }
    }

    #[test]
    fn stalled_download_retries_on_timeout_and_pauses_responsively() {
        use crate::verification::TestDirectory;

        struct StallingReader {
            data: Vec<u8>,
            pos: usize,
            stall_at: usize,
        }
        impl Read for StallingReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.stall_at {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "simulated socket read timeout",
                    ));
                }
                let avail = (self.stall_at - self.pos).min(buf.len());
                buf[..avail].copy_from_slice(&self.data[self.pos..self.pos + avail]);
                self.pos += avail;
                Ok(avail)
            }
        }

        struct StallTransport {
            payload: Arc<Vec<u8>>,
            attempts: Arc<AtomicUsize>,
            succeed_on_attempt: usize,
        }
        struct StallWorker {
            payload: Arc<Vec<u8>>,
            attempts: Arc<AtomicUsize>,
            succeed_on_attempt: usize,
        }
        impl RangeWorker for StallWorker {
            fn fetch_range(
                &mut self,
                start: u64,
                end: u64,
                _expected_total: u64,
            ) -> Result<ChunkResponse, RangeFetchError> {
                let n = self.attempts.fetch_add(1, Ordering::AcqRel) + 1;
                let slice = self.payload[start as usize..=end as usize].to_vec();
                if start == 0 && n < self.succeed_on_attempt {
                    Ok(ChunkResponse::Partial(Box::new(StallingReader {
                        data: slice,
                        pos: 0,
                        stall_at: 4096,
                    })))
                } else {
                    Ok(ChunkResponse::Partial(Box::new(io::Cursor::new(slice))))
                }
            }
        }
        impl DownloadTransport for StallTransport {
            fn open_worker(&self) -> Result<Box<dyn RangeWorker>, String> {
                Ok(Box::new(StallWorker {
                    payload: Arc::clone(&self.payload),
                    attempts: Arc::clone(&self.attempts),
                    succeed_on_attempt: self.succeed_on_attempt,
                }))
            }
            fn fetch_single(
                &self,
                start: Option<u64>,
                _expected_total: u64,
            ) -> Result<SingleResponse, String> {
                let s = start.unwrap_or(0) as usize;
                let n = self.attempts.fetch_add(1, Ordering::AcqRel) + 1;
                if n < self.succeed_on_attempt {
                    Ok(SingleResponse::Partial(Box::new(StallingReader {
                        data: self.payload[s..].to_vec(),
                        pos: 0,
                        stall_at: 4096.min(self.payload.len() - s),
                    })))
                } else if start.is_some() {
                    Ok(SingleResponse::Partial(Box::new(io::Cursor::new(
                        self.payload[s..].to_vec(),
                    ))))
                } else {
                    Ok(SingleResponse::Full(Box::new(io::Cursor::new(
                        (*self.payload).clone(),
                    ))))
                }
            }
        }

        // 1. Transient stall on attempt 1 recovers cleanly on retry and passes SHA-256!
        let chunk_sz: u64 = 64 * 1024;
        let (payload, remote) = synthetic_payload((chunk_sz as usize) * 4, 55);
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let transport = StallTransport {
                payload: Arc::clone(&Arc::new(payload.clone())),
                attempts: Arc::new(AtomicUsize::new(0)),
                succeed_on_attempt: 2,
            };
            let done = transfer_with_transport(
                &library,
                &job,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap();
            assert!(done.is_some());
            let (dest_dir, filename) = destination(&job, false).unwrap();
            assert_eq!(fs::read(dest_dir.path().join(filename)).unwrap(), payload);
        }

        // 2. Persistent stall fails with clear "stalled" message within bounded retries (never hangs)
        {
            let temp = TestDirectory::new();
            let (library, job) = setup_download_job(&temp, &remote);
            let transport = StallTransport {
                payload: Arc::new(payload.clone()),
                attempts: Arc::new(AtomicUsize::new(0)),
                succeed_on_attempt: 99,
            };
            let t0 = Instant::now();
            let err = transfer_with_transport(
                &library,
                &job,
                remote.clone(),
                &transport,
                chunk_sz * 2,
                chunk_sz,
            )
            .unwrap_err();
            assert!(
                err.to_ascii_lowercase().contains("stalled"),
                "Expected stalled error message, got: {err:?}"
            );
            assert!(t0.elapsed() < Duration::from_secs(5));
        }
    }
}
#[test]
fn removing_download_history_only_discards_verified_partial_files() {
    use crate::verification::TestDirectory;
    let temp = TestDirectory::new();
    let library = Library::open(temp.0.join("profile")).unwrap();
    let root = Directory::open(&temp.0).unwrap();
    let mut job = Download {
        id: "partial".into(),
        repo: "Owner/Model".into(),
        root: path_key(&temp.0),
        root_id: Some(root.id().unwrap()),
        state: "paused".into(),
        file: RemoteFile {
            name: "model.gguf".into(),
            ..RemoteFile::default()
        },
        ..Download::default()
    };
    let (directory, filename) = destination(&job, true).unwrap();
    let complete = directory.path().join(filename);
    std::fs::write(&complete, b"retained").unwrap();
    let partial = ".loadedllm-11111111111111111111111111111111.partial";
    let stage = directory
        .file(OsStr::new(partial), FileAccess::CreateStage)
        .unwrap();
    job.staging_name = Some(partial.into());
    job.staging_id = Some(file_id(&stage).unwrap());
    job.staging_parent = Some(directory.id().unwrap());
    drop(stage);
    library
        .edit(|cat| {
            cat.downloads.insert(job.id.clone(), job.clone());
            cat.downloads.insert(
                "complete".into(),
                Download {
                    id: "complete".into(),
                    state: "complete".into(),
                    local_path: Some(path_key(&complete)),
                    ..job.clone()
                },
            );
            Ok(())
        })
        .unwrap();
    remove(&library, &["partial".into(), "complete".into()], false).unwrap();
    assert!(library
        .inner
        .lock()
        .unwrap()
        .catalog
        .downloads
        .contains_key("partial"));
    assert!(directory.path().join(partial).is_file());
    remove(&library, &["partial".into()], true).unwrap();
    assert!(library.inner.lock().unwrap().catalog.downloads.is_empty());
    assert!(!directory.path().join(partial).exists());
    assert_eq!(std::fs::read(&complete).unwrap(), b"retained");

    let locked = directory
        .file(OsStr::new(partial), FileAccess::CreateStage)
        .unwrap();
    job.staging_id = Some(file_id(&locked).unwrap());
    library
        .edit(|cat| {
            cat.downloads.insert(job.id.clone(), job);
            Ok(())
        })
        .unwrap();
    remove(&library, &["partial".into()], true).unwrap();
    assert!(library.inner.lock().unwrap().catalog.downloads.is_empty());
    drop(locked);
    assert!(directory.path().join(partial).is_file());
}

#[test]
fn redownload_requeues_completed_entry_when_file_deleted_from_disk() {
    let temp = crate::verification::TestDirectory::new();
    let library = Library::open(temp.0.join("profile")).unwrap();
    let root_dir = temp.0.join("models");
    fs::create_dir_all(&root_dir).unwrap();
    let root = Directory::open(&root_dir).unwrap();
    let root_id = root.id().unwrap();
    let root_key = path_key(root.path());
    let repo = "Owner/Model".to_owned();
    let revision = "b".repeat(40);
    let remote = RemoteFile {
        name: "model-Q4_K_M.gguf".into(),
        size: Some(64),
        hash: Some("a".repeat(64)),
        git_blob: None,
    };
    let key = format!("{root_key}\n{root_id:?}\n{repo}\n{revision}\n{}", remote.name);
    let id = format!("{:x}", Sha256::digest(key));

    // Occupy worker slots so enqueue never touches the network.
    library
        .workers
        .lock()
        .unwrap()
        .extend(["busy-1".into(), "busy-2".into()]);

    let local_file = root_dir
        .join("Hugging Face")
        .join("Owner")
        .join("Model")
        .join("model-Q4_K_M.gguf");
    fs::create_dir_all(local_file.parent().unwrap()).unwrap();
    fs::write(&local_file, b"existing model").unwrap();

    library
        .edit(|cat| {
            cat.roots.push(crate::model::Root {
                path: root_key.clone(),
                issue: None,
                skipped: 0,
                identity: Some(root_id),
            });
            cat.cards.insert(
                repo.clone(),
                crate::model::Card {
                    id: repo.clone(),
                    revision: revision.clone(),
                    related: vec![remote.clone()],
                    ..Default::default()
                },
            );
            cat.downloads.insert(
                id.clone(),
                Download {
                    id: id.clone(),
                    repo: repo.clone(),
                    revision: revision.clone(),
                    file: remote.clone(),
                    root: root_key.clone(),
                    root_id: Some(root_id),
                    state: "complete".into(),
                    local_path: Some(path_key(&local_file)),
                    ..Download::default()
                },
            );
            Ok(())
        })
        .unwrap();

    // While file still exists on disk, re-queuing is a no-op.
    assert_eq!(
        enqueue(&library, repo.clone(), vec![remote.name.clone()], root_key.clone()).unwrap(),
        0
    );

    // Once user deletes the model from disk, re-queuing replaces the stale completed entry.
    fs::remove_file(&local_file).unwrap();
    assert_eq!(
        enqueue(&library, repo, vec![remote.name], root_key).unwrap(),
        1
    );
    let state = library
        .inner
        .lock()
        .unwrap()
        .catalog
        .downloads
        .get(&id)
        .unwrap()
        .state
        .clone();
    assert_eq!(state, "queued");
}
