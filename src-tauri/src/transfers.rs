use crate::{
    hub,
    library::Library,
    model::{path_key, valid_repo, Download, RemoteFile},
    scanner,
    secure_fs::{self, file_id, Directory, FileAccess},
};
use reqwest::StatusCode;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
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

pub fn validate_segment(name: &str) -> Result<(), String> {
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
    if selection.is_empty() || selection.len() > 100 {
        return Err("Select between 1 and 100 repository files.".into());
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
        if cat
            .downloads
            .values()
            .filter(|job| job.state != "complete")
            .count()
            + selection.len()
            > 200
        {
            return Err("The download queue supports up to 200 pending files.".into());
        }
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
            if cat.downloads.contains_key(&id) || entries.iter().any(|job: &Download| job.id == id)
            {
                continue;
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

fn verify_file(file: &mut File, expected: &RemoteFile, size: u64) -> Result<bool, String> {
    if file.metadata().map_err(|e| e.to_string())?.len() != size {
        return Ok(false);
    }
    secure_fs::require_single_link(file).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    if let Some(digest) = &expected.hash {
        let actual = scanner::sha256(file).map_err(|e| e.to_string())?;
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

/// Download `[base_offset, size)` using up to `PARALLEL_STREAMS` concurrent HTTP Range workers
/// pulling 16 MiB chunks in order. On pause/cancel/error, truncates the staging file to the
/// highest contiguous completed chunk boundary so resume is 100% lossless and safe.
fn download_parallel(
    library: &Library,
    job: &Download,
    directory: &Directory,
    file: &mut File,
    base_offset: u64,
    size: u64,
) -> Result<ParallelOutcome, String> {
    let remaining = size.saturating_sub(base_offset);
    let num_chunks = remaining.div_ceil(PARALLEL_CHUNK_BYTES) as usize;
    if num_chunks < 2 {
        return Ok(ParallelOutcome::FallbackSingle);
    }
    let url = hub::download_url(&job.repo, &job.revision, &job.file.name)?;
    let workers = PARALLEL_STREAMS.min(num_chunks);
    let next_chunk = AtomicUsize::new(0);
    let total_received = AtomicU64::new(base_offset);
    let stop = AtomicBool::new(false);
    let fallback = AtomicBool::new(false);
    let completed = Mutex::new(vec![false; num_chunks]);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let file_lock = Mutex::new(file);

    let set_err = |msg: String| {
        stop.store(true, Ordering::Relaxed);
        let mut g = first_err.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
    };

    let progress_done = AtomicBool::new(false);
    thread::scope(|scope| {
        // Progress reporter thread: updates speed/received every 500ms while workers stream
        let p_done_ref = &progress_done;
        let stop_ref = &stop;
        let rx_ref = &total_received;
        scope.spawn(move || {
            let mut tick = Instant::now();
            let mut last = base_offset;
            let mut smooth_speed = 0.0f64;
            while !p_done_ref.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(200));
                if !still_running(library, job) {
                    stop_ref.store(true, Ordering::Relaxed);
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
            let url_clone = url.clone();
            let next_ref = &next_chunk;
            let rx_ref = &total_received;
            let stop_ref = &stop;
            let fallback_ref = &fallback;
            let completed_ref = &completed;
            let file_ref = &file_lock;
            let set_err_ref = &set_err;
            handles.push(scope.spawn(move || {
                let client = match hub::client() {
                    Ok(c) => c,
                    Err(e) => {
                        set_err_ref(e);
                        return;
                    }
                };
                let mut buf = vec![0u8; 256 * 1024];
                loop {
                    if stop_ref.load(Ordering::Relaxed) || !still_running(library, job) {
                        stop_ref.store(true, Ordering::Relaxed);
                        return;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= num_chunks {
                        return;
                    }
                    let start = base_offset + (idx as u64) * PARALLEL_CHUNK_BYTES;
                    let end = (start + PARALLEL_CHUNK_BYTES - 1).min(size - 1);
                    let expected_len = end - start + 1;

                    let mut ok = false;
                    let mut last_err = String::new();
                    for attempt in 0..3 {
                        if stop_ref.load(Ordering::Relaxed) || !still_running(library, job) {
                            stop_ref.store(true, Ordering::Relaxed);
                            return;
                        }
                        if attempt > 0 {
                            thread::sleep(Duration::from_millis(350 * attempt as u64));
                        }
                        let mut resp = match hub::get_range(
                            &client,
                            url_clone.clone(),
                            Some(Duration::from_secs(60 * 60)),
                            start,
                            end,
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                last_err = e;
                                continue;
                            }
                        };
                        if resp
                            .headers()
                            .get("content-encoding")
                            .is_some_and(|value| value.as_bytes() != b"identity")
                        {
                            set_err_ref("Unexpected content encoding in the model download.".into());
                            return;
                        }
                        if resp.status() == StatusCode::OK {
                            // Server ignored Range header; fall back cleanly to single-stream
                            fallback_ref.store(true, Ordering::Relaxed);
                            stop_ref.store(true, Ordering::Relaxed);
                            return;
                        }
                        if resp.status() != StatusCode::PARTIAL_CONTENT {
                            last_err = hub::response_error(&resp);
                            if resp.status().as_u16() == 401
                                || resp.status().as_u16() == 403
                                || resp.status().as_u16() == 404
                            {
                                set_err_ref(last_err);
                                return;
                            }
                            continue;
                        }
                        if let Err(e) = range_chunk(&resp, start, end, size) {
                            set_err_ref(e);
                            return;
                        }

                        let mut written = 0u64;
                        let mut chunk_failed = false;
                        while written < expected_len {
                            if stop_ref.load(Ordering::Relaxed) || !still_running(library, job) {
                                stop_ref.store(true, Ordering::Relaxed);
                                // Roll back partial chunk bytes from the progress counter
                                rx_ref.fetch_sub(written, Ordering::Relaxed);
                                return;
                            }
                            let max_read = (expected_len - written).min(buf.len() as u64) as usize;
                            let n = match resp.read(&mut buf[..max_read]) {
                                Ok(0) => {
                                    last_err =
                                        "Connection interrupted. Resume to continue downloading."
                                            .into();
                                    chunk_failed = true;
                                    break;
                                }
                                Ok(n) => n,
                                Err(_) => {
                                    last_err =
                                        "Connection interrupted. Resume to continue downloading."
                                            .into();
                                    chunk_failed = true;
                                    break;
                                }
                            };
                            if let Err(e) = check_disk(directory, expected_len.saturating_sub(written)) {
                                set_err_ref(e);
                                return;
                            }
                            if let Err(e) = write_all_at(file_ref, start + written, &buf[..n]) {
                                set_err_ref(e.to_string());
                                return;
                            }
                            written += n as u64;
                            rx_ref.fetch_add(n as u64, Ordering::Relaxed);
                        }
                        if !chunk_failed && written == expected_len {
                            ok = true;
                            break;
                        }
                        // Roll back bytes from the failed attempt before retrying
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
                    completed_ref.lock().unwrap()[idx] = true;
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }
        progress_done.store(true, Ordering::Relaxed);
    });

    if fallback.load(Ordering::Relaxed) {
        let f = file_lock.lock().unwrap();
        f.set_len(base_offset)
            .map_err(|e| format!("Failed to reset partial download file: {e}"))?;
        return Ok(ParallelOutcome::FallbackSingle);
    }

    let done_vec = completed.into_inner().unwrap();
    let contiguous_chunks = done_vec.iter().take_while(|&&d| d).count();
    let contiguous_bytes = (base_offset + (contiguous_chunks as u64) * PARALLEL_CHUNK_BYTES).min(size);

    if let Some(err) = first_err.into_inner().unwrap() {
        let f = file_lock.lock().unwrap();
        if let Err(te) = f.set_len(contiguous_bytes) {
            return Err(format!("{err} (also failed to truncate partial file: {te})"));
        }
        progress(library, &job.id, contiguous_bytes, Some(size), 0);
        return Err(err);
    }

    if contiguous_chunks < num_chunks {
        // Paused or cancelled mid-download: truncate cleanly to the verified contiguous prefix
        let f = file_lock.lock().unwrap();
        f.set_len(contiguous_bytes)
            .map_err(|e| format!("Failed to truncate partial download file: {e}"))?;
        progress(library, &job.id, contiguous_bytes, Some(size), 0);
        return Ok(ParallelOutcome::Paused);
    }

    progress(library, &job.id, size, Some(size), 0);
    Ok(ParallelOutcome::Done)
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
            if verify_file(&mut published, &expected, size)? {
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
    let (mut file, staged_name) = stage(library, job, &directory, expected.clone())?;
    let mut received = file.metadata().map_err(|e| e.to_string())?.len();
    if received > size {
        return Err(
            "The partial file is larger than the verified model. It was left untouched.".into(),
        );
    }
    check_disk(&directory, size - received)?;
    if received < size || received == 0 {
        if !still_running(library, job) {
            return Ok(None);
        }
        let mut used_parallel_done = false;
        if size.saturating_sub(received) >= PARALLEL_MIN_BYTES {
            match download_parallel(library, job, &directory, &mut file, received, size)? {
                ParallelOutcome::Done => {
                    received = size;
                    used_parallel_done = true;
                }
                ParallelOutcome::Paused => return Ok(None),
                ParallelOutcome::FallbackSingle => {}
            }
        }
        if !used_parallel_done {
            let client = hub::client()?;
            let url = hub::download_url(&job.repo, &job.revision, &job.file.name)?;
            let mut response = hub::get(
                &client,
                url,
                Some(Duration::from_secs(24 * 60 * 60)),
                (received != 0).then_some(received),
            )?;
            if response
                .headers()
                .get("content-encoding")
                .is_some_and(|value| value.as_bytes() != b"identity")
            {
                return Err("Unexpected content encoding in the model download.".into());
            }
            if response.status() == StatusCode::PARTIAL_CONTENT {
                if range(&response, received)? != size {
                    return Err("The remote range did not match the verified size.".into());
                }
            } else if response.status() == StatusCode::OK {
                if response
                    .content_length()
                    .is_some_and(|length| length != size)
                {
                    return Err("The response did not match the verified size.".into());
                }
                check_disk(&directory, size - received)?;
                file.set_len(0).map_err(|e| e.to_string())?;
                received = 0;
            } else {
                return Err(hub::response_error(&response));
            }
            file.seek(SeekFrom::Start(received))
                .map_err(|e| e.to_string())?;
            progress(library, &job.id, received, Some(size), 0);
            let mut buffer = vec![0u8; 256 * 1024];
            let mut tick = Instant::now();
            let mut last = received;
            let mut disk_budget = 0;
            loop {
                if !still_running(library, job) {
                    progress(library, &job.id, received, Some(size), 0);
                    return Ok(None);
                }
                let count = response
                    .read(&mut buffer)
                    .map_err(|_| "Connection interrupted. Resume to continue downloading.")?;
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
                if tick.elapsed() >= Duration::from_millis(500) {
                    let speed = ((received - last) as f64 / tick.elapsed().as_secs_f64()) as u64;
                    progress(library, &job.id, received, Some(size), speed);
                    tick = Instant::now();
                    last = received;
                }
            }
            if received != size {
                return Err("The download ended early. Resume to continue downloading.".into());
            }
        }
    }
    progress(library, &job.id, received, Some(size), 0);
    if !verify_file(&mut file, &expected, size)? {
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
