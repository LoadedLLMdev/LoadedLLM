use crate::{
    library::Library,
    model::{display_path, Record},
    scanner,
    secure_fs::{self, FileAccess},
};
use llma::{
    format::CompressionMode,
    store::{
        sanitize_model_id, ArchiveInput, ArchiveStats, DeletePreview, EstimateSummary, PackStore,
        ProgressEvent, StoreSummary,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveJobStatus {
    pub kind: String,  // "archive" | "restore" | "verify"
    pub state: String, // "running" | "done" | "failed" | "cancelled"
    pub model_index: usize,
    pub model_count: usize,
    pub progress: Option<ProgressEvent>,
    pub results: Vec<ArchiveStats>,
    pub message: Option<String>,
    pub error: Option<String>,
}

#[derive(Default)]
pub struct ArchiveState {
    pub job: Option<ArchiveJobStatus>,
    pub cancel: Option<Arc<AtomicBool>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveOverview {
    pub store_path: String,
    pub summary: StoreSummary,
    pub job: Option<ArchiveJobStatus>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveModelRequest {
    pub id: String,
    pub title: String,
    pub files: Vec<String>,
}

pub fn parse_mode(mode: &str) -> CompressionMode {
    match mode.to_ascii_lowercase().as_str() {
        "fast" => CompressionMode::Fast,
        "max" => CompressionMode::Max,
        _ => CompressionMode::Balanced,
    }
}

fn open_store(library: &Library) -> Result<PackStore, String> {
    let dir = library.archive_store_dir();
    let _root = secure_fs::Directory::create_tree(&dir)
        .map_err(|e| format!("Archive folder unavailable ({}): {e}", dir.display()))?;
    PackStore::open(&dir).map_err(|e| format!("Could not open archive store ({}): {e}", dir.display()))
}

fn common_parent(paths: &[PathBuf]) -> PathBuf {
    let Some(first) = paths.first().and_then(|p| p.parent()) else {
        return PathBuf::new();
    };
    let mut prefix: Vec<_> = first.components().collect();
    for p in paths.iter().skip(1) {
        let comps: Vec<_> = p.parent().map(|d| d.components().collect()).unwrap_or_default();
        let mut keep = 0;
        while keep < prefix.len() && keep < comps.len() && prefix[keep] == comps[keep] {
            keep += 1;
        }
        prefix.truncate(keep);
    }
    let mut out = PathBuf::new();
    for c in prefix {
        out.push(c.as_os_str());
    }
    out
}

/// Validate every requested file against the indexed LoadedLLM catalog (enforcing symlink/junction/root-id safety)
/// and build a clean `llma::store::ArchiveInput`.
fn build_inputs(library: &Library, requests: &[ArchiveModelRequest]) -> Result<Vec<ArchiveInput>, String> {
    if requests.is_empty() {
        return Err("Select at least one model to archive.".into());
    }
    let mut inputs = Vec::with_capacity(requests.len());
    for req in requests {
        if req.files.is_empty() {
            return Err(format!("Model '{}' has no indexed files.", req.title));
        }
        let mut records: Vec<Record> = Vec::with_capacity(req.files.len());
        let mut seen = BTreeSet::new();
        for p in &req.files {
            if !seen.insert(p.clone()) {
                continue;
            }
            let record = library.file(p)?;
            // Security check: verifies root identity, single link, non-reparse, unchanged size/mtime
            let (_dir, _file) = scanner::checked_file(&record, FileAccess::Read)
                .map_err(|e| format!("{}: {e}", record.filename))?;
            records.push(record);
        }

        let clean_paths: Vec<PathBuf> = records
            .iter()
            .map(|r| PathBuf::from(display_path(&r.path)))
            .collect();
        let base_dir = common_parent(&clean_paths);
        let mut files: Vec<(PathBuf, String)> = Vec::with_capacity(records.len());
        for (rec, clean_path) in records.iter().zip(clean_paths.iter()) {
            let rel = clean_path
                .strip_prefix(&base_dir)
                .ok()
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| rec.filename.clone());
            files.push((clean_path.clone(), rel));
        }
        files.sort_by(|a, b| a.1.cmp(&b.1));

        let model_id = sanitize_model_id(&format!("{}::{}", req.title, req.id));
        inputs.push(ArchiveInput {
            model_id,
            title: req.title.clone(),
            source_root: base_dir.to_string_lossy().into_owned(),
            files,
        });
    }
    Ok(inputs)
}

pub fn overview(library: &Library) -> Result<ArchiveOverview, String> {
    // Polling an empty installation must not create a pack store on the OS drive.
    let unconfigured = library.inner.lock().unwrap().catalog.archive_store.is_none();
    if unconfigured {
        return Ok(ArchiveOverview {
            store_path: String::new(),
            summary: StoreSummary {
                store_path: String::new(), model_count: 0, total_logical_bytes: 0,
                total_physical_bytes: 0, total_saved_bytes: 0, savings_pct: 0.0,
                live_blob_count: 0, models: Vec::new(),
            },
            job: None,
        });
    }
    let store = open_store(library)?;
    let summary = store
        .summary()
        .map_err(|e| format!("Could not read archive store summary: {e}"))?;
    let job = library.archive.lock().unwrap().job.clone();
    Ok(ArchiveOverview {
        store_path: store.root().to_string_lossy().into_owned(),
        summary,
        job,
    })
}

pub fn estimate(
    library: &Library,
    requests: Vec<ArchiveModelRequest>,
    mode: String,
) -> Result<EstimateSummary, String> {
    let inputs = build_inputs(library, &requests)?;
    let store = open_store(library)?;
    store
        .estimate_models(&inputs, parse_mode(&mode))
        .map_err(|e| format!("Failed to estimate compression savings: {e}"))
}

pub fn start_archive(
    library: &Arc<Library>,
    requests: Vec<ArchiveModelRequest>,
    mode: String,
) -> Result<(), String> {
    let inputs = build_inputs(library, &requests)?;
    let store_dir = library.archive_store_dir();
    let mode = parse_mode(&mode);

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut state = library.archive.lock().unwrap();
        if state.job.as_ref().is_some_and(|j| j.state == "running") {
            return Err("Another archive or restore job is already running.".into());
        }
        state.cancel = Some(Arc::clone(&cancel));
        state.job = Some(ArchiveJobStatus {
            kind: "archive".into(),
            state: "running".into(),
            model_index: 0,
            model_count: inputs.len(),
            progress: None,
            results: Vec::new(),
            message: None,
            error: None,
        });
    }

    let lib = Arc::clone(library);
    thread::spawn(move || {
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "failed".into();
                    j.error = Some(format!("Could not open archive store: {e}"));
                }
                return;
            }
        };

        let mut results = Vec::with_capacity(inputs.len());
        for (idx, input) in inputs.iter().enumerate() {
            {
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.model_index = idx + 1;
                }
            }
            let lib_progress = Arc::clone(&lib);
            let res = store.archive_model(input, mode, Some(&cancel), |ev| {
                if let Ok(mut st) = lib_progress.archive.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        j.progress = Some(ev);
                    }
                }
            });

            match res {
                Ok(stats) => results.push(stats),
                Err(err) => {
                    let cancelled = cancel.load(Ordering::Relaxed)
                        || err.kind() == std::io::ErrorKind::Interrupted;
                    let mut st = lib.archive.lock().unwrap();
                    if let Some(j) = st.job.as_mut() {
                        j.state = if cancelled { "cancelled" } else { "failed" }.into();
                        j.results = results;
                        j.error = if cancelled {
                            Some("Archive cancelled. Source files are untouched.".into())
                        } else {
                            Some(err.to_string())
                        };
                    }
                    return;
                }
            }
        }

        let mut st = lib.archive.lock().unwrap();
        if let Some(j) = st.job.as_mut() {
            j.state = "done".into();
            j.results = results;
            j.message = Some(
                "All selected models archived and bit-exact SHA-256 verified. Originals are still on disk until you choose to delete them."
                    .into(),
            );
        }
    });

    Ok(())
}

pub fn start_restore(
    library: &Arc<Library>,
    model_id: String,
    dest_dir: PathBuf,
    overwrite: bool,
) -> Result<(), String> {
    let store_dir = library.archive_store_dir();
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut state = library.archive.lock().unwrap();
        if state.job.as_ref().is_some_and(|j| j.state == "running") {
            return Err("Another archive or restore job is already running.".into());
        }
        state.cancel = Some(Arc::clone(&cancel));
        state.job = Some(ArchiveJobStatus {
            kind: "restore".into(),
            state: "running".into(),
            model_index: 1,
            model_count: 1,
            progress: None,
            results: Vec::new(),
            message: None,
            error: None,
        });
    }

    let lib = Arc::clone(library);
    thread::spawn(move || {
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "failed".into();
                    j.error = Some(e.to_string());
                }
                return;
            }
        };

        let lib_prog = Arc::clone(&lib);
        let res = store.restore_model(&model_id, &dest_dir, overwrite, Some(&cancel), |ev| {
            if let Ok(mut st) = lib_prog.archive.try_lock() {
                if let Some(j) = st.job.as_mut() {
                    j.progress = Some(ev);
                }
            }
        });

        match res {
            Ok(paths) => {
                lib.request_scan(true);
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "done".into();
                    j.message = Some(format!(
                        "Restored {} file(s) with SHA-256 verified to {}.",
                        paths.len(),
                        dest_dir.display()
                    ));
                }
            }
            Err(err) => {
                let cancelled = cancel.load(Ordering::Relaxed)
                    || err.kind() == std::io::ErrorKind::Interrupted;
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = if cancelled { "cancelled" } else { "failed" }.into();
                    j.error = Some(err.to_string());
                }
            }
        }
    });

    Ok(())
}

fn ensure_no_archive_job(library: &Library) -> Result<(), String> {
    if crate::updates::is_updating() {
        return Err("An update is being installed. Wait for the restart.".into());
    }
    if library
        .archive
        .lock()
        .unwrap()
        .job
        .as_ref()
        .is_some_and(|j| j.state == "running")
    {
        return Err("Wait for the active archive job to finish first.".into());
    }
    Ok(())
}

pub fn verify_model(library: &Library, model_id: &str) -> Result<String, String> {
    ensure_no_archive_job(library)?;
    let store = open_store(library)?;
    let manifest = store
        .verify_model(model_id, None, |_, _| {})
        .map_err(|e| format!("Verification failed: {e}"))?;
    Ok(format!(
        "SHA-256 verified OK for '{}' ({} file(s), {} bytes).",
        manifest.title,
        manifest.files.len(),
        manifest.original_bytes
    ))
}

pub fn delete_preview(library: &Library, model_id: &str) -> Result<DeletePreview, String> {
    let store = open_store(library)?;
    store.delete_preview(model_id).map_err(|e| e.to_string())
}

pub fn delete_archived(library: &Library, model_id: &str) -> Result<u64, String> {
    ensure_no_archive_job(library)?;
    let store = open_store(library)?;
    store.delete_model(model_id).map_err(|e| e.to_string())
}

pub fn export_cold(library: &Library, model_id: &str, out_path: &Path) -> Result<u64, String> {
    ensure_no_archive_job(library)?;
    let parent = out_path
        .parent()
        .ok_or("Choose a valid export destination folder.")?;
    let name = out_path
        .file_name()
        .ok_or("Choose a valid export filename.")?;
    secure_fs::validate_segment(name).map_err(|e| e.to_string())?;
    let _dir = secure_fs::Directory::open(parent).map_err(|e| e.to_string())?;
    let store = open_store(library)?;
    store
        .export_cold_archive(model_id, out_path)
        .map_err(|e| format!("Export failed: {e}"))
}

pub fn import_cold(library: &Library, llma_path: &Path) -> Result<String, String> {
    ensure_no_archive_job(library)?;
    if library.inner.lock().unwrap().catalog.archive_store.is_none() {
        return Err("Choose an archive folder before importing.".into());
    }
    let (_dir, _file) = secure_fs::open_user_file(llma_path, FileAccess::Read)
        .map_err(|e| format!("Cannot safely open archive file: {e}"))?;
    let store = open_store(library)?;
    let manifest = store
        .import_cold_archive(llma_path)
        .map_err(|e| format!("Import failed: {e}"))?;
    Ok(manifest.title)
}

/// Find the indexed LoadedLLM records corresponding to an archived model's original paths,
/// paired with the archive's expected SHA-256 for content verification prior to deletion.
pub fn find_existing_originals(
    library: &Library,
    model_id: &str,
) -> Result<(String, Vec<(Record, String)>), String> {
    let store = open_store(library)?;
    let manifest = store.load_manifest(model_id).map_err(|e| e.to_string())?;
    if !manifest.verified_sha256 {
        return Err("Refusing to delete originals: archive is not SHA-256 verified.".into());
    }
    let catalog_files = library.inner.lock().unwrap().catalog.files.clone();
    let mut seen = std::collections::HashSet::new();
    let mut matched = Vec::new();
    for f in &manifest.files {
        if f.original_path.trim().is_empty() {
            continue;
        }
        let want = display_path(&f.original_path);
        if let Some(rec) = catalog_files.values().find(|r| {
            r.size == f.byte_len && display_path(&r.path).eq_ignore_ascii_case(&want)
        }) {
            if seen.insert(rec.path.clone()) {
                matched.push((rec.clone(), f.sha256.to_ascii_lowercase()));
            }
        }
    }
    Ok((manifest.title, matched))
}

/// Safely delete verified original files via LoadedLLM's hardened `secure_fs`, verifying exact
/// SHA-256 content match on every exclusive handle before deleting any file.
pub fn delete_originals_checked(
    library: &Arc<Library>,
    records: &[(Record, String)],
) -> Result<u64, String> {
    let mut handles = Vec::with_capacity(records.len());
    let mut total_freed = 0u64;
    for (rec, expected_sha256) in records {
        let (dir, mut file) = scanner::checked_file(rec, FileAccess::Delete)
            .map_err(|e| format!("{}: {e}", rec.filename))?;
        let actual_sha = scanner::sha256(&mut file)
            .map_err(|e| format!("{}: failed to verify SHA-256 before deletion: {e}", rec.filename))?;
        if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
            return Err(format!(
                "Refusing to delete '{}': file contents differ from the archived SHA-256.",
                rec.filename
            ));
        }
        let verified_name = Path::new(&rec.path)
            .file_name()
            .ok_or_else(|| format!("Invalid path for '{}'.", rec.filename))?
            .to_os_string();
        total_freed = total_freed.saturating_add(rec.size);
        handles.push((rec.clone(), verified_name, dir, file));
    }

    library.edit(|cat| {
        // Verify every handle's catalog metadata BEFORE deleting the first file
        for (rec, _, _, _) in &handles {
            let still_ok = cat.files.get(&rec.path).is_some_and(|latest| {
                latest.file_id == rec.file_id
                    && latest.root_id == rec.root_id
                    && latest.write_stamp == rec.write_stamp
            });
            if !still_ok {
                return Err(format!("'{}' changed before deletion.", rec.filename));
            }
        }
        for (rec, verified_name, dir, file) in handles {
            dir.delete_file(&file, &verified_name)
                .map_err(|e| format!("{}: {e}", rec.filename))?;
            drop(file);
            cat.files.remove(&rec.path);
        }
        Ok(())
    })?;
    library.request_scan(true);
    Ok(total_freed)
}

pub fn cancel_job(library: &Library) {
    let state = library.archive.lock().unwrap();
    if let Some(flag) = &state.cancel {
        flag.store(true, Ordering::Relaxed);
    }
}

pub fn clear_job(library: &Library) {
    let mut state = library.archive.lock().unwrap();
    if state.job.as_ref().is_none_or(|j| j.state != "running") {
        state.job = None;
        state.cancel = None;
    }
}

