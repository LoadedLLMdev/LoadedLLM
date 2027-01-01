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
    io::Read,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::Instant,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OperationSummary {
    pub kind: String, // "archive" | "restore" | "verify" | "export" | "import" | "delete_originals"
    pub title: String,
    pub original_bytes: u64,
    pub stored_bytes: u64,
    pub saved_bytes: u64,
    pub deduped_bytes: u64,
    pub delta_chunks: u64,
    pub file_count: usize,
    pub compress_ms: u64,
    pub verify_ms: u64,
    pub total_ms: u64,
    pub avg_speed_bps: u64,
    pub verified_sha256: bool,
    pub destination: Option<String>,
    pub destination_in_library: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveJobStatus {
    pub kind: String,  // "archive" | "restore" | "verify" | "export" | "import" | "delete_originals"
    pub state: String, // "running" | "done" | "failed" | "cancelled"
    pub model_index: usize,
    pub model_count: usize,
    pub progress: Option<ProgressEvent>,
    pub results: Vec<ArchiveStats>,
    pub message: Option<String>,
    pub error: Option<String>,
    #[serde(default)]
    pub elapsed_secs: f64,
    #[serde(default)]
    pub stage_eta_secs: Option<f64>,
    #[serde(default)]
    pub smoothed_speed_bps: u64,
    #[serde(default)]
    pub stalled: bool,
    #[serde(default = "default_true")]
    pub cancellable: bool,
    #[serde(default)]
    pub summary: Option<OperationSummary>,
}

fn default_true() -> bool {
    true
}

/// Computes stable, EMA-smoothed speed and ETA per operation stage without wild startup spikes.
pub(crate) struct ProgressTracker {
    job_start: Instant,
    stage_start: Instant,
    last_stage: String,
    last_bytes: u64,
    last_sample_bytes: u64,
    last_advance: Instant,
    last_sample: Instant,
    ema_bps: Option<f64>,
}

impl ProgressTracker {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            job_start: now,
            stage_start: now,
            last_stage: String::new(),
            last_bytes: 0,
            last_sample_bytes: 0,
            last_advance: now,
            last_sample: now,
            ema_bps: None,
        }
    }

    pub(crate) fn update(&mut self, stage: &str, bytes_done: u64, bytes_total: u64) -> (f64, u64, Option<f64>, bool) {
        let now = Instant::now();
        if stage != self.last_stage || bytes_done < self.last_bytes {
            self.last_stage = stage.to_string();
            self.stage_start = now;
            self.last_bytes = bytes_done;
            self.last_sample_bytes = bytes_done;
            self.last_advance = now;
            self.last_sample = now;
            self.ema_bps = None;
        } else {
            let dt = now.duration_since(self.last_sample).as_secs_f64();
            if bytes_done > self.last_bytes {
                if dt >= 0.08 {
                    let delta = bytes_done.saturating_sub(self.last_sample_bytes) as f64;
                    let inst_bps = delta / dt;
                    self.ema_bps = Some(match self.ema_bps {
                        Some(prev) => prev * 0.78 + inst_bps * 0.22,
                        None => inst_bps,
                    });
                    self.last_sample = now;
                    self.last_sample_bytes = bytes_done;
                }
                self.last_bytes = bytes_done;
                self.last_advance = now;
            }
        }

        let elapsed = now.duration_since(self.job_start).as_secs_f64();
        let stage_elapsed = now.duration_since(self.stage_start).as_secs_f64();
        let since_advance = now.duration_since(self.last_advance).as_secs_f64();
        let stalled = bytes_total > 0 && bytes_done < bytes_total && since_advance >= 4.0;

        let avg_stage_bps = if stage_elapsed >= 0.25 && bytes_done > 0 {
            bytes_done as f64 / stage_elapsed
        } else {
            0.0
        };
        let speed_bps = if stalled {
            0
        } else {
            let blended = match self.ema_bps {
                Some(ema) if avg_stage_bps > 0.0 => ema * 0.65 + avg_stage_bps * 0.35,
                Some(ema) => ema,
                None => avg_stage_bps,
            };
            blended.max(0.0).round() as u64
        };

        // Require a brief warm-up (1.5s AND at least 16 MiB or 1% progress) before reporting ETA.
        let min_progress = bytes_done >= 16 * 1024 * 1024 || (bytes_total > 0 && bytes_done * 100 >= bytes_total);
        let eta_secs = if !stalled
            && bytes_total > 0
            && bytes_done < bytes_total
            && speed_bps > 0
            && stage_elapsed >= 1.5
            && min_progress
        {
            Some((bytes_total - bytes_done) as f64 / speed_bps as f64)
        } else {
            None
        };

        (elapsed, speed_bps, eta_secs, stalled)
    }

    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.job_start.elapsed().as_millis() as u64
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RestorePlan {
    pub model_id: String,
    pub title: String,
    pub file_count: usize,
    pub required_bytes: u64,
    pub required_with_reserve: u64,
    pub original_dir: String,
    pub original_in_library: bool,
    pub original_conflicts: Vec<String>,
    pub effective_dir: String,
    pub dest_conflicts: Vec<String>,
    pub dest_in_library: bool,
    pub available_bytes: Option<u64>,
    pub drive: String,
    pub enough_space: bool,
    pub shortfall_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StoreFingerprint {
    pack_index: Option<(u64, u64)>,
    manifests: Vec<(String, u64, u64)>,
}

fn store_fingerprint(dir: &Path) -> StoreFingerprint {
    let pack_index = std::fs::metadata(dir.join("pack_index.json"))
        .ok()
        .map(|m| (m.len(), crate::model::write_stamp(&m)));
    let mut manifests = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir.join("manifests")) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                manifests.push((
                    entry.file_name().to_string_lossy().into_owned(),
                    meta.len(),
                    crate::model::write_stamp(&meta),
                ));
            }
        }
    }
    manifests.sort_by(|a, b| a.0.cmp(&b.0));
    StoreFingerprint {
        pack_index,
        manifests,
    }
}

struct CachedStoreSummary {
    dir: PathBuf,
    fingerprint: StoreFingerprint,
    summary: StoreSummary,
}

pub struct ArchiveState {
    pub job: Option<ArchiveJobStatus>,
    pub cancel: Option<Arc<AtomicBool>>,
    pub revision: u64,
    cached: Option<CachedStoreSummary>,
    dirty: bool,
    pub summary_parses: u64,
}

impl Default for ArchiveState {
    fn default() -> Self {
        Self {
            job: None,
            cancel: None,
            revision: 1,
            cached: None,
            dirty: true,
            summary_parses: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveOverview {
    pub revision: u64,
    pub store_path: String,
    pub summary: StoreSummary,
    pub job: Option<ArchiveJobStatus>,
}

pub fn invalidate_cache(library: &Library) {
    let mut st = library.archive.lock().unwrap_or_else(|e| e.into_inner());
    st.dirty = true;
    st.revision = st.revision.saturating_add(1);
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveModelRequest {
    pub id: String,
    pub title: String,
    pub files: Vec<String>,
    #[serde(default)]
    pub repo: Option<String>,
}

pub(crate) const DISK_PREFLIGHT_RESERVE: u64 = 512 * 1024 * 1024;
const EXPORT_PREFLIGHT_RESERVE: u64 = 64 * 1024 * 1024;

pub(crate) fn format_space(bytes: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / GB)
    } else {
        format!("{:.1} MB", bytes as f64 / MB)
    }
}

pub(crate) fn check_disk_space_values(
    available: u64,
    required: u64,
    drive: &str,
    operation: &str,
) -> Result<(), String> {
    if available < required {
        let shortfall = required.saturating_sub(available);
        return Err(format!(
            "Not enough free space on drive {drive} to {operation}. Estimated required: {} · Available: {} · Need {} more. Free up space on {drive} or choose a different destination folder.",
            format_space(required),
            format_space(available),
            format_space(shortfall)
        ));
    }
    Ok(())
}

pub(crate) fn check_disk_space(dir: &Path, required: u64, operation: &str) -> Result<(), String> {
    let mut probe = dir.to_path_buf();
    while !probe.exists() {
        let Some(parent) = probe.parent() else {
            break;
        };
        if parent == probe {
            break;
        }
        probe = parent.to_path_buf();
    }
    let opened = secure_fs::Directory::open(&probe)
        .map_err(|e| format!("Cannot inspect free space for {}: {e}", dir.display()))?;
    let (available, _) = opened
        .space()
        .map_err(|e| format!("Cannot read free space for {}: {e}", dir.display()))?;
    let drive = crate::model::drive_key(&dir.to_string_lossy());
    check_disk_space_values(available, required, &drive, operation)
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

        let source_repo = req
            .repo
            .as_deref()
            .and_then(|r| crate::model::valid_repo(r).ok())
            .or_else(|| {
                let inner = library.inner.lock().unwrap();
                let cat = &inner.catalog;
                records.iter().find_map(|rec| {
                    cat.profiles
                        .get(&rec.group)
                        .and_then(|p| p.repo.as_deref())
                        .or_else(|| cat.automatic.get(&rec.group).map(String::as_str))
                        .or(rec.embedded_repo.as_deref())
                        .and_then(|r| crate::model::valid_repo(r).ok())
                })
            });
        let model_id = sanitize_model_id(&format!("{}::{}", req.title, req.id));
        inputs.push(ArchiveInput {
            model_id,
            title: req.title.clone(),
            source_root: base_dir.to_string_lossy().into_owned(),
            source_repo,
            files,
        });
    }
    Ok(inputs)
}

#[cfg(test)]
pub fn overview(library: &Library) -> Result<ArchiveOverview, String> {
    overview_cached(library, None, true)
        .map(|opt| opt.expect("overview with since_revision=None always returns Some"))
}

pub fn overview_cached(
    library: &Library,
    since_revision: Option<u64>,
    force: bool,
) -> Result<Option<ArchiveOverview>, String> {
    // Polling an empty installation must not create a pack store on the OS drive.
    let unconfigured = library.inner.lock().unwrap().catalog.archive_store.is_none();
    if unconfigured {
        let rev = library.archive.lock().unwrap().revision;
        if since_revision == Some(rev) && !force {
            return Ok(None);
        }
        return Ok(Some(ArchiveOverview {
            revision: rev,
            store_path: String::new(),
            summary: StoreSummary {
                store_path: String::new(),
                model_count: 0,
                total_logical_bytes: 0,
                total_physical_bytes: 0,
                total_saved_bytes: 0,
                savings_pct: 0.0,
                live_blob_count: 0,
                models: Vec::new(),
                index_usage_pct: 0.0,
                index_warning: None,
            },
            job: None,
        }));
    }

    let store_dir = library.archive_store_dir();

    // Do not queue progress polls behind an exclusive archive/import writer, even
    // when opening Archives forces a refresh just after work starts.
    {
        let state = library.archive.lock().unwrap();
        if state.job.as_ref().is_some_and(|job| job.state == "running") {
            if !force && since_revision == Some(state.revision) { return Ok(None); }
            let path = store_dir.to_string_lossy().into_owned();
            let summary = state.cached.as_ref().filter(|c| c.dir == store_dir)
                .map(|c| c.summary.clone()).unwrap_or_else(|| StoreSummary {
                    store_path: path.clone(), model_count: 0, total_logical_bytes: 0,
                    total_physical_bytes: 0, total_saved_bytes: 0, savings_pct: 0.0,
                    live_blob_count: 0, models: Vec::new(), index_usage_pct: 0.0, index_warning: None,
                });
            return Ok(Some(ArchiveOverview {
                revision: state.revision, store_path: path, summary, job: state.job.clone(),
            }));
        }
    }
    if !force {
        let st = library.archive.lock().unwrap();
        if !st.dirty {
            if let Some(cached) = st.cached.as_ref().filter(|c| c.dir == store_dir) {
                if since_revision == Some(st.revision) {
                    return Ok(None);
                }
                return Ok(Some(ArchiveOverview {
                    revision: st.revision,
                    store_path: cached.summary.store_path.clone(),
                    summary: cached.summary.clone(),
                    job: st.job.clone(),
                }));
            }
        }
    }

    // Coalesce concurrent refresh requests so overlapping callers never parse manifests twice.
    let _coalesce = library.archive_refresh.lock().unwrap();
    let fp = store_fingerprint(&store_dir);
    {
        let mut st = library.archive.lock().unwrap();
        if let Some(cached) = st.cached.as_ref().filter(|c| c.dir == store_dir) {
            if !st.dirty && cached.fingerprint == fp {
                if since_revision == Some(st.revision) {
                    return Ok(None);
                }
                return Ok(Some(ArchiveOverview {
                    revision: st.revision,
                    store_path: cached.summary.store_path.clone(),
                    summary: cached.summary.clone(),
                    job: st.job.clone(),
                }));
            }
        }
        if st.cached.as_ref().is_some_and(|c| c.dir != store_dir) {
            st.cached = None;
        }
    }

    let store = open_store(library)?;
    let summary = store
        .summary()
        .map_err(|e| format!("Could not read archive store summary: {e}"))?;
    let fp_after = store_fingerprint(store.root());
    let mut st = library.archive.lock().unwrap();
    st.summary_parses = st.summary_parses.saturating_add(1);
    st.dirty = false;
    st.revision = st.revision.saturating_add(1);
    let rev = st.revision;
    let job = st.job.clone();
    let store_path = store.root().to_string_lossy().into_owned();
    st.cached = Some(CachedStoreSummary {
        dir: store_dir,
        fingerprint: fp_after,
        summary: summary.clone(),
    });
    Ok(Some(ArchiveOverview {
        revision: rev,
        store_path,
        summary,
        job,
    }))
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

struct JobExitGuard {
    lib: Arc<Library>,
    finished: bool,
}

impl Drop for JobExitGuard {
    fn drop(&mut self) {
        if !self.finished {
            let mut st = self.lib.archive.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(j) = st.job.as_mut() {
                if j.state == "running" {
                    j.state = "failed".into();
                    j.error = Some("Archive operation terminated unexpectedly.".into());
                }
            }
            st.cancel = None;
            st.dirty = true;
            st.revision = st.revision.saturating_add(1);
        }
    }
}

pub fn start_archive(
    library: &Arc<Library>,
    requests: Vec<ArchiveModelRequest>,
    mode: String,
) -> Result<(), String> {
    ensure_no_archive_job(library)?;
    let inputs = build_inputs(library, &requests)?;
    let store_dir = library.archive_store_dir();
    let mode = parse_mode(&mode);

    // Disk-space preflight on archive store drive: fast path when raw input + reserve fits,
    // otherwise run fast stratified estimate to account for compression + existing dedup/delta!
    let total_input_bytes: u64 = inputs
        .iter()
        .flat_map(|i| i.files.iter())
        .filter_map(|(p, _)| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    secure_fs::Directory::create_tree(&store_dir).map_err(|e| e.to_string())?;
    let conservative_need = total_input_bytes.saturating_add(DISK_PREFLIGHT_RESERVE);
    if check_disk_space(&store_dir, conservative_need, "archive the selected models").is_err() {
        let store = open_store(library)?;
        if let Ok(est) = store.estimate_models(&inputs, mode) {
            let buffered = ((est.total_estimated_stored_bytes as f64) * 1.15).ceil() as u64;
            let smart_need = buffered.saturating_add(DISK_PREFLIGHT_RESERVE);
            check_disk_space(&store_dir, smart_need, "archive the selected models")?;
        } else {
            check_disk_space(&store_dir, conservative_need, "archive the selected models")?;
        }
    }

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let _start = reserve_job_start(library)?;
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
            elapsed_secs: 0.0,
            stage_eta_secs: None,
            smoothed_speed_bps: 0,
            stalled: false,
            cancellable: true,
            summary: None,
        });
        state.revision = state.revision.saturating_add(1);
    }

    let lib = Arc::clone(library);
    thread::spawn(move || {
        let mut guard = JobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let mut tracker = ProgressTracker::new();
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "failed".into();
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.error = Some(format!("Could not open archive store: {e}"));
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
                guard.finished = true;
                return;
            }
        };

        let mut results = Vec::with_capacity(inputs.len());
        let total_files: usize = inputs.iter().map(|i| i.files.len()).sum();
        for (idx, input) in inputs.iter().enumerate() {
            {
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.model_index = idx + 1;
                }
                st.revision = st.revision.saturating_add(1);
            }
            let lib_progress = Arc::clone(&lib);
            let res = store.archive_model(input, mode, Some(&cancel), |ev| {
                let (elapsed, speed, eta, stalled) =
                    tracker.update(&ev.stage, ev.bytes_done, ev.bytes_total);
                if let Ok(mut st) = lib_progress.archive.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        j.progress = Some(ev);
                        j.elapsed_secs = elapsed;
                        j.smoothed_speed_bps = speed;
                        j.stage_eta_secs = eta;
                        j.stalled = stalled;
                    }
                    st.revision = st.revision.saturating_add(1);
                }
            });

            match res {
                Ok(stats) => results.push(stats),
                Err(err) => {
                    let cancelled = cancel.load(Ordering::Acquire)
                        || err.kind() == std::io::ErrorKind::Interrupted;
                    let total_ms = tracker.elapsed_ms();
                    let mut st = lib.archive.lock().unwrap();
                    if let Some(j) = st.job.as_mut() {
                        j.state = if cancelled { "cancelled" } else { "failed" }.into();
                        j.elapsed_secs = total_ms as f64 / 1000.0;
                        j.stage_eta_secs = None;
                        j.smoothed_speed_bps = 0;
                        j.stalled = false;
                        j.cancellable = false;
                        j.results = results;
                        j.error = if cancelled {
                            Some("Archive cancelled. Source files are untouched.".into())
                        } else {
                            Some(err.to_string())
                        };
                    }
                    st.cancel = None;
                    st.dirty = true;
                    st.revision = st.revision.saturating_add(1);
                    guard.finished = true;
                    return;
                }
            }
        }

        let total_ms = tracker.elapsed_ms();
        let orig_total: u64 = results.iter().map(|r| r.original_bytes).sum();
        let added_total: u64 = results.iter().map(|r| r.new_physical_bytes).sum();
        let dedup_total: u64 = results.iter().map(|r| r.deduped_bytes).sum();
        let delta_total: u64 = results.iter().map(|r| r.delta_chunks).sum();
        let compress_ms: u64 = results.iter().map(|r| r.compress_ms).sum();
        let verify_ms: u64 = results.iter().map(|r| r.verify_ms).sum();
        let all_verified = !results.is_empty() && results.iter().all(|r| r.verified_sha256);
        let avg_speed_bps = if compress_ms > 0 {
            ((orig_total as f64) / (compress_ms as f64 / 1000.0)).round() as u64
        } else if total_ms > 0 {
            ((orig_total as f64) / (total_ms as f64 / 1000.0)).round() as u64
        } else {
            0
        };
        let title = if results.len() == 1 {
            results[0].title.clone()
        } else {
            format!("{} models", results.len())
        };
        let summary = OperationSummary {
            kind: "archive".into(),
            title,
            original_bytes: orig_total,
            stored_bytes: added_total,
            saved_bytes: orig_total.saturating_sub(added_total),
            deduped_bytes: dedup_total,
            delta_chunks: delta_total,
            file_count: total_files,
            compress_ms,
            verify_ms,
            total_ms,
            avg_speed_bps,
            verified_sha256: all_verified,
            destination: None,
            destination_in_library: false,
        };

        let mut st = lib.archive.lock().unwrap();
        if let Some(j) = st.job.as_mut() {
            j.state = "done".into();
            j.elapsed_secs = total_ms as f64 / 1000.0;
            j.stage_eta_secs = None;
            j.smoothed_speed_bps = 0;
            j.stalled = false;
            j.cancellable = false;
            j.results = results;
            j.summary = Some(summary);
            j.message = Some(
                "All selected models archived and bit-exact SHA-256 verified. Originals are still on disk until you choose to delete them."
                    .into(),
            );
        }
        st.cancel = None;
        st.dirty = true;
        st.revision = st.revision.saturating_add(1);
        guard.finished = true;
    });

    Ok(())
}

pub(crate) fn sanitize_folder_name(title: &str) -> String {
    let mut out = String::with_capacity(title.len());
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | ' ') {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim().trim_matches(|c| c == '.' || c == '-' || c == ' ');
    if trimmed.is_empty() {
        "Restored-Model".to_string()
    } else {
        trimmed.chars().take(80).collect()
    }
}

pub(crate) fn path_in_known_library_root(library: &Library, target: &Path) -> bool {
    let roots = library.inner.lock().unwrap().catalog.roots.clone();
    roots.iter().any(|root| {
        let base = PathBuf::from(display_path(&root.path));
        target.strip_prefix(&base).is_ok_and(|rel| {
            rel.components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        }) && secure_fs::Directory::open(&base)
            .and_then(|d| d.id())
            .is_ok_and(|id| Some(id) == root.identity)
    })
}

/// Resolve an alternate restore directory so multi-file/flat models don't dump loose files into
/// a library root or non-empty folder, while never creating accidental nested duplicate folders.
pub(crate) fn resolve_restore_destination(
    chosen: &Path,
    title: &str,
    rel_paths: &[String],
    is_library_root: bool,
) -> PathBuf {
    let folder_name = sanitize_folder_name(title);
    // If all archived files already live inside a single common top-level subfolder, restore directly into `chosen`.
    let shared_top_dir = rel_paths
        .first()
        .and_then(|f| f.split('/').next())
        .filter(|first| {
            rel_paths
                .iter()
                .all(|f| f.contains('/') && f.split('/').next() == Some(*first))
        });
    if shared_top_dir.is_some() {
        return chosen.to_path_buf();
    }
    // Avoid creating `.../Muse/Muse` if the user already chose a folder named after the model.
    let already_named = chosen
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| crate::model::same_path(n, &folder_name));
    if already_named {
        return chosen.to_path_buf();
    }
    // If the user picked a library root or an existing non-empty folder, place the model in a clean subfolder.
    let non_empty = std::fs::read_dir(chosen)
        .ok()
        .and_then(|mut it| it.next())
        .is_some();
    if is_library_root || non_empty {
        return chosen.join(folder_name);
    }
    chosen.to_path_buf()
}

fn find_conflicts(dest: &Path, rel_paths: &[String]) -> Vec<String> {
    let mut conflicts = Vec::new();
    for rel in rel_paths {
        let target = dest.join(rel);
        if target.exists() {
            conflicts.push(rel.clone());
        }
    }
    conflicts
}

pub fn plan_restore(
    library: &Library,
    model_id: &str,
    custom_dir: Option<&Path>,
) -> Result<RestorePlan, String> {
    let store = open_store(library)?;
    let manifest = store
        .load_manifest(model_id)
        .map_err(|e| format!("Could not read archive manifest: {e}"))?;
    let rel_paths: Vec<String> = manifest.files.iter().map(|f| f.rel_path.clone()).collect();
    let original_dir_str = display_path(&manifest.source_root);
    let original_path = PathBuf::from(&original_dir_str);
    let original_in_library =
        !original_dir_str.is_empty() && path_in_known_library_root(library, &original_path);
    let original_conflicts = if !original_dir_str.is_empty() {
        find_conflicts(&original_path, &rel_paths)
    } else {
        Vec::new()
    };

    let effective_path = if let Some(custom) = custom_dir {
        let roots = library.inner.lock().unwrap().catalog.roots.clone();
        let is_root = roots.iter().any(|r| {
            crate::model::same_path(&display_path(&r.path), &display_path(&custom.to_string_lossy()))
        });
        resolve_restore_destination(custom, &manifest.title, &rel_paths, is_root)
    } else {
        original_path.clone()
    };

    let dest_conflicts = if !effective_path.as_os_str().is_empty() {
        find_conflicts(&effective_path, &rel_paths)
    } else {
        Vec::new()
    };
    let dest_in_library =
        !effective_path.as_os_str().is_empty() && path_in_known_library_root(library, &effective_path);

    let required_bytes = manifest.original_bytes;
    let required_with_reserve = required_bytes.saturating_add(DISK_PREFLIGHT_RESERVE);
    let probe_path = if !effective_path.as_os_str().is_empty() {
        let mut p = effective_path.clone();
        while !p.exists() {
            let Some(parent) = p.parent() else { break };
            if parent == p {
                break;
            }
            p = parent.to_path_buf();
        }
        Some(p)
    } else {
        None
    };
    let available_bytes = probe_path
        .as_ref()
        .and_then(|p| secure_fs::Directory::open(p).ok())
        .and_then(|d| d.space().ok())
        .map(|(avail, _)| avail);
    let effective_str = display_path(&effective_path.to_string_lossy());
    let drive = if !effective_str.is_empty() {
        crate::model::drive_key(&effective_str)
    } else {
        String::new()
    };
    let enough_space = available_bytes.is_none_or(|avail| avail >= required_with_reserve);
    let shortfall_bytes = available_bytes
        .map(|avail| required_with_reserve.saturating_sub(avail))
        .unwrap_or(0);

    Ok(RestorePlan {
        model_id: manifest.model_id,
        title: manifest.title,
        file_count: manifest.files.len(),
        required_bytes,
        required_with_reserve,
        original_dir: original_dir_str,
        original_in_library,
        original_conflicts,
        effective_dir: effective_str,
        dest_conflicts,
        dest_in_library,
        available_bytes,
        drive,
        enough_space,
        shortfall_bytes,
    })
}

pub fn start_restore(
    library: &Arc<Library>,
    model_id: String,
    dest_dir: PathBuf,
    overwrite: bool,
) -> Result<(), String> {
    ensure_no_archive_job(library)?;
    let store_dir = library.archive_store_dir();
    let (title, original_bytes, file_count) = {
        let store = open_store(library)?;
        let manifest = store
            .load_manifest(&model_id)
            .map_err(|e| format!("Could not read archive manifest: {e}"))?;
        if !overwrite {
            let rel_paths: Vec<String> = manifest.files.iter().map(|f| f.rel_path.clone()).collect();
            let conflicts = find_conflicts(&dest_dir, &rel_paths);
            if !conflicts.is_empty() {
                return Err(format!(
                    "Destination already contains {} existing file(s) (e.g. {}). Choose a different folder so existing files stay untouched.",
                    conflicts.len(),
                    conflicts[0]
                ));
            }
        }
        let needed = manifest
            .original_bytes
            .saturating_add(DISK_PREFLIGHT_RESERVE);
        check_disk_space(&dest_dir, needed, "restore this archived model")?;
        (manifest.title, manifest.original_bytes, manifest.files.len())
    };
    let dest_in_library = path_in_known_library_root(library, &dest_dir);
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let _start = reserve_job_start(library)?;
        let mut state = library.archive.lock().unwrap();
        if state.job.as_ref().is_some_and(|j| j.state == "running") {
            return Err("Another archive or restore job is already running.".into());
        }
        secure_fs::Directory::create_tree(&dest_dir).map_err(|e| e.to_string())?;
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
            elapsed_secs: 0.0,
            stage_eta_secs: None,
            smoothed_speed_bps: 0,
            stalled: false,
            cancellable: true,
            summary: None,
        });
        state.revision = state.revision.saturating_add(1);
    }

    let lib = Arc::clone(library);
    thread::spawn(move || {
        let mut guard = JobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let mut tracker = ProgressTracker::new();
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "failed".into();
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.error = Some(e.to_string());
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
                guard.finished = true;
                return;
            }
        };

        let lib_prog = Arc::clone(&lib);
        let res = store.restore_model(&model_id, &dest_dir, overwrite, Some(&cancel), |ev| {
            let (elapsed, speed, eta, stalled) =
                tracker.update(&ev.stage, ev.bytes_done, ev.bytes_total);
            if let Ok(mut st) = lib_prog.archive.try_lock() {
                if let Some(j) = st.job.as_mut() {
                    j.progress = Some(ev);
                    j.elapsed_secs = elapsed;
                    j.smoothed_speed_bps = speed;
                    j.stage_eta_secs = eta;
                    j.stalled = stalled;
                }
                st.revision = st.revision.saturating_add(1);
            }
        });

        let total_ms = tracker.elapsed_ms();
        match res {
            Ok(paths) => {
                if dest_in_library {
                    lib.request_scan(true);
                }
                let avg_speed_bps = if total_ms > 0 {
                    ((original_bytes as f64) / (total_ms as f64 / 1000.0)).round() as u64
                } else {
                    0
                };
                let dest_display = display_path(&dest_dir.to_string_lossy());
                let summary = OperationSummary {
                    kind: "restore".into(),
                    title: title.clone(),
                    original_bytes,
                    stored_bytes: original_bytes,
                    saved_bytes: 0,
                    deduped_bytes: 0,
                    delta_chunks: 0,
                    file_count: paths.len().max(file_count),
                    compress_ms: 0,
                    verify_ms: 0,
                    total_ms,
                    avg_speed_bps,
                    verified_sha256: true,
                    destination: Some(dest_display.clone()),
                    destination_in_library: dest_in_library,
                };
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "done".into();
                    j.elapsed_secs = total_ms as f64 / 1000.0;
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.summary = Some(summary);
                    j.message = Some(format!(
                        "Restored {} file(s) with SHA-256 verified to {}.",
                        paths.len(),
                        dest_display
                    ));
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
            }
            Err(err) => {
                let cancelled = cancel.load(Ordering::Acquire)
                    || err.kind() == std::io::ErrorKind::Interrupted;
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = if cancelled { "cancelled" } else { "failed" }.into();
                    j.elapsed_secs = total_ms as f64 / 1000.0;
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.error = Some(if cancelled {
                        "Restore cancelled. Existing files and your archive are untouched.".into()
                    } else {
                        err.to_string()
                    });
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
            }
        }
        guard.finished = true;
    });

    Ok(())
}

// Hold this guard through publication of the running state so two job types
// cannot both observe an idle library and then start concurrently.
pub(crate) fn reserve_job_start(
    library: &Library,
) -> Result<std::sync::MutexGuard<'_, ()>, String> {
    let guard = library.job_start.lock().unwrap();
    ensure_no_archive_job(library)?;
    Ok(guard)
}

pub(crate) fn ensure_no_archive_job(library: &Library) -> Result<(), String> {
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
    if library
        .quant
        .lock()
        .unwrap()
        .job
        .as_ref()
        .is_some_and(|j| j.state == "running")
    {
        return Err("Wait for the active quantization job to finish first.".into());
    }
    Ok(())
}

fn start_job_slot(
    library: &Library,
    kind: &str,
    model_count: usize,
) -> Result<Arc<AtomicBool>, String> {
    let _start = reserve_job_start(library)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut state = library.archive.lock().unwrap();
    if state.job.as_ref().is_some_and(|j| j.state == "running") {
        return Err("Another archive or restore job is already running.".into());
    }
    state.cancel = Some(Arc::clone(&cancel));
    state.job = Some(ArchiveJobStatus {
        kind: kind.into(),
        state: "running".into(),
        model_index: 1,
        model_count,
        progress: None,
        results: Vec::new(),
        message: None,
        error: None,
        elapsed_secs: 0.0,
        stage_eta_secs: None,
        smoothed_speed_bps: 0,
        stalled: false,
        cancellable: true,
        summary: None,
    });
    state.revision = state.revision.saturating_add(1);
    Ok(cancel)
}

fn finish_job_error(lib: &Library, total_ms: u64, cancelled: bool, message: String) {
    let mut st = lib.archive.lock().unwrap();
    if let Some(j) = st.job.as_mut() {
        j.state = if cancelled { "cancelled" } else { "failed" }.into();
        j.elapsed_secs = total_ms as f64 / 1000.0;
        j.stage_eta_secs = None;
        j.smoothed_speed_bps = 0;
        j.stalled = false;
        j.cancellable = false;
        j.error = Some(message);
    }
    st.cancel = None;
    st.dirty = true;
    st.revision = st.revision.saturating_add(1);
}

pub fn start_verify(library: &Arc<Library>, model_id: String) -> Result<(), String> {
    let store_dir = library.archive_store_dir();
    let (title, original_bytes, file_count) = {
        let store = open_store(library)?;
        let manifest = store
            .load_manifest(&model_id)
            .map_err(|e| format!("Could not read archive manifest: {e}"))?;
        (manifest.title, manifest.original_bytes, manifest.files.len())
    };
    let cancel = start_job_slot(library, "verify", 1)?;
    let lib = Arc::clone(library);
    thread::spawn(move || {
        let mut guard = JobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let mut tracker = ProgressTracker::new();
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                finish_job_error(&lib, tracker.elapsed_ms(), false, e.to_string());
                guard.finished = true;
                return;
            }
        };
        let lib_prog = Arc::clone(&lib);
        let title_prog = title.clone();
        let res = store.verify_model(&model_id, Some(&cancel), |done, current_file| {
            let (elapsed, speed, eta, stalled) =
                tracker.update("verifying", done, original_bytes);
            if let Ok(mut st) = lib_prog.archive.try_lock() {
                if let Some(j) = st.job.as_mut() {
                    j.progress = Some(ProgressEvent {
                        stage: "verifying".into(),
                        model_title: title_prog.clone(),
                        current_file: current_file.to_string(),
                        bytes_done: done,
                        bytes_total: original_bytes,
                        compressed_so_far: 0,
                        deduped_so_far: 0,
                        delta_chunks_so_far: 0,
                        speed_bps: speed,
                    });
                    j.elapsed_secs = elapsed;
                    j.smoothed_speed_bps = speed;
                    j.stage_eta_secs = eta;
                    j.stalled = stalled;
                }
                st.revision = st.revision.saturating_add(1);
            }
        });
        let total_ms = tracker.elapsed_ms();
        match res {
            Ok(manifest) => {
                let avg_speed_bps = if total_ms > 0 {
                    ((original_bytes as f64) / (total_ms as f64 / 1000.0)).round() as u64
                } else {
                    0
                };
                let summary = OperationSummary {
                    kind: "verify".into(),
                    title: manifest.title.clone(),
                    original_bytes,
                    stored_bytes: 0,
                    saved_bytes: 0,
                    deduped_bytes: 0,
                    delta_chunks: 0,
                    file_count,
                    compress_ms: 0,
                    verify_ms: total_ms,
                    total_ms,
                    avg_speed_bps,
                    verified_sha256: true,
                    destination: None,
                    destination_in_library: false,
                };
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "done".into();
                    j.elapsed_secs = total_ms as f64 / 1000.0;
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.summary = Some(summary);
                    j.message = Some(format!(
                        "SHA-256 verified OK for '{}' ({} file(s)).",
                        manifest.title, file_count
                    ));
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
            }
            Err(err) => {
                let cancelled =
                    cancel.load(Ordering::Acquire) || err.kind() == std::io::ErrorKind::Interrupted;
                finish_job_error(
                    &lib,
                    total_ms,
                    cancelled,
                    if cancelled {
                        "Verification cancelled. Your archive is untouched.".into()
                    } else {
                        format!("Verification failed: {err}")
                    },
                );
            }
        }
        guard.finished = true;
    });
    Ok(())
}

pub fn start_export(
    library: &Arc<Library>,
    model_id: String,
    out_path: PathBuf,
) -> Result<(), String> {
    if out_path.try_exists().map_err(|e| e.to_string())? {
        return Err("Choose a new .llma filename. The existing file was left untouched.".into());
    }
    let parent = out_path
        .parent()
        .ok_or("Choose a valid export destination folder.")?;
    let name = out_path
        .file_name()
        .ok_or("Choose a valid export filename.")?;
    secure_fs::validate_segment(name).map_err(|e| e.to_string())?;
    let _dir = secure_fs::Directory::open(parent).map_err(|e| e.to_string())?;
    let store_dir = library.archive_store_dir();
    let (title, original_bytes, file_count) = {
        let store = open_store(library)?;
        let manifest = store
            .load_manifest(&model_id)
            .map_err(|e| format!("Could not read archive manifest: {e}"))?;
        {
            let preview = store.delete_preview(&model_id).map_err(|e| e.to_string())?;
            let export_need = preview
                .reclaimable_bytes
                .saturating_add(preview.kept_shared_bytes)
                .saturating_add(EXPORT_PREFLIGHT_RESERVE);
            check_disk_space(parent, export_need, "export this .llma archive")?;
        }
        (manifest.title, manifest.original_bytes, manifest.files.len())
    };
    let cancel = start_job_slot(library, "export", 1)?;
    let lib = Arc::clone(library);
    thread::spawn(move || {
        let mut guard = JobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let mut tracker = ProgressTracker::new();
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                finish_job_error(&lib, tracker.elapsed_ms(), false, e.to_string());
                guard.finished = true;
                return;
            }
        };
        let lib_prog = Arc::clone(&lib);
        let title_prog = title.clone();
        let file_label = out_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let res = store.export_cold_archive_with_progress(
            &model_id,
            &out_path,
            Some(&cancel),
            |stage, done, total| {
                let (elapsed, speed, eta, stalled) = tracker.update(stage, done, total);
                if let Ok(mut st) = lib_prog.archive.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        j.progress = Some(ProgressEvent {
                            stage: stage.into(),
                            model_title: title_prog.clone(),
                            current_file: file_label.clone(),
                            bytes_done: done,
                            bytes_total: total,
                            compressed_so_far: done,
                            deduped_so_far: 0,
                            delta_chunks_so_far: 0,
                            speed_bps: speed,
                        });
                        j.elapsed_secs = elapsed;
                        j.smoothed_speed_bps = speed;
                        j.stage_eta_secs = eta;
                        j.stalled = stalled;
                    }
                    st.revision = st.revision.saturating_add(1);
                }
            },
        );
        let total_ms = tracker.elapsed_ms();
        match res {
            Ok(written) => {
                let avg_speed_bps = if total_ms > 0 {
                    ((written as f64) / (total_ms as f64 / 1000.0)).round() as u64
                } else {
                    0
                };
                let dest_display = display_path(&out_path.to_string_lossy());
                let summary = OperationSummary {
                    kind: "export".into(),
                    title: title.clone(),
                    original_bytes,
                    stored_bytes: written,
                    saved_bytes: original_bytes.saturating_sub(written),
                    deduped_bytes: 0,
                    delta_chunks: 0,
                    file_count,
                    compress_ms: 0,
                    verify_ms: 0,
                    total_ms,
                    avg_speed_bps,
                    verified_sha256: true,
                    destination: Some(dest_display.clone()),
                    destination_in_library: false,
                };
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "done".into();
                    j.elapsed_secs = total_ms as f64 / 1000.0;
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.summary = Some(summary);
                    j.message = Some(format!(
                        "Exported portable .llma archive ({}) to {}.",
                        format_space(written),
                        dest_display
                    ));
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
            }
            Err(err) => {
                let cancelled =
                    cancel.load(Ordering::Acquire) || err.kind() == std::io::ErrorKind::Interrupted;
                finish_job_error(
                    &lib,
                    total_ms,
                    cancelled,
                    if cancelled {
                        "Export cancelled. Temporary export file removed; your archive is untouched.".into()
                    } else {
                        format!("Export failed: {err}")
                    },
                );
            }
        }
        guard.finished = true;
    });
    Ok(())
}

pub fn start_import(library: &Arc<Library>, llma_path: PathBuf) -> Result<(), String> {
    if library.inner.lock().unwrap().catalog.archive_store.is_none() {
        return Err("Choose an archive folder before importing.".into());
    }
    let (_dir, file) = secure_fs::open_user_file(&llma_path, FileAccess::Read)
        .map_err(|e| format!("Cannot safely open archive file: {e}"))?;
    let llma_len = file
        .metadata()
        .map_err(|e| format!("Cannot read archive file size: {e}"))?
        .len();
    drop(file);
    let store_dir = library.archive_store_dir();
    check_disk_space(
        &store_dir,
        llma_len.saturating_add(DISK_PREFLIGHT_RESERVE),
        "import this .llma archive",
    )?;
    let cancel = start_job_slot(library, "import", 1)?;
    let lib = Arc::clone(library);
    thread::spawn(move || {
        let mut guard = JobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let mut tracker = ProgressTracker::new();
        let store = match PackStore::open(&store_dir) {
            Ok(s) => s,
            Err(e) => {
                finish_job_error(&lib, tracker.elapsed_ms(), false, e.to_string());
                guard.finished = true;
                return;
            }
        };
        let file_label = llma_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Archive".into());
        let lib_prog = Arc::clone(&lib);
        let res = store.import_cold_archive_with_progress(
            &llma_path,
            Some(&cancel),
            |stage, done, total| {
                let (elapsed, speed, eta, stalled) = tracker.update(stage, done, total);
                if let Ok(mut st) = lib_prog.archive.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        j.progress = Some(ProgressEvent {
                            stage: stage.into(),
                            model_title: file_label.clone(),
                            current_file: file_label.clone(),
                            bytes_done: done,
                            bytes_total: total,
                            compressed_so_far: 0,
                            deduped_so_far: 0,
                            delta_chunks_so_far: 0,
                            speed_bps: speed,
                        });
                        j.elapsed_secs = elapsed;
                        j.smoothed_speed_bps = speed;
                        j.stage_eta_secs = eta;
                        j.stalled = stalled;
                    }
                    st.revision = st.revision.saturating_add(1);
                }
            },
        );
        let total_ms = tracker.elapsed_ms();
        match res {
            Ok(manifest) => {
                let avg_speed_bps = if total_ms > 0 {
                    ((llma_len as f64) / (total_ms as f64 / 1000.0)).round() as u64
                } else {
                    0
                };
                let summary = OperationSummary {
                    kind: "import".into(),
                    title: manifest.title.clone(),
                    original_bytes: manifest.original_bytes,
                    stored_bytes: llma_len,
                    saved_bytes: manifest.original_bytes.saturating_sub(llma_len),
                    deduped_bytes: 0,
                    delta_chunks: 0,
                    file_count: manifest.files.len(),
                    compress_ms: 0,
                    verify_ms: 0,
                    total_ms,
                    avg_speed_bps,
                    verified_sha256: manifest.verified_sha256,
                    destination: None,
                    destination_in_library: false,
                };
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "done".into();
                    j.elapsed_secs = total_ms as f64 / 1000.0;
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.summary = Some(summary);
                    j.message = Some(format!(
                        "Imported '{}' ({} file(s), SHA-256 verified).",
                        manifest.title,
                        manifest.files.len()
                    ));
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
            }
            Err(err) => {
                let cancelled =
                    cancel.load(Ordering::Acquire) || err.kind() == std::io::ErrorKind::Interrupted;
                finish_job_error(
                    &lib,
                    total_ms,
                    cancelled,
                    if cancelled {
                        "Import cancelled. Existing archives are untouched.".into()
                    } else {
                        format!("Import failed: {err}")
                    },
                );
            }
        }
        guard.finished = true;
    });
    Ok(())
}

pub fn start_delete_originals(
    library: &Arc<Library>,
    model_id: String,
    title: String,
    records: Vec<(Record, String)>,
) -> Result<(), String> {
    if records.is_empty() {
        return Err("No original model files remain in your library folders for this archive.".into());
    }
    let cancel = start_job_slot(library, "delete_originals", 1)?;
    let lib = Arc::clone(library);
    thread::spawn(move || {
        let mut guard = JobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let mut tracker = ProgressTracker::new();
        let total_bytes: u64 = records.iter().map(|(r, _)| r.size).sum();
        let total_files = records.len();
        let mut verified_bytes = 0u64;
        let mut handles = Vec::with_capacity(records.len());

        let store = match open_store(&lib) {
            Ok(s) => s,
            Err(e) => {
                finish_job_error(&lib, tracker.elapsed_ms(), false, e);
                guard.finished = true;
                return;
            }
        };
        let original_bytes = store.load_manifest(&model_id).map_or(total_bytes, |m| m.original_bytes);
        let verified = store.verify_and_pin(&model_id, Some(&cancel), |done, current_file| {
            let (elapsed, speed, eta, stalled) =
                tracker.update("verifying_archive", done, original_bytes);
            if let Ok(mut st) = lib.archive.try_lock() {
                if let Some(j) = st.job.as_mut() {
                    j.progress = Some(ProgressEvent {
                        stage: "verifying_archive".into(),
                        model_title: title.clone(),
                        current_file: current_file.to_string(),
                        bytes_done: done,
                        bytes_total: original_bytes,
                        compressed_so_far: 0,
                        deduped_so_far: 0,
                        delta_chunks_so_far: 0,
                        speed_bps: speed,
                    });
                    j.elapsed_secs = elapsed;
                    j.smoothed_speed_bps = speed;
                    j.stage_eta_secs = eta;
                    j.stalled = stalled;
                }
                st.revision = st.revision.saturating_add(1);
            }
        });
        let (manifest, _pin) = match verified {
            Ok(pair) => pair,
            Err(e) => {
                finish_job_error(&lib, tracker.elapsed_ms(), cancel.load(Ordering::Acquire),
                    format!("Archive verification failed. No files were deleted. {e}"));
                guard.finished = true;
                return;
            }
        };
        if records.iter().any(|(rec, hash)| !manifest.files.iter().any(|f|
            crate::model::same_path(&display_path(&f.original_path), &display_path(&rec.path))
                && f.byte_len == rec.size && f.sha256.eq_ignore_ascii_case(hash))) {
            finish_job_error(&lib, tracker.elapsed_ms(), false,
                "Archive contents changed. No files were deleted.".into());
            guard.finished = true;
            return;
        }

        // Stage 1: Cancellable byte-by-byte SHA-256 verification on exclusive delete handles
        for (rec, expected_sha256) in &records {
            if cancel.load(Ordering::Acquire) {
                finish_job_error(
                    &lib,
                    tracker.elapsed_ms(),
                    true,
                    "Deletion cancelled during verification. All original files remain untouched.".into(),
                );
                guard.finished = true;
                return;
            }
            let (dir, mut file) = match scanner::checked_file(rec, FileAccess::Delete) {
                Ok(h) => h,
                Err(e) => {
                    finish_job_error(
                        &lib,
                        tracker.elapsed_ms(),
                        false,
                        format!("{}: {e}. No files were deleted.", rec.filename),
                    );
                    guard.finished = true;
                    return;
                }
            };
            let mut hasher = sha2::Sha256::new();
            let mut buf = vec![0u8; 1024 * 1024];
            let mut last_emit = verified_bytes;
            loop {
                if cancel.load(Ordering::Acquire) {
                    finish_job_error(
                        &lib,
                        tracker.elapsed_ms(),
                        true,
                        "Deletion cancelled during verification. All original files remain untouched.".into(),
                    );
                    guard.finished = true;
                    return;
                }
                match file.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        use sha2::Digest;
                        hasher.update(&buf[..n]);
                        verified_bytes = verified_bytes.saturating_add(n as u64);
                        if verified_bytes - last_emit >= 4 * 1024 * 1024 || verified_bytes >= total_bytes {
                            last_emit = verified_bytes;
                            let (elapsed, speed, eta, stalled) =
                                tracker.update("verifying", verified_bytes.min(total_bytes), total_bytes);
                            if let Ok(mut st) = lib.archive.try_lock() {
                                if let Some(j) = st.job.as_mut() {
                                    j.progress = Some(ProgressEvent {
                                        stage: "verifying".into(),
                                        model_title: title.clone(),
                                        current_file: rec.filename.clone(),
                                        bytes_done: verified_bytes.min(total_bytes),
                                        bytes_total: total_bytes,
                                        compressed_so_far: 0,
                                        deduped_so_far: 0,
                                        delta_chunks_so_far: 0,
                                        speed_bps: speed,
                                    });
                                    j.elapsed_secs = elapsed;
                                    j.smoothed_speed_bps = speed;
                                    j.stage_eta_secs = eta;
                                    j.stalled = stalled;
                                }
                                st.revision = st.revision.saturating_add(1);
                            }
                        }
                    }
                    Err(e) => {
                        finish_job_error(
                            &lib,
                            tracker.elapsed_ms(),
                            false,
                            format!(
                                "{}: failed to verify SHA-256 before deletion: {e}. No files were deleted.",
                                rec.filename
                            ),
                        );
                        guard.finished = true;
                        return;
                    }
                }
            }
            use sha2::Digest;
            let actual_sha = format!("{:x}", hasher.finalize());
            if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
                finish_job_error(
                    &lib,
                    tracker.elapsed_ms(),
                    false,
                    format!(
                        "Refusing to delete '{}': file contents differ from the archived SHA-256. No files were deleted.",
                        rec.filename
                    ),
                );
                guard.finished = true;
                return;
            }
            let Some(verified_name) = Path::new(&rec.path).file_name().map(|n| n.to_os_string()) else {
                finish_job_error(
                    &lib,
                    tracker.elapsed_ms(),
                    false,
                    format!("Invalid path for '{}'. No files were deleted.", rec.filename),
                );
                guard.finished = true;
                return;
            };
            handles.push((rec.clone(), verified_name, dir, file));
        }

        // Stage 2: Point of no return — irreversible deletion of verified files.
        {
            let mut st = lib.archive.lock().unwrap();
            if cancel.load(Ordering::Acquire) {
                drop(st);
                finish_job_error(&lib, tracker.elapsed_ms(), true, "Cancelled. No files were deleted.".into());
                guard.finished = true;
                return;
            }
            st.cancel = None;
            if let Some(j) = st.job.as_mut() {
                j.cancellable = false;
                j.stage_eta_secs = None;
                j.progress = Some(ProgressEvent {
                    stage: "deleting".into(),
                    model_title: title.clone(),
                    current_file: format!("Deleting {total_files} verified file(s)…"),
                    bytes_done: total_bytes,
                    bytes_total: total_bytes,
                    compressed_so_far: 0,
                    deduped_so_far: 0,
                    delta_chunks_so_far: 0,
                    speed_bps: 0,
                });
            }
            st.revision = st.revision.saturating_add(1);
        }

        let mut deleted_count = 0usize;
        let mut deleted_bytes = 0u64;
        let del_res = lib.edit(|cat| {
            let deleting_paths: std::collections::HashSet<String> =
                handles.iter().map(|(rec, _, _, _)| rec.path.clone()).collect();
            for (rec, _, _, _) in &handles {
                let still_ok = cat.files.get(&rec.path).is_some_and(|latest| {
                    latest.file_id == rec.file_id
                        && latest.root_id == rec.root_id
                        && latest.write_stamp == rec.write_stamp
                });
                if !still_ok {
                    return Err(format!(
                        "'{}' changed before deletion. No files were deleted.",
                        rec.filename
                    ));
                }
                if crate::model_delete::is_component(rec)
                    && cat.files.values().any(|other| {
                        !deleting_paths.contains(&other.path)
                            && !crate::model_delete::is_component(other)
                            && crate::model_delete::companion_needed_by_weight(rec, other)
                    })
                {
                    return Err(format!(
                        "'{}' is now shared with another local model. No files were deleted.",
                        rec.filename
                    ));
                }
            }
            for (rec, verified_name, dir, file) in handles {
                if let Err(e) = dir.delete_file(&file, &verified_name) {
                    return Err(if deleted_count > 0 {
                        format!(
                            "Deleted {deleted_count} of {total_files} file(s) ({} reclaimed), then failed on '{}': {e}",
                            format_space(deleted_bytes),
                            rec.filename
                        )
                    } else {
                        format!("{}: {e}. No files were deleted.", rec.filename)
                    });
                }
                drop(file);
                cat.files.remove(&rec.path);
                deleted_count += 1;
                deleted_bytes = deleted_bytes.saturating_add(rec.size);
            }
            Ok(())
        });

        let total_ms = tracker.elapsed_ms();
        match del_res {
            Ok(()) => {
                lib.request_scan(true);
                let summary = OperationSummary {
                    kind: "delete_originals".into(),
                    title: title.clone(),
                    original_bytes: deleted_bytes,
                    stored_bytes: 0,
                    saved_bytes: deleted_bytes,
                    deduped_bytes: 0,
                    delta_chunks: 0,
                    file_count: deleted_count,
                    compress_ms: 0,
                    verify_ms: total_ms,
                    total_ms,
                    avg_speed_bps: if total_ms > 0 {
                        ((deleted_bytes as f64) / (total_ms as f64 / 1000.0)).round() as u64
                    } else {
                        0
                    },
                    verified_sha256: true,
                    destination: None,
                    destination_in_library: false,
                };
                let mut st = lib.archive.lock().unwrap();
                if let Some(j) = st.job.as_mut() {
                    j.state = "done".into();
                    j.elapsed_secs = total_ms as f64 / 1000.0;
                    j.stage_eta_secs = None;
                    j.smoothed_speed_bps = 0;
                    j.stalled = false;
                    j.cancellable = false;
                    j.summary = Some(summary);
                    j.message = Some(format!(
                        "Deleted {} verified original file(s). Reclaimed {} on disk.",
                        deleted_count,
                        format_space(deleted_bytes)
                    ));
                }
                st.cancel = None;
                st.dirty = true;
                st.revision = st.revision.saturating_add(1);
            }
            Err(err) => {
                if deleted_count > 0 {
                    lib.request_scan(true);
                }
                finish_job_error(&lib, total_ms, false, err);
            }
        }
        guard.finished = true;
    });
    Ok(())
}

pub fn delete_preview(library: &Library, model_id: &str) -> Result<DeletePreview, String> {
    let store = open_store(library)?;
    store.delete_preview(model_id).map_err(|e| e.to_string())
}

pub fn delete_archived(library: &Library, model_id: &str) -> Result<u64, String> {
    let _start = reserve_job_start(library)?;
    let store = open_store(library)?;
    let res = store.delete_model(model_id).map_err(|e| e.to_string());
    invalidate_cache(library);
    res
}

/// Find the indexed LoadedLLM records corresponding to an archived model's original paths,
/// paired with the archive's expected SHA-256 for content verification prior to deletion.
/// Shared companion files (`mmproj`, `dflash`, `mtp`, etc.) still needed by another remaining
/// local model are excluded and counted in the third tuple element so they are never deleted.
pub fn find_existing_originals(
    library: &Library,
    model_id: &str,
) -> Result<(String, Vec<(Record, String)>, usize), String> {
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
            r.size == f.byte_len && crate::model::same_path(&display_path(&r.path), &want)
        }) {
            if seen.insert(rec.path.clone()) {
                matched.push((rec.clone(), f.sha256.to_ascii_lowercase()));
            }
        }
    }
    let matched_paths: std::collections::HashSet<String> =
        matched.iter().map(|(r, _)| r.path.clone()).collect();
    let mut deletable = Vec::with_capacity(matched.len());
    let mut kept_shared = 0usize;
    for (rec, sha) in matched {
        let is_shared_companion = crate::model_delete::is_component(&rec)
            && catalog_files.values().any(|other| {
                !matched_paths.contains(&other.path)
                    && !crate::model_delete::is_component(other)
                    && crate::model_delete::companion_needed_by_weight(&rec, other)
            });
        if is_shared_companion {
            kept_shared += 1;
        } else {
            deletable.push((rec, sha));
        }
    }
    Ok((manifest.title, deletable, kept_shared))
}

pub fn cancel_job(library: &Library) {
    let state = library.archive.lock().unwrap();
    if let Some(flag) = &state.cancel {
        flag.store(true, Ordering::Release);
    }
}

pub fn clear_job(library: &Library) {
    let mut state = library.archive.lock().unwrap();
    if state.job.as_ref().is_none_or(|j| j.state != "running") {
        state.job = None;
        state.cancel = None;
        state.revision = state.revision.saturating_add(1);
    }
}

#[cfg(test)]
mod phase2b_tests {
    use super::*;
    use std::time::Duration;

    fn wait_job_done(lib: &Library) -> ArchiveJobStatus {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let job = lib.archive.lock().unwrap().job.clone();
            if let Some(j) = job {
                if j.state != "running" {
                    return j;
                }
            }
            assert!(Instant::now() < deadline, "Archive job timed out");
            thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn phase2b_alternate_restore_destination_conflicts_and_async_verify_export_import() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let root_dir = tmp.path().join("library");
        let model_dir = root_dir.join("Muse-Test");
        let alt_root = tmp.path().join("alt-drive");
        let store_dir = tmp.path().join("store");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&alt_root).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();

        let shard_a = model_dir.join("muse-00001-of-00002.gguf");
        let shard_b = model_dir.join("muse-00002-of-00002.gguf");
        let mut payload_a = b"GGUF".to_vec();
        payload_a.extend_from_slice(&vec![0x3Cu8; 128 * 1024]);
        let mut payload_b = b"GGUF".to_vec();
        payload_b.extend_from_slice(&vec![0x5Au8; 128 * 1024]);
        std::fs::write(&shard_a, &payload_a).unwrap();
        std::fs::write(&shard_b, &payload_b).unwrap();

        let lib = Library::open(data_dir).unwrap();
        lib.add_roots(vec![root_dir.clone()]).unwrap();
        lib.scan_now().unwrap();
        lib.edit(|cat| {
            cat.archive_store = Some(display_path(&store_dir.to_string_lossy()));
            Ok(())
        })
        .unwrap();

        let files: Vec<String> = lib
            .inner
            .lock()
            .unwrap()
            .catalog
            .files
            .keys()
            .cloned()
            .collect();
        assert_eq!(files.len(), 2);

        start_archive(
            &lib,
            vec![ArchiveModelRequest {
                id: "muse-test".into(),
                title: "Muse Test".into(),
                files,
                repo: None,
            }],
            "fast".into(),
        )
        .unwrap();
        let archived = wait_job_done(&lib);
        assert_eq!(archived.state, "done");
        let summary = archived.summary.expect("archive summary");
        assert_eq!(summary.kind, "archive");
        assert!(summary.verified_sha256);
        assert_eq!(summary.original_bytes, (payload_a.len() + payload_b.len()) as u64);
        assert_eq!(archived.results.len(), 1);
        let model_id = archived.results[0].model_id.clone();

        // 1. Original files still exist -> plan_restore detects conflict immediately!
        let plan_orig = plan_restore(&lib, &model_id, None).unwrap();
        assert!(plan_orig.original_in_library);
        assert_eq!(plan_orig.original_conflicts.len(), 2);
        assert_eq!(plan_orig.dest_conflicts.len(), 2);
        assert!(start_restore(&lib, model_id.clone(), model_dir.clone(), false).is_err());

        // 2. Alternate folder on another directory -> no conflicts, no accidental nesting!
        let plan_alt = plan_restore(&lib, &model_id, Some(&alt_root)).unwrap();
        assert!(plan_alt.dest_conflicts.is_empty());
        assert!(!plan_alt.dest_in_library);
        let alt_dest = PathBuf::from(&plan_alt.effective_dir);
        start_restore(&lib, model_id.clone(), alt_dest.clone(), false).unwrap();
        let restored = wait_job_done(&lib);
        assert_eq!(restored.state, "done");
        let rsum = restored.summary.expect("restore summary");
        assert_eq!(rsum.kind, "restore");
        assert!(rsum.verified_sha256);
        assert_eq!(rsum.file_count, 2);
        assert!(!rsum.destination_in_library);

        // Bit-exact match at alternate destination AND originals untouched!
        assert_eq!(std::fs::read(alt_dest.join("muse-00001-of-00002.gguf")).unwrap(), payload_a);
        assert_eq!(std::fs::read(alt_dest.join("muse-00002-of-00002.gguf")).unwrap(), payload_b);
        assert_eq!(std::fs::read(&shard_a).unwrap(), payload_a);
        assert_eq!(std::fs::read(&shard_b).unwrap(), payload_b);
        // Permanent scan roots were NOT mutated!
        assert_eq!(lib.inner.lock().unwrap().catalog.roots.len(), 1);

        // 3. Nested folder avoidance: choosing a folder already named "Muse Test" does not create Muse Test/Muse Test
        let named_dir = tmp.path().join("Muse Test");
        std::fs::create_dir_all(&named_dir).unwrap();
        let plan_named = plan_restore(&lib, &model_id, Some(&named_dir)).unwrap();
        assert_eq!(
            display_path(&plan_named.effective_dir).to_ascii_lowercase(),
            display_path(&named_dir.to_string_lossy()).to_ascii_lowercase()
        );

        // 4. Async verify + export jobs
        start_verify(&lib, model_id.clone()).unwrap();
        let verified = wait_job_done(&lib);
        assert_eq!(verified.state, "done");
        assert!(verified.summary.unwrap().verified_sha256);

        let export_file = tmp.path().join("muse.llma");
        start_export(&lib, model_id.clone(), export_file.clone()).unwrap();
        let exported = wait_job_done(&lib);
        assert_eq!(exported.state, "done");
        assert!(export_file.exists());

        // A previous successful verification cannot authorize deletion after pack damage.
        let pack = std::fs::read_dir(store_dir.join("packs")).unwrap().next().unwrap().unwrap().path();
        let portable = std::fs::read(&export_file).unwrap();
        assert!(!String::from_utf8_lossy(&portable).contains("Muse-Test"));
        assert!(start_export(&lib, model_id.clone(), export_file.clone()).is_err());
        let saved = std::fs::read(&pack).unwrap();
        std::fs::write(&pack, b"truncated").unwrap();
        let (title, records, kept_shared) = find_existing_originals(&lib, &model_id).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(kept_shared, 0);
        start_delete_originals(&lib, model_id.clone(), title.clone(), records.clone()).unwrap();
        assert_ne!(wait_job_done(&lib).state, "done");
        assert_eq!(std::fs::read(&shard_a).unwrap(), payload_a);
        assert_eq!(std::fs::read(&shard_b).unwrap(), payload_b);
        std::fs::write(&pack, saved).unwrap();
        start_delete_originals(&lib, model_id.clone(), title, records).unwrap();
        let removed = wait_job_done(&lib);
        assert_eq!(removed.state, "done", "{:?}", removed.error);
        assert!(!shard_a.exists() && !shard_b.exists());
        delete_archived(&lib, &model_id).unwrap();
        start_import(&lib, export_file).unwrap();
        assert_eq!(wait_job_done(&lib).state, "done");
        start_restore(&lib, model_id, model_dir, false).unwrap();
        assert_eq!(wait_job_done(&lib).state, "done");
        assert_eq!(std::fs::read(shard_a).unwrap(), payload_a);
        assert_eq!(std::fs::read(shard_b).unwrap(), payload_b);
    }

    #[test]
    fn phase2b_progress_tracker_eta_smoothing_and_stall_handling() {
        let mut tracker = ProgressTracker::new();
        // Before warm-up, ETA must be None (no wild startup estimates)
        let (_elapsed, _speed, eta0, stalled0) = tracker.update("restoring", 1024, 1024 * 1024 * 1024);
        assert!(eta0.is_none());
        assert!(!stalled0);

        // Simulate 2 seconds elapsed with 200 MiB of 1 GiB done -> stable ~8s ETA
        tracker.stage_start = Instant::now() - Duration::from_secs(2);
        tracker.last_sample = Instant::now() - Duration::from_millis(500);
        tracker.last_bytes = 150 * 1024 * 1024;
        let (_e, speed, eta, stalled) =
            tracker.update("restoring", 200 * 1024 * 1024, 1000 * 1024 * 1024);
        assert!(!stalled);
        assert!(speed > 50 * 1024 * 1024);
        let eta_val = eta.expect("ETA should appear after warm-up");
        assert!(eta_val > 2.0 && eta_val < 20.0, "unexpected ETA {eta_val}");

        // Stage switch resets ETA immediately
        let (_e2, _s2, eta_reset, _) = tracker.update("verifying", 0, 1000 * 1024 * 1024);
        assert!(eta_reset.is_none());

        // Rapid sub-80ms callbacks must not underestimate EMA speed (regression for M-2)
        let mut fast = ProgressTracker::new();
        let total_b: u64 = 2 * 1024 * 1024 * 1024;
        fast.last_stage = "importing".into();
        // 20 ticks of 10ms = 200ms elapsed; 20 * 5 MiB = 100 MiB -> true speed = 500 MiB/s
        fast.stage_start = Instant::now() - Duration::from_millis(200);
        for step in 1..=20u64 {
            let done = step * 5 * 1024 * 1024;
            if step % 10 == 0 {
                // Force dt = 100ms since last_sample (10 ticks * 10ms)
                fast.last_sample = Instant::now() - Duration::from_millis(100);
            } else {
                fast.last_sample = Instant::now() - Duration::from_millis(10);
            }
            let (_el, speed, _eta, _st) = fast.update("importing", done, total_b);
            if step == 20 {
                let ema = fast.ema_bps.expect("EMA should be populated");
                assert!(
                    ema >= 450.0 * 1024.0 * 1024.0,
                    "Expected EMA near 500 MiB/s, got {:.1} MiB/s",
                    ema / (1024.0 * 1024.0)
                );
                assert!(
                    speed >= 450 * 1024 * 1024,
                    "Expected blended speed near 500 MiB/s, got {} MiB/s",
                    speed / (1024 * 1024)
                );
            }
        }
    }

    #[test]
    fn archive_and_restore_reject_concurrent_quantize_job() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let root_dir = tmp.path().join("library");
        let store_dir = tmp.path().join("store");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();
        let model_file = root_dir.join("tiny.gguf");
        std::fs::write(&model_file, b"GGUF12345678").unwrap();

        let lib = Library::open(data_dir).unwrap();
        lib.add_roots(vec![root_dir.clone()]).unwrap();
        lib.scan_now().unwrap();
        lib.edit(|cat| {
            cat.archive_store = Some(display_path(&store_dir.to_string_lossy()));
            Ok(())
        })
        .unwrap();

        // Simulate an active quantization job
        lib.quant.lock().unwrap().job = Some(crate::quantize::QuantJobStatus {
            state: "running".into(),
            stage: "quantizing".into(),
            model_title: "Tiny".into(),
            recipe_name: "Q4_K_M".into(),
            tensors_done: 0,
            tensors_total: 10,
            percent: 10.0,
            elapsed_secs: 1,
            eta_secs: Some(9),
            bytes_written: 0,
            source_bytes: 12,
            source_precision: Some("BF16".into()),
            output_path: None,
            message: None,
            error: None,
        });

        let files: Vec<String> = lib
            .inner
            .lock()
            .unwrap()
            .catalog
            .files
            .keys()
            .cloned()
            .collect();
        let arch_err = start_archive(
            &lib,
            vec![ArchiveModelRequest {
                id: "tiny".into(),
                title: "Tiny".into(),
                files,
                repo: None,
            }],
            "fast".into(),
        )
        .unwrap_err();
        assert!(arch_err.to_ascii_lowercase().contains("quantization"));

        let restore_err =
            start_restore(&lib, "tiny".into(), tmp.path().join("out"), false).unwrap_err();
        assert!(restore_err.to_ascii_lowercase().contains("quantization"));
    }

    #[test]
    fn dedicated_archive_drive_space_and_budget_error_kind() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let store_dir = tmp.path().join("dedicated-archive");
        std::fs::create_dir_all(&store_dir).unwrap();

        let lib = Library::open(data_dir).unwrap();
        lib.edit(|cat| {
            cat.archive_store = Some(display_path(&store_dir.to_string_lossy()));
            Ok(())
        })
        .unwrap();
        lib.scan_now().unwrap();
        let view = lib.view(0).unwrap();
        let json = serde_json::to_value(&view).unwrap();
        let key = crate::model::drive_key(&store_dir.to_string_lossy());
        assert!(
            json["drives"].get(&key).is_some(),
            "Expected drive space for dedicated archive store key {key}"
        );

        // Regression for L-3: Directory::entries budget overflow must use ErrorKind::Other
        let crowded = tmp.path().join("crowded");
        std::fs::create_dir_all(&crowded).unwrap();
        for i in 0..5 {
            std::fs::write(crowded.join(format!("f{i}.txt")), b"x").unwrap();
        }
        let dir = secure_fs::Directory::open(&crowded).unwrap();
        let err = dir.entries(2).err().expect("expected budget error");
        assert_eq!(err.kind(), std::io::ErrorKind::Other);
        assert!(err.to_string().contains("budget"));
    }

    #[test]
    fn archive_delete_originals_preserves_shared_companions_and_persists_source_repo() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let root_dir = tmp.path().join("library");
        let store_dir = tmp.path().join("store");
        let repo_dir = root_dir
            .join("Hugging Face")
            .join("unsloth")
            .join("Qwen3-VL-8B-GGUF");
        let bf16_dir = repo_dir.join("BF16");
        let q4_dir = repo_dir.join("UD-Q4_K_XL");
        std::fs::create_dir_all(&bf16_dir).unwrap();
        std::fs::create_dir_all(&q4_dir).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();

        let bf16_path = bf16_dir.join("Qwen3-VL-8B-BF16.gguf");
        let q4_path = q4_dir.join("Qwen3-VL-8B-UD-Q4_K_XL.gguf");
        let mmproj_path = repo_dir.join("mmproj-BF16.gguf");
        std::fs::write(&bf16_path, b"GGUFbf16weights12345678").unwrap();
        std::fs::write(&q4_path, b"GGUFq4weights12345678").unwrap();
        std::fs::write(&mmproj_path, b"GGUFmmprojprojector12345678").unwrap();

        let lib = Library::open(data_dir).unwrap();
        lib.add_roots(vec![root_dir.clone()]).unwrap();
        lib.scan_now().unwrap();
        lib.edit(|cat| {
            cat.archive_store = Some(display_path(&store_dir.to_string_lossy()));
            Ok(())
        })
        .unwrap();

        let bf16_and_mmproj: Vec<String> = lib
            .inner
            .lock()
            .unwrap()
            .catalog
            .files
            .keys()
            .filter(|k| k.ends_with("Qwen3-VL-8B-BF16.gguf") || k.ends_with("mmproj-BF16.gguf"))
            .cloned()
            .collect();
        assert_eq!(bf16_and_mmproj.len(), 2);

        start_archive(
            &lib,
            vec![ArchiveModelRequest {
                id: "qwen3-vl-bf16".into(),
                title: "Qwen3-VL-8B".into(),
                files: bf16_and_mmproj,
                repo: Some("unsloth/Qwen3-VL-8B-GGUF".into()),
            }],
            "fast".into(),
        )
        .unwrap();
        let archived = wait_job_done(&lib);
        assert_eq!(archived.state, "done", "{:?}", archived.error);
        let model_id = archived.results[0].model_id.clone();

        // Finding #2: source_repo is persisted on the archived model summary
        let ov = overview(&lib).unwrap();
        let info = ov
            .summary
            .models
            .iter()
            .find(|m| m.model_id == model_id)
            .expect("archived model");
        assert_eq!(
            info.source_repo.as_deref(),
            Some("unsloth/Qwen3-VL-8B-GGUF")
        );

        // Finding #1: shared mmproj-BF16.gguf is kept while Q4 sibling exists
        let (title, records, kept_shared) = find_existing_originals(&lib, &model_id).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].0.filename, "Qwen3-VL-8B-BF16.gguf");
        assert_eq!(kept_shared, 1);

        start_delete_originals(&lib, model_id.clone(), title, records).unwrap();
        let removed = wait_job_done(&lib);
        assert_eq!(removed.state, "done", "{:?}", removed.error);
        assert!(!bf16_path.exists(), "BF16 original should be deleted");
        assert!(q4_path.exists(), "Sibling Q4 weights must remain intact");
        assert!(
            mmproj_path.exists(),
            "Shared mmproj companion must remain intact for sibling model"
        );

        // After sibling Q4 is removed, mmproj is no longer shared and becomes eligible
        std::fs::remove_file(&q4_path).unwrap();
        lib.scan_now().unwrap();
        let (_, remaining_records, remaining_shared) =
            find_existing_originals(&lib, &model_id).unwrap();
        assert_eq!(remaining_records.len(), 1);
        assert_eq!(remaining_records[0].0.filename, "mmproj-BF16.gguf");
        assert_eq!(remaining_shared, 0);

        // Finding #8: restore preflight rejection does not create an empty directory
        lib.quant.lock().unwrap().job = Some(crate::quantize::QuantJobStatus {
            state: "running".into(),
            stage: "quantizing".into(),
            model_title: "Busy".into(),
            recipe_name: "Q4_K_M".into(),
            tensors_done: 0,
            tensors_total: 10,
            percent: 10.0,
            elapsed_secs: 1,
            eta_secs: None,
            bytes_written: 0,
            source_bytes: 12,
            source_precision: Some("BF16".into()),
            output_path: None,
            message: None,
            error: None,
        });
        let never_created = tmp.path().join("should-not-be-created");
        assert!(start_restore(&lib, model_id, never_created.clone(), false).is_err());
        assert!(!never_created.exists());
    }
}

