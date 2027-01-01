use crate::{
    hub,
    library::Library,
    model::{display_path, valid_repo},
    scanner,
    secure_fs::{self, FileAccess},
};
use crate::quant_package;
use llma::{
    recipe::{
        build_recipe_from_headers, builtin_presets, load_recipes, recipes_dir, save_recipe,
        QuantRecipe,
    },
    store::{sanitize_model_id, PackStore},
};
use regex::Regex;
use reqwest::{blocking::Client, redirect};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs,
    io::{self, BufRead, BufReader, Read},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const MAX_IMATRIX_BYTES: u64 = 256 * 1024 * 1024;

static QUANT_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:^|[-_./\\])(?P<q>(?:UD-)?(?:IQ[1-4]_[A-Z]+|Q[2-8]_K(?:_XXS|_XS|_S|_M|_L|_XL|_XXL)?|Q[458]_[01]|TQ[12]_0|NVFP4|MXFP4(?:_MOE)?))(?:$|[-./\\]|_[0-9])",
    )
    .unwrap()
});
static PROGRESS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]").unwrap());

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantJobStatus {
    pub state: String, // "running" | "done" | "failed" | "cancelled"
    pub stage: String, // "installing" | "fetching" | "restoring" | "quantizing" | "finalizing" | "done"
    pub model_title: String,
    pub recipe_name: String,
    pub tensors_done: u64,
    pub tensors_total: u64,
    pub percent: f64,
    pub elapsed_secs: u64,
    pub eta_secs: Option<u64>,
    pub bytes_written: u64,
    #[serde(default)]
    pub source_bytes: u64,
    #[serde(default)]
    pub source_precision: Option<String>,
    pub output_path: Option<String>,
    pub message: Option<String>,
    pub error: Option<String>,
}

#[derive(Default)]
pub struct QuantState {
    reinstall: bool,
    pub job: Option<QuantJobStatus>,
    pub cancel: Option<Arc<AtomicBool>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantToolInfo {
    pub installed: bool,
    pub path: Option<String>,
    pub source: String,
    pub job: Option<QuantJobStatus>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantRecipesResponse {
    pub recipe_key: String,
    pub has_imatrix: bool,
    pub imatrix_bytes: u64,
    pub cached: Vec<QuantRecipe>,
    pub presets: Vec<QuantRecipe>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantStartRequest {
    pub title: String,
    /// Optional indexed BF16/F16/F32 GGUF file paths already on disk.
    pub files: Vec<String>,
    /// Optional archived `model_id` in the `llma` Pack Store (if originals were deleted).
    pub archived_model_id: Option<String>,
    /// Key under `<store>/recipes/<recipe_key>/` (usually linked HF repo or sanitized model title).
    pub recipe_key: String,
    /// Name of a cached recipe (e.g. "UD-Q4_K_XL") or built-in preset (e.g. "Q4_K_M").
    pub recipe_name: String,
    /// Optional destination folder; defaults to the source model's folder or first library root.
    pub output_dir: Option<String>,
    /// Optional Hugging Face repo of the source master so the minted quant inherits publisher/logo metadata.
    #[serde(default)]
    pub source_repo: Option<String>,
    /// Explicit confirmation when requantizing an already-quantized GGUF model.
    #[serde(default)]
    pub allow_requantize: bool,
}

pub fn tool_info(library: &Library) -> QuantToolInfo {
    let state = library.quant.lock().unwrap();
    let path = quant_package::native().ok().map(|p| p.path(library))
        .filter(|p| !state.reinstall && p.is_file());
    let source = if path.is_some() { "local" } else { "missing" };
    let job = state.job.clone();
    QuantToolInfo {
        installed: path.is_some(),
        path: path.map(|p| p.to_string_lossy().into_owned()),
        source: source.to_owned(),
        job,
    }
}

pub fn recipe_key_for(repo: Option<&str>, title: &str) -> String {
    let raw = repo
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(title);
    sanitize_model_id(raw)
}

pub fn list_recipes(library: &Library, recipe_key: &str) -> QuantRecipesResponse {
    let store_root = library.archive_store_dir();
    let cached = load_recipes(&store_root, recipe_key);
    let imatrix_path = recipes_dir(&store_root, recipe_key)
        .ok()
        .map(|d| d.join("imatrix.gguf"));
    let imatrix_bytes = imatrix_path
        .as_ref()
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);
    QuantRecipesResponse {
        recipe_key: recipe_key.to_owned(),
        has_imatrix: imatrix_bytes > 0,
        imatrix_bytes,
        cached,
        presets: builtin_presets(),
    }
}

fn github_client() -> Result<Client, String> {
    Client::builder()
        .https_only(true)
        .referer(false)
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(180))
        .user_agent(concat!("LoadedLLM/", env!("CARGO_PKG_VERSION")))
        .redirect(redirect::Policy::custom(|attempt| {
            let trusted = attempt.url().host_str().is_some_and(|host| {
                [
                    "github.com",
                    "objects.githubusercontent.com",
                    "release-assets.githubusercontent.com",
                ]
                .iter()
                .any(|d| host == *d)
            });
            if attempt.previous().len() >= 8
                || attempt.url().scheme() != "https"
                || !trusted
                || !attempt.url().username().is_empty()
                || attempt.url().password().is_some()
                || attempt.url().port().is_some_and(|p| p != 443)
            {
                attempt.error("Blocked redirect outside GitHub release hosts")
            } else {
                attempt.follow()
            }
        }))
        .build()
        .map_err(|e| e.to_string())
}

pub fn install_quantizer(library: &Library) -> Result<String, String> {
    if library.inner.lock().unwrap().catalog.offline {
        return Err("Go online to install the verified quantizer.".into());
    }
    let message = quant_package::native()?.install(library, github_client()?)?;
    library.quant.lock().unwrap().reinstall = false;
    Ok(message)
}

/// One-time online helper: fetches Unsloth's `imatrix.gguf` (if published) + scrapes ONLY the
/// ~200 KB–4 MiB GGUF headers of each quant tier in `repo` via HTTP Range requests to save exact
/// offline `QuantRecipe` JSONs (~5 KB each).
pub fn fetch_recipes(
    library: &Library,
    repo: &str,
    recipe_key: &str,
) -> Result<QuantRecipesResponse, String> {
    let check_online = || -> Result<(), String> {
        if library.inner.lock().unwrap().catalog.offline {
            Err("Offline mode is on. Switch it off in Settings to fetch Unsloth recipes.".into())
        } else {
            Ok(())
        }
    };
    check_online()?;
    let repo = valid_repo(repo)?;
    let store_root = library.archive_store_dir();
    let dest_dir = recipes_dir(&store_root, recipe_key).map_err(|e| e.to_string())?;
    let (revision, files) = hub::list_repo_files(&repo)?;
    check_online()?;
    let client = hub::client()?;
    let dest_secure = secure_fs::Directory::create_tree(&dest_dir).map_err(|e| e.to_string())?;

    // 1. Download imatrix_unsloth.gguf / imatrix.gguf once (with pinned digest & secure staging)
    let imatrix_dest = dest_dir.join("imatrix.gguf");
    let mut cached_imatrix: Option<String> = imatrix_dest
        .is_file()
        .then(|| "imatrix.gguf".to_owned());

    if cached_imatrix.is_none() {
        let imatrix_remote = files
            .iter()
            .find(|f| {
                let low = f.name.to_ascii_lowercase();
                low.ends_with("imatrix_unsloth.gguf") || low == "imatrix.gguf" || low.ends_with("/imatrix.gguf")
            })
            .or_else(|| {
                files.iter().find(|f| {
                    let low = f.name.to_ascii_lowercase();
                    low.contains("imatrix") && (low.ends_with(".gguf") || low.ends_with(".dat"))
                })
            });

        if let Some(im) = imatrix_remote {
            let expected_size = im.size.filter(|&sz| sz > 0 && sz <= MAX_IMATRIX_BYTES);
            let expected_sha256 = im.hash.as_deref();
            if let (Some(expected_size), Some(expected_sha256)) = (expected_size, expected_sha256) {
                check_online()?;
                let url = hub::download_url(&repo, &revision, &im.name)?;
                let mut resp = hub::get(&client, url, Some(Duration::from_secs(120)), None)?;
                let identity_ok = resp
                    .headers()
                    .get("content-encoding")
                    .is_none_or(|v| v.as_bytes() == b"identity");
                if resp.status().is_success() && identity_ok {
                    let mut nonce = [0u8; 12];
                    if getrandom::fill(&mut nonce).is_ok() {
                        let nonce_hex: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
                        let stage_name = format!(".imatrix-{nonce_hex}.tmp");
                        if let Ok(mut out) =
                            dest_secure.file(OsStr::new(&stage_name), FileAccess::CreateStage)
                        {
                            use sha2::{Digest, Sha256};
                            use std::io::Write;
                            let mut hasher = Sha256::new();
                            let mut buf = [0u8; 64 * 1024];
                            let mut written = 0u64;
                            let mut ok = true;
                            loop {
                                if check_online().is_err() {
                                    ok = false;
                                    break;
                                }
                                match resp.read(&mut buf) {
                                    Ok(0) => break,
                                    Ok(n) => {
                                        written = written.saturating_add(n as u64);
                                        if written > expected_size {
                                            ok = false;
                                            break;
                                        }
                                        if out.write_all(&buf[..n]).is_err() {
                                            ok = false;
                                            break;
                                        }
                                        hasher.update(&buf[..n]);
                                    }
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            let digest_ok = ok
                                && written == expected_size
                                && out.sync_all().is_ok()
                                && format!("{:x}", hasher.finalize())
                                    .eq_ignore_ascii_case(expected_sha256);
                            if digest_ok
                                && dest_secure
                                    .publish_file(
                                        &out,
                                        OsStr::new(&stage_name),
                                        OsStr::new("imatrix.gguf"),
                                    )
                                    .is_ok()
                            {
                                cached_imatrix = Some("imatrix.gguf".to_owned());
                            } else {
                                let _ = dest_secure.delete_file(&out, OsStr::new(&stage_name));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Group all quantized .gguf files in the repo by quant label (e.g. UD-Q4_K_XL -> [shard1, shard2])
    let mut quant_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in &files {
        let low = f.name.to_ascii_lowercase();
        if !low.ends_with(".gguf")
            || low.contains("imatrix")
            || low.contains("mmproj")
            || low.contains("dflash")
            || low.contains("bf16")
            || low.contains("-f16")
            || low.contains("-f32")
        {
            continue;
        }
        if let Some(caps) = QUANT_TAG_RE.captures(&f.name) {
            let tag = caps["q"].to_ascii_uppercase();
            quant_groups.entry(tag).or_default().push(f.name.clone());
        }
    }

    // Prioritize the most popular quant tiers first (cap at 14 recipes so fetch stays < 5 seconds)
    let priority = |name: &str| -> usize {
        for (idx, pref) in [
            "UD-Q4_K_XL",
            "UD-Q4_K_M",
            "UD-Q5_K_XL",
            "UD-Q6_K_XL",
            "UD-Q3_K_XL",
            "UD-Q2_K_XL",
            "UD-IQ4_XS",
            "UD-IQ3_XXS",
            "UD-IQ2_XXS",
            "Q4_K_M",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "IQ4_XS",
        ]
        .iter()
        .enumerate()
        {
            if name == *pref {
                return idx;
            }
        }
        100
    };
    let mut ordered: Vec<(String, Vec<String>)> = quant_groups.into_iter().collect();
    ordered.sort_by(|a, b| priority(&a.0).cmp(&priority(&b.0)).then(a.0.cmp(&b.0)));
    ordered.truncate(14);

    for (quant_name, mut shard_files) in ordered {
        check_online()?;
        shard_files.sort();
        // Fetch ONLY the header of each shard (4 MiB initial range, retry 12 MiB if tokenizer array is huge)
        let mut header_bufs: Vec<Vec<u8>> = Vec::with_capacity(shard_files.len());
        let mut ok = true;
        for sf in &shard_files {
            check_online()?;
            let mut fetched = hub::fetch_range_bytes(&client, &repo, &revision, sf, 4 * 1024 * 1024);
            if let Ok(ref b) = fetched {
                if llma::parsers::parse_gguf_header_tensors(b).is_err() {
                    fetched = hub::fetch_range_bytes(&client, &repo, &revision, sf, 12 * 1024 * 1024);
                }
            }
            match fetched {
                Ok(b) if llma::parsers::parse_gguf_header_tensors(&b).is_ok() => {
                    header_bufs.push(b);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || header_bufs.is_empty() {
            continue;
        }
        let slices: Vec<&[u8]> = header_bufs.iter().map(|v| v.as_slice()).collect();
        if let Ok(recipe) = build_recipe_from_headers(
            &quant_name,
            Some(repo.clone()),
            &slices,
            cached_imatrix.clone(),
        ) {
            let _ = save_recipe(&store_root, recipe_key, &recipe);
        }
    }

    Ok(list_recipes(library, recipe_key))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct TrackedTempEntry {
    pub id: String,
    pub kind: String, // "restore_dir" | "staged_file" | "tool_dir"
    pub path: String,
    pub owner_pid: u32,
    pub file_id: Option<secure_fs::FileId>,
    pub parent_id: Option<secure_fs::FileId>,
    pub created_utc: u64,
}

static TEMP_REG_LOCK: LazyLock<std::sync::Mutex<()>> = LazyLock::new(|| std::sync::Mutex::new(()));
static TEMP_REG_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn temp_registry_path(data_dir: &Path) -> PathBuf {
    data_dir.join("quant-temp-registry.json")
}

fn load_temp_registry(data_dir: &Path) -> Vec<TrackedTempEntry> {
    let Ok(bytes) = fs::read(temp_registry_path(data_dir)) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

fn save_temp_registry(data_dir: &Path, entries: &[TrackedTempEntry]) {
    let path = temp_registry_path(data_dir);
    if entries.is_empty() {
        let _ = fs::remove_file(&path);
        return;
    }
    let Ok(bytes) = serde_json::to_vec(entries) else {
        return;
    };
    let seq = TEMP_REG_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = data_dir.join(format!(
        "quant-temp-registry.{}.{seq}.tmp",
        std::process::id()
    ));
    use std::io::Write;
    if let Ok(mut file) = fs::File::create_new(&tmp) {
        let written = file.write_all(&bytes).and_then(|_| file.sync_all());
        drop(file);
        if written.is_err() || fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

pub(crate) fn register_temp_path(
    data_dir: &Path,
    kind: &str,
    path: &Path,
    owner_pid: u32,
) -> Option<String> {
    let parent = path.parent()?;
    let parent_dir = secure_fs::Directory::open(parent).ok()?;
    let parent_id = parent_dir.id().ok();
    let file_id = if kind == "staged_file" {
        let name = path.file_name()?;
        parent_dir
            .file(name, FileAccess::Read)
            .ok()
            .and_then(|f| secure_fs::file_id(&f).ok())
    } else {
        secure_fs::Directory::open(path).ok().and_then(|d| d.id().ok())
    };
    parent_id?;
    file_id?;
    let id = format!(
        "{}-{}-{}",
        owner_pid,
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        TEMP_REG_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let entry = TrackedTempEntry {
        id: id.clone(),
        kind: kind.to_owned(),
        path: path.to_string_lossy().into_owned(),
        owner_pid,
        file_id,
        parent_id,
        created_utc: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    };
    let _g = TEMP_REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries = load_temp_registry(data_dir);
    entries.push(entry);
    save_temp_registry(data_dir, &entries);
    Some(id)
}

pub(crate) fn unregister_temp_entry(data_dir: &Path, id: &str) {
    let _g = TEMP_REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries = load_temp_registry(data_dir);
    let before = entries.len();
    entries.retain(|e| e.id != id);
    if entries.len() != before {
        save_temp_registry(data_dir, &entries);
    }
}

fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut std::ffi::c_void;
            fn GetExitCodeProcess(handle: *mut std::ffi::c_void, code: *mut u32) -> i32;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const STILL_ACTIVE: u32 = 259;
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return false;
            }
            let mut code = 0u32;
            let ok = GetExitCodeProcess(handle, &mut code) != 0;
            let _ = CloseHandle(handle);
            ok && code == STILL_ACTIVE
        }
    }
    #[cfg(unix)]
    {
        (unsafe { libc::kill(pid as libc::pid_t, 0) == 0 })
            || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
}

/// Safely clean up abandoned temporary quantization files/directories registered by dead
/// LoadedLLM processes. Never deletes by filename pattern or age; proves ownership via
/// parent directory ID, file/directory ID, non-symlink verification, and dead owner PID.
pub(crate) fn cleanup_abandoned_temps(data_dir: &Path) -> usize {
    let _g = TEMP_REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let entries = load_temp_registry(data_dir);
    if entries.is_empty() {
        return 0;
    }
    let mut keep = Vec::new();
    let mut cleaned = 0usize;
    for entry in entries {
        if is_pid_alive(entry.owner_pid) {
            // Active process still owns this temp entry — protect it!
            keep.push(entry);
            continue;
        }
        let target = PathBuf::from(&entry.path);
        let name = target.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let owned = match entry.kind.as_str() {
            "restore_dir" => name.starts_with(".llma-quant-tmp-"),
            "tool_dir" => name.starts_with("quant-") && target.starts_with(data_dir),
            "staged_file" => name.starts_with('.') && name.ends_with(".llma-quant.tmp"),
            _ => false,
        };
        if !owned || entry.file_id.is_none() || entry.parent_id.is_none() { continue; }
        let Ok(meta) = fs::symlink_metadata(&target) else {
            // A disconnected drive may return later.
            if target.parent().is_some_and(|p| !p.is_dir()) { keep.push(entry); }
            continue;
        };
        if crate::model::is_reparse(&meta) || meta.file_type().is_symlink() {
            // Refusing to touch a symlink/reparse point; drop untrusted registry entry.
            continue;
        }
        let verified = (|| -> bool {
            let Some(parent) = target.parent() else {
                return false;
            };
            let Ok(parent_dir) = secure_fs::Directory::open(parent) else {
                return false;
            };
            if entry.parent_id.is_some() && parent_dir.id().ok() != entry.parent_id {
                return false;
            }
            if entry.kind == "staged_file" {
                if !meta.is_file() {
                    return false;
                }
                let Some(name) = target.file_name() else {
                    return false;
                };
                if let Some(expected_id) = entry.file_id {
                    let actual_id = parent_dir
                        .file(name, FileAccess::Read)
                        .ok()
                        .and_then(|f| secure_fs::file_id(&f).ok());
                    if actual_id != Some(expected_id) {
                        return false;
                    }
                }
                true
            } else {
                if !meta.is_dir() {
                    return false;
                }
                if let Some(expected_id) = entry.file_id {
                    let actual_id = secure_fs::Directory::open(&target)
                        .ok()
                        .and_then(|d| d.id().ok());
                    if actual_id != Some(expected_id) {
                        return false;
                    }
                }
                true
            }
        })();

        if !verified {
            // Identity mismatch — do NOT delete; remove stale entry from registry.
            continue;
        }

        let rm_res = if entry.kind == "staged_file" {
            fs::remove_file(&target)
        } else {
            fs::remove_dir_all(&target)
        };
        if rm_res.is_ok() || !target.exists() {
            cleaned += 1;
        } else {
            // Interrupted/locked cleanup: keep entry so next startup retries!
            keep.push(entry);
        }
    }
    save_temp_registry(data_dir, &keep);
    cleaned
}

#[cfg(windows)]
struct WinJobObject {
    handle: *mut std::ffi::c_void,
}

#[cfg(windows)]
impl WinJobObject {
    /// Attach child process to a Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
    /// so `llama-quantize.exe` is guaranteed to terminate immediately if LoadedLLM exits or crashes.
    fn attach_child(child: &std::process::Child) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;
        #[repr(C)]
        struct IoCounters {
            read_op: u64,
            write_op: u64,
            other_op: u64,
            read_tx: u64,
            write_tx: u64,
            other_tx: u64,
        }
        #[repr(C)]
        struct BasicLimitInfo {
            per_process_user_time: i64,
            per_job_user_time: i64,
            limit_flags: u32,
            min_working_set: usize,
            max_working_set: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }
        #[repr(C)]
        struct ExtendedLimitInfo {
            basic: BasicLimitInfo,
            io: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory: usize,
            peak_job_memory: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn CreateJobObjectW(
                attrs: *mut std::ffi::c_void,
                name: *const u16,
            ) -> *mut std::ffi::c_void;
            fn SetInformationJobObject(
                job: *mut std::ffi::c_void,
                class: u32,
                info: *const std::ffi::c_void,
                len: u32,
            ) -> i32;
            fn AssignProcessToJobObject(
                job: *mut std::ffi::c_void,
                proc_handle: *mut std::ffi::c_void,
            ) -> i32;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        const JOB_OBJECT_EXTENDED_LIMIT_INFO: u32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: ExtendedLimitInfo = std::mem::zeroed();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFO,
                (&info as *const ExtendedLimitInfo).cast(),
                std::mem::size_of::<ExtendedLimitInfo>() as u32,
            );
            if ok == 0 {
                let _ = CloseHandle(job);
                return None;
            }
            if AssignProcessToJobObject(job, child.as_raw_handle().cast()) == 0 {
                let _ = CloseHandle(job);
                return None;
            }
            Some(Self { handle: job })
        }
    }
}

#[cfg(windows)]
impl Drop for WinJobObject {
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        if !self.handle.is_null() {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

fn estimate_quant_output_bytes(input_bytes: u64, base_type: &str, input_is_high_prec: bool) -> u64 {
    if !input_is_high_prec {
        // Requantizing an already-quantized GGUF: conservatively reserve 105% of input
        return ((input_bytes as f64) * 1.05).ceil() as u64;
    }
    let upper = base_type.to_ascii_uppercase();
    let ratio = if upper.starts_with("Q8") {
        0.58
    } else if upper.starts_with("Q6") {
        0.48
    } else if upper.starts_with("Q5") {
        0.42
    } else if upper.starts_with("Q4") || upper.starts_with("IQ4") || upper.contains("MXFP4") {
        0.35
    } else if upper.starts_with("Q3") || upper.starts_with("IQ3") {
        0.28
    } else if upper.starts_with("Q2") || upper.starts_with("IQ2") || upper.starts_with("IQ1") || upper.starts_with("TQ") {
        0.22
    } else {
        0.60
    };
    ((input_bytes as f64) * ratio).ceil() as u64
}

struct TempDirGuard {
    path: Option<PathBuf>,
    data_dir: PathBuf,
    reg_id: Option<String>,
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.path.take() {
            if fs::remove_dir_all(&dir).is_err() && dir.exists() { return; }
        }
        if let Some(id) = self.reg_id.take() {
            unregister_temp_entry(&self.data_dir, &id);
        }
    }
}

struct QuantJobExitGuard {
    lib: Arc<Library>,
    finished: bool,
}

impl Drop for QuantJobExitGuard {
    fn drop(&mut self) {
        if !self.finished {
            let mut st = self.lib.quant.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(j) = st.job.as_mut() {
                if j.state == "running" {
                    j.state = "failed".into();
                    j.error = Some("Quantization terminated unexpectedly.".into());
                }
            }
            st.cancel = None;
        }
    }
}

fn is_companion_gguf(p: &Path) -> bool {
    let fname = p
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if fname.contains("mmproj")
        || fname.contains("dflash")
        || fname.contains("dspark")
        || fname.contains("imatrix")
        || fname.starts_with("mtp-")
        || fname.starts_with("mtp_")
        || fname.starts_with("mtp.")
    {
        return true;
    }
    let parent = p
        .parent()
        .and_then(|d| d.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase().replace('_', "-"))
        .unwrap_or_default();
    matches!(
        parent.as_str(),
        "mtp"
            | "dflash"
            | "dspark"
            | "projector"
            | "vision-tower"
            | "vision-encoder"
            | "audio-tokenizer"
            | "audio-encoder"
    )
}

fn is_high_precision_gguf_name(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    // If a quantized token is present (e.g. `Qwen3-8B-BF16-Q4_K_M.gguf`), it is NOT high-precision.
    if detect_quant_token(&u).is_some() {
        return false;
    }
    u.contains("BF16") || u.contains("F16") || u.contains("FP16") || u.contains("F32") || u.contains("FP32")
}

pub(crate) fn detect_quant_token(text: &str) -> Option<String> {
    static QUANT_TOK: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:^|[-_./\\])((?:UD-)?(?:IQ[1-4]_[A-Z0-9]+|Q[1-8]_K(?:_[A-Z0-9]+)?|Q[458]_[01]|TQ[12]_0|NVFP4|MXFP4(?:_MOE)?))(?:$|[-_./\\])").unwrap()
    });
    QUANT_TOK
        .captures(text)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_ascii_uppercase())
}

pub(crate) fn quant_bit_width(label: &str) -> Option<f32> {
    let u = label.trim().to_ascii_uppercase();
    if u.is_empty() {
        return None;
    }
    if u.contains("F32") || u.contains("FP32") {
        return Some(32.0);
    }
    if u.contains("BF16") || u.contains("F16") || u.contains("FP16") {
        return Some(16.0);
    }
    if u.contains("MXFP4") || u.contains("NVFP4") {
        return Some(4.0);
    }
    if let Some(cap) = Regex::new(r"(?i)(?:IQ|TQ|Q)(\d+)").ok()?.captures(&u) {
        if let Ok(bits) = cap[1].parse::<f32>() {
            if (1.0..=8.0).contains(&bits) {
                return Some(bits);
            }
        }
    }
    None
}

pub(crate) fn validate_quantize_precision(
    source_precision: Option<&str>,
    target_recipe: &str,
    target_base_type: &str,
    allow_requantize: bool,
) -> Result<bool, String> {
    let Some(src) = source_precision.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(false);
    };
    let Some(src_bits) = quant_bit_width(src) else {
        return Ok(false);
    };
    if src_bits >= 16.0 {
        return Ok(false);
    }
    let tgt_bits = quant_bit_width(target_recipe).or_else(|| quant_bit_width(target_base_type));
    if let Some(tb) = tgt_bits {
        if tb >= src_bits {
            return Err(format!(
                "Cannot quantize from {src} to {target_recipe}. Increasing or matching bit width cannot recover precision already lost during quantization, and produces a larger file with worse quality. Choose a lower-precision target or start from a BF16/F16 model."
            ));
        }
    }
    if !allow_requantize {
        return Err(format!(
            "This model is already quantized ({src}). Requantizing can reduce quality compared to quantizing from BF16/F16. Confirm requantization to continue."
        ));
    }
    Ok(true)
}

/// Silently prefetch Unsloth/HF GGUF recipes + `imatrix.gguf` in the background when a user
/// downloads a BF16/F16/F32 GGUF from Hugging Face so they're already cached for offline use.
pub fn prefetch_recipes_bg(library: Arc<Library>, repo: String) {
    if library.inner.lock().unwrap().catalog.offline {
        return;
    }
    let key = recipe_key_for(Some(&repo), &repo);
    let store_root = library.archive_store_dir();
    if !load_recipes(&store_root, &key).is_empty() {
        return;
    }
    thread::spawn(move || {
        let _ = fetch_recipes(&library, &repo, &key);
    });
}

/// Find the primary BF16/F16/F32 GGUF (or first shard `00001-of-`) in a list of paths,
/// strictly excluding companion files (`mmproj`, `mtp`, `dflash`, `dspark`, `imatrix`).
fn find_first_gguf_shard(paths: &[PathBuf]) -> Option<PathBuf> {
    let mut ggufs: Vec<&PathBuf> = paths
        .iter()
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && !is_companion_gguf(p)
        })
        .collect();
    ggufs.sort_by(|a, b| {
        let a_name = a.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let b_name = b.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let a_hp = is_high_precision_gguf_name(a_name);
        let b_hp = is_high_precision_gguf_name(b_name);
        let a_first = a_name.contains("00001-of-");
        let b_first = b_name.contains("00001-of-");
        let a_size = fs::metadata(a).map(|m| m.len()).unwrap_or(0);
        let b_size = fs::metadata(b).map(|m| m.len()).unwrap_or(0);
        b_hp.cmp(&a_hp)
            .then_with(|| b_first.cmp(&a_first))
            .then_with(|| b_size.cmp(&a_size))
            .then_with(|| a.cmp(b))
    });
    ggufs.first().map(|p| (*p).clone())
}

fn clean_filename_stem(title: &str) -> String {
    let mut s: String = title
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let trimmed = s.trim_matches(['-', '_', '.']);
    let base = if trimmed.is_empty() {
        "model".to_owned()
    } else {
        trimmed.chars().take(96).collect::<String>()
    };
    if secure_fs::validate_segment(OsStr::new(&base)).is_ok() {
        base
    } else {
        format!("m-{base}")
    }
}

fn verify_library_dest_dir(library: &Library, target: &Path) -> Result<PathBuf, String> {
    let roots = library.inner.lock().unwrap().catalog.roots.clone();
    let matched = roots.iter().any(|root| {
        if root.issue.is_some() {
            return false;
        }
        let base = PathBuf::from(display_path(&root.path));
        target.strip_prefix(&base).is_ok_and(|rel| {
            rel.components().all(|c| matches!(c, Component::Normal(_)))
        }) && secure_fs::Directory::open(&base)
            .and_then(|d| d.id())
            .is_ok_and(|id| Some(id) == root.identity)
    });
    if !matched {
        return Err(
            "Output folder must be inside an active library folder. Re-add the folder if it changed."
                .into(),
        );
    }
    secure_fs::Directory::create_tree(target).map_err(|e| e.to_string())?;
    Ok(target.to_path_buf())
}

/// Start an offline quantization job in the background (works from either an active BF16 GGUF on disk
/// OR directly from an archived BF16 GGUF in the `llma` Pack Store with automatic temp cleanup).
pub fn start_quantize(library: &Arc<Library>, mut req: QuantStartRequest) -> Result<(), String> {
    if crate::updates::is_updating() {
        return Err("An update is being installed. Wait for the restart.".into());
    }
    let package = quant_package::native()?;
    let tools = package.prepare(library).inspect_err(|_| {
        library.quant.lock().unwrap().reinstall = true;
    })?;
    let quantizer_exe = tools.path().join(package.executable);

    // Resolve recipe (cached Unsloth header recipe first, otherwise built-in preset)
    let store_dir = library.archive_store_dir();
    if let Some(id) = req.archived_model_id.as_deref().filter(|_| req.files.is_empty()) {
        let manifest = PackStore::open(&store_dir)
            .and_then(|store| store.load_manifest(id))
            .map_err(|e| format!("Could not read archive manifest: {e}"))?;
        if let Some(repo) = manifest.source_repo.as_deref().and_then(|r| valid_repo(r).ok()) {
            req.recipe_key = recipe_key_for(Some(&repo), &req.title);
            req.source_repo = Some(repo);
        }
    }
    let cached = load_recipes(&store_dir, &req.recipe_key);
    let recipe = cached
        .into_iter()
        .find(|r| r.name.eq_ignore_ascii_case(&req.recipe_name))
        .or_else(|| {
            builtin_presets()
                .into_iter()
                .find(|r| r.name.eq_ignore_ascii_case(&req.recipe_name))
        })
        .ok_or_else(|| format!("Unknown quantization recipe '{}'.", req.recipe_name))?;
    recipe
        .validate()
        .map_err(|e| format!("Invalid quantization recipe: {e}"))?;

    // Check if an imatrix.gguf is cached for this model (verified non-symlink, single-link)
    let imatrix_name = recipe.imatrix_file.as_deref().unwrap_or("imatrix.gguf");
    let imatrix_path = if secure_fs::validate_segment(OsStr::new(imatrix_name)).is_ok() {
        recipes_dir(&store_dir, &req.recipe_key)
            .ok()
            .and_then(|d| {
                let dir = secure_fs::Directory::open(&d).ok()?;
                let _file = dir.file(OsStr::new(imatrix_name), FileAccess::Read).ok()?;
                Some(d.join(imatrix_name))
            })
    } else {
        None
    };

    // Validate active GGUF files if provided and capture indexed header precision
    let mut active_paths: Vec<PathBuf> = Vec::new();
    let mut precisions = BTreeMap::new();
    for p in &req.files {
        let rec = library.file(p)?;
        scanner::checked_file(&rec, FileAccess::Read)
            .map_err(|e| format!("Cannot read {}. Rescan the model folder. {e}", rec.filename))?;
        let path = PathBuf::from(display_path(&rec.path));
        if let Some(precision) = rec.facts.quantization.filter(|q| quant_bit_width(q).is_some()) {
            precisions.insert(path.clone(), precision);
        }
        active_paths.push(path);
    }

    let active_gguf = find_first_gguf_shard(&active_paths);
    if active_gguf.is_none() && req.archived_model_id.is_none() {
        return Err(
            "No GGUF weight file found for this model. (Note: llama-quantize requires a GGUF model file, not SafeTensors or a vision projector.)"
                .into(),
        );
    }

    let inferred_source_precision = active_gguf.as_ref().and_then(|p| precisions.remove(p)).or_else(|| {
        if let Some(ref g) = active_gguf {
            let name = g.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            detect_quant_token(name).or_else(|| {
                if is_high_precision_gguf_name(name) {
                    let u = name.to_ascii_uppercase();
                    if u.contains("BF16") { Some("BF16".into()) }
                    else if u.contains("F32") || u.contains("FP32") { Some("F32".into()) }
                    else { Some("F16".into()) }
                } else {
                    None
                }
            })
        } else if let Some(ref mid) = req.archived_model_id {
            PackStore::open(&store_dir)
                .ok()
                .and_then(|s| s.load_manifest(mid).ok())
                .and_then(|m| {
                    m.files.iter()
                        .filter(|f| f.format.eq_ignore_ascii_case("GGUF") && !is_companion_gguf(Path::new(&f.rel_path)))
                        .max_by_key(|f| {
                            let name = Path::new(&f.rel_path).file_name().unwrap_or_default().to_string_lossy();
                            (is_high_precision_gguf_name(&name), name.contains("00001-of-"), f.byte_len, std::cmp::Reverse(&f.rel_path))
                        })
                        .and_then(|f| {
                            let name = Path::new(&f.rel_path).file_name()?.to_str()?;
                            detect_quant_token(name).or_else(|| {
                                let upper = name.to_ascii_uppercase();
                                ["BF16", "FP16", "F16", "FP32", "F32"].iter()
                                    .find(|v| upper.contains(**v)).map(|v| v.to_string())
                            })
                        })
                })
        } else {
            None
        }
    });
    let requires_requantize_flag = validate_quantize_precision(
        inferred_source_precision.as_deref(),
        &recipe.name,
        &recipe.base_type,
        req.allow_requantize,
    )?;

    // Determine destination folder (strictly contained inside a verified library root)
    let dest_dir = if let Some(custom) = req.output_dir.as_deref().filter(|s| !s.trim().is_empty())
    {
        verify_library_dest_dir(library, Path::new(&display_path(custom)))?
    } else if let Some(ref g) = active_gguf {
        let parent = g
            .parent()
            .ok_or("Could not determine the model's parent folder.")?;
        verify_library_dest_dir(library, parent)?
    } else {
        // Temporary recovery and final output share a library volume.
        let roots = library.inner.lock().unwrap().catalog.roots.clone();
        let root = roots.iter()
            .filter(|root| root.issue.is_none())
            .min_by_key(|root| {
                let base = PathBuf::from(display_path(&root.path));
                (!store_dir.starts_with(&base), base.components().next() != store_dir.components().next())
            })
            .ok_or("Add a library folder first to save the quantized model.")?;
        let path = PathBuf::from(display_path(&root.path));
        let folder = secure_fs::Directory::open(&path).map_err(|e| e.to_string())?;
        if Some(folder.id().map_err(|e| e.to_string())?) != root.identity {
            return Err("The library folder changed. Re-add it before quantizing.".into());
        }
        path
    };

    // Disk-space preflight on destination drive accounting for BOTH intermediate restored master
    // (if archived) AND estimated quantized output + safety reserve!
    let source_total_bytes: u64 = {
        let (restore_bytes, input_bytes, high_prec) = if let Some(ref g) = active_gguf {
            let len: u64 = active_paths
                .iter()
                .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
                .sum();
            let len = if len > 0 { len } else { fs::metadata(g).map(|m| m.len()).unwrap_or(0) };
            (0u64, len, !requires_requantize_flag)
        } else {
            let model_id = req.archived_model_id.as_deref().unwrap();
            let store = PackStore::open(&store_dir)
                .map_err(|e| format!("Could not open archive store: {e}"))?;
            let manifest = store
                .load_manifest(model_id)
                .map_err(|e| format!("Could not read archive manifest: {e}"))?;
            (
                manifest.original_bytes,
                manifest.original_bytes,
                !requires_requantize_flag,
            )
        };
        let est_out = estimate_quant_output_bytes(input_bytes, &recipe.base_type, high_prec);
        let needed = restore_bytes
            .saturating_add(est_out)
            .saturating_add(crate::archive::DISK_PREFLIGHT_RESERVE);
        crate::archive::check_disk_space(&dest_dir, needed, "quantize this model")?;
        input_bytes
    };

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let _start = crate::archive::reserve_job_start(library)?;
        let mut st = library.quant.lock().unwrap();
        if st.job.as_ref().is_some_and(|j| j.state == "running") {
            return Err("A quantization job is already running.".into());
        }
        st.cancel = Some(Arc::clone(&cancel));
        st.job = Some(QuantJobStatus {
            state: "running".into(),
            stage: if active_gguf.is_some() {
                "quantizing"
            } else {
                "restoring"
            }
            .into(),
            model_title: req.title.clone(),
            recipe_name: recipe.name.clone(),
            tensors_done: 0,
            tensors_total: recipe.tensor_count as u64,
            percent: 0.0,
            elapsed_secs: 0,
            eta_secs: None,
            bytes_written: 0,
            source_bytes: source_total_bytes,
            source_precision: inferred_source_precision.clone(),
            output_path: None,
            message: None,
            error: None,
        });
    }

    let lib = Arc::clone(library);
    let data_dir_for_reg = library.data_dir.clone();
    let tool_reg_id = register_temp_path(
        &data_dir_for_reg,
        "tool_dir",
        tools.path(),
        std::process::id(),
    );
    thread::spawn(move || {
        let mut job_guard = QuantJobExitGuard {
            lib: Arc::clone(&lib),
            finished: false,
        };
        let _tool_reg_cleanup = TempDirGuard {
            path: None, // `tools` TempDir owns actual removal; guard only unregisters registry entry
            data_dir: data_dir_for_reg.clone(),
            reg_id: tool_reg_id,
        };
        let mut fail = |msg: String, cancelled: bool| {
            let mut st = lib.quant.lock().unwrap();
            if let Some(j) = st.job.as_mut() {
                j.state = if cancelled { "cancelled" } else { "failed" }.into();
                j.eta_secs = None;
                j.error = Some(msg);
            }
            st.cancel = None;
            job_guard.finished = true;
        };

        let mut _temp_guard = TempDirGuard {
            path: None,
            data_dir: data_dir_for_reg.clone(),
            reg_id: None,
        };

        // 1. Prepare BF16 GGUF input (either direct from disk or temp-restored from llma Pack Store)
        let input_gguf = if let Some(path) = active_gguf {
            path
        } else {
            let model_id = req.archived_model_id.as_deref().unwrap();
            let store = match PackStore::open(&store_dir) {
                Ok(s) => s,
                Err(e) => {
                    fail(format!("Could not open archive store: {e}"), false);
                    return;
                }
            };
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let tmp_restore_dir = dest_dir.join(format!(".llma-quant-tmp-{stamp}"));
            if let Err(e) = fs::create_dir(&tmp_restore_dir) {
                fail(format!("Cannot create a private restore folder: {e}"), false);
                return;
            }
            _temp_guard.path = Some(tmp_restore_dir.clone());
            _temp_guard.reg_id = register_temp_path(
                &data_dir_for_reg,
                "restore_dir",
                &tmp_restore_dir,
                std::process::id(),
            );

            let lib_prog = Arc::clone(&lib);
            let restore_started = Instant::now();
            let restored = store.restore_model(model_id, &tmp_restore_dir, false, Some(&cancel), |ev| {
                if let Ok(mut st) = lib_prog.quant.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        let elapsed = restore_started.elapsed().as_secs();
                        j.stage = "restoring".into();
                        j.elapsed_secs = elapsed;
                        j.bytes_written = ev.bytes_done;
                        j.percent = if ev.bytes_total > 0 {
                            (ev.bytes_done as f64 / ev.bytes_total as f64) * 35.0
                        } else {
                            0.0
                        };
                        j.eta_secs = if ev.speed_bps > 0
                            && ev.bytes_total > ev.bytes_done
                            && elapsed >= 2
                        {
                            Some((ev.bytes_total - ev.bytes_done) / ev.speed_bps)
                        } else {
                            None
                        };
                    }
                }
            });
            match restored {
                Ok(paths) => match find_first_gguf_shard(&paths) {
                    Some(g) => g,
                    None => {
                        fail(
                            "Archived model does not contain a GGUF file (llama-quantize requires a BF16/F16 GGUF master)."
                                .into(),
                            false,
                        );
                        return;
                    }
                },
                Err(e) => {
                    let was_cancel = cancel.load(Ordering::Relaxed);
                    fail(
                        if was_cancel {
                            "Quantization cancelled.".into()
                        } else {
                            format!("Failed to restore BF16 master: {e}")
                        },
                        was_cancel,
                    );
                    return;
                }
            }
        };

        if cancel.load(Ordering::Relaxed) {
            fail("Quantization cancelled.".into(), true);
            return;
        }

        // 2. Build output paths in a dedicated recipe subfolder so the minted quant appears
        //    as its own model card in the Library while staying inside the source model's folder.
        let stem = clean_filename_stem(&req.title);
        let recipe_clean = clean_filename_stem(&recipe.name);
        let quant_dir = dest_dir.join(&recipe_clean);
        let quant_secure = match secure_fs::Directory::create_tree(&quant_dir) {
            Ok(d) => d,
            Err(e) => {
                fail(format!("Failed to create output folder: {e}"), false);
                return;
            }
        };
        let mut nonce = [0u8; 16];
        if let Err(e) = getrandom::fill(&mut nonce) {
            fail(format!("Failed to generate staging filename: {e}"), false);
            return;
        }
        let nonce_hex: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
        let staged_name = format!(".{stem}-{nonce_hex}.llma-quant.tmp");
        let staged_out = quant_dir.join(&staged_name);

        {
            let mut st = lib.quant.lock().unwrap();
            if let Some(j) = st.job.as_mut() {
                j.stage = "quantizing".into();
                j.bytes_written = 0;
                j.eta_secs = None;
            }
        }

        // 3. Build llama-quantize command
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        // Unknown precision must never bypass the explicit confirmation gate.
        let allow_requant = requires_requantize_flag;
        // Keep the private verified tool directory alive until the child exits.
        let mut cmd = Command::new(&quantizer_exe);
        cmd.env_clear();
        #[cfg(windows)]
        let keep_vars: &[&str] = &["SYSTEMROOT", "WINDIR", "TEMP", "TMP"];
        #[cfg(not(windows))]
        let keep_vars: &[&str] = &["HOME", "TMPDIR"];
        for var in keep_vars {
            if let Some(val) = std::env::var_os(var) {
                cmd.env(var, val);
            }
        }
        // Only load the matching shared libraries from this verified extraction.
        #[cfg(target_os = "linux")]
        {
            if tools.path().as_os_str().as_encoded_bytes().iter().any(|b| matches!(b, b':' | b';' | b'$')) {
                fail("The Linux app data path cannot contain :, ; or $ for quantization.".into(), false);
                return;
            }
            cmd.env("LD_LIBRARY_PATH", tools.path());
        }
        cmd.current_dir(tools.path());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.stdout(Stdio::null()).stderr(Stdio::piped());
        if allow_requant {
            cmd.arg("--allow-requantize");
        }
        if let Some(ref im) = imatrix_path {
            cmd.arg("--imatrix").arg(im);
        }
        for (pattern, gtype) in &recipe.tensor_types {
            cmd.arg("--tensor-type").arg(format!("{pattern}={gtype}"));
        }
        cmd.arg(&input_gguf)
            .arg(&staged_out)
            .arg(&recipe.base_type)
            .arg(threads.to_string());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                fail(format!("Failed to launch llama-quantize: {e}"), false);
                return;
            }
        };
        #[cfg(windows)]
        let Some(_child_job) = WinJobObject::attach_child(&child) else {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&staged_out);
            fail("Windows could not monitor the quantizer process. Check application restrictions.".into(), false);
            return;
        };

        // Parse live progress from stderr (`[  142/  912] ...`) while watching cancel flag
        let stderr = child.stderr.take();
        let last_err_lines = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let err_lines_bg = Arc::clone(&last_err_lines);
        let lib_prog = Arc::clone(&lib);
        let had_restore = _temp_guard.path.is_some();

        let stderr_thread = thread::spawn(move || {
            if let Some(pipe) = stderr {
                let reader = BufReader::new(pipe);
                for line in reader.lines().map_while(Result::ok) {
                    if let Some(caps) = PROGRESS_RE.captures(&line) {
                        if let (Ok(done), Ok(tot)) =
                            (caps[1].parse::<u64>(), caps[2].parse::<u64>())
                        {
                            if let Ok(mut st) = lib_prog.quant.try_lock() {
                                if let Some(j) = st.job.as_mut() {
                                    j.tensors_done = done;
                                    j.tensors_total = tot;
                                    let q_pct = if tot > 0 {
                                        (done as f64 / tot as f64) * 100.0
                                    } else {
                                        0.0
                                    };
                                    j.percent = if had_restore {
                                        35.0 + q_pct * 0.65
                                    } else {
                                        q_pct
                                    };
                                }
                            }
                        }
                    } else if !line.trim().is_empty()
                        && !line.contains("applying manual override")
                    {
                        if let Ok(mut buf) = err_lines_bg.lock() {
                            if buf.len() >= 12 {
                                buf.remove(0);
                            }
                            buf.push(line);
                        }
                    }
                }
            }
        });

        let quant_started = Instant::now();
        let mut last_tick = Instant::now();
        let mut staged_reg_guard = TempDirGuard {
            path: None,
            data_dir: data_dir_for_reg.clone(),
            reg_id: None,
        };
        let status = loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_thread.join();
                let _ = fs::remove_file(&staged_out);
                let _ = fs::remove_dir(&quant_dir);
                drop(staged_reg_guard);
                fail("Quantization cancelled.".into(), true);
                return;
            }
            if last_tick.elapsed() >= Duration::from_millis(450) {
                last_tick = Instant::now();
                if staged_reg_guard.reg_id.is_none() && staged_out.is_file() {
                    staged_reg_guard.reg_id = register_temp_path(
                        &data_dir_for_reg,
                        "staged_file",
                        &staged_out,
                        std::process::id(),
                    );
                }
                let elapsed = quant_started.elapsed().as_secs();
                let written = fs::metadata(&staged_out).map(|m| m.len()).unwrap_or(0);
                if let Ok(mut st) = lib.quant.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        j.elapsed_secs = elapsed;
                        j.bytes_written = written;
                        let pct = if had_restore {
                            ((j.percent - 35.0) / 0.65).max(0.0)
                        } else {
                            j.percent
                        };
                        j.eta_secs = if pct >= 2.0 && pct < 99.5 && elapsed >= 2 {
                            Some(((elapsed as f64) * (100.0 - pct) / pct).round() as u64)
                        } else {
                            None
                        };
                    }
                }
            }
            match child.try_wait() {
                Ok(Some(st)) => break Ok(st),
                Ok(None) => thread::sleep(Duration::from_millis(120)),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(e);
                }
            }
        };
        let _ = stderr_thread.join();
        if cancel.load(Ordering::Acquire) {
            let _ = fs::remove_file(&staged_out);
            fail("Quantization cancelled.".into(), true);
            return;
        }

        match status {
            Ok(st) if st.success() => {
                // Open staged file through secure_fs (rejects symlinks/hardlinks) and verify GGUF structure
                let mut staged_file =
                    match quant_secure.file(OsStr::new(&staged_name), FileAccess::ResumeStage) {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = fs::remove_file(&staged_out);
                            fail(format!("Failed to verify quantized GGUF: {e}"), false);
                            return;
                        }
                    };
                let valid = staged_file.sync_all().and_then(|_| {
                    llma::parsers::validate_quantized_gguf(&mut staged_file)
                }).is_ok();
                if !valid {
                    let _ = quant_secure.delete_file(&staged_file, OsStr::new(&staged_name));
                    fail("llama-quantize finished without producing a valid GGUF file.".into(), false);
                    return;
                }
                let mut published_name: Option<String> = None;
                for n in 1u32..=9999 {
                    let candidate = if n == 1 {
                        format!("{stem}-{recipe_clean}.gguf")
                    } else {
                        format!("{stem}-{recipe_clean}-{n}.gguf")
                    };
                    match quant_secure.publish_file(
                        &staged_file,
                        OsStr::new(&staged_name),
                        OsStr::new(&candidate),
                    ) {
                        Ok(()) => {
                            published_name = Some(candidate);
                            break;
                        }
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                        Err(e) => {
                            let _ = quant_secure.delete_file(&staged_file, OsStr::new(&staged_name));
                            fail(format!("Failed to finalize quantized GGUF: {e}"), false);
                            return;
                        }
                    }
                }
                drop(staged_file);
                let Some(final_name) = published_name else {
                    let _ = fs::remove_file(&staged_out);
                    fail("Could not choose a unique filename for the quantized GGUF.".into(), false);
                    return;
                };
                let final_out = quant_dir.join(&final_name);
                // Canonicalize to the `\\?\...` path format used by `scanner.rs`, link the source
                // Hugging Face repo (for logo/params/capabilities), and tag publisher as "Personal".
                let canonical_out = fs::canonicalize(&final_out).unwrap_or_else(|_| final_out.clone());
                if let Some(group) = scanner::download_group(&canonical_out.to_string_lossy()) {
                    let repo_link = recipe
                        .source_repo
                        .as_deref()
                        .or(req.source_repo.as_deref())
                        .and_then(|r| valid_repo(r).ok());
                    let _ = lib.edit(|cat| {
                        if let Some(repo_id) = repo_link.clone() {
                            cat.automatic.entry(group.clone()).or_insert(repo_id);
                        }
                        let profile = cat.profiles.entry(group).or_default();
                        if profile.facts.organization.is_none() {
                            profile.facts.organization = Some("Personal".to_owned());
                        }
                        if profile.notes.is_empty() {
                            profile.notes = format!(
                                "Quantized locally ({}) with LoadedLLM.",
                                recipe.name
                            );
                        }
                        Ok(())
                    });
                }
                // Drop temp restored BF16 immediately before scanning
                drop(_temp_guard);
                lib.request_scan(true);

                let final_bytes = fs::metadata(&final_out).map(|m| m.len()).unwrap_or(0);
                let final_elapsed = quant_started.elapsed().as_secs();
                let mut state = lib.quant.lock().unwrap();
                if let Some(j) = state.job.as_mut() {
                    j.state = "done".into();
                    j.stage = "done".into();
                    j.percent = 100.0;
                    if j.tensors_total > 0 {
                        j.tensors_done = j.tensors_total;
                    }
                    if final_bytes > 0 {
                        j.bytes_written = final_bytes;
                    }
                    j.elapsed_secs = final_elapsed;
                    j.eta_secs = None;
                    j.output_path = Some(final_out.to_string_lossy().into_owned());
                    j.message = Some(format!(
                        "Created {} • {}",
                        recipe.name,
                        final_out
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                    ));
                }
                state.cancel = None;
                drop(staged_reg_guard);
                job_guard.finished = true;
            }
            Ok(st) => {
                let _ = fs::remove_file(&staged_out);
                let _ = fs::remove_dir(&quant_dir);
                let tail = last_err_lines
                    .lock()
                    .ok()
                    .map(|v| v.join(" | "))
                    .unwrap_or_default();
                fail(
                    format!(
                        "llama-quantize exited with code {:?}. {}",
                        st.code(),
                        tail
                    ),
                    false,
                );
            }
            Err(e) => {
                let _ = fs::remove_file(&staged_out);
                fail(format!("Error waiting for llama-quantize: {e}"), false);
            }
        }
    });

    Ok(())
}

pub fn cancel_job(library: &Library) {
    let st = library.quant.lock().unwrap();
    if let Some(flag) = &st.cancel {
        flag.store(true, Ordering::Relaxed);
    }
}

pub fn clear_job(library: &Library) {
    let mut st = library.quant.lock().unwrap();
    if st.job.as_ref().is_none_or(|j| j.state != "running") {
        st.job = None;
        st.cancel = None;
    }
}

#[test]
#[ignore = "executes the digest-verified native quantizer on synthetic tensors"]
fn native_quantizer_roundtrip() {
    fn string(buf: &mut Vec<u8>, value: &str) {
        buf.extend((value.len() as u64).to_le_bytes());
        buf.extend(value.as_bytes());
    }
    let tmp = tempfile::tempdir().unwrap();
    let lib = Library::open(tmp.path().join("profile")).unwrap();
    let package = quant_package::native().unwrap();
    let dest = package.path(&lib);
    fs::copy(PathBuf::from(std::env::var_os("LOADEDLLM_PACKAGE_FIXTURES").unwrap())
        .join(dest.file_name().unwrap()), dest).unwrap();
    let root = tmp.path().join("models");
    fs::create_dir(&root).unwrap();
    let mut buf = b"GGUF".to_vec();
    buf.extend(3u32.to_le_bytes());
    buf.extend(1u64.to_le_bytes());
    buf.extend(9u64.to_le_bytes());
    string(&mut buf, "general.architecture");
    buf.extend(8u32.to_le_bytes());
    string(&mut buf, "llama");
    for (name, value) in [("general.file_type", 1u32), ("llama.context_length", 128),
        ("llama.embedding_length", 256), ("llama.block_count", 1), ("llama.feed_forward_length", 512),
        ("llama.attention.head_count", 4), ("llama.attention.head_count_kv", 4)] {
        string(&mut buf, name);
        buf.extend(4u32.to_le_bytes());
        buf.extend(value.to_le_bytes());
    }
    string(&mut buf, "llama.attention.layer_norm_rms_epsilon");
    buf.extend(6u32.to_le_bytes());
    buf.extend(0.00001f32.to_le_bytes());
    string(&mut buf, "blk.0.attn_q.weight");
    buf.extend(2u32.to_le_bytes());
    buf.extend(256u64.to_le_bytes());
    buf.extend(256u64.to_le_bytes());
    buf.extend(1u32.to_le_bytes());
    buf.extend(0u64.to_le_bytes());
    buf.resize(buf.len().next_multiple_of(32), 0);
    for i in 0..65536 { buf.extend((0x3000u16 + (i % 4096) as u16).to_le_bytes()); }
    let input = root.join("fixture-F16.gguf");
    fs::write(&input, &buf).unwrap();
    lib.add_roots(vec![root]).unwrap();
    lib.scan_now().unwrap();
    lib.edit(|cat| { cat.offline = true; Ok(()) }).unwrap();
    let files: Vec<_> = lib.inner.lock().unwrap().catalog.files.keys().cloned().collect();
    let store = PackStore::open(lib.archive_store_dir()).unwrap();
    let data = llma::store::ArchiveInput {
        model_id: "fixture".into(), title: "fixture".into(), source_root: String::new(),
        source_repo: Some("owner/fixture".into()),
        files: vec![(input.clone(), "fixture-F16.gguf".into())],
    };
    store.archive_model(&data, llma::format::CompressionMode::Balanced, None, |_| {}).unwrap();
    let mut cached = builtin_presets().into_iter().find(|r| r.name == "Q4_K_M").unwrap();
    cached.name = "cached-Q4_K_M".into();
    let key = recipe_key_for(Some("owner/fixture"), "fixture");
    save_recipe(&lib.archive_store_dir(), &key, &cached).unwrap();
    for archived in [false, true] {
        if archived {
            fs::remove_file(&input).unwrap();
            lib.scan_now().unwrap();
        }
        start_quantize(&lib, QuantStartRequest {
            title: "fixture".into(), files: if archived { vec![] } else { files.clone() },
            archived_model_id: archived.then(|| "fixture".into()), recipe_key: "fixture".into(),
            recipe_name: if archived { cached.name.clone() } else { "Q4_K_M".into() }, output_dir: None, source_repo: None, allow_requantize: false,
        }).unwrap();
        let start = std::time::Instant::now();
        loop {
            let job = lib.quant.lock().unwrap().job.clone().unwrap();
            if job.state != "running" {
                assert_eq!(job.state, "done", "{:?}", job.error);
                let mut output = fs::File::open(job.output_path.unwrap()).unwrap();
                llma::parsers::validate_quantized_gguf(&mut output).unwrap();
                assert!(output.metadata().unwrap().len() < buf.len() as u64);
                if archived {
                    assert!(!input.exists());
                    assert!(lib.inner.lock().unwrap().catalog.automatic.values().any(|r| r == "owner/fixture"));
                } else {
                    assert_eq!(fs::read(&input).unwrap(), buf);
                }
                assert!(!fs::read_dir(input.parent().unwrap()).unwrap().flatten()
                    .any(|f| f.file_name().to_string_lossy().starts_with(".llma-quant-tmp-")));
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(30));
            thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn quant_recipe_tags_match_complete_names_only() {
    for (file, expected) in [
        ("gemma-Q4_K_M.gguf", "Q4_K_M"),
        ("UD-Q4_K_XL/model-00001-of-00002.gguf", "UD-Q4_K_XL"),
        ("gemma-IQ4_XS.gguf", "IQ4_XS"),
        ("gemma-Q6_K_00001.gguf", "Q6_K"),
    ] {
        assert_eq!(&QUANT_TAG_RE.captures(file).unwrap()["q"], expected);
    }
    assert!(!QUANT_TAG_RE.is_match("gemma-Q4_K_M2.gguf"));
    assert!(!QUANT_TAG_RE.is_match("gemma-Q4_K_More.gguf"));
}

#[test]
fn phase2b_quantize_precision_validation_prevents_upscaling_and_unconfirmed_requant() {
    // BF16 -> Q4_K_M allowed without requantize flag
    assert_eq!(
        validate_quantize_precision(Some("BF16"), "Q4_K_M", "Q4_K_M", false).unwrap(),
        false
    );
    // Upscaling Q3_K_M -> Q4_K_M or matching Q4_K_M -> Q4_K_M must be rejected even if allow_requantize=true
    let err_up = validate_quantize_precision(Some("Q3_K_M"), "Q4_K_M", "Q4_K_M", true).unwrap_err();
    assert!(err_up.contains("cannot recover precision"));
    assert!(validate_quantize_precision(Some("Q4_K_M"), "Q4_K_M", "Q4_K_M", true).is_err());
    // Downward requantization Q4_K_M -> Q3_K_M requires explicit confirmation
    assert!(validate_quantize_precision(Some("Q4_K_M"), "Q3_K_M", "Q3_K_M", false).is_err());
    assert_eq!(
        validate_quantize_precision(Some("Q4_K_M"), "Q3_K_M", "Q3_K_M", true).unwrap(),
        true
    );
    // Filename containing both BF16 and Q4_K_M is NOT high precision
    assert!(!is_high_precision_gguf_name("Qwen3-8B-BF16-Q4_K_M.gguf"));
    assert!(is_high_precision_gguf_name("Qwen3-8B-BF16.gguf"));
    // MXFP4 & IQ1 bit widths recognized properly
    assert_eq!(quant_bit_width("MXFP4_MOE"), Some(4.0));
    assert_eq!(quant_bit_width("IQ1_M"), Some(1.0));
}
