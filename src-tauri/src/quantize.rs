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
        r"(?i)(?:^|[-_./\\])(?P<q>(?:UD-)?(?:IQ[1-4]_[A-Z]+|Q[2-8]_K(?:_XXS|_XS|_S|_M|_L|_XL|_XXL)?|Q[458]_[01]|TQ[12]_0|MXFP4(?:_MOE)?))(?:$|[-./\\]|_[0-9])",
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
        .no_proxy()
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

struct TempDirGuard(Option<PathBuf>);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            let _ = fs::remove_dir_all(dir);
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
    u.contains("BF16") || u.contains("F16") || u.contains("FP16") || u.contains("F32") || u.contains("FP32")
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
pub fn start_quantize(library: &Arc<Library>, req: QuantStartRequest) -> Result<(), String> {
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

    // Validate active GGUF files if provided
    let mut active_paths: Vec<PathBuf> = Vec::new();
    for p in &req.files {
        if let Ok(rec) = library.file(p) {
            if scanner::checked_file(&rec, FileAccess::Read).is_ok() {
                active_paths.push(PathBuf::from(display_path(&rec.path)));
            }
        }
    }

    let active_gguf = find_first_gguf_shard(&active_paths);
    if active_gguf.is_none() && req.archived_model_id.is_none() {
        return Err(
            "No BF16/F16 GGUF file found for this model. (Note: llama-quantize requires a GGUF input, not SafeTensors.)"
                .into(),
        );
    }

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

    let cancel = Arc::new(AtomicBool::new(false));
    {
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
            output_path: None,
            message: None,
            error: None,
        });
    }

    let lib = Arc::clone(library);
    thread::spawn(move || {
        let fail = |msg: String, cancelled: bool| {
            let mut st = lib.quant.lock().unwrap();
            if let Some(j) = st.job.as_mut() {
                j.state = if cancelled { "cancelled" } else { "failed" }.into();
                j.error = Some(msg);
            }
        };

        let mut _temp_guard = TempDirGuard(None);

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
            _temp_guard.0 = Some(tmp_restore_dir.clone());

            let lib_prog = Arc::clone(&lib);
            let restored = store.restore_model(model_id, &tmp_restore_dir, true, Some(&cancel), |ev| {
                if let Ok(mut st) = lib_prog.quant.try_lock() {
                    if let Some(j) = st.job.as_mut() {
                        j.stage = "restoring".into();
                        j.percent = if ev.bytes_total > 0 {
                            (ev.bytes_done as f64 / ev.bytes_total as f64) * 35.0
                        } else {
                            0.0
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
            }
        }

        // 3. Build llama-quantize command
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let input_name = input_gguf
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let allow_requant = !is_high_precision_gguf_name(input_name);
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

        // Parse live progress from stderr (`[  142/  912] ...`) while watching cancel flag
        let stderr = child.stderr.take();
        let last_err_lines = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let err_lines_bg = Arc::clone(&last_err_lines);
        let lib_prog = Arc::clone(&lib);
        let had_restore = _temp_guard.0.is_some();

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
        let status = loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_thread.join();
                let _ = fs::remove_file(&staged_out);
                let _ = fs::remove_dir(&quant_dir);
                fail("Quantization cancelled.".into(), true);
                return;
            }
            if last_tick.elapsed() >= Duration::from_millis(450) {
                last_tick = Instant::now();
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
                Err(e) => break Err(e),
            }
        };
        let _ = stderr_thread.join();

        match status {
            Ok(st) if st.success() => {
                // Open staged file through secure_fs (rejects symlinks/hardlinks) and verify GGUF magic
                let mut staged_file =
                    match quant_secure.file(OsStr::new(&staged_name), FileAccess::ResumeStage) {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = fs::remove_file(&staged_out);
                            fail(format!("Failed to verify quantized GGUF: {e}"), false);
                            return;
                        }
                    };
                let mut magic = [0u8; 4];
                let valid = staged_file
                    .read_exact(&mut magic)
                    .map(|_| &magic == b"GGUF")
                    .unwrap_or(false);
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

                let mut state = lib.quant.lock().unwrap();
                if let Some(j) = state.job.as_mut() {
                    j.state = "done".into();
                    j.stage = "done".into();
                    j.percent = 100.0;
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
