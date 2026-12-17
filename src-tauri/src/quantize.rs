use crate::{
    hub,
    library::Library,
    model::{display_path, valid_repo},
    scanner,
    secure_fs::{self, FileAccess},
};
use flate2::read::{DeflateDecoder, GzDecoder};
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
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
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
#[cfg(windows)]
const QUANTIZER_BIN: &str = "llama-quantize.exe";
#[cfg(not(windows))]
const QUANTIZER_BIN: &str = "llama-quantize";
const MAX_ZIP_BYTES: u64 = 160 * 1024 * 1024;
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
    pub job: Option<QuantJobStatus>,
    pub cancel: Option<Arc<AtomicBool>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantToolInfo {
    pub installed: bool,
    pub path: Option<String>,
    pub source: String, // "bundled" | "local" | "path" | "missing"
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

/// Resolve `llama-quantize.exe`:
/// 1. Bundled side-by-side `<exe_dir>\tools\llama-quantize.exe` (works 100% offline when sharing the app!)
/// 2. App-installed `%LOCALAPPDATA%\app.loadedllm.library\tools\llama-quantize.exe`
/// 3. System `PATH`
pub fn find_quantizer(library: &Library) -> (Option<PathBuf>, &'static str) {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let bundled = dir.join("tools").join(QUANTIZER_BIN);
            if bundled.is_file() {
                return (Some(bundled), "bundled");
            }
        }
    }
    let local = library.data_dir.join("tools").join(QUANTIZER_BIN);
    if local.is_file() {
        return (Some(local), "local");
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(QUANTIZER_BIN);
            if cand.is_file() {
                return (Some(cand), "path");
            }
        }
    }
    (None, "missing")
}

pub fn tool_info(library: &Library) -> QuantToolInfo {
    let (path, source) = find_quantizer(library);
    let job = library.quant.lock().unwrap().job.clone();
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
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(180))
        .user_agent(concat!("LoadedLLM/", env!("CARGO_PKG_VERSION")))
        .redirect(redirect::Policy::custom(|attempt| {
            let trusted = attempt.url().host_str().is_some_and(|host| {
                [
                    "api.github.com",
                    "github.com",
                    "objects.githubusercontent.com",
                    "release-assets.githubusercontent.com",
                ]
                .iter()
                .any(|d| host == *d || host.strip_suffix(d).is_some_and(|s| s.ends_with('.')))
            });
            if attempt.previous().len() >= 8
                || attempt.url().scheme() != "https"
                || !trusted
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

fn is_wanted_tool_file(base: &str) -> bool {
    let lower = base.to_ascii_lowercase();
    #[cfg(windows)]
    {
        lower == "llama-quantize.exe" || lower.ends_with(".dll")
    }
    #[cfg(target_os = "macos")]
    {
        lower == "llama-quantize"
            || lower.ends_with(".dylib")
            || lower.ends_with(".metal")
            || lower.ends_with(".metallib")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        lower == "llama-quantize" || lower.ends_with(".so") || lower.contains(".so.")
    }
}

fn write_extracted_tool(dest_dir: &Path, base: &str, bytes: &[u8]) -> Result<(), String> {
    let target = dest_dir.join(base);
    let tmp = dest_dir.join(format!("{base}.tmp"));
    {
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(bytes).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if base.eq_ignore_ascii_case(QUANTIZER_BIN) {
            0o755
        } else {
            0o644
        };
        fs::set_permissions(&tmp, fs::Permissions::from_mode(mode)).map_err(|e| e.to_string())?;
    }
    if target.exists() {
        let _ = fs::remove_file(&target);
    }
    fs::rename(&tmp, &target).map_err(|e| e.to_string())?;
    Ok(())
}

/// Minimal pure-Rust `.tar.gz` extractor for macOS/Linux `llama.cpp` releases.
#[cfg_attr(windows, allow(dead_code))]
fn extract_llama_quantize_targz(gz_bytes: &[u8], dest_dir: &Path) -> Result<Vec<String>, String> {
    let dec = GzDecoder::new(gz_bytes);
    let mut tar = Vec::new();
    dec.take(MAX_ZIP_BYTES * 2)
        .read_to_end(&mut tar)
        .map_err(|e| format!("Failed to decompress tar.gz archive: {e}"))?;
    fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;

    let mut pos = 0usize;
    let mut extracted = Vec::new();
    while pos + 512 <= tar.len() {
        let header = &tar[pos..pos + 512];
        pos += 512;
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = std::str::from_utf8(&header[..name_end]).unwrap_or("");
        let size_end = header[124..136]
            .iter()
            .position(|&b| b == 0 || b == b' ')
            .unwrap_or(12);
        let size_str = std::str::from_utf8(&header[124..124 + size_end])
            .unwrap_or("0")
            .trim();
        let size = usize::from_str_radix(size_str, 8).unwrap_or(0);
        let typeflag = header[156];
        let padded = size.div_ceil(512) * 512;
        if pos + size > tar.len() {
            break;
        }
        if matches!(typeflag, 0 | b'0') && size > 0 && size <= 128 * 1024 * 1024 {
            let base = name.rsplit('/').next().unwrap_or(name);
            if is_wanted_tool_file(base) && secure_fs::validate_segment(OsStr::new(base)).is_ok() {
                write_extracted_tool(dest_dir, base, &tar[pos..pos + size])?;
                extracted.push(base.to_owned());
            }
        }
        pos = pos.saturating_add(padded);
    }

    if !extracted
        .iter()
        .any(|f| f.eq_ignore_ascii_case(QUANTIZER_BIN))
    {
        return Err(format!(
            "Downloaded llama.cpp release did not contain {QUANTIZER_BIN}."
        ));
    }
    Ok(extracted)
}

/// Minimal, bounds-checked pure-Rust ZIP extractor (Stored=0 and Deflate=8) that extracts ONLY
/// `llama-quantize` and its shared libraries into `dest_dir` with strict filename validation.
fn extract_llama_quantize_zip(zip_bytes: &[u8], dest_dir: &Path) -> Result<Vec<String>, String> {
    // Locate End of Central Directory (EOCD) signature 0x06054b50
    let min_eocd = 22usize;
    if zip_bytes.len() < min_eocd {
        return Err("Downloaded ZIP is truncated.".into());
    }
    let search_start = zip_bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for i in (search_start..=zip_bytes.len() - min_eocd).rev() {
        if zip_bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "Invalid ZIP archive (missing EOCD).".to_owned())?;
    let total_entries = u16::from_le_bytes([zip_bytes[eocd + 10], zip_bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip_bytes[eocd + 16],
        zip_bytes[eocd + 17],
        zip_bytes[eocd + 18],
        zip_bytes[eocd + 19],
    ]) as usize;

    fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;

    let mut pos = cd_offset;
    let mut extracted = Vec::new();
    for _ in 0..total_entries {
        if pos + 46 > zip_bytes.len() || zip_bytes[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err("Corrupted ZIP central directory.".into());
        }
        let method = u16::from_le_bytes([zip_bytes[pos + 10], zip_bytes[pos + 11]]);
        let comp_size = u32::from_le_bytes([
            zip_bytes[pos + 20],
            zip_bytes[pos + 21],
            zip_bytes[pos + 22],
            zip_bytes[pos + 23],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            zip_bytes[pos + 24],
            zip_bytes[pos + 25],
            zip_bytes[pos + 26],
            zip_bytes[pos + 27],
        ]) as usize;
        let name_len = u16::from_le_bytes([zip_bytes[pos + 28], zip_bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip_bytes[pos + 30], zip_bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip_bytes[pos + 32], zip_bytes[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            zip_bytes[pos + 42],
            zip_bytes[pos + 43],
            zip_bytes[pos + 44],
            zip_bytes[pos + 45],
        ]) as usize;

        if pos + 46 + name_len > zip_bytes.len() {
            return Err("Truncated ZIP entry name.".into());
        }
        let raw_name = String::from_utf8_lossy(&zip_bytes[pos + 46..pos + 46 + name_len]).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        let base = raw_name
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("")
            .to_owned();
        let wanted = is_wanted_tool_file(&base);
        if !wanted || uncomp_size > 128 * 1024 * 1024 {
            continue;
        }
        secure_fs::validate_segment(OsStr::new(&base)).map_err(|e| e.to_string())?;

        if local_off + 30 > zip_bytes.len()
            || zip_bytes[local_off..local_off + 4] != [0x50, 0x4b, 0x03, 0x04]
        {
            return Err("Corrupted ZIP local header.".into());
        }
        let l_name_len =
            u16::from_le_bytes([zip_bytes[local_off + 26], zip_bytes[local_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([zip_bytes[local_off + 28], zip_bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&e| e <= zip_bytes.len())
            .ok_or_else(|| "Truncated ZIP entry data.".to_owned())?;
        let comp_slice = &zip_bytes[data_start..data_end];

        let out_bytes = match method {
            0 => comp_slice.to_vec(),
            8 => {
                let dec = DeflateDecoder::new(comp_slice);
                let mut buf = Vec::with_capacity(uncomp_size);
                dec.take((uncomp_size as u64) + 1)
                    .read_to_end(&mut buf)
                    .map_err(|e| format!("Failed to decompress {base}: {e}"))?;
                if buf.len() != uncomp_size {
                    return Err(format!("Decompressed size mismatch for {base}"));
                }
                buf
            }
            other => return Err(format!("Unsupported ZIP compression method {other} for {base}")),
        };

        write_extracted_tool(dest_dir, &base, &out_bytes)?;
        extracted.push(base);
    }

    if !extracted
        .iter()
        .any(|f| f.eq_ignore_ascii_case(QUANTIZER_BIN))
    {
        return Err(format!(
            "Downloaded llama.cpp release did not contain {QUANTIZER_BIN}."
        ));
    }
    Ok(extracted)
}

/// Download and install the official `ggml-org/llama.cpp` Windows CPU `llama-quantize.exe` + DLLs
/// into `%LOCALAPPDATA%\app.loadedllm.library\tools\`.
pub fn install_quantizer(library: &Library) -> Result<String, String> {
    if library.inner.lock().unwrap().catalog.offline {
        return Err("Offline mode is on. Switch it off in Settings to download llama-quantize.".into());
    }
    let client = github_client()?;
    let rel_resp = client
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
        .header("Accept", "application/vnd.github+json")
        .send()
        .map_err(|e| format!("Could not check llama.cpp releases: {}", e.without_url()))?;
    if !rel_resp.status().is_success() {
        return Err(format!(
            "GitHub returned HTTP {} while looking up llama.cpp releases.",
            rel_resp.status().as_u16()
        ));
    }
    let mut meta_bytes = Vec::new();
    rel_resp
        .take(8 * 1024 * 1024)
        .read_to_end(&mut meta_bytes)
        .map_err(|e| e.to_string())?;
    let releases: Vec<serde_json::Value> =
        serde_json::from_slice(&meta_bytes).map_err(|e| format!("Invalid GitHub JSON: {e}"))?;

    let wanted_suffixes: &[&str] = {
        #[cfg(windows)]
        {
            &["bin-win-cpu-x64.zip", "bin-win-avx2-x64.zip"]
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            &["bin-macos-arm64.tar.gz", "bin-macos-arm64.zip"]
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        {
            &["bin-macos-x64.tar.gz", "bin-macos-x64.zip"]
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            &["bin-ubuntu-x64.tar.gz", "bin-ubuntu-x64.zip"]
        }
    };

    // Find the newest non-draft release that actually has our platform archive
    // (skips source-only tags like v1.2.0 or in-progress CI builds).
    let (tag, asset_name, dl_url) = releases
        .iter()
        .filter(|rel| !rel["draft"].as_bool().unwrap_or(false))
        .find_map(|rel| {
            let assets = rel["assets"].as_array()?;
            let chosen = wanted_suffixes.iter().find_map(|suffix| {
                assets.iter().find(|a| {
                    a["name"]
                        .as_str()
                        .is_some_and(|n| n.to_ascii_lowercase().ends_with(suffix))
                })
            })?;
            let name = chosen["name"].as_str()?.to_owned();
            let url = chosen["browser_download_url"].as_str()?.to_owned();
            let tag = rel["tag_name"].as_str().unwrap_or("latest").to_owned();
            Some((tag, name, url))
        })
        .ok_or_else(|| {
            "Could not find a matching llama.cpp release archive for this platform.".to_owned()
        })?;

    let zip_resp = client
        .get(dl_url)
        .send()
        .map_err(|e| format!("Failed to download llama.cpp: {}", e.without_url()))?;
    if !zip_resp.status().is_success() {
        return Err(format!(
            "Failed to download llama.cpp (HTTP {}).",
            zip_resp.status().as_u16()
        ));
    }
    let mut zip_bytes = Vec::new();
    zip_resp
        .take(MAX_ZIP_BYTES + 1)
        .read_to_end(&mut zip_bytes)
        .map_err(|e| e.to_string())?;
    if zip_bytes.len() as u64 > MAX_ZIP_BYTES {
        return Err("Downloaded llama.cpp archive exceeded safety size limit.".into());
    }

    let tools_dir = library.data_dir.join("tools");
    let extracted = if asset_name.to_ascii_lowercase().ends_with(".tar.gz") {
        extract_llama_quantize_targz(&zip_bytes, &tools_dir)?
    } else {
        extract_llama_quantize_zip(&zip_bytes, &tools_dir)?
    };
    Ok(format!(
        "Installed llama-quantize ({tag}, {} files) into {}",
        extracted.len(),
        tools_dir.display()
    ))
}

/// One-time online helper: fetches Unsloth's `imatrix.gguf` (if published) + scrapes ONLY the
/// ~200 KB–4 MiB GGUF headers of each quant tier in `repo` via HTTP Range requests to save exact
/// offline `QuantRecipe` JSONs (~5 KB each).
pub fn fetch_recipes(
    library: &Library,
    repo: &str,
    recipe_key: &str,
) -> Result<QuantRecipesResponse, String> {
    if library.inner.lock().unwrap().catalog.offline {
        return Err("Offline mode is on. Switch it off in Settings to fetch Unsloth recipes.".into());
    }
    let repo = valid_repo(repo)?;
    let (revision, files) = hub::list_repo_files(&repo)?;
    let client = hub::client()?;
    let store_root = library.archive_store_dir();
    let dest_dir = recipes_dir(&store_root, recipe_key).map_err(|e| e.to_string())?;
    fs::create_dir_all(&dest_dir).map_err(|e| e.to_string())?;

    // 1. Download imatrix_unsloth.gguf / imatrix.gguf once (if present and not yet cached)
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
            if im.size.unwrap_or(0) <= MAX_IMATRIX_BYTES {
                let url = hub::download_url(&repo, &revision, &im.name)?;
                let resp = hub::get(&client, url, Some(Duration::from_secs(120)), None)?;
                if resp.status().is_success() {
                    let tmp = dest_dir.join("imatrix.gguf.tmp");
                    let mut out = File::create(&tmp).map_err(|e| e.to_string())?;
                    let mut reader = resp.take(MAX_IMATRIX_BYTES + 1);
                    let written = io::copy(&mut reader, &mut out).map_err(|e| e.to_string())?;
                    out.sync_all().map_err(|e| e.to_string())?;
                    drop(out);
                    if written > 0 && written <= MAX_IMATRIX_BYTES {
                        let _ = fs::rename(&tmp, &imatrix_dest);
                        cached_imatrix = Some("imatrix.gguf".to_owned());
                    } else {
                        let _ = fs::remove_file(&tmp);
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
        shard_files.sort();
        // Fetch ONLY the header of each shard (4 MiB initial range, retry 12 MiB if tokenizer array is huge)
        let mut header_bufs: Vec<Vec<u8>> = Vec::with_capacity(shard_files.len());
        let mut ok = true;
        for sf in &shard_files {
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
        let _ = fetch_recipes(&library, &repo, &repo);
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
    if trimmed.is_empty() {
        "model".into()
    } else {
        trimmed.to_owned()
    }
}

/// Start an offline quantization job in the background (works from either an active BF16 GGUF on disk
/// OR directly from an archived BF16 GGUF in the `llma` Pack Store with automatic temp cleanup).
pub fn start_quantize(library: &Arc<Library>, req: QuantStartRequest) -> Result<(), String> {
    let (quantizer_opt, _) = find_quantizer(library);
    let quantizer_exe = quantizer_opt.ok_or_else(|| {
        "llama-quantize.exe is not installed yet. Click 'Install quantizer' first (one-time ~18 MB download)."
            .to_owned()
    })?;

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

    // Check if an imatrix.gguf is cached for this model (works even for built-in presets!)
    let imatrix_path = recipes_dir(&store_dir, &req.recipe_key)
        .ok()
        .map(|d| d.join(recipe.imatrix_file.as_deref().unwrap_or("imatrix.gguf")))
        .filter(|p| p.is_file());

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

    // Determine destination folder
    let dest_dir = if let Some(custom) = req.output_dir.as_deref().filter(|s| !s.trim().is_empty())
    {
        PathBuf::from(display_path(custom))
    } else if let Some(ref g) = active_gguf {
        g.parent().unwrap_or(Path::new(".")).to_path_buf()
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
        if let Err(e) = fs::create_dir_all(&quant_dir) {
            fail(format!("Failed to create output folder: {e}"), false);
            return;
        }
        let mut final_out = quant_dir.join(format!("{stem}-{recipe_clean}.gguf"));
        if final_out.exists() {
            let mut n = 2u32;
            while final_out.exists() {
                final_out = quant_dir.join(format!("{stem}-{recipe_clean}-{n}.gguf"));
                n += 1;
            }
        }
        let staged_out = final_out.with_extension("gguf.llma-quant.tmp");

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
        let mut cmd = Command::new(&quantizer_exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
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
                fail(format!("Failed to launch llama-quantize.exe: {e}"), false);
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
                // Verify GGUF magic before atomic publish
                let valid = File::open(&staged_out)
                    .and_then(|mut f| {
                        let mut magic = [0u8; 4];
                        f.read_exact(&mut magic)?;
                        Ok(&magic == b"GGUF")
                    })
                    .unwrap_or(false);
                if !valid {
                    let _ = fs::remove_file(&staged_out);
                    fail("llama-quantize finished without producing a valid GGUF file.".into(), false);
                    return;
                }
                if let Err(e) = fs::rename(&staged_out, &final_out) {
                    let _ = fs::remove_file(&staged_out);
                    fail(format!("Failed to finalize quantized GGUF: {e}"), false);
                    return;
                }
                // Canonicalize to the `\\?\...` path format used by `scanner.rs`, link the source
                // Hugging Face repo (for logo/params/capabilities), and tag publisher as "Personal".
                let canonical_out = fs::canonicalize(&final_out).unwrap_or_else(|_| final_out.clone());
                if let Some(group) = scanner::download_group(&canonical_out.to_string_lossy()) {
                    let repo_link = recipe
                        .source_repo
                        .as_deref()
                        .or(req.source_repo.as_deref())
                        .map(str::to_owned);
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
