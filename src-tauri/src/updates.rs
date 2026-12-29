use crate::{background, AppLibrary, Library};
use reqwest::{blocking::Client, redirect::Policy};
use std::{
    io::Read,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use tauri::{ipc::Channel, AppHandle, State};
use tauri_plugin_updater::{Update, UpdaterExt};

static BETA_CRED_LOCK: Mutex<()> = Mutex::new(());
#[cfg(target_os = "macos")]
#[path = "mac_update.rs"]
pub(crate) mod mac;
static UPDATING: AtomicBool = AtomicBool::new(false);

pub fn is_updating() -> bool {
    UPDATING.load(Ordering::Acquire)
}

#[derive(Default)]
pub struct UpdateLock(pub Arc<Mutex<()>>);

fn ready(lib: &Library, installing: bool) -> Result<(), String> {
    if installing && UPDATING.load(Ordering::Acquire) {
        return Err("An update is already being installed.".into());
    }
    check_jobs(lib, installing)
}

fn check_jobs(lib: &Library, installing: bool) -> Result<(), String> {
    let inner = lib.inner.lock().unwrap();
    if inner.catalog.offline {
        return Err("Turn off Work offline to check for updates.".into());
    }
    let downloading = inner
        .catalog
        .downloads
        .values()
        .any(|d| matches!(d.state.as_str(), "queued" | "running" | "cancelling"));
    drop(inner);
    if installing
        && (downloading
            || !lib.workers.lock().unwrap().is_empty()
            || lib
                .archive
                .lock()
                .unwrap()
                .job
                .as_ref()
                .is_some_and(|j| j.state == "running")
            || lib
                .quant
                .lock()
                .unwrap()
                .job
                .as_ref()
                .is_some_and(|j| j.state == "running"))
    {
        return Err("Finish active jobs or pause downloads before restarting.".into());
    }
    Ok(())
}

fn platform_package_name() -> Result<&'static str, String> {
    if cfg!(target_os = "macos") {
        Ok("LoadedLLM.app.tar.gz")
    } else if cfg!(target_os = "windows") {
        Ok("LoadedLLM-Windows-x64-setup.exe")
    } else {
        Err("Updates are not supported on this operating system.".into())
    }
}

fn package_url(version: &str) -> Result<String, String> {
    platform_package_name()?;
    if !regex::Regex::new(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
        .unwrap()
        .is_match(version)
    {
        return Err("Invalid stable version.".into());
    }
    let file = format!("LoadedLLM-v{version}-source.zip");
    Ok(format!(
        "https://github.com/LoadedLLMdev/LoadedLLM/releases/download/v{version}/{file}"
    ))
}

// Only private builds contain the beta verification key and repository name.
const BETA_KEY: Option<&str> = option_env!("LOADEDLLM_BETA_PUBKEY");
const BETA_REPO: Option<&str> = option_env!("LOADEDLLM_BETA_REPO");

#[tauri::command]
pub fn beta_supported() -> bool {
    BETA_KEY.is_some() && BETA_REPO.is_some()
}

fn beta_api() -> Result<String, String> {
    let repo = BETA_REPO
        .filter(|_| beta_supported())
        .ok_or("Beta is unavailable in this build.")?;
    Ok(format!("https://api.github.com/repos/{repo}/contents"))
}

fn request(client: &Client, url: &str, token: Option<&str>) -> reqwest::blocking::RequestBuilder {
    let req = client.get(url).header("User-Agent", "LoadedLLM");
    match token {
        Some(t) => req
            .bearer_auth(t)
            .header("Accept", "application/vnd.github.raw+json"),
        None => req,
    }
}

fn private_url(api: &str, file: &str) -> String {
    format!("{api}/{file}?ref=feed")
}

fn manifest(token: Option<&str>) -> Result<serde_json::Value, String> {
    let feed = include_str!("../tauri.conf.json");
    let config: serde_json::Value = serde_json::from_str(feed).map_err(|e| e.to_string())?;
    let url = config["plugins"]["updater"]["endpoints"][0]
        .as_str()
        .ok_or("Missing update feed")?;
    let url = if token.is_some() {
        private_url(&beta_api()?, "latest.json")
    } else {
        url.to_owned()
    };
    let client = Client::builder()
        .https_only(true)
        .referer(false)
        .timeout(Duration::from_secs(20))
        .redirect(Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    let response = request(&client, &url, token)
        .send()
        .map_err(|_| "Could not reach GitHub.")?;
    // No source release has been signed yet. Never fall back to binary updates.
    if token.is_none() && response.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(serde_json::Value::Null);
    }
    response
        .error_for_status()
        .map_err(|_| {
            if token.is_some() {
                "Cannot read the private beta. Check GitHub access and your connection."
            } else {
                "Cannot reach the update feed. Check your connection or try again later."
            }
        })?
        .take(65537)
        .read_to_end(&mut bytes)
        .map_err(|_| "Incomplete update information")?;
    if bytes.len() > 65536 {
        return Err("Update information is too large.".into());
    }
    let json: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|_| "Invalid update information.")?;
    if token.is_none() {
        return Ok(json);
    }
    beta_manifest(json, &beta_api()?)
}

fn beta_manifest(mut release: serde_json::Value, api: &str) -> Result<serde_json::Value, String> {
    let version = release["version"].as_str().ok_or("Missing beta version")?;
    if !version
        .split_once('-')
        .is_some_and(|(_, n)| n.parse::<u32>().is_ok())
    {
        return Err("Unexpected beta version".into());
    }
    for (platform, name) in [
        ("darwin-aarch64", "LoadedLLM.app.tar.gz"),
        ("windows-x86_64", "LoadedLLM-Windows-x64-setup.exe"),
    ] {
        let entry = release["platforms"][platform]
            .as_object_mut()
            .ok_or("Missing beta platform")?;
        if entry
            .get("signature")
            .and_then(|s| s.as_str())
            .is_none_or(str::is_empty)
        {
            return Err("Missing beta signature".into());
        }
        entry.insert("url".into(), private_url(api, name).into());
    }
    Ok(release)
}

#[tauri::command]
pub async fn set_beta_access(state: AppLibrary<'_>, token: String) -> Result<(), String> {
    let lib = Arc::clone(state.inner());
    background(move || {
        let mut token = token;
        let result = (|| {
            beta_api()?;
            let t = token.trim();
            if !t.is_empty() {
                ready(&lib, false)?;
                if !t.starts_with("github_pat_")
                    || t.len() > 256
                    || !t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    return Err(
                        "Use a fine-grained GitHub token with read-only Contents access.".into(),
                    );
                }
                manifest(Some(t))?;
            }
            let _cred_guard = BETA_CRED_LOCK
                .lock()
                .map_err(|_| "Credential lock poisoned.".to_owned())?;
            crate::credentials::set_beta(t).map_err(String::from)
        })();
        crate::credentials::wipe_string(&mut token);
        result
    })
    .await
}

fn install_access(beta: bool) -> Result<Option<String>, String> {
    if !beta {
        return Ok(None);
    }
    beta_api()?;
    let _cred_guard = BETA_CRED_LOCK
        .lock()
        .map_err(|_| "Credential lock poisoned.".to_owned())?;
    crate::credentials::beta_token()?
        .map(Some)
        .ok_or_else(|| "Reconnect your private beta access.".into())
}

// This is a notification hint only. Installation independently checks the private
// manifest, exact requested version, package URL and signature.
fn beta_hint(
    mut fetch: impl FnMut(&str) -> Result<serde_json::Value, String>,
) -> Result<String, String> {
    let runs = fetch("https://api.github.com/repos/LoadedLLMdev/LoadedLLM/actions/workflows/beta.yml/runs?branch=main&status=success&per_page=1")?;
    let run = &runs["workflow_runs"][0];
    let invalid = "Could not identify the latest successful beta build.";
    if run["conclusion"] != "success"
        || run["head_branch"] != "main"
        || run["path"] != ".github/workflows/beta.yml"
    {
        return Err(invalid.into());
    }
    let sha = run["head_sha"]
        .as_str()
        .filter(|s| s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit()))
        .ok_or(invalid)?;
    let number = run["run_number"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or(invalid)?;
    let config = fetch(&format!(
        "https://raw.githubusercontent.com/LoadedLLMdev/LoadedLLM/{sha}/src-tauri/tauri.conf.json"
    ))?;
    // Match the version formula in .github/workflows/beta.yml at that exact commit.
    let base = config["version"].as_str().ok_or(invalid)?;
    let (prefix, patch) = base.rsplit_once('.').ok_or(invalid)?;
    let next = patch
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or(invalid)?;
    Ok(format!("{prefix}.{next}-{number}"))
}

fn public_beta_check(app: &AppHandle) -> Result<Option<String>, String> {
    if !beta_supported() {
        return Err("Beta is unavailable in this build.".into());
    }
    let error = "Could not check beta builds on GitHub. Try again later.";
    let client = Client::builder()
        .https_only(true)
        .referer(false)
        .timeout(Duration::from_secs(15))
        .redirect(Policy::none())
        .build()
        .map_err(|_| error)?;
    let version = beta_hint(|url| {
        let response = request(&client, url, None)
            .send()
            .and_then(|r| r.error_for_status())
            .map_err(|_| error)?;
        let mut bytes = Vec::new();
        response
            .take(262145)
            .read_to_end(&mut bytes)
            .map_err(|_| error)?;
        if bytes.len() > 262144 {
            return Err(error.into());
        }
        serde_json::from_slice(&bytes).map_err(|_| error.into())
    })?;
    let current = &app.package_info().version;
    let next = version.parse().map_err(|_| "Invalid beta version.")?;
    Ok(current.cmp(&next).is_lt().then_some(version))
}

fn check(app: &AppHandle, lib: &Library, token: Option<&str>) -> Result<Option<Update>, String> {
    ready(lib, false)?;
    let mut builder = app.updater_builder().restart_after_install(true);
    if token.is_some() {
        builder = builder.pubkey(BETA_KEY.ok_or("Missing beta key")?);
    }
    let updater = builder.build().map_err(|e| e.to_string())?;
    let release = manifest(token)?;
    if token.is_none() && release.is_null() {
        return Ok(None);
    }
    let update = updater
        .restore_update(release)
        .map_err(|_| "No compatible package for this device.")?;
    if let Some(u) = &update {
        let url = u.download_url.as_str();
        let valid = if token.is_some() {
            let name = platform_package_name()?;
            url == private_url(&beta_api()?, name)
        } else {
            url == package_url(&u.version)?
        };
        if !valid {
            return Err("Unexpected update source.".into());
        }
    }
    Ok(update)
}

#[tauri::command]
pub fn update_ready(state: AppLibrary<'_>) -> bool {
    ready(&state, true).is_ok()
}

#[tauri::command]
pub async fn check_update(
    app: AppHandle,
    state: AppLibrary<'_>,
    beta: bool,
) -> Result<Option<String>, String> {
    let lib = Arc::clone(state.inner());
    background(move || {
        if beta {
            ready(&lib, false)?;
            return public_beta_check(&app);
        }
        Ok(check(&app, &lib, None)?.map(|u| u.version))
    })
    .await
}

#[cfg(windows)]
fn win_reopen(app: &AppHandle, exe: &std::path::Path) -> Result<(), String> {
    use std::process::{Command, Stdio};
    // Spawn the newly installed executable with `--wait-pid` so it waits natively for
    // this process to exit and release `library.lock` before opening the library.
    Command::new(exe)
        .arg("--wait-pid")
        .arg(std::process::id().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Updated. Close and reopen LoadedLLM to start the new version.")?;
    app.exit(0);
    Ok(())
}

#[tauri::command]
pub async fn install_update(
    app: AppHandle,
    state: AppLibrary<'_>,
    lock: State<'_, UpdateLock>,
    beta: bool,
    version: String,
    progress: Channel<u8>,
) -> Result<(), String> {
    let lib = Arc::clone(state.inner());
    let lock = lock.0.clone();
    background(move || {
        let _guard = lock
            .try_lock()
            .map_err(|_| "An update is already running.")?;
        ready(&lib, true)?;
        let mut token = install_access(beta)?;
        let update = match check(&app, &lib, token.as_deref()) {
            Ok(Some(u)) if u.version == version => u,
            Ok(_) => {
                if let Some(ref mut t) = token {
                    crate::credentials::wipe_string(t);
                }
                return Err("The release changed. Check again.".into());
            }
            Err(e) => {
                if let Some(ref mut t) = token {
                    crate::credentials::wipe_string(t);
                }
                return Err(e);
            }
        };
        const LIMIT: u64 = 128 * 1024 * 1024;
        let client = Client::builder()
            .https_only(true)
            .referer(false)
            .timeout(Duration::from_secs(300))
            .redirect(Policy::custom(move |attempt| {
                let url = attempt.url();
                if !beta
                    && attempt.previous().len() <= 3
                    && url.scheme() == "https"
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.port().is_none_or(|p| p == 443)
                    && matches!(
                        url.host_str(),
                        Some(
                            "release-assets.githubusercontent.com"
                                | "objects.githubusercontent.com"
                        )
                    )
                {
                    attempt.follow()
                } else {
                    attempt.stop()
                }
            }))
            .build()
            .map_err(|e| e.to_string())?;
        let response_res = request(&client, update.download_url.as_str(), token.as_deref())
            .send()
            .map_err(|_| "Update download failed.".to_owned());
        if let Some(ref mut t) = token {
            crate::credentials::wipe_string(t);
        }
        let mut response = response_res?;
        if !response.status().is_success() || response.content_length().is_some_and(|n| n > LIMIT) {
            return Err("Update package is unavailable or too large.".into());
        }
        let mut data = Vec::new();
        let mut buf = [0; 65536];
        let mut last = 0;
        loop {
            ready(&lib, false)?;
            let n = response
                .read(&mut buf)
                .map_err(|_| "Update download interrupted.")?;
            if n == 0 {
                break;
            }
            if (data.len() + n) as u64 > LIMIT {
                return Err("Update package too large.".into());
            }
            data.extend_from_slice(&buf[..n]);
            if let Some(total) = response.content_length().filter(|n| *n > 0) {
                let pct = (data.len() as u64 * 100 / total).min(99) as u8;
                if pct > last {
                    let _ = progress.send(pct);
                    last = pct;
                }
            }
        }
        struct UpdatingGuard {
            reset_on_drop: bool,
        }
        impl Drop for UpdatingGuard {
            fn drop(&mut self) {
                if self.reset_on_drop {
                    UPDATING.store(false, Ordering::Release);
                }
            }
        }
        if UPDATING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err("An update is already being installed.".into());
        }
        let mut updating_guard = UpdatingGuard {
            reset_on_drop: true,
        };
        check_jobs(&lib, true)?;
        let _ = progress.send(100);
        #[cfg(target_os = "macos")]
        let bundle = mac::running_bundle()?;
        if !beta {
            update
                .verify(&data)
                .map_err(|_| "Source signature or signed version is invalid.")?;
            let installed =
                crate::source_update::install(&data, &version, &progress, || check_jobs(&lib, true))?;
            #[cfg(windows)]
            {
                win_reopen(&app, &installed)?;
                updating_guard.reset_on_drop = false;
            }
            #[cfg(all(not(target_os = "macos"), not(windows)))]
            {
                let _ = installed;
                updating_guard.reset_on_drop = false;
                app.restart();
            }
        } else {
            #[cfg(target_os = "macos")]
            {
                update
                    .verify(&data)
                    .map_err(|_| "Invalid beta signature or version.")?;
                mac::install_beta(&bundle, &data)?;
            }
            #[cfg(not(target_os = "macos"))]
            update
                .install(data)
                .map_err(|e| format!("Cannot install update: {e}"))?;
        }
        #[cfg(target_os = "macos")]
        {
            mac::reopen(&app, &bundle)?;
            updating_guard.reset_on_drop = false;
        }
        let _ = &updating_guard;
        Ok(())
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verification::TestDirectory;

    #[test]
    fn stable_uses_only_versioned_source_assets() {
        assert!(package_url("../beta").is_err());
        assert!(package_url("0.2.0-1").is_err());
        #[cfg(any(windows, target_os = "macos"))]
        assert_eq!(package_url("1.0.0").unwrap(), "https://github.com/LoadedLLMdev/LoadedLLM/releases/download/v1.0.0/LoadedLLM-v1.0.0-source.zip");
        assert_eq!(package_url("0.2.0").unwrap(),"https://github.com/LoadedLLMdev/LoadedLLM/releases/download/v0.2.0/LoadedLLM-v0.2.0-source.zip");
    }

    #[test]
    fn private_packages_use_only_the_configured_api() {
        let mut input = serde_json::json!({"version":"0.1.11-3","platforms":{
            "darwin-aarch64":{"signature":"fixture","url":"https://example.org"},
            "windows-x86_64":{"signature":"fixture"}
        }});
        let api = "https://api.github.com/repos/test/private/contents";
        let release = beta_manifest(input.clone(), api).unwrap();
        assert_eq!(
            release["platforms"]["darwin-aarch64"]["url"],
            format!("{api}/LoadedLLM.app.tar.gz?ref=feed")
        );
        assert_eq!(
            release["platforms"]["windows-x86_64"]["url"],
            format!("{api}/LoadedLLM-Windows-x64-setup.exe?ref=feed")
        );
        input["version"] = "0.1.11".into();
        assert!(beta_manifest(input.clone(), api).is_err());
        input["version"] = "0.1.11-3".into();
        input["platforms"]["darwin-aarch64"]["signature"] = "".into();
        assert!(beta_manifest(input, api).is_err());
        assert!(install_access(false).unwrap().is_none());
    }

    #[test]
    fn beta_hint_uses_only_public_metadata_and_rejects_untrusted_paths() {
        let sha = "a".repeat(40);
        let mut runs = serde_json::json!({"workflow_runs":[{"head_sha":sha,"run_number":10,
            "head_branch":"main","conclusion":"success","path":".github/workflows/beta.yml"}]});
        let version = beta_hint(|url| {
            if url.starts_with("https://api.github.com/repos/LoadedLLMdev/LoadedLLM/actions/workflows/beta.yml/runs?") {
                return Ok(runs.clone());
            }
            assert_eq!(url, format!("https://raw.githubusercontent.com/LoadedLLMdev/LoadedLLM/{sha}/src-tauri/tauri.conf.json"));
            Ok(serde_json::json!({"version":"0.1.10"}))
        }).unwrap();
        assert_eq!(version, "0.1.11-10");
        runs["workflow_runs"][0]["head_sha"] = "../main".into();
        assert!(beta_hint(|_| Ok(runs.clone())).is_err());
        assert!(beta_hint(|_| Ok(serde_json::json!({"workflow_runs":[]}))).is_err());
    }

    #[test]
    fn update_gates_prevent_offline_access_and_busy_restarts() {
        let tmp = TestDirectory::new();
        let lib = Library::open(tmp.0.join("updates")).unwrap();
        lib.inner.lock().unwrap().catalog.offline = true;
        assert!(ready(&lib, false).is_err());
        assert!(ready(&lib, true).is_err());
        lib.inner.lock().unwrap().catalog.offline = false;
        lib.workers.lock().unwrap().insert("download".into());
        assert!(ready(&lib, false).is_ok());
        assert!(ready(&lib, true).is_err());
        lib.workers.lock().unwrap().clear();
        assert!(ready(&lib, true).is_ok());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn preserves_dock_target() {
        use std::{fs, os::unix::fs::MetadataExt};
        let dir = tempfile::tempdir().unwrap();
        let current = dir.path().join("My LoadedLLM.app");
        let staged = dir.path().join("next.app");
        for path in [&current, &staged] {
            fs::create_dir_all(path.join("Contents")).unwrap();
        }
        let inode = current.metadata().unwrap().ino();
        fs::write(staged.join("Contents/new"), b"new").unwrap();
        super::mac::swap_contents(&current, &staged).unwrap();
        assert_eq!(current.metadata().unwrap().ino(), inode);
        assert!(current.join("Contents/new").exists());
    }
}
