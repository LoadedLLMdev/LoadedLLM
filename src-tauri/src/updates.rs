use crate::{background, AppLibrary, Library};
use reqwest::{blocking::Client, redirect::Policy};
use std::{
    io::Read,
    sync::{Arc, Mutex},
    time::Duration,
};
use tauri::{ipc::Channel, AppHandle, State};
use tauri_plugin_updater::{Update, UpdaterExt};

#[derive(Default)]
pub struct UpdateLock(pub Arc<Mutex<()>>);

fn ready(lib: &Library, installing: bool) -> Result<(), String> {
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

fn package_url(version: &str) -> String {
    let file = if cfg!(target_os = "macos") {
        "LoadedLLM.app.tar.gz"
    } else {
        "LoadedLLM-Windows-x64-setup.exe"
    };
    format!("https://github.com/LoadedLLMdev/LoadedLLM/releases/download/v{version}/{file}")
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
    Ok(format!("https://api.github.com/repos/{repo}/releases"))
}

fn request(
    client: &Client,
    url: &str,
    token: Option<&str>,
    asset: bool,
) -> reqwest::blocking::RequestBuilder {
    let req = client.get(url).header("User-Agent", "LoadedLLM");
    match token {
        Some(t) => req.bearer_auth(t).header(
            "Accept",
            if asset {
                "application/octet-stream"
            } else {
                "application/vnd.github+json"
            },
        ),
        None => req,
    }
}

fn manifest(token: Option<&str>) -> Result<serde_json::Value, String> {
    let feed = include_str!("../tauri.conf.json");
    let config: serde_json::Value = serde_json::from_str(feed).map_err(|e| e.to_string())?;
    let url = config["plugins"]["updater"]["endpoints"][0]
        .as_str()
        .ok_or("Missing update feed")?;
    let url = if token.is_some() {
        format!("{}/latest", beta_api()?)
    } else {
        url.to_owned()
    };
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .redirect(Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    request(&client, &url, token, false)
        .send()
        .and_then(|r| r.error_for_status())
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
    beta_manifest(&json, &beta_api()?)
}

fn beta_manifest(json: &serde_json::Value, api: &str) -> Result<serde_json::Value, String> {
    let mut release: serde_json::Value =
        serde_json::from_str(json["body"].as_str().ok_or("Missing beta manifest")?)
            .map_err(|_| "Invalid beta manifest")?;
    let version = release["version"].as_str().ok_or("Missing beta version")?;
    if json["tag_name"] != format!("beta-{version}") || !version.contains('-') {
        return Err("Unexpected beta version".into());
    }
    let assets = json["assets"].as_array().ok_or("Missing beta packages")?;
    for (platform, name) in [
        ("darwin-aarch64", "LoadedLLM.app.tar.gz"),
        ("windows-x86_64", "LoadedLLM-Windows-x64-setup.exe"),
    ] {
        let id = assets
            .iter()
            .find(|a| a["name"] == name)
            .and_then(|a| a["id"].as_u64())
            .ok_or("Missing beta installer")?;
        let entry = release["platforms"][platform]
            .as_object_mut()
            .ok_or("Missing beta platform")?;
        entry.insert("url".into(), format!("{api}/assets/{id}").into());
    }
    Ok(release)
}

#[tauri::command]
pub async fn set_beta_access(state: AppLibrary<'_>, token: String) -> Result<(), String> {
    let lib = Arc::clone(state.inner());
    background(move || {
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
        crate::credentials::set_beta(t).map_err(String::from)
    })
    .await
}

fn access(beta: bool) -> Result<Option<String>, String> {
    if !beta {
        return Ok(None);
    }
    beta_api()?;
    crate::credentials::beta_token()?
        .map(Some)
        .ok_or_else(|| "Reconnect your private beta access.".into())
}

fn check(app: &AppHandle, lib: &Library, token: Option<&str>) -> Result<Option<Update>, String> {
    ready(lib, false)?;
    let mut builder = app.updater_builder().restart_after_install(true);
    if token.is_some() {
        builder = builder.pubkey(BETA_KEY.ok_or("Missing beta key")?);
    }
    let updater = builder.build().map_err(|e| e.to_string())?;
    let update = updater
        .restore_update(manifest(token)?)
        .map_err(|_| "No compatible package for this device.")?;
    if let Some(u) = &update {
        let url = u.download_url.as_str();
        let valid = if token.is_some() {
            url.strip_prefix(&format!("{}/assets/", beta_api()?))
                .is_some_and(|id| id.parse::<u64>().is_ok())
        } else {
            url == package_url(&u.version)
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
    background(move || Ok(check(&app, &lib, access(beta)?.as_deref())?.map(|u| u.version))).await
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
        let token = access(beta)?;
        let update = check(&app, &lib, token.as_deref())?
            .filter(|u| u.version == version)
            .ok_or("The release changed. Check again.")?;
        const LIMIT: u64 = 128 * 1024 * 1024;
        let client = Client::builder()
            .timeout(Duration::from_secs(300))
            .redirect(Policy::custom(|attempt| {
                let url = attempt.url();
                if attempt.previous().len() <= 3
                    && url.scheme() == "https"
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
        let mut response = request(
            &client,
            update.download_url.as_str(),
            token.as_deref(),
            true,
        )
        .send()
        .map_err(|_| "Update download failed.")?;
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
        ready(&lib, true)?;
        let _ = progress.send(100);
        // Tauri verifies both the package and its signed version before installation.
        update
            .install(data)
            .map_err(|e| format!("Cannot install update: {e}"))?;
        #[cfg(target_os = "macos")]
        app.restart();
        #[cfg(not(target_os = "macos"))]
        Ok(())
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verification::TestDirectory;

    #[test]
    fn private_packages_use_only_the_configured_asset_api() {
        let mut input = serde_json::json!({
            "tag_name":"beta-0.1.11-3",
            "body":serde_json::json!({"version":"0.1.11-3","platforms":{
                "darwin-aarch64":{"signature":"fixture","url":"https://example.org"},
                "windows-x86_64":{"signature":"fixture"}
            }}).to_string(),
            "assets":[{"name":"LoadedLLM.app.tar.gz","id":123},{"name":"LoadedLLM-Windows-x64-setup.exe","id":456}]
        });
        let api = "https://api.github.com/repos/test/private/releases";
        let release = beta_manifest(&input, api).unwrap();
        assert_eq!(
            release["platforms"]["darwin-aarch64"]["url"],
            format!("{api}/assets/123")
        );
        assert_eq!(
            release["platforms"]["windows-x86_64"]["url"],
            format!("{api}/assets/456")
        );
        input["tag_name"] = "beta-0.1.11-4".into();
        assert!(beta_manifest(&input, api).is_err());
        input["tag_name"] = "beta-0.1.11-3".into();
        input["assets"][1]["id"] = "../other".into();
        assert!(beta_manifest(&input, api).is_err());
        assert!(access(false).unwrap().is_none());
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
}
