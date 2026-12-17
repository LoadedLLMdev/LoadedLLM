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

fn check(app: &AppHandle, lib: &Library) -> Result<Option<Update>, String> {
    ready(lib, false)?;
    let updater = app
        .updater_builder()
        .restart_after_install(true)
        .build()
        .map_err(|e| e.to_string())?;
    let feed = include_str!("../tauri.conf.json");
    let config: serde_json::Value = serde_json::from_str(feed).map_err(|e| e.to_string())?;
    let url = config["plugins"]["updater"]["endpoints"][0]
        .as_str()
        .ok_or("Missing update feed")?;
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .redirect(Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    client
        .get(url)
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|_| "Cannot reach the update feed. Check your connection or try again later.")?
        .take(65537)
        .read_to_end(&mut bytes)
        .map_err(|_| "Incomplete update information")?;
    if bytes.len() > 65536 {
        return Err("Update information is too large.".into());
    }
    let release = serde_json::from_slice(&bytes).map_err(|_| "Invalid update information.")?;
    let update = updater
        .restore_update(release)
        .map_err(|_| "No compatible package for this device.")?;
    if let Some(u) = &update {
        if u.download_url.as_str() != package_url(&u.version) {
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
pub async fn check_update(app: AppHandle, state: AppLibrary<'_>) -> Result<Option<String>, String> {
    let lib = Arc::clone(state.inner());
    background(move || Ok(check(&app, &lib)?.map(|u| u.version))).await
}

#[tauri::command]
pub async fn install_update(
    app: AppHandle,
    state: AppLibrary<'_>,
    lock: State<'_, UpdateLock>,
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
        let update = check(&app, &lib)?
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
        let mut response = client
            .get(update.download_url.clone())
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
