#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod archive;
mod credentials;
mod database;
mod formats;
mod hub;
mod library;
mod metadata;
mod model;
mod model_delete;
mod quant_package;
mod quantize;
mod scanner;
mod secure_fs;
mod transfers;
mod source_update;
mod updates;
#[cfg(test)]
mod verification;

use library::{Library, View};
use model::{display_path, valid_repo, Card, Download, Profile};
use serde::{Deserialize, Serialize};
#[cfg(windows)]
use std::{
    ffi::OsString,
    os::windows::{ffi::OsStringExt, process::CommandExt},
};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::PathBuf,
    process::Command,
    sync::Arc,
};
use tauri::{Manager, State, WebviewWindow};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

type AppLibrary<'a> = State<'a, Arc<Library>>;

async fn background<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn license_notices() -> &'static str {
    concat!(
        include_str!("../../LICENSE"),
        "\n\n",
        include_str!("../../THIRD_PARTY_LICENSES.md")
    )
}

#[tauri::command]
fn catalog(state: AppLibrary<'_>, revision: u64) -> Option<View> {
    state.view(revision)
}

#[tauri::command]
fn transfer_list(state: AppLibrary<'_>) -> Vec<Download> {
    state
        .inner
        .lock()
        .unwrap()
        .catalog
        .downloads
        .values()
        .filter(|job| job.state != "cancelling")
        .map(|job| Download {
            staging_name: None,
            staging_id: None,
            staging_parent: None,
            root_id: None,
            ..job.clone()
        })
        .collect()
}

#[tauri::command]
fn scan(state: AppLibrary<'_>) {
    state.inner().request_scan(true);
}

#[tauri::command]
async fn choose_folders(state: AppLibrary<'_>, window: WebviewWindow) -> Result<usize, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let paths = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Add library folders")
            .blocking_pick_folders();
        let paths = paths
            .unwrap_or_default()
            .into_iter()
            .filter_map(|path| path.into_path().ok())
            .collect::<Vec<_>>();
        if paths.is_empty() {
            return Ok(0);
        }
        library.add_roots(paths)
    })
    .await
}

#[tauri::command]
async fn remove_root(state: AppLibrary<'_>, root: String) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        library.edit(|cat| {
            cat.roots.retain(|item| item.path != root);
            cat.files.retain(|_, record| record.root != root);
            for job in cat.downloads.values_mut().filter(|job| {
                job.root == root && !matches!(job.state.as_str(), "complete" | "cancelling")
            }) {
                job.state = "paused".into();
                job.speed = 0;
            }
            Ok(())
        })?;
        library.request_scan(true);
        Ok(())
    })
    .await
}

#[tauri::command]
async fn offline_mode(state: AppLibrary<'_>, offline: bool) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        library.edit(|cat| {
            cat.offline = offline;
            if offline {
                for job in cat
                    .downloads
                    .values_mut()
                    .filter(|job| matches!(job.state.as_str(), "queued" | "running"))
                {
                    job.state = "paused".into();
                    job.speed = 0;
                }
            }
            Ok(())
        })?;
        if !offline {
            library.request_scan(true);
        }
        Ok(())
    })
    .await
}

#[tauri::command]
async fn set_auto_lookup(state: AppLibrary<'_>, enabled: bool) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        library.edit(|catalog| {
            catalog.auto_lookup = enabled;
            Ok(())
        })?;
        if enabled {
            library.auto_match();
        }
        Ok(())
    })
    .await
}

fn check_profile(profile: &mut Profile) -> Result<(), String> {
    profile.repo = profile
        .repo
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .map(valid_repo)
        .transpose()?;
    let size = serde_json::to_vec(profile)
        .map_err(|e| e.to_string())?
        .len();
    if size > 256 * 1024 || profile.tags.len() > 100 || profile.collections.len() > 100 {
        return Err("This model's personal metadata exceeds the size limit.".into());
    }
    Ok(())
}

#[tauri::command]
async fn load_repo(state: AppLibrary<'_>, repo: String) -> Result<Card, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let repo = valid_repo(&repo)?;
        {
            let inner = library.inner.lock().unwrap();
            if inner.catalog.offline {
                return inner.catalog.cards.get(&repo).cloned().ok_or_else(|| {
                    "This repository is not cached. Turn off offline mode to fetch it.".into()
                });
            }
        }
        let card = hub::lookup_if(&repo, &|| !library.inner.lock().unwrap().catalog.offline)?;
        library.edit(|cat| {
            cat.cards.insert(repo, card.clone());
            cat.cards.insert(card.id.clone(), card.clone());
            Ok(())
        })?;
        Ok(card)
    })
    .await
}

#[tauri::command]
async fn start_download(
    state: AppLibrary<'_>,
    repo: String,
    selection: Vec<String>,
    root: String,
) -> Result<usize, String> {
    let library = Arc::clone(state.inner());
    background(move || transfers::enqueue(&library, repo, selection, root)).await
}

#[tauri::command]
async fn transfer_action(
    state: AppLibrary<'_>,
    ids: Vec<String>,
    pause: bool,
) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || transfers::set_state(&library, &ids, pause)).await
}

#[tauri::command]
async fn remove_transfers(
    state: AppLibrary<'_>,
    ids: Vec<String>,
    cancel: bool,
) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || transfers::remove(&library, &ids, cancel)).await
}

#[cfg(windows)]
fn explorer() -> Result<Command, String> {
    let mut path = [0u16; 32768];
    let length = unsafe {
        windows_sys::Win32::System::SystemInformation::GetWindowsDirectoryW(
            path.as_mut_ptr(),
            path.len() as u32,
        )
    } as usize;
    if length == 0 || length >= path.len() {
        return Err("Could not locate Windows Explorer.".into());
    }
    Ok(Command::new(
        PathBuf::from(OsString::from_wide(&path[..length])).join("explorer.exe"),
    ))
}

fn resolve_reveal_target(library: &Library, path: &str) -> Result<(String, bool), String> {
    let want = display_path(path);
    // 1. Indexed library file (exact key or case-insensitive display_path match on Windows/macOS).
    let indexed = {
        let inner = library.inner.lock().unwrap();
        inner.catalog.files.get(path).cloned().or_else(|| {
            inner
                .catalog
                .files
                .values()
                .find(|r| model::same_path(&display_path(&r.path), &want))
                .cloned()
        })
    };
    if let Some(rec) = indexed {
        let (_directory, _file) = scanner::checked_file(&rec, secure_fs::FileAccess::Read)
            .map_err(|error| error.to_string())?;
        return Ok((display_path(&rec.path), false));
    }

    // 2. Completed quantization output file (may not be indexed yet or may lack \\?\ prefix).
    let quant_output = library
        .quant
        .lock()
        .unwrap()
        .job
        .as_ref()
        .filter(|j| j.state == "done")
        .and_then(|j| j.output_path.clone());
    if let Some(out) = quant_output {
        if model::same_path(&display_path(&out), &want) {
            let clean = display_path(&out);
            let (_dir, _file) = secure_fs::open_user_file(
                std::path::Path::new(&clean),
                secure_fs::FileAccess::Read,
            )
            .map_err(|error| error.to_string())?;
            return Ok((clean, false));
        }
    }

    // 3. Completed archive operation destination (restored folder or exported .llma file).
    let archive_dest = library
        .archive
        .lock()
        .unwrap()
        .job
        .as_ref()
        .filter(|j| j.state == "done")
        .and_then(|j| j.summary.as_ref())
        .and_then(|s| s.destination.clone());
    if let Some(dest) = archive_dest {
        if model::same_path(&display_path(&dest), &want) {
            let clean = display_path(&dest);
            let p = std::path::Path::new(&clean);
            if secure_fs::Directory::open(p).is_ok() {
                return Ok((clean, true));
            }
            let (_dir, _file) = secure_fs::open_user_file(p, secure_fs::FileAccess::Read)
                .map_err(|error| error.to_string())?;
            return Ok((clean, false));
        }
    }

    Err("This file is no longer in the library.".into())
}

#[tauri::command]
async fn reveal_file(state: AppLibrary<'_>, path: String) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let (target, is_dir) = resolve_reveal_target(&library, &path)?;
        if target.contains('"') || target.chars().any(|c| c.is_control()) {
            return Err("Unsupported characters in file path.".into());
        }
        #[cfg(windows)]
        {
            if is_dir {
                explorer()?
                    .raw_arg(format!("\"{target}\""))
                    .spawn()
                    .map_err(|e| e.to_string())?;
            } else {
                explorer()?
                    .raw_arg(format!("/select,\"{target}\""))
                    .spawn()
                    .map_err(|e| e.to_string())?;
            }
        }
        #[cfg(target_os = "macos")]
        {
            let mut cmd = Command::new("open");
            if !is_dir {
                cmd.arg("-R");
            }
            cmd.arg(&target).spawn().map_err(|e| e.to_string())?;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let open_target = if is_dir {
                std::path::Path::new(&target)
            } else {
                std::path::Path::new(&target)
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("/"))
            };
            Command::new("/usr/bin/xdg-open")
                .arg(open_target)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .await
}

#[tauri::command]
async fn delete_model(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    group: String,
    paths: Vec<String>,
    revision: u64,
) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let (files, membership) = {
            let inner = library.inner.lock().unwrap();
            if inner.revision != revision {
                return Err("The library changed. Review the files and try again.".into());
            }
            let files = model_delete::plan(&inner.catalog, &group, &paths)?;
            (files, model_delete::membership(&inner.catalog))
        };
        let confirmed = window
            .dialog()
            .message(model_delete::prompt(&files))
            .parent(&window)
            .title("Delete model")
            .kind(MessageDialogKind::Warning)
            .buttons(MessageDialogButtons::OkCancelCustom(
                "Delete permanently".into(),
                "Cancel".into(),
            ))
            .blocking_show();
        if !confirmed {
            return Ok(false);
        }
        let result = library.edit(|cat| {
            if model_delete::membership(cat) != membership {
                return Err("Library files changed during confirmation. Review the list again.".into());
            }
            model_delete::remove(cat, &group, &files)
        });
        library.request_scan(true);
        match result? {
            Some(error) => Err(error),
            None => Ok(true),
        }
    })
    .await
}

#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
struct Archive {
    version: u32,
    collections: Vec<String>,
    profiles: BTreeMap<String, Profile>,
    names: BTreeMap<String, String>,
    cards: BTreeMap<String, Card>,
    automatic: BTreeMap<String, String>,
}

#[tauri::command]
async fn export_archive(state: AppLibrary<'_>, window: WebviewWindow) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let file = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Export library metadata")
            .set_file_name("LoadedLLM-library.json")
            .add_filter("LoadedLLM archive", &["json"])
            .blocking_save_file();
        let Some(path) = file.and_then(|file| file.into_path().ok()) else {
            return Ok(false);
        };
        if path
            .extension()
            .and_then(|v| v.to_str())
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("json"))
        {
            return Err("Choose a .json file for the metadata export.".into());
        }
        let archive = {
            let inner = library.inner.lock().unwrap();
            let cat = &inner.catalog;
            Archive {
                version: 1,
                collections: cat.collections.clone(),
                profiles: cat.profiles.clone(),
                names: cat
                    .files
                    .values()
                    .map(|file| (file.group.clone(), file.title.clone()))
                    .collect(),
                cards: cat.cards.clone(),
                automatic: cat.automatic.clone(),
            }
        };
        if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case("config.json"))
        {
            return Err(
                "Choose a separate archive filename. Model config files are protected.".into(),
            );
        }
        let data = metadata::encode(&archive, metadata::CATALOG_LIMIT)
            .map_err(|error| error.to_string())?;
        let (_directory, mut file) =
            secure_fs::open_user_file(&path, secure_fs::FileAccess::Create).map_err(|error| {
                format!("Could not create the archive. Choose a new filename. {error}")
            })?;
        file.write_all(&data)
            .and_then(|_| file.sync_all())
            .map_err(|e| e.to_string())?;
        Ok(true)
    })
    .await
}

#[tauri::command]
async fn import_archive(
    state: AppLibrary<'_>,
    window: WebviewWindow,
) -> Result<Option<usize>, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let selected = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Import library metadata")
            .add_filter("LoadedLLM archive", &["json"])
            .blocking_pick_file();
        let Some(path) = selected.and_then(|file| file.into_path().ok()) else {
            return Ok(None);
        };
        const MAX: usize = metadata::CATALOG_LIMIT;
        let mut data = Vec::new();
        let (_directory, file) = secure_fs::open_user_file(&path, secure_fs::FileAccess::Read)
            .map_err(|error| error.to_string())?;
        file.take(MAX as u64 + 1)
            .read_to_end(&mut data)
            .map_err(|error| error.to_string())?;
        let mut archive: Archive =
            metadata::parse(&data, MAX).map_err(|e| format!("Invalid LoadedLLM archive: {e}"))?;
        if archive.version != 1 {
            return Err("Unsupported LoadedLLM archive version.".into());
        }
        for profile in archive.profiles.values_mut() {
            check_profile(profile)?;
        }
        for (key, card) in &mut archive.cards {
            valid_repo(key)?;
            valid_repo(&card.id)?;
            hub::correct_repository_facts(card);
            card.related.clear();
        }
        for id in archive.automatic.values() {
            valid_repo(id)?;
        }
        library.edit(|cat| {
            let mut existing = BTreeMap::new();
            let mut exact = std::collections::HashSet::new();
            for file in cat.files.values() {
                exact.insert(file.group.clone());
                let owners = existing
                    .entry(file.title.clone())
                    .or_insert_with(std::collections::HashSet::new);
                owners.insert(file.group.clone());
            }
            let match_group = |key: &str| {
                if exact.contains(key) {
                    return key.to_owned();
                }
                archive
                    .names
                    .get(key)
                    .and_then(|name| existing.get(name))
                    .filter(|keys| keys.len() == 1)
                    .and_then(|keys| keys.iter().next())
                    .cloned()
                    .unwrap_or_else(|| key.to_owned())
            };
            for name in archive
                .collections
                .into_iter()
                .map(|name| name.trim().to_owned())
                .filter(|name| !name.is_empty() && name.chars().count() <= 60)
            {
                if !cat.collections.contains(&name) {
                    cat.collections.push(name);
                }
            }
            cat.collections.sort_by_key(|name| name.to_lowercase());
            let mut added = 0;
            for (key, profile) in archive.profiles {
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    cat.profiles.entry(match_group(&key))
                {
                    entry.insert(profile);
                    added += 1;
                }
            }
            for (key, repo) in archive.automatic {
                cat.automatic.entry(match_group(&key)).or_insert(repo);
            }
            for (key, card) in archive.cards {
                cat.cards.entry(key).or_insert(card);
            }
            Ok(Some(added))
        })
    })
    .await
}

#[tauri::command]
async fn archive_store_info(
    state: AppLibrary<'_>,
    revision: Option<u64>,
    force: Option<bool>,
) -> Result<Option<archive::ArchiveOverview>, String> {
    let library = Arc::clone(state.inner());
    background(move || archive::overview_cached(&library, revision, force.unwrap_or(false))).await
}

#[tauri::command]
async fn choose_archive_store(
    state: AppLibrary<'_>,
    window: WebviewWindow,
) -> Result<Option<String>, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let picked = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Choose archive pack store folder")
            .blocking_pick_folder();
        let Some(path) = picked.and_then(|p| p.into_path().ok()) else {
            return Ok(None);
        };
        let dir = secure_fs::Directory::open(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let clean = display_path(&model::path_key(dir.path()));
        let _start = archive::reserve_job_start(&library)?;
        if library.inner.lock().unwrap().catalog.roots.iter().any(|root|
            std::path::Path::new(&display_path(&root.path)).starts_with(&clean)) {
            return Err("Choose a dedicated archive subfolder outside or below your library roots.".into());
        }
        // Verify pack store can be created/opened at this location
        llma::store::PackStore::open(&clean)
            .map_err(|e| format!("Could not initialize archive store here: {e}"))?;
        library.edit(|cat| {
            cat.archive_store = Some(clean.clone());
            Ok(())
        })?;
        archive::invalidate_cache(&library);
        library.request_scan(true);
        Ok(Some(clean))
    })
    .await
}

#[tauri::command]
async fn archive_estimate(
    state: AppLibrary<'_>,
    models: Vec<archive::ArchiveModelRequest>,
    mode: String,
) -> Result<llma::store::EstimateSummary, String> {
    let library = Arc::clone(state.inner());
    background(move || archive::estimate(&library, models, mode)).await
}

#[tauri::command]
async fn archive_start(
    state: AppLibrary<'_>,
    models: Vec<archive::ArchiveModelRequest>,
    mode: String,
) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || archive::start_archive(&library, models, mode)).await
}

#[tauri::command]
fn archive_cancel(state: AppLibrary<'_>) {
    archive::cancel_job(state.inner());
}

#[tauri::command]
fn archive_clear_job(state: AppLibrary<'_>) {
    archive::clear_job(state.inner());
}

#[tauri::command]
async fn archive_restore_plan(
    state: AppLibrary<'_>,
    model_id: String,
    custom_dir: Option<String>,
) -> Result<archive::RestorePlan, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let custom = custom_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        archive::plan_restore(&library, &model_id, custom.as_deref())
    })
    .await
}

#[tauri::command]
async fn archive_pick_restore_folder(window: WebviewWindow) -> Result<Option<String>, String> {
    background(move || {
        let picked = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Choose destination folder for restored model")
            .blocking_pick_folder();
        let Some(path) = picked.and_then(|p| p.into_path().ok()) else {
            return Ok(None);
        };
        secure_fs::Directory::open(&path).map_err(|e| e.to_string())?;
        Ok(Some(display_path(&path.to_string_lossy())))
    })
    .await
}

#[tauri::command]
async fn archive_restore(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    model_id: String,
    dest_dir: Option<String>,
) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let dest = if let Some(explicit) = dest_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            PathBuf::from(explicit)
        } else {
            let plan = archive::plan_restore(&library, &model_id, None)?;
            if plan.original_in_library && plan.original_conflicts.is_empty() && !plan.original_dir.is_empty() {
                PathBuf::from(&plan.original_dir)
            } else {
                let picked = window
                    .dialog()
                    .file()
                    .set_parent(&window)
                    .set_title("Choose destination folder for restored model")
                    .blocking_pick_folder();
                let Some(path) = picked.and_then(|p| p.into_path().ok()) else {
                    return Ok(false);
                };
                let resolved_plan = archive::plan_restore(&library, &model_id, Some(&path))?;
                PathBuf::from(&resolved_plan.effective_dir)
            }
        };
        archive::start_restore(&library, model_id, dest, false)?;
        Ok(true)
    })
    .await
}

#[tauri::command]
async fn archive_verify(state: AppLibrary<'_>, model_id: String) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        archive::start_verify(&library, model_id)?;
        Ok(true)
    })
    .await
}

#[tauri::command]
async fn archive_delete(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    model_id: String,
) -> Result<Option<u64>, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let preview = archive::delete_preview(&library, &model_id)?;
        let shared_note = if preview.shared_with_models.is_empty() {
            String::new()
        } else {
            format!(
                "\n\nShared weights kept alive for {} other archived model(s): {:.2} GB.",
                preview.shared_with_models.len(),
                preview.kept_shared_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        };
        let confirmed = window
            .dialog()
            .message(format!(
                "Delete archived copy of '{}'?\n\nDisk space reclaimed: {:.2} GB.{}",
                preview.title,
                preview.reclaimable_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                shared_note
            ))
            .parent(&window)
            .title("Delete archived model")
            .kind(MessageDialogKind::Warning)
            .buttons(MessageDialogButtons::OkCancelCustom(
                "Delete archive".into(),
                "Cancel".into(),
            ))
            .blocking_show();
        if !confirmed {
            return Ok(None);
        }
        let reclaimed = archive::delete_archived(&library, &model_id)?;
        Ok(Some(reclaimed))
    })
    .await
}

#[tauri::command]
async fn archive_delete_originals(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    model_id: String,
) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let (title, records, kept_shared) = archive::find_existing_originals(&library, &model_id)?;
        if records.is_empty() {
            return Err(if kept_shared > 0 {
                format!(
                    "The remaining {} companion file(s) for '{}' are shared with other local models and were kept on disk.",
                    kept_shared, title
                )
            } else {
                "No original model files remain in your library folders for this archive.".into()
            });
        }
        let total: u64 = records.iter().map(|(r, _)| r.size).sum();
        let shared_note = if kept_shared > 0 {
            format!(
                "\n\n{} shared companion file(s) used by other local models will be kept on disk.",
                kept_shared
            )
        } else {
            String::new()
        };
        let confirmed = window
            .dialog()
            .message(format!(
                "Permanently delete {} original file(s) for '{}' to reclaim {:.2} GB?\n\nLoadedLLM will verify the archive and re-check every original file's SHA-256 before deleting. Your lossless archive stays safely in the pack store and can be restored anytime.{}",
                records.len(),
                title,
                total as f64 / (1024.0 * 1024.0 * 1024.0),
                shared_note
            ))
            .parent(&window)
            .title("Reclaim space — delete original files")
            .kind(MessageDialogKind::Warning)
            .buttons(MessageDialogButtons::OkCancelCustom(
                "Delete originals".into(),
                "Cancel".into(),
            ))
            .blocking_show();
        if !confirmed {
            return Ok(false);
        }
        archive::start_delete_originals(&library, model_id, title, records)?;
        Ok(true)
    })
    .await
}

#[tauri::command]
async fn archive_export(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    model_id: String,
) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let save = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Export portable .llma cold archive")
            .set_file_name(&format!("{model_id}.llma"))
            .add_filter("LoadedLLM Model Archive", &["llma"])
            .blocking_save_file();
        let Some(path) = save.and_then(|f| f.into_path().ok()) else {
            return Ok(false);
        };
        archive::start_export(&library, model_id, path)?;
        Ok(true)
    })
    .await
}

#[tauri::command]
async fn archive_import(
    state: AppLibrary<'_>,
    window: WebviewWindow,
) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let open = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Import portable .llma cold archive")
            .add_filter("LoadedLLM Model Archive", &["llma"])
            .blocking_pick_file();
        let Some(path) = open.and_then(|f| f.into_path().ok()) else {
            return Ok(false);
        };
        archive::start_import(&library, path)?;
        Ok(true)
    })
    .await
}

#[tauri::command]
fn quant_tool_info(state: AppLibrary<'_>) -> quantize::QuantToolInfo {
    quantize::tool_info(state.inner())
}

#[tauri::command]
async fn quant_install_tool(state: AppLibrary<'_>) -> Result<String, String> {
    let library = Arc::clone(state.inner());
    background(move || quantize::install_quantizer(&library)).await
}

#[tauri::command]
fn quant_list_recipes(
    state: AppLibrary<'_>,
    repo: Option<String>,
    title: String,
) -> quantize::QuantRecipesResponse {
    let key = quantize::recipe_key_for(repo.as_deref(), &title);
    quantize::list_recipes(state.inner(), &key)
}

#[tauri::command]
async fn quant_fetch_recipes(
    state: AppLibrary<'_>,
    repo: String,
    title: String,
) -> Result<quantize::QuantRecipesResponse, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let key = quantize::recipe_key_for(Some(&repo), &title);
        quantize::fetch_recipes(&library, &repo, &key)
    })
    .await
}

#[tauri::command]
async fn quant_start(
    state: AppLibrary<'_>,
    request: quantize::QuantStartRequest,
) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || quantize::start_quantize(&library, request)).await
}

#[tauri::command]
fn quant_cancel(state: AppLibrary<'_>) {
    quantize::cancel_job(state.inner());
}

#[tauri::command]
async fn search_hub(
    state: AppLibrary<'_>,
    query: String,
    gguf_only: bool,
    sort: String,
) -> Result<Vec<hub::HubSearchItem>, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        if library.inner.lock().unwrap().catalog.offline {
            return Err("Offline mode is on. Switch it off in Settings to search Hugging Face.".into());
        }
        hub::search_models(&query, gguf_only, &sort)
    })
    .await
}

#[tauri::command]
async fn unlock_hf_token(state: AppLibrary<'_>) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        library.load_token(true);
        Ok(())
    }).await
}

#[tauri::command]
async fn set_hf_token(state: AppLibrary<'_>, token: String) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || library.set_hf_token(token)).await
}

#[tauri::command]
fn quant_clear_job(state: AppLibrary<'_>) {
    quantize::clear_job(state.inner());
}

#[cfg(target_os = "macos")]
fn show_mac_window(window: &WebviewWindow) -> tauri::Result<()> {
    // Use logical points, excluding the menu bar and Dock. Size the content
    // before showing the window so the default frame never flashes onscreen.
    if let Ok(Some(screen)) = window.current_monitor() {
        let area = screen.work_area();
        let scale = screen.scale_factor();
        let size = area.size.to_logical::<f64>(scale);
        let origin = area.position.to_logical::<f64>(scale);
        let width = (size.width * 0.72).max(850.0).min(size.width - 32.0);
        let height = (size.height * 0.70 - 28.0).max(520.0).min(size.height - 64.0);
        window.set_size(tauri::LogicalSize::new(width.round(), height.round()))?;
        let frame = window.outer_size()?.to_logical::<f64>(scale);
        window.set_position(tauri::LogicalPosition::new(
            (origin.x + (size.width - frame.width) / 2.0).round(),
            (origin.y + (size.height - frame.height) / 2.0).round(),
        ))?;
    }
    window.show()
}

fn parse_wait_pid_from(mut args: impl Iterator<Item = String>) -> Option<u32> {
    while let Some(arg) = args.next() {
        if arg == "--wait-pid" {
            return args.next().and_then(|v| v.parse::<u32>().ok());
        }
        if let Some(rest) = arg.strip_prefix("--wait-pid=") {
            return rest.parse::<u32>().ok();
        }
    }
    None
}

#[cfg(windows)]
pub(crate) fn wait_for_pid_exit(pid: u32, timeout: std::time::Duration) {
    if pid == 0 || pid == std::process::id() {
        return;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut std::ffi::c_void;
        fn WaitForSingleObject(handle: *mut std::ffi::c_void, millis: u32) -> u32;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    const SYNCHRONIZE: u32 = 0x0010_0000;
    let millis = timeout.as_millis().min((u32::MAX - 1) as u128) as u32;
    unsafe {
        let handle = OpenProcess(SYNCHRONIZE, 0, pid);
        if !handle.is_null() {
            let _ = WaitForSingleObject(handle, millis);
            let _ = CloseHandle(handle);
        }
    }
}

#[cfg(unix)]
pub(crate) fn wait_for_pid_exit(pid: u32, timeout: std::time::Duration) {
    if pid == 0 || pid == std::process::id() {
        return;
    }
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        let alive = unsafe { libc::kill(pid as libc::pid_t, 0) } == 0
            || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        if !alive {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[cfg(windows)]
fn focus_existing_window(title: &str) -> bool {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(class_name: *const u16, window_name: *const u16) -> *mut std::ffi::c_void;
        fn ShowWindow(hwnd: *mut std::ffi::c_void, cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: *mut std::ffi::c_void) -> i32;
    }
    const SW_RESTORE: i32 = 9;
    let title_w: Vec<u16> = std::ffi::OsStr::new(title)
        .encode_wide()
        .chain(Some(0))
        .collect();
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), title_w.as_ptr());
        if hwnd.is_null() {
            return false;
        }
        let _ = ShowWindow(hwnd, SW_RESTORE);
        let _ = SetForegroundWindow(hwnd);
        true
    }
}

#[cfg(windows)]
fn show_startup_error(title: &str, message: &str) {
    if message.contains("already running") && focus_existing_window(title) {
        return;
    }
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(
            hwnd: *mut std::ffi::c_void,
            text: *const u16,
            caption: *const u16,
            kind: u32,
        ) -> i32;
    }
    const MB_OK: u32 = 0x0000_0000;
    const MB_ICONINFORMATION: u32 = 0x0000_0040;
    const MB_ICONERROR: u32 = 0x0000_0010;
    let icon = if message.contains("already running") {
        MB_ICONINFORMATION
    } else {
        MB_ICONERROR
    };
    let text_w: Vec<u16> = std::ffi::OsStr::new(message)
        .encode_wide()
        .chain(Some(0))
        .collect();
    let title_w: Vec<u16> = std::ffi::OsStr::new(title)
        .encode_wide()
        .chain(Some(0))
        .collect();
    unsafe {
        MessageBoxW(std::ptr::null_mut(), text_w.as_ptr(), title_w.as_ptr(), MB_OK | icon);
    }
}

#[cfg(not(windows))]
fn show_startup_error(title: &str, message: &str) {
    #[cfg(target_os = "macos")]
    {
        // Pass user-visible text as arguments, never as AppleScript source.
        let _ = Command::new("/usr/bin/osascript")
            .args(["-e", "on run argv", "-e", "display alert (item 1 of argv) message (item 2 of argv)",
                "-e", "end run", title, message]).status();
    }
    eprintln!("{title}: {message}");
}

fn main() {
    if let Some(pid) = parse_wait_pid_from(std::env::args().skip(1)) {
        wait_for_pid_exit(pid, std::time::Duration::from_secs(10));
    }
    // Acquire the library before creating a window. Setup errors inside the event
    // loop panic, and an early webview could request state before it was managed.
    let context = tauri::generate_context!();
    let initialize = || -> Result<_, String> {
        // Standalone QA can only create a fresh, offline profile. Never accept a
        // caller-supplied library path or migrate credentials into a test profile.
        let scratch = if std::env::var("LOADEDLLM_TEST_ISOLATED").as_deref() == Ok("1") {
            Some(tempfile::tempdir().map_err(|e| e.to_string())?)
        } else {
            None
        };
        let directory = match scratch.as_ref() {
            Some(temp) => temp.path().join("profile"),
            None => dirs::data_local_dir().ok_or("Cannot locate local application data.")?
                .join(&context.config().identifier),
        };
        let lib = Library::open(directory)?;
        if scratch.is_some() {
            lib.edit(|cat| { cat.offline = true; Ok(()) })?;
        }
        Ok((lib, scratch))
    };
    let (library, scratch) = initialize().unwrap_or_else(|msg| {
        show_startup_error("LoadedLLM", &msg);
        std::process::exit(1);
    });
    let run_res = tauri::Builder::default()
        .manage(Arc::clone(&library))
        .manage(scratch)
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(updates::UpdateLock::default())
        .plugin(tauri_plugin_dialog::init())
        .setup(move |app| {
            let isolated = app.state::<Option<tempfile::TempDir>>().is_some();
            library::watcher(&library, isolated);
            #[cfg(target_os = "macos")]
            if let Some(window) = app.get_webview_window("main") {
                if let Err(error) = show_mac_window(&window) {
                    show_startup_error("LoadedLLM", &error.to_string());
                    std::process::exit(1);
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            updates::beta_supported,
            updates::set_beta_access,
            updates::update_ready,
            updates::check_update,
            updates::install_update,
            license_notices,
            catalog,
            transfer_list,
            scan,
            choose_folders,
            remove_root,
            offline_mode,
            set_auto_lookup,
            set_hf_token,
            unlock_hf_token,
            load_repo,
            search_hub,
            start_download,
            transfer_action,
            remove_transfers,
            reveal_file,
            delete_model,
            export_archive,
            import_archive,
            archive_store_info,
            choose_archive_store,
            archive_estimate,
            archive_start,
            archive_cancel,
            archive_clear_job,
            archive_restore_plan,
            archive_pick_restore_folder,
            archive_restore,
            archive_verify,
            archive_delete,
            archive_delete_originals,
            archive_export,
            archive_import,
            quant_tool_info,
            quant_install_tool,
            quant_list_recipes,
            quant_fetch_recipes,
            quant_start,
            quant_cancel,
            quant_clear_job
        ])
        .run(context);
    if let Err(err) = run_res {
        let message = format!("LoadedLLM could not start: {err}");
        show_startup_error("LoadedLLM", &message);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod reveal_tests {
    use super::*;

    #[test]
    fn resolve_reveal_target_supports_indexed_quantized_restored_and_exported_outputs() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let root_dir = tmp.path().join("library");
        let restore_dir = tmp.path().join("restored-model");
        let export_file = tmp.path().join("portable.llma");
        let quant_file = tmp.path().join("Q4_K_M").join("model-Q4_K_M.gguf");
        let unindexed = tmp.path().join("secret.txt");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::create_dir_all(quant_file.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&restore_dir).unwrap();
        let indexed_file = root_dir.join("base.gguf");
        std::fs::write(&indexed_file, b"GGUFbase").unwrap();
        std::fs::write(&export_file, b"LLMAv001").unwrap();
        std::fs::write(&unindexed, b"private").unwrap();

        let lib = Library::open(data_dir).unwrap();
        lib.add_roots(vec![root_dir.clone()]).unwrap();
        lib.scan_now().unwrap();

        // 1. Indexed file works with both canonical key and plain display path
        let indexed_key = lib
            .inner
            .lock()
            .unwrap()
            .catalog
            .files
            .keys()
            .find(|k| k.ends_with("base.gguf"))
            .cloned()
            .unwrap();
        let (target1, is_dir1) = resolve_reveal_target(&lib, &indexed_key).unwrap();
        assert!(!is_dir1 && target1.ends_with("base.gguf"));
        let (target2, is_dir2) = resolve_reveal_target(&lib, &display_path(&indexed_key)).unwrap();
        assert!(!is_dir2 && target2.ends_with("base.gguf"));

        // 2. Arbitrary unindexed file is rejected
        assert!(resolve_reveal_target(&lib, &unindexed.to_string_lossy()).is_err());

        // 3. Completed quantization output is accepted even without \\?\ prefix
        std::fs::write(&quant_file, b"GGUFquant").unwrap();
        assert!(resolve_reveal_target(&lib, &quant_file.to_string_lossy()).is_err());
        lib.quant.lock().unwrap().job = Some(quantize::QuantJobStatus {
            state: "done".into(),
            stage: "done".into(),
            model_title: "Base".into(),
            recipe_name: "Q4_K_M".into(),
            tensors_done: 1,
            tensors_total: 1,
            percent: 100.0,
            elapsed_secs: 1,
            eta_secs: None,
            bytes_written: 9,
            source_bytes: 8,
            source_precision: Some("BF16".into()),
            output_path: Some(display_path(&quant_file.to_string_lossy())),
            message: None,
            error: None,
        });
        let (q_target, q_is_dir) =
            resolve_reveal_target(&lib, &display_path(&quant_file.to_string_lossy())).unwrap();
        assert!(!q_is_dir && q_target.ends_with("model-Q4_K_M.gguf"));

        // 4. Completed restore directory resolves with is_dir = true
        let make_summary = |kind: &str, dest: &std::path::Path| archive::ArchiveJobStatus {
            kind: kind.into(),
            state: "done".into(),
            model_index: 1,
            model_count: 1,
            progress: None,
            results: Vec::new(),
            message: None,
            error: None,
            elapsed_secs: 1.0,
            stage_eta_secs: None,
            smoothed_speed_bps: 0,
            stalled: false,
            cancellable: false,
            summary: Some(archive::OperationSummary {
                kind: kind.into(),
                title: "Base".into(),
                original_bytes: 8,
                stored_bytes: 8,
                saved_bytes: 0,
                deduped_bytes: 0,
                delta_chunks: 0,
                file_count: 1,
                compress_ms: 0,
                verify_ms: 0,
                total_ms: 1000,
                avg_speed_bps: 8,
                verified_sha256: true,
                destination: Some(display_path(&dest.to_string_lossy())),
                destination_in_library: false,
            }),
        };
        lib.archive.lock().unwrap().job = Some(make_summary("restore", &restore_dir));
        let (r_target, r_is_dir) =
            resolve_reveal_target(&lib, &display_path(&restore_dir.to_string_lossy())).unwrap();
        assert!(r_is_dir && r_target.ends_with("restored-model"));

        // 5. Completed export .llma file resolves with is_dir = false
        lib.archive.lock().unwrap().job = Some(make_summary("export", &export_file));
        let (e_target, e_is_dir) =
            resolve_reveal_target(&lib, &display_path(&export_file.to_string_lossy())).unwrap();
        assert!(!e_is_dir && e_target.ends_with("portable.llma"));
    }
}
