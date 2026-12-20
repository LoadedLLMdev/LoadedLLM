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
use model::{display_path, valid_repo, Card, Download, Profile, Record};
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
use tauri::{AppHandle, Manager, State, WebviewWindow};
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

#[allow(dead_code)]
#[tauri::command]
async fn save_profile(
    state: AppLibrary<'_>,
    group: String,
    mut profile: Profile,
) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        check_profile(&mut profile)?;
        library.edit(|cat| {
            if !cat.files.values().any(|file| file.group == group) {
                return Err("The model is no longer indexed.".into());
            }
            profile
                .collections
                .retain(|name| cat.collections.contains(name));
            cat.profiles.insert(group, profile);
            Ok(())
        })
    })
    .await
}

#[allow(dead_code)]
#[tauri::command]
async fn favorite(state: AppLibrary<'_>, group: String, value: bool) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        library.edit(|cat| {
            if !cat.files.values().any(|file| file.group == group) {
                return Err("The model is no longer indexed.".into());
            }
            cat.profiles.entry(group).or_default().favorite = value;
            Ok(())
        })
    })
    .await
}

#[allow(dead_code)]
#[tauri::command]
async fn collection(state: AppLibrary<'_>, name: String, remove: bool) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let name = name.trim().to_owned();
        if name.is_empty() || name.chars().count() > 60 {
            return Err("Enter a collection name of 1 to 60 characters.".into());
        }
        library.edit(|cat| {
            if remove {
                cat.collections.retain(|entry| entry != &name);
                for profile in cat.profiles.values_mut() {
                    profile.collections.retain(|entry| entry != &name);
                }
            } else if !cat.collections.contains(&name) {
                cat.collections.push(name);
                cat.collections.sort_by_key(|name| name.to_lowercase());
            }
            Ok(())
        })
    })
    .await
}

#[allow(dead_code)]
#[tauri::command]
fn file_info(state: AppLibrary<'_>, path: String) -> Result<Record, String> {
    state.file(&path)
}

#[allow(dead_code)]
#[tauri::command]
fn cached_repo(state: AppLibrary<'_>, repo: String) -> Result<Option<Card>, String> {
    let repo = valid_repo(&repo)?;
    Ok(state
        .inner
        .lock()
        .unwrap()
        .catalog
        .cards
        .get(&repo)
        .cloned())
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

#[tauri::command]
async fn reveal_file(state: AppLibrary<'_>, path: String) -> Result<(), String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let (_directory, _file) =
            scanner::checked_file(&library.file(&path)?, secure_fs::FileAccess::Read)
                .map_err(|error| error.to_string())?;
        let target = display_path(&path);
        if target.contains('"') || target.chars().any(|c| c.is_control()) {
            return Err("Unsupported characters in file path.".into());
        }
        #[cfg(windows)]
        {
            explorer()?
                .raw_arg(format!("/select,\"{target}\""))
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        #[cfg(target_os = "macos")]
        {
            Command::new("open")
                .arg("-R")
                .arg(&target)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let parent = std::path::Path::new(&target)
                .parent()
                .unwrap_or_else(|| std::path::Path::new("/"));
            Command::new("xdg-open")
                .arg(parent)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .await
}

#[allow(dead_code)]
#[tauri::command]
async fn open_repo(repo: String) -> Result<(), String> {
    background(move || {
        let repo = valid_repo(&repo)?;
        let url = format!("https://huggingface.co/{repo}");
        #[cfg(windows)]
        {
            explorer()?
                .arg(&url)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        #[cfg(target_os = "macos")]
        {
            Command::new("open")
                .arg(&url)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            Command::new("xdg-open")
                .arg(&url)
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
async fn archive_store_info(state: AppLibrary<'_>) -> Result<archive::ArchiveOverview, String> {
    let library = Arc::clone(state.inner());
    background(move || archive::overview(&library)).await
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
        // Verify pack store can be created/opened at this location
        llma::store::PackStore::open(&clean)
            .map_err(|e| format!("Could not initialize archive store here: {e}"))?;
        library.edit(|cat| {
            cat.archive_store = Some(clean.clone());
            Ok(())
        })?;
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
async fn archive_restore(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    model_id: String,
) -> Result<bool, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let store = llma::store::PackStore::open(library.archive_store_dir())
            .map_err(|e| e.to_string())?;
        let manifest = store.load_manifest(&model_id).map_err(|e| e.to_string())?;
        let original = PathBuf::from(display_path(&manifest.source_root));
        let roots = library.inner.lock().unwrap().catalog.roots.clone();
        // Imported archives can refer to an unrelated machine or drive.
        let known = roots.iter().any(|root| {
            let base = PathBuf::from(display_path(&root.path));
            original.strip_prefix(&base).is_ok_and(|rel| {
                rel.components().all(|c| matches!(c, std::path::Component::Normal(_)))
            }) && secure_fs::Directory::open(&base)
                .and_then(|d| d.id()).is_ok_and(|id| Some(id) == root.identity)
        });
        let dest = if known {
            secure_fs::Directory::create_tree(&original).map_err(|e| e.to_string())?;
            original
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
            secure_fs::Directory::open(&path).map_err(|e| e.to_string())?;
            path
        };
        archive::start_restore(&library, model_id, dest, false)?;
        Ok(true)
    })
    .await
}

#[tauri::command]
async fn archive_verify(state: AppLibrary<'_>, model_id: String) -> Result<String, String> {
    let library = Arc::clone(state.inner());
    background(move || archive::verify_model(&library, &model_id)).await
}

#[allow(dead_code)]
#[tauri::command]
async fn archive_delete_preview(
    state: AppLibrary<'_>,
    model_id: String,
) -> Result<llma::store::DeletePreview, String> {
    let library = Arc::clone(state.inner());
    background(move || archive::delete_preview(&library, &model_id)).await
}

#[tauri::command]
async fn archive_delete(
    state: AppLibrary<'_>,
    app: AppHandle,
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
        let confirmed = app
            .dialog()
            .message(format!(
                "Delete archived copy of '{}'?\n\nDisk space reclaimed: {:.2} GB.{}",
                preview.title,
                preview.reclaimable_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                shared_note
            ))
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
    app: AppHandle,
    model_id: String,
) -> Result<Option<u64>, String> {
    let library = Arc::clone(state.inner());
    background(move || {
        let (title, records) = archive::find_existing_originals(&library, &model_id)?;
        if records.is_empty() {
            return Err("No original model files remain in your library folders for this archive.".into());
        }
        let total: u64 = records.iter().map(|(r, _)| r.size).sum();
        let confirmed = app
            .dialog()
            .message(format!(
                "Permanently delete {} original file(s) for '{}' to reclaim {:.2} GB?\n\nYour SHA-256 verified lossless archive stays safely in the pack store and can be restored anytime.",
                records.len(),
                title,
                total as f64 / (1024.0 * 1024.0 * 1024.0)
            ))
            .title("Reclaim space — delete original files")
            .kind(MessageDialogKind::Warning)
            .buttons(MessageDialogButtons::OkCancelCustom(
                "Delete originals".into(),
                "Cancel".into(),
            ))
            .blocking_show();
        if !confirmed {
            return Ok(None);
        }
        let freed = archive::delete_originals_checked(&library, &records)?;
        Ok(Some(freed))
    })
    .await
}

#[tauri::command]
async fn archive_export(
    state: AppLibrary<'_>,
    window: WebviewWindow,
    model_id: String,
) -> Result<Option<u64>, String> {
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
            return Ok(None);
        };
        let written = archive::export_cold(&library, &model_id, &path)?;
        Ok(Some(written))
    })
    .await
}

#[tauri::command]
async fn archive_import(
    state: AppLibrary<'_>,
    window: WebviewWindow,
) -> Result<Option<String>, String> {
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
            return Ok(None);
        };
        let title = archive::import_cold(&library, &path)?;
        Ok(Some(title))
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

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(updates::UpdateLock::default())
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let directory = app.path().app_local_data_dir()?;
            let library = Library::open(directory).map_err(std::io::Error::other)?;
            library::watcher(&library);
            app.manage(library);
            #[cfg(target_os = "macos")]
            if let Some(window) = app.get_webview_window("main") {
                show_mac_window(&window)?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            updates::beta_supported,
            updates::set_beta_access,
            updates::update_ready,
            updates::check_update,
            updates::install_update,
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
        .run(tauri::generate_context!())
        .expect("start LoadedLLM");
}

