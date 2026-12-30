use crate::{
    formats,
    library::Library,
    metadata,
    model::{path_key, Root},
    scanner,
    secure_fs::{self, Directory, FileAccess},
    transfers,
};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

// Keep the directory owner alive alongside the physical path used by no-follow opens.
pub(crate) struct TestDirectory(pub(crate) PathBuf, tempfile::TempDir);

impl TestDirectory {
    pub(crate) fn new() -> Self {
        let dir = tempfile::Builder::new()
            .prefix("loadedllm-test-")
            .tempdir()
            .expect("create isolated test directory");
        Self(fs::canonicalize(dir.path()).unwrap(), dir)
    }
}

#[test]
fn concurrent_test_directories_are_unique_and_cleaned_independently() {
    use std::sync::{Arc, Barrier};
    let start = Arc::new(Barrier::new(8));
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let start = Arc::clone(&start);
            thread::spawn(move || {
                start.wait();
                (0..8).map(|_| TestDirectory::new()).collect::<Vec<_>>()
            })
        })
        .collect();
    let mut live = BTreeMap::new();
    for worker in workers {
        for dir in worker.join().unwrap() {
            assert_eq!(dir.0, fs::canonicalize(dir.1.path()).unwrap());
            fs::File::create_new(dir.0.join("marker")).unwrap();
            assert!(live.insert(dir.0.clone(), dir).is_none());
        }
    }
    assert_eq!(live.len(), 64);
    for (path, dir) in live {
        assert!(path.join("marker").is_file());
        drop(dir);
        assert!(!path.try_exists().unwrap());
    }
}

fn write_string(buffer: &mut Vec<u8>, value: &str) {
    buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buffer.extend_from_slice(value.as_bytes());
}

fn gguf(path: &Path, name: &str) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&3u64.to_le_bytes());
    for (key, value) in [("general.name", name), ("general.architecture", "llama")] {
        write_string(&mut bytes, key);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut bytes, value);
    }
    write_string(&mut bytes, "general.file_type");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&30u32.to_le_bytes());
    fs::write(path, bytes).unwrap();
}

#[test]
fn scans_nested_unicode_files_groups_shards_and_identifies_duplicates() {
    let temp = TestDirectory::new();
    let nested = temp.0.join("持久化 (models), v1");
    fs::create_dir(&nested).unwrap();
    gguf(
        &nested.join("Model.IQ4_XS-00001-of-00002.gguf"),
        "Test model",
    );
    gguf(
        &nested.join("Model.IQ4_XS-00002-of-00002.gguf"),
        "Test model",
    );
    gguf(&nested.join("Model.F16.gguf"), "Test model variant");
    let root = Root {
        path: path_key(&temp.0),
        ..Root::default()
    };
    let mut budget = scanner::INITIAL_INDEX_BUDGET;
    let result = scanner::scan_root(&root, &BTreeMap::new(), &mut budget);
    let files = result.records;
    assert!(result.issue.is_none(), "{:?}", result.issue);
    assert_eq!(files.len(), 3);
    assert!(files
        .iter()
        .all(|file| file.group == files[0].group
            && file.facts.architecture.as_deref() == Some("llama")));
    let mut indexed = files
        .into_iter()
        .map(|file| (file.path.clone(), file))
        .collect::<BTreeMap<_, _>>();
    scanner::detect_duplicates(&mut indexed);
    let shard: Vec<_> = indexed
        .values()
        .filter(|file| file.shard.is_some())
        .collect();
    assert_eq!(shard[0].shard, Some((1, 2)));
    assert_eq!(shard[0].variant, shard[1].variant);
    assert_eq!(shard[0].facts.quantization.as_deref(), Some("IQ4_XS"));
    assert!(shard[0].hash.is_some());
    assert_eq!(shard[0].hash, shard[1].hash);
    assert!(scanner::checked_file(shard[0], FileAccess::Read).is_ok());
    fs::write(&shard[0].path, b"changed").unwrap();
    assert!(scanner::checked_file(shard[0], FileAccess::Read).is_err());
}

#[test]
fn reads_safetensors_and_onnx_metadata_without_loading_tensors() {
    let temp = TestDirectory::new();
    let safetensors = temp.0.join("model.safetensors");
    let header = br#"{"__metadata__":{"modelspec.title":"Tiny fixture"},"W":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0u8; 32]);
    fs::write(&safetensors, bytes).unwrap();
    let (facts, _, _, issue) = formats::extract(
        fixture_file(&safetensors),
        "SafeTensors",
        &serde_json::Value::Null,
    );
    assert!(issue.is_none());
    assert_eq!(facts.elements, Some(8));
    assert_eq!(facts.name.as_deref(), Some("Tiny fixture"));
    assert_eq!(facts.parameters, None);

    let onnx = temp.0.join("tiny.onnx");
    fs::write(
        &onnx,
        b"\x08\x09\x12\x04Test\x3a\x00\x72\x0e\x0a\x07license\x12\x03mit",
    )
    .unwrap();
    let (facts, _, fields, issue) =
        formats::extract(fixture_file(&onnx), "ONNX", &serde_json::Value::Null);
    assert!(issue.is_none());
    assert_eq!(facts.license.as_deref(), Some("mit"));
    assert_eq!(fields["onnx.producer_name"], "Test");
    fs::write(&onnx, [0x08, 0x09, 0x3a, 0x7f, 0x00]).unwrap();
    assert!(
        formats::extract(fixture_file(&onnx), "ONNX", &serde_json::Value::Null)
            .3
            .is_some()
    );
}

fn wait_for(mut predicate: impl FnMut() -> bool) {
    let start = Instant::now();
    while !predicate() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "timed out waiting for local indexing"
        );
        thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn refreshes_additions_and_removals_and_reopens_offline() {
    let temp = TestDirectory::new();
    let data = temp.0.join("profile");
    let directory = temp.0.join("models");
    fs::create_dir(&directory).unwrap();
    let path = directory.join("fixture.gguf");
    gguf(&path, "Offline fixture");
    let library = Library::open(data.clone()).unwrap();
    library
        .edit(|cat| {
            cat.offline = true;
            Ok(())
        })
        .unwrap();
    assert_eq!(library.add_roots(vec![directory.clone()]).unwrap(), 1);
    wait_for(|| library.inner.lock().unwrap().catalog.files.len() == 1);
    let group = library
        .inner
        .lock()
        .unwrap()
        .catalog
        .files
        .values()
        .next()
        .unwrap()
        .group
        .clone();
    library
        .edit(|cat| {
            cat.profiles.entry(group.clone()).or_default().notes = "cached note".into();
            Ok(())
        })
        .unwrap();
    gguf(&directory.join("new.gguf"), "Second fixture");
    library.request_scan(true);
    wait_for(|| library.inner.lock().unwrap().catalog.files.len() == 2);
    fs::remove_file(path).unwrap();
    library.request_scan(true);
    wait_for(|| library.inner.lock().unwrap().catalog.files.len() == 1);
    wait_for(|| std::sync::Arc::strong_count(&library) == 1);
    drop(library);
    let reopened = Library::open(data).unwrap();
    let inner = reopened.inner.lock().unwrap();
    assert!(inner.catalog.offline);
    assert_eq!(inner.catalog.files.len(), 1);
    assert_eq!(inner.catalog.profiles[&group].notes, "cached note");
}

#[test]
fn rejects_unsafe_windows_download_paths() {
    for name in [
        "",
        ".",
        "..",
        "name.",
        "space ",
        "C:weights.gguf",
        "weights.gguf:stream",
        "folder/subdir",
        "folder\\subdir",
        "NUL.gguf",
        "con.txt",
        "AUX",
        "COM¹.safetensors",
        "Lpt9.onnx",
    ] {
        assert!(
            transfers::validate_segment(name).is_err(),
            "accepted {name:?}"
        );
    }
    for name in [
        "Réseau (测试), v1.onnx",
        "Qwen.Q4_K_M.gguf",
        "模型.safetensors",
    ] {
        assert!(transfers::validate_segment(name).is_ok());
    }
}

fn fixture_file(path: &Path) -> fs::File {
    secure_fs::open_user_file(path, FileAccess::Read).unwrap().1
}

#[test]
fn bounds_structured_json_and_preserves_normal_escaping() {
    let nested = format!("{}0{}", "[".repeat(65), "]".repeat(65));
    assert!(metadata::parse::<serde_json::Value>(nested.as_bytes(), 1024).is_err());
    let val: serde_json::Value = metadata::parse(br#"{"name":"shape [ } \""}"#, 1024).unwrap();
    assert!(val["name"].as_str().unwrap().contains('['));
    assert!(metadata::encode(&val, 4).is_err());
}

#[test]
#[cfg(target_os = "linux")]
fn linux_case_distinct_roots_survive_rescan_and_reopen() {
    let temp = TestDirectory::new();
    let data = temp.0.join("data");
    let roots = [temp.0.join("Models"), temp.0.join("models")];
    for root in &roots {
        fs::create_dir(root).unwrap();
        gguf(&root.join("model.gguf"), "model");
    }
    let lib = Library::open(data.clone()).unwrap();
    assert_eq!(lib.add_roots(roots.to_vec()).unwrap(), 2);
    wait_for(|| std::sync::Arc::strong_count(&lib) == 1);
    lib.scan_now().unwrap();
    drop(lib);
    let reopened = Library::open(data).unwrap();
    let inner = reopened.inner.lock().unwrap();
    for root in &roots {
        assert!(inner.catalog.files.contains_key(&path_key(&root.join("model.gguf"))));
    }
}

#[test]
#[cfg(target_os = "linux")]
fn linux_rejects_special_files_and_swapped_staging_entries() {
    use std::os::unix::{fs::symlink, net::UnixListener};
    let temp = TestDirectory::new();
    let dir = Directory::open(&temp.0).unwrap();
    let _socket = UnixListener::bind(temp.0.join("socket")).unwrap();
    assert!(dir.file(OsStr::new("socket"), FileAccess::Read).is_err());
    symlink(&temp.0, temp.0.join("alias")).unwrap();
    assert!(Directory::open(&temp.0.join("alias")).is_err());
    let stage = OsStr::new("stage");
    let handle = dir.file(stage, FileAccess::CreateStage).unwrap();
    fs::rename(temp.0.join(stage), temp.0.join("moved")).unwrap();
    let other = temp.0.join("other");
    fs::write(&other, b"preserve").unwrap();
    symlink(&other, temp.0.join(stage)).unwrap();
    assert!(dir.file(stage, FileAccess::ResumeStage).is_err());
    assert!(dir.delete_file(&handle, stage).is_err());
    assert!(dir.publish_file(&handle, stage, OsStr::new("final")).is_err());
    assert_eq!(fs::read(other).unwrap(), b"preserve");
    assert!(!temp.0.join("final").exists());
}

#[test]
fn exclusive_staging_refuses_hardlinks_and_existing_destinations() {
    let temp = TestDirectory::new();
    let dir = Directory::open(&temp.0).unwrap();
    let existing = temp.0.join("existing.gguf");
    fs::write(&existing, b"existing model").unwrap();
    fs::hard_link(&existing, temp.0.join("alias.partial")).unwrap();
    assert!(dir
        .file(OsStr::new("alias.partial"), FileAccess::ResumeStage)
        .is_err());
    assert!(dir
        .file(OsStr::new("existing.gguf"), FileAccess::CreateStage)
        .is_err());
    let stage = dir
        .file(OsStr::new("our.partial"), FileAccess::CreateStage)
        .unwrap();
    assert!(dir
        .publish_file(&stage, OsStr::new("our.partial"), OsStr::new("existing.gguf"))
        .is_err());
    dir.publish_file(&stage, OsStr::new("our.partial"), OsStr::new("completed.gguf"))
        .unwrap();
    drop(stage);
    assert_eq!(fs::read(existing).unwrap(), b"existing model");
    assert!(temp.0.join("completed.gguf").is_file());
}

#[test]
fn legacy_catalog_does_not_opt_into_automatic_lookups() {
    let legacy: crate::model::Catalog = metadata::parse(br#"{"offline":false}"#, 1024).unwrap();
    assert!(!legacy.auto_lookup);
}

#[test]
fn archive_location_tracks_first_library_and_skips_internal_files() {
    let temp = TestDirectory::new();
    let data = temp.0.join("profile");
    let models = temp.0.join("models");
    let store = models.join("LoadedLLM Archives");
    fs::create_dir_all(store.join("recipes")).unwrap();
    gguf(&store.join("recipes/imatrix.gguf"), "Hidden recipe");
    gguf(&models.join("fixture-BF16.gguf"), "Weights");
    let library = Library::open(data.clone()).unwrap();
    assert!(crate::archive::overview(&library).unwrap().store_path.is_empty());
    assert!(!data.join("archive-store").exists());
    library.add_roots(vec![models]).unwrap();
    assert_eq!(library.archive_store_dir(),PathBuf::from(crate::model::display_path(&path_key(&store))));
    wait_for(|| std::sync::Arc::strong_count(&library)==1);
    assert_eq!(library.inner.lock().unwrap().catalog.files.len(),1);
    let selected=library.archive_store_dir();
    drop(library);
    let library=Library::open(data).unwrap();
    assert_eq!(library.archive_store_dir(),selected);
}

#[test]
fn archive_location_preserves_existing_stores() {
    let temp=TestDirectory::new();
    let data=temp.0.join("profile");
    let legacy=data.join("archive-store");
    fs::create_dir_all(legacy.join("manifests")).unwrap();
    fs::write(legacy.join("manifests/example.json"),b"{}").unwrap();
    let lib=Library::open(data.clone()).unwrap();
    assert_eq!(lib.archive_store_dir(),PathBuf::from(crate::model::display_path(&path_key(&legacy))));
    lib.edit(|cat| {cat.archive_store=Some(r"D:\Chosen".into());Ok(())}).unwrap();
    drop(lib);
    assert_eq!(Library::open(data).unwrap().archive_store_dir(),PathBuf::from(r"D:\Chosen"));
}

#[test]
fn partial_scan_skips_do_not_break_deletion_downloads_or_external_removals() {
    let temp = TestDirectory::new();
    let data = temp.0.join("profile");
    let models = temp.0.join("models");
    let outside = temp.0.join("outside");
    fs::create_dir_all(&models).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let model_a = models.join("Alpha-Q4_K_M.gguf");
    let model_b = models.join("Beta-Q4_K_M.gguf");
    let model_c = models.join("Gamma-Q4_K_M.gguf");
    let outside_model = outside.join("Outside-Q4_K_M.gguf");
    gguf(&model_a, "Alpha");
    gguf(&model_b, "Beta");
    gguf(&model_c, "Gamma");
    gguf(&outside_model, "Outside");

    let library = Library::open(data).unwrap();
    library.add_roots(vec![models.clone()]).unwrap();
    wait_for(|| std::sync::Arc::strong_count(&library) == 1);
    library.scan_now().unwrap();
    assert_eq!(library.inner.lock().unwrap().catalog.files.len(), 3);
    let root_path = library.inner.lock().unwrap().catalog.roots[0].path.clone();

    // Create a Windows directory junction inside the watched root pointing outside (no admin needed)
    #[cfg(windows)]
    {
        let junction = models.join("linked-outside");
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &junction.to_string_lossy(),
                &outside.to_string_lossy(),
            ])
            .output();
        if let Ok(out) = status {
            if out.status.success() {
                assert!(junction.exists());
            }
        }
    }
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&outside, models.join("linked-outside"));
        let _ = std::os::unix::fs::symlink(&outside_model, models.join("linked-model.gguf"));
    }

    // Lock Beta exclusively AND externally delete Gamma simultaneously!
    #[cfg(windows)]
    let locked_handle = {
        use std::os::windows::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&model_b)
            .unwrap()
    };
    #[cfg(unix)]
    let _unlock_guard = {
        use std::os::unix::fs::PermissionsExt;
        let orig = fs::metadata(&model_b).unwrap().permissions();
        fs::set_permissions(&model_b, fs::Permissions::from_mode(0o000)).unwrap();
        orig
    };

    fs::remove_file(&model_c).unwrap();
    library.scan_now().unwrap();

    {
        let inner = library.inner.lock().unwrap();
        let root = &inner.catalog.roots[0];
        // Partial skip MUST NOT set fatal `root.issue`!
        assert!(root.issue.is_none(), "Unexpected root.issue: {:?}", root.issue);
        assert!(root.skipped >= 1, "Expected skipped >= 1 for locked file");
        // Outside junction target MUST NEVER be indexed!
        assert!(
            !inner
                .catalog
                .files
                .values()
                .any(|r| r.filename == "Outside-Q4_K_M.gguf"),
            "Symlink/junction outside watched root was traversed!"
        );
        // Externally deleted Gamma MUST disappear immediately!
        assert!(
            !inner
                .catalog
                .files
                .values()
                .any(|r| r.filename == "Gamma-Q4_K_M.gguf"),
            "Externally deleted model remained as a ghost!"
        );
        // Temporarily locked Beta MUST be preserved (not forgotten)!
        assert!(
            inner
                .catalog
                .files
                .values()
                .any(|r| r.filename == "Beta-Q4_K_M.gguf"),
            "Temporarily locked model was incorrectly forgotten!"
        );
        // Healthy Alpha remains indexed!
        assert!(inner
            .catalog
            .files
            .values()
            .any(|r| r.filename == "Alpha-Q4_K_M.gguf"));
    }

    // Model deletion of Alpha MUST succeed even while Beta is locked!
    {
        let alpha_rec = library
            .inner
            .lock()
            .unwrap()
            .catalog
            .files
            .values()
            .find(|r| r.filename == "Alpha-Q4_K_M.gguf")
            .unwrap()
            .clone();
        library
            .edit(|cat| {
                let planned = crate::model_delete::plan(
                    cat,
                    &alpha_rec.group,
                    std::slice::from_ref(&alpha_rec.path),
                )?;
                let partial = crate::model_delete::remove(cat, &alpha_rec.group, &planned)?;
                assert!(partial.is_none());
                Ok(())
            })
            .unwrap();
        assert!(!model_a.exists());
    }

    // Download initiation (`transfers::enqueue`) into the root MUST succeed despite partial skip!
    {
        let rev = "b".repeat(40);
        library
            .edit(|cat| {
                cat.offline = true; // enqueue checks offline, temporarily false below
                cat.cards.insert(
                    "Owner/TestModel".into(),
                    crate::model::Card {
                        id: "Owner/TestModel".into(),
                        revision: rev.clone(),
                        related: vec![crate::model::RemoteFile {
                            name: "Test-Q4_K_M.gguf".into(),
                            size: Some(1024),
                            hash: Some("c".repeat(64)),
                            git_blob: None,
                        }],
                        ..Default::default()
                    },
                );
                cat.offline = false;
                Ok(())
            })
            .unwrap();
        // Verify root eligibility check directly (without spawning a live HF download)
        let eligible = library
            .inner
            .lock()
            .unwrap()
            .catalog
            .roots
            .iter()
            .any(|r| r.path == root_path && r.issue.is_none() && r.identity.is_some());
        assert!(eligible, "Healthy root with skipped entry must remain eligible for downloads");
    }

    // Unlock Beta -> next scan clears skipped count and picks up changes cleanly!
    #[cfg(windows)]
    drop(locked_handle);
    #[cfg(unix)]
    fs::set_permissions(&model_b, _unlock_guard).unwrap();

    library.scan_now().unwrap();
    {
        let inner = library.inner.lock().unwrap();
        let root = &inner.catalog.roots[0];
        assert!(root.issue.is_none());
        assert_eq!(root.skipped, 0);
        assert!(inner
            .catalog
            .files
            .values()
            .any(|r| r.filename == "Beta-Q4_K_M.gguf"));
    }

    // Outside model remains untouched!
    assert!(outside_model.is_file());
}

#[test]
fn disconnected_root_and_identity_change_preserve_records_and_block_mutations() {
    let temp = TestDirectory::new();
    let data = temp.0.join("profile");
    let models = temp.0.join("models");
    let moved_aside = temp.0.join("models-offline");
    fs::create_dir_all(&models).unwrap();
    gguf(&models.join("Saved-Q4_K_M.gguf"), "Saved");

    let library = Library::open(data).unwrap();
    library.add_roots(vec![models.clone()]).unwrap();
    wait_for(|| std::sync::Arc::strong_count(&library) == 1);
    library.scan_now().unwrap();
    assert_eq!(library.inner.lock().unwrap().catalog.files.len(), 1);
    let saved_rec = library
        .inner
        .lock()
        .unwrap()
        .catalog
        .files
        .values()
        .next()
        .unwrap()
        .clone();

    // 1. Simulate disconnected drive / unavailable root by moving root folder away
    fs::rename(&models, &moved_aside).unwrap();
    library.scan_now().unwrap();
    {
        let inner = library.inner.lock().unwrap();
        assert!(
            inner.catalog.roots[0].issue.is_some(),
            "Disconnected root must set fatal root.issue"
        );
        // Existing library records MUST be preserved (no mass wipe on unplugged drive!)
        assert_eq!(inner.catalog.files.len(), 1);
        // Deletion MUST be refused while root is unavailable
        assert!(crate::model_delete::plan(
            &inner.catalog,
            &saved_rec.group,
            std::slice::from_ref(&saved_rec.path)
        )
        .is_err());
    }

    // 2. Simulate root identity change (brand-new folder created at same path)
    fs::create_dir_all(&models).unwrap();
    library.scan_now().unwrap();
    {
        let inner = library.inner.lock().unwrap();
        let issue = inner.catalog.roots[0].issue.as_deref().unwrap_or("");
        assert!(
            issue.contains("identity changed"),
            "Expected root identity change issue, got: {issue:?}"
        );
        assert_eq!(inner.catalog.files.len(), 1);
        assert!(crate::model_delete::plan(
            &inner.catalog,
            &saved_rec.group,
            std::slice::from_ref(&saved_rec.path)
        )
        .is_err());
    }

    // 3. Reconnect original root (same directory identity) -> recovers cleanly!
    fs::remove_dir(&models).unwrap();
    fs::rename(&moved_aside, &models).unwrap();
    library.scan_now().unwrap();
    {
        let inner = library.inner.lock().unwrap();
        assert!(
            inner.catalog.roots[0].issue.is_none(),
            "Reconnected root must clear issue: {:?}",
            inner.catalog.roots[0].issue
        );
        assert_eq!(inner.catalog.files.len(), 1);
    }
}

#[test]
fn library_lock_handles_temporary_and_persistent_contention_and_second_instance() {
    use std::time::{Duration, Instant};

    let temp = TestDirectory::new();
    let data = temp.0.join("profile");

    // 1. Temporary lock contention (released after 200ms) succeeds within bounded retry
    {
        let first = Library::open(data.clone()).unwrap();
        first
            .edit(|cat| {
                cat.offline = true;
                Ok(())
            })
            .unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(first);
        });
        let started = Instant::now();
        let second = Library::open_with_lock_timeout(data.clone(), Duration::from_secs(3)).unwrap();
        releaser.join().unwrap();
        assert!(
            started.elapsed() >= Duration::from_millis(150),
            "Should have waited for lock release"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "Lock acquisition took too long: {:?}",
            started.elapsed()
        );
        assert!(second.inner.lock().unwrap().catalog.offline);
    }

    // 2. Persistent lock contention & second-instance launches fail cleanly with clear message
    {
        let first = Library::open(data.clone()).unwrap();
        let started = Instant::now();
        let err = Library::open_with_lock_timeout(data.clone(), Duration::from_millis(250))
            .err()
            .expect("Second instance MUST NOT acquire lock while first instance is running");
        let elapsed = started.elapsed();
        assert!(
            err.contains("already running"),
            "Expected user-facing already-running error, got: {err:?}"
        );
        assert!(
            elapsed >= Duration::from_millis(200) && elapsed < Duration::from_secs(2),
            "Retry should be bounded near timeout, elapsed={elapsed:?}"
        );

        // Multiple concurrent second-instance launches all fail cleanly while first keeps editing
        let mut handles = Vec::new();
        for _ in 0..4 {
            let d = data.clone();
            handles.push(std::thread::spawn(move || {
                Library::open_with_lock_timeout(d, Duration::from_millis(150)).is_err()
            }));
        }
        first
            .edit(|cat| {
                cat.collections.push("PrimaryOwner".into());
                Ok(())
            })
            .unwrap();
        for h in handles {
            assert!(h.join().unwrap(), "Concurrent second instance must be blocked");
        }
        drop(first);

        // Reopening after clean shutdown immediately succeeds with 0 contention
        let t0 = Instant::now();
        let reopened = Library::open(data.clone()).unwrap();
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "Normal startup must stay fast: {:?}",
            t0.elapsed()
        );
        assert!(reopened
            .inner
            .lock()
            .unwrap()
            .catalog
            .collections
            .contains(&"PrimaryOwner".to_owned()));
    }
}

#[test]
fn rapid_25_consecutive_overlapping_restart_cycles_succeed() {
    use std::time::Duration;

    let temp = TestDirectory::new();
    let data = temp.0.join("profile-restarts");
    let mut current = Library::open(data.clone()).unwrap();

    for cycle in 1..=25u32 {
        let marker = format!("cycle-{cycle}");
        current
            .edit(|cat| {
                cat.collections = vec![marker.clone()];
                Ok(())
            })
            .unwrap();

        // Simulate Windows update restart overlap: spawn replacement BEFORE old instance drops lock!
        let next_data = data.clone();
        let next_handle = std::thread::spawn(move || {
            Library::open_with_lock_timeout(next_data, Duration::from_secs(3))
        });

        // Hold lock briefly (overlapping with replacement startup) then release
        std::thread::sleep(Duration::from_millis(15));
        drop(current);

        current = next_handle
            .join()
            .unwrap()
            .unwrap_or_else(|e| panic!("Restart cycle {cycle} failed: {e}"));
        assert_eq!(
            current.inner.lock().unwrap().catalog.collections,
            vec![marker]
        );
    }
}

#[test]
#[ignore = "helper subprocess invoked by unexpected_previous_process_termination_releases_lock_cleanly"]
fn hold_lock_child_helper() {
    let Ok(dir) = std::env::var("LOADEDLLM_TEST_LOCK_DIR") else {
        return;
    };
    let _lib = Library::open(PathBuf::from(dir)).unwrap();
    println!("LOCKED_READY");
    // Stay alive until parent kills us abruptly
    std::thread::sleep(std::time::Duration::from_secs(30));
}

#[test]
fn unexpected_previous_process_termination_and_wait_pid_handoff() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    // 1. Verify CLI --wait-pid argument parsing
    assert_eq!(
        crate::parse_wait_pid_from(
            ["--foo", "--wait-pid", "4242"]
                .into_iter()
                .map(str::to_owned)
        ),
        Some(4242)
    );
    assert_eq!(
        crate::parse_wait_pid_from(["--wait-pid=9876"].into_iter().map(str::to_owned)),
        Some(9876)
    );
    assert_eq!(
        crate::parse_wait_pid_from(["--wait-pid", "not-a-pid"].into_iter().map(str::to_owned)),
        None
    );

    // 2. Spawn a REAL child OS process holding `library.lock`, then terminate it abruptly!
    let temp = TestDirectory::new();
    let data = temp.0.join("profile-crash");
    let exe = std::env::current_exe().unwrap();
    let mut child = Command::new(exe)
        .args([
            "--exact",
            "verification::hold_lock_child_helper",
            "--ignored",
            "--nocapture",
        ])
        .env("LOADEDLLM_TEST_LOCK_DIR", &data)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut ready = false;
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if line.contains("LOCKED_READY") {
            ready = true;
            break;
        }
        line.clear();
    }
    assert!(ready, "Child helper did not acquire library.lock");

    // While child holds lock, a second instance MUST be rejected!
    assert!(Library::open_with_lock_timeout(data.clone(), Duration::from_millis(150)).is_err());

    // Simulate unexpected abrupt termination (TerminateProcess / SIGKILL) while waiting on PID!
    let child_pid = child.id();
    let waiter = std::thread::spawn(move || {
        let t0 = Instant::now();
        crate::wait_for_pid_exit(child_pid, Duration::from_secs(5));
        t0.elapsed()
    });
    std::thread::sleep(Duration::from_millis(60));
    child.kill().unwrap();
    let _ = child.wait();
    let waited = waiter.join().unwrap();
    assert!(
        waited < Duration::from_secs(2),
        "wait_for_pid_exit did not wake promptly after child termination: {waited:?}"
    );

    // Immediately reopening the library after abrupt previous-process termination MUST succeed!
    let reopened = Library::open(data).unwrap();
    assert!(reopened.inner.lock().unwrap().catalog.roots.is_empty());
}

#[test]
fn idle_archive_cache_zero_reparses_invalidation_external_changes_and_no_wasted_hashing() {
    let temp = TestDirectory::new();
    let data = temp.0.join("profile");
    let models = temp.0.join("models");
    let store_dir = temp.0.join("archive-store");
    fs::create_dir_all(&models).unwrap();

    // Two identical GGUF files in the library: scanning MUST NOT waste I/O computing record.hash!
    let m1 = models.join("DupA-Q4_K_M.gguf");
    let m2 = models.join("DupB-Q4_K_M.gguf");
    gguf(&m1, "Dup Model");
    fs::copy(&m1, &m2).unwrap();

    let library = Library::open(data).unwrap();
    library
        .edit(|cat| {
            cat.archive_store = Some(path_key(&store_dir));
            Ok(())
        })
        .unwrap();
    library.add_roots(vec![models.clone()]).unwrap();
    wait_for(|| std::sync::Arc::strong_count(&library) == 1);
    library.scan_now().unwrap();
    {
        let inner = library.inner.lock().unwrap();
        assert_eq!(inner.catalog.files.len(), 2);
        assert!(
            inner.catalog.files.values().all(|r| r.hash.is_none()),
            "Background scan must not perform wasted full-file duplicate SHA-256 hashing"
        );
    }

    // Seed 1 archived model in the store
    let store = llma::store::PackStore::open(&store_dir).unwrap();
    let in1 = llma::store::collect_input_from_path(&m1, Some("idle-1"), Some("Idle 1")).unwrap();
    store
        .archive_model(&in1, llma::format::CompressionMode::Fast, None, |_| {})
        .unwrap();

    // Initial load parses once
    let first = crate::archive::overview_cached(&library, None, false)
        .unwrap()
        .expect("Initial overview must return Some");
    assert_eq!(first.summary.model_count, 1);
    assert_eq!(library.archive.lock().unwrap().summary_parses, 1);

    // 25 consecutive idle polls with same revision MUST return None with 0 additional parses!
    for _ in 0..25 {
        let idle = crate::archive::overview_cached(&library, Some(first.revision), false).unwrap();
        assert!(idle.is_none(), "Idle poll should return None when unchanged");
    }
    assert_eq!(library.archive.lock().unwrap().summary_parses, 1);

    // Forced fingerprint check (e.g. tab switch / window focus) when unchanged STILL parses 0 times!
    let forced_unchanged =
        crate::archive::overview_cached(&library, Some(first.revision), true).unwrap();
    assert!(forced_unchanged.is_none());
    assert_eq!(library.archive.lock().unwrap().summary_parses, 1);

    // External change (new model archived directly via llma CLI) MUST be detected on fingerprint check!
    let m3 = models.join("External-Q4_K_M.gguf");
    gguf(&m3, "External Model");
    let in3 = llma::store::collect_input_from_path(&m3, Some("idle-2"), Some("Idle 2")).unwrap();
    store
        .archive_model(&in3, llma::format::CompressionMode::Fast, None, |_| {})
        .unwrap();

    let after_ext = crate::archive::overview_cached(&library, Some(first.revision), true)
        .unwrap()
        .expect("External change must trigger refresh");
    assert_eq!(after_ext.summary.model_count, 2);
    assert_eq!(library.archive.lock().unwrap().summary_parses, 2);

    // Explicit invalidation triggers fresh parse
    crate::archive::invalidate_cache(&library);
    let after_inv = crate::archive::overview_cached(&library, Some(after_ext.revision), false)
        .unwrap()
        .expect("Invalidated cache must refresh");
    assert_eq!(after_inv.summary.model_count, 2);
    assert_eq!(library.archive.lock().unwrap().summary_parses, 3);
}

#[test]
fn disk_space_preflight_checks_and_quant_temp_recovery_ownership() {
    // 1. Disk-space preflight error formatting & threshold checks
    let err = crate::archive::check_disk_space_values(
        10 * 1024 * 1024 * 1024,
        45 * 1024 * 1024 * 1024,
        "D:",
        "restore this archived model",
    )
    .unwrap_err();
    assert!(err.contains("D:"));
    assert!(err.contains("45.00 GB"));
    assert!(err.contains("10.00 GB"));
    assert!(err.contains("35.00 GB"));
    assert!(crate::archive::check_disk_space_values(
        50 * 1024 * 1024 * 1024,
        45 * 1024 * 1024 * 1024,
        "D:",
        "restore this archived model",
    )
    .is_ok());

    // Real drive check on temp dir: tiny requirement passes, absurd 100 PiB requirement fails!
    let temp = TestDirectory::new();
    assert!(crate::archive::check_disk_space(&temp.0, 1024, "test op").is_ok());
    assert!(crate::archive::check_disk_space(&temp.0, u64::MAX / 2, "test op").is_err());

    // 2. Quant temp ownership recovery:
    //    - Abandoned temp dir & staged file owned by a dead PID -> cleaned!
    //    - Active temp dir owned by current PID -> protected!
    //    - Unregistered dir matching `.llma-quant-tmp-*` -> NEVER touched!
    let data_dir = temp.0.join("profile");
    let models_dir = temp.0.join("models");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();

    let abandoned_dir = models_dir.join(".llma-quant-tmp-abandoned");
    let abandoned_file = models_dir.join(".model-dead.llma-quant.tmp");
    let active_dir = models_dir.join(".llma-quant-tmp-active");
    let unregistered_dir = models_dir.join(".llma-quant-tmp-unregistered");
    fs::create_dir_all(&abandoned_dir).unwrap();
    fs::write(abandoned_dir.join("restored.gguf"), b"big temp").unwrap();
    fs::write(&abandoned_file, b"partial quant").unwrap();
    fs::create_dir_all(&active_dir).unwrap();
    fs::write(active_dir.join("in-use.gguf"), b"active").unwrap();
    fs::create_dir_all(&unregistered_dir).unwrap();
    fs::write(unregistered_dir.join("user.txt"), b"keep").unwrap();

    // Use a guaranteed-dead PID (u32::MAX - 100 is never a valid live PID on Windows/Unix)
    let dead_pid = 0xFFFF_FF00u32;
    crate::quantize::register_temp_path(&data_dir, "restore_dir", &abandoned_dir, dead_pid)
        .unwrap();
    crate::quantize::register_temp_path(&data_dir, "staged_file", &abandoned_file, dead_pid)
        .unwrap();
    let active_id = crate::quantize::register_temp_path(
        &data_dir,
        "restore_dir",
        &active_dir,
        std::process::id(),
    )
    .unwrap();

    let cleaned = crate::quantize::cleanup_abandoned_temps(&data_dir);
    assert_eq!(cleaned, 2);
    assert!(!abandoned_dir.exists(), "Abandoned temp dir must be cleaned");
    assert!(!abandoned_file.exists(), "Abandoned staged file must be cleaned");
    assert!(active_dir.is_dir(), "Active temp dir owned by live PID must be protected");
    assert!(
        unregistered_dir.is_dir(),
        "Unregistered directory must NEVER be deleted by pattern alone"
    );

    crate::quantize::unregister_temp_entry(&data_dir, &active_id);
}
