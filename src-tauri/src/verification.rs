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
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(crate) struct TestDirectory(pub(crate) PathBuf);

impl TestDirectory {
    pub(crate) fn new() -> Self {
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("loadedllm-test-{}-{time}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(fs::canonicalize(dir).unwrap())
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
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

