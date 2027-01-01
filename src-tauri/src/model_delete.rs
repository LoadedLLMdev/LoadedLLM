use crate::{
    model::{display_path, Catalog, Record},
    scanner, secure_fs,
};
use std::{collections::BTreeSet, path::Path};

// Do not carry a companion selection across a change of possible owners.
pub fn membership(cat: &Catalog) -> Vec<(String, String, Option<String>)> {
    cat.files
        .values()
        .map(|r| {
            let repo = cat
                .profiles
                .get(&r.group)
                .and_then(|p| p.repo.as_ref())
                .or_else(|| cat.automatic.get(&r.group));
            (r.path.clone(), r.group.clone(), repo.cloned())
        })
        .collect()
}

pub(crate) fn is_component(record: &Record) -> bool {
    let name = record.filename.to_ascii_lowercase();
    let folder = Path::new(&record.path)
        .parent()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('_', "-");
    matches!(
        folder.as_str(),
        "audio-tokenizer"
            | "audio-encoder"
            | "vision-tower"
            | "vision-encoder"
            | "projector"
            | "dspark"
            | "dflash"
            | "mtp"
    ) || matches!(
        name.split(['-', '_', '.']).next(),
        Some("mmproj" | "mtp" | "dspark" | "dflash" | "imatrix")
    ) || name.ends_with("-imatrix.gguf")
        || name.ends_with("_imatrix.gguf")
        || name.ends_with(".imatrix.gguf")
        || record
            .facts
            .architecture
            .as_deref()
            .is_some_and(|a| a.eq_ignore_ascii_case("dflash"))
}

pub(crate) fn companion_needed_by_weight(companion: &Record, weight: &Record) -> bool {
    if weight.root != companion.root {
        return false;
    }
    let Some(parent) = Path::new(&companion.path).parent() else {
        return false;
    };
    let weight_path = Path::new(&weight.path);
    if weight_path.parent() == Some(parent) || weight_path.parent() == parent.parent() {
        return true;
    }
    let hub = Path::new(&companion.root).join("Hugging Face");
    let Ok(rel) = parent.strip_prefix(&hub) else {
        return false;
    };
    let mut parts = rel.components();
    if let (Some(owner), Some(repo)) = (parts.next(), parts.next()) {
        return weight_path.starts_with(hub.join(owner).join(repo));
    }
    false
}

// Never infer deletion targets by walking a directory. Only accept an explicit
// list of indexed files from one model and its local companion files.
pub fn plan(cat: &Catalog, group: &str, paths: &[String]) -> Result<Vec<Record>, String> {
    let unique = paths.iter().collect::<BTreeSet<_>>();
    if paths.is_empty() || paths.len() != unique.len() || group.is_empty() {
        return Err("Invalid model file selection.".into());
    }
    let weights: Vec<_> = cat.files.values().filter(|f| f.group == group).collect();
    if weights.is_empty() || weights.iter().any(|f| !unique.contains(&f.path)) {
        return Err("The model file list changed. Review it again.".into());
    }
    let mut selected = paths
        .iter()
        .map(|path| {
            let record = cat
                .files
                .get(path)
                .ok_or("A selected file is no longer indexed.")?;
            if record.path != *path
                || record.root_id.is_none()
                || !cat.roots.iter().any(|r| {
                    r.path == record.root && r.identity == record.root_id && r.issue.is_none()
                })
            {
                return Err("Check the library folder and scan again.".into());
            }
            if record.group != group {
                let nearby = weights.iter().any(|w| companion_needed_by_weight(record, w));
                if !nearby || !is_component(record) {
                    return Err("Unrelated file in selection.".into());
                }
            }
            Ok(record.clone())
        })
        .collect::<Result<Vec<_>, String>>()?;
    // Apply the same protection even when the client supplied a stale selection.
    selected.retain(|record| {
        !is_component(record) || !cat.files.values().any(|other| {
            !unique.contains(&other.path)
                && !is_component(other)
                && companion_needed_by_weight(record, other)
        })
    });
    if selected.is_empty() {
        return Err("These companions are still used by other local models.".into());
    }
    Ok(selected)
}

pub fn prompt(files: &[Record]) -> String {
    let size = files.iter().map(|r| r.size as u128).sum::<u128>();
    let amount = if size < 1024 * 1024 {
        format!("{size} bytes")
    } else if size < 1024 * 1024 * 1024 {
        format!("{:.2} MB", size as f64 / 1048576.0)
    } else {
        format!("{:.2} GB", size as f64 / 1073741824.0)
    };
    let list = files
        .iter()
        .take(6)
        .map(|r| display_path(&r.path))
        .collect::<Vec<_>>()
        .join("\n");
    let rest = if files.len() > 6 {
        format!("\n… and {} more listed files", files.len() - 6)
    } else {
        String::new()
    };
    let count = files.len();
    let unit = if count == 1 { "file" } else { "files" };
    format!("Permanently delete {count} local model {unit} ({amount})?\n\n{list}{rest}\n\nThis bypasses the Recycle Bin and cannot be undone.")
}

pub fn remove(cat: &mut Catalog, group: &str, files: &[Record]) -> Result<Option<String>, String> {
    let paths = files.iter().map(|f| f.path.clone()).collect::<Vec<_>>();
    if plan(cat, group, &paths)? != files {
        return Err("The files changed during confirmation. Please review them again.".into());
    }
    // Acquire every exclusive handle and verify every identity before the first deletion.
    let mut handles = Vec::with_capacity(files.len());
    for record in files {
        let pair = scanner::checked_file(record, secure_fs::FileAccess::Delete)
            .and_then(|pair| {
                secure_fs::require_single_link(&pair.1)?;
                Ok(pair)
            })
            .map_err(|e| format!("No files deleted. {}: {e}", record.filename))?;
        handles.push(pair);
    }
    for (index, (record, (directory, file))) in files.iter().zip(handles).enumerate() {
        let verified_name = Path::new(&record.path)
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new(&record.filename));
        if let Err(e) = directory.delete_file(&file, verified_name) {
            // Commit the successful prefix even on a partial filesystem failure.
            return Ok(Some(format!(
                "Deleted {index} of {} files. Could not delete {}: {e}",
                files.len(),
                record.filename
            )));
        }
        drop(file);
        cat.files.remove(&record.path);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{path_key, Root},
        verification::TestDirectory,
    };
    use std::{collections::BTreeMap, fs};

    #[test]
    fn model_delete_checks_every_file_and_keeps_neighbors() {
        let dir = TestDirectory::new();
        for name in ["墨-Q4.gguf", "mmproj-F16.gguf", "Other.gguf", "notes.txt"] {
            fs::write(dir.0.join(name), b"test data").unwrap();
        }
        let mut root = Root {
            path: path_key(&dir.0),
            ..Root::default()
        };
        let mut budget = scanner::INITIAL_INDEX_BUDGET;
        let scan = scanner::scan_root(&root, &BTreeMap::new(), &mut budget);
        assert_eq!(scan.records.len(), 3);
        root.identity = scan.records[0].root_id;
        let mut cat = Catalog {
            roots: vec![root],
            ..Catalog::default()
        };
        for mut r in scan.records {
            r.group = r.filename.clone();
            cat.files.insert(r.path.clone(), r);
        }
        let main = path_key(&dir.0.join("墨-Q4.gguf"));
        let side = path_key(&dir.0.join("mmproj-F16.gguf"));
        let other = path_key(&dir.0.join("Other.gguf"));
        let group = "墨-Q4.gguf";
        assert!(plan(&cat, group, &[main.clone(), other.clone()]).is_err());
        assert!(plan(&cat, group, &[main.clone(), main.clone()]).is_err());
        let protected = plan(&cat, group, &[main.clone(), side.clone()]).unwrap();
        assert_eq!(protected, vec![cat.files[&main].clone()]);
        // Keep the neighboring file indexed in a separate folder for the exclusive-handle checks.
        let mut neighbor = cat.files.remove(&other).unwrap();
        let nested = dir.0.join("unrelated");
        fs::create_dir(&nested).unwrap();
        fs::rename(&other, nested.join("Other.gguf")).unwrap();
        let other = path_key(&nested.join("Other.gguf"));
        neighbor.path = other.clone();
        cat.files.insert(other.clone(), neighbor);
        let files = plan(&cat, group, &[main.clone(), side.clone()]).unwrap();
        assert_eq!(files.len(), 2);
        let mut changed = cat.clone();
        changed.files.get_mut(&side).unwrap().write_stamp += 1;
        assert!(remove(&mut changed, group, &files).is_err());
        #[cfg(windows)]
        let lock = fs::File::open(&side).unwrap();
        #[cfg(unix)]
        let lock = scanner::checked_file(&cat.files[&side], secure_fs::FileAccess::Read).unwrap();
        assert!(remove(&mut cat, group, &files).is_err());
        assert!(Path::new(&main).exists());
        drop(lock);
        assert_eq!(remove(&mut cat, group, &files).unwrap(), None);
        assert!(!Path::new(&main).exists() && !Path::new(&side).exists());
        assert!(Path::new(&other).exists() && dir.0.join("notes.txt").exists());
        assert_eq!(cat.files.len(), 1);
    }
}
