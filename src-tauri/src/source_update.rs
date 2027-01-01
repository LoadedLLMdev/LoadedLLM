//! Public updates compile the signed source release in a fresh directory.
//! The private binary channel never enters this module.
use std::{
    env, fs,
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use tauri::ipc::Channel;

type Result<T> = std::result::Result<T, String>;
const MAX_UNPACKED: u64 = 128 * 1024 * 1024;

fn unpack(bytes: &[u8], dir: &Path, version: &str) -> Result<()> {
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|_| "Invalid source ZIP.")?;
    if archive.len() > 4096 {
        return Err("Too many source files.".into());
    }
    let mut remaining = MAX_UNPACKED;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|_| "Unreadable source entry.")?;
        let raw = entry.name().map_err(|_| "Invalid ZIP name.")?;
        let name = raw.trim_end_matches('/');
        if entry.is_symlink()
            || entry.enclosed_name().is_none()
            || name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"./_-".contains(&b))
            || name.split('/').any(|part| {
                part.is_empty()
                    || part.starts_with('.')
                    || part.ends_with('.')
                    || crate::secure_fs::validate_segment(std::ffi::OsStr::new(part)).is_err()
            })
        {
            return Err("Invalid source path.".into());
        }
        if entry.is_dir() {
            continue;
        }
        let path = dir.join(name);
        let size = entry.size();
        if size > remaining {
            return Err("Source ZIP too large.".into());
        }
        fs::create_dir_all(path.parent().unwrap()).map_err(|_| "Cannot create build folder.")?;
        let mut out = fs::File::create_new(path).map_err(|_| "Cannot create source file.")?;
        let written = io::copy(&mut entry.take(size + 1), &mut out)
            .map_err(|_| "Cannot unpack source ZIP.")?;
        if written != size {
            return Err("Source file length mismatch.".into());
        }
        remaining -= written;
    }
    for file in [
        "package-lock.json",
        "src-tauri/Cargo.lock",
        "llma/Cargo.lock",
        "scripts/build-source.mjs",
    ] {
        if !dir.join(file).is_file() {
            return Err(format!("Source package missing {file}."));
        }
    }
    for file in ["package.json", "src-tauri/tauri.conf.json"] {
        let data = fs::read(dir.join(file)).map_err(|_| "Missing version metadata.")?;
        let json: serde_json::Value =
            serde_json::from_slice(&data).map_err(|_| "Invalid version metadata.")?;
        if json["version"] != version {
            return Err("Source version does not match the signed release.".into());
        }
    }
    Ok(())
}

fn paths() -> Result<(PathBuf, std::ffi::OsString)> {
    // Prefer standard system/toolchain install directories ahead of arbitrary inherited PATH entries.
    let mut dirs: Vec<PathBuf> = Vec::new();
    #[cfg(windows)]
    {
        if let Some(pf) = env::var_os("ProgramFiles") {
            dirs.push(PathBuf::from(pf).join("nodejs"));
        }
        if let Some(home) = env::var_os("USERPROFILE") {
            dirs.push(PathBuf::from(home).join(".cargo/bin"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.extend(
            [
                "/opt/homebrew/bin",
                "/usr/local/bin",
                "/opt/homebrew/opt/node@22/bin",
            ]
            .map(PathBuf::from),
        );
        if let Some(home) = env::var_os("HOME") {
            dirs.push(PathBuf::from(home).join(".cargo/bin"));
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Some(home) = env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".cargo/bin"));
    }
    let tmp_dir = env::temp_dir();
    for p in env::split_paths(&env::var_os("PATH").unwrap_or_default()) {
        if p.is_absolute() && !p.starts_with(&tmp_dir) && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    let find = |name: &str| {
        dirs.iter().map(|p|p.join(format!("{name}{}",env::consts::EXE_SUFFIX))).find(|p|p.is_file())
        .ok_or_else(||format!("Cannot find {name}. Install Node.js with npm and Rust, then restart LoadedLLM."))
    };
    let node = find("node")?;
    find("cargo")?;
    Ok((
        node,
        env::join_paths(dirs).map_err(|_| "Invalid tool search path.")?,
    ))
}

fn build(dir: &Path, progress: &Channel<u8>) -> Result<PathBuf> {
    let (node, path) = paths()?;
    let mut cmd = Command::new(node);
    cmd.current_dir(dir)
        .arg("scripts/build-source.mjs")
        .env_clear()
        .env("PATH", path)
        .stdin(Stdio::null());
    for key in [
        "HOME",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "SystemRoot",
        "SystemDrive",
        "ComSpec",
        "PATHEXT",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
        "TEMP",
        "TMP",
        "TMPDIR",
        "RUSTUP_HOME",
        "CARGO_HOME",
        "LANG",
        "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY",
        "https_proxy", "http_proxy", "no_proxy", "all_proxy",
    ] {
        if let Some(v) = env::var_os(key) {
            cmd.env(key, v);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let _ = progress.send(101);
    // Never display raw compiler logs, which may contain private paths and proxy URLs.
    let diagnostic = tempfile::tempfile().map_err(|_| "Cannot create a temporary build log.")?;
    cmd.stderr(diagnostic.try_clone().map_err(|e| e.to_string())?).stdout(Stdio::null());
    let status = cmd.status().map_err(|e| format!("Cannot start the local build: {e}"))?;
    if !status.success() {
        use io::{Seek, SeekFrom};
        let mut diagnostic = diagnostic;
        let tail = diagnostic.metadata().map(|m| m.len().saturating_sub(65536)).unwrap_or(0);
        let mut bytes = Vec::new();
        let _ = diagnostic.seek(SeekFrom::Start(tail));
        let _ = diagnostic.take(65536).read_to_end(&mut bytes);
        let log = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
        let hint = if ["enospc", "no space left", "disk full", "os error 112"].iter().any(|s| log.contains(s)) {
            "Free disk space on the temporary and application drives."
        } else if ["etimedout", "network", "certificate", "failed to download", "enotfound", "econnreset"].iter().any(|s| log.contains(s)) {
            "Check the connection, proxy and trusted certificates for npm and Cargo."
        } else if log.contains("link.exe") || log.contains("linker") || log.contains("xcrun") {
            "Check the platform C++ build tools and SDK."
        } else if log.contains("npm error") || log.contains("ebadengine") {
            "Check Node.js, npm and registry access."
        } else {
            "Check Rust and Node.js versions. Run node scripts/build-source.mjs in a fresh release folder for details."
        };
        return Err(format!("Source build failed ({status}). {hint} The installed app is unchanged."));
    }
    let release = dir.join("src-tauri/target/release");
    let output = if cfg!(windows) {
        release.join("loadedllm.exe")
    } else if cfg!(target_os = "linux") {
        release.join("loadedllm")
    } else {
        release.join("bundle/macos/LoadedLLM.app")
    };
    validate(&output)?;
    Ok(output)
}

fn validate(output: &Path) -> Result<()> {
    let file = if !cfg!(target_os = "macos") {
        output.to_owned()
    } else {
        output.join("Contents/MacOS/loadedllm")
    };
    if !file.is_file()
        || fs::symlink_metadata(&file)
            .map_err(|e| e.to_string())?
            .file_type()
            .is_symlink()
    {
        return Err("Build did not produce a native application.".into());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::PermissionsExt;
        if file.metadata().map_err(|e| e.to_string())?.permissions().mode() & 0o100 == 0 {
            return Err("The built Linux application is not executable.".into());
        }
    }
    #[cfg(target_os = "macos")]
    if !Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(output)
        .status()
        .is_ok_and(|s| s.success())
    {
        return Err("The built app failed macOS signature verification.".into());
    }
    Ok(())
}

// Choose a non-colliding backup path so repeated updates from the same version
// never fail due to an existing `.previous-<version>` backup, and never clobber an existing backup.
pub(crate) fn choose_backup_path(parent: &Path, name: &std::ffi::OsStr, version: &str) -> Result<PathBuf> {
    let base = format!("{}.previous-{version}", name.to_string_lossy());
    let first = parent.join(&base);
    if !first.try_exists().unwrap_or(true) {
        return Ok(first);
    }
    for n in 2u32..=99 {
        let candidate = parent.join(format!("{base}-{n}"));
        if !candidate.try_exists().unwrap_or(true) {
            return Ok(candidate);
        }
    }
    Err("Too many previous update backups exist in the application folder.".into())
}

// Only recognize the fixed layout of a LoadedLLM macOS bundle. Leave backups
// containing links, user files or an unfamiliar bundle layout alone.
fn is_bundle_backup(path: &Path) -> bool {
    fn known_entries(dir: &Path, dirs: &[&str], files: &[&str]) -> bool {
        let Ok(mut entries) = fs::read_dir(dir) else {
            return false;
        };
        entries.all(|entry| {
            let Ok(entry) = entry else { return false };
            let Ok(meta) = fs::symlink_metadata(entry.path()) else {
                return false;
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                return false;
            };
            !crate::model::is_reparse(&meta)
                && ((meta.is_file() && files.contains(&name))
                    || (meta.is_dir() && dirs.contains(&name)))
        })
    }
    let contents = path.join("Contents");
    known_entries(path, &["Contents"], &[])
        && known_entries(
            &contents,
            &["MacOS", "Resources", "_CodeSignature"],
            &["Info.plist", "PkgInfo"],
        )
        && known_entries(&contents.join("MacOS"), &[], &["loadedllm"])
        && contents.join("MacOS/loadedllm").is_file()
        && fs::read_to_string(contents.join("Info.plist"))
            .is_ok_and(|plist| plist.contains("<string>app.loadedllm.library</string>"))
        && [
            ("Resources", &["icon.icns", "mac.icns"][..]),
            ("_CodeSignature", &["CodeResources"][..]),
        ]
        .iter()
        .all(|(folder, files)| {
            let dir = contents.join(folder);
            matches!(dir.try_exists(), Ok(false)) || known_entries(&dir, &[], files)
        })
}

/// Best-effort post-startup cleanup of older `.previous-*` backups, ALWAYS keeping at least
/// the single most recent backup as a known-good rollback copy and refusing symlinks.
pub(crate) fn cleanup_old_backups_in(dir: &Path, exe_name: &str) -> usize {
    let prefix = format!("{exe_name}.previous-");
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut backups: Vec<(std::time::SystemTime, PathBuf, bool)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let Some(suffix) = name_str.strip_prefix(&prefix) else { continue };
        let version = suffix.split_once('-').map_or(suffix, |(v, n)| {
            if n.parse::<u8>().is_ok_and(|x| (2..=99).contains(&x)) { v } else { "" }
        });
        if version.split('.').count() != 3 || !version.split('.').all(|n| n.parse::<u32>().is_ok()) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || crate::model::is_reparse(&meta) {
            continue;
        }
        // Never recursively remove an unrelated directory merely because its name has a backup prefix.
        let valid_backup = if exe_name.ends_with(".app") {
            meta.is_dir() && is_bundle_backup(&path)
        } else if exe_name.to_ascii_lowercase().ends_with(".exe") {
            meta.is_file()
        } else {
            let mut magic = [0; 4];
            meta.is_file()
                && fs::File::open(&path)
                    .and_then(|mut f| f.read_exact(&mut magic))
                    .is_ok()
                && magic == *b"\x7fELF"
        };
        if !valid_backup {
            continue;
        }
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        backups.push((mtime, path, meta.is_dir()));
    }
    if backups.len() <= 1 {
        return 0;
    }
    // Sort newest first; keep index 0 (most recent known-good backup), remove older ones.
    backups.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut removed = 0usize;
    for (_, path, is_dir) in backups.into_iter().skip(1) {
        let ok = if is_dir {
            is_bundle_backup(&path) && fs::remove_dir_all(&path).is_ok()
        } else {
            fs::remove_file(&path).is_ok()
        };
        if ok {
            removed += 1;
        }
    }
    removed
}

pub(crate) fn cleanup_old_backups() {
    if cfg!(debug_assertions) {
        return;
    }
    let Ok(exe) = env::current_exe() else {
        return;
    };
    #[cfg(target_os = "macos")]
    let target = match crate::updates::mac::running_bundle() {
        Ok(b) => b,
        Err(_) => return,
    };
    #[cfg(not(target_os = "macos"))]
    let target = exe;
    let Some(parent) = target.parent() else {
        return;
    };
    let Some(name) = target.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let _ = cleanup_old_backups_in(parent, name);
}

// Keep the old inode reachable and atomically switch the executable path.
// hard_link also refuses an existing backup, including a dangling symlink.
#[cfg(target_os = "linux")]
fn replace(current: &Path, staged: &Path, backup: &Path) -> Result<()> {
    if !staged.is_file() {
        return Err("Cannot stage update.".into());
    }
    fs::hard_link(current, backup).map_err(|_| "Cannot create a previous version backup.")?;
    fs::rename(staged, current).map_err(|_| "Cannot replace the executable. The existing app is unchanged.".into())
}

// Rename only within one filesystem. Keep the previous application for recovery.
#[cfg(not(target_os = "linux"))]
fn replace(current: &Path, staged: &Path, backup: &Path) -> Result<()> {
    if !staged.exists() || backup.try_exists().unwrap_or(true) {
        return Err("Cannot stage update.".into());
    }
    fs::rename(current, backup)
        .map_err(|_| "Cannot move the existing app. Check folder permissions.")?;
    if fs::rename(staged, current).is_err() {
        fs::rename(backup, current)
            .map_err(|_| format!("Restore the previous app from {}", backup.display()))?;
        return Err("Could not install update. Previous app restored.".into());
    }
    Ok(())
}

pub fn install(
    bytes: &[u8],
    version: &str,
    progress: &Channel<u8>,
    ensure_ready: impl Fn() -> Result<()>,
) -> Result<PathBuf> {
    if cfg!(debug_assertions) {
        return Err("Source updates require an installed release build.".into());
    }
    #[cfg(target_os = "macos")]
    let current = crate::updates::mac::running_bundle()?;
    #[cfg(not(target_os = "macos"))]
    let current = env::current_exe().map_err(|_| "Cannot locate the running app.")?;
    let parent = current.parent().ok_or("Missing app folder.")?;
    let stage = tempfile::Builder::new()
        .prefix(".loadedllm-")
        .tempdir_in(parent)
        .map_err(|_| "Install LoadedLLM in a folder your account can write to before updating.")?;
    let src = tempfile::tempdir().map_err(|_| "Cannot create a temporary build folder.")?;
    unpack(bytes, src.path(), version)?;
    ensure_ready()?;
    let output = build(src.path(), progress)?;
    let _ = progress.send(102);
    let name = current.file_name().ok_or("Missing application name.")?;
    let staged = stage.path().join(name);
    #[cfg(target_os = "macos")]
    if !Command::new("/usr/bin/ditto")
        .arg(&output)
        .arg(&staged)
        .status()
        .is_ok_and(|s| s.success())
    {
        return Err("Could not stage the new Mac app.".into());
    }
    #[cfg(not(target_os = "macos"))]
    fs::copy(output, &staged).map_err(|_| "Could not stage the new executable.")?;
    validate(&staged)?;
    drop(src);
    ensure_ready()?;
    let backup = choose_backup_path(parent, name, env!("CARGO_PKG_VERSION"))?;
    #[cfg(target_os = "macos")]
    {
        if backup.try_exists().unwrap_or(true) {
            return Err("Previous backup already exists.".into());
        }
        crate::updates::mac::swap_contents(&current, &staged)?;
        if fs::rename(&staged, &backup).is_err() {
            stage.keep();
            return Err("Updated. Previous app kept in staging. Reopen LoadedLLM manually.".into());
        }
        Ok(current)
    }
    #[cfg(not(target_os = "macos"))]
    {
        replace(&current, &staged, &backup)?;
        Ok(current)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn example(extra: &str) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for name in [
            "package.json",
            "src-tauri/tauri.conf.json",
            "package-lock.json",
            "src-tauri/Cargo.lock",
            "llma/Cargo.lock",
            "scripts/build-source.mjs",
            extra,
        ] {
            z.start_file(
                name,
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
            z.write_all(br#"{"version":"0.3.0"}"#).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn rejects_escape_and_version_mismatch() {
        let root = tempfile::tempdir().unwrap();
        for (name, v) in [
            ("../outside", "0.3.0"),
            ("ok.ts", "0.2.0"),
            ("unsafe:stream", "0.3.0"),
        ] {
            let t = tempfile::tempdir_in(root.path()).unwrap();
            assert!(unpack(&example(name), t.path(), v).is_err());
        }
        assert!(!root.path().join("outside").exists());
        unpack(&example("ok.ts"), root.path(), "0.3.0").unwrap();
    }

    #[test]
    fn replacement_keeps_the_previous_app_and_never_clobbers_a_backup() {
        let t = tempfile::tempdir().unwrap();
        let current = t.path().join("current");
        let next = t.path().join("next");
        let backup = t.path().join("previous");
        fs::write(&current, "old").unwrap();
        assert!(replace(&current, &next, &backup).is_err());
        assert_eq!(fs::read(&current).unwrap(), b"old");
        fs::write(&next, "new").unwrap();
        replace(&current, &next, &backup).unwrap();
        fs::write(&next, "third").unwrap();
        assert!(replace(&current, &next, &backup).is_err());
        assert_eq!(fs::read(&backup).unwrap(), b"old");
        assert_eq!(fs::read(&current).unwrap(), b"new");
    }

    #[test]
    fn repeated_updates_avoid_backup_collision_and_prune_only_older_backups() {
        let t = tempfile::tempdir().unwrap();
        let name = std::ffi::OsStr::new("loadedllm.exe");

        // 1. Repeated updates from the same version allocate distinct non-colliding backup names
        let b1 = choose_backup_path(t.path(), name, "0.1.10").unwrap();
        assert_eq!(b1.file_name().unwrap(), "loadedllm.exe.previous-0.1.10");
        fs::write(&b1, b"v1").unwrap();

        let b2 = choose_backup_path(t.path(), name, "0.1.10").unwrap();
        assert_eq!(b2.file_name().unwrap(), "loadedllm.exe.previous-0.1.10-2");
        fs::write(&b2, b"v2").unwrap();

        let b3 = choose_backup_path(t.path(), name, "0.1.10").unwrap();
        assert_eq!(b3.file_name().unwrap(), "loadedllm.exe.previous-0.1.10-3");
        fs::write(&b3, b"v3").unwrap();

        // Set explicit mtimes via stdlib File::set_modified so b3 is newest, b1 & b2 are older
        let t0 = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        for (idx, p) in [&b1, &b2, &b3].into_iter().enumerate() {
            let f = fs::OpenOptions::new().write(true).open(p).unwrap();
            f.set_modified(t0 + std::time::Duration::from_secs((idx as u64 + 1) * 10))
                .unwrap();
        }

        // 2. Cleanup removes only the 2 older backups and ALWAYS preserves the newest known-good copy
        let user_dir = t.path().join("loadedllm.exe.previous-0.1.8");
        fs::create_dir(&user_dir).unwrap();
        let other = t.path().join("loadedllm.exe.previous-personal");
        fs::write(&other, b"mine").unwrap();
        let removed = cleanup_old_backups_in(t.path(), "loadedllm.exe");
        assert!(user_dir.is_dir() && other.is_file());
        assert_eq!(removed, 2);
        assert!(!b1.exists());
        assert!(!b2.exists());
        assert!(b3.is_file(), "Most recent known-good backup must be preserved");
        assert_eq!(fs::read(&b3).unwrap(), b"v3");

        // 3. Running cleanup again with only 1 backup MUST remove 0 files
        assert_eq!(cleanup_old_backups_in(t.path(), "loadedllm.exe"), 0);
        assert!(b3.is_file());
    }

    #[test]
    fn prune_only_recognized_linux_and_mac_backups() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let old = dir.join("loadedllm.previous-0.9.0");
        let new = dir.join("loadedllm.previous-1.0.0");
        let unrelated = dir.join("loadedllm.previous-0.8.0");
        fs::write(&unrelated, b"personal").unwrap();
        fs::write(&old, b"\x7fELFold").unwrap();
        fs::write(&new, b"\x7fELFnew").unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000))
            .unwrap();
        assert_eq!(cleanup_old_backups_in(dir, "loadedllm"), 1);
        assert!(!old.exists() && new.is_file() && unrelated.is_file());

        let first = dir.join("LoadedLLM.app.previous-0.9.0");
        let second = dir.join("LoadedLLM.app.previous-1.0.0");
        let decoy = dir.join("LoadedLLM.app.previous-0.8.0");
        for bundle in [&first, &second, &decoy] {
            fs::create_dir_all(bundle.join("Contents/MacOS")).unwrap();
            fs::write(bundle.join("Contents/MacOS/loadedllm"), b"app").unwrap();
            fs::write(
                bundle.join("Contents/Info.plist"),
                b"<string>app.loadedllm.library</string>",
            )
            .unwrap();
        }
        for bundle in [&first, &second, &decoy] {
            let resources = bundle.join("Contents/Resources");
            fs::create_dir(&resources).unwrap();
            fs::write(resources.join("mac.icns"), b"icon").unwrap();
        }
        assert!(is_bundle_backup(&first));
        fs::write(decoy.join("personal.txt"), b"keep").unwrap();
        assert_eq!(cleanup_old_backups_in(dir, "LoadedLLM.app"), 1);
        assert!(decoy.join("personal.txt").is_file());
        assert!(first.exists() ^ second.exists());
    }

    #[test]
    #[ignore = "CI only: compile the locally packaged checkout without replacing the app"]
    fn source_package_build() {
        let zip = fs::read(env::var_os("LOADEDLLM_TEST_ZIP").unwrap()).unwrap();
        let src = tempfile::tempdir().unwrap();
        unpack(&zip, src.path(), env!("CARGO_PKG_VERSION")).unwrap();
        if env::var_os("LOADEDLLM_TEST_UNPACK_ONLY").is_none() {
            let output = build(src.path(), &Channel::new(|_| Ok(()))).unwrap();
            // Exercise the README's per-user copy in a disposable location.
            let home = tempfile::tempdir().unwrap();
            #[cfg(windows)]
            let installed = home.path().join("Programs/LoadedLLM/loadedllm.exe");
            #[cfg(target_os = "macos")]
            let installed = home.path().join("Applications/LoadedLLM.app");
            #[cfg(target_os = "linux")]
            let installed = home.path().join(".local/bin/loadedllm");
            assert_eq!(output.file_name(), installed.file_name());
            fs::create_dir_all(installed.parent().unwrap()).unwrap();
            #[cfg(windows)]
            fs::copy(output, &installed).unwrap();
            #[cfg(target_os = "macos")]
            assert!(Command::new("/usr/bin/ditto").arg(output).arg(&installed).status().unwrap().success());
            #[cfg(target_os = "linux")]
            assert!(Command::new("install").arg("-Dm755").arg(output).arg(&installed).status().unwrap().success());
            drop(src);
            validate(&installed).unwrap();
            eprintln!("Verified standalone install of {}", installed.file_name().unwrap().to_string_lossy());
        }
    }
}
