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
            || name
                .split('/')
                .any(|part| part.is_empty() || part.starts_with('.') || part.ends_with('.'))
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
    let mut dirs: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .filter(|p| p.is_absolute())
        .collect();
    if let Some(home) = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }) {
        dirs.push(PathBuf::from(home).join(".cargo/bin"));
    }
    #[cfg(target_os = "macos")]
    dirs.extend(
        [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/opt/homebrew/opt/node@22/bin",
        ]
        .map(PathBuf::from),
    );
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
    if !cmd
        .status()
        .map_err(|_| "Cannot start the local build.")?
        .success()
    {
        return Err("Source build failed. Check your connection, disk space and build tools. The installed app is unchanged.".into());
    }
    let release = dir.join("src-tauri/target/release");
    let output = if cfg!(windows) {
        release.join("loadedllm.exe")
    } else {
        release.join("bundle/macos/LoadedLLM.app")
    };
    validate(&output)?;
    Ok(output)
}

fn validate(output: &Path) -> Result<()> {
    let file = if cfg!(windows) {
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

// Rename only within one filesystem. Keep the previous application for recovery.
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
) -> Result<()> {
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
    let backup = parent.join(format!(
        "{}.previous-{}",
        name.to_string_lossy(),
        env!("CARGO_PKG_VERSION")
    ));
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
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    replace(&current, &staged, &backup)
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
    #[ignore = "CI only: compile the locally packaged checkout without replacing the app"]
    fn source_package_build() {
        let zip = fs::read(env::var_os("LOADEDLLM_TEST_ZIP").unwrap()).unwrap();
        let src = tempfile::tempdir().unwrap();
        unpack(&zip, src.path(), env!("CARGO_PKG_VERSION")).unwrap();
        if env::var_os("LOADEDLLM_TEST_UNPACK_ONLY").is_none() {
            build(src.path(), &Channel::new(|_| Ok(()))).unwrap();
        }
    }
}
