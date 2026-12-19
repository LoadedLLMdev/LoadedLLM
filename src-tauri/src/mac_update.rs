// Keep the directory referenced by Finder and Dock bookmarks across updates.
use std::{
    ffi::CString,
    fs,
    os::unix::{ffi::OsStrExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
type Result<T> = std::result::Result<T, String>;

pub fn running_bundle() -> Result<PathBuf> {
    let exe = std::env::current_exe().map_err(|_| "Cannot locate the running app.")?;
    exe.ancestors()
        .nth(3)
        .filter(|p| {
            p.extension().is_some_and(|ext| ext == "app")
                && p.join("Contents/MacOS/loadedllm") == exe
        })
        .map(Path::to_owned)
        .ok_or_else(|| "Open LoadedLLM.app from Applications first.".into())
}

pub fn swap_contents(current: &Path, staged: &Path) -> Result<()> {
    fn contents(bundle: &Path) -> Result<CString> {
        let path = bundle.join("Contents");
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            return Err("Missing app contents.".into());
        }
        CString::new(path.as_os_str().as_bytes()).map_err(|_| "Invalid bundle path.".into())
    }
    let old = contents(current)?;
    let new = contents(staged)?;
    // Both C strings outlive the call. The exchange either completes or leaves both untouched.
    if unsafe { libc::renamex_np(old.as_ptr(), new.as_ptr(), libc::RENAME_SWAP) } != 0 {
        return Err(
            "Cannot update this copy. Open LoadedLLM in a writable Applications folder.".into(),
        );
    }
    Ok(())
}

pub fn install_beta(current: &Path, data: &[u8]) -> Result<()> {
    let stage = tempfile::tempdir_in(current.parent().ok_or("Missing app folder.")?)
        .map_err(|_| "Install LoadedLLM in a writable Applications folder first.")?;
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(data));
    let invalid = "Invalid Mac beta package.";
    let mut budget = 512_u64 * 1024 * 1024;
    for (i, entry) in archive.entries().map_err(|_| invalid)?.enumerate() {
        let mut entry = entry.map_err(|_| invalid)?;
        let kind = entry.header().entry_type();
        budget = budget.checked_sub(entry.size()).ok_or(invalid)?;
        if i >= 4096
            || !(kind.is_dir() || kind.is_file())
            || !entry
                .path()
                .map_err(|_| invalid)?
                .starts_with("LoadedLLM.app")
            || !entry.unpack_in(stage.path()).map_err(|_| invalid)?
        {
            return Err(invalid.into());
        }
    }
    let bundle = stage.path().join("LoadedLLM.app");
    if !bundle.join("Contents/MacOS/loadedllm").is_file()
        || !Command::new("/usr/bin/codesign")
            .args(["--verify", "--strict", "--deep"])
            .arg(&bundle)
            .status()
            .is_ok_and(|s| s.success())
    {
        return Err("Mac beta failed code signature verification.".into());
    }
    swap_contents(current, &bundle)
}

pub fn reopen(app: &tauri::AppHandle, bundle: &Path) -> Result<()> {
    // Wait for the old process to release its library lock. Never force a second instance.
    Command::new("/bin/sh")
        .args([
            "-c",
            r#"while kill -0 "$1" 2>/dev/null; do /bin/sleep 0.1; done; exec /usr/bin/open "$2""#,
            "LoadedLLM",
        ])
        .arg(std::process::id().to_string())
        .arg(bundle)
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Updated. Quit and reopen LoadedLLM from Applications.")?;
    app.exit(0);
    Ok(())
}
