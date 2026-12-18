//! Only a release pinned in this app may supply the executable and its libraries.
//! Cache the archive, never a reusable executable from PATH or an old tools folder.
use crate::{
    library::Library,
    secure_fs::{self, FileAccess},
};
use flate2::read::GzDecoder;
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs::File,
    io::{self, Cursor, Read, Write},
    path::{Path, PathBuf},
};

const TAG: &str = "b13435";
#[derive(Clone, Copy)]
pub struct Package {
    name: &'static str,
    size: u64,
    sha256: &'static str,
    pub executable: &'static str,
}

// SHA-256 values published for the official ggml-org/llama.cpp b13435 release.
// A new tool version requires a reviewed pin change, never a runtime "latest" lookup.
#[cfg(any(test, all(windows, target_arch = "x86_64")))]
const WINDOWS: Package = Package {
    name: "llama-b13435-bin-win-cpu-x64.zip",
    size: 27614131,
    sha256: "370cb8d2d0c1735a5fb83eec6d4a6916f39566b9fbb864baee9f0d409b47189c",
    executable: "llama-quantize.exe",
};
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
const MAC: Package = Package {
    name: "llama-b13435-bin-macos-arm64.tar.gz",
    size: 17775148,
    sha256: "b8fc9481304339d3cc5f65765c15a586ac23685a889e7f1c0d72a2e3218240b4",
    executable: "llama-quantize",
};

pub fn native() -> Result<Package, String> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    return Ok(WINDOWS);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    return Ok(MAC);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return Ok(Package {
        name: "llama-b13435-bin-ubuntu-x64.tar.gz",
        size: 24713351,
        sha256: "019514439e3397a7c83686c3529132bfe75787e6fd9893214a1416b84763f045",
        executable: "llama-quantize",
    });
    #[cfg(not(any(
        all(windows, target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64")
    )))]
    Err("No verified quantizer for this platform.".into())
}

impl Package {
    pub fn path(self, lib: &Library) -> PathBuf {
        lib.data_dir.join(self.name)
    }

    fn verified(self, input: impl Read) -> Result<Vec<u8>, String> {
        let mut data = Vec::new();
        input
            .take(self.size + 1)
            .read_to_end(&mut data)
            .map_err(|_| "Could not read the quantizer package.")?;
        if data.len() as u64 != self.size || format!("{:x}", Sha256::digest(&data)) != self.sha256 {
            return Err("Quantizer verification failed. The file is incomplete or its SHA-256 checksum changed. Nothing was run.".into());
        }
        Ok(data)
    }

    pub fn install(self, lib: &Library, client: Client) -> Result<String, String> {
        let url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{}",
            self.name
        );
        let response = client
            .get(url)
            .send()
            .and_then(|r| r.error_for_status())
            .map_err(|e| format!("Could not download llama.cpp: {}", e.without_url()))?;
        let data = self.verified(response)?;
        if lib.inner.lock().unwrap().catalog.offline {
            return Err("Offline mode is on.".into());
        }
        let mut tmp = tempfile::NamedTempFile::new_in(&lib.data_dir).map_err(|e| e.to_string())?;
        tmp.write_all(&data)
            .and_then(|_| tmp.as_file().sync_all())
            .map_err(|e| e.to_string())?;
        tmp.persist(self.path(lib))
            .map_err(|e| e.error.to_string())?;
        Ok(format!("Installed llama-quantize {TAG}. SHA-256 verified."))
    }

    pub fn prepare(self, lib: &Library) -> Result<tempfile::TempDir, String> {
        let dir = secure_fs::Directory::open(&lib.data_dir).map_err(|e| e.to_string())?;
        let file = dir
            .file(OsStr::new(self.name), FileAccess::Read)
            .map_err(|_| "Install the verified quantizer before continuing.")?;
        secure_fs::require_single_link(&file).map_err(|e| e.to_string())?;
        self.unpack(file, &lib.data_dir)
    }

    fn unpack(self, input: impl Read, parent: &Path) -> Result<tempfile::TempDir, String> {
        // Verify exactly the bytes we unpack, even when completely offline.
        let data = self.verified(input)?;
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let dir = builder
            .prefix("quant-")
            .tempdir_in(parent)
            .map_err(|e| e.to_string())?;
        self.extract(&data, dir.path())
            .map_err(|e| format!("Cannot prepare verified quantizer: {e}"))?;
        if !dir.path().join(self.executable).is_file() {
            return Err("Missing quantizer executable.".into());
        }
        Ok(dir)
    }

    fn extract(self, data: &[u8], dest: &Path) -> io::Result<()> {
        if self.name.ends_with(".zip") {
            let mut zip = zip::ZipArchive::new(Cursor::new(data))?;
            for i in 0..zip.len() {
                let file = zip.by_index(i)?;
                let name = file.name()?.into_owned();
                if file.is_file() && (name == self.executable || name.ends_with(".dll")) {
                    write_tool(dest, &name, file)?;
                }
            }
        } else {
            let mut archive = tar::Archive::new(GzDecoder::new(data));
            for item in archive.entries()? {
                let item = item?;
                if !item.header().entry_type().is_file() {
                    continue;
                }
                let path = item.path()?;
                let Some(name) = path.file_name().and_then(OsStr::to_str) else {
                    continue;
                };
                // The linked libraries are referenced by their ABI name. Materialize
                // those names directly from regular files, never follow archive links.
                let name = if let Some(lib) = name
                    .strip_suffix(".1.3.0.dylib")
                    .or_else(|| name.strip_suffix(".1.2.0.dylib"))
                {
                    format!("{lib}.1.dylib")
                } else if let Some((lib, version)) = name.split_once(".so.") {
                    format!("{lib}.so.{}", version.split('.').next().unwrap_or_default())
                } else if name == self.executable
                    || name.ends_with(".dylib")
                    || name.ends_with(".metallib")
                    || name.ends_with(".metal")
                    || name.ends_with(".so")
                {
                    name.to_owned()
                } else {
                    continue;
                };
                write_tool(dest, &name, item)?;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(
                    dest.join(self.executable),
                    std::fs::Permissions::from_mode(0o700),
                )?;
            }
        }
        Ok(())
    }
}

fn write_tool(dest: &Path, name: &str, input: impl Read) -> io::Result<()> {
    secure_fs::validate_segment(OsStr::new(name))?;
    let mut output = File::create_new(dest.join(name))?;
    const MAX: u64 = 128 * 1024 * 1024;
    let size = io::copy(&mut input.take(MAX + 1), &mut output)?;
    if size == 0 || size > MAX {
        return Err(io::Error::other("Invalid tool size"));
    }
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modified_truncated_or_extra_bytes_never_reach_extraction() {
        let parent = tempfile::tempdir().unwrap();
        let fixture = Package {
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ..WINDOWS
        };
        assert!(fixture.verified(&b"abc"[..]).is_ok());
        for bad in ["abd", "ab", "abcd", ""] {
            let error = fixture.unpack(bad.as_bytes(), parent.path()).unwrap_err();
            assert!(error.contains("SHA-256"));
            assert_eq!(parent.path().read_dir().unwrap().count(), 0);
        }
        assert!(MAC.verified(&b"abc"[..]).is_err());
    }

    #[test]
    #[ignore = "requires the two pinned upstream archives in LOADEDLLM_PACKAGE_FIXTURES"]
    fn official_archives_unpack_without_running_tools() {
        let fixtures = PathBuf::from(std::env::var_os("LOADEDLLM_PACKAGE_FIXTURES").unwrap());
        for package in [WINDOWS, MAC] {
            let parent = tempfile::tempdir().unwrap();
            let input = File::open(fixtures.join(package.name)).unwrap();
            let dir = package.unpack(input, parent.path()).unwrap();
            let expected: &[&str] = if package.name.ends_with(".zip") {
                &[
                    "llama-quantize.exe",
                    "llama-quantize-impl.dll",
                    "ggml.dll",
                    "llama.dll",
                    "ggml-cpu-x64.dll",
                ]
            } else {
                &[
                    "llama-quantize",
                    "libllama-quantize-impl.dylib",
                    "libggml.1.dylib",
                    "libggml-metal.1.dylib",
                    "libllama.1.dylib",
                    "libllama-common.1.dylib",
                ]
            };
            for name in expected {
                let meta = dir.path().join(name).symlink_metadata().unwrap();
                assert!(meta.is_file() && meta.len() > 0);
            }
            drop(dir);
            assert_eq!(parent.path().read_dir().unwrap().count(), 0);
        }
    }
}
