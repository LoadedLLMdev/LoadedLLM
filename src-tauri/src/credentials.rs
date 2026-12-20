//! Separate OS vault entries for Hugging Face and private beta access.
//! Never return a token (or OS diagnostics containing one) over IPC.
use crate::secure_fs::{require_single_link, Directory, FileAccess};
use std::{
    ffi::OsStr,
    fs::File,
    io::{ErrorKind, Read},
    path::Path,
};

const VAULT: &str =
    "Cannot access secure storage. Unlock your keychain or credential manager and try again.";
const LEGACY: &str = "Could not safely migrate the old Hugging Face token. Check the app data folder or save the token again.";
const INVALID: &str = "Invalid Hugging Face token format.";
type Result<T> = std::result::Result<T, &'static str>;

trait Store {
    fn get(&self) -> Result<Option<String>>;
    fn put(&self, token: &str) -> Result<()>;
    fn remove(&self) -> Result<()>;
}

struct Native<'a>(&'a str);
const BETA: Native = Native("app.loadedllm.library.beta");

// Serialize both services while temporarily requesting non-interactive Keychain access.
// An item requiring consent stays locked until the user explicitly retries.
fn vault<T>(interactive: bool, op: impl FnOnce() -> Result<T>) -> Result<T> {
    #[cfg(target_os = "macos")]
    {
        use security_framework::os::macos::keychain::SecKeychain;
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = LOCK.lock().map_err(|_| VAULT)?;
        let _quiet =
            if !interactive && SecKeychain::user_interaction_allowed().map_err(|_| VAULT)? {
                Some(SecKeychain::disable_user_interaction().map_err(|_| VAULT)?)
            } else {
                None
            };
        op()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = interactive;
        op()
    }
}

#[cfg(target_os = "macos")]
static SESSION: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);

fn wipe_bytes(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

fn valid_beta_format(token: &str) -> bool {
    token.starts_with("github_pat_")
        && token.len() <= 256
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn beta_token(interactive: bool) -> Result<Option<String>> {
    #[cfg(target_os = "macos")]
    let mut session = SESSION.lock().map_err(|_| VAULT)?;
    #[cfg(target_os = "macos")]
    if let Some(bytes) = session.as_ref() {
        return String::from_utf8(bytes.clone())
            .map(Some)
            .map_err(|_| INVALID);
    }
    let saved = vault(interactive, || BETA.get()).map_err(|e| {
        if cfg!(target_os = "macos") && e == VAULT {
            "Beta checks paused. Click Check for updates to request Keychain access."
        } else {
            e
        }
    })?;
    match saved {
        Some(token) if valid_beta_format(&token) => {
            #[cfg(target_os = "macos")]
            {
                *session = Some(token.as_bytes().to_vec());
            }
            Ok(Some(token))
        }
        Some(_) => Err(INVALID),
        None => Ok(None),
    }
}

pub fn set_beta(token: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    let mut session = SESSION.lock().map_err(|_| VAULT)?;
    #[cfg(target_os = "macos")]
    if let Some(mut old) = session.take() {
        wipe_bytes(&mut old);
    }
    vault(true, || {
        if token.is_empty() {
            BETA.remove()
        } else {
            save(&BETA, token)
        }
    })?;
    #[cfg(target_os = "macos")]
    if !token.is_empty() {
        *session = Some(token.as_bytes().to_vec());
    }
    Ok(())
}

impl Native<'_> {
    fn account(&self) -> &'static str {
        if self.0 == BETA.0 {
            "GitHub beta"
        } else {
            "Hugging Face"
        }
    }
}

const STORE: Native = Native("app.loadedllm.library.huggingface");

#[cfg(windows)]
mod windows {
    use super::*;
    use windows_sys::Win32::{
        Foundation::{GetLastError, ERROR_NOT_FOUND},
        Security::Credentials::*,
    };

    fn target(name: &str) -> Vec<u16> {
        name.encode_utf16().chain([0]).collect()
    }

    impl Store for Native<'_> {
        fn get(&self) -> Result<Option<String>> {
            let mut entry = std::ptr::null_mut();
            let name = target(self.0);
            // CredRead allocates the structure and its blob in one buffer.
            unsafe {
                if CredReadW(name.as_ptr(), CRED_TYPE_GENERIC, 0, &mut entry) == 0 {
                    return if GetLastError() == ERROR_NOT_FOUND {
                        Ok(None)
                    } else {
                        Err(VAULT)
                    };
                }
                if entry.is_null() {
                    return Err(VAULT);
                }
                let item = &*entry;
                let value = if item.CredentialBlob.is_null()
                    || !(1..=512).contains(&item.CredentialBlobSize)
                {
                    Err(INVALID)
                } else {
                    let bytes = std::slice::from_raw_parts_mut(
                        item.CredentialBlob,
                        item.CredentialBlobSize as usize,
                    );
                    let res = std::str::from_utf8(bytes)
                        .map(|s| Some(s.to_owned()))
                        .map_err(|_| INVALID);
                    wipe_bytes(bytes);
                    res
                };
                CredFree(entry.cast());
                value
            }
        }
        fn put(&self, token: &str) -> Result<()> {
            let mut name = target(self.0);
            let mut user = target(self.account());
            let item = CREDENTIALW {
                Type: CRED_TYPE_GENERIC,
                Persist: CRED_PERSIST_LOCAL_MACHINE,
                TargetName: name.as_mut_ptr(),
                UserName: user.as_mut_ptr(),
                CredentialBlob: token.as_ptr().cast_mut(),
                CredentialBlobSize: token.len() as u32,
                ..Default::default()
            };
            // All input buffers live through this synchronous call.
            if unsafe { CredWriteW(&item, 0) } == 0 {
                return Err(VAULT);
            }
            Ok(())
        }
        fn remove(&self) -> Result<()> {
            let name = target(self.0);
            if unsafe { CredDeleteW(name.as_ptr(), CRED_TYPE_GENERIC, 0) } == 0
                && unsafe { GetLastError() } != ERROR_NOT_FOUND
            {
                return Err(VAULT);
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
impl Store for Native<'_> {
    fn get(&self) -> Result<Option<String>> {
        match security_framework::passwords::get_generic_password(self.0, self.account()) {
            Ok(mut bytes) => {
                if !(1..=512).contains(&bytes.len()) {
                    wipe_bytes(&mut bytes);
                    return Err(INVALID);
                }
                let res = std::str::from_utf8(&bytes)
                    .map(|s| Some(s.to_owned()))
                    .map_err(|_| INVALID);
                wipe_bytes(&mut bytes);
                res
            }
            Err(e) if e.code() == -25300 => Ok(None), // errSecItemNotFound
            Err(_) => Err(VAULT),
        }
    }
    fn put(&self, token: &str) -> Result<()> {
        security_framework::passwords::set_generic_password(
            self.0,
            self.account(),
            token.as_bytes(),
        )
        .map_err(|_| VAULT)
    }
    fn remove(&self) -> Result<()> {
        match security_framework::passwords::delete_generic_password(self.0, self.account()) {
            Ok(()) => Ok(()),
            Err(e) if e.code() == -25300 => Ok(()),
            Err(_) => Err(VAULT),
        }
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
impl Store for Native<'_> {
    fn get(&self) -> Result<Option<String>> {
        Ok(None)
    }
    fn put(&self, _: &str) -> Result<()> {
        Err(VAULT)
    }
    fn remove(&self) -> Result<()> {
        Ok(())
    }
}

fn valid(s: &str) -> Result<&str> {
    if s.is_empty() || s.len() > 512 || !s.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(INVALID);
    }
    Ok(s)
}

fn legacy(dir: &Directory, name: &str) -> Result<Option<File>> {
    match dir.file(OsStr::new(name), FileAccess::Delete) {
        Ok(f) => {
            require_single_link(&f).map_err(|_| LEGACY)?;
            Ok(Some(f))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(_) => Err(LEGACY),
    }
}

fn cleanup(dir: &Directory, name: &str) -> Result<()> {
    if let Some(f) = legacy(dir, name)? {
        dir.delete_file(&f, OsStr::new(name)).map_err(|_| LEGACY)?;
    }
    Ok(())
}

fn save(store: &impl Store, token: &str) -> Result<()> {
    store.put(valid(token)?)?;
    if store.get()?.as_deref() != Some(token) {
        return Err(VAULT);
    }
    Ok(())
}

fn migrate(store: &impl Store, dir: &Directory) -> Result<Option<String>> {
    let mut saved = store.get()?;
    if let Some(token) = &saved {
        valid(token)?;
    }
    if let Some(mut file) = legacy(dir, "hf_token")? {
        let mut raw = String::new();
        (&mut file)
            .take(513)
            .read_to_string(&mut raw)
            .map_err(|_| LEGACY)?;
        if raw.len() > 512 {
            return Err(LEGACY);
        }
        let token = valid(raw.trim()).map_err(|_| LEGACY)?;
        match saved.as_deref() {
            Some(existing) if token != existing => return Err(LEGACY),
            Some(_) => (),
            None => {
                save(store, token)?;
                saved = Some(token.to_owned());
            }
        }
        dir.delete_file(&file, OsStr::new("hf_token"))
            .map_err(|_| LEGACY)?;
    }
    // An interrupted write is not an authorized token. Never promote a stale temp file.
    cleanup(dir, "hf_token.tmp")?;
    Ok(saved)
}

pub fn load(path: &Path, interactive: bool) -> Result<Option<String>> {
    let dir = Directory::open(path).map_err(|_| LEGACY)?;
    vault(interactive, || migrate(&STORE, &dir)).map_err(|e| {
        if cfg!(target_os = "macos") && e == VAULT {
            "Saved token unavailable. Click Unlock to request Keychain access."
        } else {
            e
        }
    })
}

pub fn update(path: &Path, token: &str) -> Result<()> {
    vault(true, || update_saved(path, token))
}

fn update_saved(path: &Path, token: &str) -> Result<()> {
    let dir = Directory::open(path).map_err(|_| LEGACY)?;
    if !token.is_empty() {
        save(&STORE, token)?;
    }
    // Remove old copies before clearing the vault so they cannot be re-imported.
    cleanup(&dir, "hf_token.tmp")?;
    cleanup(&dir, "hf_token")?;
    if token.is_empty() {
        STORE.remove()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verification::TestDirectory;
    use std::{cell::RefCell, fs};

    #[cfg(target_os = "macos")]
    #[test]
    fn quiet_read_restores_interaction_even_on_error() {
        use security_framework::os::macos::keychain::SecKeychain;
        let before = SecKeychain::user_interaction_allowed().unwrap();
        let result: Result<()> = vault(false, || {
            assert!(!SecKeychain::user_interaction_allowed().unwrap());
            Err(VAULT)
        });
        assert_eq!(result, Err(VAULT));
        assert_eq!(SecKeychain::user_interaction_allowed().unwrap(), before);
    }

    #[derive(Default)]
    struct Fake {
        value: RefCell<Option<String>>,
        fail_verify: bool,
    }
    impl Store for Fake {
        fn get(&self) -> Result<Option<String>> {
            if self.fail_verify && self.value.borrow().is_some() {
                return Err(VAULT);
            }
            Ok(self.value.borrow().clone())
        }
        fn put(&self, token: &str) -> Result<()> {
            *self.value.borrow_mut() = Some(token.into());
            Ok(())
        }
        fn remove(&self) -> Result<()> {
            *self.value.borrow_mut() = None;
            Ok(())
        }
    }

    #[test]
    fn migration_requires_readback_and_never_uses_staging_as_a_token() {
        let temp = TestDirectory::new();
        let root = Directory::open(&temp.0).unwrap();
        let old = temp.0.join("hf_token");
        let tmp = temp.0.join("hf_token.tmp");
        fs::write(&old, "sample").unwrap();
        fs::write(&tmp, "stale").unwrap();
        let mut store = Fake {
            fail_verify: true,
            ..Fake::default()
        };
        assert_eq!(migrate(&store, &root), Err(VAULT));
        assert!(old.exists());
        store.fail_verify = false;
        assert_eq!(migrate(&store, &root).unwrap().as_deref(), Some("sample"));
        assert!(!old.exists() && !tmp.exists());
        store.remove().unwrap();
        fs::write(&tmp, "stale").unwrap();
        assert_eq!(migrate(&store, &root).unwrap(), None);
        assert!(!tmp.exists());
    }

    #[test]
    fn invalid_or_conflicting_plaintext_cannot_replace_a_saved_secret() {
        let temp = TestDirectory::new();
        let root = Directory::open(&temp.0).unwrap();
        let store = Fake::default();
        save(&store, "saved").unwrap();
        for value in ["bad value".into(), "conflict".into(), "x".repeat(513)] {
            fs::write(temp.0.join("hf_token"), value).unwrap();
            assert_eq!(migrate(&store, &root), Err(LEGACY));
            assert_eq!(store.get().unwrap().as_deref(), Some("saved"));
        }
    }

    #[test]
    #[cfg(any(windows, target_os = "macos"))]
    #[ignore = "uses a temporary isolated native credential"]
    fn isolated_native_store_roundtrip() {
        let name = format!("app.loadedllm.test.{:032x}", getrandom::u64().unwrap());
        let store = Native(&name);
        assert!(store.get().unwrap().is_none());
        let result = save(&store, "fixture").and_then(|_| save(&store, "replacement"));
        store.remove().unwrap();
        result.unwrap();
        assert!(store.get().unwrap().is_none());
        store.remove().unwrap();
    }
}
