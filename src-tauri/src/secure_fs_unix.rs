use serde::{Deserialize, Serialize};
use std::{
    ffi::{CString, OsStr, OsString},
    fs::File,
    io,
    mem::MaybeUninit,
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        io::{AsRawFd, FromRawFd},
    },
    path::{Component, Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FileId {
    volume: u64,
    index: [u8; 16],
}

pub struct Directory {
    file: File,
    path: PathBuf,
    dev: u64,
    _parent: Option<Arc<Directory>>,
}

struct DirGuard(*mut libc::DIR);

impl Drop for DirGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                libc::closedir(self.0);
            }
        }
    }
}

fn clear_errno() {
    #[cfg(target_os = "macos")]
    unsafe {
        *libc::__error() = 0;
    }
    #[cfg(target_os = "linux")]
    unsafe {
        *libc::__errno_location() = 0;
    }
}

pub struct Entry {
    pub name: OsString,
    pub directory: bool,
}

#[derive(Clone, Copy)]
pub enum FileAccess {
    Read,
    Delete,
    Create,
    CreateStage,
    ResumeStage,
    Lock,
}

fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn to_cstring(name: &OsStr) -> io::Result<CString> {
    CString::new(name.as_bytes()).map_err(|_| bad("Path component contains NUL byte"))
}

pub fn validate_segment(name: &OsStr) -> io::Result<()> {
    let s = name
        .to_str()
        .ok_or_else(|| bad("Unsupported non-UTF8 file name"))?;
    if s.is_empty()
        || s == "."
        || s == ".."
        || s.len() > 255
        || s.chars().any(|c| c.is_control() || c == '/' || c == '\\')
    {
        return Err(bad("Unsafe path component"));
    }
    Ok(())
}

fn fstat_raw(fd: libc::c_int) -> io::Result<libc::stat> {
    let mut st = MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { st.assume_init() })
}

pub fn file_id(file: &File) -> io::Result<FileId> {
    let st = fstat_raw(file.as_raw_fd())?;
    let mut index = [0u8; 16];
    index[..8].copy_from_slice(&(st.st_ino as u64).to_le_bytes());
    Ok(FileId {
        volume: st.st_dev as u64,
        index,
    })
}

pub fn require_single_link(file: &File) -> io::Result<()> {
    let st = fstat_raw(file.as_raw_fd())?;
    if st.st_nlink != 1 {
        return Err(io::Error::other("Hard-linked or unlinked files are not supported"));
    }
    Ok(())
}

fn open_dir_at(parent_fd: libc::c_int, name: &OsStr, create: bool) -> io::Result<File> {
    let c_name = to_cstring(name)?;
    if create {
        let rc = unsafe { libc::mkdirat(parent_fd, c_name.as_ptr(), 0o755) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::AlreadyExists {
                return Err(err);
            }
        }
    }
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    let fd = unsafe { libc::openat(parent_fd, c_name.as_ptr(), flags) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

impl Directory {
    pub fn open(path: &Path) -> io::Result<Arc<Self>> {
        Self::walk(path, false)
    }

    pub fn create_tree(path: &Path) -> io::Result<Arc<Self>> {
        Self::walk(path, true)
    }

    fn walk(path: &Path, create: bool) -> io::Result<Arc<Self>> {
        if !path.is_absolute() {
            return Err(bad("Choose an absolute directory path"));
        }
        // Map only Apple's fixed system aliases. All physical components still use O_NOFOLLOW.
        #[cfg(target_os = "macos")]
        let physical = ["/var", "/tmp", "/etc"].iter().find_map(|alias| {
            path.strip_prefix(alias).ok().map(|tail| Path::new("/private").join(&alias[1..]).join(tail))
        });
        #[cfg(target_os = "macos")]
        let path = physical.as_deref().unwrap_or(path);
        let root_c = CString::new("/").unwrap();
        let root_fd = unsafe {
            libc::open(
                root_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if root_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let root_file = unsafe { File::from_raw_fd(root_fd) };
        let root_dev = fstat_raw(root_file.as_raw_fd())?.st_dev as u64;
        let mut current = Arc::new(Self {
            file: root_file,
            path: PathBuf::from("/"),
            dev: root_dev,
            _parent: None,
        });
        for comp in path.components() {
            match comp {
                Component::RootDir => {}
                Component::CurDir => {}
                Component::Normal(seg) => {
                    validate_segment(seg)?;
                    current = current.child_inner(seg, create, true)?;
                }
                _ => return Err(bad("Unsupported path component")),
            }
        }
        Ok(current)
    }

    pub fn child(self: &Arc<Self>, name: &OsStr, create: bool) -> io::Result<Arc<Self>> {
        self.child_inner(name, create, false)
    }

    fn child_inner(
        self: &Arc<Self>,
        name: &OsStr,
        create: bool,
        allow_mount_cross: bool,
    ) -> io::Result<Arc<Self>> {
        validate_segment(name)?;
        let file = open_dir_at(self.file.as_raw_fd(), name, create)?;
        let dev = fstat_raw(file.as_raw_fd())?.st_dev as u64;
        if !allow_mount_cross && dev != self.dev {
            return Err(bad("Refusing to cross filesystem mount boundary"));
        }
        Ok(Arc::new(Self {
            file,
            path: self.path.join(name),
            dev,
            _parent: Some(Arc::clone(self)),
        }))
    }

    pub fn restrict_private(&self) -> io::Result<()> {
        if unsafe { libc::fchmod(self.file.as_raw_fd(), 0o700) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn system_path(&self) -> PathBuf {
        self.path.clone()
    }

    pub fn id(&self) -> io::Result<FileId> {
        file_id(&self.file)
    }

    pub fn file(&self, name: &OsStr, mode: FileAccess) -> io::Result<File> {
        validate_segment(name)?;
        let c_name = to_cstring(name)?;
        let (base_flags, perm) = match mode {
            FileAccess::Read | FileAccess::Delete => {
                (libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC, 0)
            }
            FileAccess::Create => (
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o644,
            ),
            FileAccess::CreateStage => (
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o644,
            ),
            FileAccess::ResumeStage => (libc::O_RDWR | libc::O_NOFOLLOW | libc::O_CLOEXEC, 0),
            FileAccess::Lock => (
                libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600,
            ),
        };
        let flags = base_flags | libc::O_NONBLOCK;
        let fd = unsafe { libc::openat(self.file.as_raw_fd(), c_name.as_ptr(), flags, perm) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let st = fstat_raw(file.as_raw_fd())?;
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(bad("Target is not a regular file"));
        }
        require_single_link(&file)?;
        let cur_flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
        if cur_flags < 0
            || unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFL, cur_flags & !libc::O_NONBLOCK) }
                != 0
        {
            return Err(io::Error::last_os_error());
        }
        if matches!(mode, FileAccess::Lock) {
            let _ = unsafe { libc::fchmod(file.as_raw_fd(), 0o600) };
        }
        if matches!(
            mode,
            FileAccess::Lock
                | FileAccess::Delete
                | FileAccess::CreateStage
                | FileAccess::ResumeStage
        ) {
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(file)
    }

    pub fn space(&self) -> io::Result<(u64, u64)> {
        let mut st = MaybeUninit::<libc::statvfs>::uninit();
        if unsafe { libc::fstatvfs(self.file.as_raw_fd(), st.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let st = unsafe { st.assume_init() };
        let block = if st.f_frsize > 0 {
            st.f_frsize as u64
        } else {
            st.f_bsize as u64
        };
        let free = (st.f_bavail as u64).saturating_mul(block);
        let total = (st.f_blocks as u64).saturating_mul(block);
        Ok((free, total))
    }

    pub fn entries(&self, remaining: usize) -> io::Result<Vec<Entry>> {
        let dup_fd = unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let dir_ptr = unsafe { libc::fdopendir(dup_fd) };
        if dir_ptr.is_null() {
            let err = io::Error::last_os_error();
            unsafe { libc::close(dup_fd) };
            return Err(err);
        }
        let dir_guard = DirGuard(dir_ptr);
        unsafe { libc::rewinddir(dir_guard.0) };
        let mut out = Vec::new();
        let mut raw_seen = 0usize;
        let max_raw = remaining.saturating_mul(4).max(1024);
        loop {
            clear_errno();
            let dent = unsafe { libc::readdir(dir_guard.0) };
            if dent.is_null() {
                let err = io::Error::last_os_error();
                if err.raw_os_error().unwrap_or(0) != 0 {
                    return Err(err);
                }
                break;
            }
            raw_seen += 1;
            if raw_seen > max_raw {
                return Err(io::Error::other("Directory entry budget exceeded"));
            }
            let name_bytes = unsafe { std::ffi::CStr::from_ptr((*dent).d_name.as_ptr()).to_bytes() };
            if name_bytes == b"." || name_bytes == b".." {
                continue;
            }
            let name = OsString::from_vec(name_bytes.to_vec());
            if validate_segment(&name).is_err() {
                continue;
            }
            let d_type = unsafe { (*dent).d_type };
            let is_dir = match d_type {
                libc::DT_DIR => true,
                libc::DT_REG => false,
                libc::DT_UNKNOWN => {
                    // Fallback via fstatat(AT_SYMLINK_NOFOLLOW) when filesystem returns DT_UNKNOWN
                    let mut st = MaybeUninit::<libc::stat>::uninit();
                    let c_name = match CString::new(name_bytes) {
                        Ok(c) => c,
                        Err(_) => continue,
                    };
                    if unsafe {
                        libc::fstatat(
                            self.file.as_raw_fd(),
                            c_name.as_ptr(),
                            st.as_mut_ptr(),
                            libc::AT_SYMLINK_NOFOLLOW,
                        )
                    } != 0
                    {
                        continue;
                    }
                    let mode = unsafe { st.assume_init().st_mode & libc::S_IFMT };
                    match mode {
                        libc::S_IFDIR => true,
                        libc::S_IFREG => false,
                        _ => continue,
                    }
                }
                // Skip symlinks, FIFOs, sockets, and device nodes
                _ => continue,
            };
            if out.len() >= remaining {
                return Err(io::Error::other("Directory entry budget exceeded"));
            }
            out.push(Entry {
                name,
                directory: is_dir,
            });
        }
        Ok(out)
    }

    fn verify_entry_matches_handle(&self, file: &File, c_name: &CString) -> io::Result<()> {
        let fd_st = fstat_raw(file.as_raw_fd())?;
        if (fd_st.st_mode & libc::S_IFMT) != libc::S_IFREG || fd_st.st_nlink != 1 {
            return Err(bad("File handle is not a single-link regular file"));
        }
        let mut entry_st = MaybeUninit::<libc::stat>::uninit();
        if unsafe {
            libc::fstatat(
                self.file.as_raw_fd(),
                c_name.as_ptr(),
                entry_st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        let entry_st = unsafe { entry_st.assume_init() };
        if (entry_st.st_mode & libc::S_IFMT) != libc::S_IFREG
            || entry_st.st_nlink != 1
            || entry_st.st_dev != fd_st.st_dev
            || entry_st.st_ino != fd_st.st_ino
        {
            return Err(bad("Directory entry changed since handle verification"));
        }
        Ok(())
    }

    pub fn publish_file(
        &self,
        file: &File,
        staging_name: &OsStr,
        final_name: &OsStr,
    ) -> io::Result<()> {
        validate_segment(staging_name)?;
        validate_segment(final_name)?;
        let src = to_cstring(staging_name)?;
        let dst = to_cstring(final_name)?;
        self.verify_entry_matches_handle(file, &src)?;
        let dir_fd = self.file.as_raw_fd();
        #[cfg(target_os = "macos")]
        {
            if unsafe {
                libc::renameatx_np(dir_fd, src.as_ptr(), dir_fd, dst.as_ptr(), libc::RENAME_EXCL)
            } != 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(target_os = "linux")]
        {
            // A crash between link and unlink would leave two names and break single-link checks.
            if unsafe {
                libc::renameat2(dir_fd, src.as_ptr(), dir_fd, dst.as_ptr(), libc::RENAME_NOREPLACE)
            } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            // Atomic non-overwriting publish via linkat + unlinkat
            if unsafe { libc::linkat(dir_fd, src.as_ptr(), dir_fd, dst.as_ptr(), 0) } != 0 {
                return Err(io::Error::last_os_error());
            }
            if unsafe { libc::unlinkat(dir_fd, src.as_ptr(), 0) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    pub fn delete_file(&self, file: &File, name: &OsStr) -> io::Result<()> {
        validate_segment(name)?;
        let c_name = to_cstring(name)?;
        self.verify_entry_matches_handle(file, &c_name)?;
        if unsafe { libc::unlinkat(self.file.as_raw_fd(), c_name.as_ptr(), 0) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

pub fn open_user_file(path: &Path, access: FileAccess) -> io::Result<(Arc<Directory>, File)> {
    let parent = path.parent().ok_or_else(|| bad("Missing parent directory"))?;
    let name = path.file_name().ok_or_else(|| bad("Missing file name"))?;
    let dir = Directory::open(parent)?;
    let file = dir.file(name, access)?;
    Ok((dir, file))
}
