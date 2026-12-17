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
    _parent: Option<Arc<Directory>>,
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
    if st.st_nlink > 1 {
        return Err(io::Error::other("Hard-linked files are not supported"));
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
        let mut current = Arc::new(Self {
            file: unsafe { File::from_raw_fd(root_fd) },
            path: PathBuf::from("/"),
            _parent: None,
        });
        for comp in path.components() {
            match comp {
                Component::RootDir => {}
                Component::CurDir => {}
                Component::Normal(seg) => {
                    validate_segment(seg)?;
                    current = current.child(seg, create)?;
                }
                _ => return Err(bad("Unsupported path component")),
            }
        }
        Ok(current)
    }

    pub fn child(self: &Arc<Self>, name: &OsStr, create: bool) -> io::Result<Arc<Self>> {
        validate_segment(name)?;
        let file = open_dir_at(self.file.as_raw_fd(), name, create)?;
        Ok(Arc::new(Self {
            file,
            path: self.path.join(name),
            _parent: Some(Arc::clone(self)),
        }))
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
        let (flags, perm) = match mode {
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
                0o644,
            ),
        };
        let fd = unsafe { libc::openat(self.file.as_raw_fd(), c_name.as_ptr(), flags, perm) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let st = fstat_raw(file.as_raw_fd())?;
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(bad("Target is not a regular file"));
        }
        if matches!(mode, FileAccess::Lock) {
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
        let mut out = Vec::new();
        loop {
            let dent = unsafe { libc::readdir(dir_ptr) };
            if dent.is_null() {
                break;
            }
            let name_bytes = unsafe { std::ffi::CStr::from_ptr((*dent).d_name.as_ptr()).to_bytes() };
            if name_bytes == b"." || name_bytes == b".." {
                continue;
            }
            let name = OsString::from_vec(name_bytes.to_vec());
            let d_type = unsafe { (*dent).d_type };
            let (is_dir, is_link) = match d_type {
                libc::DT_DIR => (true, false),
                libc::DT_REG => (false, false),
                libc::DT_LNK => (false, true),
                _ => {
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
                    (mode == libc::S_IFDIR, mode == libc::S_IFLNK)
                }
            };
            if is_link {
                continue;
            }
            if out.len() >= remaining {
                unsafe { libc::closedir(dir_ptr) };
                return Err(io::Error::other("Directory entry budget exceeded"));
            }
            out.push(Entry {
                name,
                directory: is_dir,
            });
        }
        unsafe { libc::closedir(dir_ptr) };
        Ok(out)
    }

    pub fn publish_file(
        &self,
        _file: &File,
        staging_name: &OsStr,
        final_name: &OsStr,
    ) -> io::Result<()> {
        validate_segment(staging_name)?;
        validate_segment(final_name)?;
        let src = to_cstring(staging_name)?;
        let dst = to_cstring(final_name)?;
        // Refuse to overwrite an existing destination file
        let mut st = MaybeUninit::<libc::stat>::uninit();
        if unsafe {
            libc::fstatat(
                self.file.as_raw_fd(),
                dst.as_ptr(),
                st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Destination file already exists",
            ));
        }
        if unsafe {
            libc::renameat(
                self.file.as_raw_fd(),
                src.as_ptr(),
                self.file.as_raw_fd(),
                dst.as_ptr(),
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn delete_file(&self, _file: &File, name: &OsStr) -> io::Result<()> {
        validate_segment(name)?;
        let c_name = to_cstring(name)?;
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
