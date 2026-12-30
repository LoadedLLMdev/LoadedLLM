// Remote paths must remain safe when a library moves between operating systems.
pub fn validate_portable_segment(s: &str) -> std::io::Result<()> {
    let base = s
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    let reserved = matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ["COM", "LPT"].iter().any(|prefix| {
        base.strip_prefix(prefix).is_some_and(|suffix| {
            (suffix.len() == 1 && suffix.bytes().all(|b| b.is_ascii_digit()))
                || matches!(suffix, "¹" | "²" | "³")
        })
    });
    if s.is_empty()
        || s.encode_utf16().count() > 255
        || s.starts_with(' ')
        || s.ends_with([' ', '.'])
        || s.chars()
            .any(|c| c.is_control() || r#"<>:"/\|?*"#.contains(c))
        || reserved
    {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "Unsafe portable path component"));
    }
    Ok(())
}

#[cfg(unix)]
#[path = "secure_fs_unix.rs"]
mod imp;
#[cfg(unix)]
pub use imp::*;

#[cfg(windows)]
pub use win::*;

#[cfg(windows)]
mod win {
use serde::{Deserialize, Serialize};
use std::{
    ffi::{OsStr, OsString},
    fs::{File, OpenOptions},
    io,
    mem::{offset_of, size_of, zeroed},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle},
    },
    path::{Component, Path, PathBuf, Prefix},
    ptr::{null, null_mut},
    sync::Arc,
};
use windows_sys::{
    Wdk::{
        Foundation::OBJECT_ATTRIBUTES,
        Storage::FileSystem::{
            FileRenameInformation, NtCreateFile, NtSetInformationFile, FILE_CREATE,
            FILE_DIRECTORY_FILE, FILE_NON_DIRECTORY_FILE, FILE_OPEN, FILE_OPEN_IF,
            FILE_RENAME_INFORMATION, FILE_SYNCHRONOUS_IO_NONALERT,
        },
    },
    Win32::{
        Foundation::{
            RtlNtStatusToDosError, ERROR_NO_MORE_FILES, OBJ_CASE_INSENSITIVE, OBJ_DONT_REPARSE,
            UNICODE_STRING,
        },
        Storage::FileSystem::*,
        System::WindowsProgramming::{DRIVE_CDROM, DRIVE_FIXED, DRIVE_RAMDISK, DRIVE_REMOVABLE},
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FileId {
    volume: u64,
    index: [u8; 16],
}

pub struct Directory {
    file: File,
    path: PathBuf,
    volume_path: Arc<Vec<u16>>,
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

pub fn validate_segment(name: &OsStr) -> io::Result<()> {
    super::validate_portable_segment(name.to_str().ok_or_else(|| bad("Unsupported Windows file name"))?)
}

// A relative open accepts exactly one component and never traverses a reparse point.
fn open_relative(
    parent: &File,
    name: &OsStr,
    access: u32,
    share: u32,
    disposition: u32,
    kind: u32,
) -> io::Result<File> {
    validate_segment(name)?;
    let mut name: Vec<u16> = name.encode_wide().collect();
    let length = (name.len() * 2) as u16;
    let object_name = UNICODE_STRING {
        Length: length,
        MaximumLength: length,
        Buffer: name.as_mut_ptr(),
    };
    let attributes = OBJECT_ATTRIBUTES {
        Length: size_of::<OBJECT_ATTRIBUTES>() as u32,
        RootDirectory: parent.as_raw_handle(),
        ObjectName: &object_name,
        Attributes: OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE,
        SecurityDescriptor: null_mut(),
        SecurityQualityOfService: null_mut(),
    };
    let mut handle = null_mut();
    let mut status_block = unsafe { zeroed() };
    // Both buffers and the parent handle remain valid through this synchronous call.
    let status = unsafe {
        NtCreateFile(
            &mut handle,
            access | SYNCHRONIZE,
            &attributes,
            &mut status_block,
            null(),
            FILE_ATTRIBUTE_NORMAL,
            share,
            disposition,
            kind | FILE_SYNCHRONOUS_IO_NONALERT,
            null(),
            0,
        )
    };
    if status < 0 {
        return Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(status) } as i32,
        ));
    }
    if handle.is_null() {
        return Err(io::Error::other("Windows returned no file handle"));
    }
    let file = unsafe { File::from_raw_handle(handle) };
    let info = file.metadata()?;
    if crate::model::is_reparse(&info)
        || (kind == FILE_DIRECTORY_FILE && !info.is_dir())
        || (kind == FILE_NON_DIRECTORY_FILE && !info.is_file())
    {
        return Err(bad("This path is not a plain local file or directory"));
    }
    Ok(file)
}

fn native_info(file: &File) -> io::Result<BY_HANDLE_FILE_INFORMATION> {
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

pub fn file_id(file: &File) -> io::Result<FileId> {
    let mut info = FILE_ID_INFO::default();
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&mut info as *mut FILE_ID_INFO).cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
    } != 0
    {
        return Ok(FileId {
            volume: info.VolumeSerialNumber,
            index: info.FileId.Identifier,
        });
    }
    let fallback = native_info(file)?;
    let mut index = [0; 16];
    index[..4].copy_from_slice(&fallback.nFileIndexLow.to_le_bytes());
    index[4..8].copy_from_slice(&fallback.nFileIndexHigh.to_le_bytes());
    if index == [0; 16] {
        return Err(bad("This volume does not provide stable file identities"));
    }
    Ok(FileId {
        volume: u64::from(fallback.dwVolumeSerialNumber),
        index,
    })
}

pub fn require_single_link(file: &File) -> io::Result<()> {
    if native_info(file)?.nNumberOfLinks != 1 {
        return Err(bad(
            "Files with multiple hard links are not accepted by this operation",
        ));
    }
    Ok(())
}

impl Directory {
    pub fn open(path: &Path) -> io::Result<Arc<Self>> {
        Self::walk(path, false)
    }

    pub fn create_tree(path: &Path) -> io::Result<Arc<Self>> {
        Self::walk(path, true)
    }

    fn walk(path: &Path, create: bool) -> io::Result<Arc<Self>> {
        let mut components = path.components();
        let letter = match components.next() {
            Some(Component::Prefix(p)) => match p.kind() {
                Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => letter.to_ascii_uppercase(),
                _ => return Err(bad("Choose a folder on a local Windows drive")),
            },
            _ => return Err(bad("Choose an absolute local folder path")),
        };
        if components.next() != Some(Component::RootDir) {
            return Err(bad("Choose an absolute local folder path"));
        }
        let drive = [u16::from(letter), b':' as u16, b'\\' as u16, 0];
        if !matches!(
            unsafe { GetDriveTypeW(drive.as_ptr()) },
            DRIVE_FIXED | DRIVE_REMOVABLE | DRIVE_CDROM | DRIVE_RAMDISK
        ) {
            return Err(bad(
                "Network, mapped, and unavailable drives are not supported",
            ));
        }
        let mut volume_path = vec![0u16; 64];
        if unsafe {
            GetVolumeNameForVolumeMountPointW(
                drive.as_ptr(),
                volume_path.as_mut_ptr(),
                volume_path.len() as u32,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        let end = volume_path
            .iter()
            .position(|&c| c == 0)
            .ok_or_else(|| bad("Invalid volume path"))?;
        let volume = PathBuf::from(OsString::from_wide(&volume_path[..end]));
        // Pin the volume GUID returned by Windows instead of reopening the drive letter.
        let file = OpenOptions::new()
            .access_mode(FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(volume)?;
        let meta = file.metadata()?;
        if !meta.is_dir() || crate::model::is_reparse(&meta) {
            return Err(bad("Invalid volume root"));
        }
        let mut directory = Arc::new(Self {
            file,
            path: PathBuf::from(format!(r"\\?\{}:\", char::from(letter))),
            volume_path: Arc::new(volume_path),
            _parent: None,
        });
        for component in components {
            let Component::Normal(name) = component else {
                return Err(bad("Invalid folder path"));
            };
            directory = directory.child(name, create)?;
        }
        Ok(directory)
    }

    pub fn child(self: &Arc<Self>, name: &OsStr, create: bool) -> io::Result<Arc<Self>> {
        let file = open_relative(
            &self.file,
            name,
            FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            if create { FILE_OPEN_IF } else { FILE_OPEN },
            FILE_DIRECTORY_FILE,
        )?;
        Ok(Arc::new(Self {
            file,
            path: self.path.join(name),
            volume_path: Arc::clone(&self.volume_path),
            _parent: Some(Arc::clone(self)),
        }))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn system_path(&self) -> PathBuf {
        let end = self
            .volume_path
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(self.volume_path.len());
        let mut path = PathBuf::from(OsString::from_wide(&self.volume_path[..end]));
        path.extend(self.path.components().skip(2).map(|part| part.as_os_str()));
        path
    }

    pub fn id(&self) -> io::Result<FileId> {
        file_id(&self.file)
    }

    pub fn file(&self, name: &OsStr, mode: FileAccess) -> io::Result<File> {
        let write = FILE_GENERIC_READ | FILE_GENERIC_WRITE;
        let (access, share, disposition) = match mode {
            FileAccess::Read => (FILE_GENERIC_READ, FILE_SHARE_READ, FILE_OPEN),
            FileAccess::Delete => (FILE_GENERIC_READ | DELETE, 0, FILE_OPEN),
            FileAccess::Create => (write, 0, FILE_CREATE),
            FileAccess::CreateStage => (write | DELETE, 0, FILE_CREATE),
            FileAccess::ResumeStage => (write | DELETE, 0, FILE_OPEN),
            FileAccess::Lock => (write, 0, FILE_OPEN_IF),
        };
        let file = open_relative(
            &self.file,
            name,
            access,
            share,
            disposition,
            FILE_NON_DIRECTORY_FILE,
        )?;
        require_single_link(&file)?;
        Ok(file)
    }

    pub fn space(&self) -> io::Result<(u64, u64)> {
        let (mut available, mut total) = (0, 0);
        if unsafe {
            GetDiskFreeSpaceExW(
                self.volume_path.as_ptr(),
                &mut available,
                &mut total,
                null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok((available, total))
    }

    pub fn entries(&self, remaining: usize) -> io::Result<Vec<Entry>> {
        let mut entries = Vec::new();
        let mut raw_seen = 0usize;
        let max_raw = remaining.saturating_mul(4).max(1024);
        let mut words = vec![0u64; 8192];
        let bytes = (words.len() * 8) as u32;
        let mut kind = FileFullDirectoryRestartInfo;
        loop {
            if unsafe {
                GetFileInformationByHandleEx(
                    self.file.as_raw_handle(),
                    kind,
                    words.as_mut_ptr().cast(),
                    bytes,
                )
            } == 0
            {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(ERROR_NO_MORE_FILES as i32) {
                    return Ok(entries);
                }
                return Err(error);
            }
            kind = FileFullDirectoryInfo;
            let buffer =
                unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes as usize) };
            let mut offset = 0usize;
            loop {
                let name_at = offset + offset_of!(FILE_FULL_DIR_INFO, FileName);
                if name_at > buffer.len() {
                    return Err(bad("Invalid directory record"));
                }
                let rec = unsafe { buffer.as_ptr().add(offset).cast::<FILE_FULL_DIR_INFO>() };
                // Read only fields in the fixed prefix. FileName has a variable width.
                let attrs = unsafe { std::ptr::addr_of!((*rec).FileAttributes).read_unaligned() };
                let next =
                    unsafe { std::ptr::addr_of!((*rec).NextEntryOffset).read_unaligned() } as usize;
                let length =
                    unsafe { std::ptr::addr_of!((*rec).FileNameLength).read_unaligned() } as usize;
                if length == 0
                    || length % 2 != 0
                    || length > 510
                    || name_at.checked_add(length).is_none_or(|end| end > buffer.len())
                    || (next != 0
                        && (next < name_at - offset + length
                            || offset.checked_add(next).is_none_or(|end| end > buffer.len())))
                {
                    return Err(bad("Invalid directory entry length"));
                }
                raw_seen += 1;
                if raw_seen > max_raw {
                    return Err(io::Error::other("Directory entry budget exceeded"));
                }
                if attrs & FILE_ATTRIBUTE_REPARSE_POINT == 0 {
                    let wide: Vec<u16> = buffer[name_at..name_at + length]
                        .chunks_exact(2)
                        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                        .collect();
                    let name = OsString::from_wide(&wide);
                    if validate_segment(&name).is_ok() {
                        if entries.len() == remaining {
                            return Err(io::Error::other("Directory entry budget exceeded"));
                        }
                        entries.push(Entry {
                            name,
                            directory: attrs & FILE_ATTRIBUTE_DIRECTORY != 0,
                        });
                    }
                }
                if next == 0 {
                    break;
                }
                offset += next;
            }
        }
    }

    pub fn publish_file(
        &self,
        file: &File,
        _staging_name: &OsStr,
        final_name: &OsStr,
    ) -> io::Result<()> {
        publish_in_place(file, final_name)
    }

    pub fn delete_file(&self, file: &File, _name: &OsStr) -> io::Result<()> {
        delete(file)
    }

    pub fn restrict_private(&self) -> io::Result<()> {
        Ok(())
    }
}

pub fn publish_in_place(file: &File, name: &OsStr) -> io::Result<()> {
    validate_segment(name)?;
    require_single_link(file)?;
    let name: Vec<u16> = name.encode_wide().collect();
    let bytes = size_of::<FILE_RENAME_INFORMATION>() + name.len() * 2;
    let mut storage = vec![0usize; bytes.div_ceil(size_of::<usize>())];
    let base = storage.as_mut_ptr().cast::<u8>();
    let info = base.cast::<FILE_RENAME_INFORMATION>();
    unsafe {
        std::ptr::addr_of_mut!((*info).FileNameLength).write((name.len() * 2) as u32);
        let dst = base
            .add(offset_of!(FILE_RENAME_INFORMATION, FileName))
            .cast::<u16>();
        std::ptr::copy_nonoverlapping(name.as_ptr(), dst, name.len());
    }
    // A single name with a null RootDirectory renames the open file in its present directory.
    // ReplaceIfExists is zero, so another file can never be replaced.
    let mut status_block = unsafe { zeroed() };
    let status = unsafe {
        NtSetInformationFile(
            file.as_raw_handle(),
            &mut status_block,
            info.cast(),
            bytes as u32,
            FileRenameInformation,
        )
    };
    if status < 0 {
        return Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(status) } as i32,
        ));
    }
    Ok(())
}

pub fn delete(file: &File) -> io::Result<()> {
    require_single_link(file)?;
    let info = FILE_DISPOSITION_INFO { DeleteFile: true };
    if unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfo,
            (&info as *const FILE_DISPOSITION_INFO).cast(),
            size_of::<FILE_DISPOSITION_INFO>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn open_user_file(path: &Path, access: FileAccess) -> io::Result<(Arc<Directory>, File)> {
    let folder = Directory::open(path.parent().ok_or_else(|| bad("Missing parent folder"))?)?;
    let file = folder.file(
        path.file_name().ok_or_else(|| bad("Missing file name"))?,
        access,
    )?;
    Ok((folder, file))
}
}
