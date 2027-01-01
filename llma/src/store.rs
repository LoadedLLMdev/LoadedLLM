use crate::codecs::{compress_best, compress_standalone, decompress_chunk, TensorSketch};
use crate::format::{
    hex_decode, hex_encode, hex_to_hash32, sanitize_rel_path, validate_manifest,
    validate_path_component, ArchivedFile, ChunkHeader, CodecId, CompressionMode, ModelManifest,
    SegmentRef, TensorDtype, CHUNK_HEADER_LEN, DEFAULT_CHUNK_BYTES, EXPORT_MAGIC, INLINE_THRESHOLD,
    MAX_MANIFEST_BYTES,
};
use crate::parsers::{detect_format, plan_file_spans};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(test)]
pub(crate) mod test_faults {
    use std::collections::HashMap;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    #[derive(Clone, Debug, Default)]
    pub(crate) struct StoreFaults {
        pub pack_target_bytes: Option<u64>,
        pub max_index_bytes: Option<u64>,
        pub fail_append_after: Option<usize>,
        pub append_count: usize,
        pub fail_seal: bool,
        pub fail_reader_after: Option<usize>,
        pub reader_count: usize,
        pub fail_worker_after: Option<usize>,
        pub worker_count: usize,
    }

    fn map() -> &'static Mutex<HashMap<PathBuf, StoreFaults>> {
        static MAP: OnceLock<Mutex<HashMap<PathBuf, StoreFaults>>> = OnceLock::new();
        MAP.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(crate) struct FaultGuard {
        root: PathBuf,
    }

    impl Drop for FaultGuard {
        fn drop(&mut self) {
            if let Ok(mut m) = map().lock() {
                m.remove(&self.root);
            }
        }
    }

    pub(crate) fn install(root: &Path, faults: StoreFaults) -> FaultGuard {
        let key = root.to_path_buf();
        map().lock().unwrap().insert(key.clone(), faults);
        FaultGuard { root: key }
    }

    pub(crate) fn pack_target_bytes(root: &Path, default: u64) -> u64 {
        map()
            .lock()
            .ok()
            .and_then(|m| m.get(root).and_then(|f| f.pack_target_bytes))
            .unwrap_or(default)
    }

    pub(crate) fn max_index_bytes(root: &Path, default: u64) -> u64 {
        map()
            .lock()
            .ok()
            .and_then(|m| m.get(root).and_then(|f| f.max_index_bytes))
            .unwrap_or(default)
    }

    pub(crate) fn check_append(root: &Path) -> io::Result<()> {
        let Ok(mut m) = map().lock() else {
            return Ok(());
        };
        if let Some(f) = m.get_mut(root) {
            if let Some(limit) = f.fail_append_after {
                let idx = f.append_count;
                f.append_count += 1;
                if idx >= limit {
                    return Err(io::Error::new(
                        io::ErrorKind::StorageFull,
                        "Simulated disk full during packfile append",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn check_seal(root: &Path) -> io::Result<()> {
        let Ok(m) = map().lock() else {
            return Ok(());
        };
        if m.get(root).is_some_and(|f| f.fail_seal) {
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                "Simulated disk full during packfile seal",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_reader(root: &Path) -> io::Result<()> {
        let Ok(mut m) = map().lock() else {
            return Ok(());
        };
        if let Some(f) = m.get_mut(root) {
            if let Some(limit) = f.fail_reader_after {
                let idx = f.reader_count;
                f.reader_count += 1;
                if idx >= limit {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "Simulated disk read failure",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn check_worker(root: &Path) -> io::Result<()> {
        let Ok(mut m) = map().lock() else {
            return Ok(());
        };
        if let Some(f) = m.get_mut(root) {
            if let Some(limit) = f.fail_worker_after {
                let idx = f.worker_count;
                f.worker_count += 1;
                if idx >= limit {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Simulated compression worker failure",
                    ));
                }
            }
        }
        Ok(())
    }
}

struct AbortFlagGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl AbortFlagGuard {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AbortFlagGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

struct DecodeStopGuard {
    abort: Arc<AtomicBool>,
    gate: Arc<(Mutex<(usize, bool)>, Condvar)>,
}

impl DecodeStopGuard {
    fn signal(&self) {
        self.abort.store(true, Ordering::Release);
        let (lock, cvar) = &*self.gate;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = true;
        cvar.notify_all();
    }
}

impl Drop for DecodeStopGuard {
    fn drop(&mut self) {
        self.signal();
    }
}

const MAX_IMPORT_EXPANSION_RATIO: u64 = 256;
const MIN_EXPANSION_CHECK_BYTES: u64 = 512 * 1024 * 1024;
const MAX_INDEX_BYTES: u64 = 128 * 1024 * 1024;
const INDEX_WARN_RATIO: f64 = 0.80;
const INDEX_REFUSE_RATIO: f64 = 0.9375; // 120 MiB of 128 MiB: reserves 8 MiB headroom for GC/deletion
const MAX_SKETCH_ENTRIES: usize = 200_000;
const EST_PACK_INDEX_ENTRY_BYTES: u64 = 260;
const MAX_PACK_RECORD_LEN: u64 = (crate::format::MAX_CHUNK_BYTES + 2 * 1024 * 1024) as u64;

fn read_bounded_file(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let f = File::open(path)?;
    let mut buf = Vec::new();
    f.take(limit + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("File exceeds size cap: {}", path.display()),
        ));
    }
    Ok(buf)
}

#[cfg(windows)]
fn move_file_ex(src: &Path, dst: &Path, flags: u32) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }
    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(Some(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(Some(0)).collect();
    let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), flags) };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn atomic_replace(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        // MOVEFILE_REPLACE_EXISTING (0x1) | MOVEFILE_WRITE_THROUGH (0x8)
        // Retry briefly on transient Windows sharing/access violations from concurrent readers.
        let mut last_err = None;
        for attempt in 0..10 {
            match move_file_ex(src, dst, 0x1 | 0x8) {
                Ok(()) => return Ok(()),
                Err(e)
                    if matches!(e.raw_os_error(), Some(5) | Some(32))
                        && attempt < 9 =>
                {
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap())
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
    }
}

fn non_replacing_publish(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        // MOVEFILE_WRITE_THROUGH (0x8) without MOVEFILE_REPLACE_EXISTING refuses overwrite
        move_file_ex(src, dst, 0x8)
    }
    #[cfg(target_os = "macos")]
    {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        extern "C" {
            fn renamex_np(from: *const std::ffi::c_char, to: *const std::ffi::c_char, flags: u32) -> i32;
        }
        let from = CString::new(src.as_os_str().as_bytes())?;
        let to = CString::new(dst.as_os_str().as_bytes())?;
        const RENAME_EXCL: u32 = 4;
        if unsafe { renamex_np(from.as_ptr(), to.as_ptr(), RENAME_EXCL) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let from = CString::new(src.as_os_str().as_bytes())?;
        let to = CString::new(dst.as_os_str().as_bytes())?;
        // Publish a complete restore in one operation, even if another writer
        // creates the destination between preflight and this call.
        if unsafe {
            libc::renameat2(
                libc::AT_FDCWD, from.as_ptr(), libc::AT_FDCWD, to.as_ptr(), libc::RENAME_NOREPLACE,
            )
        } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    {
        fs::hard_link(src, dst)?;
        let _ = fs::remove_file(src);
        Ok(())
    }
}

fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 { return true; }
    }
    meta.file_type().is_symlink()
}

fn ensure_plain_dir(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if linked(&meta) || !meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Refusing linked archive directory"));
    }
    Ok(())
}

fn create_dir_no_symlink(base: &Path, rel_parent: &Path) -> io::Result<()> {
    let base_meta = fs::symlink_metadata(base)?;
    if linked(&base_meta) || !base_meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Refusing symlink or non-directory destination: {}", base.display()),
        ));
    }
    let mut cur = base.to_path_buf();
    for comp in rel_parent.components() {
        let std::path::Component::Normal(part) = comp else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid path component in restore destination",
            ));
        };
        cur.push(part);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if linked(&meta) || !meta.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Refusing symlink or non-directory component: {}", cur.display()),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&cur)?;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const PACK_TARGET_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB per packfile (1 fsync + 1 Defender scan per 256 MiB)
const PACK_WRITE_BUF: usize = 4 * 1024 * 1024; // 4 MiB sequential NVMe write buffer

/// Input specification for archiving one logical model (single file, multi-shard files, or folder).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveInput {
    pub model_id: String,
    pub title: String,
    pub source_root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    /// Pairs of `(absolute_path, relative_path_inside_model)`.
    pub files: Vec<(PathBuf, String)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProgressEvent {
    pub stage: String, // "scanning" | "compressing" | "verifying" | "restoring" | "committing" | "done"
    pub model_title: String,
    pub current_file: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub compressed_so_far: u64,
    pub deduped_so_far: u64,
    pub delta_chunks_so_far: u64,
    pub speed_bps: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EstimateModelResult {
    pub model_id: String,
    pub title: String,
    pub original_bytes: u64,
    pub estimated_stored_bytes: u64,
    pub estimated_saved_bytes: u64,
    pub estimated_savings_pct: f64,
    pub primary_dtype: String,
    pub detected_base: Option<String>,
    pub low_savings_warning: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EstimateSummary {
    pub models: Vec<EstimateModelResult>,
    pub total_original_bytes: u64,
    pub total_estimated_stored_bytes: u64,
    pub total_estimated_saved_bytes: u64,
    pub total_savings_pct: f64,
    pub warning: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchivedModelInfo {
    pub model_id: String,
    pub title: String,
    pub created_utc: u64,
    pub source_root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    pub mode: CompressionMode,
    pub original_bytes: u64,
    pub referenced_physical_bytes: u64,
    pub exclusive_physical_bytes: u64,
    pub deduped_bytes: u64,
    pub delta_chunks: u64,
    pub total_chunks: u64,
    pub base_models: Vec<String>,
    pub shared_with_models: Vec<String>,
    pub verified_sha256: bool,
    pub file_count: usize,
    pub files: Vec<ArchivedFileInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchivedFileInfo {
    pub rel_path: String,
    pub original_path: String,
    pub format: String,
    pub byte_len: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoreSummary {
    pub store_path: String,
    pub model_count: usize,
    pub total_logical_bytes: u64,
    pub total_physical_bytes: u64,
    pub total_saved_bytes: u64,
    pub savings_pct: f64,
    pub live_blob_count: usize,
    pub models: Vec<ArchivedModelInfo>,
    #[serde(default)]
    pub index_usage_pct: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_warning: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeletePreview {
    pub model_id: String,
    pub title: String,
    pub reclaimable_bytes: u64,
    pub kept_shared_bytes: u64,
    pub shared_with_models: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchiveStats {
    pub model_id: String,
    pub title: String,
    pub original_bytes: u64,
    pub new_physical_bytes: u64,
    pub referenced_physical_bytes: u64,
    pub deduped_bytes: u64,
    pub delta_chunks: u64,
    pub total_chunks: u64,
    pub compress_ms: u64,
    pub verify_ms: u64,
    pub verified_sha256: bool,
    pub base_models: Vec<String>,
    pub original_paths: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SketchEntry {
    blob_id: String,
    model_id: String,
    dtype: TensorDtype,
    uncompressed_len: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tensor_name: Option<String>,
    #[serde(default)]
    chunk_index: u32,
    sketch: TensorSketch,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SketchIndex {
    version: u32,
    entries: Vec<SketchEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PackLoc {
    pack: String,
    offset: u64,
    len: u64,
    codec: CodecId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base_blob_id: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PackIndex {
    version: u32,
    blobs: HashMap<String, PackLoc>,
}

/// Scoped pool of open `.llmp` packfile handles so parallel workers avoid repeated Windows
/// `CreateFile` / Defender scan overhead, while dropping ALL handles cleanly when done.
struct PackHandlePool {
    packs_dir: PathBuf,
    handles: Mutex<HashMap<String, Vec<File>>>,
}

impl PackHandlePool {
    fn new(packs_dir: PathBuf) -> Self {
        Self {
            packs_dir,
            handles: Mutex::new(HashMap::new()),
        }
    }

    fn read_slice(&self, pack_name: &str, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut file = {
            let mut map = self.handles.lock().unwrap();
            map.get_mut(pack_name).and_then(|v| v.pop())
        };
        if file.is_none() {
            validate_path_component(pack_name)?;
            file = Some(File::open(self.packs_dir.join(pack_name))?);
        }
        let mut f = file.unwrap();
        let res = (|| -> io::Result<Vec<u8>> {
            f.seek(SeekFrom::Start(offset))?;
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf)?;
            Ok(buf)
        })();
        let mut map = self.handles.lock().unwrap();
        map.entry(pack_name.to_owned()).or_default().push(f);
        res
    }
}

struct PackCommitGuard {
    sealed_packs: Vec<PathBuf>,
    committed: bool,
}

impl PackCommitGuard {
    fn disarm(&mut self) {
        self.committed = true;
    }
}

impl Drop for PackCommitGuard {
    fn drop(&mut self) {
        if !self.committed {
            for p in &self.sealed_packs {
                let _ = fs::remove_file(p);
            }
        }
    }
}

/// Append-only staged 256 MiB packfile writer: batches sequential chunk writes in 4 MiB buffers,
/// calls `sync_all()` ONCE per 256 MiB packfile, and atomically renames into `packs/`.
struct PackWriter {
    #[cfg(test)]
    store_root: PathBuf,
    staging_dir: PathBuf,
    packs_dir: PathBuf,
    target_bytes: u64,
    cur_pack_name: Option<String>,
    cur_tmp_path: Option<PathBuf>,
    cur_writer: Option<BufWriter<File>>,
    cur_offset: u64,
    written_locs: HashMap<String, PackLoc>,
    sealed_packs: Vec<PathBuf>,
    finished: bool,
}

impl PackWriter {
    fn new(root: &Path) -> io::Result<Self> {
        let staging_dir = root.join(".staging");
        let packs_dir = root.join("packs");
        if !staging_dir.is_dir() {
            fs::create_dir_all(&staging_dir)?;
        }
        if !packs_dir.is_dir() {
            fs::create_dir_all(&packs_dir)?;
        }
        #[cfg(test)]
        let target_bytes = test_faults::pack_target_bytes(root, PACK_TARGET_BYTES);
        #[cfg(not(test))]
        let target_bytes = PACK_TARGET_BYTES;
        Ok(Self {
            #[cfg(test)]
            store_root: root.to_path_buf(),
            staging_dir,
            packs_dir,
            target_bytes,
            cur_pack_name: None,
            cur_tmp_path: None,
            cur_writer: None,
            cur_offset: 0,
            written_locs: HashMap::new(),
            sealed_packs: Vec::new(),
            finished: false,
        })
    }

    fn ensure_open(&mut self) -> io::Result<()> {
        if self.cur_writer.is_some() {
            return Ok(());
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let pack_name = format!("pack-{}-{nanos}-{seq}.llmp", std::process::id());
        let tmp_path = self.staging_dir.join(format!("{pack_name}.tmp"));
        let file = File::create_new(&tmp_path)?;
        self.cur_pack_name = Some(pack_name);
        self.cur_tmp_path = Some(tmp_path);
        self.cur_writer = Some(BufWriter::with_capacity(PACK_WRITE_BUF, file));
        self.cur_offset = 0;
        Ok(())
    }

    fn append_blob(
        &mut self,
        blob_id: &str,
        header: &ChunkHeader,
        payload: &[u8],
    ) -> io::Result<PackLoc> {
        #[cfg(test)]
        test_faults::check_append(&self.store_root)?;

        let record_len = (CHUNK_HEADER_LEN + payload.len()) as u64;
        if self.cur_writer.is_some()
            && self.cur_offset > 0
            && self.cur_offset + record_len > self.target_bytes
        {
            self.seal_current_pack()?;
        }
        self.ensure_open()?;

        let offset = self.cur_offset;
        let writer = self.cur_writer.as_mut().unwrap();
        writer.write_all(&header.encode())?;
        writer.write_all(payload)?;
        self.cur_offset += record_len;

        let loc = PackLoc {
            pack: self.cur_pack_name.clone().unwrap(),
            offset,
            len: record_len,
            codec: header.codec,
            base_blob_id: header.has_base.then(|| hex_encode(&header.base_blake3)),
        };
        self.written_locs.insert(blob_id.to_owned(), loc.clone());

        if self.cur_offset >= self.target_bytes {
            self.seal_current_pack()?;
        }
        Ok(loc)
    }

    fn seal_current_pack(&mut self) -> io::Result<()> {
        let Some(mut writer) = self.cur_writer.take() else {
            return Ok(());
        };
        let pack_name = self.cur_pack_name.take().unwrap();
        let tmp_path = self.cur_tmp_path.take().unwrap();
        self.cur_offset = 0;

        let sync_res: io::Result<()> = (|| {
            #[cfg(test)]
            test_faults::check_seal(&self.store_root)?;
            writer.flush()?;
            let file = writer.into_inner().map_err(|e| e.into_error())?;
            file.sync_all()?;
            drop(file);
            Ok(())
        })();
        if let Err(e) = sync_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        let final_path = self.packs_dir.join(&pack_name);
        if let Err(e) = non_replacing_publish(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(io::Error::new(
                e.kind(),
                format!("Failed to commit packfile {}: {e}", final_path.display()),
            ));
        }
        self.sealed_packs.push(final_path);
        Ok(())
    }

    fn finish(mut self) -> io::Result<(HashMap<String, PackLoc>, PackCommitGuard)> {
        if let Err(e) = self.seal_current_pack() {
            self.cleanup_uncommitted();
            return Err(e);
        }
        self.finished = true;
        let written = std::mem::take(&mut self.written_locs);
        let sealed = std::mem::take(&mut self.sealed_packs);
        Ok((
            written,
            PackCommitGuard {
                sealed_packs: sealed,
                committed: false,
            },
        ))
    }

    fn cleanup_uncommitted(&mut self) {
        self.cur_writer.take();
        if let Some(tmp) = self.cur_tmp_path.take() {
            let _ = fs::remove_file(tmp);
        }
        for sealed in self.sealed_packs.drain(..) {
            let _ = fs::remove_file(sealed);
        }
    }

    fn abort(mut self) {
        self.finished = true;
        self.cleanup_uncommitted();
    }
}

impl Drop for PackWriter {
    fn drop(&mut self) {
        if !self.finished {
            self.cleanup_uncommitted();
        }
    }
}

fn now_utc() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn normalize_tensor_name(name: &str) -> String {
    let s = name.trim();
    for prefix in ["base_model.model.", "model.", "transformer."] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return rest.to_owned();
        }
    }
    s.to_owned()
}

pub struct PackStore {
    root: PathBuf,
}

impl PackStore {
    pub fn open(root: impl AsRef<Path>) -> io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        for sub in ["blobs", "packs", "manifests", ".staging"] {
            let d = root.join(sub);
            if !d.is_dir() {
                fs::create_dir_all(&d)?;
            }
            ensure_plain_dir(&d)?;
        }
        // NOTE: Never wipe `.staging` on open() — concurrent UI polls call open() while an
        // archive job is writing staged packfiles. Stale staging files are swept safely by gc().
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn clean_staging(&self) {
        let staging = self.root.join(".staging");
        let now = SystemTime::now();
        if let Ok(entries) = fs::read_dir(&staging) {
            for entry in entries.flatten() {
                let Ok(ft) = entry.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                let p = entry.path();
                let recent = fs::symlink_metadata(&p)
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| now.duration_since(t).ok())
                    .is_some_and(|age| age.as_secs() < 60);
                if recent {
                    continue;
                }
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if ft.is_file() && ((name.starts_with("pack-") && name.ends_with(".llmp.tmp"))
                    || (name.starts_with("tmp-") && name.ends_with(".part"))) {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }

    fn blob_path(&self, blob_id: &str) -> io::Result<PathBuf> {
        if blob_id.len() != 64
            || !blob_id
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid blob id: {blob_id:?}"),
            ));
        }
        Ok(self
            .root
            .join("blobs")
            .join(&blob_id[..2])
            .join(format!("{blob_id}.llmc")))
    }

    fn manifest_path(&self, model_id: &str) -> io::Result<PathBuf> {
        validate_path_component(model_id)?;
        Ok(self
            .root
            .join("manifests")
            .join(format!("{model_id}.json")))
    }

    fn sketch_index_path(&self) -> PathBuf {
        self.root.join("sketch_index.json")
    }

    fn pack_index_path(&self) -> PathBuf {
        self.root.join("pack_index.json")
    }

    fn load_sketch_index(&self) -> SketchIndex {
        let Ok(bytes) = read_bounded_file(&self.sketch_index_path(), MAX_INDEX_BYTES) else {
            return SketchIndex {
                version: 1,
                entries: Vec::new(),
            };
        };
        serde_json::from_slice(&bytes).unwrap_or(SketchIndex {
            version: 1,
            entries: Vec::new(),
        })
    }

    fn effective_max_index_bytes(&self) -> u64 {
        #[cfg(test)]
        {
            test_faults::max_index_bytes(&self.root, MAX_INDEX_BYTES)
        }
        #[cfg(not(test))]
        {
            MAX_INDEX_BYTES
        }
    }

    fn index_refuse_bytes(&self) -> u64 {
        ((self.effective_max_index_bytes() as f64) * INDEX_REFUSE_RATIO) as u64
    }

    fn current_pack_index_bytes(&self) -> u64 {
        fs::metadata(self.pack_index_path())
            .map(|m| m.len())
            .unwrap_or(0)
    }

    fn check_pack_index_capacity(&self, estimated_new_chunks: u64) -> io::Result<()> {
        let cap = self.effective_max_index_bytes();
        let refuse = self.index_refuse_bytes();
        let current = self.current_pack_index_bytes();
        let projected = current.saturating_add(estimated_new_chunks.saturating_mul(EST_PACK_INDEX_ENTRY_BYTES));
        if projected > refuse {
            let pct = if cap > 0 {
                (current as f64 / cap as f64) * 100.0
            } else {
                100.0
            };
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                format!(
                    "Archive pack index is at {:.1}% of its {:.1} MiB safety cap ({} projected bytes > {} limit). Delete old archives or create a second archive store folder before adding more models.",
                    pct,
                    cap as f64 / (1024.0 * 1024.0),
                    projected,
                    refuse
                ),
            ));
        }
        Ok(())
    }

    fn save_sketch_index(&self, index: &SketchIndex) -> io::Result<()> {
        let max_bytes = self.effective_max_index_bytes();
        let mut bounded = index.clone();
        if bounded.entries.len() > MAX_SKETCH_ENTRIES {
            let drop_n = bounded.entries.len() - MAX_SKETCH_ENTRIES;
            bounded.entries.drain(0..drop_n);
        }
        let mut data = serde_json::to_vec(&bounded)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        while data.len() as u64 > max_bytes && !bounded.entries.is_empty() {
            let drop_n = (bounded.entries.len() / 4).max(1);
            bounded.entries.drain(0..drop_n);
            data = serde_json::to_vec(&bounded)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }
        self.atomic_write(&self.sketch_index_path(), &data)
    }

    fn lock_exclusive(&self) -> io::Result<File> {
        let lock_path = self.root.join(".store.lock");
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        file.lock()?;
        Ok(file)
    }

    fn lock_shared(&self) -> io::Result<File> {
        let lock_path = self.root.join(".store.lock");
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        file.lock_shared()?;
        Ok(file)
    }

    fn has_packfiles(&self) -> io::Result<bool> {
        let packs_dir = self.root.join("packs");
        let entries = match fs::read_dir(&packs_dir) {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        for entry in entries {
            let entry = entry?;
            if entry.path().extension().and_then(|e| e.to_str()) == Some("llmp") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn load_pack_index(&self) -> io::Result<PackIndex> {
        self.load_pack_index_checked(false)
    }

    fn load_pack_index_checked(&self, allow_unindexed_packs: bool) -> io::Result<PackIndex> {
        match read_bounded_file(&self.pack_index_path(), self.effective_max_index_bytes()) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Corrupt pack_index.json (refusing empty fallback): {e}"),
                )
            }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if !allow_unindexed_packs && self.has_packfiles()? {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "pack_index.json is missing while .llmp packfiles exist",
                    ));
                }
                Ok(PackIndex {
                    version: 1,
                    blobs: HashMap::new(),
                })
            }
            Err(e) => Err(e),
        }
    }

    fn save_pack_index(&self, index: &PackIndex) -> io::Result<()> {
        let cap = self.effective_max_index_bytes();
        let data = serde_json::to_vec(index)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if data.len() as u64 > cap {
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                format!(
                    "Refusing to write pack_index.json ({} bytes) exceeding {:.1} MiB safety cap; existing store remains readable.",
                    data.len(),
                    cap as f64 / (1024.0 * 1024.0)
                ),
            ));
        }
        self.atomic_write(&self.pack_index_path(), &data)
    }

    fn atomic_write(&self, target: &Path, data: &[u8]) -> io::Result<()> {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if target.parent() == Some(self.root.join("manifests").as_path()) && data.len() > MAX_MANIFEST_BYTES as usize {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Archive manifest exceeds the readable size limit"));
        }
        let staging_dir = self.root.join(".staging");
        if !staging_dir.is_dir() {
            fs::create_dir_all(&staging_dir)?;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            "tmp-{}-{}-{seq}.part",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let tmp = staging_dir.join(tmp_name);
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)?;
            if let Err(e) = f.write_all(data).and_then(|_| f.sync_all()) {
                drop(f);
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
        }
        if let Err(e) = atomic_replace(&tmp, target) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }

    /// Read raw framed `[ChunkHeader + payload]` bytes for a blob from either `packs/` or legacy `blobs/`.
    fn read_raw_record(
        &self,
        blob_id: &str,
        pack_index: &PackIndex,
        pool: &PackHandlePool,
    ) -> io::Result<Vec<u8>> {
        if let Some(loc) = pack_index.blobs.get(blob_id) {
            if loc.len < CHUNK_HEADER_LEN as u64 || loc.len > MAX_PACK_RECORD_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Pack record length out of bounds for {blob_id}"),
                ));
            }
            return pool.read_slice(&loc.pack, loc.offset, loc.len as usize);
        }
        let path = self.blob_path(blob_id)?;
        fs::read(&path)
    }

    /// Check whether a blob already exists (either in `pack_index` or valid loose `.llmc` file).
    fn lookup_existing_blob(
        &self,
        blob_id: &str,
        raw_hash: &[u8; 32],
        pack_index: &PackIndex,
    ) -> Option<(u64, CodecId, Option<String>)> {
        if let Some(loc) = pack_index.blobs.get(blob_id) {
            return Some((loc.len, loc.codec, loc.base_blob_id.clone()));
        }
        let blob_p = self.blob_path(blob_id).ok()?;
        if !blob_p.exists() {
            return None;
        }
        if let Ok(mut bf) = File::open(&blob_p) {
            let mut hbuf = [0u8; CHUNK_HEADER_LEN];
            if bf.read_exact(&mut hbuf).is_ok() {
                if let Ok(hdr) = ChunkHeader::decode(&hbuf) {
                    if let Ok(meta) = bf.metadata() {
                        let expected_disk = CHUNK_HEADER_LEN as u64 + u64::from(hdr.payload_len);
                        if hdr.raw_blake3 == *raw_hash && meta.len() == expected_disk {
                            let base_blob_id = hdr.has_base.then(|| hex_encode(&hdr.base_blake3));
                            return Some((meta.len(), hdr.codec, base_blob_id));
                        }
                    }
                }
            }
        }
        // Truncated/corrupt loose artifact from a prior crash — remove so we rewrite cleanly
        let _ = fs::remove_file(&blob_p);
        None
    }

    /// Read and decode a single blob from disk (supports both packfiles & legacy loose blobs),
    /// enforcing `delta_depth <= 1` and verifying BLAKE3.
    pub fn read_blob(&self, blob_id: &str) -> io::Result<Vec<u8>> {
        let _shared = self.lock_shared()?;
        let pack_index = self.load_pack_index()?;
        let pool = PackHandlePool::new(self.root.join("packs"));
        self.read_blob_cached(blob_id, &pack_index, &pool, 0, None)
    }

    fn read_blob_cached(
        &self,
        blob_id: &str,
        pack_index: &PackIndex,
        pool: &PackHandlePool,
        depth: u8,
        expected: Option<(CodecId, u32, Option<&str>)>,
    ) -> io::Result<Vec<u8>> {
        if depth > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Delta chain depth exceeded safety limit (max 1)",
            ));
        }
        let record = self.read_raw_record(blob_id, pack_index, pool)?;
        if record.len() < CHUNK_HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("Truncated blob record for {blob_id}"),
            ));
        }
        let hdr = ChunkHeader::decode(&record[..CHUNK_HEADER_LEN])?;
        let expected_hash = hex_to_hash32(blob_id)?;
        if hdr.raw_blake3 != expected_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Blob header hash mismatch for {blob_id}"),
            ));
        }
        if let Some((exp_codec, exp_len, exp_base)) = expected {
            let hdr_base = hdr.has_base.then(|| hex_encode(&hdr.base_blake3));
            if hdr.codec != exp_codec
                || hdr.uncompressed_len != exp_len
                || hdr_base.as_deref() != exp_base
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Blob header metadata does not match manifest for {blob_id}"),
                ));
            }
        }
        let payload_end = CHUNK_HEADER_LEN + hdr.payload_len as usize;
        if record.len() < payload_end {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("Truncated blob payload for {blob_id}"),
            ));
        }
        let payload = &record[CHUNK_HEADER_LEN..payload_end];
        let base_bytes = if hdr.has_base {
            let base_id = hex_encode(&hdr.base_blake3);
            if base_id == blob_id {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Self-referential delta blob",
                ));
            }
            Some(self.read_blob_cached(&base_id, pack_index, pool, depth + 1, None)?)
        } else {
            None
        };
        let raw = decompress_chunk(
            hdr.codec,
            payload,
            hdr.uncompressed_len as usize,
            base_bytes.as_deref(),
        )?;
        let actual_hash = *blake3::hash(&raw).as_bytes();
        if actual_hash != hdr.raw_blake3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Corrupted blob {blob_id}: BLAKE3 verification failed"),
            ));
        }
        Ok(raw)
    }

    /// Load all committed manifests in the store.
    pub fn list_manifests(&self) -> io::Result<Vec<ModelManifest>> {
        let dir = self.root.join("manifests");
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            // A skipped manifest would turn its referenced packs into garbage.
            let id = path.file_stem().and_then(|s| s.to_str()).ok_or_else(||
                io::Error::new(io::ErrorKind::InvalidData, "Invalid archive manifest filename"))?;
            let manifest = self.load_manifest(id)?;
            out.push(manifest);
        }
        out.sort_by(|a, b| b.created_utc.cmp(&a.created_utc).then(a.title.cmp(&b.title)));
        Ok(out)
    }

    pub fn load_manifest(&self, model_id: &str) -> io::Result<ModelManifest> {
        let path = self.manifest_path(model_id)?;
        let meta = fs::symlink_metadata(&path)?;
        if linked(&meta) || !meta.is_file() || meta.len() > MAX_MANIFEST_BYTES as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid, oversized or linked archive manifest"));
        }
        let data = read_bounded_file(&path, MAX_MANIFEST_BYTES as u64)?;
        let manifest: ModelManifest = serde_json::from_slice(&data)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        validate_manifest(&manifest)?;
        if manifest.model_id != model_id {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Archive manifest ID mismatch"));
        }
        Ok(manifest)
    }

    /// Return the set of all blob IDs required by a manifest (both direct chunks and depth-1 bases).
    fn manifest_required_blobs(manifest: &ModelManifest) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for f in &manifest.files {
            for seg in &f.segments {
                if let SegmentRef::Chunk {
                    blob_id,
                    base_blob_id,
                    ..
                } = seg
                {
                    set.insert(blob_id.clone());
                    if let Some(base) = base_blob_id {
                        set.insert(base.clone());
                    }
                }
            }
        }
        set
    }

    fn blob_disk_size(&self, blob_id: &str, pack_index: &PackIndex) -> u64 {
        if let Some(loc) = pack_index.blobs.get(blob_id) {
            return loc.len;
        }
        self.blob_path(blob_id)
            .ok()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0)
    }

    /// Full storage accounting with ZERO double-counting of shared chunks (works across both packs & loose blobs).
    pub fn summary(&self) -> io::Result<StoreSummary> {
        let _shared = self.lock_shared()?;
        let manifests = self.list_manifests()?;
        let pack_index = self.load_pack_index_checked(manifests.is_empty())?;
        let mut blob_owners: HashMap<String, BTreeSet<String>> = HashMap::new();
        let mut model_blobs: HashMap<String, BTreeSet<String>> = HashMap::new();

        for m in &manifests {
            let req = Self::manifest_required_blobs(m);
            for b in &req {
                blob_owners
                    .entry(b.clone())
                    .or_default()
                    .insert(m.model_id.clone());
            }
            model_blobs.insert(m.model_id.clone(), req);
        }

        let mut blob_sizes: HashMap<String, u64> = HashMap::with_capacity(blob_owners.len());
        let mut total_physical_bytes = 0u64;
        for b in blob_owners.keys() {
            let sz = self.blob_disk_size(b, &pack_index);
            blob_sizes.insert(b.clone(), sz);
            total_physical_bytes = total_physical_bytes.saturating_add(sz);
        }

        let mut total_logical_bytes = 0u64;
        let mut models = Vec::with_capacity(manifests.len());
        for m in manifests {
            total_logical_bytes = total_logical_bytes.saturating_add(m.original_bytes);
            let req = model_blobs.get(&m.model_id).cloned().unwrap_or_default();
            let mut referenced_physical = 0u64;
            let mut exclusive_physical = 0u64;
            let mut shared_with = BTreeSet::new();
            for b in &req {
                let sz = blob_sizes.get(b).copied().unwrap_or(0);
                referenced_physical = referenced_physical.saturating_add(sz);
                if let Some(owners) = blob_owners.get(b) {
                    if owners.len() == 1 {
                        exclusive_physical = exclusive_physical.saturating_add(sz);
                    } else {
                        for o in owners {
                            if o != &m.model_id {
                                shared_with.insert(o.clone());
                            }
                        }
                    }
                }
            }
            models.push(ArchivedModelInfo {
                model_id: m.model_id,
                title: m.title,
                created_utc: m.created_utc,
                source_root: m.source_root,
                source_repo: m.source_repo,
                mode: m.mode,
                original_bytes: m.original_bytes,
                referenced_physical_bytes: referenced_physical,
                exclusive_physical_bytes: exclusive_physical,
                deduped_bytes: m.deduped_bytes,
                delta_chunks: m.delta_chunks,
                total_chunks: m.total_chunks,
                base_models: m.base_models,
                shared_with_models: shared_with.into_iter().collect(),
                verified_sha256: m.verified_sha256,
                file_count: m.files.len(),
                files: m
                    .files
                    .into_iter()
                    .map(|f| ArchivedFileInfo {
                        rel_path: f.rel_path,
                        original_path: f.original_path,
                        format: f.format,
                        byte_len: f.byte_len,
                        sha256: f.sha256,
                    })
                    .collect(),
            });
        }

        let total_saved_bytes = total_logical_bytes.saturating_sub(total_physical_bytes);
        let savings_pct = if total_logical_bytes > 0 {
            (total_saved_bytes as f64 / total_logical_bytes as f64) * 100.0
        } else {
            0.0
        };

        let index_bytes = self.current_pack_index_bytes();
        let cap = self.effective_max_index_bytes().max(1);
        let usage_ratio = index_bytes as f64 / cap as f64;
        let index_usage_pct = (usage_ratio * 100.0) as f32;
        let index_warning = if usage_ratio >= INDEX_WARN_RATIO {
            Some(format!(
                "Archive index is at {:.1}% of its {:.0} MiB safety limit. Consider creating a second archive store folder soon.",
                index_usage_pct,
                cap as f64 / (1024.0 * 1024.0)
            ))
        } else {
            None
        };

        Ok(StoreSummary {
            store_path: self.root.to_string_lossy().into_owned(),
            model_count: models.len(),
            total_logical_bytes,
            total_physical_bytes,
            total_saved_bytes,
            savings_pct,
            live_blob_count: blob_owners.len(),
            models,
            index_usage_pct,
            index_warning,
        })
    }

    /// Preview exact reclaimable bytes and shared dependencies before deleting an archived model.
    pub fn delete_preview(&self, model_id: &str) -> io::Result<DeletePreview> {
        let summary = self.summary()?;
        let info = summary
            .models
            .into_iter()
            .find(|m| m.model_id == model_id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Archived model not found"))?;
        Ok(DeletePreview {
            model_id: info.model_id,
            title: info.title,
            reclaimable_bytes: info.exclusive_physical_bytes,
            kept_shared_bytes: info
                .referenced_physical_bytes
                .saturating_sub(info.exclusive_physical_bytes),
            shared_with_models: info.shared_with_models,
        })
    }

    /// Delete an archived model's manifest and sweep/compact any unreferenced blobs & packfiles.
    pub fn delete_model(&self, model_id: &str) -> io::Result<u64> {
        let _lock = self.lock_exclusive()?;
        let path = self.manifest_path(model_id)?;
        if !path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "Archived model not found",
            ));
        }
        // Refuse to remove the manifest if the remaining store cannot be read.
        self.list_manifests()?;
        self.load_pack_index()?;
        fs::remove_file(&path)?;
        self.gc_unlocked().map_err(|e| io::Error::new(e.kind(),
            format!("Archive removed, but storage reclamation failed: {e}")))
    }

    /// Garbage-collect unreferenced loose blobs, unreferenced/partially-dead packfiles (with compaction),
    /// stale sketch entries, and orphaned staging files.
    pub fn gc(&self) -> io::Result<u64> {
        let _lock = self.lock_exclusive()?;
        self.gc_unlocked()
    }

    fn gc_unlocked(&self) -> io::Result<u64> {
        self.clean_staging();
        let manifests = self.list_manifests()?;
        let mut live: HashSet<String> = HashSet::new();
        let mut live_models: HashSet<String> = HashSet::new();
        for m in &manifests {
            live_models.insert(m.model_id.clone());
            for b in Self::manifest_required_blobs(m) {
                live.insert(b);
            }
        }

        let mut reclaimed = 0u64;

        // 1. Sweep dead legacy loose blobs in `blobs/`
        let blobs_dir = self.root.join("blobs");
        if let Ok(shards) = fs::read_dir(&blobs_dir) {
            for shard in shards.flatten() {
                if !fs::symlink_metadata(shard.path()).is_ok_and(|m| m.is_dir() && !linked(&m)) {
                    continue;
                }
                if let Ok(files) = fs::read_dir(shard.path()) {
                    for f in files.flatten() {
                        let p = f.path();
                        if p.extension().and_then(|e| e.to_str()) != Some("llmc") {
                            continue;
                        }
                        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                            continue;
                        };
                        if stem.len() == 64 && stem.bytes().all(|b| b.is_ascii_hexdigit()) && !live.contains(stem) {
                            if let Ok(meta) = fs::metadata(&p) {
                                reclaimed = reclaimed.saturating_add(meta.len());
                            }
                            let _ = fs::remove_file(&p);
                        }
                    }
                }
            }
        }

        // 2. Sweep dead packfiles & compact partially-dead packfiles in `packs/`
        let mut pack_index = self.load_pack_index()?;
        let mut index_changed = false;
        let packs_dir = self.root.join("packs");

        let mut pack_live_entries: HashMap<String, Vec<(String, PackLoc)>> = HashMap::new();
        let mut pack_live_bytes: HashMap<String, u64> = HashMap::new();
        let mut dead_keys: Vec<String> = Vec::new();

        for (blob_id, loc) in &pack_index.blobs {
            if live.contains(blob_id) {
                *pack_live_bytes.entry(loc.pack.clone()).or_default() += loc.len;
                pack_live_entries
                    .entry(loc.pack.clone())
                    .or_default()
                    .push((blob_id.clone(), loc.clone()));
            } else {
                dead_keys.push(blob_id.clone());
            }
        }
        if !dead_keys.is_empty() {
            for k in dead_keys {
                pack_index.blobs.remove(&k);
            }
            index_changed = true;
        }

        let mut old_packs_to_delete: Vec<(PathBuf, u64)> = Vec::new();
        let mut compacts: Vec<(String, PathBuf, u64, Vec<(String, PackLoc)>)> = Vec::new();

        if let Ok(entries) = fs::read_dir(&packs_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) != Some("llmp") {
                    continue;
                }
                let Some(fname) = p.file_name().and_then(|s| s.to_str()).map(str::to_owned) else {
                    continue;
                };
                let disk_len = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                let live_b = pack_live_bytes.get(&fname).copied().unwrap_or(0);
                if live_b == 0 {
                    // Entire packfile is dead — delete immediately!
                    old_packs_to_delete.push((p, disk_len));
                } else {
                    let dead_b = disk_len.saturating_sub(live_b);
                    // Compact if > 25% dead or > 32 MiB dead
                    if dead_b > 0 && (dead_b * 4 >= disk_len || dead_b >= 32 * 1024 * 1024) {
                        if let Some(items) = pack_live_entries.remove(&fname) {
                            compacts.push((fname, p, disk_len, items));
                        }
                    }
                }
            }
        }

        let mut compact_guard: Option<PackCommitGuard> = None;
        if !compacts.is_empty() {
            let mut writer = PackWriter::new(&self.root)?;
            for (_old_name, old_path, old_len, mut items) in compacts {
                items.sort_by_key(|(_, l)| l.offset);
                let mut f = File::open(&old_path)?;
                let mut live_sum = 0u64;
                for (blob_id, loc) in items {
                    if loc.len < CHUNK_HEADER_LEN as u64 || loc.len > MAX_PACK_RECORD_LEN {
                        writer.abort();
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Corrupt pack record length during gc for {blob_id}"),
                        ));
                    }
                    f.seek(SeekFrom::Start(loc.offset))?;
                    let mut raw = vec![0u8; loc.len as usize];
                    f.read_exact(&mut raw)?;
                    let hdr = ChunkHeader::decode(&raw[..CHUNK_HEADER_LEN])?;
                    let expected_hash = hex_to_hash32(&blob_id)?;
                    if hdr.raw_blake3 != expected_hash
                        || hdr.payload_len as usize != raw.len() - CHUNK_HEADER_LEN
                    {
                        writer.abort();
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Corrupt blob header during gc for {blob_id}"),
                        ));
                    }
                    writer.append_blob(&blob_id, &hdr, &raw[CHUNK_HEADER_LEN..])?;
                    live_sum += loc.len;
                }
                old_packs_to_delete.push((old_path, old_len.saturating_sub(live_sum)));
            }
            let (new_locs, guard) = writer.finish()?;
            compact_guard = Some(guard);
            for (k, v) in new_locs {
                pack_index.blobs.insert(k, v);
            }
            index_changed = true;
        }

        // Persist updated pack_index BEFORE deleting old packfiles so a crash never leaves dangling pointers!
        if index_changed {
            self.save_pack_index(&pack_index)?;
        }
        if let Some(mut guard) = compact_guard {
            guard.disarm();
        }

        for (old_path, saved) in old_packs_to_delete {
            if fs::remove_file(&old_path).is_ok() {
                reclaimed = reclaimed.saturating_add(saved);
            }
        }

        // 3. Prune sketch index to live blobs only
        let mut index = self.load_sketch_index();
        let before = index.entries.len();
        index
            .entries
            .retain(|e| live.contains(&e.blob_id) && live_models.contains(&e.model_id));
        if index.entries.len() != before {
            let _ = self.save_sketch_index(&index);
        }

        Ok(reclaimed)
    }

    /// Fast stratified estimator (< 2s per model) predicting exact standalone + cross-model
    /// dedup/delta savings even when models differ in sharding or per-tensor quant mix.
    pub fn estimate_models(
        &self,
        inputs: &[ArchiveInput],
        mode: CompressionMode,
    ) -> io::Result<EstimateSummary> {
        let _shared = self.lock_shared()?;
        let index = self.load_sketch_index();
        let pack_index = self.load_pack_index()?;
        let pool = PackHandlePool::new(self.root.join("packs"));

        type ChunkKey = (TensorDtype, u32, Option<String>, u32);

        let mut known_blobs: HashSet<String> = pack_index.blobs.keys().cloned().collect();
        for e in &index.entries {
            known_blobs.insert(e.blob_id.clone());
        }
        // Lightweight file+offset index of all chunks from earlier models in this batch (zero RAM overhead!)
        let mut batch_lookup: HashMap<ChunkKey, (String, PathBuf, u64)> = HashMap::new();
        let mut store_lookup: HashMap<ChunkKey, (String, String)> = HashMap::new();
        for e in &index.entries {
            store_lookup.insert(
                (
                    e.dtype,
                    e.uncompressed_len,
                    e.tensor_name.as_deref().map(normalize_tensor_name),
                    e.chunk_index,
                ),
                (e.blob_id.clone(), e.model_id.clone()),
            );
        }

        let mut results = Vec::with_capacity(inputs.len());
        let mut total_orig = 0u64;
        let mut total_stored = 0u64;

        struct VirtualChunk {
            path: PathBuf,
            offset: u64,
            clen: usize,
            dtype: TensorDtype,
            key: ChunkKey,
        }

        for input in inputs {
            let mut model_orig = 0u64;
            let mut dtype_bytes: HashMap<TensorDtype, u64> = HashMap::new();
            let mut matched_chunks: Vec<VirtualChunk> = Vec::new();
            let mut unmatched_chunks: Vec<VirtualChunk> = Vec::new();
            let mut inline_bytes = 0u64;

            for (abs_path, _) in &input.files {
                let mut f = File::open(abs_path)?;
                let len = f.metadata()?.len();
                model_orig = model_orig.saturating_add(len);
                let fmt = detect_format(abs_path);
                let spans = plan_file_spans(&mut f, fmt)?;

                for span in &spans {
                    *dtype_bytes.entry(span.dtype).or_default() += span.len;
                    if span.len <= INLINE_THRESHOLD as u64 {
                        inline_bytes += span.len;
                        continue;
                    }
                    let csz = span.dtype.chunk_size(DEFAULT_CHUNK_BYTES) as u64;
                    let norm_name = span.tensor_name.as_deref().map(normalize_tensor_name);
                    let mut off = 0u64;
                    let mut cidx = 0u32;
                    while off < span.len {
                        let clen = (span.len - off).min(csz) as usize;
                        let key = (span.dtype, clen as u32, norm_name.clone(), cidx);
                        let vc = VirtualChunk {
                            path: abs_path.clone(),
                            offset: span.offset + off,
                            clen,
                            dtype: span.dtype,
                            key,
                        };
                        if batch_lookup.contains_key(&vc.key) || store_lookup.contains_key(&vc.key)
                        {
                            matched_chunks.push(vc);
                        } else {
                            unmatched_chunks.push(vc);
                        }
                        off += clen as u64;
                        cidx += 1;
                    }
                }
            }

            let matched_total_bytes: u64 = matched_chunks.iter().map(|c| c.clen as u64).sum();
            let unmatched_total_bytes: u64 = unmatched_chunks.iter().map(|c| c.clen as u64).sum();
            let mut matched_base: Option<String> = None;

            // Helper: sample up to `max_samples` strided chunks weighted across the stratum
            let sample_indices = |len: usize, max_samples: usize| -> Vec<usize> {
                if len == 0 {
                    return Vec::new();
                }
                let take = len.min(max_samples);
                let mut out = Vec::with_capacity(take);
                for k in 0..take {
                    out.push((k * len) / take);
                }
                out
            };

            // Stratum A: Matched chunks (exact dedup + delta against store or earlier batch model)
            let est_matched_stored: u64 = if matched_chunks.is_empty() {
                0
            } else {
                // Sort by (dtype, offset) so strided sampling covers every matching dtype proportionally
                matched_chunks.sort_by_key(|c| (c.dtype as u8, c.offset));
                let mut s_orig = 0u64;
                let mut s_stored = 0u64;
                for idx in sample_indices(matched_chunks.len(), 16) {
                    let vc = &matched_chunks[idx];
                    let mut buf = vec![0u8; vc.clen];
                    let mut f = File::open(&vc.path)?;
                    f.seek(SeekFrom::Start(vc.offset))?;
                    f.read_exact(&mut buf)?;

                    let blob_id = hex_encode(blake3::hash(&buf).as_bytes());
                    s_orig += vc.clen as u64;

                    if known_blobs.contains(&blob_id)
                        || self.blob_path(&blob_id).is_ok_and(|p| p.exists())
                    {
                        s_stored += 0;
                        if matched_base.is_none() {
                            if let Some((_, mid)) = store_lookup.get(&vc.key) {
                                matched_base = Some(mid.clone());
                            } else if let Some((title, _, _)) = batch_lookup.get(&vc.key) {
                                matched_base = Some(title.clone());
                            }
                        }
                    } else if let Some((base_title, base_path, base_off)) =
                        batch_lookup.get(&vc.key)
                    {
                        let mut base_buf = vec![0u8; vc.clen];
                        let mut bf = File::open(base_path)?;
                        bf.seek(SeekFrom::Start(*base_off))?;
                        bf.read_exact(&mut base_buf)?;
                        if base_buf == buf {
                            s_stored += 0;
                            if matched_base.is_none() {
                                matched_base = Some(base_title.clone());
                            }
                        } else {
                            let enc = compress_best(&buf, Some(&base_buf), vc.dtype, mode)?;
                            s_stored += (CHUNK_HEADER_LEN + enc.payload.len()) as u64;
                            if enc.codec.is_delta() && matched_base.is_none() {
                                matched_base = Some(base_title.clone());
                            }
                        }
                    } else if let Some((base_blob_id, base_mid)) = store_lookup.get(&vc.key) {
                        let base_bytes = self
                            .read_blob_cached(base_blob_id, &pack_index, &pool, 0, None)
                            .ok();
                        let enc = compress_best(&buf, base_bytes.as_deref(), vc.dtype, mode)?;
                        s_stored += (CHUNK_HEADER_LEN + enc.payload.len()) as u64;
                        if enc.codec.is_delta() && matched_base.is_none() {
                            matched_base = Some(base_mid.clone());
                        }
                    } else {
                        let enc = compress_standalone(&buf, vc.dtype, mode)?;
                        s_stored += (CHUNK_HEADER_LEN + enc.payload.len()) as u64;
                    }
                }
                let ratio = if s_orig > 0 {
                    s_stored as f64 / s_orig as f64
                } else {
                    1.0
                };
                ((matched_total_bytes as f64) * ratio).round() as u64
            };

            // Stratum B: Unmatched chunks (standalone compression)
            let est_unmatched_stored: u64 = if unmatched_chunks.is_empty() {
                0
            } else {
                unmatched_chunks.sort_by_key(|c| (c.dtype as u8, c.offset));
                let mut s_orig = 0u64;
                let mut s_stored = 0u64;
                for idx in sample_indices(unmatched_chunks.len(), 12) {
                    let vc = &unmatched_chunks[idx];
                    let mut buf = vec![0u8; vc.clen];
                    let mut f = File::open(&vc.path)?;
                    f.seek(SeekFrom::Start(vc.offset))?;
                    f.read_exact(&mut buf)?;

                    let blob_id = hex_encode(blake3::hash(&buf).as_bytes());
                    s_orig += vc.clen as u64;
                    if known_blobs.contains(&blob_id) {
                        s_stored += 0;
                    } else {
                        let enc = compress_standalone(&buf, vc.dtype, mode)?;
                        s_stored += (CHUNK_HEADER_LEN + enc.payload.len()) as u64;
                        known_blobs.insert(blob_id);
                    }
                }
                let ratio = if s_orig > 0 {
                    s_stored as f64 / s_orig as f64
                } else {
                    1.0
                };
                ((unmatched_total_bytes as f64) * ratio).round() as u64
            };

            // Register all of this model's chunks so subsequent models in the batch match them accurately!
            for vc in matched_chunks.into_iter().chain(unmatched_chunks.into_iter()) {
                batch_lookup
                    .entry(vc.key)
                    .or_insert_with(|| (input.title.clone(), vc.path, vc.offset));
            }

            let est_stored = (inline_bytes + est_matched_stored + est_unmatched_stored).min(model_orig);
            let est_saved = model_orig.saturating_sub(est_stored);
            let pct = if model_orig > 0 {
                (est_saved as f64 / model_orig as f64) * 100.0
            } else {
                0.0
            };
            let primary_dtype = dtype_bytes
                .into_iter()
                .max_by_key(|(_, b)| *b)
                .map(|(d, _)| format!("{d:?}"))
                .unwrap_or_else(|| "Raw".into());

            total_orig = total_orig.saturating_add(model_orig);
            total_stored = total_stored.saturating_add(est_stored);

            results.push(EstimateModelResult {
                model_id: input.model_id.clone(),
                title: input.title.clone(),
                original_bytes: model_orig,
                estimated_stored_bytes: est_stored,
                estimated_saved_bytes: est_saved,
                estimated_savings_pct: pct,
                primary_dtype,
                detected_base: matched_base,
                low_savings_warning: pct < 5.0,
            });
        }

        let total_saved = total_orig.saturating_sub(total_stored);
        let total_pct = if total_orig > 0 {
            (total_saved as f64 / total_orig as f64) * 100.0
        } else {
            0.0
        };
        let warning = if total_pct < 5.0 {
            Some(
                "Estimated savings are under 5% (likely standalone quantized weights near entropy floor). Archiving still works losslessly, or pair with a related Base/Abliterated variant for much higher savings."
                    .into(),
            )
        } else {
            None
        };

        Ok(EstimateSummary {
            models: results,
            total_original_bytes: total_orig,
            total_estimated_stored_bytes: total_stored,
            total_estimated_saved_bytes: total_saved,
            total_savings_pct: total_pct,
            warning,
        })
    }

    /// Archive a model into 256 MiB Packfiles using a zero-barrier 4-stage streaming pipeline:
    ///   1. NVMe Reader thread (reads 16 MiB chunks into zero-copy `Arc<Vec<u8>>`)
    ///   2. Dedicated SHA-256 thread (hashes original file continuously in parallel with compression)
    ///   3. Continuous N-thread compression pool (AVX2 + 4-way rANS + automatic dedup/delta, ZERO batch barriers)
    ///   4. Sequential 256 MiB Packfile writer (1 `sync_all()` + 1 atomic rename per 256 MiB)
    /// Followed by **mandatory full in-memory decode & SHA-256 verification** before atomic manifest commit.
    pub fn archive_model(
        &self,
        input: &ArchiveInput,
        mode: CompressionMode,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_progress: impl FnMut(ProgressEvent),
    ) -> io::Result<ArchiveStats> {
        validate_path_component(&input.model_id)?;
        if input.files.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "No files provided to archive",
            ));
        }

        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        if is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Archive cancelled",
            ));
        }

        // 1. Validate inputs & compute total size
        let mut total_bytes = 0u64;
        let mut sanitized_files = Vec::with_capacity(input.files.len());
        for (abs, rel) in &input.files {
            let clean_rel = sanitize_rel_path(rel)?;
            let meta = fs::metadata(abs)?;
            if !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Not a plain file: {}", abs.display()),
                ));
            }
            total_bytes = total_bytes.saturating_add(meta.len());
            sanitized_files.push((abs.clone(), clean_rel, meta.len()));
        }

        on_progress(ProgressEvent {
            stage: "scanning".into(),
            model_title: input.title.clone(),
            current_file: String::new(),
            bytes_done: 0,
            bytes_total: total_bytes,
            compressed_so_far: 0,
            deduped_so_far: 0,
            delta_chunks_so_far: 0,
            speed_bps: 0,
        });

        // 2. Acquire exclusive store lock and load existing pack index + sketch index
        let _store_lock = self.lock_exclusive()?;

        // 2a. Conflict resolution: NEVER silently overwrite an existing valid archive!
        //     - Identical content (same rel_paths, sizes, and SHA-256) -> idempotent reuse (0 duplicate bytes).
        //     - Changed content or same filename from a different location -> allocate unique `-vN` model_id.
        let mut effective_model_id = input.model_id.clone();
        let mut effective_title = input.title.clone();
        {
            let mut sorted_incoming: Vec<(&PathBuf, &str, u64)> = sanitized_files
                .iter()
                .map(|(abs, rel, len)| (abs, rel.as_str(), *len))
                .collect();
            sorted_incoming.sort_by(|a, b| a.1.cmp(b.1));

            let mut matches_manifest = |m: &ModelManifest| -> io::Result<bool> {
                if !m.verified_sha256 || m.files.len() != sorted_incoming.len() {
                    return Ok(false);
                }
                let mut m_files: Vec<&ArchivedFile> = m.files.iter().collect();
                m_files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
                for ((_, rel, len), mf) in sorted_incoming.iter().zip(m_files.iter()) {
                    if mf.rel_path != *rel || mf.byte_len != *len {
                        return Ok(false);
                    }
                }
                let mut buf = vec![0u8; 256 * 1024];
                for ((abs, _, _), mf) in sorted_incoming.iter().zip(m_files.iter()) {
                    let mut f = File::open(abs)?;
                    let mut hasher = Sha256::new();
                    loop {
                        if is_cancelled() {
                            return Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "Archive cancelled",
                            ));
                        }
                        let n = f.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        hasher.update(&buf[..n]);
                    }
                    let actual = hex_encode(&hasher.finalize());
                    if !actual.eq_ignore_ascii_case(&mf.sha256) {
                        return Ok(false);
                    }
                }
                // Matching input alone does not prove the saved chunks are still intact.
                self.verify_manifest_in_memory(m, cancel, |done, file| {
                    on_progress(ProgressEvent {
                        stage: "verifying".into(), model_title: m.title.clone(), current_file: file.into(),
                        bytes_done: done, bytes_total: m.original_bytes, compressed_so_far: 0,
                        deduped_so_far: 0, delta_chunks_so_far: 0, speed_bps: 0,
                    });
                })?;
                Ok(true)
            };

            let base_path = self.manifest_path(&input.model_id)?;
            if base_path.exists() {
                if let Ok(existing) = self.load_manifest(&input.model_id) {
                    if matches_manifest(&existing)? {
                        let ref_phys: u64 = existing
                            .files
                            .iter()
                            .flat_map(|f| f.segments.iter())
                            .map(|s| match s {
                                SegmentRef::Chunk { stored_len, .. } => *stored_len,
                                SegmentRef::Inline { hex_bytes } => (hex_bytes.len() / 2) as u64,
                            })
                            .sum();
                        on_progress(ProgressEvent {
                            stage: "done".into(),
                            model_title: existing.title.clone(),
                            current_file: String::new(),
                            bytes_done: existing.original_bytes,
                            bytes_total: existing.original_bytes,
                            compressed_so_far: 0,
                            deduped_so_far: existing.original_bytes,
                            delta_chunks_so_far: existing.delta_chunks,
                            speed_bps: 0,
                        });
                        return Ok(ArchiveStats {
                            model_id: existing.model_id,
                            title: existing.title,
                            original_bytes: existing.original_bytes,
                            new_physical_bytes: 0,
                            referenced_physical_bytes: ref_phys,
                            deduped_bytes: existing.original_bytes,
                            delta_chunks: existing.delta_chunks,
                            total_chunks: existing.total_chunks,
                            compress_ms: 0,
                            verify_ms: 0,
                            verified_sha256: true,
                            base_models: existing.base_models,
                            original_paths: sanitized_files
                                .iter()
                                .map(|(p, _, _)| p.to_string_lossy().into_owned())
                                .collect(),
                        });
                    }
                }
                // Content differs from existing archive: find an unused `-vN` slot (or identical `-vN` slot).
                let mut version = 2u32;
                loop {
                    let cand_id = format!("{}-v{version}", input.model_id);
                    validate_path_component(&cand_id)?;
                    let cand_path = self.manifest_path(&cand_id)?;
                    if !cand_path.exists() {
                        effective_model_id = cand_id;
                        effective_title = format!("{} (v{version})", input.title);
                        break;
                    }
                    if let Ok(existing_v) = self.load_manifest(&cand_id) {
                        if matches_manifest(&existing_v)? {
                            let ref_phys: u64 = existing_v
                                .files
                                .iter()
                                .flat_map(|f| f.segments.iter())
                                .map(|s| match s {
                                    SegmentRef::Chunk { stored_len, .. } => *stored_len,
                                    SegmentRef::Inline { hex_bytes } => {
                                        (hex_bytes.len() / 2) as u64
                                    }
                                })
                                .sum();
                            return Ok(ArchiveStats {
                                model_id: existing_v.model_id,
                                title: existing_v.title,
                                original_bytes: existing_v.original_bytes,
                                new_physical_bytes: 0,
                                referenced_physical_bytes: ref_phys,
                                deduped_bytes: existing_v.original_bytes,
                                delta_chunks: existing_v.delta_chunks,
                                total_chunks: existing_v.total_chunks,
                                compress_ms: 0,
                                verify_ms: 0,
                                verified_sha256: true,
                                base_models: existing_v.base_models,
                                original_paths: sanitized_files
                                    .iter()
                                    .map(|(p, _, _)| p.to_string_lossy().into_owned())
                                    .collect(),
                            });
                        }
                    }
                    version = version.checked_add(1).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            "Too many archived versions with the same model ID",
                        )
                    })?;
                    if version > 1000 {
                        return Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            "Too many archived versions with the same model ID",
                        ));
                    }
                }
            }
        }

        // 2b. Preflight pack_index capacity BEFORE compressing so the store can never exceed MAX_INDEX_BYTES.
        let est_chunks: u64 = sanitized_files
            .iter()
            .map(|(_, _, len)| (*len).div_ceil(DEFAULT_CHUNK_BYTES as u64).max(1))
            .sum();
        self.check_pack_index_capacity(est_chunks)?;

        let mut pack_index = self.load_pack_index()?;
        let mut sketch_index = self.load_sketch_index();

        let mut by_name: HashMap<(TensorDtype, u32, String, u32), Vec<usize>> = HashMap::new();
        let mut by_shape: HashMap<(TensorDtype, u32), Vec<usize>> = HashMap::new();
        for (idx, entry) in sketch_index.entries.iter().enumerate() {
            if let Some(ref tname) = entry.tensor_name {
                by_name
                    .entry((
                        entry.dtype,
                        entry.uncompressed_len,
                        normalize_tensor_name(tname),
                        entry.chunk_index,
                    ))
                    .or_default()
                    .push(idx);
            }
            by_shape
                .entry((entry.dtype, entry.uncompressed_len))
                .or_default()
                .push(idx);
        }

        let read_pool = PackHandlePool::new(self.root.join("packs"));
        // A hard crash after sealing pack one must not look like a lost index.
        if !self.pack_index_path().try_exists()? {
            self.save_pack_index(&pack_index)?;
        }
        let mut pack_writer = PackWriter::new(&self.root)?;

        let compress_start = Instant::now();
        let mut bytes_done = 0u64;
        let mut new_physical_bytes = 0u64;
        let mut referenced_physical_bytes = 0u64;
        let mut deduped_bytes = 0u64;
        let mut delta_chunks = 0u64;
        let mut total_chunks = 0u64;
        let mut base_models = BTreeSet::new();
        let mut new_sketches: Vec<SketchEntry> = Vec::new();
        let mut archived_files = Vec::with_capacity(sanitized_files.len());

        // Leave 1–2 logical threads for Reader + SHA-256 + PackWriter so compression workers never starve them
        let total_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let num_workers = total_cpus.saturating_sub(2).clamp(2, 16);

        struct RawWork {
            seq: usize,
            data: Arc<Vec<u8>>,
            dtype: TensorDtype,
            tensor_name: Option<String>,
            chunk_index: u32,
            inline: bool,
        }

        enum WorkerOut {
            Inline {
                seq: usize,
                raw_len: usize,
                hex_bytes: String,
            },
            Dedup {
                seq: usize,
                blob_id: String,
                uncompressed_len: u32,
                stored_len: u64,
                codec: CodecId,
                dtype: TensorDtype,
                tensor_name: Option<String>,
                chunk_index: u32,
                base_blob_id: Option<String>,
            },
            Compressed {
                seq: usize,
                blob_id: String,
                raw_blake3: [u8; 32],
                uncompressed_len: u32,
                codec: CodecId,
                dtype: TensorDtype,
                tensor_name: Option<String>,
                chunk_index: u32,
                base_blob_id: Option<String>,
                base_model_id: Option<String>,
                payload: Vec<u8>,
                sketch: Option<TensorSketch>,
            },
        }

        let pipeline_res: io::Result<()> = (|| {
            for (abs_path, rel_path, file_len) in &sanitized_files {
                if is_cancelled() {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "Archive cancelled",
                    ));
                }
                let fmt = detect_format(abs_path);
                let mut file = File::open(abs_path)?;
                let spans = plan_file_spans(&mut file, fmt)?;
                file.seek(SeekFrom::Start(0))?;

                let abort_flag = Arc::new(AtomicBool::new(false));
                let queue_depth = (num_workers * 2).clamp(8, 24);
                let mut seg_map: BTreeMap<usize, SegmentRef> = BTreeMap::new();
                let mut last_progress_at = Instant::now();

                let sha256_hex: String = std::thread::scope(|scope| -> io::Result<String> {
                    // Create all channels inside the scope and arm an RAII abort guard so
                    // early returns, errors, or callback panics ALWAYS drop `out_rx` and
                    // set `abort_flag` BEFORE joining any scoped threads.
                    let (work_tx, work_rx) = mpsc::sync_channel::<RawWork>(queue_depth);
                    let (sha_tx, sha_rx) = mpsc::sync_channel::<Arc<Vec<u8>>>(8);
                    let (out_tx, out_rx) = mpsc::sync_channel::<io::Result<WorkerOut>>(queue_depth);
                    let shared_rx = Arc::new(Mutex::new(work_rx));
                    let mut abort_guard = AbortFlagGuard::new(Arc::clone(&abort_flag));

                    // Stage 2: Dedicated SHA-256 thread
                    let abort_s = Arc::clone(&abort_flag);
                    let cancel_s = cancel.cloned();
                    let sha_handle = scope.spawn(move || -> String {
                        let mut hasher = Sha256::new();
                        for buf in sha_rx {
                            if abort_s.load(Ordering::Acquire)
                                || cancel_s
                                    .as_ref()
                                    .is_some_and(|c| c.load(Ordering::Acquire))
                            {
                                break;
                            }
                            hasher.update(buf.as_slice());
                        }
                        hex_encode(&hasher.finalize())
                    });

                    // Stage 1: Dedicated NVMe Reader thread
                    let abort_r = Arc::clone(&abort_flag);
                    let cancel_r = cancel.cloned();
                    #[cfg(test)]
                    let store_root_r = self.root.clone();
                    let reader_handle = scope.spawn(move || -> io::Result<usize> {
                        let mut reader_abort_guard = AbortFlagGuard::new(Arc::clone(&abort_r));
                        let cancelled = || {
                            cancel_r
                                .as_ref()
                                .is_some_and(|c| c.load(Ordering::Acquire))
                        };
                        let mut seq = 0usize;
                        for span in &spans {
                            let csz = span.dtype.chunk_size(DEFAULT_CHUNK_BYTES) as u64;
                            let mut rem = span.len;
                            let mut cidx = 0u32;
                            while rem > 0 {
                                if cancelled() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::Interrupted,
                                        "Archive cancelled",
                                    ));
                                }
                                if abort_r.load(Ordering::Acquire) {
                                    return Ok(seq);
                                }
                                #[cfg(test)]
                                test_faults::check_reader(&store_root_r)?;

                                let take = rem.min(csz) as usize;
                                let mut buf = vec![0u8; take];
                                file.read_exact(&mut buf)?;
                                rem -= take as u64;

                                if cancelled() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::Interrupted,
                                        "Archive cancelled",
                                    ));
                                }
                                if abort_r.load(Ordering::Acquire) {
                                    return Ok(seq);
                                }

                                let shared = Arc::new(buf);
                                if sha_tx.send(Arc::clone(&shared)).is_err() {
                                    if cancelled() {
                                        return Err(io::Error::new(
                                            io::ErrorKind::Interrupted,
                                            "Archive cancelled",
                                        ));
                                    }
                                    return Ok(seq);
                                }
                                let inline = take <= INLINE_THRESHOLD && span.tensor_name.is_none();
                                let job = RawWork {
                                    seq,
                                    data: shared,
                                    dtype: span.dtype,
                                    tensor_name: span.tensor_name.clone(),
                                    chunk_index: cidx,
                                    inline,
                                };
                                seq += 1;
                                cidx += 1;
                                if work_tx.send(job).is_err() {
                                    if cancelled() {
                                        return Err(io::Error::new(
                                            io::ErrorKind::Interrupted,
                                            "Archive cancelled",
                                        ));
                                    }
                                    return Ok(seq);
                                }
                            }
                        }
                        reader_abort_guard.disarm();
                        Ok(seq)
                    });

                    // Stage 3: Continuous compression worker pool (ZERO batch barriers!)
                    let pack_idx_ref = &pack_index;
                    let sketch_idx_ref = &sketch_index;
                    let by_name_ref = &by_name;
                    let by_shape_ref = &by_shape;
                    let pool_ref = &read_pool;

                    for _ in 0..num_workers {
                        let rx_w = Arc::clone(&shared_rx);
                        let tx_w = out_tx.clone();
                        let abort_w = Arc::clone(&abort_flag);
                        let cancel_w = cancel.cloned();
                        #[cfg(test)]
                        let store_root_w = self.root.clone();
                        scope.spawn(move || loop {
                            let should_stop = || {
                                abort_w.load(Ordering::Acquire)
                                    || cancel_w
                                        .as_ref()
                                        .is_some_and(|c| c.load(Ordering::Acquire))
                            };
                            if should_stop() {
                                break;
                            }
                            let job = {
                                let Ok(guard) = rx_w.lock() else { break };
                                guard.recv().ok()
                            };
                            let Some(job) = job else { break };
                            if should_stop() {
                                break;
                            }

                            let res: io::Result<WorkerOut> = (|| {
                                #[cfg(test)]
                                test_faults::check_worker(&store_root_w)?;

                                if job.inline {
                                    return Ok(WorkerOut::Inline {
                                        seq: job.seq,
                                        raw_len: job.data.len(),
                                        hex_bytes: hex_encode(&job.data),
                                    });
                                }
                                let raw_hash = *blake3::hash(&job.data).as_bytes();
                                let blob_id = hex_encode(&raw_hash);

                                // O(1) dedup check against existing packfiles & loose blobs
                                if let Some((stored_len, codec, base_blob_id)) =
                                    self.lookup_existing_blob(&blob_id, &raw_hash, pack_idx_ref)
                                {
                                    return Ok(WorkerOut::Dedup {
                                        seq: job.seq,
                                        blob_id,
                                        uncompressed_len: job.data.len() as u32,
                                        stored_len,
                                        codec,
                                        dtype: job.dtype,
                                        tensor_name: job.tensor_name,
                                        chunk_index: job.chunk_index,
                                        base_blob_id,
                                    });
                                }

                                // Automatic depth-0 standalone base lookup for Base+Abliterated deltas
                                let sketch = TensorSketch::compute(&job.data, job.dtype);
                                let mut candidate_entry: Option<&SketchEntry> = None;

                                if let Some(ref tname) = job.tensor_name {
                                    let norm = normalize_tensor_name(tname);
                                    if let Some(indices) = by_name_ref.get(&(
                                        job.dtype,
                                        job.data.len() as u32,
                                        norm,
                                        job.chunk_index,
                                    )) {
                                        candidate_entry = indices
                                            .iter()
                                            .map(|&i| &sketch_idx_ref.entries[i])
                                            .max_by_key(|e| 256 - sketch.hamming_distance(e.sketch));
                                    }
                                }

                                if candidate_entry.is_none() {
                                    if let Some(indices) =
                                        by_shape_ref.get(&(job.dtype, job.data.len() as u32))
                                    {
                                        candidate_entry = indices
                                            .iter()
                                            .take(64)
                                            .map(|&i| &sketch_idx_ref.entries[i])
                                            .filter(|e| sketch.similarity(e.sketch) >= 0.72)
                                            .max_by_key(|e| 256 - sketch.hamming_distance(e.sketch));
                                    }
                                }

                                let base_loaded = candidate_entry.and_then(|entry| {
                                    if entry.blob_id == blob_id {
                                        return None;
                                    }
                                    self.read_blob_cached(&entry.blob_id, pack_idx_ref, pool_ref, 0, None)
                                        .ok()
                                        .map(|bytes| {
                                            (entry.blob_id.clone(), entry.model_id.clone(), bytes)
                                        })
                                });

                                let enc = compress_best(
                                    &job.data,
                                    base_loaded.as_ref().map(|(_, _, b)| b.as_slice()),
                                    job.dtype,
                                    mode,
                                )?;

                                let (base_blob_id, base_model_id) = if enc.codec.is_delta() {
                                    let (bid, mid, _) = base_loaded.unwrap();
                                    (Some(bid), Some(mid))
                                } else {
                                    (None, None)
                                };

                                Ok(WorkerOut::Compressed {
                                    seq: job.seq,
                                    blob_id,
                                    raw_blake3: raw_hash,
                                    uncompressed_len: job.data.len() as u32,
                                    codec: enc.codec,
                                    dtype: job.dtype,
                                    tensor_name: job.tensor_name,
                                    chunk_index: job.chunk_index,
                                    base_blob_id,
                                    base_model_id,
                                    payload: enc.payload,
                                    sketch: if enc.codec.is_delta() {
                                        None
                                    } else {
                                        Some(sketch)
                                    },
                                })
                            })();

                            if res.is_err() {
                                abort_w.store(true, Ordering::Release);
                            } else if should_stop() {
                                break;
                            }
                            if tx_w.send(res).is_err() {
                                break;
                            }
                        });
                    }
                    drop(shared_rx);
                    drop(out_tx);

                    // Stage 4: Sequential 256 MiB Packfile Writer (runs on caller thread inside scope)
                    let mut writer_err: Option<io::Error> = None;
                    {
                        for item in out_rx {
                            if is_cancelled() {
                                abort_flag.store(true, Ordering::Release);
                                writer_err = Some(io::Error::new(
                                    io::ErrorKind::Interrupted,
                                    "Archive cancelled",
                                ));
                                break;
                            }
                            match item {
                                Ok(WorkerOut::Inline {
                                    seq,
                                    raw_len,
                                    hex_bytes,
                                }) => {
                                    bytes_done += raw_len as u64;
                                    seg_map.insert(seq, SegmentRef::Inline { hex_bytes });
                                }
                                Ok(WorkerOut::Dedup {
                                    seq,
                                    blob_id,
                                    uncompressed_len,
                                    stored_len,
                                    codec,
                                    dtype,
                                    tensor_name,
                                    chunk_index,
                                    base_blob_id,
                                }) => {
                                    bytes_done += u64::from(uncompressed_len);
                                    total_chunks += 1;
                                    deduped_bytes += u64::from(uncompressed_len);
                                    referenced_physical_bytes += stored_len;
                                    if codec.is_delta() {
                                        delta_chunks += 1;
                                    }
                                    seg_map.insert(
                                        seq,
                                        SegmentRef::Chunk {
                                            blob_id,
                                            uncompressed_len,
                                            stored_len,
                                            codec,
                                            dtype,
                                            tensor_name,
                                            chunk_index,
                                            base_blob_id,
                                        },
                                    );
                                }
                                Ok(WorkerOut::Compressed {
                                    seq,
                                    blob_id,
                                    raw_blake3,
                                    uncompressed_len,
                                    codec,
                                    dtype,
                                    tensor_name,
                                    chunk_index,
                                    base_blob_id,
                                    base_model_id,
                                    payload,
                                    sketch,
                                }) => {
                                    bytes_done += u64::from(uncompressed_len);
                                    total_chunks += 1;

                                    // Intra-model dedup check: if an identical chunk was already written in this run!
                                    if let Some(existing) = pack_writer.written_locs.get(&blob_id) {
                                        deduped_bytes += u64::from(uncompressed_len);
                                        referenced_physical_bytes += existing.len;
                                        if existing.codec.is_delta() {
                                            delta_chunks += 1;
                                        }
                                        seg_map.insert(
                                            seq,
                                            SegmentRef::Chunk {
                                                blob_id,
                                                uncompressed_len,
                                                stored_len: existing.len,
                                                codec: existing.codec,
                                                dtype,
                                                tensor_name,
                                                chunk_index,
                                                base_blob_id: existing.base_blob_id.clone(),
                                            },
                                        );
                                    } else {
                                        let base_blake3 = match &base_blob_id {
                                            Some(b) => match hex_to_hash32(b) {
                                                Ok(h) => h,
                                                Err(e) => {
                                                    abort_flag.store(true, Ordering::Release);
                                                    writer_err = Some(e);
                                                    break;
                                                }
                                            },
                                            None => [0u8; 32],
                                        };
                                        let hdr = ChunkHeader {
                                            codec,
                                            has_base: base_blob_id.is_some(),
                                            uncompressed_len,
                                            payload_len: payload.len() as u32,
                                            raw_blake3,
                                            base_blake3,
                                        };
                                        match pack_writer.append_blob(&blob_id, &hdr, &payload) {
                                            Ok(loc) => {
                                                new_physical_bytes += loc.len;
                                                referenced_physical_bytes += loc.len;
                                                if codec.is_delta() {
                                                    delta_chunks += 1;
                                                    if let Some(mid) = base_model_id {
                                                        base_models.insert(mid);
                                                    }
                                                } else if let Some(sk) = sketch {
                                                    new_sketches.push(SketchEntry {
                                                        blob_id: blob_id.clone(),
                                                        model_id: effective_model_id.clone(),
                                                        dtype,
                                                        uncompressed_len,
                                                        tensor_name: tensor_name.clone(),
                                                        chunk_index,
                                                        sketch: sk,
                                                    });
                                                }
                                                seg_map.insert(
                                                    seq,
                                                    SegmentRef::Chunk {
                                                        blob_id,
                                                        uncompressed_len,
                                                        stored_len: loc.len,
                                                        codec,
                                                        dtype,
                                                        tensor_name,
                                                        chunk_index,
                                                        base_blob_id,
                                                    },
                                                );
                                            }
                                            Err(e) => {
                                                abort_flag.store(true, Ordering::Release);
                                                writer_err = Some(e);
                                                break;
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    abort_flag.store(true, Ordering::Release);
                                    writer_err = Some(e);
                                    break;
                                }
                            }

                            if last_progress_at.elapsed().as_millis() >= 120 {
                                last_progress_at = Instant::now();
                                let elapsed = compress_start.elapsed().as_secs_f64().max(0.001);
                                on_progress(ProgressEvent {
                                    stage: "compressing".into(),
                                    model_title: input.title.clone(),
                                    current_file: rel_path.clone(),
                                    bytes_done,
                                    bytes_total: total_bytes,
                                    compressed_so_far: new_physical_bytes,
                                    deduped_so_far: deduped_bytes,
                                    delta_chunks_so_far: delta_chunks,
                                    speed_bps: (bytes_done as f64 / elapsed) as u64,
                                });
                                if is_cancelled() {
                                    abort_flag.store(true, Ordering::Release);
                                    writer_err = Some(io::Error::new(
                                        io::ErrorKind::Interrupted,
                                        "Archive cancelled",
                                    ));
                                    break;
                                }
                            }
                        }
                    } // `out_rx` is guaranteed dropped here, unblocking any workers waiting to send!

                    if writer_err.is_some() || is_cancelled() {
                        abort_flag.store(true, Ordering::Release);
                    }

                    let reader_res = reader_handle
                        .join()
                        .map_err(|_| io::Error::other("Reader thread panicked"))?;
                    let sha = sha_handle
                        .join()
                        .map_err(|_| io::Error::other("SHA-256 thread panicked"))?;

                    if let Some(err) = writer_err {
                        return Err(err);
                    }
                    if is_cancelled() {
                        return Err(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "Archive cancelled",
                        ));
                    }
                    let expected_segments = reader_res?;
                    if seg_map.len() != expected_segments {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "Incomplete archive stream for {rel_path}: got {} of {expected_segments} segments",
                                seg_map.len()
                            ),
                        ));
                    }
                    abort_guard.disarm();
                    Ok(sha)
                })?;

                let segments: Vec<SegmentRef> = seg_map.into_values().collect();
                archived_files.push(ArchivedFile {
                    rel_path: rel_path.clone(),
                    original_path: abs_path.to_string_lossy().into_owned(),
                    format: fmt.to_owned(),
                    byte_len: *file_len,
                    sha256: sha256_hex,
                    segments,
                });
            }
            Ok(())
        })();

        // Drop read pool handles before finalizing packs / potential GC
        drop(read_pool);

        if let Err(err) = pipeline_res {
            pack_writer.abort();
            let _ = self.gc_unlocked();
            return Err(err);
        }

        if is_cancelled() {
            pack_writer.abort();
            let _ = self.gc_unlocked();
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Archive cancelled",
            ));
        }

        // Seal final packfile (flush + sync_all + atomic rename into packs/) and update pack_index.json!
        let (new_locs, mut commit_guard) = pack_writer.finish()?;
        if !new_locs.is_empty() {
            for (k, v) in new_locs {
                pack_index.blobs.insert(k, v);
            }
            self.save_pack_index(&pack_index)?;
        }
        commit_guard.disarm();

        let compress_ms = compress_start.elapsed().as_millis() as u64;

        let mut manifest = ModelManifest {
            format_version: crate::format::FORMAT_VERSION,
            model_id: effective_model_id.clone(),
            title: effective_title.clone(),
            created_utc: now_utc(),
            source_root: input.source_root.clone(),
            source_repo: input.source_repo.clone(),
            mode,
            original_bytes: total_bytes,
            stored_bytes_at_archive: new_physical_bytes,
            deduped_bytes,
            delta_chunks,
            total_chunks,
            base_models: base_models.iter().cloned().collect(),
            verified_sha256: false,
            files: archived_files,
        };
        if let Err(err) = validate_manifest(&manifest) {
            let _ = self.gc_unlocked();
            return Err(err);
        }

        // 3. MANDATORY FULL IN-MEMORY DECODE + SHA-256 VERIFICATION BEFORE COMMIT!
        let verify_start = Instant::now();
        let verify_res = self.verify_manifest_in_memory(&manifest, cancel, |done, cur_file| {
            let elapsed = verify_start.elapsed().as_secs_f64().max(0.001);
            on_progress(ProgressEvent {
                stage: "verifying".into(),
                model_title: input.title.clone(),
                current_file: cur_file.to_owned(),
                bytes_done: done,
                bytes_total: total_bytes,
                compressed_so_far: new_physical_bytes,
                deduped_so_far: deduped_bytes,
                delta_chunks_so_far: delta_chunks,
                speed_bps: (done as f64 / elapsed) as u64,
            });
        });
        if let Err(err) = verify_res {
            let _ = self.gc_unlocked();
            return Err(err);
        }
        if is_cancelled() {
            let _ = self.gc_unlocked();
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Archive cancelled",
            ));
        }
        let verify_ms = verify_start.elapsed().as_millis() as u64;
        manifest.verified_sha256 = true;

        // 4. Atomic manifest commit + sketch index update
        on_progress(ProgressEvent {
            stage: "committing".into(),
            model_title: input.title.clone(),
            current_file: String::new(),
            bytes_done: total_bytes,
            bytes_total: total_bytes,
            compressed_so_far: new_physical_bytes,
            deduped_so_far: deduped_bytes,
            delta_chunks_so_far: delta_chunks,
            speed_bps: 0,
        });

        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let manifest_dest = self.manifest_path(&manifest.model_id)?;
        if let Err(err) = self.atomic_write(&manifest_dest, &manifest_bytes) {
            let _ = self.gc_unlocked();
            return Err(err);
        }

        if !new_sketches.is_empty() {
            let existing_ids: HashSet<String> = sketch_index
                .entries
                .iter()
                .map(|e| e.blob_id.clone())
                .collect();
            for s in new_sketches {
                if !existing_ids.contains(&s.blob_id) {
                    sketch_index.entries.push(s);
                }
            }
            let _ = self.save_sketch_index(&sketch_index);
        }

        on_progress(ProgressEvent {
            stage: "done".into(),
            model_title: input.title.clone(),
            current_file: String::new(),
            bytes_done: total_bytes,
            bytes_total: total_bytes,
            compressed_so_far: new_physical_bytes,
            deduped_so_far: deduped_bytes,
            delta_chunks_so_far: delta_chunks,
            speed_bps: 0,
        });

        Ok(ArchiveStats {
            model_id: manifest.model_id,
            title: manifest.title,
            original_bytes: total_bytes,
            new_physical_bytes,
            referenced_physical_bytes,
            deduped_bytes,
            delta_chunks,
            total_chunks,
            compress_ms,
            verify_ms,
            verified_sha256: true,
            base_models: base_models.into_iter().collect(),
            original_paths: manifest.files.into_iter().map(|f| f.original_path).collect(),
        })
    }

    /// Zero-barrier streaming parallel decoder used by both `verify_manifest_in_memory` and `restore_model`.
    fn stream_decode_file(
        &self,
        f: &ArchivedFile,
        pack_index: &PackIndex,
        pool: &PackHandlePool,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_chunk: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<(u64, String)> {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        if is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Operation cancelled",
            ));
        }

        let total_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let num_workers = total_cpus.saturating_sub(1).clamp(2, 16);
        let max_window = num_workers.clamp(2, 6);
        let qdepth = max_window;
        let abort_flag = Arc::new(AtomicBool::new(false));
        let window_gate = Arc::new((Mutex::new((0usize, false)), Condvar::new()));

        std::thread::scope(|scope| -> io::Result<(u64, String)> {
            // Channels and stop guard live INSIDE the scope so on ANY return, error, or panic:
            //   1. `out_rx` (consumed by `for` / dropped inside inner block) drops FIRST, waking
            //      any worker blocked in `tx_w.send(res)` so workers exit and drop `shared_rx`.
            //   2. `stop_guard` drops SECOND, setting `abort_flag` + `window_gate.1 = true` and
            //      notifying `cvar` so the dispatcher wakes immediately and drops `job_tx`.
            //   3. `std::thread::scope` joins dispatcher and workers with zero chance of deadlock.
            let stop_guard = DecodeStopGuard {
                abort: Arc::clone(&abort_flag),
                gate: Arc::clone(&window_gate),
            };
            let (job_tx, job_rx) = mpsc::sync_channel::<(usize, &SegmentRef)>(qdepth);
            let (out_tx, out_rx) = mpsc::sync_channel::<io::Result<(usize, Vec<u8>)>>(qdepth);
            let shared_rx = Arc::new(Mutex::new(job_rx));

            // Dispatcher feeds segments bounded by a sliding window to prevent unbounded reorder RAM
            let abort_d = Arc::clone(&abort_flag);
            let cancel_d = cancel.cloned();
            let gate_d = Arc::clone(&window_gate);
            let segs = &f.segments;
            scope.spawn(move || {
                let should_stop = || {
                    abort_d.load(Ordering::Acquire)
                        || cancel_d
                            .as_ref()
                            .is_some_and(|c| c.load(Ordering::Acquire))
                };
                for (seq, seg) in segs.iter().enumerate() {
                    let (lock, cvar) = &*gate_d;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while seq >= guard.0.saturating_add(max_window) && !guard.1 {
                        if should_stop() {
                            return;
                        }
                        let (g, _) = cvar
                            .wait_timeout(guard, Duration::from_millis(50))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = g;
                    }
                    if guard.1 || should_stop() {
                        break;
                    }
                    drop(guard);
                    if job_tx.send((seq, seg)).is_err() {
                        break;
                    }
                }
            });

            // N parallel decode workers using pooled packfile handles
            for _ in 0..num_workers {
                let rx_w = Arc::clone(&shared_rx);
                let tx_w = out_tx.clone();
                let abort_w = Arc::clone(&abort_flag);
                let cancel_w = cancel.cloned();
                let gate_w = Arc::clone(&window_gate);
                scope.spawn(move || loop {
                    let should_stop = || {
                        abort_w.load(Ordering::Acquire)
                            || cancel_w
                                .as_ref()
                                .is_some_and(|c| c.load(Ordering::Acquire))
                    };
                    if should_stop() {
                        break;
                    }
                    let next = {
                        let Ok(guard) = rx_w.lock() else { break };
                        guard.recv().ok()
                    };
                    let Some((seq, seg)) = next else { break };
                    if should_stop() {
                        break;
                    }

                    let res: io::Result<(usize, Vec<u8>)> = (|| match seg {
                        SegmentRef::Inline { hex_bytes } => Ok((seq, hex_decode(hex_bytes)?)),
                        SegmentRef::Chunk {
                            blob_id,
                            uncompressed_len,
                            codec,
                            base_blob_id,
                            ..
                        } => {
                            let bytes = self.read_blob_cached(
                                blob_id,
                                pack_index,
                                pool,
                                0,
                                Some((*codec, *uncompressed_len, base_blob_id.as_deref())),
                            )?;
                            if bytes.len() != *uncompressed_len as usize {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "Decoded blob length mismatch",
                                ));
                            }
                            Ok((seq, bytes))
                        }
                    })();

                    if res.is_err() {
                        abort_w.store(true, Ordering::Release);
                        let (lock, cvar) = &*gate_w;
                        lock.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
                        cvar.notify_all();
                    } else if should_stop() {
                        break;
                    }
                    if tx_w.send(res).is_err() {
                        break;
                    }
                });
            }
            drop(shared_rx);
            drop(out_tx);

            // Ordered reassembler + SHA-256 hasher
            let mut hasher = Sha256::new();
            let mut decoded_len = 0u64;
            let mut next_seq = 0usize;
            let mut reorder: BTreeMap<usize, Vec<u8>> = BTreeMap::new();

            let mut loop_err: Option<io::Error> = None;
            {
                for item in out_rx {
                    if is_cancelled() {
                        stop_guard.signal();
                        loop_err = Some(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "Operation cancelled",
                        ));
                        break;
                    }
                    let (seq, bytes) = match item {
                        Ok(v) => v,
                        Err(e) => {
                            stop_guard.signal();
                            loop_err = Some(e);
                            break;
                        }
                    };
                    reorder.insert(seq, bytes);
                    let mut advanced = false;
                    while let Some(buf) = reorder.remove(&next_seq) {
                        if is_cancelled() {
                            stop_guard.signal();
                            loop_err = Some(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "Operation cancelled",
                            ));
                            break;
                        }
                        hasher.update(&buf);
                        if let Err(e) = on_chunk(&buf) {
                            stop_guard.signal();
                            loop_err = Some(e);
                            break;
                        }
                        decoded_len += buf.len() as u64;
                        next_seq += 1;
                        advanced = true;
                    }
                    if loop_err.is_some() {
                        break;
                    }
                    if advanced {
                        let (lock, cvar) = &*window_gate;
                        lock.lock().unwrap_or_else(|e| e.into_inner()).0 = next_seq;
                        cvar.notify_all();
                    }
                }
            } // `out_rx` is guaranteed dropped here BEFORE `stop_guard` / thread joins.
            stop_guard.signal();

            if let Some(e) = loop_err {
                return Err(e);
            }
            if is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Operation cancelled",
                ));
            }
            if next_seq != f.segments.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Incomplete segment stream during decode",
                ));
            }
            Ok((decoded_len, hex_encode(&hasher.finalize())))
        })
    }

    #[cfg(test)]
    pub(crate) fn decode_model_with_chunk_hook(
        &self,
        model_id: &str,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_chunk: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let manifest = self.load_manifest(model_id)?;
        let pack_index = self.load_pack_index()?;
        let pool = PackHandlePool::new(self.root.join("packs"));
        for f in &manifest.files {
            self.stream_decode_file(f, &pack_index, &pool, cancel, &mut on_chunk)?;
        }
        Ok(())
    }

    /// Reconstruct every file in a manifest completely in memory and verify SHA-256 bit-for-bit.
    pub fn verify_manifest_in_memory(
        &self,
        manifest: &ModelManifest,
        cancel: Option<&Arc<AtomicBool>>,
        on_bytes: impl FnMut(u64, &str),
    ) -> io::Result<()> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Operation cancelled",
            ));
        }
        validate_manifest(manifest)?;
        let pack_index = self.load_pack_index()?;
        self.verify_segments(manifest, &pack_index, cancel, on_bytes, |_, _| {})
    }

    fn verify_segments(
        &self,
        manifest: &ModelManifest,
        pack_index: &PackIndex,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_bytes: impl FnMut(u64, &str),
        mut on_segment: impl FnMut(&SegmentRef, &[u8]),
    ) -> io::Result<()> {
        let pool = PackHandlePool::new(self.root.join("packs"));
        let mut verified_total = 0u64;
        let mut last_tick = Instant::now();

        for f in &manifest.files {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Operation cancelled",
                ));
            }
            let mut segments = f.segments.iter();
            let (decoded_len, actual_sha) =
                self.stream_decode_file(f, pack_index, &pool, cancel, |chunk| {
                    if let Some(segment) = segments.next() {
                        on_segment(segment, chunk);
                    }
                    verified_total += chunk.len() as u64;
                    if last_tick.elapsed().as_millis() >= 120 {
                        last_tick = Instant::now();
                        on_bytes(verified_total, &f.rel_path);
                    }
                    Ok(())
                })?;
            on_bytes(verified_total, &f.rel_path);

            if decoded_len != f.byte_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Verification failed for {}: reconstructed {} bytes, expected {}",
                        f.rel_path, decoded_len, f.byte_len
                    ),
                ));
            }
            if actual_sha != f.sha256 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "SHA-256 verification FAILED for {}: expected {}, got {}",
                        f.rel_path, f.sha256, actual_sha
                    ),
                ));
            }
        }
        Ok(())
    }

    pub fn verify_model(
        &self,
        model_id: &str,
        cancel: Option<&Arc<AtomicBool>>,
        on_bytes: impl FnMut(u64, &str),
    ) -> io::Result<ModelManifest> {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        if is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Operation cancelled",
            ));
        }

        self.verify_and_pin(model_id, cancel, on_bytes).map(|(manifest, _)| manifest)
    }

    /// Keep the verified snapshot protected against store deletion through source removal.
    pub fn verify_and_pin(
        &self,
        model_id: &str,
        cancel: Option<&Arc<AtomicBool>>,
        on_bytes: impl FnMut(u64, &str),
    ) -> io::Result<(ModelManifest, File)> {
        let shared = self.lock_shared()?;
        let manifest = self.load_manifest(model_id)?;
        self.verify_manifest_in_memory(&manifest, cancel, on_bytes)?;
        Ok((manifest, shared))
    }

    /// Restore an archived model to `dest_dir` (refusing to overwrite existing files unless `overwrite` is true),
    /// staging every file on the destination volume, verifying SHA-256 on the fly, and atomically renaming into place.
    pub fn restore_model(
        &self,
        model_id: &str,
        dest_dir: impl AsRef<Path>,
        overwrite: bool,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_progress: impl FnMut(ProgressEvent),
    ) -> io::Result<Vec<PathBuf>> {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        if is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Operation cancelled",
            ));
        }

        let _shared = self.lock_shared()?;
        let manifest = self.load_manifest(model_id)?;
        let dest_dir = dest_dir.as_ref();
        // On Linux, checking just the leaf misses a symlink in an ancestor
        // when restoring to a new subdirectory below an existing folder.
        #[cfg(target_os = "linux")]
        {
            let absolute = std::path::absolute(dest_dir)?;
            let relative = absolute.strip_prefix("/").map_err(io::Error::other)?;
            create_dir_no_symlink(Path::new("/"), relative)?;
        }
        #[cfg(not(target_os = "linux"))]
        match fs::symlink_metadata(dest_dir) {
            Ok(meta) => {
                if linked(&meta) || !meta.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Refusing symlink or non-directory destination: {}", dest_dir.display()),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir_all(dest_dir)?;
            }
            Err(e) => return Err(e),
        }

        // Collision preflight check before writing any bytes (symlink_metadata catches dangling symlinks too)
        for f in &manifest.files {
            let rel = sanitize_rel_path(&f.rel_path)?;
            let target = dest_dir.join(&rel);
            match fs::symlink_metadata(&target) {
                Ok(meta) => {
                    if linked(&meta) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Refusing to restore over symlink: {}", target.display()),
                        ));
                    }
                    if !overwrite {
                        return Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            format!(
                                "Destination file already exists (refusing silent overwrite): {}",
                                target.display()
                            ),
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }

        let pack_index = self.load_pack_index()?;
        let pool = PackHandlePool::new(self.root.join("packs"));
        let start = Instant::now();
        let mut done_bytes = 0u64;
        let mut last_tick = Instant::now();
        let mut restored_paths = Vec::with_capacity(manifest.files.len());
        // Own each staging file immediately after create_new, including during unwinding.
        struct Staging(Vec<(PathBuf, PathBuf)>);
        impl Drop for Staging {
            fn drop(&mut self) {
                for (path, _) in &self.0 { let _ = fs::remove_file(path); }
            }
        }
        let mut staged_pairs = Staging(Vec::new());

        for f in &manifest.files {
            if is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Operation cancelled",
                ));
            }
            let rel = sanitize_rel_path(&f.rel_path)?;
            if let Some(rel_parent) = Path::new(&rel).parent() {
                if !rel_parent.as_os_str().is_empty() {
                    create_dir_no_symlink(dest_dir, rel_parent)?;
                }
            }
            let final_path = dest_dir.join(&rel);
            let fname = final_path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid restore filename"))?;
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let tmp_path = final_path.with_file_name(format!(
                "{fname}.llma-restore-{}-{seq}-{nanos}.tmp",
                std::process::id()
            ));

            let res: io::Result<()> = (|| {
                let out_file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)?;
                staged_pairs.0.push((tmp_path.clone(), final_path.clone()));
                let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);

                let (written, actual_sha) =
                    self.stream_decode_file(f, &pack_index, &pool, cancel, |chunk| {
                        writer.write_all(chunk)?;
                        done_bytes += chunk.len() as u64;
                        if last_tick.elapsed().as_millis() >= 120 {
                            last_tick = Instant::now();
                            let elapsed = start.elapsed().as_secs_f64().max(0.001);
                            on_progress(ProgressEvent {
                                stage: "restoring".into(),
                                model_title: manifest.title.clone(),
                                current_file: f.rel_path.clone(),
                                bytes_done: done_bytes,
                                bytes_total: manifest.original_bytes,
                                compressed_so_far: 0,
                                deduped_so_far: 0,
                                delta_chunks_so_far: 0,
                                speed_bps: (done_bytes as f64 / elapsed) as u64,
                            });
                        }
                        Ok(())
                    })?;

                writer.flush()?;
                writer.get_ref().sync_all()?;
                if written != f.byte_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Restored byte length mismatch",
                    ));
                }
                if actual_sha != f.sha256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Restored SHA-256 mismatch for {}: expected {}, got {}",
                            f.rel_path, f.sha256, actual_sha
                        ),
                    ));
                }
                Ok(())
            })();

            res?;
        }

        if is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Operation cancelled",
            ));
        }

        // Publish all verified files atomically (cleaning up remaining staged files on any error)
        let mut iter = std::mem::take(&mut staged_pairs.0).into_iter();
        while let Some((tmp_path, final_path)) = iter.next() {
            let publish_res = if overwrite {
                atomic_replace(&tmp_path, &final_path)
            } else {
                non_replacing_publish(&tmp_path, &final_path)
            };
            if let Err(e) = publish_res {
                let _ = fs::remove_file(&tmp_path);
                for (rem_tmp, _) in iter {
                    let _ = fs::remove_file(rem_tmp);
                }
                return Err(e);
            }
            restored_paths.push(final_path);
        }

        on_progress(ProgressEvent {
            stage: "done".into(),
            model_title: manifest.title.clone(),
            current_file: String::new(),
            bytes_done: manifest.original_bytes,
            bytes_total: manifest.original_bytes,
            compressed_so_far: 0,
            deduped_so_far: 0,
            delta_chunks_so_far: 0,
            speed_bps: 0,
        });

        Ok(restored_paths)
    }

    /// Export a single archived model (plus all its required standalone & base blobs) to a portable `.llma` file.
    pub fn export_cold_archive(
        &self,
        model_id: &str,
        out_path: impl AsRef<Path>,
    ) -> io::Result<u64> {
        self.export_cold_archive_with_progress(model_id, out_path, None, |_, _, _| {})
    }

    /// Export a single archived model to a portable `.llma` file with progress and cancellation.
    pub fn export_cold_archive_with_progress<F>(
        &self,
        model_id: &str,
        out_path: impl AsRef<Path>,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_progress: F,
    ) -> io::Result<u64>
    where
        F: FnMut(&str, u64, u64),
    {
        let _shared = self.lock_shared()?;
        let mut manifest = self.load_manifest(model_id)?;
        manifest.source_root.clear();
        for file in &mut manifest.files { file.original_path.clear(); }
        let req_blobs = Self::manifest_required_blobs(&manifest);
        let manifest_json = serde_json::to_vec(&manifest)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let pack_index = self.load_pack_index()?;
        let pool = PackHandlePool::new(self.root.join("packs"));

        let total_bytes: u64 = req_blobs
            .iter()
            .map(|id| self.blob_disk_size(id, &pack_index))
            .sum();
        on_progress("exporting", 0, total_bytes);

        let out_path = out_path.as_ref();
        if out_path.try_exists()? {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "Choose a new archive filename. The existing file was left untouched."));
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let out_fname = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid export filename"))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let tmp_path = out_path.with_file_name(format!(
            "{out_fname}.llma-{}-{seq}-{nanos}.tmp",
            std::process::id()
        ));
        let res: io::Result<u64> = (|| {
            let f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
            let mut hasher = blake3::Hasher::new();

            let mut write_hashed = |data: &[u8]| -> io::Result<()> {
                w.write_all(data)?;
                hasher.update(data);
                Ok(())
            };

            write_hashed(&EXPORT_MAGIC)?;
            write_hashed(&(manifest_json.len() as u64).to_le_bytes())?;
            write_hashed(&manifest_json)?;
            write_hashed(&(req_blobs.len() as u64).to_le_bytes())?;

            let mut done_bytes = 0u64;
            for blob_id in &req_blobs {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "Export cancelled"));
                }
                let id_bytes = hex_to_hash32(blob_id)?;
                let raw_record = self.read_raw_record(blob_id, &pack_index, &pool)?;
                write_hashed(&id_bytes)?;
                write_hashed(&(raw_record.len() as u64).to_le_bytes())?;
                write_hashed(&raw_record)?;
                done_bytes = done_bytes.saturating_add(raw_record.len() as u64);
                on_progress("exporting", done_bytes.min(total_bytes), total_bytes);
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "Export cancelled"));
            }
            on_progress("finalizing", total_bytes, total_bytes);
            let trailer = *hasher.finalize().as_bytes();
            w.write_all(&trailer)?;
            w.flush()?;
            w.get_ref().sync_all()?;
            Ok(w.get_ref().metadata()?.len())
        })();

        match res {
            Ok(len) => {
                if let Err(e) = non_replacing_publish(&tmp_path, out_path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(e);
                }
                Ok(len)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }

    /// Import a portable `.llma` single-file cold archive into the Pack Store and verify SHA-256.
    pub fn import_cold_archive(&self, llma_path: impl AsRef<Path>) -> io::Result<ModelManifest> {
        self.import_cold_archive_with_progress(llma_path, None, |_, _, _| {})
    }

    /// Import a portable `.llma` single-file cold archive with progress and cancellation.
    pub fn import_cold_archive_with_progress<F>(
        &self,
        llma_path: impl AsRef<Path>,
        cancel: Option<&Arc<AtomicBool>>,
        mut on_progress: F,
    ) -> io::Result<ModelManifest>
    where
        F: FnMut(&str, u64, u64),
    {
        let _store_lock = self.lock_exclusive()?;
        let llma_path = llma_path.as_ref();

        // Open once to eliminate TOCTOU between BLAKE3 trailer verification and parsing
        let raw_file = File::open(llma_path)?;
        let file_len = raw_file.metadata()?.len();
        if file_len < (EXPORT_MAGIC.len() + 8 + 8 + 32) as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Truncated .llma cold archive",
            ));
        }

        let mut f = BufReader::with_capacity(512 * 1024, raw_file);
        let payload_len = file_len - 32;
        on_progress("verifying_container", 0, payload_len);
        // First verify container BLAKE3 trailer over `[0, file_len - 32)`
        {
            let mut hasher = blake3::Hasher::new();
            let mut rem = payload_len;
            let mut checked = 0u64;
            let mut last_emit = 0u64;
            let mut buf = vec![0u8; 256 * 1024];
            while rem > 0 {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "Import cancelled"));
                }
                let to_read = (rem as usize).min(buf.len());
                f.read_exact(&mut buf[..to_read])?;
                hasher.update(&buf[..to_read]);
                rem -= to_read as u64;
                checked = checked.saturating_add(to_read as u64);
                if checked - last_emit >= 4 * 1024 * 1024 || rem == 0 {
                    last_emit = checked;
                    on_progress("verifying_container", checked, payload_len);
                }
            }
            let mut trailer = [0u8; 32];
            f.read_exact(&mut trailer)?;
            if trailer != *hasher.finalize().as_bytes() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    ".llma container integrity check failed (BLAKE3 mismatch)",
                ));
            }
        }

        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "Import cancelled"));
        }

        // Rewind the same verified file handle to parse
        f.seek(SeekFrom::Start(0))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if magic != EXPORT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid .llma magic header",
            ));
        }
        let mut u64_buf = [0u8; 8];
        f.read_exact(&mut u64_buf)?;
        let manifest_len_u64 = u64::from_le_bytes(u64_buf);
        if manifest_len_u64 == 0 || manifest_len_u64 > MAX_MANIFEST_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid manifest size in .llma archive",
            ));
        }
        let manifest_len = manifest_len_u64 as usize;
        let mut manifest_bytes = vec![0u8; manifest_len];
        f.read_exact(&mut manifest_bytes)?;
        let mut manifest: ModelManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        validate_manifest(&manifest)?;

        // Reject extreme logical expansion bombs on untrusted archives
        if manifest.original_bytes > MIN_EXPANSION_CHECK_BYTES
            && manifest.original_bytes > file_len.saturating_mul(MAX_IMPORT_EXPANSION_RATIO)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Refusing .llma archive with excessive logical expansion ratio",
            ));
        }

        // Never allow an imported archive to clobber an existing archived model
        let manifest_dest = self.manifest_path(&manifest.model_id)?;
        if manifest_dest.exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "An archived model with id '{}' already exists in this store",
                    manifest.model_id
                ),
            ));
        }

        // Strip untrusted origin paths from external archives and clear verified flag until re-verified
        manifest.source_root.clear();
        manifest.source_repo = manifest.source_repo.take().filter(|repo| {
            let mut parts = repo.split('/');
            matches!((parts.next(), parts.next(), parts.next()), (Some(owner), Some(name), None)
                if !owner.is_empty() && owner.len() <= 96
                    && !name.is_empty() && name.len() <= 96
                    && [owner, name].iter().all(|p| {
                        !p.starts_with(['.', '-'])
                            && !p.ends_with(['.', '-'])
                            && !p.contains("..")
                            && !p.contains("--")
                            && p.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                    }))
        });
        manifest.verified_sha256 = false;
        for file_entry in &mut manifest.files {
            file_entry.original_path.clear();
        }

        let required_blobs = Self::manifest_required_blobs(&manifest);

        f.read_exact(&mut u64_buf)?;
        let blob_count = u64::from_le_bytes(u64_buf);
        if blob_count > 5_000_000 || blob_count as usize > required_blobs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Blob count exceeds manifest requirements or safety limit",
            ));
        }

        self.check_pack_index_capacity(blob_count)?;

        let mut pack_index = self.load_pack_index()?;
        // A hard crash after sealing pack one must not look like a lost index.
        if !self.pack_index_path().try_exists()? {
            self.save_pack_index(&pack_index)?;
        }
        let mut pack_writer = PackWriter::new(&self.root)?;

        on_progress("importing", 0, payload_len);
        let ingest_res: io::Result<()> = (|| {
            let mut ingested = 0u64;
            for _ in 0..blob_count {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "Import cancelled"));
                }
                let mut id_bytes = [0u8; 32];
                f.read_exact(&mut id_bytes)?;
                let blob_id = hex_encode(&id_bytes);
                if !required_blobs.contains(&blob_id) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Refusing unreferenced blob entry in .llma archive",
                    ));
                }
                f.read_exact(&mut u64_buf)?;
                let blen = u64::from_le_bytes(u64_buf);
                if blen < CHUNK_HEADER_LEN as u64
                    || blen > (crate::format::MAX_CHUNK_BYTES + 2 * 1024 * 1024) as u64
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Blob length out of bounds in .llma archive",
                    ));
                }
                let mut raw_blob = vec![0u8; blen as usize];
                f.read_exact(&mut raw_blob)?;
                let hdr = ChunkHeader::decode(&raw_blob[..CHUNK_HEADER_LEN])?;
                if hdr.raw_blake3 != id_bytes
                    || hdr.payload_len as usize != raw_blob.len() - CHUNK_HEADER_LEN
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Corrupted blob entry in .llma archive",
                    ));
                }
                if self
                    .lookup_existing_blob(&blob_id, &id_bytes, &pack_index)
                    .is_none()
                    && !pack_writer.written_locs.contains_key(&blob_id)
                {
                    pack_writer.append_blob(&blob_id, &hdr, &raw_blob[CHUNK_HEADER_LEN..])?;
                }
                ingested = ingested.saturating_add(blen + 40);
                on_progress("importing", ingested.min(payload_len), payload_len);
            }
            // Ensure no unparsed trailing bytes exist before the 32-byte BLAKE3 trailer
            let pos = f.stream_position()?;
            if pos != file_len - 32 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unexpected trailing bytes in .llma archive",
                ));
            }
            Ok(())
        })();

        if let Err(err) = ingest_res {
            pack_writer.abort();
            let _ = self.gc_unlocked();
            return Err(err);
        }

        let (new_locs, mut commit_guard) = match pack_writer.finish() {
            Ok(res) => res,
            Err(err) => {
                let _ = self.gc_unlocked();
                return Err(err);
            }
        };
        if !new_locs.is_empty() {
            for (k, v) in new_locs {
                pack_index.blobs.insert(k, v);
            }
            self.save_pack_index(&pack_index)?;
        }
        commit_guard.disarm();

        // Verify full decode + BLAKE3 + SHA-256 before committing manifest, and collect
        // standalone chunk sketches in the same pass so future archives can delta-compress
        // against imported base models without any extra disk reads.
        let verify_total = manifest.original_bytes;
        on_progress("verifying", 0, verify_total);
        let mut imported_sketches: Vec<SketchEntry> = Vec::new();
        let mut seen_sketches = HashSet::new();
        let verify_res = self.verify_segments(
            &manifest,
            &pack_index,
            cancel,
            |done, _| on_progress("verifying", done, verify_total),
            |segment, chunk| {
                if let SegmentRef::Chunk {
                    blob_id,
                    uncompressed_len,
                    codec,
                    dtype,
                    tensor_name,
                    chunk_index,
                    ..
                } = segment
                {
                    if !codec.is_delta() && seen_sketches.insert(blob_id.clone()) {
                        imported_sketches.push(SketchEntry {
                            blob_id: blob_id.clone(),
                            model_id: manifest.model_id.clone(),
                            dtype: *dtype,
                            uncompressed_len: *uncompressed_len,
                            tensor_name: tensor_name.clone(),
                            chunk_index: *chunk_index,
                            sketch: TensorSketch::compute(chunk, *dtype),
                        });
                    }
                }
            },
        );
        if let Err(err) = verify_res {
            let _ = self.gc_unlocked();
            return Err(err);
        }

        manifest.verified_sha256 = true;
        let pretty = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if let Err(err) = self.atomic_write(&manifest_dest, &pretty) {
            let _ = self.gc_unlocked();
            return Err(err);
        }
        if !imported_sketches.is_empty() {
            let mut sketch_index = self.load_sketch_index();
            let existing_ids: HashSet<String> = sketch_index
                .entries
                .iter()
                .map(|e| e.blob_id.clone())
                .collect();
            let mut added = false;
            for s in imported_sketches {
                if !existing_ids.contains(&s.blob_id) {
                    sketch_index.entries.push(s);
                    added = true;
                }
            }
            if added {
                let _ = self.save_sketch_index(&sketch_index);
            }
        }
        Ok(manifest)
    }
}

/// Helper to build an `ArchiveInput` from a file or directory on disk (used by CLI & benchmarks).
pub fn collect_input_from_path(
    path: &Path,
    model_id: Option<&str>,
    title: Option<&str>,
) -> io::Result<ArchiveInput> {
    let meta = fs::metadata(path)?;
    let (source_root, files, default_name) = if meta.is_file() {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid file name"))?
            .to_owned();
        let root = path
            .parent()
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_owned();
        (root, vec![(path.to_path_buf(), fname)], stem)
    } else if meta.is_dir() {
        let mut files = Vec::new();
        collect_dir_recursive(path, path, &mut files)?;
        files.sort_by(|a, b| a.1.cmp(&b.1));
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_owned();
        (path.to_string_lossy().into_owned(), files, name)
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Path is neither a regular file nor directory",
        ));
    };

    let clean_title = title.unwrap_or(&default_name).to_owned();
    let clean_id = model_id
        .map(str::to_owned)
        .unwrap_or_else(|| sanitize_model_id(&clean_title));

    Ok(ArchiveInput {
        model_id: clean_id,
        title: clean_title,
        source_root,
        source_repo: None,
        files,
    })
}

fn collect_dir_recursive(
    base: &Path,
    cur: &Path,
    out: &mut Vec<(PathBuf, String)>,
) -> io::Result<()> {
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            collect_dir_recursive(base, &p, out)?;
        } else if ft.is_file() {
            let rel = p
                .strip_prefix(base)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?
                .to_string_lossy()
                .replace('\\', "/");
            out.push((p, rel));
        }
    }
    Ok(())
}

pub fn sanitize_model_id(name: &str) -> String {
    let mut id: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while id.contains("--") {
        id = id.replace("--", "-");
    }
    let id = id.trim_matches(['-', '_', '.']).to_owned();
    let short = if id.len() > 64 {
        id[..64].trim_end_matches(['-', '_', '.']).to_owned()
    } else {
        id
    };
    let suffix = hex_encode(&blake3::hash(name.as_bytes()).as_bytes()[..4]);
    if short.is_empty() {
        format!("model-{suffix}")
    } else {
        format!("{short}-{suffix}")
    }
}
