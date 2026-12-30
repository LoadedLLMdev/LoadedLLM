use crate::{
    database::Database,
    hub,
    model::*,
    scanner,
    secure_fs::{Directory, FileAccess},
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashSet},
    ffi::OsStr,
    fs::File,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

const DEFAULT_LOCK_RETRY_TIMEOUT: Duration = Duration::from_millis(2500);
const LOCK_RETRY_INTERVAL: Duration = Duration::from_millis(50);

fn is_lock_contention(error: &std::io::Error) -> bool {
    if error.kind() == std::io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_SHARING_VIOLATION (32) or ERROR_LOCK_VIOLATION (33)
        if matches!(error.raw_os_error(), Some(32 | 33)) {
            return true;
        }
    }
    #[cfg(unix)]
    {
        if error.raw_os_error().is_some_and(|code| code == libc::EWOULDBLOCK || code == libc::EAGAIN) {
            return true;
        }
    }
    false
}

fn acquire_library_lock(directory: &Directory, timeout: Duration) -> Result<File, String> {
    let deadline = Instant::now() + timeout;
    loop {
        match directory.file(OsStr::new("library.lock"), FileAccess::Lock) {
            Ok(lock) => return Ok(lock),
            Err(error) if is_lock_contention(&error) => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(
                        "LoadedLLM is already running and using this library. Switch to the open window or close it before launching LoadedLLM again."
                            .into(),
                    );
                }
                thread::sleep(LOCK_RETRY_INTERVAL.min(deadline.saturating_duration_since(now)));
            }
            Err(error) => {
                return Err(format!("Could not safely lock the library: {error}"));
            }
        }
    }
}

pub struct Inner {
    pub catalog: Catalog,
    pub(crate) revision: u64,
    token_issue: Option<&'static str>,
}

pub struct Library {
    pub inner: Mutex<Inner>,
    pub data_dir: PathBuf,
    pub archive: Mutex<crate::archive::ArchiveState>,
    pub job_start: Mutex<()>,
    pub archive_refresh: Mutex<()>,
    pub quant: Mutex<crate::quantize::QuantState>,
    credential_lock: Mutex<()>,
    database: Database,
    _lock: File,
    scanning: AtomicBool,
    pending: AtomicBool,
    matching: AtomicBool,
    pub workers: Mutex<HashSet<String>>,
    pub error: Mutex<Option<String>>,
    drives: Mutex<BTreeMap<String, DriveSpace>>,
}

#[derive(Clone, Serialize, PartialEq)]
struct DriveSpace {
    free: u64,
    total: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct View {
    revision: u64,
    roots: Vec<Root>,
    files: Vec<Record>,
    profiles: BTreeMap<String, Profile>,
    remote: BTreeMap<String, Card>,
    collections: Vec<String>,
    offline: bool,
    auto_lookup: bool,
    scanning: bool,
    error: Option<String>,
    drives: BTreeMap<String, DriveSpace>,
    archive_store: String,
    hf_token_configured: bool,
    hf_token_issue: Option<&'static str>,
}

// The pack index and shared chunks must stay together, even when the user
// later reorders or removes library folders.
fn select_archive_store(cat: &mut Catalog, data_dir: &Path) {
    if cat.archive_store.as_ref().is_some_and(|p| !p.trim().is_empty()) {
        return;
    }

    let legacy = data_dir.join("archive-store");
    // Never strand a populated legacy store or mistake a read error for an empty store.
    let legacy_data = ["manifests", "packs", "recipes", ".staging"].iter().any(|sub| {
        match Directory::open(&legacy.join(sub)).and_then(|d| d.entries(1)) {
            Ok(entries) => !entries.is_empty(),
            Err(e) => e.kind() != std::io::ErrorKind::NotFound,
        }
    });
    let path = if legacy_data {
        legacy
    } else {
        let Some(root) = cat.roots.first() else { return };
        PathBuf::from(display_path(&root.path)).join("LoadedLLM Archives")
    };
    cat.archive_store = Some(path_key(&path));
}

impl Library {
    pub fn open(dir: PathBuf) -> Result<Arc<Self>, String> {
        Self::open_with_lock_timeout(dir, DEFAULT_LOCK_RETRY_TIMEOUT)
    }

    pub fn open_with_lock_timeout(
        dir: PathBuf,
        lock_timeout: Duration,
    ) -> Result<Arc<Self>, String> {
        let directory = Directory::create_tree(&dir).map_err(|error| error.to_string())?;
        let _ = directory.restrict_private();
        let lock = acquire_library_lock(&directory, lock_timeout)?;
        let (database, mut catalog) = Database::open(directory)?;
        select_archive_store(&mut catalog, &dir);
        for card in catalog.cards.values_mut() {
            hub::correct_repository_facts(card);
        }
        for download in catalog.downloads.values_mut() {
            if matches!(download.state.as_str(), "running" | "queued") {
                download.state = "paused".into();
            }
            download.speed = 0;
        }
        database.save(&catalog)?;
        Ok(Arc::new(Self {
            inner: Mutex::new(Inner {
                catalog,
                revision: 1,
                token_issue: None,
            }),
            data_dir: dir,
            archive: Mutex::new(crate::archive::ArchiveState::default()),
            job_start: Mutex::new(()),
            archive_refresh: Mutex::new(()),
            quant: Mutex::new(crate::quantize::QuantState::default()),
            credential_lock: Mutex::new(()),
            database,
            _lock: lock,
            scanning: AtomicBool::new(false),
            pending: AtomicBool::new(false),
            matching: AtomicBool::new(false),
            workers: Mutex::new(HashSet::new()),
            error: Mutex::new(None),
            drives: Mutex::new(BTreeMap::new()),
        }))
    }

    pub fn archive_store_dir(&self) -> PathBuf {
        let custom = self
            .inner
            .lock()
            .unwrap()
            .catalog
            .archive_store
            .clone();
        match custom {
            Some(path) if !path.trim().is_empty() => PathBuf::from(display_path(&path)),
            _ => self.data_dir.join("archive-store"),
        }
    }

    pub fn edit<T>(
        &self,
        change: impl FnOnce(&mut Catalog) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut inner = self.inner.lock().unwrap();
        let mut proposed = inner.catalog.clone();
        let result = change(&mut proposed)?;
        if proposed != inner.catalog {
            self.database.save(&proposed)?;
            inner.catalog = proposed;
            inner.revision += 1;
        }
        Ok(result)
    }

    pub fn view(&self, revision: u64) -> Option<View> {
        let inner = self.inner.lock().unwrap();
        if revision == inner.revision {
            return None;
        }
        let cat = &inner.catalog;
        let groups: HashSet<_> = cat.files.values().map(|r| &r.group).collect();
        let remote = groups
            .into_iter()
            .filter_map(|group| {
                let repo = cat
                    .profiles
                    .get(group)
                    .and_then(|p| p.repo.as_ref())
                    .or_else(|| cat.automatic.get(group))?;
                let mut summary = cat
                    .cards
                    .get(repo)
                    .map(|card| Card {
                        id: card.id.clone(),
                        revision: card.revision.clone(),
                        facts: card.facts.clone(),
                        ..Card::default()
                    })
                    .unwrap_or_else(|| Card {
                        id: repo.clone(),
                        ..Card::default()
                    });
                if summary.id.is_empty() {
                    summary.id.clone_from(repo);
                }
                Some((group.clone(), summary))
            })
            .collect();
        let files = cat
            .files
            .values()
            .map(|file| Record {
                metadata: BTreeMap::new(),
                ..file.summary()
            })
            .collect();
        let archive_store = match &cat.archive_store {
            Some(p) if !p.trim().is_empty() => display_path(p),
            _ => self.data_dir.join("archive-store").to_string_lossy().into_owned(),
        };
        Some(View {
            revision: inner.revision,
            roots: cat.roots.clone(),
            files,
            profiles: cat.profiles.clone(),
            remote,
            collections: cat.collections.clone(),
            offline: cat.offline,
            auto_lookup: cat.auto_lookup,
            scanning: self.scanning.load(Ordering::Acquire),
            error: self.error.lock().unwrap().clone(),
            drives: self.drives.lock().unwrap().clone(),
            archive_store,
            hf_token_configured: hub::has_token(),
            hf_token_issue: inner.token_issue,
        })
    }

    pub fn load_token(&self, interactive: bool) {
        let _guard = self.credential_lock.lock().unwrap();
        let result = crate::credentials::load(&self.data_dir, interactive);
        let mut inner = self.inner.lock().unwrap();
        inner.token_issue = result.as_ref().err().copied();
        hub::set_token(result.ok().flatten());
        inner.revision += 1;
    }

    pub fn set_hf_token(&self, token: String) -> Result<bool, String> {
        let _guard = self.credential_lock.lock().unwrap();
        let trimmed = token.trim();
        let result = crate::credentials::update(&self.data_dir, trimmed);
        let mut inner = self.inner.lock().unwrap();
        inner.token_issue = result.as_ref().err().copied();
        inner.revision += 1;
        if result.is_ok() || trimmed.is_empty() {
            hub::set_token((!trimmed.is_empty()).then(|| trimmed.to_owned()));
        }
        result.map(|_| !trimmed.is_empty()).map_err(str::to_owned)
    }

    pub fn activity(&self, scanning: bool) {
        self.scanning.store(scanning, Ordering::Release);
        self.inner.lock().unwrap().revision += 1;
    }

    pub fn set_error(&self, error: Option<String>) {
        let mut inner = self.inner.lock().unwrap();
        let mut current = self.error.lock().unwrap();
        if *current != error {
            *current = error;
            inner.revision += 1;
        }
    }

    pub fn request_scan(self: &Arc<Self>, manual: bool) {
        if crate::updates::is_updating() {
            return;
        }
        if manual {
            self.pending.store(true, Ordering::Release);
        }
        if self
            .scanning
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let library = Arc::clone(self);
        thread::spawn(move || {
            struct ScanGuard<'a>(&'a Library);
            impl Drop for ScanGuard<'_> {
                fn drop(&mut self) {
                    self.0.activity(false);
                }
            }
            let _guard = ScanGuard(&library);
            library.pending.store(false, Ordering::Release);
            if manual {
                library.activity(true);
            }
            match library.scan() {
                Ok(()) => library.set_error(None),
                Err(error) => library.set_error(Some(error)),
            }
            drop(_guard);
            if library.pending.swap(false, Ordering::AcqRel) {
                library.request_scan(true);
            }
            library.auto_match();
        });
    }

    #[cfg(test)]
    pub fn scan_now(&self) -> Result<(), String> {
        self.scan()
    }

    fn scan(&self) -> Result<(), String> {
        let (roots, known) = {
            let inner = self.inner.lock().unwrap();
            let cat = &inner.catalog;
            (cat.roots.clone(), cat.files.clone())
        };
        let mut scanned = BTreeMap::new();
        let mut root_states = BTreeMap::new();
        let mut drives = BTreeMap::new();
        let mut budget = scanner::INITIAL_INDEX_BUDGET;
        let archive_path = self.archive_store_dir();
        let archive_configured = self
            .inner
            .lock()
            .unwrap()
            .catalog
            .archive_store
            .as_ref()
            .is_some_and(|p| !p.trim().is_empty());
        for root in &roots {
            let scan = scanner::scan_root_excluding(root, &known, &mut budget, Some(&archive_path));
            if scan.issue.is_some() {
                scanned.extend(
                    known
                        .values()
                        .filter(|file| file.root == root.path)
                        .map(|file| (file.path.clone(), file.clone())),
                );
            }
            if let Some((free, total)) = scan.space {
                drives.insert(drive_key(&root.path), DriveSpace { free, total });
            }
            root_states.insert(root.path.clone(), (scan.issue, scan.skipped, scan.identity));
            scanned.extend(
                scan.records
                    .into_iter()
                    .map(|record| (record.path.clone(), record)),
            );
        }
        if archive_configured {
            let archive_drive = drive_key(&archive_path.to_string_lossy());
            if !drives.contains_key(&archive_drive) {
                if let Ok((free, total)) = Directory::open(&archive_path).and_then(|d| d.space()) {
                    drives.insert(archive_drive, DriveSpace { free, total });
                }
            }
        }
        {
            let mut inner = self.inner.lock().unwrap();
            let mut previous = self.drives.lock().unwrap();
            if *previous != drives {
                *previous = drives;
                inner.revision += 1;
            }
        }
        if scanned != known
            || roots.iter().any(|root| {
                root_states
                    .get(&root.path)
                    .is_some_and(|(issue, skipped, identity)| {
                        issue != &root.issue
                            || *skipped != root.skipped
                            || (root.identity.is_none() && identity.is_some())
                    })
            })
        {
            self.edit(|cat| {
                cat.files
                    .retain(|_, file| !root_states.contains_key(&file.root));
                for root in &mut cat.roots {
                    if let Some((issue, skipped, identity)) = root_states.get(&root.path) {
                        root.issue.clone_from(issue);
                        root.skipped = *skipped;
                        root.identity = root.identity.or(*identity);
                    }
                }
                let mounted: HashSet<_> = cat.roots.iter().map(|root| root.path.as_str()).collect();
                cat.files.extend(
                    scanned
                        .iter()
                        .filter(|(_, file)| mounted.contains(file.root.as_str()))
                        .map(|(path, record)| (path.clone(), record.clone())),
                );
                for record in cat.files.values() {
                    if let Some(repo) = &record.embedded_repo {
                        cat.automatic
                            .entry(record.group.clone())
                            .or_insert_with(|| repo.clone());
                    }
                }
                for job in cat.downloads.values() {
                    if let Some(file) = job.local_path.as_ref().and_then(|path| cat.files.get(path))
                    {
                        cat.automatic.insert(file.group.clone(), job.repo.clone());
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn automatic_allowed(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.catalog.auto_lookup && !inner.catalog.offline
    }

    pub fn auto_match(self: &Arc<Self>) {
        if !self.automatic_allowed() || self.matching.swap(true, Ordering::AcqRel) {
            return;
        }
        let library = Arc::clone(self);
        thread::spawn(move || {
            struct MatchGuard<'a>(&'a AtomicBool);
            impl Drop for MatchGuard<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _guard = MatchGuard(&library.matching);
            library.match_candidates();
        });
    }

    fn match_candidates(&self) {
        let candidates = {
            let inner = self.inner.lock().unwrap();
            let cat = &inner.catalog;
            if cat.offline || !cat.auto_lookup {
                return;
            }
            let mut visited = HashSet::new();
            cat.files
                .values()
                .filter(|file| {
                    file.issue.is_none()
                        && cat
                            .automatic
                            .get(&file.group)
                            .is_none_or(|repo| !cat.cards.contains_key(repo))
                        && !cat
                            .profiles
                            .get(&file.group)
                            .is_some_and(|p| p.repo.is_some())
                        && cat
                            .lookups
                            .get(&file.group)
                            .is_none_or(|&until| until < now())
                        && visited.insert(&file.group)
                })
                .take(4)
                .map(Record::summary)
                .collect::<Vec<_>>()
        };
        for file in candidates {
            if !self.automatic_allowed() {
                break;
            }
            let explicit = file.embedded_repo.clone().or_else(|| {
                self.inner
                    .lock()
                    .unwrap()
                    .catalog
                    .automatic
                    .get(&file.group)
                    .cloned()
            });
            let result = match &explicit {
                Some(repo) => {
                    let cached = self.inner.lock().unwrap().catalog.cards.get(repo).cloned();
                    cached
                        .map_or_else(|| hub::lookup_if(repo, &|| self.automatic_allowed()), Ok)
                        .map(Some)
                }
                None => hub::identify(&file, &|| self.automatic_allowed()),
            };
            if !self.automatic_allowed() {
                break;
            }
            let failed = result.is_err();
            let save = self.edit(|cat| {
                if let Ok(Some(card)) = result {
                    cat.automatic.insert(file.group.clone(), card.id.clone());
                    cat.cards.insert(card.id.clone(), card);
                } else if let Some(repo) = file.embedded_repo.filter(|_| !cat.offline) {
                    // Preserve the file's explicit repository declaration during outages.
                    cat.automatic.entry(file.group.clone()).or_insert(repo);
                }
                cat.lookups.insert(
                    file.group,
                    now() + if failed { 5 * 60_000 } else { 24 * 60 * 60_000 },
                );
                Ok(())
            });
            if let Err(error) = save {
                self.set_error(Some(error));
            }
            if failed {
                break;
            }
        }
    }

    pub fn add_roots(self: &Arc<Self>, paths: Vec<PathBuf>) -> Result<usize, String> {
        let roots: Vec<_> = paths
            .iter()
            .map(|path| {
                let directory =
                    Directory::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let id = directory.id().map_err(|e| e.to_string())?;
                Ok((path_key(directory.path()), id))
            })
            .collect::<Result<_, String>>()?;
        let count = self.edit(|cat| {
            let mut added = 0;
            for (path, id) in roots {
                if let Some(root) = cat
                    .roots
                    .iter_mut()
                    .find(|root| same_path(&root.path, &path))
                {
                    if root.identity != Some(id) {
                        cat.files.retain(|_, file| file.root != root.path);
                        root.identity = Some(id);
                        root.issue = None;
                        root.skipped = 0;
                        added += 1;
                    }
                    continue;
                }
                if cat.roots.iter().any(|root| root.identity == Some(id)) {
                    continue;
                }
                if cat.roots.len() >= 64 {
                    return Err("The library supports up to 64 watched folders.".into());
                }
                cat.roots.push(Root {
                    path,
                    issue: None,
                    skipped: 0,
                    identity: Some(id),
                });
                added += 1;
            }
            select_archive_store(cat, &self.data_dir);
            Ok(added)
        })?;
        crate::archive::invalidate_cache(self);
        self.request_scan(true);
        Ok(count)
    }

    pub fn file(&self, path: &str) -> Result<Record, String> {
        self.inner
            .lock()
            .unwrap()
            .catalog
            .files
            .get(path)
            .cloned()
            .ok_or_else(|| "This file is no longer in the library.".into())
    }
}

impl Record {
    pub fn summary(&self) -> Self {
        Self {
            path: self.path.clone(),
            root: self.root.clone(),
            filename: self.filename.clone(),
            format: self.format.clone(),
            size: self.size,
            modified: self.modified,
            write_stamp: self.write_stamp,
            file_id: self.file_id,
            root_id: self.root_id,
            added: self.added,
            group: self.group.clone(),
            title: self.title.clone(),
            variant: self.variant.clone(),
            shard: self.shard,
            facts: self.facts.clone(),
            embedded_repo: self.embedded_repo.clone(),
            search_name: self.search_name.clone(),
            hash: self.hash.clone(),
            issue: self.issue.clone(),
            ..Self::default()
        }
    }
}

pub fn watcher(library: &Arc<Library>, isolated: bool) {
    let library = Arc::clone(library);
    thread::spawn(move || {
        if !isolated {
            library.load_token(false);
            crate::source_update::cleanup_old_backups();
        }
        crate::quantize::cleanup_abandoned_temps(&library.data_dir);
        crate::transfers::finish_interrupted_cancellations(&library);
        library.request_scan(true);
        loop {
            thread::sleep(Duration::from_secs(12));
            if crate::updates::is_updating() {
                continue;
            }
            if !library.inner.lock().unwrap().catalog.roots.is_empty() {
                library.request_scan(false);
            }
        }
    });
}


