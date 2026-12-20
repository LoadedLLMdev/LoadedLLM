import { UpdateNotice, useAppUpdates } from './app-updates';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';
import {
  ArrowDownToLine, Archive, CircleAlert, CircleCheck, Compass,
  FolderPlus, Grid2X2, HardDrive, Layers3, List,
  LoaderCircle, Minus, Search, Settings, Square, X
} from 'lucide-react';
import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ArchivePickerModal, ArchiveView } from './archive-panel';
import { DiscoverPage } from './discover';
import { Empty, FolderAction, Issue, ModelTile } from './library';
import appIcon from './assets/app-icon.png';
import { DownloadModel, TransferList } from './panels';
import { ModelFiles } from './model-files';
import { QuantizeModal, type QuantTarget } from './quantize-modal';
import { basename, bytes, drive, emptyCatalog, group, isActiveTransfer, transferGroupKey, type ArchiveOverview, type Catalog, type Model, type Transfer } from './types';
import './style.css';
import './workspace.css';
import { SortMenu } from './sort-menu';
import './archives.css';
import './quantize.css';
import './download.css';
import './transfers.css';
import { Storage } from './storage';
import { SettingsPage } from './settings';
import { LibraryStart } from './library-start';
import { SetupGuide } from './setup-guide';

const navigation = [
  { id: 'library', label: 'Library', icon: Layers3 },
  { id: 'archives', label: 'Archives', icon: Archive },
  { id: 'discover', label: 'Discover', icon: Compass },
  { id: 'downloads', label: 'Downloads', icon: ArrowDownToLine },
  { id: 'settings', label: 'Settings', icon: Settings }
];
const categories = ['LLMs', 'Text-to-Image', 'Audio', 'Quantized'] as const;
type Category = typeof categories[number];
type ToastMessage = { message: string; error?: boolean };
function matchesCategory(model: Model, category: Category) {
  const { facts } = model;
  const signals = [...(facts.capabilities || []), ...model.profile.tags, facts.inputs, facts.outputs].join(' ').toLowerCase();
  switch (category) {
    case 'Text-to-Image': return /text[- ]to[- ]image/.test(signals) || (/text/i.test(facts.inputs || '') && /\bimage\b/i.test(facts.outputs || ''));
    case 'Audio': return /\b(?:audio|speech|asr|tts)\b/.test(signals);
    case 'Quantized': return model.variants.some(variant => /^(?:(?:UD-)?I?Q\d|TQ\d|[A-Z]*FP[48]|INT[248]|AWQ|GPTQ|EXL2)/i.test(variant.quantization || ''));
    case 'LLMs': return /\b(?:text-generation|text2text-generation|image-text-to-text|chat|conversational|reasoning)\b/.test(signals)
      || /^(?:llama|qwen|(?:med)?gemma|mistral|mixtral|deepseek|phi|gpt|lfm|inkling|(?:ternary[- ]?)?bonsai)/i.test(facts.architecture || model.title);
  }
}

const nativeMac = isTauri() && navigator.userAgent.includes('Macintosh');

function TitleBar() {
  const native = () => getCurrentWindow();
  return <header className="window-bar" data-tauri-drag-region>
    <div className="window-title" data-tauri-drag-region><img className="titlebar-icon" src={appIcon} alt="" draggable={false}/>LoadedLLM</div>
    <div className="window-drag" data-tauri-drag-region/>
    <div className="window-actions">
      <button type="button" aria-label="Minimize window" onClick={() => native().minimize()}><Minus size={15}/></button>
      <button type="button" aria-label="Toggle maximized window" onClick={() => native().toggleMaximize()}><Square size={11}/></button>
      <button type="button" aria-label="Close window" className="window-close" onClick={() => native().close()}><X size={16}/></button>
    </div>
  </header>;
}

function App() {
  const [catalog, setCatalog] = useState<Catalog>(emptyCatalog);
  const [transfers, setTransfers] = useState<Transfer[]>([]);
  const [archiveOverview, setArchiveOverview] = useState<ArchiveOverview>();
  const [archivePickerInitial, setArchivePickerInitial] = useState<string[] | null>(null);
  const [quantTarget, setQuantTarget] = useState<QuantTarget | null>(null);
  const [page, setPage] = useState(() => localStorage.getItem('setupComplete') ? 'library' : 'launch');
  const [compact, setCompact] = useState(() => localStorage.getItem('sidebar') === 'compact');
  const [layout, setLayout] = useState(() => localStorage.getItem('layout') === 'list' ? 'list' : 'grid');
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState('recent');
  const [selected, setSelected] = useState<string>();
  const [category, setCategory] = useState<Category | ''>('');

  const [downloadRepo, setDownloadRepo] = useState<string | null>(null);
  const [discoverQuery, setDiscoverQuery] = useState('');
  const [toast, setToast] = useState<ToastMessage>();
  const [busy, setBusy] = useState('');
  const [connected, setConnected] = useState(false);
  const [connectionError, setConnectionError] = useState('');
  const [visibleLimit, setVisibleLimit] = useState(72);
  const revision = useRef(0);
  const connectedRef = useRef(false);
  const search = useRef<HTMLInputElement>(null);
  const contents = useRef<HTMLElement>(null);
  const showToast = useCallback((message: string, error = false) => setToast({ message, error }), []);
  const closeDetail = useCallback(() => { setSelected(undefined); }, []);
  const refresh = useCallback(async () => {
    try {
      const next = await invoke<Catalog | null>('catalog', { revision: revision.current });
      if (next && next.revision > revision.current) {
        revision.current = next.revision;
        setCatalog(next);
        setPage(current => current !== 'launch' ? current :
          next.roots.length || next.files.length ? 'library' : 'guide');
      }
      setConnectionError('');
      if (!connectedRef.current) { setConnected(true); connectedRef.current = true; }
    } catch (error) { setConnectionError(String(error)); }
  }, []);
  const lastPollError = useRef('');
  const refreshTransfers = useCallback(async () => {
    try { setTransfers(await invoke<Transfer[]>('transfer_list')); }
    catch (error) {
      const msg = String(error);
      if (connectedRef.current && lastPollError.current !== msg) {
        lastPollError.current = msg;
        showToast(msg, true);
      }
    }
  }, [showToast]);
  const refreshArchives = useCallback(async () => {
    try {
      setArchiveOverview(await invoke<ArchiveOverview>('archive_store_info'));
      lastPollError.current = '';
    }
    catch (error) {
      const msg = String(error);
      if (connectedRef.current && lastPollError.current !== msg) {
        lastPollError.current = msg;
        showToast(msg, true);
      }
    }
  }, [showToast]);

  useEffect(() => {
    let stopped = false;
    let timer = 0;
    async function poll() {
      await Promise.all([refresh(), refreshTransfers(), refreshArchives()]);
      if (!stopped) timer = window.setTimeout(poll, 850);
    }
    void poll();
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [refresh, refreshTransfers, refreshArchives]);
  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(undefined), toast.error ? 8500 : 4000);
    return () => window.clearTimeout(timer);
  }, [toast]);
  useEffect(() => {
    function keys(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k' && !document.querySelector('dialog[open]')) {
        event.preventDefault(); search.current?.focus(); search.current?.select();
      }
    }
    window.addEventListener('keydown', keys);
    return () => { window.removeEventListener('keydown', keys); };
  }, []);
  useEffect(() => { contents.current?.scrollTo(0, 0); setVisibleLimit(72); }, [page, query, sort, layout]);

  const models = useMemo(() => group(catalog.files, catalog.profiles, catalog.remote), [catalog.files, catalog.profiles, catalog.remote]);
  const catalogWithError = catalog as Catalog & { error?: string | null };
  const downloadsActive = new Set(transfers.filter(isActiveTransfer).map(transferGroupKey)).size;
  const archiveRunning = archiveOverview?.job?.state === 'running';
  const updates = useAppUpdates(connected && !connectionError && !catalog.offline, downloadsActive > 0 || archiveRunning, page === 'settings', showToast);
  const archivedCount = archiveOverview?.summary.modelCount ?? 0;
  const navStatus: Record<string, string> = {
    archives: archiveRunning ? 'In progress' : archivedCount ? `${archivedCount} archived ${archivedCount === 1 ? 'model' : 'models'}` : '',
    downloads: downloadsActive ? `${downloadsActive} active` : ''
  };
  const folder = page.startsWith('folder:') ? page.slice(7) : '';
  const libraryPage = page === 'library' || !!folder;
  const title = page === 'library' ? 'Models' : basename(folder);

  function navigate(next: string) {
    setPage(next); setSelected(undefined); setCategory(''); setQuery('');
    if (next !== 'discover') setDiscoverQuery('');
  }
  function searchDiscover(term: string) {
    setDiscoverQuery(term.trim());
    setPage('discover');
    setSelected(undefined);
  }
  async function chooseFolders() {
    setBusy('folders');
    try {
      const count = await invoke<number>('choose_folders');
      if (count) {
        if (libraryPage) navigate('library');
        if (page !== 'guide' && downloadRepo === null && (models.length || !libraryPage)) {
          showToast(count === 1 ? 'Library folder added.' : `${count} library folders added.`);
        }
      }
      await refresh();
      return count > 0;
    } catch (error) { showToast(String(error), true); return false; }
    finally { setBusy(''); }
  }
  const deferredQuery = useDeferredValue(query.trim().toLocaleLowerCase());
  const scopes = useMemo(() => folder ? models.filter(model => model.files.some(file => file.root === folder)) : models, [models, folder]);
  const tags = (model: Model) => [...(model.facts.capabilities || []), ...model.profile.tags];
  const matches = useMemo(() => {
    const list = scopes.filter(model => {
      const searchable = [model.title, model.creator, model.repo?.id, model.facts.organization, model.facts.family, model.facts.architecture,
        model.facts.description, model.profile.notes, ...tags(model), ...model.variants.map(x => x.quantization),
        ...model.files.map(file => file.filename)].join(' ').toLocaleLowerCase();
      return deferredQuery.split(/\s+/).every(word => searchable.includes(word))
        && (!category || matchesCategory(model, category));
    });
    return list.sort((a, b) => {
      if (sort === 'name') return a.title.localeCompare(b.title, undefined, { numeric: true });
      if (sort === 'largest') return b.size - a.size || a.title.localeCompare(b.title);
      if (sort === 'smallest') return a.size - b.size || a.title.localeCompare(b.title);
      if (sort === 'oldest') return a.added - b.added || a.title.localeCompare(b.title);
      return b.added - a.added || a.title.localeCompare(b.title);
    });
  }, [scopes, deferredQuery, sort, category]);
  const activeModel = libraryPage && selected ? matches.find(model => model.id === selected) : undefined;
  const [selectedDrive, setSelectedDrive] = useState('');
  const volumes = [...new Set(catalog.roots.map(root => drive(root.path)))];
  if (archiveOverview?.summary.totalPhysicalBytes) {
    const archiveDrive = drive(archiveOverview.storePath);
    if (!volumes.includes(archiveDrive)) volumes.push(archiveDrive);
  }
  const driveName = volumes.includes(selectedDrive) ? selectedDrive : volumes[0] || '';
  const indexedSize = catalog.files.filter(file => drive(file.path) === driveName).reduce((sum, file) => sum + file.size, 0);
  const driveInfo = driveName && catalog.drives?.[driveName];
  const driveRatio = driveInfo && driveInfo.total > 0 ? 100 * (driveInfo.total - driveInfo.free) / driveInfo.total : 0;

  const start = page === 'library' && !models.length;
  const setup = page === 'guide' || page === 'launch';
  return <div className={`app-shell reference-workspace ${setup || !driveName ? 'no-volume' : ''} ${nativeMac ? 'native-mac' : ''} ${compact ? 'sidebar-compact' : ''}`}>
    {nativeMac ? <div aria-hidden="true"/> : <TitleBar/>}
    {setup ? page === 'launch' ? <div className="loading" role="status">{connectionError || 'Opening library…'}</div> :
      <SetupGuide catalog={catalog} busy={busy === 'folders'} onAdd={chooseFolders} onFinish={destination=>{
        localStorage.setItem('setupComplete','yes');
        navigate(destination);
      }}/> :
    <div className="app-workspace" inert={!!activeModel || downloadRepo !== null || archivePickerInitial !== null || quantTarget !== null}>
      <nav className="sidebar" aria-label="Library navigation">
        <button type="button" className="nav-collapse" onClick={() => { setCompact(!compact); localStorage.setItem('sidebar', !compact ? 'compact' : 'expanded'); }}
          aria-expanded={!compact} aria-controls="library-views" aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'}>
          <svg aria-hidden="true" width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="3"/>
            <path d="M9 3v18"/>
            <path className="nav-chevron" d="m16.5 9-3 3 3 3"/>
          </svg>
        </button>
        <div className="nav-scroll">
          <section id="library-views" className="nav-section primary-navigation" aria-label="Library views">
            {navigation.map(({ id, label, icon: Icon }) => <div className="nav-item" key={id}>
              <button title={navStatus[id] ? `${label} · ${navStatus[id]}` : label} aria-label={label}
                aria-description={navStatus[id] || undefined}
                data-running={(id === 'archives' && archiveRunning) || (id === 'downloads' && downloadsActive > 0) || undefined}
                className={`nav-link ${page === id || (folder && id === 'library') ? 'active' : ''}`} aria-current={page === id ? 'page' : undefined}
                onClick={() => navigate(id)}><Icon size={23} strokeWidth={1.55}/><span>{label}</span>
                {id === 'settings' && catalog.offline && <i className="offline-indicator" title="Offline mode"/>}
              </button>
              {id === 'library' && <button className="icon-button nav-quick-add" title="Add folder" aria-label="Add folder"
                onClick={chooseFolders} disabled={compact || busy === 'folders'}><FolderPlus size={17}/></button>}
            </div>)}
          </section>
        </div>
      </nav>

      <div className="main-shell">
        <main className="content-scroll" ref={contents}>
          <div className={start ? 'content start-content' : 'content'}>
            {start && !connectionError && (connected ? <LibraryStart catalog={catalog} busy={busy === 'folders'} downloading={downloadsActive > 0} go={navigate} onAdd={chooseFolders}/>
              : <div className="loading" role="status"><LoaderCircle size={20} className="spin"/>Loading your library…</div>)}
            {libraryPage && !start && <header className="page-header library-header"><div className={page === 'library' ? 'sr-only' : undefined}><h1>{title}</h1></div>
              <div className="page-actions">
                <div className="search"><Search size={19}/><input ref={search} type="search" aria-label="Search models or publishers"
                  placeholder="Search your library…" value={query} onChange={event => setQuery(event.target.value)}/>
                  {query && <button className="icon-button" aria-label="Clear search" onClick={() => { setQuery(''); search.current?.focus(); }}><X size={15}/></button>}</div>
                  <div className="category-bar" aria-label="Model categories">{categories.map(name =>
                    <button type="button" key={name} className={category === name ? 'active' : ''} aria-pressed={category === name}
                      onClick={() => setCategory(category === name ? '' : name)}>{name}</button>)}</div>

              </div>
            </header>}
            {(connectionError || catalogWithError.error) && <Issue>{connectionError || catalogWithError.error}</Issue>}
            {libraryPage && !start && <>
              <div className="library-toolbar">
                <span className="library-result-count">
                  {matches.length.toLocaleString()} {matches.length === 1 ? 'model' : 'models'}
                  {query.trim() && !catalog.offline && (
                    <button type="button" className="library-discover-jump" onClick={() => searchDiscover(query)}>
                      <Compass size={14}/> Search Discover for “{query.trim()}”
                    </button>
                  )}
                </span>
                <div className="library-controls">
                  <SortMenu value={sort} onChange={setSort}/>
                  <div className="view-switch" aria-label="Library layout">
                    <button className={layout === 'grid' ? 'active' : ''} aria-label="Grid view" title="Grid view" aria-pressed={layout === 'grid'} onClick={() => { setLayout('grid'); localStorage.setItem('layout', 'grid'); }}><Grid2X2 size={15}/></button>
                    <button className={layout === 'list' ? 'active' : ''} aria-label="List view" title="List view" aria-pressed={layout === 'list'} onClick={() => { setLayout('list'); localStorage.setItem('layout', 'list'); }}><List size={17}/></button>
                  </div>
                </div>
              </div>
              {folder && catalog.roots.find(root => root.path === folder)?.issue && <Issue>{catalog.roots.find(root => root.path === folder)?.issue}</Issue>}
              {!connected && !connectionError ? <div className="loading"><LoaderCircle size={20} className="spin"/> Loading your library…</div>
                : matches.length ? <>
                  {layout === 'list' && <div className="list-head"><span>Model</span><span>Parameters</span><span>Quantization</span><span>Size</span><span className="family-cell">Family</span><span>Capability</span></div>}
                  <div className={layout === 'grid' ? 'model-grid' : 'model-list'}>{matches.slice(0, visibleLimit).map(model =>
                    <ModelTile key={model.id} model={model} list={layout === 'list'} selected={activeModel?.id === model.id}
                      onFiles={() => setSelected(model.id)} onArchive={() => setArchivePickerInitial([model.id])}
                      onQuantize={() => setQuantTarget({
                        title: model.title,
                        repo: model.repo?.id || model.profile.repo || null,
                        files: model.variants.flatMap(v => v.files).map(f => f.path),
                      })}
                      onReveal={path => invoke('reveal_file', { path }).catch(error => showToast(String(error), true))}/>)}</div>
                  {matches.length > visibleLimit && <button className="button secondary show-more" onClick={() => setVisibleLimit(visibleLimit + 72)}>Show more models</button>}
                </> : query || (category && models.length > 0) ? <Empty title="No matching models" description="Try another search or category."
                  action={<div className="empty-actions">
                    {query.trim() && !catalog.offline && (
                      <button className="button primary" onClick={() => searchDiscover(query)}>
                        <Compass size={15}/> Search Discover for “{query.trim()}”
                      </button>
                    )}
                    <button className="button secondary" onClick={() => { setQuery(''); setCategory(''); }}>Clear search and category</button>
                  </div>}/>
                  : catalog.scanning ? <div className="loading"><LoaderCircle size={19} className="spin"/> Scanning library folders…</div>
                  : <Empty title="No model files found" description="This location contains no indexed GGUF, SafeTensors, or ONNX files."
                    action={<FolderAction onClick={chooseFolders}/>}/>
              }
            </>}
            {page === 'archives' && <ArchiveView
              onAdd={chooseFolders}
              overview={archiveOverview}
              indexedFiles={catalog.files}
              models={models}
              onOpenPicker={id => setArchivePickerInitial(id ? [id] : [])}
              onQuantizeArchived={m => setQuantTarget({
                title: m.title,
                repo: null,
                files: [],
                archivedModelId: m.modelId,
              })}
              onRefresh={async () => { await refreshArchives(); await refresh(); }}
              report={showToast}
            />}
            {page === 'discover' && <DiscoverPage offline={catalog.offline} onSettings={()=>navigate('settings')} initialQuery={discoverQuery} onSelectRepo={repo => setDownloadRepo(repo)}/>}
            {page === 'downloads' && <TransferList offline={catalog.offline} items={transfers} report={showToast} refresh={refreshTransfers} onNew={() => navigate(catalog.offline ? 'settings' : 'discover')}/>}
            {page === 'storage' && <Storage catalog={catalog} models={models} archive={archiveOverview}
              volumes={volumes} volume={driveName} onDrive={setSelectedDrive}
              onAdd={chooseFolders} onArchives={() => navigate('archives')}
              onReveal={path => invoke('reveal_file', {path}).catch(error => showToast(String(error), true))}/>}
            {page === 'settings' && <SettingsPage onGuide={()=>navigate('guide')} updates={updates} catalog={catalog} chooseFolders={chooseFolders} refresh={refresh}
              report={showToast} openFolder={path => navigate('folder:' + path)}/>}
          </div>
        </main>
      </div>
    </div>}
    {!setup && driveName && <footer className="storage-status" inert={!!activeModel || downloadRepo !== null || archivePickerInitial !== null || quantTarget !== null}>
      <button className="drive-footer" onClick={() => navigate('storage')} title="Storage usage">
        <span className="drive-label"><HardDrive size={20} strokeWidth={1.55}/><strong>{driveName ? `${driveName} Drive` : 'Storage'}</strong></span>
        <span className="drive-summary">{driveInfo
          ? `${bytes(driveInfo.total - driveInfo.free)} / ${bytes(driveInfo.total)}  •  ${bytes(driveInfo.free)} free`
          : bytes(indexedSize) + ' indexed'} </span>
        <span className="drive-track" aria-hidden="true"><i style={{ width: `${driveRatio || 0}%` }}/></span>
      </button>
      {catalog.scanning && !start && <span className="scan-status" role="status"><LoaderCircle size={14} className="spin"/> Scanning…</span>}
    </footer>}
    {activeModel && <ModelFiles key={activeModel.id} model={activeModel} models={models} revision={catalog.revision}
      onClose={closeDetail} onRefresh={refresh} report={showToast}/>}
    {archivePickerInitial !== null && <ArchivePickerModal
      models={models}
      initialSelected={archivePickerInitial}
      onClose={() => setArchivePickerInitial(null)}
      onStarted={() => {
        setArchivePickerInitial(null);
        void refreshArchives();
        navigate('archives');
        showToast('Lossless compression started.');
      }}
    />}
    {quantTarget && <QuantizeModal
      target={quantTarget}
      offline={catalog.offline}
      onClose={() => setQuantTarget(null)}
      onFinished={refresh}
      report={showToast}
    />}
    {downloadRepo !== null && <DownloadModel catalog={catalog} initialRepo={downloadRepo} onClose={() => setDownloadRepo(null)} onFolders={chooseFolders}
      onStarted={count => { setDownloadRepo(null); void refreshTransfers(); navigate('downloads'); showToast(count ? 'Model download queued.' : 'The selected files are already in Downloads.'); }}/>}
    {!setup && !toast && !activeModel && downloadRepo === null && archivePickerInitial === null && !quantTarget && !busy && <UpdateNotice updates={updates}/>}
    {toast && <div className={`toast ${toast.error ? 'toast-error' : ''}`} role={toast.error ? 'alert' : 'status'}>
      {toast.error ? <CircleAlert size={17}/> : <CircleCheck size={17}/>}<span>{toast.message}</span>
      <button className="icon-button" onClick={() => setToast(undefined)} aria-label="Dismiss notification"><X size={15}/></button>
    </div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<App/>);







