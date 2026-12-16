import { invoke } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';
import {
  ArrowDownToLine, Archive, ChevronDown, CircleAlert, CircleCheck, Compass,
  FolderPlus, Grid2X2, HardDrive, Layers3, List,
  LoaderCircle, Minus, PanelLeftClose, PanelLeftOpen, Search, Settings, Square, X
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
import { basename, bytes, drive, emptyCatalog, group, isActiveTransfer, term, text, transferGroupKey, type ArchiveOverview, type Catalog, type Model, type Transfer } from './types';
import './style.css';
import './workspace.css';
import './archives.css';
import './quantize.css';
import './download.css';
import './transfers.css';
import { Storage } from './storage';
import { SettingsPage } from './settings';

const navigation = [
  { id: 'library', label: 'Library', icon: Layers3 },
  { id: 'archives', label: 'Archives', icon: Archive },
  { id: 'discover', label: 'Discover', icon: Compass },
  { id: 'downloads', label: 'Downloads', icon: ArrowDownToLine },
  { id: 'settings', label: 'Settings', icon: Settings }
];
const categories = ['LLMs', 'Text-to-Image', 'Audio', 'Quantized'] as const;
type Category = typeof categories[number];
const defaultFilters = { format: '', capability: '', architecture: '', quantization: '', size: '', date: '' };
type Filters = typeof defaultFilters;
type ToastMessage = { message: string; error?: boolean };
const sizeFilters = [
  { id: 'small', label: 'Under 1 GB', min: 0, max: 1024 ** 3 },
  { id: 'medium', label: '1 to 5 GB', min: 1024 ** 3, max: 5 * 1024 ** 3 },
  { id: 'large', label: '5 to 20 GB', min: 5 * 1024 ** 3, max: 20 * 1024 ** 3 },
  { id: 'huge', label: '20 GB or more', min: 20 * 1024 ** 3, max: Infinity }
];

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
  const [page, setPage] = useState('library');
  const [compact, setCompact] = useState(() => localStorage.getItem('sidebar') === 'compact');
  const [layout, setLayout] = useState(() => localStorage.getItem('layout') === 'list' ? 'list' : 'grid');
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState('recent');
  const [filters, setFilters] = useState<Filters>(defaultFilters);
  const [showFilters, setShowFilters] = useState(false);
  const [selected, setSelected] = useState<string>();
  const [category, setCategory] = useState<Category | ''>('LLMs');

  const [downloadRepo, setDownloadRepo] = useState<string | null>(null);
  const [toast, setToast] = useState<ToastMessage>();
  const [busy, setBusy] = useState('');
  const [connected, setConnected] = useState(false);
  const [connectionError, setConnectionError] = useState('');
  const [visibleLimit, setVisibleLimit] = useState(72);
  const revision = useRef(0);
  const connectedRef = useRef(false);
  const search = useRef<HTMLInputElement>(null);
  const filterControl = useRef<HTMLDivElement>(null);
  const contents = useRef<HTMLElement>(null);
  const showToast = useCallback((message: string, error = false) => setToast({ message, error }), []);
  const closeDetail = useCallback(() => { setSelected(undefined); }, []);
  const refresh = useCallback(async () => {
    try {
      const next = await invoke<Catalog | null>('catalog', { revision: revision.current });
      if (next && next.revision > revision.current) { revision.current = next.revision; setCatalog(next); }
      setConnectionError('');
      if (!connectedRef.current) { setConnected(true); connectedRef.current = true; }
    } catch (error) { setConnectionError(String(error)); }
  }, []);
  const refreshTransfers = useCallback(async () => {
    try { setTransfers(await invoke<Transfer[]>('transfer_list')); }
    catch (error) { if (connectedRef.current) showToast(String(error), true); }
  }, [showToast]);
  const refreshArchives = useCallback(async () => {
    try { setArchiveOverview(await invoke<ArchiveOverview>('archive_store_info')); }
    catch (error) { if (connectedRef.current) showToast(String(error), true); }
  }, [showToast]);

  useEffect(() => {
    void refresh(); void refreshTransfers(); void refreshArchives();
    const timer = window.setInterval(() => {
      void refresh();
      void refreshTransfers();
      void refreshArchives();
    }, 850);
    return () => window.clearInterval(timer);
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
      if (event.key === 'Escape') setShowFilters(false);
    }
    function dismiss(event: PointerEvent) {
      if (!filterControl.current?.contains(event.target as Node)) setShowFilters(false);
    }
    window.addEventListener('keydown', keys);
    window.addEventListener('pointerdown', dismiss);
    return () => { window.removeEventListener('keydown', keys); window.removeEventListener('pointerdown', dismiss); };
  }, []);
  useEffect(() => { contents.current?.scrollTo(0, 0); setVisibleLimit(72); }, [page, query, filters, sort, layout]);

  const models = useMemo(() => group(catalog.files, catalog.profiles, catalog.remote), [catalog.files, catalog.profiles, catalog.remote]);
  const catalogWithError = catalog as Catalog & { error?: string | null };
  const downloadsActive = new Set(transfers.filter(isActiveTransfer).map(transferGroupKey)).size;
  const archiveRunning = archiveOverview?.job?.state === 'running';
  const folder = page.startsWith('folder:') ? page.slice(7) : '';
  const libraryPage = !['archives', 'discover', 'downloads', 'storage', 'settings'].includes(page);
  const title = page === 'library' ? 'Models' : basename(folder);

  function navigate(next: string) {
    setPage(next); setSelected(undefined); setCategory(''); setFilters(defaultFilters); setQuery(''); setShowFilters(false);
  }
  async function chooseFolders() {
    setBusy('folders');
    try {
      const count = await invoke<number>('choose_folders');
      if (count) showToast(count === 1 ? 'Library folder added.' : `${count} library folders added.`);
      await refresh();
    } catch (error) { showToast(String(error), true); }
    finally { setBusy(''); }
  }
  const deferredQuery = useDeferredValue(query.trim().toLocaleLowerCase());
  const scopes = useMemo(() => folder ? models.filter(model => model.files.some(file => file.root === folder)) : models, [models, folder]);
  const tags = (model: Model) => [...(model.facts.capabilities || []), ...model.profile.tags];
  const matches = useMemo(() => {
    const range = sizeFilters.find(option => option.id === filters.size);
    const list = scopes.filter(model => {
      const searchable = [model.title, model.creator, model.repo?.id, model.facts.organization, model.facts.family, model.facts.architecture,
        model.facts.description, model.profile.notes, ...tags(model), ...model.variants.map(x => x.quantization),
        ...model.files.map(file => file.filename)].join(' ').toLocaleLowerCase();
      return deferredQuery.split(/\s+/).every(word => searchable.includes(word))
        && (!category || matchesCategory(model, category))
        && (!filters.format || model.variants.some(x => x.format === filters.format))
        && (!filters.architecture || text(model.facts.architecture) === filters.architecture)
        && (!filters.capability || (tags(model).length ? tags(model) : ['Unknown']).includes(filters.capability))
        && (!filters.quantization || model.variants.some(x => text(x.quantization || model.facts.quantization) === filters.quantization))
        && (!range || (model.size >= range.min && model.size < range.max))
        && (!filters.date || Date.now() - model.added < Number(filters.date) * 86_400_000);
    });
    return list.sort((a, b) => {
      if (sort === 'name') return a.title.localeCompare(b.title, undefined, { numeric: true });
      if (sort === 'largest') return b.size - a.size || a.title.localeCompare(b.title);
      if (sort === 'smallest') return a.size - b.size || a.title.localeCompare(b.title);
      if (sort === 'oldest') return a.added - b.added || a.title.localeCompare(b.title);
      return b.added - a.added || a.title.localeCompare(b.title);
    });
  }, [scopes, filters, deferredQuery, sort, category]);
  const activeModel = libraryPage && selected ? matches.find(model => model.id === selected) : undefined;
  const filterCount = Object.values(filters).filter(Boolean).length;
  const option = (values: string[]) => [...new Set(values)].sort((a, b) => a.localeCompare(b)).map(value => [value, term(value)]);
  const filterFields = [
    { key: 'format', label: 'Format', values: option(scopes.flatMap(model => model.variants.map(x => x.format))) },
    { key: 'capability', label: 'Capability', values: option(scopes.flatMap(model => tags(model).length ? tags(model) : ['Unknown'])) },
    { key: 'architecture', label: 'Architecture', values: option(scopes.map(model => text(model.facts.architecture))) },
    { key: 'quantization', label: 'Quantization', values: option(scopes.flatMap(model => model.variants.map(x => text(x.quantization || model.facts.quantization)))) },
    { key: 'size', label: 'File size', values: sizeFilters.map(filter => [filter.id, filter.label]) },
    { key: 'date', label: 'Date added', values: [['7', 'Last 7 days'], ['30', 'Last 30 days'], ['365', 'Last year']] }
  ] as const;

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

  return <div className={`app-shell reference-workspace ${compact ? 'sidebar-compact' : ''}`}>
    <TitleBar/>
    <div className="app-workspace" inert={!!activeModel || downloadRepo !== null || archivePickerInitial !== null || quantTarget !== null}>
      <nav className="sidebar" aria-label="Library navigation">
        <div className="nav-scroll">
          <div className="nav-collapse-row">
            <button type="button" className="nav-collapse" onClick={() => { setCompact(!compact); localStorage.setItem('sidebar', !compact ? 'compact' : 'expanded'); }}
              title={compact ? 'Expand sidebar' : 'Collapse sidebar'} aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'}>
              {compact ? <PanelLeftOpen size={20} strokeWidth={1.65}/> : <PanelLeftClose size={20} strokeWidth={1.65}/>}
            </button>
          </div>
          <section className="nav-section primary-navigation" aria-label="Library views">
            {navigation.map(({ id, label, icon: Icon }) => <div className="nav-item" key={id}>
              <button title={label} className={`nav-link ${page === id ? 'active' : ''}`} aria-current={page === id ? 'page' : undefined}
                onClick={() => navigate(id)}><Icon size={23} strokeWidth={1.55}/><span>{label}</span>
                {id === 'downloads' && downloadsActive > 0 && <small>{downloadsActive}</small>}
                {id === 'archives' && archiveRunning && <small>•••</small>}
                {id === 'archives' && !archiveRunning && (archiveOverview?.summary.modelCount || 0) > 0 && <small>{archiveOverview?.summary.modelCount}</small>}
                {id === 'settings' && catalog.offline && <i className="offline-indicator" title="Offline mode"/>}
              </button>
              {id === 'library' && <button className="icon-button nav-quick-add" title="Add folder" aria-label="Add folder"
                onClick={chooseFolders} disabled={busy === 'folders'}><FolderPlus size={17}/></button>}
            </div>)}
          </section>
        </div>
      </nav>

      <div className="main-shell">
        <main className="content-scroll" ref={contents}>
          <div className="content">
            {libraryPage && <header className="page-header library-header"><div className={page === 'library' ? 'sr-only' : undefined}><h1>{title}</h1></div>
              <div className="page-actions">
                <div className="search"><Search size={19}/><input ref={search} type="search" aria-label="Search models or publishers"
                  placeholder="Search models or publishers…" value={query} onChange={event => setQuery(event.target.value)}/>
                  {query && <button className="icon-button" aria-label="Clear search" onClick={() => { setQuery(''); search.current?.focus(); }}><X size={15}/></button>}</div>
                  <div className="category-bar" aria-label="Model categories">{categories.map(name =>
                    <button type="button" key={name} className={category === name ? 'active' : ''} aria-pressed={category === name}
                      onClick={() => setCategory(category === name ? '' : name)}>{name}</button>)}</div>

              </div>
            </header>}
            {(connectionError || catalogWithError.error) && <Issue>{connectionError || catalogWithError.error}</Issue>}
            {libraryPage && <>
              <div className="library-toolbar">
                <span className="library-result-count">{matches.length.toLocaleString()} {matches.length === 1 ? 'model' : 'models'}</span>
                <div className="library-controls">
                  <div className="filter-control" ref={filterControl}>
                  <label className="sort-control" title="Sort models"><select value={sort} aria-label="Sort models" onChange={event => { if (event.target.value === 'filters') setShowFilters(!showFilters); else setSort(event.target.value); }}>
                    <option value="recent">Added Date</option><option value="oldest">Oldest added</option><option value="name">Name A–Z</option>
                    <option value="largest">Largest first</option><option value="smallest">Smallest first</option><option value="filters">Advanced filters…</option></select><ChevronDown size={13}/></label>
                    {showFilters && <div className="filter-popover"><div><strong>Filter models</strong>
                      <button className="text-button" onClick={() => setFilters(defaultFilters)}>Reset</button></div>
                      {filterFields.map(({ key, label, values }) => <label key={key}>{label}
                        <select value={filters[key]} onChange={event => setFilters({ ...filters, [key]: event.target.value })}>
                          <option value="">Any</option>{values.map(([value, label]) => <option value={value} key={value}>{label}</option>)}
                        </select></label>)}
                    </div>}
                  </div>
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
                </> : query || filterCount || category ? <Empty title="No matching models" description="Try a different search or clear your filters."
                  action={<button className="button secondary" onClick={() => { setQuery(''); setCategory(''); setFilters(defaultFilters); }}>Clear search and filters</button>}/>
                  : !catalog.roots.length && page === 'library' ? <Empty art title="Your model library starts here"
                    description="Add a folder to index the GGUF, SafeTensors, and ONNX files already on your computer." action={<FolderAction onClick={chooseFolders}/>}/>
                  : catalog.scanning ? <div className="loading"><LoaderCircle size={19} className="spin"/> Scanning library folders…</div>
                  : <Empty title="No model files found" description="This location contains no indexed GGUF, SafeTensors, or ONNX files."
                    action={<FolderAction onClick={chooseFolders}/>}/>
              }
            </>}
            {page === 'archives' && <ArchiveView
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
            {page === 'discover' && <DiscoverPage offline={catalog.offline} onSelectRepo={repo => setDownloadRepo(repo)}/>}
            {page === 'downloads' && <TransferList items={transfers} report={showToast} refresh={refreshTransfers} onNew={() => navigate('discover')}/>}
            {page === 'storage' && <Storage catalog={catalog} models={models} archive={archiveOverview}
              volumes={volumes} volume={driveName} onDrive={setSelectedDrive}
              onAdd={chooseFolders} onArchives={() => navigate('archives')}
              onReveal={path => invoke('reveal_file', {path}).catch(error => showToast(String(error), true))}/>}
            {page === 'settings' && <SettingsPage catalog={catalog} chooseFolders={chooseFolders} refresh={refresh}
              report={showToast} openFolder={path => navigate('folder:' + path)}/>}
          </div>
        </main>
      </div>
    </div>
    <footer className="storage-status" inert={!!activeModel || downloadRepo !== null || archivePickerInitial !== null || quantTarget !== null}>
      <button className="drive-footer" onClick={() => navigate('storage')} title="Storage usage">
        <span className="drive-label"><HardDrive size={20} strokeWidth={1.55}/><strong>{driveName ? `${driveName} Drive` : 'Storage'}</strong></span>
        <span className="drive-summary">{driveInfo
          ? `${bytes(driveInfo.total - driveInfo.free)} / ${bytes(driveInfo.total)}  •  ${bytes(driveInfo.free)} free`
          : bytes(indexedSize) + ' indexed'} </span>
        <span className="drive-track" aria-hidden="true"><i style={{ width: `${driveRatio || 0}%` }}/></span>
      </button>
      {catalog.scanning && <span className="scan-status" role="status"><LoaderCircle size={14} className="spin"/> Scanning…</span>}
    </footer>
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
    {toast && <div className={`toast ${toast.error ? 'toast-error' : ''}`} role={toast.error ? 'alert' : 'status'}>
      {toast.error ? <CircleAlert size={17}/> : <CircleCheck size={17}/>}<span>{toast.message}</span>
      <button className="icon-button" onClick={() => setToast(undefined)} aria-label="Dismiss notification"><X size={15}/></button>
    </div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<App/>);







