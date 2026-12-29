import { invoke } from '@tauri-apps/api/core';
import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from 'react';
import {
  AlertCircle, ArrowDownToLine, Check, ChevronDown, CircleCheck, Clock, Copy, Gauge, Plus, FolderOpen,
  Link2, LoaderCircle, Pause, Play, Search, ShieldCheck, X
} from 'lucide-react';
import { ModelLogo } from './model-logo';

import { classifyRepoFiles, isQ4, quickVersions, type DownloadOption } from './download-classifier';
import { Issue } from './library';
import { formatDownloadSummaryForCopy, humanizeError } from './operation-summary';
import { bytes, groupFiles, isActiveTransfer, localPath, transferGroupKey, type Catalog, type Repo, type Transfer } from './types';

export function Modal({ title, onClose, children, className = '', keepTitleBar = false }: {
  title: string; onClose: () => void; children: ReactNode; className?: string; keepTitleBar?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const dialog = ref.current;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    if (keepTitleBar) {
      dialog?.show();
    } else {
      dialog?.showModal();
    }
    // Focus an explicit autofocus input or first content input, NEVER the modal Close (X) button.
    const preferred = dialog?.querySelector<HTMLElement>('[autofocus]')
      ?? dialog?.querySelector<HTMLElement>('.modal-body input:not([disabled]), .dl-body input:not([disabled]), .quant-content input:not([disabled])')
      ?? dialog;
    preferred?.focus({ preventScroll: true });
    return () => {
      dialog?.close();
      if (previousFocus && document.contains(previousFocus)) {
        previousFocus.focus({ preventScroll: true });
      }
    };
  }, [keepTitleBar]);
  return <>
    {keepTitleBar && <div className="window-modal-backdrop" aria-hidden="true" onClick={onClose}/>}
    <dialog tabIndex={-1} className={`modal ${className} ${keepTitleBar ? 'window-modal' : ''}`} ref={ref} aria-labelledby={titleId}
      onKeyDown={event => { if (keepTitleBar && event.key === 'Escape') { event.stopPropagation(); onClose(); } }}
      onCancel={event => { event.preventDefault(); onClose(); }}>
      <header className="modal-head"><h2 id={titleId}>{title}</h2><button type="button" className="icon-button" aria-label="Close" onClick={onClose}><X size={17}/></button></header>
      {children}
    </dialog>
  </>;
}

export function DownloadModel({ catalog, initialRepo = '', onClose, onFolders, onStarted }: {
  catalog: Catalog; initialRepo?: string; onClose: () => void; onFolders: () => void; onStarted: (count: number) => void;
}) {
  const [repo, setRepo] = useState(initialRepo);
  const [data, setData] = useState<Repo>();
  const [root, setRoot] = useState(catalog.roots.find(root => !root.issue)?.path || '');
  const [chosen, setChosen] = useState<string[]>([]);
  const [advanced, setAdvanced] = useState(false);
  const [showAllOptions, setShowAllOptions] = useState(false);
  const [selectedOption, setSelectedOption] = useState('');
  const [companionState, setCompanionState] = useState<Record<string, boolean>>({});
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const loadSeq = useRef(0);
  const queueLock = useRef(false);

  const classified = data?.related ? classifyRepoFiles(data.related) : undefined;
  const useSimple = !advanced && !!classified && classified.options.length > 0;

  async function loadRepo(targetRepo: string) {
    if (!targetRepo.trim()) return;
    const seq = ++loadSeq.current;
    setError(''); setBusy(true);
    try {
      const loaded = await invoke<Repo>('load_repo', { repo: targetRepo });
      if (seq !== loadSeq.current) return;
      const info = classifyRepoFiles(loaded.related || []);
      setData(loaded); setRepo(loaded.id);
      setChosen([]);
      setQuery('');
      setShowAllOptions(false);
      setAdvanced(info.options.length === 0);
      setSelectedOption(info.defaultOptionId || '');
      const defaults: Record<string, boolean> = {};
      for (const c of info.companions) defaults[c.id] = c.defaultChecked;
      setCompanionState(defaults);
    }
    catch (error) { if (seq === loadSeq.current) setError(String(error)); }
    finally { if (seq === loadSeq.current) setBusy(false); }
  }

  async function load(event: FormEvent) {
    event.preventDefault();
    await loadRepo(repo);
  }

  useEffect(() => {
    if (initialRepo.trim()) {
      void loadRepo(initialRepo);
    }
  }, [initialRepo]);

  const effectiveSelection = (() => {
    if (!useSimple || !classified) return chosen;
    const opt = classified.options.find(o => o.id === selectedOption);
    if (!opt) return [];
    const names = opt.files.map(f => f.name);
    for (const comp of classified.companions) {
      if (companionState[comp.id]) names.push(comp.file.name);
    }
    for (const meta of classified.autoMetadata) {
      names.push(meta.name);
    }
    return [...new Set(names)];
  })();

  const effectiveBytes = (() => {
    if (!data?.related) return 0;
    const set = new Set(effectiveSelection);
    return data.related.filter(f => set.has(f.name)).reduce((s, f) => s + (f.size || 0), 0);
  })();

  async function queue() {
    if (queueLock.current || !data || !effectiveSelection.length || catalog.offline || !ready) return;
    if (effectiveSelection.length > 512) {
      setError('Select at most 512 files per download batch.');
      return;
    }
    queueLock.current = true;
    setBusy(true); setError('');
    try { onStarted(await invoke<number>('start_download', { repo: data.id, selection: effectiveSelection, root })); }
    catch (error) { setError(String(error)); }
    finally { queueLock.current = false; setBusy(false); }
  }

  const files = data?.related?.filter(file => file.name.toLowerCase().includes(query.toLowerCase())) || [];
  const options = classified?.options || [];
  const picks = quickVersions(options, selectedOption);
  const roots = catalog.roots.filter(f => !f.issue);
  useEffect(() => {
    if (!root && roots.length === 1) setRoot(roots[0].path);
  }, [root, catalog.roots]);
  const ready = roots.some(f => f.path === root);
  const [foldersOpen, setFoldersOpen] = useState(false);
  const destination = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (foldersOpen) destination.current?.scrollIntoView({block:'start'});
  }, [foldersOpen]);
  const selectedNames = new Set(effectiveSelection);
  const unknown = data?.related?.some(f => selectedNames.has(f.name) && f.size == null);
  function versionName(o: DownloadOption) {
    if (o.quant === 'BF16') return 'Full weight';
    if (isQ4(o.quant)) return 'Q4';
    if (o.quant === 'SafeTensors') return 'Full model';
    if (o.tier === 'master' || o.quant === 'F32') return 'Full precision';
    if (o.tier === 'small') return 'Compact';
    if (o.tier === 'high') return 'High quality';
    if (o.label.startsWith('Balanced')) return 'Balanced';
    return 'GGUF';
  }
  function option(o: DownloadOption) {
    return <label className="dl-option" key={o.id}>
      <input type="radio" name="download-variant" checked={selectedOption === o.id} onChange={() => setSelectedOption(o.id)}/>
      <span className="dl-tick"><Check size={12} strokeWidth={3}/></span>
      <strong>{versionName(o)}</strong>
      <b>{o.files.some(f => f.size == null) ? 'Unknown' : bytes(o.totalBytes)}</b>
      <span className="dl-code">{options.some(x => x.id !== o.id && x.quant === o.quant) ? o.files[0].name : o.quant}{o.files.length > 1 && ' · '+o.files.length+' parts'}</span>
    </label>;
  }

  return <Modal title="Download from Hugging Face" onClose={onClose} className="download-modal" keepTitleBar>
    <div className="dl-body">
      {catalog.offline && <Issue>Offline mode is on. Switch it off in Settings to download files.</Issue>}
      <form onSubmit={load} className="dl-search">
        <Link2 size={18}/>
        <input autoFocus aria-label="Hugging Face repository" readOnly={busy} value={repo} onChange={event => { setRepo(event.target.value); setData(undefined); setChosen([]); setError(''); }} placeholder="Paste a model URL or owner/model" required/>
        <button type="submit" disabled={busy || catalog.offline || !repo.trim()}>{busy && !data ? <LoaderCircle size={16} className="spin"/> : <Search size={15}/>} Find model</button>
      </form>
      {data && classified && <>
        <div className="dl-heading">
          <strong>{useSimple ? 'Model version' : 'Repository files'}</strong>
          {options.length > 0 && <button onClick={() => {
            if (!advanced) setChosen(effectiveSelection);
            setAdvanced(!advanced);
          }}>{advanced ? 'Back to versions' : 'All files (' + (data.related?.length || 0) + ')'}</button>}
        </div>
        {useSimple ? <>
          <div className={showAllOptions ? 'dl-list' : 'dl-cards'} role="radiogroup" aria-label="Model version">
            {(showAllOptions ? options : picks).map(option)}
          </div>
          {!showAllOptions && picks.some(o=>o.quant === 'BF16') && picks.some(o=>isQ4(o.quant)) &&
            <p className="dl-note">Choose BF16 for a full-weight copy or Q4 to use less space and memory.</p>}
          {options.length > 3 && <button className="dl-expand" aria-expanded={showAllOptions} onClick={() => setShowAllOptions(!showAllOptions)}>
            {showAllOptions ? 'Show fewer versions' : 'Compare all ' + options.length + ' versions'}<ChevronDown size={15}/>
          </button>}
          {classified.companions.map(c => <label key={c.id} className="dl-extra">
            <input type="checkbox" checked={!!companionState[c.id]} onChange={e => setCompanionState({...companionState, [c.id]:e.target.checked})}/>
            <span>{c.id === 'mmproj' ? 'Image / audio support' : 'Speculative decoding'}<small>{c.id === 'mmproj' ? 'Include the projector for multimodal inputs' : 'Optional speed boost for compatible apps'}</small></span>
            <b>{c.file.size == null ? 'Unknown' : '+' + bytes(c.file.size)}</b>
          </label>)}
          {classified.autoMetadata.length > 0 && <p className="dl-note" title={classified.autoMetadata.map(m => m.name).join(', ')}>{classified.autoMetadata.length} supporting {classified.autoMetadata.length === 1 ? 'file' : 'files'} included automatically ({classified.autoMetadata.map(m => m.name).slice(0, 3).join(', ')}{classified.autoMetadata.length > 3 ? '…' : ''})</p>}
        </> : <>
          <input className="dl-filter" type="search" aria-label="Filter repository files" placeholder="Filter files…" value={query} onChange={event => setQuery(event.target.value)}/>
          <div className="dl-list">
            {files.length === 0 && <p>No matching files.</p>}
            {files.map(file => <label className="dl-file" key={file.name}><input type="checkbox" checked={chosen.includes(file.name)}
              onChange={event => setChosen(event.target.checked ? [...chosen, file.name] : chosen.filter(name => name !== file.name))}/>
              <span>{file.name}</span><b>{file.size == null ? 'Unknown' : bytes(file.size)}</b></label>)}
          </div>
          <p className="dl-note">For split models, select every part and any required companion files.</p>
        </>}
      </>}
      {roots.length > 0 && <div className="dl-path" ref={destination}>
        <FolderOpen size={18}/><span>Save to</span><strong>{ready ? localPath(root) : 'Choose a folder'}</strong>
        {ready && roots.length > 1 && <button aria-expanded={foldersOpen} onClick={() => setFoldersOpen(!foldersOpen)}>{foldersOpen ? 'Done' : 'Change'}</button>}
      </div>}
      {foldersOpen && <div className="dl-list">{roots.map(f => <button className="dl-file" key={f.path} onClick={()=>{ setRoot(f.path); setFoldersOpen(false); }}>
        <FolderOpen size={16}/><span>{localPath(f.path)}</span>{root === f.path && <Check size={16}/>}
      </button>)}</div>}
      {error && <div className="modal-error" role="alert">{error}</div>}
    </div>
    {data && <footer className="modal-footer">
      <div aria-live="polite"><span>Total download · {effectiveSelection.length} {effectiveSelection.length === 1 ? 'file' : 'files'}</span>
        <strong>{unknown ? 'Size unknown' : bytes(effectiveBytes)}</strong>
        {ready && <span className="dl-destination" title={localPath(root)}>{localPath(root)}</span>}</div>
      {!ready ? <button disabled={busy || catalog.offline} onClick={()=>{
        if (!roots.length) onFolders();
        else { setFoldersOpen(true); destination.current?.scrollIntoView({block:'start'}); }
      }}><FolderOpen size={17}/>{roots.length ? 'Choose folder' : 'Add save folder'}</button> :
      <button disabled={!effectiveSelection.length || busy || catalog.offline} onClick={queue}>{busy ? <LoaderCircle className="spin" size={17}/> : <ArrowDownToLine size={17}/>} Download</button>}
    </footer>}
  </Modal>;
}

function timeLeft(seconds: number) {
  const s = Math.ceil(seconds);
  if (s < 60) return s + 's';
  if (s < 3600) return Math.floor(s / 60) + 'm ' + s % 60 + 's';
  return Math.floor(s / 3600) + 'h ' + Math.floor(s % 3600 / 60) + 'm';
}

export function TransferList({ items, report, refresh, onNew, offline }: { offline: boolean; onNew: () => void; items: Transfer[]; report: (message: string, error?: boolean) => void; refresh: () => void | Promise<void> }) {
  const [expanded, setExpanded] = useState<string>();
  const [confirmIds, setConfirmIds] = useState<string[]>();
  const [copiedKey, setCopiedKey] = useState<string>();
  const [busy, setBusy] = useState(false);
  const actLock = useRef(false);
  const confirm = confirmIds ? items.filter(j => confirmIds.includes(j.id) && j.state !== 'complete') : undefined;
  async function act(command: 'transfer_action' | 'remove_transfers', jobs: Transfer[], options: Record<string, boolean>) {
    if (actLock.current || !jobs.length) return;
    actLock.current = true;
    setBusy(true);
    try {
      await invoke(command, { ids: jobs.map(job => job.id), ...options });
      await refresh();
      setConfirmIds(undefined);
    } catch (error) {
      report(String(error), true);
    } finally {
      actLock.current = false;
      setBusy(false);
    }
  }
  const groups = [...groupFiles(items, transferGroupKey)];
  const history = groups.filter(([,jobs]) => jobs.every(job => job.state === 'complete'));
  const completed = history.flatMap(([,jobs]) => jobs);
  const current = groups.filter(([,jobs]) => jobs.some(job => job.state !== 'complete'))
    .sort(([,a],[,b]) => Number(b.some(isActiveTransfer)) - Number(a.some(isActiveTransfer)));

  function card([key, jobs]: [string, Transfer[]]) {
    const {repo, root} = jobs[0];
    const [owner, name = repo] = repo.split('/');
    const pending = jobs.filter(job => job.state !== 'complete');
    const active = pending.filter(isActiveTransfer);
    const running = active.filter(job => job.state === 'running');
    const failed = pending.filter(job => job.state === 'failed');
    const paused = pending.length - active.length - failed.length;
    const complete = !pending.length;
    const sizes = jobs.map(job => job.total ?? job.file.size ?? (job.state === 'complete' ? job.received : null));
    const total = sizes.includes(null) ? null : sizes.reduce<number>((n,s) => n + (s ?? 0),0);
    const received = jobs.reduce((n,j,i) => n + (j.state === 'complete' ? sizes[i] ?? j.received : j.received),0);
    const speed = running.reduce((n,j) => n + j.speed,0);
    const checking = running.length > 0 && running.every(j => j.received === (j.total ?? j.file.size) && !j.speed);
    const activeRemaining = active.reduce((n, j) => {
      const sz = j.total ?? j.file.size;
      return sz != null ? n + Math.max(0, sz - j.received) : n;
    }, 0);
    const eta = running.length > 0 && activeRemaining > 0 && speed > 0
      ? timeLeft(activeRemaining / speed) : '—';
    const percent = total ? Math.min(100, received * 100 / total) : null;
    const status = checking ? 'Verifying' : running.length ? 'Downloading' : active.length ? 'Queued' : failed.length ? 'Failed' : 'Paused';
    const barClass = checking
      ? 'tx-bar-verifying'
      : running.length
        ? (percent == null ? 'tx-pulse' : '')
        : active.length
          ? 'tx-bar-queued'
          : failed.length
            ? 'tx-bar-failed'
            : 'tx-bar-paused';
    const statusKey = checking ? 'verifying' : running.length ? 'running' : active.length ? 'queued' : failed.length ? 'failed' : 'paused';
    const open = expanded === key;
    const toggle = () => setExpanded(open ? undefined : key);
    async function copyDoneSummary() {
      const plain = formatDownloadSummaryForCopy({
        title: name,
        downloadedBytes: received,
        verified: true,
        fileCount: jobs.length,
        destination: root,
      });
      try {
        await navigator.clipboard.writeText(plain);
        setCopiedKey(key);
        window.setTimeout(() => setCopiedKey(k => k === key ? undefined : k), 2000);
      } catch {
        report('Could not copy to clipboard.', true);
      }
    }
    return <section className={complete ? 'tx-history' : 'tx-card'} key={key} aria-label={repo}>
      <div className="tx-head">
        <ModelLogo model={{title:name, facts:{organization:owner}}}/>
        <button className="tx-name" aria-expanded={open} onClick={toggle}>
          <strong>{name}</strong><span>{owner} · {jobs.length} {jobs.length === 1 ? 'file' : 'files'} <ChevronDown size={14}/></span>
        </button>
        {complete ? <>
          <b><CircleCheck size={16}/>{bytes(received)}</b>
          <button className="tx-icon" title="Copy download summary" aria-label={'Copy results for ' + name} onClick={() => void copyDoneSummary()}>
            {copiedKey === key ? <Check size={15}/> : <Copy size={15}/>}
          </button>
          <button className="tx-icon" aria-label={'Clear ' + repo + ' from history'} disabled={busy} onClick={() => void act('remove_transfers',jobs,{cancel:false})}><X size={17}/></button>
        </> : <div className="tx-buttons">
          <button disabled={busy} onClick={() => void act('transfer_action',active.length ? active : pending,{pause:!!active.length})}>
            {active.length ? <Pause size={15}/> : <Play size={15}/>}
            {active.length ? 'Pause' : failed.length === pending.length ? 'Retry' : 'Resume'}
          </button>
          <button disabled={busy} onClick={() => setConfirmIds(pending.map(j => j.id))}>Cancel</button>
        </div>}
      </div>
      {!complete && <>
        <div className={running.length ? "tx-stats" : "tx-stats tx-rest"}>
          <div><span><ArrowDownToLine/>Downloaded</span><strong>{bytes(received)}</strong> <small>{total != null ? 'of ' + bytes(total) : 'Total unknown'}</small></div>
          {running.length > 0 && <><div><span><Gauge/>Speed</span><strong>{speed ? bytes(speed) : '—'}</strong>{speed > 0 && <small>/s</small>}</div>
          <div><span><Clock/>Time left</span><strong>{eta}</strong></div></>}
        </div>
        <div className="tx-track" role="progressbar" aria-label={'Download progress for ' + name + ' (' + status + ')'} aria-valuenow={percent == null ? undefined : Math.floor(percent)}>
          <div className={barClass} style={{width:(percent ?? 0)+'%'}}/>
        </div>
        <div className="tx-status">
          <span className={`tx-status-pill state-${statusKey}`}>
            {statusKey === 'verifying' && <ShieldCheck size={14}/>}
            {statusKey === 'paused' && <Pause size={13}/>}
            {statusKey === 'failed' && <AlertCircle size={14}/>}
            {statusKey === 'queued' && <Clock size={13}/>}
            {statusKey === 'running' && <LoaderCircle size={13} className="spin"/>}
            {status}{active.length > 0 && paused > 0 && ' · '+paused+' paused'}
          </span>
          {percent != null && <b>{percent > 0 && percent < 1 ? '<1' : Math.floor(percent)}%</b>}
        </div>
        {failed.length > 0 && <button className="tx-error" aria-expanded={open} onClick={toggle}>
          {failed.length} {failed.length === 1 ? 'file failed' : 'files failed'} · {open ? 'Hide details' : 'Review files'}<ChevronDown size={15}/>
        </button>}
      </>}
      {open && <div className="tx-files">
        <p><FolderOpen size={15}/>{localPath(root)}</p>
        {jobs.map((job,i) => <div className="tx-file" key={job.id}>
          <div><strong>{job.file.name}</strong><span>{job.state} · {bytes(job.state === 'complete' ? sizes[i] ?? job.received : job.received)}{job.state !== 'complete' && sizes[i] != null && ' of ' + bytes(sizes[i]!)}</span>
          {job.error && <Issue>{humanizeError(job.error).summary}</Issue>}</div>
          {job.state !== 'complete' && <>
            <button className="tx-icon" aria-label={(isActiveTransfer(job) ? 'Pause ' : 'Resume ') + job.file.name} disabled={busy}
              onClick={() => void act('transfer_action', [job], {pause:isActiveTransfer(job)})}>{isActiveTransfer(job) ? <Pause size={15}/> : <Play size={15}/>}</button>
            <button className="tx-icon" aria-label={'Cancel '+job.file.name} disabled={busy} onClick={() => setConfirmIds([job.id])}><X size={16}/></button>
          </>}
        </div>)}
      </div>}
    </section>;
  }
  return <div className="tx-page">
    <header><h1>Downloads</h1>{items.length > 0 && !offline && <button className="tx-new" onClick={onNew}><Plus size={17}/>New download</button>}</header>
    {!items.length && <div className="tx-empty"><ArrowDownToLine size={32}/><h2>No downloads yet</h2>
      <p>{offline ? 'Turn off Work offline in Settings to download models.' : 'Choose a model in Discover. Track progress here and find the finished model in Library.'}</p>
      <button className="tx-new" onClick={onNew}>{offline ? 'Open Settings' : 'Browse Hugging Face'}</button></div>}
    {current.map(card)}
    {history.length > 0 && <div className="tx-done">
      <header><h2>Completed</h2><button disabled={busy} onClick={() => void act('remove_transfers', completed, {cancel:false})}>Clear completed</button></header>
      {history.map(card)}
    </div>}
    {confirm && confirm.length > 0 && <Modal className="tx-confirm" title="Cancel download?" onClose={() => { if (!busy) setConfirmIds(undefined); }}>
      <div className="modal-body"><p>This stops {confirm.length === 1 ? 'the selected file' : `${confirm.length} files`} and discards partial download data where possible. Completed files stay in your library.</p></div>
      <footer className="modal-footer"><button className="button secondary" disabled={busy} onClick={() => setConfirmIds(undefined)}>Keep downloading</button>
        <button className="button danger-button" disabled={busy} onClick={() => void act('remove_transfers', confirm, { cancel: true })}>Cancel download</button></footer>
    </Modal>}
  </div>;
}




