import { invoke } from '@tauri-apps/api/core';
import {
  Archive, ArrowDownRight, ChevronDown, Layers3, Plus, Search, CheckCircle2, FolderOpen, HardDrive, LoaderCircle,
  RotateCcw, ShieldCheck, Trash2, Upload, Download, X
} from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { ArchiveArt } from './archive-art';
import { ModelLogo } from './model-logo';
import { Issue } from './library';
import { Modal } from './panels';
import {
  bytes, localPath, text, throughput,
  type ArchiveOverview, type ArchivedModelInfo, type EstimateSummary, type LocalFile, type Model
} from './types';

function toRequest(model: Model) {
  return {
    id: model.id,
    title: model.title,
    files: model.files.map(f => f.path),
  };
}

export function ArchivePickerModal({
  models,
  initialSelected,
  onClose,
  onStarted,
}: {
  models: Model[];
  initialSelected?: string[];
  onClose: () => void;
  onStarted: () => void;
}) {
  const [selected, setSelected] = useState<string[]>(initialSelected || []);
  const [mode, setMode] = useState<'fast' | 'balanced' | 'max'>('balanced');
  const [query, setQuery] = useState('');
  const [estimate, setEstimate] = useState<EstimateSummary>();
  const [estimating, setEstimating] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return models
      .filter(m => !q || m.title.toLowerCase().includes(q) || (m.facts.quantization || '').toLowerCase().includes(q))
      .slice()
      .sort((a, b) => b.size - a.size);
  }, [models, query]);

  const chosenModels = useMemo(
    () => models.filter(m => selected.includes(m.id)),
    [models, selected]
  );

  function toggle(id: string) {
    setEstimate(undefined);
    setSelected(prev => prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);
  }

  async function runEstimate() {
    if (!chosenModels.length) return;
    setError('');
    setEstimating(true);
    try {
      const res = await invoke<EstimateSummary>('archive_estimate', {
        models: chosenModels.map(toRequest),
        mode,
      });
      setEstimate(res);
    } catch (err) {
      setError(String(err));
    } finally {
      setEstimating(false);
    }
  }

  async function startArchive() {
    if (!chosenModels.length) return;
    setError('');
    setStarting(true);
    try {
      await invoke('archive_start', {
        models: chosenModels.map(toRequest),
        mode,
      });
      onStarted();
    } catch (err) {
      setError(String(err));
    } finally {
      setStarting(false);
    }
  }

  return <Modal title="Archive models" onClose={onClose} className="archive-picker" keepTitleBar>
    <div className="modal-body">
      <p className="subtle">Choose related models together to store shared weights once. Your original files stay in place.</p>
      <div className="archive-picker-controls">
        <label className="archive-search"><Search size={16}/><input type="search" aria-label="Search models" placeholder="Search models or quantization" value={query} onChange={e => setQuery(e.target.value)}/></label>
      </div>
      <div className="download-file-list archive-model-list">
        {filtered.length === 0 && <p className="subtle">{query ? 'No matching models.' : 'Add a library folder to get started.'}</p>}
        {filtered.map(m => (
          <label className="download-file" key={m.id}>
            <input
              type="checkbox"
              disabled={starting || estimating}
              checked={selected.includes(m.id)}
              onChange={() => toggle(m.id)}
            />
            <ModelLogo model={m} className="archive-logo"/>
            <span title={m.title}>
              {m.title}
              <small style={{ marginLeft: 8, opacity: 0.7 }}>
                {text(m.facts.quantization)} · {m.variants[0]?.format || 'Model'}
              </small>
            </span>
            <small>{bytes(m.size)}</small>
          </label>
        ))}
      </div>

      <div className="compression-choice"><div>Compression<small>All modes are lossless</small></div>
        <div role="group" aria-label="Compression mode">{(['fast','balanced','max'] as const).map(value =>
          <button key={value} disabled={estimating || starting} aria-pressed={value === mode}
            onClick={() => { setMode(value); setEstimate(undefined); }}>{value}</button>)}</div>
      </div>
      {estimate && <div className="archive-estimate-box">
        <div className="archive-estimate-head">
          <strong>Estimated lossless result</strong>
          <span>
            {bytes(estimate.totalOriginalBytes)} → ~{bytes(estimate.totalEstimatedStoredBytes)}
            {' '}(<strong>save ~{bytes(estimate.totalEstimatedSavedBytes)} · {estimate.totalSavingsPct.toFixed(1)}%</strong>)
          </span>
        </div>
        {estimate.warning && <Issue>{estimate.warning}</Issue>}
        <ul className="archive-estimate-rows">
          {estimate.models.map(item => (
            <li key={item.modelId}>
              <span>
                {item.title} <small>({item.primaryDtype})</small>
                {item.detectedBase && <small className="archive-tag">Shared/Delta: {item.detectedBase}</small>}
              </span>
              <strong>
                {bytes(item.originalBytes)} → ~{bytes(item.estimatedStoredBytes)} ({item.estimatedSavingsPct.toFixed(1)}%)
              </strong>
            </li>
          ))}
        </ul>
      </div>}
    </div>
    {error && <div className="modal-error" role="alert">{error}</div>}
    <footer className="modal-footer">
      <span className="subtle footer-note">
        {chosenModels.length ? `${chosenModels.length} selected (${bytes(chosenModels.reduce((s, m) => s + m.size, 0))})` : 'Select models to archive'}
      </span>
      <button className="button secondary" type="button" onClick={onClose}>Cancel</button>
      <button className="button secondary" type="button" disabled={!chosenModels.length || estimating || starting} onClick={runEstimate}>
        {estimating ? <><LoaderCircle size={14} className="spin" /> Estimating…</> : 'Estimate savings'}
      </button>
      <button className="button primary" type="button" disabled={!chosenModels.length || starting || estimating} onClick={startArchive}>
        {starting ? <><LoaderCircle size={14} className="spin" /> Starting…</> : <><Archive size={15} /> Archive &amp; verify</>}
      </button>
    </footer>
  </Modal>;
}

export function ArchiveView({
  onAdd,
  overview,
  indexedFiles,
  models,
  onOpenPicker,
  onQuantizeArchived,
  onRefresh,
  report,
}: {
  overview?: ArchiveOverview;
  onAdd: () => void;
  indexedFiles: LocalFile[];
  models: Model[];
  onOpenPicker: (id?: string) => void;
  onQuantizeArchived: (model: ArchivedModelInfo) => void;
  onRefresh: () => Promise<void>;
  report: (message: string, error?: boolean) => void;
}) {
  const [busyAction, setBusyAction] = useState(false);
  const busyLock = useRef(false);
  const largest = useMemo(() => [...models].sort((a,b) => b.size - a.size).slice(0,3), [models]);

  async function withLock(fn: () => Promise<void>) {
    if (busyLock.current) return;
    busyLock.current = true;
    setBusyAction(true);
    try {
      await fn();
    } finally {
      busyLock.current = false;
      setBusyAction(false);
    }
  }

  const indexedPathSet = useMemo(() => {
    const s = new Set<string>();
    for (const f of indexedFiles) s.add(localPath(f.path).toLowerCase());
    return s;
  }, [indexedFiles]);

  const hasOriginalsOnDisk = (m: ArchivedModelInfo) =>
    m.files.some(f => f.originalPath && indexedPathSet.has(localPath(f.originalPath).toLowerCase()));

  async function pickStoreFolder() {
    await withLock(async () => {
      try {
        const picked = await invoke<string | null>('choose_archive_store');
        if (picked) {
          report(`Archive pack store set to ${picked}`);
          await onRefresh();
        }
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  async function importCold() {
    await withLock(async () => {
      try {
        const title = await invoke<string | null>('archive_import');
        if (title) {
          report(`Imported '${title}' (SHA-256 verified).`);
          await onRefresh();
        }
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  async function restoreModel(modelId: string) {
    await withLock(async () => {
      try {
        const started = await invoke<boolean>('archive_restore', {
          modelId,
        });
        if (started) await onRefresh();
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  async function verifyModel(modelId: string) {
    await withLock(async () => {
      try {
        const msg = await invoke<string>('archive_verify', { modelId });
        report(msg);
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  async function exportCold(modelId: string) {
    await withLock(async () => {
      try {
        const written = await invoke<number | null>('archive_export', { modelId });
        if (written != null) report(`Exported portable .llma archive (${bytes(written)}).`);
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  async function deleteArchive(modelId: string) {
    await withLock(async () => {
      try {
        const reclaimed = await invoke<number | null>('archive_delete', { modelId });
        if (reclaimed != null) {
          report(`Archive deleted. Reclaimed ${bytes(reclaimed)}.`);
          await onRefresh();
        }
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  async function deleteOriginals(modelId: string) {
    await withLock(async () => {
      try {
        const freed = await invoke<number | null>('archive_delete_originals', { modelId });
        if (freed != null) {
          report(`Deleted original files. Reclaimed ${bytes(freed)} on disk.`);
          await onRefresh();
        }
      } catch (err) {
        report(String(err), true);
      }
    });
  }

  if (!overview) {
    return <div className="loading"><LoaderCircle size={19} className="spin" /> Loading archive store…</div>;
  }

  const { summary, job } = overview;
  const pct = job?.progress && job.progress.bytesTotal > 0
    ? Math.min(100, (job.progress.bytesDone / job.progress.bytesTotal) * 100)
    : 0;

  const running = job?.state === 'running';
  const populated = summary.models.length > 0;
  const operation = job?.kind === 'restore' ? 'Restoring' : job?.kind === 'verify' ? 'Verifying' : 'Archiving';
  const action = !models.length ? <button className="button primary" disabled={running} onClick={onAdd}><FolderOpen size={17}/>Add model folder</button>
    : <button className="button primary" disabled={running} onClick={overview.storePath ? () => onOpenPicker() : pickStoreFolder}><Plus size={17}/>{overview.storePath ? 'Archive models' : 'Choose archive folder'}</button>;
  return <div className="archive-layout">
    <header className="archive-header">
      <h1>Archives</h1>
      <div><button className="button secondary" title="Import a portable LoadedLLM archive (.llma)" disabled={!overview.storePath || busyAction || running} onClick={importCold}>
        <Upload size={15}/> Import archive</button>{populated && action}</div>
    </header>
    <section className={`archive-hero ${populated || running ? "archive-compact" : ""}`}>
      <div className="archive-stage">
        <ArchiveArt running={running}/>
        <div className="archive-copy">
          {running ? <>
            <div className="archive-kicker"><LoaderCircle size={15} className="spin"/> {operation} · {job.modelIndex} of {job.modelCount}</div>
            <h2>{job.progress?.bytesTotal ? pct.toFixed(1) + '%' : 'Preparing…'}</h2>
            <div className="archive-measure" role="progressbar" aria-label={operation} aria-valuenow={job.progress?.bytesTotal ? pct : undefined}><i style={{width: pct + '%'}}/></div>
            <p>{job.progress?.modelTitle || 'Waiting for model data'}</p>
          </> : populated ? <>
            <div className="archive-kicker"><Layers3 size={15}/> Archive savings</div>
            <h2>{bytes(summary.totalSavedBytes)} <small><ArrowDownRight size={17}/>{summary.savingsPct.toFixed(1)}%</small></h2>
            <div className="archive-measure"><i style={{width: Math.min(100, Math.max(0, summary.savingsPct)) + '%'}}/></div>
            <p>{bytes(summary.totalLogicalBytes)} original · {bytes(summary.totalPhysicalBytes)} in archives</p>
          </> : <>
            <h2>Lossless archives</h2>
            <p>{!models.length ? 'Add a folder of models to compress them for storage. You can restore the exact files later.' : 'Compress models and restore the exact files later. To reclaim space, verify the archive and then choose Delete originals.'}</p>
            {action}
          </>}
        </div>
      </div>
      <div className="archive-path"><HardDrive size={17}/><span title={localPath(overview.storePath)}>{localPath(overview.storePath) || 'Add a library folder to set the archive location'}</span>
        <button disabled={running || busyAction} onClick={pickStoreFolder}><FolderOpen size={15}/> Change folder</button></div>
    </section>
    {job && <section className="archive-job-card">
      <div className="archive-job-head">
        <h2>
          {job.state === 'running'
            ? <>{job.progress?.stage || operation}</>
            : job.state === 'done'
              ? <><CheckCircle2 size={16} /> Completed</>
              : <><X size={16} /> {job.state === 'cancelled' ? 'Cancelled' : 'Failed'}</>}
        </h2>
        {job.state === 'running'
          ? <button className="button secondary compact-button" onClick={() => { void invoke('archive_cancel').catch(err => report(String(err), true)); }}>Cancel</button>
          : <button className="text-button" onClick={() => { void invoke('archive_clear_job').then(onRefresh).catch(err => report(String(err), true)); }}>Dismiss</button>}
      </div>

      {job.progress && job.state === 'running' && <>
        {job.progress.currentFile && <p className="subtle">{job.progress.currentFile}</p>}
        <div className="transfer-stats">
          <span>{bytes(job.progress.bytesDone)} / {bytes(job.progress.bytesTotal)}</span>
          {job.progress.speedBps > 0 && <span>{throughput(job.progress.speedBps)}</span>}
          {job.progress.dedupedSoFar > 0 && <span>Deduped: {bytes(job.progress.dedupedSoFar)}</span>}
          {job.progress.deltaChunksSoFar > 0 && <span>Delta chunks: {job.progress.deltaChunksSoFar}</span>}
        </div>
      </>}

      {job.message && <p className="subtle">{job.message}</p>}
      {job.error && <Issue>{job.error}</Issue>}

      {job.results.length > 0 && <ul className="archive-job-results">
        {job.results.map(r => {
          const saved = Math.max(0, r.originalBytes - r.newPhysicalBytes);
          const spct = r.originalBytes > 0 ? (saved / r.originalBytes) * 100 : 0;
          return <li key={r.modelId}>
            <div>
              <strong>{r.title}</strong>
              <span className="subtle">
                {bytes(r.originalBytes)} → {bytes(r.newPhysicalBytes)} added ({spct.toFixed(1)}% saved
                {r.dedupedBytes > 0 ? ` · deduped ${bytes(r.dedupedBytes)}` : ''}
                {r.deltaChunks > 0 ? ` · ${r.deltaChunks} delta chunks` : ''}
                ) {r.verifiedSha256 && '· SHA-256 verified'}
              </span>
            </div>
            <button
              className="button secondary compact-button"
              disabled={busyAction || running || !r.verifiedSha256}
              onClick={() => deleteOriginals(r.modelId)}
            >
              <Trash2 size={13} /> Delete originals
            </button>
          </li>;
        })}
      </ul>}
    </section>}

    {!populated ? !running && models.length > 0 && <section className="archive-records">
      <h2>Largest models</h2>
      <div className="archive-shortcuts">
        {largest.map(model => <button key={model.id} onClick={() => onOpenPicker(model.id)} aria-label={`Archive ${model.title}`}>
          <ModelLogo model={model}/>
          <span><strong>{model.title}</strong><small>{[model.facts.quantization, model.variants[0]?.format].filter(Boolean).join(' · ')}</small></span>
          <span>{bytes(model.size)}</span><span><Archive size={15}/> Archive</span>
        </button>)}
      </div>
    </section> : <section className="archive-records">
      <h2>Archived models <span>{summary.modelCount}</span><small>{summary.liveBlobCount.toLocaleString()} chunks</small></h2>
      <div className="archive-list">
          {summary.models.map(m => {
            const originalsPresent = hasOriginalsOnDisk(m);
            const busy = busyAction || job?.state === 'running';
            return <details className="archive-row" key={m.modelId}>
              <summary><Archive size={19}/>
              <div className="archive-row-info">
                <div className="archive-row-title">
                  <strong>{m.title}</strong>
                  {m.verifiedSha256 && <span className="archive-badge"><ShieldCheck size={12} /> SHA-256 Verified</span>}
                  {m.sharedWithModels.length > 0 && (
                    <span className="archive-tag">Shares weights with {m.sharedWithModels.length} model{m.sharedWithModels.length === 1 ? '' : 's'}</span>
                  )}

                </div>
                <div className="archive-row-meta">
                  <span>Original: <strong>{bytes(m.originalBytes)}</strong></span>
                  <span>Unique on disk: <strong>{bytes(m.exclusivePhysicalBytes)}</strong></span>
                  {m.dedupedBytes > 0 && <span>Deduped: {bytes(m.dedupedBytes)}</span>}
                  <span>{m.fileCount} {m.fileCount === 1 ? 'file' : 'files'}</span>
                  {originalsPresent && <span>Originals on disk</span>}
                  {m.deltaChunks > 0 && <span>{m.deltaChunks.toLocaleString()} delta chunks</span>}
                </div>
              </div>
              <ChevronDown size={17}/></summary>
              <div className="archive-row-actions">
                <button className="button primary compact-button" disabled={busy} title="Restore to original folder" onClick={() => restoreModel(m.modelId)}>
                  <RotateCcw size={13} /> Restore
                </button>
                {m.files.some(f => f.format === 'GGUF' && !/(?:^|[\\/])(?:mmproj|imatrix|dspark|dflash|mtp)[-_.\\/]/i.test(f.relPath)) && (
                  <button className="button secondary compact-button" disabled={busy} title="Create a new quantized GGUF and keep the archive intact" onClick={() => onQuantizeArchived(m)}>
                    Quantize
                  </button>
                )}
                {originalsPresent && (
                  <button className="button secondary compact-button archive-remove" disabled={busy || !m.verifiedSha256} title="Delete original uncompressed files to reclaim space" onClick={() => deleteOriginals(m.modelId)}>
                    <Trash2 size={13} /> Delete originals
                  </button>
                )}
                <button className="button secondary compact-button" disabled={busy} title="Full decode & SHA-256 check" onClick={() => verifyModel(m.modelId)}>
                  <ShieldCheck size={13} /> Verify
                </button>
                <button className="button secondary compact-button" disabled={busy} title="Export standalone portable .llma file" onClick={() => exportCold(m.modelId)}>
                  <Download size={13} /> Export
                </button>
                <button className="icon-button danger-icon" disabled={busy} title="Delete archived copy" aria-label={`Delete archived ${m.title}`} onClick={() => deleteArchive(m.modelId)}>
                  <Trash2 size={15} />
                </button>
              </div>
            </details>;
          })}
        </div>
    </section>}
  </div>;
}

