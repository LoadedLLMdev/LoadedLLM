import { invoke } from '@tauri-apps/api/core';
import {
  Archive, ArrowDownRight, Check, ChevronDown, Copy, Layers3, Plus, Search, CheckCircle2, FolderOpen, HardDrive, LoaderCircle,
  RotateCcw, ShieldCheck, Trash2, Upload, Download, X
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ArchiveArt } from './archive-art';
import { ModelLogo } from './model-logo';
import { Issue } from './library';
import { formatArchiveSummaryForCopy, formatDuration, formatDurationMs, humanizeError } from './operation-summary';
import { Modal } from './panels';
import {
  archivedMaster, bytes, isLinuxPlatform, localPath, text, throughput,
  type ArchiveJobStatus, type ArchiveOverview, type ArchivedModelInfo, type EstimateSummary, type LocalFile, type Model, type OperationSummary, type RestorePlan
} from './types';


function stageLabel(stage?: string | null, kind?: ArchiveJobStatus['kind']): string {
  switch ((stage || '').toLowerCase()) {
    case 'scanning': return 'Scanning files';
    case 'compressing': return 'Compressing';
    case 'verifying': return kind === 'delete_originals' ? 'Verifying originals (SHA-256)' : 'Verifying integrity (SHA-256)';
    case 'verifying_archive': return 'Checking archive before deletion';
    case 'verifying_container': return 'Verifying archive container';
    case 'committing': return 'Finalizing archive';
    case 'restoring': return 'Restoring files';
    case 'exporting': return 'Exporting portable archive';
    case 'importing': return 'Importing archive';
    case 'finalizing': return 'Finalizing file';
    case 'deleting': return 'Deleting verified originals';
    default:
      if (kind === 'restore') return 'Restoring';
      if (kind === 'verify') return 'Verifying';
      if (kind === 'export') return 'Exporting';
      if (kind === 'import') return 'Importing';
      if (kind === 'delete_originals') return 'Removing originals';
      return 'Archiving';
  }
}

function RestoreModal({
  model,
  onClose,
  onStarted,
}: {
  model: ArchivedModelInfo;
  onClose: () => void;
  onStarted: () => Promise<void>;
}) {
  const [plan, setPlan] = useState<RestorePlan>();
  const [destMode, setDestMode] = useState<'original' | 'custom'>('original');
  const [customDir, setCustomDir] = useState('');
  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');

  async function loadPlan(dir?: string) {
    setLoading(true);
    setError('');
    try {
      const res = await invoke<RestorePlan>('archive_restore_plan', {
        modelId: model.modelId,
        customDir: dir || null,
      });
      setPlan(res);
      if (!dir) {
        if (!res.originalInLibrary || !res.originalDir || res.originalConflicts.length > 0) {
          setDestMode('custom');
        } else {
          setDestMode('original');
        }
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadPlan();
  }, [model.modelId]);

  async function pickFolder() {
    setError('');
    try {
      const picked = await invoke<string | null>('archive_pick_restore_folder');
      if (picked) {
        setCustomDir(picked);
        setDestMode('custom');
        await loadPlan(picked);
      }
    } catch (err) {
      setError(String(err));
    }
  }

  async function selectOriginal() {
    setDestMode('original');
    setCustomDir('');
    await loadPlan();
  }

  async function confirmRestore() {
    if (!plan || starting) return;
    const targetDir = destMode === 'custom' ? plan.effectiveDir : plan.originalDir;
    if (!targetDir) {
      setError('Choose a destination folder first.');
      return;
    }
    setStarting(true);
    setError('');
    try {
      const started = await invoke<boolean>('archive_restore', {
        modelId: model.modelId,
        destDir: targetDir,
      });
      if (started) {
        await onStarted();
        onClose();
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setStarting(false);
    }
  }

  const originalAvailable = !!plan && plan.originalInLibrary && !!plan.originalDir && plan.originalConflicts.length === 0;
  const activeDir = destMode === 'custom' ? (customDir ? plan?.effectiveDir || '' : '') : (plan?.originalDir || '');
  const hasConflict = destMode === 'custom'
    ? (!!customDir && (plan?.destConflicts.length ?? 0) > 0)
    : (plan?.originalConflicts.length ?? 0) > 0;
  const canStart = !!plan && !loading && !starting && !!activeDir && !hasConflict && plan.enoughSpace;

  return <Modal title="Restore archived model" onClose={onClose} className="restore-modal" keepTitleBar>
    <div className="modal-body restore-body">
      <div className="restore-model-head">
        <strong>{model.title}</strong>
        <span>{bytes(model.originalBytes)} · {model.fileCount} {model.fileCount === 1 ? 'file' : 'files'}</span>
      </div>

      {loading && !plan ? (
        <p className="subtle"><LoaderCircle size={15} className="spin" /> Checking destination and free space…</p>
      ) : plan && <>
        {plan.originalConflicts.length > 0 && (
          <div className="restore-notice" role="status">
            Original files still exist on disk ({plan.originalConflicts.length} {plan.originalConflicts.length === 1 ? 'file' : 'files'}). Choose another folder or drive to restore a separate copy without touching your originals.
          </div>
        )}

        <div className="restore-choices" role="radiogroup" aria-label="Restore destination">
          {plan.originalDir && plan.originalInLibrary && (
            <label className={`restore-choice ${destMode === 'original' ? 'active' : ''} ${!originalAvailable ? 'disabled' : ''}`}>
              <input
                type="radio"
                name="restore-dest"
                checked={destMode === 'original'}
                disabled={!originalAvailable || starting}
                onChange={() => void selectOriginal()}
              />
              <div>
                <strong>Original location</strong>
                <small title={localPath(plan.originalDir)}>{localPath(plan.originalDir)}</small>
                {plan.originalConflicts.length > 0 && (
                  <span className="restore-tag-warn">Originals already exist here</span>
                )}
              </div>
            </label>
          )}

          <label className={`restore-choice ${destMode === 'custom' ? 'active' : ''}`}>
            <input
              type="radio"
              name="restore-dest"
              checked={destMode === 'custom'}
              disabled={starting}
              onChange={() => { setDestMode('custom'); if (!customDir) void pickFolder(); }}
            />
            <div>
              <strong>Different folder or drive</strong>
              <small title={activeDir && destMode === 'custom' ? localPath(activeDir) : undefined}>
                {customDir && plan.effectiveDir ? localPath(plan.effectiveDir) : 'Choose any folder on this or another drive'}
              </small>
            </div>
            <button type="button" className="button secondary compact-button" disabled={starting} onClick={e => { e.preventDefault(); void pickFolder(); }}>
              <FolderOpen size={14} /> {customDir ? 'Change' : 'Choose folder…'}
            </button>
          </label>
        </div>

        {activeDir && (
          <div className="restore-space">
            <div>
              <span>Destination</span>
              <strong title={localPath(activeDir)}>{localPath(activeDir)}</strong>
            </div>
            <div className="restore-space-metrics">
              <span>
                Required: <strong>{bytes(plan.requiredWithReserve)}</strong>
                {plan.requiredWithReserve > plan.requiredBytes && (
                  <small> ({bytes(plan.requiredBytes)} + {bytes(plan.requiredWithReserve - plan.requiredBytes)} reserve)</small>
                )}
              </span>
              {plan.availableBytes != null && (
                <span className={plan.enoughSpace ? '' : 'restore-space-low'}>
                  Available on {plan.drive}: <strong>{bytes(plan.availableBytes)}</strong>
                </span>
              )}
            </div>
            {!plan.enoughSpace && (
              <Issue>Not enough free space on {plan.drive}. Need {bytes(plan.shortfallBytes)} more or choose another drive.</Issue>
            )}
            {hasConflict && (
              <Issue>Destination already contains existing files ({plan.destConflicts[0]}). Choose an empty folder so nothing is overwritten.</Issue>
            )}
            {!hasConflict && plan.enoughSpace && !plan.destInLibrary && (
              <p className="subtle restore-hint">This folder is outside your watched library folders. Your scan settings will not be changed automatically.</p>
            )}
          </div>
        )}
      </>}

      {error && <div className="modal-error" role="alert">{humanizeError(error).summary}</div>}
    </div>
    <footer className="modal-footer">
      <button className="button secondary" type="button" disabled={starting} onClick={onClose}>Cancel</button>
      <button className="button primary" type="button" disabled={!canStart} onClick={() => void confirmRestore()}>
        {starting ? <><LoaderCircle size={15} className="spin" /> Starting…</> : <><RotateCcw size={15} /> Restore model</>}
      </button>
    </footer>
  </Modal>;
}

function OperationSummaryCard({
  summary,
  onReveal,
  report,
}: {
  summary: OperationSummary;
  onReveal?: (path: string) => void;
  report: (message: string, error?: boolean) => void;
}) {
  const [includeName, setIncludeName] = useState(true);
  const [copied, setCopied] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const savedPct = summary.originalBytes > 0
    ? ((summary.savedBytes / summary.originalBytes) * 100).toFixed(1)
    : '0.0';

  async function copyResults() {
    const plain = formatArchiveSummaryForCopy(summary, { includeModelName: includeName });
    try {
      await navigator.clipboard.writeText(plain);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      report('Could not copy to clipboard.', true);
    }
  }

  return <div className="op-summary">
    <div className="op-summary-grid">
      {summary.kind === 'archive' && <>
        <div><span>Original</span><strong>{bytes(summary.originalBytes)}</strong></div>
        <div><span>Storage added</span><strong>{bytes(summary.storedBytes)}</strong></div>
        <div><span>Saved</span><strong>{bytes(summary.savedBytes)} ({savedPct}%)</strong></div>
        {summary.avgSpeedBps > 0 && <div><span>Avg speed</span><strong>{throughput(summary.avgSpeedBps)}</strong></div>}
        <div><span>Total time</span><strong>{formatDurationMs(summary.totalMs)}</strong></div>
        <div><span>Integrity</span><strong>{summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}</strong></div>
      </>}
      {summary.kind === 'restore' && <>
        <div><span>Restored</span><strong>{bytes(summary.originalBytes)}</strong></div>
        {summary.avgSpeedBps > 0 && <div><span>Avg speed</span><strong>{throughput(summary.avgSpeedBps)}</strong></div>}
        <div><span>Total time</span><strong>{formatDurationMs(summary.totalMs)}</strong></div>
        <div><span>Integrity</span><strong>{summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}</strong></div>
      </>}
      {(summary.kind === 'verify' || summary.kind === 'export' || summary.kind === 'import' || summary.kind === 'delete_originals') && <>
        <div><span>{summary.kind === 'delete_originals' ? 'Reclaimed' : 'Size'}</span><strong>{bytes(summary.kind === 'export' || summary.kind === 'import' ? summary.storedBytes : summary.originalBytes)}</strong></div>
        {summary.avgSpeedBps > 0 && <div><span>Avg speed</span><strong>{throughput(summary.avgSpeedBps)}</strong></div>}
        <div><span>Total time</span><strong>{formatDurationMs(summary.totalMs)}</strong></div>
        <div><span>Integrity</span><strong>{summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}</strong></div>
      </>}
    </div>

    {expanded && <div className="op-summary-details">
      {summary.kind === 'archive' && <>
        <span>Compression time: <strong>{formatDurationMs(summary.compressMs)}</strong></span>
        <span>Verification time: <strong>{formatDurationMs(summary.verifyMs)}</strong></span>
        {summary.dedupedBytes > 0 && <span>Deduplicated: <strong>{bytes(summary.dedupedBytes)}</strong></span>}
        {summary.deltaChunks > 0 && <span>Delta chunks: <strong>{summary.deltaChunks.toLocaleString()}</strong></span>}
      </>}
      <span>Files: <strong>{summary.fileCount}</strong></span>
      {summary.destination && (
        <span className="op-summary-dest" title={localPath(summary.destination)}>
          Location: <strong>{localPath(summary.destination)}</strong>
        </span>
      )}
    </div>}

    <div className="op-summary-actions">
      <button type="button" className="text-button" onClick={() => setExpanded(e => !e)}>
        {expanded ? 'Hide details' : 'Details'}
      </button>
      {summary.destination && onReveal && (
        <button type="button" className="button secondary compact-button" onClick={() => onReveal(summary.destination!)}>
          <FolderOpen size={13} /> Open folder
        </button>
      )}
      <label className="op-summary-toggle" title="Uncheck to omit the model name when copying results">
        <input type="checkbox" checked={includeName} onChange={e => setIncludeName(e.target.checked)} />
        <span>Include model name</span>
      </label>
      <button type="button" className="button secondary compact-button" onClick={() => void copyResults()}>
        {copied ? <><Check size={13} /> Copied</> : <><Copy size={13} /> Copy results</>}
      </button>
    </div>
  </div>;
}

function archivePathKey(path: string) {
  const local = localPath(path);
  return isLinuxPlatform() ? local : local.toLowerCase();
}

function toRequest(model: Model) {
  return {
    id: model.id,
    title: model.title,
    files: model.files.map(f => f.path),
    repo: model.repo?.id || model.profile.repo || null,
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

  const pickerLock = useRef(false);

  async function runEstimate() {
    if (pickerLock.current || !chosenModels.length) return;
    pickerLock.current = true;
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
      pickerLock.current = false;
      setEstimating(false);
    }
  }

  async function startArchive() {
    if (pickerLock.current || !chosenModels.length) return;
    pickerLock.current = true;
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
      pickerLock.current = false;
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
  onReveal,
  onRefresh,
  report,
}: {
  overview?: ArchiveOverview;
  onAdd: () => void;
  indexedFiles: LocalFile[];
  models: Model[];
  onOpenPicker: (id?: string) => void;
  onQuantizeArchived: (model: ArchivedModelInfo) => void;
  onReveal?: (path: string) => void;
  onRefresh: () => Promise<void>;
  report: (message: string, error?: boolean) => void;
}) {
  const [busyAction, setBusyAction] = useState(false);
  const [restoreTarget, setRestoreTarget] = useState<ArchivedModelInfo | null>(null);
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
    for (const f of indexedFiles) s.add(archivePathKey(f.path));
    return s;
  }, [indexedFiles]);

  const companionOwners = useMemo(() => {
    const owners = new Map<string, Set<string>>();
    for (const model of models) {
      for (const comp of model.companions) {
        const key = archivePathKey(comp.path);
        const set = owners.get(key) ?? new Set<string>();
        set.add(model.id);
        owners.set(key, set);
      }
    }
    return owners;
  }, [models]);

  const hasOriginalsOnDisk = (m: ArchivedModelInfo) => {
    const archivePaths = new Set(
      m.files.map(f => f.originalPath && archivePathKey(f.originalPath)).filter(Boolean),
    );
    const archivedWeightOwners = new Set<string>();
    for (const model of models) {
      const weights = model.files.filter(f => !model.companions.includes(f));
      if (weights.some(w => archivePaths.has(archivePathKey(w.path)))) {
        archivedWeightOwners.add(model.id);
      }
    }
    return m.files.some(f => {
      if (!f.originalPath) return false;
      const key = archivePathKey(f.originalPath);
      if (!indexedPathSet.has(key)) return false;
      const owners = companionOwners.get(key);
      if (owners && [...owners].some(ownerId => !archivedWeightOwners.has(ownerId))) {
        return false;
      }
      return true;
    });
  };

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
        const started = await invoke<boolean>('archive_import');
        if (started) await onRefresh();
      } catch (err) {
        report(humanizeError(String(err)).summary, true);
      }
    });
  }

  async function verifyModel(modelId: string) {
    await withLock(async () => {
      try {
        const started = await invoke<boolean>('archive_verify', { modelId });
        if (started) await onRefresh();
      } catch (err) {
        report(humanizeError(String(err)).summary, true);
      }
    });
  }

  async function exportCold(modelId: string) {
    await withLock(async () => {
      try {
        const started = await invoke<boolean>('archive_export', { modelId });
        if (started) await onRefresh();
      } catch (err) {
        report(humanizeError(String(err)).summary, true);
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
        report(humanizeError(String(err)).summary, true);
      }
    });
  }

  async function deleteOriginals(modelId: string) {
    await withLock(async () => {
      try {
        const started = await invoke<boolean>('archive_delete_originals', { modelId });
        if (started) await onRefresh();
      } catch (err) {
        report(humanizeError(String(err)).summary, true);
      }
    });
  }

  if (!overview) {
    return <div className="loading"><LoaderCircle size={19} className="spin" /> Loading archive store…</div>;
  }

  const { summary, job } = overview;
  const hasBytes = !!job?.progress && job.progress.bytesTotal > 0;
  const rawPct = hasBytes
    ? Math.min(100, (job!.progress!.bytesDone / job!.progress!.bytesTotal) * 100)
    : 0;
  // Never display 100% while verification or finalization stages remain
  const stageLow = (job?.progress?.stage || '').toLowerCase();
  const pct = job?.state === 'running' && rawPct >= 99.9 && (stageLow === 'compressing' || stageLow === 'importing')
    ? 99.9
    : rawPct;

  const running = job?.state === 'running';
  const populated = summary.models.length > 0;
  const liveSpeed = running ? (job?.smoothedSpeedBps || job?.progress?.speedBps || 0) : 0;
  const liveEta = running && !job?.stalled && job?.stageEtaSecs != null ? job.stageEtaSecs : null;
  const liveStage = stageLabel(job?.progress?.stage, job?.kind);
  const canCancel = running && job?.cancellable !== false;
  const parsedError = job?.error ? humanizeError(job.error) : null;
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
            <div className="archive-kicker"><LoaderCircle size={15} className="spin"/> {liveStage}{job.modelCount > 1 ? ` · ${job.modelIndex} of ${job.modelCount}` : ''}</div>
            <h2>{hasBytes ? pct.toFixed(1) + '%' : 'Preparing…'}</h2>
            <div className={`archive-measure ${!hasBytes ? 'indeterminate' : ''}`} role="progressbar" aria-label={liveStage} aria-valuenow={hasBytes ? Math.round(pct) : undefined}><i style={{width: (hasBytes ? pct : 35) + '%'}}/></div>
            <p>
              {job.progress?.modelTitle || 'Waiting for model data'}
              {liveEta != null ? ` · ~${formatDuration(liveEta)} left` : job.stalled ? ' · Waiting on disk I/O…' : ''}
            </p>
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
    {summary.indexWarning && <Issue>{summary.indexWarning}</Issue>}
    {job && <section className={`archive-job-card state-${job.state}`}>
      <div className="archive-job-head">
        <h2>
          {job.state === 'running'
            ? <>{liveStage}</>
            : job.state === 'done'
              ? <><CheckCircle2 size={16} /> Completed</>
              : <><X size={16} /> {job.state === 'cancelled' ? 'Cancelled' : 'Failed'}</>}
        </h2>
        {job.state === 'running'
          ? (canCancel
            ? <button className="button secondary compact-button" onClick={() => { void invoke('archive_cancel').catch(err => report(String(err), true)); }}>Cancel</button>
            : <span className="subtle">Finalizing — cancellation unavailable</span>)
          : <button className="text-button" onClick={() => { void invoke('archive_clear_job').then(onRefresh).catch(err => report(String(err), true)); }}>Dismiss</button>}
      </div>

      {job.progress && job.state === 'running' && <>
        {job.progress.currentFile && <p className="subtle">{job.progress.currentFile}</p>}
        <div className="transfer-stats">
          {hasBytes && <span>{bytes(job.progress.bytesDone)} / {bytes(job.progress.bytesTotal)}</span>}
          {liveSpeed > 0 && <span>{throughput(liveSpeed)}</span>}
          {liveEta != null
            ? <span>Stage ETA: ~{formatDuration(liveEta)} left</span>
            : job.stalled
              ? <span>Waiting on disk I/O…</span>
              : hasBytes && <span>Estimating time…</span>}
          {job.elapsedSecs != null && job.elapsedSecs >= 1 && <span>Elapsed: {formatDuration(job.elapsedSecs)}</span>}
          {job.progress.dedupedSoFar > 0 && <span>Deduped: {bytes(job.progress.dedupedSoFar)}</span>}
          {job.progress.deltaChunksSoFar > 0 && <span>Delta chunks: {job.progress.deltaChunksSoFar}</span>}
        </div>
      </>}

      {job.summary && job.state === 'done' && (
        <OperationSummaryCard summary={job.summary} onReveal={onReveal} report={report} />
      )}
      {job.message && !job.summary && <p className="subtle">{job.message}</p>}
      {parsedError && <div className="op-error">
        <Issue>{parsedError.summary}</Issue>
        {parsedError.detail && (
          <details className="error-details"><summary>Technical details</summary><code>{parsedError.detail}</code></details>
        )}
      </div>}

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
                <button className="button primary compact-button" disabled={busy} title="Restore archived model to original or alternate folder" onClick={() => setRestoreTarget(m)}>
                  <RotateCcw size={13} /> Restore
                </button>
                {archivedMaster(m.files) && (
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
    {restoreTarget && (
      <RestoreModal
        model={restoreTarget}
        onClose={() => setRestoreTarget(null)}
        onStarted={onRefresh}
      />
    )}
  </div>;
}

