import { invoke } from '@tauri-apps/api/core';
import { AlertTriangle, Check, CheckCircle2, ChevronLeft, ChevronRight, Copy, Download, FolderOpen, LoaderCircle, FileBox, ArrowRight } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState, useRef } from 'react';
import { Issue } from './library';
import { formatDuration, formatQuantSummaryForCopy, humanizeError } from './operation-summary';
import { Modal } from './panels';
import { ModelLogo } from './model-logo';
import { bytes, localPath } from './types';

export interface QuantTarget {
  title: string;
  repo?: string | null;
  files: string[];
  archivedModelId?: string;
  sourcePrecision?: string | null;
  sourceBytes?: number;
}

export interface QuantRecipe {
  name: string;
  sourceRepo?: string | null;
  baseType: string;
  imatrixFile?: string | null;
  tensorTypes: [string, string][];
  fromUnslothHeader: boolean;
  tensorCount: number;
}

export interface QuantJobStatus {
  state: 'running' | 'done' | 'failed' | 'cancelled';
  stage: string;
  modelTitle: string;
  recipeName: string;
  tensorsDone: number;
  tensorsTotal: number;
  percent: number;
  elapsedSecs?: number;
  etaSecs?: number | null;
  bytesWritten?: number;
  sourceBytes?: number;
  sourcePrecision?: string | null;
  outputPath?: string | null;
  message?: string | null;
  error?: string | null;
}

export interface QuantToolInfo {
  installed: boolean;
  path?: string | null;
  source: string;
  job?: QuantJobStatus | null;
}

interface QuantRecipesResponse {
  recipeKey: string;
  hasImatrix: boolean;
  imatrixBytes: number;
  cached: QuantRecipe[];
  presets: QuantRecipe[];
}

export function recipeBits(recipe: Pick<QuantRecipe, 'name' | 'baseType'>): number {
  const n = recipe.name.toUpperCase();
  const b = recipe.baseType.toUpperCase();
  for (const s of [n, b]) {
    if (s.includes('F32') || s.includes('FP32')) return 32;
    if (s.includes('BF16') || s.includes('F16') || s.includes('FP16')) return 16;
    if (s.includes('MXFP4') || s.includes('NVFP4')) return 4;
    const m = s.match(/(?:IQ|TQ|Q)(\d+)/i);
    if (m) return Number(m[1]);
  }
  return 0;
}

export function precisionBits(label?: string | null): number | null {
  if (!label) return null;
  const u = label.trim().toUpperCase();
  if (!u) return null;
  if (u.includes('F32') || u.includes('FP32')) return 32;
  if (u.includes('BF16') || u.includes('F16') || u.includes('FP16')) return 16;
  if (u.includes('MXFP4') || u.includes('NVFP4')) return 4;
  const m = u.match(/(?:IQ|TQ|Q)(\d+)/i);
  if (m) return Number(m[1]);
  return null;
}

export function estimateQuantSizeBytes(sourceBytes: number, sourceBits: number | null, targetBits: number): number | null {
  if (!sourceBytes || sourceBytes <= 0 || !targetBits || targetBits <= 0) return null;
  const srcB = sourceBits && sourceBits > 0 ? sourceBits : 16;
  // Approximate overhead factor (quantization scales/metadata add ~0.45 bits/weight on average)
  const effectiveTarget = targetBits + 0.45;
  const ratio = Math.min(0.95, Math.max(0.08, effectiveTarget / srcB));
  return Math.round(sourceBytes * ratio);
}

export function QuantizeModal({
  target,
  offline,
  onClose,
  onFinished,
  onReveal,
  report,
}: {
  target: QuantTarget;
  offline: boolean;
  onClose: () => void;
  onFinished: () => Promise<void>;
  onReveal?: (path: string) => void;
  report: (message: string, error?: boolean) => void;
}) {
  const [tool, setTool] = useState<QuantToolInfo>();
  const [recipes, setRecipes] = useState<QuantRecipesResponse>();
  const [selectedRecipe, setSelectedRecipe] = useState('Q4_K_M');
  const [showAllVariants, setShowAllVariants] = useState(false);
  const [confirmRequant, setConfirmRequant] = useState(false);
  const [includeNameInCopy, setIncludeNameInCopy] = useState(true);
  const [copied, setCopied] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [fetching, setFetching] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');

  const sourceBits = useMemo(() => precisionBits(target.sourcePrecision), [target.sourcePrecision]);
  const sourceAlreadyQuantized = sourceBits != null && sourceBits <= 8;

  const wasRunning = useRef(false);
  const autoFetched = useRef(false);
  const refreshTool = useCallback(async () => {
    try {
      const info = await invoke<QuantToolInfo>('quant_tool_info');
      setTool(info);
      if (wasRunning.current && info.job?.state === 'done') void onFinished();
      wasRunning.current = info.job?.state === 'running';
    } catch (err) {
      setError(String(err));
    }
  }, [onFinished]);

  const pickBestDefault = useCallback((list: QuantRecipe[]) => {
    const valid = sourceAlreadyQuantized && sourceBits != null
      ? list.filter(r => { const b = recipeBits(r); return b >= 1 && b < sourceBits; })
      : list;
    const pool = valid.length ? valid : list;
    return pool.find(r => r.name.includes('UD-Q4_K_XL'))
      || pool.find(r => r.name === 'Q4_K_M')
      || pool.find(r => r.name.includes('Q4_K'))
      || pool[0];
  }, [sourceAlreadyQuantized, sourceBits]);

  const refreshRecipes = useCallback(async (repoVal: string) => {
    try {
      const res = await invoke<QuantRecipesResponse>('quant_list_recipes', {
        repo: repoVal.trim() || null,
        title: target.title,
      });
      setRecipes(res);
      const initialList = [
        ...res.cached,
        ...res.presets.filter(p => !res.cached.some(c => c.name === p.name)),
      ];
      if (initialList.length > 0) {
        const pref = pickBestDefault(initialList);
        if (pref) setSelectedRecipe(pref.name);
      }
      if (res.cached.length === 0 && repoVal.trim() && !offline && !autoFetched.current) {
        autoFetched.current = true;
        setFetching(true);
        try {
          const fetched = await invoke<QuantRecipesResponse>('quant_fetch_recipes', {
            repo: repoVal.trim(),
            title: target.title,
          });
          setRecipes(fetched);
          if (fetched.cached.length > 0) {
            const pref = pickBestDefault(fetched.cached);
            if (pref) setSelectedRecipe(pref.name);
          }
        } catch {
          // Keep built-in offline presets if the repo has no quantized GGUF headers or network is unavailable.
        } finally {
          setFetching(false);
        }
      }
    } catch (err) {
      setError(String(err));
    }
  }, [target.title, offline, pickBestDefault]);

  useEffect(() => {
    void refreshTool();
    void refreshRecipes(target.repo || '');
  }, [refreshTool, refreshRecipes, target.repo]);

  useEffect(() => {
    if (tool?.job?.state !== 'running') return;
    let stopped = false;
    let timer = 0;
    async function tick() {
      await refreshTool();
      if (!stopped) timer = window.setTimeout(tick, 500);
    }
    timer = window.setTimeout(tick, 500);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [tool?.job?.state, refreshTool]);

  const actionLock = useRef(false);

  const job = tool?.job?.state === 'running' || tool?.job?.modelTitle === target.title ? tool?.job : null;
  const running = job?.state === 'running';

  const allOptions = useMemo(() => {
    const merged = [
      ...(recipes?.cached || []),
      ...(recipes?.presets || []).filter(p => !(recipes?.cached || []).some(c => c.name === p.name)),
    ];
    return merged
      .filter(opt => {
        const b = recipeBits(opt);
        return b >= 1 && b <= 8;
      })
      .sort((a, b) => recipeBits(a) - recipeBits(b) || presetPriority(b) - presetPriority(a) || a.name.localeCompare(b.name));
  }, [recipes]);

  // Dial keeps one top preset per bit tier (1-bit .. 8-bit) so beginners aren't overwhelmed;
  // "All variants" exposes every supported variant (including IQ4_XS, MXFP4, IQ1_M, Q4_K_M, UD-Q4_K_XL, etc.).
  const dialPresets = useMemo(() => {
    const byBit = new Map<number, QuantRecipe>();
    for (const opt of allOptions) {
      const b = recipeBits(opt);
      if (b < 1 || b > 8) continue;
      const prev = byBit.get(b);
      if (!prev || presetPriority(opt) > presetPriority(prev)) {
        byBit.set(b, opt);
      }
    }
    return [...byBit.entries()].sort((a, b) => a[0] - b[0]).map(([, opt]) => opt);
  }, [allOptions]);

  const activeList = showAllVariants ? allOptions : dialPresets;
  const selected = allOptions.find(p => p.name === selectedRecipe) || activeList[0];
  const dialIndex = Math.max(0, dialPresets.findIndex(p => p.name === selected?.name));
  const targetBits = selected ? recipeBits(selected) : 0;
  const isUpscaleOrSame = sourceAlreadyQuantized && sourceBits != null && targetBits >= sourceBits;
  const needsRequantConfirm = sourceAlreadyQuantized && !isUpscaleOrSame;

  const estOutputBytes = useMemo(
    () => estimateQuantSizeBytes(target.sourceBytes || 0, sourceBits, targetBits),
    [target.sourceBytes, sourceBits, targetBits],
  );

  async function installQuantizer() {
    if (actionLock.current) return;
    actionLock.current = true;
    setError('');
    setInstalling(true);
    try {
      const msg = await invoke<string>('quant_install_tool');
      report(msg);
      await refreshTool();
    } catch (err) {
      setError(String(err));
    } finally {
      actionLock.current = false;
      setInstalling(false);
    }
  }

  async function startQuantize() {
    if (actionLock.current || !recipes || !selected || isUpscaleOrSame) return;
    if (needsRequantConfirm && !confirmRequant) return;
    actionLock.current = true;
    setError('');
    setStarting(true);
    try {
      await invoke('quant_start', {
        request: {
          title: target.title,
          files: target.files,
          archivedModelId: target.archivedModelId || null,
          recipeKey: recipes.recipeKey,
          recipeName: selected.name,
          outputDir: null,
          sourceRepo: target.repo || null,
          allowRequantize: needsRequantConfirm && confirmRequant,
        },
      });
      wasRunning.current = true;
      await refreshTool();
    } catch (err) {
      setError(String(err));
      await refreshTool();
    } finally {
      actionLock.current = false;
      setStarting(false);
    }
  }

  const busy = fetching || starting || installing || running;
  const changing = !selected || busy || dialPresets.length < 2;
  const description = targetBits <= 2 ? 'Ultra-compact · Significant quality loss'
    : targetBits === 3 ? 'Smaller file · More quality loss'
    : targetBits === 4 ? 'Balanced size and quality'
    : targetBits <= 6 ? 'Higher quality · Larger file' : 'High precision · Larger file';
  const sanitize = (value: string) => value.replace(/[^a-zA-Z0-9._-]+/gu,'-').replace(/-+/g,'-').replace(/^[-_.]+|[-_.]+$/g,'') || 'model';
  const activeName = selected?.name || selectedRecipe;
  const output = `${sanitize(target.title)}-${sanitize(activeName)}.gguf`;

  function step(direction: number) {
    if (changing) return;
    const next = dialPresets[(dialIndex + direction + dialPresets.length) % dialPresets.length];
    if (next) setSelectedRecipe(next.name);
  }

  async function jobAction() {
    if (actionLock.current) return;
    actionLock.current = true;
    try {
      await invoke(running ? 'quant_cancel' : 'quant_clear_job');
      if (!running && !target.files.length && !target.archivedModelId) { onClose(); return; }
      await refreshTool();
    } catch (err) { setError(String(err)); }
    finally { actionLock.current = false; }
  }

  async function copyQuantResults() {
    if (!job) return;
    const plain = formatQuantSummaryForCopy({
      title: job.modelTitle,
      sourcePrecision: job.sourcePrecision || target.sourcePrecision,
      recipeName: job.recipeName,
      sourceBytes: job.sourceBytes || target.sourceBytes || 0,
      outputBytes: job.bytesWritten || 0,
      elapsedSecs: job.elapsedSecs || 0,
      outputPath: job.outputPath,
    }, { includeModelName: includeNameInCopy });
    try {
      await navigator.clipboard.writeText(plain);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      report('Could not copy to clipboard.', true);
    }
  }

  const hasHiddenVariants = allOptions.length > dialPresets.length;
  const canStart = !!tool?.installed && !busy && !!selected && !isUpscaleOrSame && (!needsRequantConfirm || confirmRequant);

  return <Modal title="Quantize model" onClose={onClose} className="quant-dialog" keepTitleBar>
    <div className="quant-content">
      <div className="quant-source">
        <ModelLogo model={{title:target.title, facts:{}}}/>
        <strong>{target.title}</strong>
        <span>
          {target.archivedModelId ? 'Archived' : 'Local'} GGUF
          {target.sourcePrecision ? ` · ${target.sourcePrecision}` : ''}
        </span>
      </div>

      {!job && !sourceAlreadyQuantized && (
        <p className="quant-note">
          {target.archivedModelId ? 'Temporarily restores the archive to create a lower-precision copy.' : 'Create a lower-precision copy to reduce memory use.'} Original files stay intact.
        </p>
      )}

      {!job && sourceAlreadyQuantized && (
        <div className="quant-warning" role="status">
          <AlertTriangle size={16} />
          <div>
            <strong>Already quantized ({target.sourcePrecision})</strong>
            <p>
              {isUpscaleOrSame
                ? `Cannot quantize from ${target.sourcePrecision} to ${activeName}. Increasing or matching bit width cannot recover previously lost precision and produces a larger file with worse quality.`
                : `Requantizing an already-quantized model reduces quality compared to starting from BF16/F16.`}
            </p>
          </div>
        </div>
      )}

      {job ? <section className="quant-job" aria-live="polite">
        <strong>{running ? (job.stage === 'restoring' ? 'Restoring archive' : 'Quantizing') :
          job.state === 'done' ? 'Quantization complete' : job.state === 'failed' ? 'Quantization failed' : 'Quantization cancelled'}</strong>
        <p>{job.modelTitle} · {job.recipeName}</p>
        {running && <>
          <progress value={job.percent} max={100} aria-label="Quantization progress"/>
          <div>
            <span>{job.percent.toFixed(1)}%{job.tensorsTotal > 0 ? ` · ${job.tensorsDone} / ${job.tensorsTotal} tensors` : ''}</span>
            <span>
              {job.etaSecs != null ? `~${formatDuration(job.etaSecs)} left` : job.elapsedSecs ? `${formatDuration(job.elapsedSecs)} elapsed` : 'Starting…'}
              {job.bytesWritten ? ` · ${bytes(job.bytesWritten)}` : ''}
            </span>
          </div>
        </>}
        {job.state === 'done' && (
          <div className="op-summary">
            <div className="op-summary-grid">
              {(job.sourcePrecision || target.sourcePrecision) && (
                <div><span>Source</span><strong>{job.sourcePrecision || target.sourcePrecision}</strong></div>
              )}
              <div><span>Output</span><strong>{job.recipeName}</strong></div>
              {(job.sourceBytes || target.sourceBytes || 0) > 0 && (
                <div><span>Original size</span><strong>{bytes(job.sourceBytes || target.sourceBytes || 0)}</strong></div>
              )}
              {(job.bytesWritten || 0) > 0 && (
                <div><span>Output size</span><strong>{bytes(job.bytesWritten || 0)}</strong></div>
              )}
              {(job.sourceBytes || target.sourceBytes || 0) > 0 && (job.bytesWritten || 0) > 0 && (
                <div>
                  <span>Difference</span>
                  <strong>
                    {(() => {
                      const src = job.sourceBytes || target.sourceBytes || 0;
                      const diff = src - (job.bytesWritten || 0);
                      const pct = ((Math.abs(diff) / src) * 100).toFixed(1);
                      return `${diff >= 0 ? '-' : '+'}${bytes(Math.abs(diff))} (${pct}%)`;
                    })()}
                  </strong>
                </div>
              )}
              {(job.elapsedSecs || 0) > 0 && (
                <div><span>Time</span><strong>{formatDuration(job.elapsedSecs || 0)}</strong></div>
              )}
            </div>
            {job.outputPath && (
              <p className="subtle" style={{ margin: 0, overflowWrap: 'anywhere' }}>Saved to {localPath(job.outputPath)}</p>
            )}
            <div className="op-summary-actions">
              {job.outputPath && onReveal && (
                <button type="button" className="button secondary compact-button" onClick={() => onReveal(job.outputPath!)}>
                  <FolderOpen size={13} /> Open folder
                </button>
              )}
              <label className="op-summary-toggle">
                <input type="checkbox" checked={includeNameInCopy} onChange={e => setIncludeNameInCopy(e.target.checked)} />
                <span>Include model name</span>
              </label>
              <button type="button" className="button secondary compact-button" onClick={() => void copyQuantResults()}>
                {copied ? <><Check size={13} /> Copied</> : <><Copy size={13} /> Copy results</>}
              </button>
            </div>
          </div>
        )}
        {job.message && job.state !== 'done' && <p>{job.message}</p>}
        {job.error && <Issue>{humanizeError(job.error).summary}</Issue>}
      </section> : <>
        {!showAllVariants ? (
          <section className="quant-dial" aria-label="Output preset" onKeyDown={e => {
            if (e.target instanceof HTMLInputElement) return;
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.preventDefault();
              step(e.key === 'ArrowLeft' ? -1 : 1);
            }
          }}>
            <button type="button" disabled={changing} aria-label="Previous preset" onClick={() => step(-1)}><ChevronLeft/></button>
            <div aria-live="polite" aria-atomic="true">
              {selected ? <div key={selected.name} className="quant-value">
                <strong>{selected.name}</strong>
                <span>{selected.fromUnslothHeader ? 'Unsloth recipe' : description}</span>
              </div> : <span>{error ? 'Presets unavailable' : 'Loading presets…'}</span>}
            </div>
            <button type="button" disabled={changing} aria-label="Next preset" onClick={() => step(1)}><ChevronRight/></button>
            <div className="quant-scale">
              <input type="range" min={0} max={Math.max(0, dialPresets.length - 1)} disabled={changing} value={Math.max(0, dialIndex)}
                aria-label="Output preset" aria-valuetext={selected?.name}
                onChange={event => {
                  const pick = dialPresets[event.currentTarget.valueAsNumber];
                  if (pick) setSelectedRecipe(pick.name);
                }}/>
              {Array.from({length:41},(_,i)=><i key={i} className={i%5===0?'major':''}/>)}
              <b style={{left: `${dialPresets.length > 1 ? 100 * Math.max(0, dialIndex) / (dialPresets.length - 1) : 50}%`}}/>
            </div>
          </section>
        ) : (
          <div className="quant-variants-list" role="radiogroup" aria-label="All quantization variants">
            {allOptions.map(opt => {
              const b = recipeBits(opt);
              const blocked = sourceAlreadyQuantized && sourceBits != null && b >= sourceBits;
              const est = estimateQuantSizeBytes(target.sourceBytes || 0, sourceBits, b);
              const isCommon = dialPresets.some(d => d.name === opt.name);
              return (
                <label key={opt.name} className={`quant-variant-row ${selected?.name === opt.name ? 'active' : ''} ${blocked ? 'disabled' : ''}`}>
                  <input
                    type="radio"
                    name="quant-variant"
                    disabled={busy || blocked}
                    checked={selected?.name === opt.name}
                    onChange={() => setSelectedRecipe(opt.name)}
                  />
                  <div>
                    <strong>{opt.name}</strong>
                    <small>{opt.fromUnslothHeader ? 'Unsloth recipe' : isCommon ? 'Common' : 'Advanced'} · {b}-bit</small>
                  </div>
                  <span>{blocked ? 'Higher/same bits' : est ? `~${bytes(est)} (est.)` : opt.baseType}</span>
                </label>
              );
            })}
          </div>
        )}

        {hasHiddenVariants && (
          <button type="button" className="quant-toggle-variants" onClick={() => setShowAllVariants(v => !v)}>
            {showAllVariants ? 'Back to simple dial' : `All variants (${allOptions.length} — includes IQ4_XS, advanced & 1-bit)`}
          </button>
        )}

        {selected && (
          <div className="quant-output">
            <FileBox size={16}/>
            <span title={output}>{output}</span>
            {estOutputBytes != null && !isUpscaleOrSame && (
              <small className="quant-est">~{bytes(estOutputBytes)} est.</small>
            )}
          </div>
        )}

        {needsRequantConfirm && (
          <label className="quant-confirm-check">
            <input type="checkbox" checked={confirmRequant} onChange={e => setConfirmRequant(e.target.checked)} />
            <span>I understand requantizing from {target.sourcePrecision} to {activeName} lowers quality</span>
          </label>
        )}

        {fetching && <p className="quant-note"><LoaderCircle size={13} className="spin"/> Caching per-layer recipes &amp; imatrix for offline use…</p>}
        {!fetching && recipes?.hasImatrix && <p className="quant-note">Using cached imatrix &amp; per-layer recipes offline.</p>}
        {tool && !tool.installed && <div className="quant-install">
          <p>{offline ? 'Go online to install the quantizer.' : 'Install the verified llama.cpp quantizer once to use it offline.'}</p>
          <button disabled={busy || offline} onClick={installQuantizer}><Download size={15}/>{installing?'Installing…':'Install quantizer'}</button>
        </div>}
      </>}
      {error && <div role="alert" className="quant-error">{humanizeError(error).summary}</div>}
    </div>
    <footer className="modal-footer">
      {job ? <>
        <button onClick={jobAction}>{running?'Cancel job':'Dismiss'}</button>
        <button className="quant-go" onClick={onClose}>{running?'Run in background':'Close'}</button>
      </> : <>
        <span><CheckCircle2 size={14}/> Original stays intact</span>
        <button className="quant-go" disabled={!canStart} onClick={startQuantize}>
          {starting ? <><LoaderCircle size={16} className="spin"/> Starting…</> : <>Quantize <ArrowRight size={16}/></>}
        </button>
      </>}
    </footer>
  </Modal>;
}

function presetPriority(recipe: QuantRecipe) {
  const n = recipe.name.toUpperCase();
  let score = recipe.fromUnslothHeader ? 100 : 0;
  if (n.includes('UD-') && n.endsWith('_XL')) score += 50;
  else if (n.includes('UD-') && n.endsWith('_M')) score += 45;
  else if (n.endsWith('_K_M') || n === 'Q6_K' || n === 'Q8_0') score += 40;
  else if (n.endsWith('_K')) score += 30;
  else if (n.includes('MXFP4')) score += 20;
  else if (n.includes('IQ')) score += 10;
  return score;
}
