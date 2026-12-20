import { invoke } from '@tauri-apps/api/core';
import { CheckCircle2, ChevronLeft, ChevronRight, Download, LoaderCircle, FileBox, ArrowRight } from 'lucide-react';
import { useCallback, useEffect, useState, useRef } from 'react';
import { Issue } from './library';
import { Modal } from './panels';
import { ModelLogo } from './model-logo';
import { bytes } from './types';

export interface QuantTarget {
  title: string;
  repo?: string | null;
  files: string[];
  archivedModelId?: string;
}

interface QuantRecipe {
  name: string;
  sourceRepo?: string | null;
  baseType: string;
  imatrixFile?: string | null;
  tensorTypes: [string, string][];
  fromUnslothHeader: boolean;
  tensorCount: number;
}

interface QuantJobStatus {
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
  outputPath?: string | null;
  message?: string | null;
  error?: string | null;
}

interface QuantToolInfo {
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

export function QuantizeModal({
  target,
  offline,
  onClose,
  onFinished,
  report,
}: {
  target: QuantTarget;
  offline: boolean;
  onClose: () => void;
  onFinished: () => Promise<void>;
  report: (message: string, error?: boolean) => void;
}) {
  const [tool, setTool] = useState<QuantToolInfo>();
  const [recipes, setRecipes] = useState<QuantRecipesResponse>();
  const [selectedRecipe, setSelectedRecipe] = useState('Q4_K_M');
  const [installing, setInstalling] = useState(false);
  const [fetching, setFetching] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');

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

  const refreshRecipes = useCallback(async (repoVal: string) => {
    try {
      const res = await invoke<QuantRecipesResponse>('quant_list_recipes', {
        repo: repoVal.trim() || null,
        title: target.title,
      });
      setRecipes(res);
      if (res.cached.length > 0) {
        const pref = res.cached.find(r => r.name.includes('UD-Q4_K_XL'))
          || res.cached.find(r => r.name.includes('Q4_K'))
          || res.cached[0];
        setSelectedRecipe(pref.name);
      } else if (repoVal.trim() && !offline && !autoFetched.current) {
        // Silently cache Unsloth/HF per-layer recipes + imatrix.gguf once for offline use.
        autoFetched.current = true;
        setFetching(true);
        try {
          const fetched = await invoke<QuantRecipesResponse>('quant_fetch_recipes', {
            repo: repoVal.trim(),
            title: target.title,
          });
          setRecipes(fetched);
          if (fetched.cached.length > 0) {
            const pref = fetched.cached.find(r => r.name.includes('UD-Q4_K_XL'))
              || fetched.cached.find(r => r.name.includes('Q4_K'))
              || fetched.cached[0];
            setSelectedRecipe(pref.name);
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
  }, [target.title, offline]);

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
    if (actionLock.current || !recipes) return;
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
          recipeName: selected?.name || selectedRecipe,
          outputDir: null,
          sourceRepo: target.repo || null,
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

  const job = tool?.job?.state === 'running' || tool?.job?.modelTitle === target.title ? tool?.job : null;
  const running = job?.state === 'running';
  const allOptions = [
    ...(recipes?.cached || []),
    ...(recipes?.presets || []).filter(p => !(recipes?.cached || []).some(c => c.name === p.name)),
  ];

  // Keep one best preset per bit tier (Q2 · Q3 · Q4 · Q5 · Q6 · Q8) so the dial stays clean and uncluttered.
  const byBit = new Map<number, QuantRecipe>();
  for (const opt of allOptions) {
    const b = bits(opt);
    if (b < 2 || b > 8) continue;
    const prev = byBit.get(b);
    if (!prev || presetPriority(opt) > presetPriority(prev)) {
      byBit.set(b, opt);
    }
  }
  const presets = [...byBit.entries()].sort((a, b) => a[0] - b[0]).map(([, opt]) => opt);
  const index = Math.max(0, presets.findIndex(p => p.name === selectedRecipe));
  const selected = presets[index];
  const busy = fetching || starting || installing || running;
  const changing = !selected || busy || presets.length < 2;
  const precision = selected ? bits(selected) : 0;
  const description = precision <= 3 ? 'Smaller file · More quality loss'
    : precision === 4 ? 'Balanced size and quality'
    : precision <= 6 ? 'Higher quality · Larger file' : 'High precision · Larger file';
  const name = (value: string) => value.replace(/[^a-zA-Z0-9._-]+/gu,'-').replace(/-+/g,'-').replace(/^[-_.]+|[-_.]+$/g,'') || 'model';
  const activeName = selected?.name || selectedRecipe;
  const output = `${name(target.title)}-${name(activeName)}.gguf`;
  function step(direction: number) {
    if (changing) return;
    setSelectedRecipe(presets[(index + direction + presets.length) % presets.length].name);
  }
  async function jobAction() {
    if (actionLock.current) return;
    actionLock.current = true;
    try {
      await invoke(running ? 'quant_cancel' : 'quant_clear_job');
      await refreshTool();
    } catch (err) { setError(String(err)); }
    finally { actionLock.current = false; }
  }
  return <Modal title="Quantize model" onClose={onClose} className="quant-dialog" keepTitleBar>
    <div className="quant-content">
      <div className="quant-source">
        <ModelLogo model={{title:target.title, facts:{}}}/>
        <strong>{target.title}</strong>
        <span>{target.archivedModelId ? 'Archived' : 'Local'} GGUF</span>
      </div>
      {!job && <p className="quant-note">{target.archivedModelId ? 'We’ll temporarily restore the archive to create a lower-precision copy.' : 'Create a lower-precision copy to reduce memory use.'} Quality may decrease.</p>}
      {job ? <section className="quant-job" aria-live="polite">
        <strong>{running ? (job.stage === 'restoring' ? 'Restoring model' : 'Quantizing') :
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
        {job.message && <p>{job.message}</p>}
        {job.error && <Issue>{job.error}</Issue>}
      </section> : <>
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
              <span>{selected.fromUnslothHeader ? 'Custom recipe' : description}</span>
            </div> : <span>{error ? 'Presets unavailable' : 'Loading presets…'}</span>}
          </div>
          <button type="button" disabled={changing} aria-label="Next preset" onClick={() => step(1)}><ChevronRight/></button>
          <div className="quant-scale">
            <input type="range" min={0} max={Math.max(0,presets.length-1)} disabled={changing} value={Math.max(0,index)}
              aria-label="Output preset" aria-valuetext={selected?.name}
              onChange={event => setSelectedRecipe(presets[event.currentTarget.valueAsNumber].name)}/>
            {Array.from({length:41},(_,i)=><i key={i} className={i%5===0?'major':''}/>)}
            <b style={{left: `${presets.length > 1 ? 100*Math.max(0,index)/(presets.length-1) : 50}%`}}/>
          </div>
        </section>
        {selected && <div className="quant-output"><FileBox size={16}/><span title={output}>{output}</span></div>}
        {fetching && <p className="quant-note"><LoaderCircle size={13} className="spin"/> Caching per-layer recipes &amp; imatrix for offline use…</p>}
        {!fetching && recipes?.hasImatrix && <p className="quant-note">Using cached imatrix &amp; per-layer recipes offline.</p>}
        {tool && !tool.installed && <div className="quant-install">
          <p>{offline ? 'Go online to install the quantizer.' : 'Install the verified llama.cpp quantizer once to use it offline.'}</p>
          <button disabled={busy || offline} onClick={installQuantizer}><Download size={15}/>{installing?'Installing…':'Install quantizer'}</button>
        </div>}
      </>}
      {error && <div role="alert" className="quant-error">{error}</div>}
    </div>
    <footer className="modal-footer">
      {job ? <>
        <button onClick={jobAction}>{running?'Cancel job':'Dismiss'}</button>
        <button className="quant-go" onClick={onClose}>{running?'Run in background':'Close'}</button>
      </> : <>
        <span><CheckCircle2 size={14}/> Original stays intact</span>
        <button className="quant-go" disabled={!tool?.installed || busy || !selected} onClick={startQuantize}>
          {starting ? <><LoaderCircle size={16} className="spin"/> Starting…</> : <>Quantize <ArrowRight size={16}/></>}
        </button>
      </>}
    </footer>
  </Modal>;
}

function bits(recipe: QuantRecipe) {
  return Number(recipe.name.match(/Q(\d+)/i)?.[1] || recipe.baseType.match(/Q(\d+)/i)?.[1] || 0);
}

function presetPriority(recipe: QuantRecipe) {
  const n = recipe.name.toUpperCase();
  let score = recipe.fromUnslothHeader ? 100 : 0;
  if (n.includes('UD-') && n.endsWith('_XL')) score += 50;
  else if (n.includes('UD-') && n.endsWith('_M')) score += 45;
  else if (n.endsWith('_K_M') || n === 'Q6_K' || n === 'Q8_0') score += 40;
  else if (n.endsWith('_K')) score += 30;
  else if (n.includes('IQ')) score += 10;
  return score;
}

function formatDuration(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}
