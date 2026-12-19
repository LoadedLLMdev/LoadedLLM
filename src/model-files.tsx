import { useMemo, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Box, ChevronDown, FileBox, Layers3, LoaderCircle, Trash2 } from 'lucide-react';
import { Modal } from './panels';
import { ModelLogo } from './model-logo';
import { bytes, companionRole, localPath, type Model } from './types';
import './model-files.css';

interface Props {
  model: Model;
  models: Model[];
  revision: number;
  onClose: () => void;
  onRefresh: () => Promise<void>;
  report: (message:string, error?:boolean) => void;
}

export function ModelFiles({ model, models, revision, onClose, onRefresh, report }: Props) {
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [expanded,setExpanded] = useState<string>();
  // Storage attribution and ownership differ. A companion can count towards
  // this model's size while also being needed by a different model.
  const shared = useMemo(() => {
    const others = new Set<string>();
    for (const other of models) {
      if (other.id !== model.id) for (const f of other.companions) others.add(f.path);
    }
    return new Set(model.companions.filter(f => others.has(f.path)).map(f => f.path));
  }, [model,models]);
  const files = model.files.filter(f => !shared.has(f.path));
  const size = files.reduce((sum,f) => sum + f.size,0);
  const variants = model.variants.length;
  const count = files.length + (files.length === 1 ? ' file' : ' files');
  const scope = variants > 1 ? 'All '+variants+' variants.' : 'Local files only.';
  const publisher = model.creator || model.facts.organization;
  const removeLock = useRef(false);
  async function remove() {
    if (removeLock.current || busy || !files.length) return;
    removeLock.current = true;
    setBusy(true);
    setError('');
    try {
      const removed = await invoke<boolean>('delete_model', {
        group:model.id, paths:files.map(f => f.path), revision
      });
      if (removed) {
        onClose();
        report('Deleted ' + count + ' · ' + bytes(size));
      }
    } catch (err) {
      setError(String(err));
      report(String(err),true);
    } finally {
      await onRefresh();
      removeLock.current = false;
      setBusy(false);
    }
  }
  return <Modal title="Model files" className="model-files" keepTitleBar onClose={() => { if (!busy) onClose(); }}>
    <div className="mf-identity">
      <ModelLogo model={model}/>
      <div><h3>{model.title}</h3><p>{publisher && publisher+' · '}{count}{variants > 1 && ' · '+variants+' variants'}</p></div>
      <strong>{bytes(size)}</strong>
    </div>
    <div className="mf-scroll">
      {model.files.map(file => {
        const companion = model.companions.includes(file);
        const kept = shared.has(file.path);
        const open = expanded === file.path;
        const Icon = companion ? Layers3 : file.shard ? FileBox : Box;
        const label = companion ? companionRole(file) || 'Companion' : 'Model weights';
        const precision = !companion && file.facts.quantization;
        return <div className="mf-file" key={file.path}>
          <button disabled={busy} aria-expanded={open} onClick={()=>setExpanded(open ? undefined : file.path)}>
            <Icon size={19}/>
            <span><strong>{label}{precision && ' · '+precision}{file.shard && ' · Part '+file.shard[0]+' of '+file.shard[1]}</strong>
              <span>{file.filename}</span>{kept && <em>Shared · kept on disk</em>}</span>
            <b>{bytes(file.size)}</b><ChevronDown size={15}/>
          </button>
          {open && <p>{localPath(file.path)}{file.issue && <em>{file.issue}</em>}</p>}
        </div>;
      })}
    </div>
    {error && <p className="mf-error" role="alert">{error}</p>}
    <footer className="modal-footer">
      <p>{scope} {shared.size ? 'Shared files and archives stay intact.' : 'Archives stay intact.'}</p>
      <button disabled={busy || !files.length} onClick={remove}>
        {busy ? <LoaderCircle size={16} className="spin"/> : <Trash2 size={16}/>} Delete model
      </button>
    </footer>
  </Modal>;
}
