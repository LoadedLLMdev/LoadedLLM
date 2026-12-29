import { useState, type ReactNode } from 'react';
import { Box, Archive, FileBox, FolderOpen, CircleHelp, Cpu, FolderPlus, Layers3, ScanSearch } from 'lucide-react';
import { ChoiceMenu } from './sort-menu';
import { ModelLogo } from './model-logo';
import { bytes, parameterLabel, term, text, type Model } from './types';

export function Empty({ title, description, action, art = false }: {
  title: string; description: string; action?: ReactNode; art?: boolean;
}) {
  return <div className={`empty-pane ${art ? 'empty-art' : ''}`}>
    {art ? <div className="empty-visual"><span className="empty-orbit-icon"><Layers3 size={28} strokeWidth={1.5}/></span></div>
      : <div className="empty-icon"><ScanSearch size={25} strokeWidth={1.55}/></div>}
    <div className="empty-copy"><h2>{title}</h2><p>{description}</p>{action}</div>
  </div>;
}

export function CapabilityTags({ model, limit = 2 }: { model: Model; limit?: number }) {
  const tags = [...new Set([...(model.facts.capabilities || []), ...model.profile.tags].map(term))];
  return <div className="tags">{tags.length
    ? tags.slice(0, limit).map(tag => <span key={tag} className="tag" title={tag}>{tag}</span>)
    : <span aria-label="Unknown capability">—</span>}
    {tags.length > limit && <span className="tag more-tag">+{tags.length - limit}</span>}
  </div>;
}

export function ModelTile({ model, list, selected, onFiles, onArchive, onQuantize, onReveal }: {
  model: Model; list: boolean; selected: boolean; onFiles: () => void; onArchive: () => void; onQuantize?: () => void; onReveal: (path: string) => void;
}) {
  const [variantId, setVariantId] = useState('');
  const variant = model.variants.find(item => item.id === variantId) || model.variants[0];
  const displaySize = bytes(model.variants.length > 1 ? variant.size : model.size);
  const localQuant = model.profile.facts.organization === 'Personal' || /^Quantized locally/i.test(model.profile.notes || '');
  const org = model.creator || model.facts.organization || 'Unknown publisher';
  const credit = localQuant ? <>
    {org !== 'Personal' && org !== 'Unknown publisher' && <span className="quant-publisher">{org}</span>}
    <span className="quant-credit">Quantized by you</span>
  </> : org;
  const canQuantize = model.variants.some(v => v.format === 'GGUF');
  const precision = model.variants.length === 1 ? text(model.facts.quantization) :
    <span onClick={e => e.stopPropagation()} onKeyDown={e => e.stopPropagation()}>
      <ChoiceMenu label={`Variant for ${model.title}`} value={variant.id} onChange={setVariantId}
        options={model.variants.map(item => ({
          id: item.id, label: text(item.quantization), detail: item.format, size: bytes(item.size)
        }))}/>
    </span>;
  const actions = <div className="inline-actions" role="group" aria-label={`Actions for ${model.title}`} onClick={e => e.stopPropagation()}>
    <button type="button" title="Open file location" aria-label="Open file location" onClick={() => onReveal(variant.files[0].path)}>
      <FolderOpen size={16}/><span>Path</span>
    </button>
    <button type="button" title="Compress without quality loss" aria-label="Archive" onClick={onArchive}><Archive size={15}/><span>Archive</span></button>
    {canQuantize && onQuantize && <button type="button" title="Create a lower-precision copy" aria-label="Quantize" onClick={onQuantize}><Cpu size={15}/><span>Quantize</span></button>}
    <button type="button" title="Manage model files" aria-label="Files" onClick={onFiles}><FileBox size={15}/><span>Files</span></button>
  </div>;
  return <article
    className={`${list ? 'model-row' : 'model-card'} inline-tile clickable-tile ${selected ? 'model-selected' : ''}`}
    tabIndex={0}
    role="button"
    aria-label={`Open ${model.title} files`}
    onClick={onFiles}
    onKeyDown={e => {
      if (e.target !== e.currentTarget) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        onFiles();
      }
    }}
  >
    {list ? <>
      <div className="row-title"><span className="row-art"><ModelLogo model={model}/></span>
        <div><strong>{model.title}</strong><span className={localQuant ? 'quant-byline' : undefined}>{credit} · {variant.format}</span></div>
      </div>
      <div className="row-field">{parameterLabel(model.facts)}</div>
      <div className="row-field">{precision}</div>
      <div className="row-field">{displaySize}</div>
      <div className="row-field family-cell">{text(model.facts.family)}</div>
      <CapabilityTags model={model} limit={1}/>
      {actions}
    </> : <>
      <div className="card-banner">
        <ModelLogo model={model}/>
      </div>
      <div className="card-body">
        <h3>{model.title}</h3>
        <span className={localQuant ? 'card-org quant-byline' : 'card-org'}>{credit}</span>
        {actions}
      </div>
      <div className="card-footer"><div className="card-stats">
        <span><Box size={20} strokeWidth={1.65}/>{parameterLabel(model.facts)}</span>
        <span>{precision}</span><strong>{displaySize}</strong>
      </div></div>
    </>}
  </article>;
}


export function FolderAction({ onClick }: { onClick: () => void }) {
  return <button className="button primary" onClick={onClick}><FolderPlus size={16}/> Add library folder</button>;
}

export const Issue = ({ children }: { children: ReactNode }) => <p className="notice"><CircleHelp size={15}/><span>{children}</span></p>;

