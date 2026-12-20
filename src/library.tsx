import { useState, type ReactNode } from 'react';
import { Box, CalendarDays, Archive, FileBox, FolderOpen, CircleHelp, Cpu, Database, FolderPlus, Layers3, ScanSearch } from 'lucide-react';
import { ChoiceMenu } from './sort-menu';
import { ModelLogo } from './model-logo';
import { bytes, count, parameterLabel, term, text, type Model } from './types';

export function Empty({ title, description, action, art = false }: {
  title: string; description: string; action?: ReactNode; art?: boolean;
}) {
  return <div className={`empty-pane ${art ? 'empty-art' : ''}`}>
    {art ? <div className="empty-visual"><span className="empty-orbit-icon"><Layers3 size={28} strokeWidth={1.5}/></span></div>
      : <div className="empty-icon"><ScanSearch size={25} strokeWidth={1.55}/></div>}
    <div className="empty-copy"><h2>{title}</h2><p>{description}</p>{action}</div>
  </div>;
}

export function FactSummary({ model, full = false }: { model: Model; full?: boolean }) {
  const { facts, variants } = model;
  const complete = variants.find(variant => !variant.missing && variant.size > 0);
  const memory = complete ? `≈ ${bytes(complete.size)} for weights` : 'Unknown';
  const fields = [
    ['Input', text(facts.inputs)], ['Output', text(facts.outputs)],
    ['Context window', facts.context ? `${count(facts.context)} tokens` : 'Unknown'],
    ['License', text(facts.license)], ['Model type', text(facts.kind)],
    ['Memory estimate', memory]
  ];
  return <>
    {full && <dl className="fact-summary fact-top">
      <div><dt>Architecture</dt><dd>{text(facts.architecture)}</dd></div>
      <div><dt>Family</dt><dd>{text(facts.family)}</dd></div>
      <div><dt>Parameters</dt><dd title={facts.elements && !facts.parameters ? 'Approximation from tensor shapes' : undefined}>{parameterLabel(facts)}</dd></div>
      <div><dt>Quantization</dt><dd>{text(facts.quantization)}</dd></div>
    </dl>}
    {full && facts.parameterNote && <p className="subtle memory-note">{facts.parameterNote}</p>}
    <dl className="fact-summary">{fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    {full && complete && <p className="subtle memory-note">Weights-only estimate for {complete.quantization || complete.format}. Runtime and context overhead vary.</p>}
  </>;
}

export function ModelDescription({ model, compact = false }: { model: Model; compact?: boolean }) {
  const { facts } = model;
  return <div className={compact ? 'model-description compact-description' : 'model-description'}>
    <p>{facts.description || 'No model description is available.'}</p>
    {([['Intended use', facts.uses], ['Strengths', facts.strengths], ['Limitations', facts.limitations]] as const).map(([label, value]) =>
      <p key={label}><strong>{label}</strong><span>{value || 'Unknown'}</span></p>
    )}
  </div>;
}

export function CapabilityTags({ model, limit = 2 }: { model: Model; limit?: number }) {
  const tags = [...new Set([...(model.facts.capabilities || []), ...model.profile.tags].map(term))];
  return <div className="tags">{tags.length
    ? tags.slice(0, limit).map(tag => <span key={tag} className="tag" title={tag}>{tag}</span>)
    : <span className="tag unknown-tag">Unknown capability</span>}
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
  const canQuantize = model.files.some(file => file.format === 'GGUF');
  const precision = model.variants.length === 1 ? text(model.facts.quantization) :
    <ChoiceMenu label={`Variant for ${model.title}`} value={variant.id} onChange={setVariantId}
      options={model.variants.map(item => ({
        id: item.id, label: text(item.quantization), detail: item.format, size: bytes(item.size)
      }))}/>;
  const actions = <div className="inline-actions" role="group" aria-label={`Actions for ${model.title}`}>
    <button title="Open file location" aria-label="Open file location" onClick={() => onReveal(variant.files[0].path)}>
      <FolderOpen size={16}/><span>Path</span>
    </button>
    <button title="Compress without quality loss" aria-label="Archive" onClick={onArchive}><Archive size={15}/><span>Archive</span></button>
    {canQuantize && onQuantize && <button title="Create a lower-precision copy" aria-label="Quantize" onClick={onQuantize}><Cpu size={15}/><span>Quantize</span></button>}
    <button title="Manage model files" aria-label="Files" onClick={onFiles}><FileBox size={15}/><span>Files</span></button>
  </div>;
  return <article className={`${list ? 'model-row' : 'model-card'} inline-tile ${selected ? 'model-selected' : ''}`}>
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

export const dateLabel = (epoch: number) => new Date(epoch).toLocaleDateString(undefined, { dateStyle: 'medium' });
export const LabelDate = ({ value }: { value: number }) => <span className="inline-label"><CalendarDays size={14}/>{dateLabel(value)}</span>;
export const Issue = ({ children }: { children: ReactNode }) => <p className="notice"><CircleHelp size={15}/><span>{children}</span></p>;

