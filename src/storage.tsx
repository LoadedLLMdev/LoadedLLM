import { useMemo, useState } from 'react';
import { ArrowDownWideNarrow, ChevronDown, ChevronRight, Folder, FolderOpen, FolderPlus, HardDrive, Layers3 } from 'lucide-react';
import { ModelLogo } from './model-logo';
import { bytes, drive, formatVolumeLabel, localPath, revealLabel, type ArchiveOverview, type Catalog, type LocalFile, type Model } from './types';
import './storage.css';

type View = 'Models' | 'Folders' | 'Families';
interface Row {
  key: string;
  name: string;
  model?: Model;
  files: LocalFile[];
  size: number;
}

function breakdown(models: Model[], volume: string, view: View, drives: Catalog['drives']) {
  const rows = new Map<string, Row>();
  for (const model of models) {
    for (const file of model.storageFiles) {
      if (drive(file.path, drives) !== volume) continue;
      const key = view === 'Models' ? model.id : view === 'Folders'
        ? file.path.slice(0, Math.max(file.path.lastIndexOf("/"), file.path.lastIndexOf("\\")) + 1) : model.facts.family || '';
      let row = rows.get(key);
      if (!row) {
        const name = view === 'Models' ? model.title : view === 'Folders' ? localPath(key) : key || 'Unknown family';
        row = {key, name, model:view === 'Models' ? model : undefined, files:[], size:0};
        rows.set(key,row);
      }
      row.size += file.size;
      row.files.push(file);
    }
  }
  return [...rows.values()].sort((a,b) => b.size - a.size || a.name.localeCompare(b.name));
}

function FileList({files, onReveal}: {files:LocalFile[]; onReveal:(path:string)=>void}) {
  const [limit,setLimit] = useState(30);
  const sorted = useMemo(() => [...files].sort((a,b) => b.size - a.size),[files]);
  const reveal = revealLabel();
  return <div className="space-files">
    {sorted.slice(0,limit).map(file => <button key={file.path} onClick={() => onReveal(file.path)}
      aria-label={`${reveal} ${localPath(file.path)}`} title={reveal}>
      <FolderOpen size={17}/><span>{localPath(file.path)}</span><strong>{bytes(file.size)}</strong>
    </button>)}
    {files.length > limit && <button onClick={()=>setLimit(limit+30)}>Show more files</button>}
  </div>;
}

function share(size:number,total:number) {
  const pct = total ? 100*size/total : 0;
  return pct > 0 && pct < 1 ? '<1%' : Math.round(pct)+'%';
}

export function Storage({catalog,models,archive,volumes,volume,onDrive,onAdd,onArchives,onReveal}: {
  catalog:Catalog; models:Model[]; archive?:ArchiveOverview;
  volumes:string[]; volume:string; onDrive:(drive:string)=>void;
  onAdd:()=>void; onArchives:()=>void; onReveal:(path:string)=>void;
}) {
  const [view,setView] = useState<View>('Models');
  const [expanded,setExpanded] = useState<string>();
  const [limit,setLimit] = useState(50);
  const rows = useMemo(()=>breakdown(models,volume,view,catalog.drives),[models,volume,view,catalog.drives]);
  const indexed = rows.reduce((sum,r)=>sum+r.size,0);
  const archives = archive && drive(archive.storePath, catalog.drives) === volume ? archive.summary.totalPhysicalBytes : 0;
  const disk = catalog.drives?.[volume];
  const used = disk && disk.total > 0 && disk.free <= disk.total ? disk.total-disk.free : null;
  const other = used !== null && used >= indexed+archives ? used-indexed-archives : null;
  const stale = catalog.roots.some(r=>drive(r.path, catalog.drives)===volume && r.issue);
  const segments = [
    {label:'Model library',size:indexed,kind:'models'},
    ...(archives ? [{label:'Archives',size:archives,kind:'archives'}] : []),
    ...(disk && used !== null ? [
      {label:other === null ? 'Used' : 'Other used',size:other ?? used,kind:'other'},
      {label:'Free',size:disk.free,kind:'free'}
    ] : [])
  ];
  function reset(){setExpanded(undefined);setLimit(50);}
  return <div className="space-page">
    <header><h1>Storage</h1>
      {volumes.length > 1 && <div className="space-tabs" role="group" aria-label="Drive">
        {volumes.map(v=><button key={v} aria-pressed={volume===v} onClick={()=>{onDrive(v);reset();}}>{v}</button>)}
      </div>}
    </header>
    {!volume ? <div className="space-empty"><HardDrive size={30}/>Add a library folder to see disk usage.
      <button onClick={onAdd}><FolderPlus size={16}/>Add folder</button></div> : <>
      <section className="space-summary">
        <header><h2><HardDrive size={21}/>{formatVolumeLabel(volume)}</h2>
          <span>{disk && used !== null ? bytes(used)+' used of '+bytes(disk.total) : 'Drive capacity unavailable'}</span>
        </header>
        {disk && other !== null && <div className="space-meter" aria-hidden="true">{segments.map(s=>
          <i key={s.kind} className={s.kind} style={{width:100*s.size/disk.total+'%'}}/>)}</div>}
        <div className="space-numbers">{segments.map(s=><div key={s.kind}>
          <span><i className={s.kind}/>{s.label}</span>
          {s.kind==='archives' ? <button onClick={onArchives} aria-label={'View archives, '+bytes(s.size)}>{bytes(s.size)}<ChevronRight size={18}/></button> : <strong>{bytes(s.size)}</strong>}
        </div>)}</div>
        {stale && <p>Some folders are unavailable. Their sizes reflect the last scan.</p>}
        {used !== null && other === null && <p>Indexed file sizes exceed reported disk usage. The totals are shown separately.</p>}
      </section>
      <header className="space-heading">
        <h2>Library breakdown</h2>
        <div className="space-tabs" role="group" aria-label="Group storage by">
          {(['Models','Folders','Families'] as const).map(mode=><button key={mode} aria-pressed={view===mode} onClick={()=>{setView(mode);reset();}}>{mode}</button>)}
        </div>
      </header>
      {!rows.length ? <p className="space-empty">No indexed model files on this drive.</p> : <>
        <div className="space-caption"><span><ArrowDownWideNarrow size={15}/>Largest first</span><span>Share of library on {volume}</span></div>
        {rows.slice(0,limit).map(row=>{
          const open = expanded === row.key;
          const info = row.model && [...new Set(row.files.filter(f=>f.group===row.key).map(f=>f.facts.quantization || f.format))];
          return <section className="space-entry" key={row.key}>
            <button className="space-item" aria-expanded={open} onClick={()=>setExpanded(open ? undefined : row.key)}>
              {row.model ? <ModelLogo model={row.model}/> : view==='Folders' ? <Folder/> : <Layers3/>}
              <span className="space-name"><strong>{row.name}</strong>
                <span>{info?.length ? (info.length===1 ? info[0] : info.length+' variants')+' · ' : ''}{row.files.length} {row.files.length===1?'file':'files'}</span>
              </span>
              <span className="space-bar"><i style={{width:(indexed ? 100*row.size/indexed : 0)+'%'}}/></span>
              <span className="space-size"><strong>{bytes(row.size)}</strong><span>{share(row.size,indexed)}</span></span>
              <ChevronDown size={17}/>
            </button>
            {open && <FileList files={row.files} onReveal={onReveal}/>}
          </section>;
        })}
        {rows.length>limit && <button className="space-more" onClick={()=>setLimit(limit+50)}>Show more</button>}
        <p className="space-note">Shared files count once.{other !== null && ' Other used space is estimated from the drive total.'}</p>
      </>}
    </>}
  </div>;
}

