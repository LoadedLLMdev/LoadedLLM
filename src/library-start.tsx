import { Archive, ArrowLeft, ArrowRight, ChevronDown, Compass, FolderPlus, FolderSearch, LoaderCircle, ShieldCheck, WifiOff } from 'lucide-react';
import { useEffect, useState } from 'react';
import { localPath, type Catalog } from './types';
import './library-start.css';

function LibraryStack({ scanning }: { scanning: boolean }) {
  return <svg className={scanning ? 'library-stack scanning' : 'library-stack'} viewBox="0 0 420 340" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="plate" x2=".65" y2="1">
        <stop stopColor="#494349"/><stop offset=".42" stopColor="#262427"/><stop offset="1" stopColor="#101013"/>
      </linearGradient>
      <linearGradient id="lip">
        <stop stopColor="#302e31"/><stop offset=".46" stopColor="#18171a"/><stop offset=".53" stopColor="#09090b"/><stop offset="1" stopColor="#211e20"/>
      </linearGradient>
      <linearGradient id="rim">
        <stop stopColor="#81232a"/><stop offset=".3" stopColor="#ff423e"/><stop offset=".49" stopColor="#ffb8a6"/><stop offset=".7" stopColor="#ff3737"/><stop offset="1" stopColor="#8d101a"/>
      </linearGradient>
      <pattern id="mesh" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="matrix(1 .5 -1 .5 0 0)">
        <circle cx="5" cy="5" r=".9" fill="#fff" opacity=".18"/>
      </pattern>
      <path id="lid" d="M89 103 195 50Q210 43 225 50L331 103Q349 112 331 121L225 174Q210 181 195 174L89 121Q71 112 89 103Z"/>
      <path id="light" d="M83 133 195 189Q210 196 225 189L337 133"/>
    </defs>
    <g stroke="#f67373" strokeWidth=".6" opacity=".2">
      {[-90,-60,-30,0,30,60,90].map(n=><path key={n} d={`M0 ${130+n}l420 210M420 ${130+n} 0 ${340+n}`}/>)}
    </g>
    {[2,1,0].map(n => <g transform={`translate(0 ${n*42})`} key={n}>
      <g className="floating-plate" style={{animationDelay: `${n*.24}s`}}>
        <use href="#light" stroke="#ff1122" strokeWidth="13" style={{filter:'blur(9px)'}}/>
        <use href="#light" stroke="url(#rim)" strokeWidth="3"/>
        <path d="M80 112V126Q80 132 89 136L195 189Q210 196 225 189L331 136Q340 132 340 126V112Z" fill="url(#lip)" stroke="#494348"/>
        <use href="#lid" fill="url(#plate)" stroke="#726b70" strokeWidth="1.25"/>
        <use href="#lid" fill="url(#mesh)"/>
        <path d="m106 137 24 12m4 2 7 3.5" stroke="#ff7572" strokeLinecap="round" strokeWidth="2"/>
        {!n && <g transform="matrix(1 .5 -1 .5 210 110)">
          <path d="M0 -44 42 31H-42Z" fill="#101013" stroke="#515156" strokeWidth="3" strokeLinejoin="round"/>
          <path d="M0 -44 42 31H-42" stroke="url(#rim)" strokeWidth="4" strokeLinejoin="round"/>
        </g>}
      </g>
    </g>)}
  </svg>;
}

type Props = {
  guide: boolean;
  catalog: Catalog;
  busy: boolean;
  downloading: boolean;
  onAdd: () => void;
  go: (page: string) => void;
};

export function LibraryStart({guide, catalog, busy, downloading, onAdd, go}: Props) {
  const roots = guide ? [] : catalog.roots;
  const first = !roots.length;
  const [checked, setChecked] = useState('');
  const paths = JSON.stringify(roots.map(r=>r.path));
  // Ignore periodic background rescans after the initial scan has settled.
  useEffect(() => {
    if (!first && !catalog.scanning) setChecked(paths);
  }, [first, catalog.scanning, paths]);
  const scanning = !first && catalog.scanning && checked !== paths;
  const issue = roots.find(r => r.issue);
  const heading = first ? 'Build your library' : scanning ? 'Finding your models' : issue ? 'Check your folders'
    : downloading ? 'Download in progress' : 'Ready for models';
  const dir = roots.length === 1 ? localPath(roots[0].path) : roots.length + ' folders';
  return <section className="library-start">
    {guide && <button className="guide-back" onClick={()=>go('library')}><ArrowLeft size={15}/> Back to Library</button>}
    <div className="start-hero">
      <LibraryStack scanning={scanning}/>
      <div className="start-copy">
        <div role="status">
          <h1>{heading}</h1>
          <p>{first ? 'Choose a folder with local AI models. LoadedLLM finds files in subfolders and keeps everything where it is.'
            : scanning ? 'Scanning for GGUF, SafeTensors and ONNX files. You can keep using the app.'
            : issue ? issue.issue : downloading ? 'Your model will appear here automatically when the files are ready.'
            : 'No supported models found yet. Save models here or choose another folder. We’ll pick up new files automatically.'}</p>
          {!first && <button className="start-path" onClick={()=>go('settings')} title={issue ? localPath(issue.path) : dir}>
            <span>{issue ? localPath(issue.path) : dir}</span><ArrowRight size={15}/></button>}
        </div>
        <div className="start-actions">
          {scanning ? <span><LoaderCircle className="spin" size={16}/>Scanning…</span>
            : downloading && !first && !issue ? <button onClick={()=>go('downloads')}><ArrowRight size={16}/>View downloads</button>
            : <button disabled={busy} onClick={onAdd}><FolderPlus size={17}/>{busy ? 'Choosing…' : first ? 'Add folder' : 'Add another folder'}</button>}
          {catalog.offline ? <button onClick={()=>go('settings')}><WifiOff size={16}/>Offline settings</button>
            : <button onClick={()=>go('discover')}><Compass size={17}/>Browse Hugging Face</button>}
        </div>
        {first && <small>GGUF <i/> SafeTensors <i/> ONNX</small>}
      </div>
    </div>
    <div className="start-help">
      <details name="guide"><summary><FolderSearch/>Which folder should I choose?<ChevronDown/></summary>
        <p>Select the folder where you save model weights, including folders on external drives. You can select several folders at once. If you’re starting fresh, browse Hugging Face and choose a save folder before downloading.</p></details>
      <details name="guide"><summary><ShieldCheck/>What happens to my files?<ChevronDown/></summary>
        <p>Scanning reads model information locally. It leaves your files untouched. Remove a folder in Settings to stop tracking it.
          {catalog.autoLookup ? ' Online lookup is on and can send model or folder names to Hugging Face.' : ' Automatic model lookup is off.'}</p>
        <button onClick={()=>go('settings')}>Manage folders and privacy <ArrowRight size={14}/></button></details>
      <details name="guide"><summary><Archive/>How can I free up space?<ChevronDown/></summary>
        <p>Archive a model to compress it without changing its weights. Verify the archive before deleting originals to reclaim space. Quantization creates a smaller model that can lose quality.</p>
        <button onClick={()=>go('archives')}>Open Archives <ArrowRight size={14}/></button></details>
    </div>
  </section>;
}
