import { Archive, ArrowRight, ChevronDown, Compass, FolderPlus, FolderSearch, LoaderCircle, ShieldCheck, WifiOff } from 'lucide-react';
import { useEffect, useState } from 'react';
import { localPath, type Catalog } from './types';
import './library-start.css';

import { Prism } from './setup-guide';

type Props = {
  catalog: Catalog;
  busy: boolean;
  downloading: boolean;
  onAdd: () => void;
  go: (page: string) => void;
};

export function LibraryStart({catalog, busy, downloading, onAdd, go}: Props) {
  const roots = catalog.roots;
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
    <div className="start-hero">
      <Prism/>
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
