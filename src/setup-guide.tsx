import { ArrowLeft, ArrowRight, Compass, FolderPlus, Layers3 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import prism from './assets/prism.png';
import { localPath, type Catalog } from './types';
import './setup-guide.css';

export function Prism() {
  return <div className="guide-prism" aria-hidden="true">
    <img src={prism} alt="" draggable={false}/>
    <svg viewBox="0 0 1536 1024" fill="none">
      <defs>
        <linearGradient id="edge-light" x1="0" x2="0" y1="0" y2="1">
          <stop stopColor="#fff" stopOpacity="0"/>
          <stop offset=".5" stopColor="#fff3ed"/>
          <stop offset="1" stopColor="#ffbbaa" stopOpacity="0"/>
        </linearGradient>
        <clipPath id="glass"><path d="M362 802 768 117 767 170 430 768Z"/></clipPath>
        <radialGradient id="flare">
          <stop stopColor="#fff"/>
          <stop offset=".17" stopColor="#ff957e" stopOpacity=".9"/>
          <stop offset="1" stopColor="#ff1717" stopOpacity="0"/>
        </radialGradient>
      </defs>
      <g clipPath="url(#glass)">
        <path className="prism-sheen" fill="url(#edge-light)" d="M300 0 810 100V310L300 210Z"/>
      </g>
      <path className="prism-rim" d="M360 802 769 116 1168 802Z" stroke="#ffe6df" strokeWidth="4" pathLength="100"/>
      <g className="prism-beam" fill="url(#flare)">
        <circle r="100" opacity=".58"/><ellipse rx="170" ry="8"/><circle r="15"/>
      </g>
      <ellipse className="prism-reflection" cx="963" cy="826" rx="310" ry="34" fill="url(#flare)"/>
    </svg>
  </div>;
}

type Props = {
  catalog: Catalog;
  busy: boolean;
  onAdd: () => Promise<boolean>;
  onFinish: (page: string) => void;
};

export function SetupGuide({catalog, busy, onAdd, onFinish}: Props) {
  const [step, setStep] = useState(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const roots = catalog.roots.filter(r => !r.issue);
  const hasFolder = roots.length > 0;
  const destination = roots.length === 1 ? localPath(roots[0].path) : roots.length + ' folders in your library';
  const titles = [hasFolder ? 'Your model folders' : 'Choose a model folder', 'Find your next model', 'Make a smaller copy'];
  const discoverFirst = !catalog.offline && !catalog.files.length;
  useEffect(() => { heading.current?.focus({preventScroll:true}); }, [step]);

  async function choose() {
    if (await onAdd()) setStep(1);
  }
  return <main className="setup-guide" onKeyDown={e=>{
    if (e.key === 'Escape' && !busy) onFinish('library');
  }}>
    <header>
      {step > 0 && <button onClick={()=>setStep(step - 1)}><ArrowLeft size={16}/>Back</button>}
      <div className="guide-meter" role="progressbar" aria-label="Getting started" aria-valuemin={1} aria-valuemax={3} aria-valuenow={step+1}>
        {titles.map((_,i)=><i key={i} className={i <= step ? 'lit' : ''}/>)}
      </div>
      {step !== 2 && <button className="guide-skip" disabled={busy} onClick={()=>onFinish('library')}>Skip guide</button>}
    </header>
    <section>
      <Prism/>
      <div key={step} className="guide-copy">
        <h1 ref={heading} tabIndex={-1}>{titles[step]}</h1>
        {step === 0 && <>
          <p>{hasFolder ? 'We’ll watch for new models here and leave your files in place.' :
            'Where should downloads go? We’ll also find models in this folder and its subfolders without moving them.'}</p>
          {hasFolder && <span className="guide-path" title={destination}>{destination}</span>}
          <div className="guide-buttons">
            {hasFolder && <button disabled={busy} onClick={choose}><FolderPlus size={17}/>Add another folder</button>}
            <button className="guide-primary" disabled={busy} onClick={hasFolder ? ()=>setStep(1) : choose}>
              {hasFolder ? <>Continue <ArrowRight size={17}/></> : <><FolderPlus size={17}/>{busy ? 'Choosing…' : 'Choose folder'}</>}
            </button>
          </div>
        </>}
        {step === 1 && <>
          <p>Open <b>Discover</b> to search Hugging Face or paste a model link. Choose <b>BF16 GGUF</b> to make your own quants or <b>Q4</b> for a smaller download.</p>
          <div className="guide-buttons">
            <button className="guide-primary" onClick={()=>setStep(2)}>Next <ArrowRight size={17}/></button>
          </div>
        </>}
        {step === 2 && <>
          <p>Hover over a full-weight GGUF in <b>Library</b>, choose <b>Quantize</b>, then pick a preset. Q4 uses less memory and may reduce quality. Your original stays intact.</p>
          <div className="guide-buttons">
            <button className={discoverFirst ? '' : 'guide-primary'} onClick={()=>onFinish('library')}><Layers3 size={17}/>Open library</button>
            {!catalog.offline && <button className={discoverFirst ? 'guide-primary' : ''} onClick={()=>onFinish('discover')}><Compass size={17}/>Discover models</button>}
          </div>
        </>}
      </div>
    </section>
  </main>;
}
