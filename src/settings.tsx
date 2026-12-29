import { invoke } from '@tauri-apps/api/core';
import { AppUpdates, type useAppUpdates } from './app-updates';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowDownToLine, ArrowUpFromLine, ChevronRight, FileJson, Folder, FolderPlus, KeyRound, RefreshCw, Search, WifiOff } from 'lucide-react';
import { bytes, localPath, type Catalog } from './types';
import './settings.css';

type SettingsProps = {
  onGuide: () => void;
  updates: ReturnType<typeof useAppUpdates>;
  catalog: Catalog;
  chooseFolders: () => Promise<boolean>;
  openFolder: (path: string) => void;
  refresh: () => Promise<void>;
  report: (message: string, error?: boolean) => void;
};

export function SettingsPage({updates, catalog, chooseFolders, openFolder, refresh, report, onGuide}: SettingsProps) {
  const [notices, setNotices] = useState<string>();
  const [pending, setPending] = useState('');
  const [removing, setRemoving] = useState<string>();
  const [hfToken, setHfToken] = useState('');
  useEffect(() => () => { setHfToken(''); }, []);
  const usage = useMemo(() => {
    const totals = new Map<string, {count:number; size:number}>();
    for (const file of catalog.files) {
      const entry = totals.get(file.root) ?? {count:0, size:0};
      entry.count++;
      entry.size += file.size;
      totals.set(file.root, entry);
    }
    return totals;
  }, [catalog.files]);

  const runLock = useRef(false);
  async function run(name: string, args: Record<string, unknown> = {}) {
    if (runLock.current || pending) return;
    runLock.current = true;
    if (name === 'set_hf_token') setHfToken('');
    setPending(name);
    try {
      if (name === 'choose_folders') return await chooseFolders();
      const result = await invoke(name, args);
      await refresh();
      if (name === 'remove_root') {
        setRemoving(undefined);
        report('Folder removed from the library. Files kept on disk.');
      }
      if (name === 'export_archive' && result) report('Library metadata exported.');
      if (name === 'import_archive' && typeof result === 'number') report('Imported metadata for ' + result + (result === 1 ? ' profile.' : ' profiles.'));
      if (name === 'set_hf_token') {
        report(result ? 'Hugging Face token saved.' : 'Hugging Face token cleared.');
      }
    } catch (error) { report(String(error), true); }
    finally { runLock.current = false; setPending(''); }
  }
  const scanning = catalog.scanning || pending === 'scan';
  return <div className="prefs">
    <div className="prefs-heading"><h1>Settings</h1><button onClick={onGuide}>Getting started <ChevronRight size={15}/></button></div>
    <section>
      <header><h2>Library folders</h2>
        <div className="pref-actions">
          {!!catalog.roots.length && <button disabled={!!pending || scanning} onClick={() => run('scan')}>
            <RefreshCw size={15} className={scanning ? 'spin' : ''}/>{scanning ? 'Scanning…' : 'Scan now'}</button>}
          <button className="pref-add" disabled={!!pending} onClick={() => run('choose_folders')}><FolderPlus size={16}/>Add folder</button>
        </div>
      </header>
      <div className="pref-group">
        {!catalog.roots.length && <div className="pref-row"><Folder/><div><strong>No library folders</strong><p>Add a folder to find models on this computer.</p></div></div>}
        {catalog.roots.map(({path, issue, skipped}) => {
          const {count, size} = usage.get(path) ?? {count:0, size:0};
          return <div className="pref-folder" key={path}>
            <div className="pref-row">
              <Folder/>
              <button className="pref-path" onClick={() => openFolder(path)} aria-label={'View models in ' + localPath(path)}>
                <strong>{localPath(path)}<ChevronRight size={15}/></strong>
                {issue ? <small>{issue}</small> : <span>{count} indexed {count === 1 ? 'file' : 'files'}{skipped ? ' · ' + skipped + ' skipped (linked or inaccessible)' : ''}</span>}
              </button>
              <b>{bytes(size)}</b>
              <button className="pref-remove" disabled={!!pending} aria-expanded={removing === path} aria-label={'Remove ' + localPath(path)}
                onClick={() => setRemoving(removing === path ? undefined : path)}>{removing === path ? 'Cancel' : 'Remove'}</button>
            </div>
            {removing === path && <div className="pref-confirm">
              <p>Stop tracking this folder? Files stay on disk. Downloads to this folder will pause.</p>
              <button disabled={!!pending} onClick={() => run('remove_root', {root:path})}>Remove folder</button>
            </div>}
          </div>;
        })}
      </div>
    </section>
    <section>
      <header><h2>Network &amp; privacy</h2></header>
      <div className="pref-group">
        <div className="pref-row">
          <WifiOff/>
          <div><strong>Work offline</strong><p id="offline-help">Pause downloads and online lookups. Saved model info stays available.</p></div>
          <button role="switch" aria-label="Work offline" aria-describedby="offline-help" aria-checked={catalog.offline}
            disabled={!!pending} onClick={() => run('offline_mode', {offline: !catalog.offline})}/>
        </div>
        <div className="pref-row">
          <Search/>
          <div><strong>Find model info automatically</strong><p id="lookup-help">Share filenames or parent folder names with Hugging Face to match models.{catalog.offline && catalog.autoLookup && ' Paused while offline.'}</p></div>
          <button role="switch" aria-label="Find model info automatically" aria-describedby="lookup-help" aria-checked={catalog.autoLookup}
            disabled={!!pending} onClick={() => run('set_auto_lookup', {enabled: !catalog.autoLookup})}/>
        </div>
        <div className="pref-row pref-token">
          <KeyRound/>
          <div>
            <strong>Hugging Face access token</strong>
            {catalog.hfTokenIssue && <p role="alert">{catalog.hfTokenIssue}</p>}
            <p id="hf-token-help">
              {catalog.hfTokenConfigured
                ? 'Saved in secure system storage for gated repositories.'
                : 'Optional for gated models. Saved in Windows Credential Manager, macOS Keychain or Linux Secret Service.'}
            </p>
          </div>
          <div className="pref-actions pref-token-controls">
            <input autoComplete="off" spellCheck={false} type="password" className="pref-input" aria-label="Hugging Face access token" aria-describedby="hf-token-help"
              placeholder={catalog.hfTokenConfigured ? 'Paste new token to replace…' : 'hf_…'}
              value={hfToken} disabled={!!pending} onChange={e => setHfToken(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter' && hfToken.trim()) void run('set_hf_token', {token: hfToken.trim()}); }}/>
            <button disabled={!!pending || !hfToken.trim()} onClick={() => run('set_hf_token', {token: hfToken.trim()})}>Save</button>
            {catalog.hfTokenIssue?.includes('Keychain') && <button disabled={!!pending} onClick={() => run('unlock_hf_token')}>Unlock</button>}
            {(catalog.hfTokenConfigured || catalog.hfTokenIssue) && <button className="pref-remove" disabled={!!pending} onClick={() => run('set_hf_token', {token: ''})}>Clear</button>}
          </div>
        </div>
      </div>
    </section>
    <AppUpdates updates={updates}/>
    <section>
      <header><h2>Backup &amp; restore</h2></header>
      <div className="pref-group">
        <div className="pref-row pref-backup">
          <FileJson/>
          <div><strong>Library metadata</strong><p>Save cached model information as JSON. Use Archives to back up the model files themselves.</p></div>
          <div className="pref-actions">
            <button disabled={!!pending} onClick={() => run('import_archive')}><ArrowDownToLine size={16}/>Import</button>
            <button disabled={!!pending} onClick={() => run('export_archive')}><ArrowUpFromLine size={16}/>Export</button>
          </div>
        </div>
      </div>
    </section>
    <details className="pref-notices" onToggle={event => {
      if (event.currentTarget.open && !notices) {
        void invoke<string>('license_notices').then(setNotices)
          .catch(() => report('Could not load the notices. See LICENSE and THIRD_PARTY_LICENSES.md in the source package.', true));
      }
    }}>
      <summary>Licenses and notices</summary>
      <pre tabIndex={0}>{notices}</pre>
    </details>
  </div>;
}

