import { Channel, invoke, isTauri } from '@tauri-apps/api/core';
import { getVersion } from '@tauri-apps/api/app';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowDownToLine, FlaskConical, RefreshCw } from 'lucide-react';

const day = 24 * 60 * 60 * 1000;
const betaDownload = navigator.userAgent.includes('Macintosh')
  ? 'The private download uses your GitHub beta token. macOS may ask for Keychain access.'
  : 'The private download uses your saved GitHub beta token.';

export function useAppUpdates(online: boolean, occupied: boolean, settingsOpen: boolean, report: (s: string, error: boolean) => void) {
  const [automatic, setAutomatic] = useState(() => localStorage.getItem('autoUpdates') !== 'off');
  const [supported, setSupported] = useState<boolean | null>(null);
  const [beta, setBeta] = useState(false);
  const [version, setVersion] = useState('');
  const [available, setAvailable] = useState('');
  const [phase, setPhase] = useState<'idle'|'checking'|'current'|'installing'|'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');
  const [prompt, setPrompt] = useState(false);
  const [laterUntil, setLaterUntil] = useState(() => Number(localStorage.getItem('laterUntil')) || 0);
  const [ready, setReady] = useState(false);
  const running = useRef(false);
  const nextCheck = useRef(0);
  const desktop = isTauri();

  useEffect(() => {
    if (!desktop) return;
    void invoke<boolean>('beta_supported').then(enabled => {
      setBeta(enabled && localStorage.getItem('updateChannel') === 'beta');
      setSupported(enabled);
    }).catch(() => setSupported(false));
    void getVersion().then(setVersion).catch(() => {});
  }, [desktop]);

  const check = useCallback(async (background: boolean) => {
    if (running.current || !online || !desktop) return;
    running.current = true;
    if (!background) setPhase('checking');
    try {
      const next = await invoke<string | null>('check_update', {beta});
      const now = Date.now();
      setLaterUntil(until => until <= now ? 0 : until);
      setAvailable(next || '');
      setPhase(next ? 'idle' : 'current');
      setPrompt(Boolean(background && next));
    } catch (e) {
      if (!background) {
        setAvailable('');
        setPrompt(false);
        setError(String(e));
        setPhase('error');
      }
    } finally {
      running.current = false;
    }
  }, [online, desktop, beta]);

  useEffect(() => {
    if (!automatic || !online || !desktop || supported === null) return;
    let timer: number;
    function schedule() {
      window.clearTimeout(timer);
      const now = Date.now();
      if (now >= nextCheck.current) {
        nextCheck.current = now + (beta ? 15 * 60_000 : day);
        void check(true);
      }
      timer = window.setTimeout(schedule, nextCheck.current - now);
    }
    schedule();
    window.addEventListener('focus', schedule);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('focus', schedule);
    };
  }, [automatic, online, desktop, check, supported, beta]);

  useEffect(() => {
    if (!laterUntil) return;
    const timer = window.setTimeout(() => setLaterUntil(0), Math.min(day, Math.max(0, laterUntil - Date.now())));
    return () => window.clearTimeout(timer);
  }, [laterUntil]);
  const deferred = laterUntil > Date.now() && available === localStorage.getItem('laterVersion');
  const candidate = !!available && online && !occupied && phase === 'idle' &&
    (settingsOpen || (automatic && prompt && !deferred));
  useEffect(() => {
    if (!candidate) { setReady(false); return; }
    let stopped = false;
    let timer: number;
    async function refresh() {
      const idle = await invoke<boolean>('update_ready').catch(() => false);
      if (stopped) return;
      setReady(idle);
      timer = window.setTimeout(refresh, 3000);
    }
    void refresh();
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [candidate]);

  function later() {
    const until = Date.now() + day;
    localStorage.setItem('laterVersion', available);
    localStorage.setItem('laterUntil', String(until));
    setLaterUntil(until);
  }

  async function install() {
    if (!candidate || !ready || running.current) return;
    running.current = true;
    setPhase('installing');
    setProgress(0);
    setPrompt(false);
    try {
      const channel = new Channel<number>();
      channel.onmessage = setProgress;
      await invoke('install_update', {version: available, progress: channel, beta});
    } catch (e) {
      setAvailable('');
      setError(String(e));
      setPhase('error');
      report(String(e), true);
    } finally {
      running.current = false;
    }
  }

  async function connect(token: string) {
    // Wait briefly if a background check is in flight so "Leave beta" / "Join beta" never silently drops
    while (running.current) {
      await new Promise(resolve => window.setTimeout(resolve, 100));
    }
    running.current = true;
    setPhase('checking');
    setPrompt(false);
    setAvailable('');
    try {
      await invoke('set_beta_access', {token});
      localStorage.setItem('updateChannel', token ? 'beta' : 'stable');
      setBeta(Boolean(token));
      setPhase('idle');
      nextCheck.current = 0;
      report(token ? 'Private beta connected.' : 'Stable updates enabled. Beta access removed.', false);
    } catch (e) {
      setError(String(e));
      setPhase('error');
    } finally {
      running.current = false;
    }
  }

  function toggle() {
    localStorage.setItem('autoUpdates', automatic ? 'off' : 'on');
    setAutomatic(!automatic);
    setPrompt(false);
  }
  const installing = phase === 'installing';
  const show = !settingsOpen && candidate && ready;
  const status = !desktop ? 'Updates are available in the desktop app.' :
    !online ? 'Turn off Work offline to check for updates.' :
    phase === 'error' ? error :
    phase === 'checking' ? 'Checking GitHub…' :
    installing ? progress === 102 ? 'Checking the new build and replacing the app…' :
    progress === 101 ? 'Building on this computer. Keep LoadedLLM open. This can take several minutes.' :
    progress === 100 ? 'Verifying and installing…' : 'Downloading update… ' + progress + '%' :
    available ? 'Version ' + available + ' is available. ' + (beta ? betaDownload + ' ' : 'Builds locally using Node.js, Rust and native build tools. ') + (occupied ? 'Finish active jobs before restarting.' : 'LoadedLLM will restart.') :
    phase === 'current' ? 'You’re up to date.' : 'Check GitHub for a newer version of the app.';
  return {automatic, beta, supported, connect, online, version, available, phase, installing, progress, show, status, later, install, toggle,
    action: available ? install : () => check(false),
    disabled: !desktop || supported === null || !online || installing || phase === 'checking' || (!!available && !(ready && candidate))};
}

type Updates = ReturnType<typeof useAppUpdates>;

export function UpdateNotice({updates: u}: {updates: Updates}) {
  if (!u.show && !u.installing) return null;
  return <aside className="update-notice" aria-label="App update">
    <ArrowDownToLine size={21}/>
    <div>
      <strong role="status">{u.installing ? u.status : 'LoadedLLM ' + u.available + ' is available'}</strong>
      {u.installing ? <progress value={u.progress >= 100 ? undefined : u.progress} max={100}/> : <>
        <p>{u.beta ? betaDownload : 'Build the signed source on this computer? Requires Node.js, Rust and native build tools. This can take several minutes.'}</p>
        <div className="update-actions">
          <button onClick={u.install}>{u.beta ? 'Update & Restart' : 'Build & Restart'}</button>
          <button onClick={u.later}>Later</button>
        </div>
      </>}
    </div>
  </aside>;
}

export function AppUpdates({updates: u}: {updates: Updates}) {
  const [token, setToken] = useState('');
  const busy = u.installing || u.phase === 'checking';
  return <section>
    <header><h2>App updates</h2></header>
    <div className="pref-group">
      {u.supported && <div className="pref-row pref-token">
        <FlaskConical/>
        <div>
          <strong>{u.beta ? 'Private beta' : 'Stable updates'}</strong>
          <p>{u.beta ? 'Checks use public build information. Downloads require private GitHub access.' :
            'Join the private beta with a fine-grained GitHub token. Grant Contents read access only to LoadedLLM-beta.'}</p>
        </div>
        <div className="pref-actions pref-token-controls">
          <input type="password" autoComplete="off" spellCheck={false} className="pref-input"
            aria-label="Private beta read token" placeholder={u.beta ? 'Replace token…' : 'github_pat_…'}
            value={token} disabled={busy || !u.online} onChange={e => setToken(e.target.value)}/>
          <button className="pref-add" disabled={busy || !u.online || !token.trim()}
            onClick={() => {void u.connect(token.trim()); setToken('');}}>{u.beta ? 'Replace' : 'Join beta'}</button>
          {u.beta && <button disabled={busy} onClick={() => {void u.connect(''); setToken('');}}>Leave beta</button>}
        </div>
      </div>}
      <div className="pref-row pref-backup">
        <RefreshCw className={u.phase === 'checking' || u.installing ? 'spin' : ''}/>
        <div><strong>LoadedLLM {u.version}</strong><p role="status">{u.status}</p></div>
        <div className="pref-actions"><button className={u.available ? 'pref-add' : ''} disabled={u.disabled} onClick={u.action}>
          {u.installing ? 'Updating…' : u.available ? (u.beta ? 'Update & Restart' : 'Build & Restart') : u.phase === 'checking' ? 'Checking…' : 'Check for updates'}
        </button></div>
      </div>
      <div className="pref-row">
        <ArrowDownToLine/>
        <div><strong>Automatically check for updates</strong><p id="updates-help">Check GitHub on launch and every {u.beta ? '15 minutes' : '24 hours'} while online. You choose when to install.</p></div>
        <button role="switch" aria-label="Automatically check for updates" aria-describedby="updates-help" aria-checked={u.automatic} onClick={u.toggle}/>
      </div>
    </div>
  </section>;
}
