import { Channel, invoke, isTauri } from '@tauri-apps/api/core';
import { getVersion } from '@tauri-apps/api/app';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowDownToLine, RefreshCw } from 'lucide-react';

const day = 24 * 60 * 60 * 1000;

export function useAppUpdates(online: boolean, occupied: boolean, settingsOpen: boolean, report: (s: string, error: boolean) => void) {
  const [automatic, setAutomatic] = useState(() => localStorage.getItem('autoUpdates') !== 'off');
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
    if (desktop) void getVersion().then(setVersion).catch(() => {});
  }, [desktop]);

  const check = useCallback(async (background: boolean) => {
    if (running.current || !online || !desktop) return;
    running.current = true;
    if (!background) setPhase('checking');
    try {
      const next = await invoke<string | null>('check_update');
      const now = Date.now();
      setLaterUntil(until => until <= now ? 0 : until);
      setAvailable(next || '');
      setPhase(next ? 'idle' : 'current');
      setPrompt(Boolean(background && next));
    } catch (e) {
      if (!background) {
        setError(String(e));
        setPhase('error');
      }
    } finally {
      running.current = false;
    }
  }, [online, desktop]);

  useEffect(() => {
    if (!automatic || !online || !desktop) return;
    let timer: number;
    function schedule() {
      window.clearTimeout(timer);
      const now = Date.now();
      if (now >= nextCheck.current) {
        nextCheck.current = now + day;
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
  }, [automatic, online, desktop, check]);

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
      await invoke('install_update', {version: available, progress: channel});
    } catch (e) {
      setAvailable('');
      setError(String(e));
      setPhase('error');
      report(String(e), true);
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
    installing ? progress === 100 ? 'Verifying and installing…' : 'Downloading update… ' + progress + '%' :
    available ? 'Version ' + available + ' is available. ' + (occupied ? 'Finish active jobs before restarting.' : 'LoadedLLM will restart.') :
    phase === 'current' ? 'You’re up to date.' : 'Check GitHub for a newer version of the app.';
  return {automatic, version, available, phase, installing, progress, show, status, later, install, toggle,
    action: available ? install : () => check(false),
    disabled: !desktop || !online || installing || phase === 'checking' || (!!available && !(ready && candidate))};
}

type Updates = ReturnType<typeof useAppUpdates>;

export function UpdateNotice({updates: u}: {updates: Updates}) {
  if (!u.show && !u.installing) return null;
  return <aside className="update-notice" aria-label="App update">
    <ArrowDownToLine size={21}/>
    <div>
      <strong role="status">{u.installing ? u.status : 'LoadedLLM ' + u.available + ' is available'}</strong>
      {u.installing ? <progress value={u.progress} max={100}/> : <>
        <p>Would you like to update now?</p>
        <div className="update-actions">
          <button onClick={u.install}>Update &amp; Restart</button>
          <button onClick={u.later}>Later</button>
        </div>
      </>}
    </div>
  </aside>;
}

export function AppUpdates({updates: u}: {updates: Updates}) {
  return <section>
    <header><h2>App updates</h2></header>
    <div className="pref-group">
      <div className="pref-row pref-backup">
        <RefreshCw className={u.phase === 'checking' || u.installing ? 'spin' : ''}/>
        <div><strong>LoadedLLM {u.version}</strong><p role="status">{u.status}</p></div>
        <div className="pref-actions"><button className={u.available ? 'pref-add' : ''} disabled={u.disabled} onClick={u.action}>
          {u.installing ? 'Updating…' : u.available ? 'Update & Restart' : u.phase === 'checking' ? 'Checking…' : 'Check for updates'}
        </button></div>
      </div>
      <div className="pref-row">
        <ArrowDownToLine/>
        <div><strong>Automatically check for updates</strong><p id="updates-help">Check GitHub on launch and every 24 hours while online. You choose when to install.</p></div>
        <button role="switch" aria-label="Automatically check for updates" aria-describedby="updates-help" aria-checked={u.automatic} onClick={u.toggle}/>
      </div>
    </div>
  </section>;
}
