import { invoke } from '@tauri-apps/api/core';
import { ArrowDownToLine, Compass, Heart, LoaderCircle, Lock, Search, WifiOff, X } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { Issue } from './library';
import { ModelLogo } from './model-logo';
import { count } from './types';
import './discover.css';

export interface HubSearchItem {
  id: string;
  owner: string;
  name: string;
  downloads: number;
  likes: number;
  gated: boolean;
  gguf: boolean;
  pipeline?: string | null;
  tags: string[];
  updated?: string | null;
}

function parseExactRepo(input: string): string | null {
  const clean = input.trim().replace(/\/+$/, '').replace(/^https:\/\/huggingface\.co\//i, '');
  const parts = clean.split('/');
  if (parts.length !== 2) return null;
  if (parts.every(p =>
    p.length > 0 && p.length <= 96
    && /^[a-zA-Z0-9._-]+$/.test(p)
    && !p.startsWith('.') && !p.endsWith('.')
    && !p.startsWith('-') && !p.endsWith('-')
    && !p.includes('..') && !p.includes('--')
  )) {
    return clean;
  }
  return null;
}

export function DiscoverPage({
  onSettings,
  offline,
  initialQuery = '',
  onSelectRepo,
}: {
  offline: boolean;
  onSettings: () => void;
  initialQuery?: string;
  onSelectRepo: (repo: string) => void;
}) {
  const [query, setQuery] = useState(initialQuery);
  const [ggufOnly, setGgufOnly] = useState(true);
  const [sort, setSort] = useState<'trending' | 'downloads' | 'likes'>('trending');
  const [items, setItems] = useState<HubSearchItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);
  const reqId = useRef(0);

  useEffect(() => {
    setQuery(initialQuery);
  }, [initialQuery]);

  const runSearch = useCallback(async (q: string, gguf: boolean, s: string) => {
    if (offline) {
      reqId.current++;
      setLoading(false);
      setItems([]);
      setError('');
      return;
    }
    const id = ++reqId.current;
    setLoading(true);
    setError('');
    try {
      const results = await invoke<HubSearchItem[]>('search_hub', {
        query: q,
        ggufOnly: gguf,
        sort: s,
      });
      if (id === reqId.current) {
        setItems(results);
      }
    } catch (err) {
      if (id === reqId.current) {
        setError(String(err));
      }
    } finally {
      if (id === reqId.current) {
        setLoading(false);
      }
    }
  }, [offline]);

  useEffect(() => {
    const delay = query.trim() ? 320 : 0;
    const timer = window.setTimeout(() => {
      void runSearch(query, ggufOnly, sort);
    }, delay);
    return () => window.clearTimeout(timer);
  }, [query, ggufOnly, sort, runSearch]);

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const exact = parseExactRepo(query);
    if (exact) {
      onSelectRepo(exact);
      return;
    }
    void runSearch(query, ggufOnly, sort);
  }

  const exactRepo = parseExactRepo(query);

  return (
    <div className="discover-page">
      <header className="discover-head">
        <div>
          <h1>Discover</h1>
          <p>Search Hugging Face or paste a repository link. Select a model to compare sizes before downloading.</p>
        </div>
      </header>

      <form className="discover-controls" onSubmit={handleSubmit}>
        <div className="discover-search">
          <Search size={19}/>
          <input
            ref={inputRef}
            type="search"
            aria-label="Search Hugging Face models"
            placeholder='Search models (e.g. "gemma 4", "lfm3", "qwen 35b") or paste owner/repo…'
            value={query}
            disabled={offline}
            onChange={e => setQuery(e.target.value)}
          />
          {query && (
            <button type="button" className="icon-button" aria-label="Clear search"
              onClick={() => { setQuery(''); inputRef.current?.focus(); }}>
              <X size={15}/>
            </button>
          )}
          {exactRepo && !offline && (
            <button type="submit" className="discover-open-exact">
              <ArrowDownToLine size={15}/> Open {exactRepo}
            </button>
          )}
        </div>

        <div className="discover-filters">
          <div className="discover-pills" role="group" aria-label="Model format">
            <button type="button" className={ggufOnly ? 'active' : ''} aria-pressed={ggufOnly}
              onClick={() => setGgufOnly(true)}>GGUF</button>
            <button type="button" className={!ggufOnly ? 'active' : ''} aria-pressed={!ggufOnly}
              onClick={() => setGgufOnly(false)}>All formats</button>
          </div>
          <div className="discover-pills" role="group" aria-label="Sort results">
            <button type="button" className={sort === 'trending' ? 'active' : ''} aria-pressed={sort === 'trending'}
              onClick={() => setSort('trending')}>Trending</button>
            <button type="button" className={sort === 'downloads' ? 'active' : ''} aria-pressed={sort === 'downloads'}
              onClick={() => setSort('downloads')}>Most downloaded</button>
            <button type="button" className={sort === 'likes' ? 'active' : ''} aria-pressed={sort === 'likes'}
              onClick={() => setSort('likes')}>Most liked</button>
          </div>
        </div>
      </form>

      {offline ? (
        <div className="discover-empty">
          <WifiOff size={28}/>
          <strong>Offline mode is enabled</strong>
            <p>Turn off Work offline in Settings to browse Hugging Face.</p>
            <button className="button secondary" onClick={onSettings}>Open Settings</button>
        </div>
      ) : (
        <>
          {error ? <div className="discover-empty"><Issue>{error}</Issue>
            <button className="button secondary" onClick={()=>void runSearch(query, ggufOnly, sort)}>Try again</button></div> : <>
          <div className="discover-meta">
            <span>
              {loading
                ? 'Searching Hugging Face…'
                : query.trim()
                  ? `${items.length} ${items.length === 1 ? 'result' : 'results'} for "${query.trim()}"`
                  : `${sort === 'trending' ? 'Trending' : sort === 'downloads' ? 'Most downloaded' : 'Most liked'} ${ggufOnly ? 'GGUF ' : ''}models on Hugging Face`}
            </span>
          </div>

          {loading && items.length === 0 ? (
            <div className="discover-loading"><LoaderCircle size={20} className="spin"/> Searching Hugging Face…</div>
          ) : items.length === 0 ? (
            <div className="discover-empty">
              <Compass size={28}/>
              <strong>No matching models found</strong>
              <p>Try a shorter name (like "gemma 4" or "lfm3"), switch to "All formats", or paste an exact owner/repo.</p>
            </div>
          ) : (
            <div className="discover-grid">
              {items.map(item => {
                const vision = item.pipeline === 'image-text-to-text' || item.tags.some(t => t.toLowerCase().includes('vision'));
                return (
                  <article className="discover-card" key={item.id}>
                    <button type="button" className="discover-card-body" onClick={() => onSelectRepo(item.id)}>
                      <div className="discover-card-top">
                        <span className="discover-logo">
                          <ModelLogo model={{ title: item.name, facts: { organization: item.owner } }}/>
                        </span>
                        <div className="discover-badges">
                          {item.gguf && <span className="discover-badge gguf">GGUF</span>}
                          {vision && <span className="discover-badge">Vision</span>}
                          {item.gated && <span className="discover-badge gated" title="Requires Hugging Face access token"><Lock size={11}/> Gated</span>}
                        </div>
                      </div>
                      <h3 title={item.name}>{item.name}</h3>
                      <span className="discover-owner">{item.owner}</span>
                      <div className="discover-stats">
                        <span><ArrowDownToLine size={13}/> {count(item.downloads)}</span>
                        <span><Heart size={13}/> {count(item.likes)}</span>
                        <span className="discover-cta">View files</span>
                      </div>
                    </button>
                  </article>
                );
              })}
            </div>
          )}
        </>}
        </>
      )}
    </div>
  );
}
