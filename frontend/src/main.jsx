import { Component, lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { ArrowUpRight, LoaderCircle, Sparkles } from 'lucide-react';
import { BrandLogo } from './BrandLogo.jsx';
import { Intro } from './Intro.jsx';
import { Landing } from './Landing.jsx';
import { ParticleCanvas } from './ParticleCanvas.jsx';
import { ThemeToggle } from './ThemeToggle.jsx';
import { WorkspaceDialog } from './WorkspaceDialog.jsx';
import { WorkspaceWarpOverlay } from './WorkspaceWarpOverlay.jsx';
import { useWorkspaceNavigation } from './workspaceNavigation.js';
import './style.css';

const Workspace = lazy(() => import('./Workspace.jsx'));
const THEME_KEY = 'quarry.theme';
const PARTICLES_KEY = 'quarry.particles';
const CHUNK_RELOAD_KEY = 'quarry.chunk.reloaded';

function isChunkLoadError(error) {
  const msg = String(error?.message || error || '');
  return /Failed to fetch dynamically imported module|Importing a module script failed|Loading chunk \d+ failed|Unable to preload CSS/i.test(msg);
}

class WorkspaceErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error) {
    if (isChunkLoadError(error)) {
      try {
        if (!sessionStorage.getItem(CHUNK_RELOAD_KEY)) {
          sessionStorage.setItem(CHUNK_RELOAD_KEY, '1');
          window.location.reload();
        }
      } catch { /* ignore storage errors */ }
    }
  }

  render() {
    if (!this.state.error) return this.props.children;
    const stale = isChunkLoadError(this.state.error);
    return (
      <main id="main" tabIndex={-1} className="workspace-loading" role="alert" style={{ flexDirection: 'column', gap: '14px', padding: '24px', textAlign: 'center' }}>
        <h2 style={{ margin: 0 }}>{stale ? 'Quarry DB was updated' : 'Unable to open workspace'}</h2>
        <p style={{ margin: 0, maxWidth: '460px', opacity: 0.78 }}>
          {stale
            ? 'A newer version of the app is available. Reload to load the latest workspace bundle.'
            : (this.state.error?.message || 'Something went wrong while loading the workspace.')}
        </p>
        <div style={{ display: 'flex', gap: '10px' }}>
          <button
            type="button"
            className="button primary"
            onClick={() => {
              try { sessionStorage.removeItem(CHUNK_RELOAD_KEY); } catch { /* ignore */ }
              window.location.reload();
            }}
          >
            Reload Workspace
          </button>
          <a className="button outline" href="/">Back to Home</a>
        </div>
      </main>
    );
  }
}

export function Brand({ onClick }) {
  return (
    <a className="brand" href="/" onClick={onClick} aria-label="Quarry DB home">
      <BrandLogo size={32} animated />
      <span className="brand-text">Quarry<span className="brand-db">DB</span></span>
    </a>
  );
}

function App() {
  const { page, navigate, leaveIntent, stay, leave } = useWorkspaceNavigation();
  const [focusMain, setFocusMain] = useState(false);
  const [theme, setTheme] = useState(readTheme);
  const [particles, setParticles] = useState(readParticles);
  const [scrolledHeader, setScrolledHeader] = useState(false);
  const [warpRunId, setWarpRunId] = useState(() => (readInitialWorkspace() ? 1 : 0));
  const [warpSample, setWarpSample] = useState(() => readInitialSample());
  const inWorkspace = page.path === '/workspace';
  const clearWarp = useCallback(() => setWarpRunId(0), []);

  useEffect(() => {
    document.title = inWorkspace ? 'Workspace — Quarry DB' : 'Quarry DB — Enterprise SQL & Database Intelligence';
  }, [inWorkspace]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme === 'night' ? 'dark' : 'light';
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'night' ? '#050608' : '#f7f8fb');
    document.getElementById('quarry-icon')?.setAttribute('href', theme === 'night' ? '/quarry-night.svg' : '/quarry-day.svg');
  }, [theme]);

  useEffect(() => {
    function onScroll() {
      setScrolledHeader(window.scrollY > 24);
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    function syncTheme(event) {
      if (event.key === THEME_KEY && (event.newValue === 'day' || event.newValue === 'night')) setTheme(event.newValue);
    }
    window.addEventListener('storage', syncTheme);
    return () => window.removeEventListener('storage', syncTheme);
  }, []);

  function go(event, destination) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const enteringWorkspace = destination.startsWith('/workspace') && !inWorkspace;
    if (enteringWorkspace) {
      setWarpSample(destination.includes('sample=1'));
      setWarpRunId(id => id + 1);
    }
    navigate(destination);
    if (inWorkspace) return;
    setFocusMain(true);
    window.scrollTo(0, 0);
    if (destination === '/') requestAnimationFrame(() => document.querySelector('main')?.focus({ preventScroll: true }));
  }

  function toggleTheme(event) {
    const next = theme === 'night' ? 'day' : 'night';
    const apply = () => {
      document.documentElement.dataset.theme = next;
      document.documentElement.style.colorScheme = next === 'night' ? 'dark' : 'light';
      try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore */ }
      setTheme(next);
    };
    if (!document.startViewTransition || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      apply();
      return;
    }
    const bounds = event.currentTarget.getBoundingClientRect();
    document.documentElement.style.setProperty('--theme-origin', `${Math.round(bounds.left + bounds.width / 2)}px ${Math.round(bounds.top + bounds.height / 2)}px`);
    try {
      const vt = document.startViewTransition(() => flushSync(apply));
      vt.ready?.catch(() => {});
      vt.finished?.catch(() => {});
    } catch {
      apply();
    }
  }

  function toggleParticles() {
    setParticles(prev => {
      const next = !prev;
      try { localStorage.setItem(PARTICLES_KEY, next ? '1' : '0'); } catch { /* ignore */ }
      return next;
    });
  }

  const open = (event, withSample) => go(event, withSample ? '/workspace?sample=1' : '/workspace');

  return (
    <>
      <ParticleCanvas enabled={particles && inWorkspace} theme={theme} />
      {!inWorkspace && <Intro />}
      <a className="skip-link" href="#main" onClick={event => {
        event.preventDefault();
        document.getElementById('main')?.focus();
      }}>Skip to content</a>

      {!inWorkspace && (
        <header className={`site-header${scrolledHeader ? ' is-scrolled-glass' : ''}`}>
          <div className="site-header-inner">
            <Brand onClick={event => go(event, '/')} />
            <nav aria-label="Main navigation">
              <a className="nav-link" href="#discover" onClick={e => { e.preventDefault(); window.dispatchEvent(new CustomEvent('quarry:jump-chapter', { detail: 0.24 })); }}>Discover</a>
              <a className="nav-link" href="#langgraph" onClick={e => { e.preventDefault(); window.dispatchEvent(new CustomEvent('quarry:jump-chapter', { detail: 0.44 })); }}>LangGraph</a>
              <a className="nav-link" href="#guardians" onClick={e => { e.preventDefault(); window.dispatchEvent(new CustomEvent('quarry:jump-chapter', { detail: 0.63 })); }}>Guardians</a>
              <a className="nav-link" href="#about" onClick={e => { e.preventDefault(); window.dispatchEvent(new CustomEvent('quarry:jump-chapter', { detail: 0.96 })); }}>About</a>
              <button
                type="button"
                className={`pill-toggle${particles ? ' is-on' : ''}`}
                onClick={toggleParticles}
                title={particles ? 'Hide ambient particles' : 'Show ambient particles'}
                aria-pressed={particles}
              >
                <Sparkles size={13} />
                <span className="pill-toggle-label">{particles ? 'Field on' : 'Field off'}</span>
              </button>
              <ThemeToggle theme={theme} onToggle={toggleTheme} />
              <a className="button primary nav-cta" href="/workspace" aria-label="Open workspace" title="Open workspace" onClick={open}>
                <span className="nav-cta-label">Open workspace</span> <ArrowUpRight size={16} />
              </a>
            </nav>
          </div>
        </header>
      )}

      {inWorkspace ? (
        <WorkspaceErrorBoundary>
          <Suspense fallback={<main id="main" tabIndex={-1} className="workspace-loading" role="status"><LoaderCircle className="spin" /> Initializing Quarry DB Studio…</main>}>
            <Workspace
              initialSample={page.sample}
              focusMain={focusMain}
              theme={theme}
              onToggleTheme={toggleTheme}
              particles={particles}
              onToggleParticles={toggleParticles}
              onGoHome={event => go(event, '/')}
              warpActive={warpRunId > 0}
            />
          </Suspense>
        </WorkspaceErrorBoundary>
      ) : (
        <Landing open={open} theme={theme} particles={particles} />
      )}
      {inWorkspace && leaveIntent && (
        <WorkspaceDialog className="workspace-dialog leave-dialog" aria-labelledby="leave-workspace-title" onDismiss={stay}>
          <h2 id="leave-workspace-title">Leave workspace?</h2>
          <p>You can return to this chat from the workspace.</p>
          <div className="dialog-actions">
            <button type="button" className="button primary" onClick={stay}>Stay in workspace</button>
            <button type="button" className="button outline" onClick={leave}>Leave workspace</button>
          </div>
        </WorkspaceDialog>
      )}
      <WorkspaceWarpOverlay
        activeKey={inWorkspace ? warpRunId : 0}
        theme={theme}
        isSample={warpSample}
        onDone={clearWarp}
      />
    </>
  );
}

function readTheme() {
  const booted = document.documentElement.dataset.theme;
  if (booted === 'day' || booted === 'night') return booted;
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'day' || saved === 'night') return saved;
  } catch { /* Fall through to obsidian night default. */ }
  return 'night';
}

function readInitialWorkspace() {
  try { return location.pathname === '/workspace'; } catch { return false; }
}

function readInitialSample() {
  try { return new URLSearchParams(location.search).get('sample') === '1'; } catch { return false; }
}

function readParticles() {
  try {
    const saved = localStorage.getItem(PARTICLES_KEY);
    if (saved === '0') return false;
  } catch { /* ignore */ }
  return true;
}

createRoot(document.getElementById('root')).render(<App />);
