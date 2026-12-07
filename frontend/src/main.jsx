import { lazy, Suspense, useEffect, useState } from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { ArrowUpRight, LoaderCircle, Sparkles } from 'lucide-react';
import { BrandLogo } from './BrandLogo.jsx';
import { Intro } from './Intro.jsx';
import { Landing } from './Landing.jsx';
import { ParticleCanvas } from './ParticleCanvas.jsx';
import { ThemeToggle } from './ThemeToggle.jsx';
import './style.css';

const Workspace = lazy(() => import('./Workspace.jsx'));
const THEME_KEY = 'quarry.theme';
const PARTICLES_KEY = 'quarry.particles';

export function Brand({ onClick }) {
  return (
    <a className="brand" href="/" onClick={onClick} aria-label="Quarry DB home">
      <BrandLogo size={32} animated />
      <span className="brand-text">Quarry<span className="brand-db">DB</span></span>
    </a>
  );
}

function App() {
  const [page, setPage] = useState(() => readPage());
  const [focusMain, setFocusMain] = useState(false);
  const [theme, setTheme] = useState(readTheme);
  const [particles, setParticles] = useState(readParticles);
  const [scrolledHeader, setScrolledHeader] = useState(false);
  const inWorkspace = page.path === '/workspace';

  useEffect(() => {
    function onBack() {
      setPage(readPage());
    }
    window.addEventListener('popstate', onBack);
    return () => window.removeEventListener('popstate', onBack);
  }, []);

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
    window.history.pushState(null, '', destination);
    setPage(readPage());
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
    document.startViewTransition(() => flushSync(apply));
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
      <ParticleCanvas enabled={particles} theme={theme} />
      {!inWorkspace && <Intro />}
      <a className="skip-link" href="#main">Skip to content</a>

      {!inWorkspace && (
        <header className={`site-header${scrolledHeader ? ' is-scrolled-glass' : ''}`}>
          <div className="site-header-inner">
            <Brand onClick={event => go(event, '/')} />
            <nav aria-label="Main navigation">
              <a className="nav-link" href="#simulator">Live Demo</a>
              <a className="nav-link" href="#guardians">Guardians</a>
              <a className="nav-link" href="#hitl-guardian">HITL Safety</a>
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
        <Suspense fallback={<main id="main" tabIndex={-1} className="workspace-loading" role="status"><LoaderCircle className="spin" /> Initializing Quarry DB Studio…</main>}>
          <Workspace
            initialSample={page.sample}
            focusMain={focusMain}
            theme={theme}
            onToggleTheme={toggleTheme}
            particles={particles}
            onToggleParticles={toggleParticles}
            onGoHome={event => go(event, '/')}
          />
        </Suspense>
      ) : (
        <Landing open={open} />
      )}
    </>
  );
}

function readPage() {
  return { path: window.location.pathname, sample: new URLSearchParams(window.location.search).get('sample') === '1' };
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

function readParticles() {
  try {
    const saved = localStorage.getItem(PARTICLES_KEY);
    if (saved === '0') return false;
  } catch { /* ignore */ }
  return true;
}

createRoot(document.getElementById('root')).render(<App />);
