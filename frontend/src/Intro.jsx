import { useEffect, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { BrandLogo } from './BrandLogo.jsx';

const TITLE_TEXT = 'Hi, welcome to Quarry DB.';
const INTRO_SEEN_KEY = 'quarry_intro_seen_v1';
const SNOW_FLAKES = Array.from({ length: 26 }, (_, i) => ({
  id: i,
  left: `${(i * 37) % 100}%`,
  delay: `${((i * 7) % 20) * -0.25}s`,
  dur: `${5.5 + (i % 5) * 1.1}s`,
  size: `${2 + (i % 3)}px`,
  opacity: 0.28 + (i % 4) * 0.16,
}));

export function Intro() {
  const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const skipParam = typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('intro') === '0';
  const alreadySeen = (() => {
    try {
      return typeof window !== 'undefined' && window.localStorage.getItem(INTRO_SEEN_KEY) === '1';
    } catch {
      return false;
    }
  })();
  const [phase, setPhase] = useState(() => (reduced || skipParam || alreadySeen ? 'off' : 'in'));
  const [typedLen, setTypedLen] = useState(0);
  const [showSubtitle, setShowSubtitle] = useState(false);

  useEffect(() => {
    if (phase === 'off') return;
    try {
      window.localStorage.setItem(INTRO_SEEN_KEY, '1');
    } catch {
      // Ignore storage errors in restricted browsing modes.
    }
    document.documentElement.classList.add('intro-lock');
    return () => document.documentElement.classList.remove('intro-lock');
  }, [phase]);

  useEffect(() => {
    if (phase !== 'in') return undefined;
    let idx = 0;
    let typeTimer = 0;
    const startTimer = window.setTimeout(() => {
      const step = () => {
        idx += 1;
        setTypedLen(idx);
        if (idx < TITLE_TEXT.length) {
          typeTimer = window.setTimeout(step, 46);
        } else {
          setShowSubtitle(true);
        }
      };
      step();
    }, 480);

    const exitTimer = window.setTimeout(() => setPhase('out'), 3500);
    return () => {
      window.clearTimeout(startTimer);
      window.clearTimeout(typeTimer);
      window.clearTimeout(exitTimer);
    };
  }, [phase]);

  useEffect(() => {
    if (phase !== 'out') return undefined;
    const doneTimer = window.setTimeout(() => setPhase('off'), 550);
    return () => window.clearTimeout(doneTimer);
  }, [phase]);

  useEffect(() => {
    if (phase === 'off') return undefined;
    const onKey = event => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setPhase('out');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [phase]);

  if (phase === 'off') return null;

  const typed = TITLE_TEXT.slice(0, typedLen);
  const splitIdx = TITLE_TEXT.indexOf('Quarry DB');
  const prefix = typed.slice(0, Math.min(typed.length, splitIdx));
  const brandPart = typed.length > splitIdx ? typed.slice(splitIdx) : '';

  return (
    <div className={`intro movie-overlay${phase === 'out' ? ' is-leaving' : ''}`} role="dialog" aria-modal="true" aria-label="Quarry DB intro">
      <div className="intro-backdrop" aria-hidden="true">
        <span className="intro-aurora intro-aurora-a" />
        <span className="intro-aurora intro-aurora-b" />
        <div className="movie-snow">
          {SNOW_FLAKES.map(f => (
            <i
              key={f.id}
              style={{
                left: f.left,
                width: f.size,
                height: f.size,
                opacity: f.opacity,
                animationDelay: f.delay,
                animationDuration: f.dur,
              }}
            />
          ))}
        </div>
      </div>

      <div className="intro-stage movie-intro-center">
        <div className="movie-intro-logo">
          <BrandLogo size={92} animated />
        </div>
        <h1 className="intro-type-title" aria-label={TITLE_TEXT}>
          <span>{prefix}</span>
          {brandPart && <em>{brandPart}</em>}
          <span className="prompt-caret" aria-hidden="true" />
        </h1>
        <p className={`intro-movie-sub${showSubtitle ? ' is-in' : ''}`}>
          An AI agentic platform built for multi-million-row databases — discovering schemas, writing checked SQL, and verifying every answer.
        </p>
      </div>

      <button type="button" className="intro-skip" onClick={() => setPhase('out')}>
        Skip intro <ArrowRight size={15} />
      </button>
    </div>
  );
}
