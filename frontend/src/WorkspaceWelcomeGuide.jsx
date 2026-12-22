import { useEffect, useMemo, useState } from 'react';
import {
  ArrowLeft, ArrowRight, Check, Database, Layers, ShieldCheck, Sparkles, X,
} from 'lucide-react';
import {
  formatRowsShort, getDbCardMeta, schemaCardImageUrl, sortCatalogDatabases,
} from './databaseMeta.js';
import { useWorkspaceLayer } from './workspaceNavigation.js';

export const WELCOME_CACHE_PREFIX = 'quarry.workspace.welcome.v1';

export function hasSeenWorkspaceWelcome(owner) {
  try {
    if (window.localStorage.getItem(`${WELCOME_CACHE_PREFIX}:${owner || 'guest'}`) === '1') return true;
    if (window.localStorage.getItem(WELCOME_CACHE_PREFIX) === '1') return true;
  } catch { /* storage unavailable */ }
  return false;
}

export function markWorkspaceWelcomeSeen(owner) {
  try {
    window.localStorage.setItem(`${WELCOME_CACHE_PREFIX}:${owner || 'guest'}`, '1');
    window.localStorage.setItem(WELCOME_CACHE_PREFIX, '1');
  } catch { /* storage unavailable */ }
}

const STEPS = [
  {
    id: 'welcome',
    badge: 'Step 1 of 3 · Welcome',
    title: "Welcome to the workspace! I'm Anuj.",
    body: "You can choose whichever database you want to work with right here — IMDb and MovieLens are paired together at the top, alongside any other attached database or PostgreSQL tunnel.",
  },
  {
    id: 'cards',
    badge: 'Step 2 of 3 · Schema Model Cards',
    title: 'Click any schema to understand it simply.',
    body: 'Pick a database below to see a plain-English summary and its visual schema diagram. Click the diagram anytime to inspect every table, column, and key in full detail.',
  },
  {
    id: 'ask',
    badge: 'Step 3 of 3 · Ready to Ask',
    title: 'Now you can ask anything in natural language.',
    body: 'Ask relevant questions in plain English to explore, join, or analyze your data — Quarry plans the query, checks it with 4 security guardians, and executes it safely inside the system.',
  },
];

const SIMPLE_DB_SUMMARIES = {
  imdb: 'Movies, actors, directors, roles, and genres — all connected with verified primary & foreign keys.',
  movielens_32m: '32M user ratings, 2M tags, genres, and IMDb/TMDb links — every table connects cleanly through movieId.',
  tpch_sf1: 'Regions, nations, customers, orders, suppliers, parts, and line items — ready for enterprise analytics.',
  retail_demo: 'Customers, products, and orders — a compact sample database for quick questions and demos.',
  mstep_db: 'A small movies, actors, genres, and roles sandbox for quick multi-step join checks.',
};

export function WorkspaceWelcomeGuide({
  open,
  catalogDatabases = [],
  activeDb,
  theme = 'night',
  locked = false,
  owner,
  onSelectActiveDb,
  onOpenSchemaCards,
  onUsePrompt,
  onClose,
}) {
  const [step, setStep] = useState(0);
  const [entered, setEntered] = useState(false);
  const [hop, setHop] = useState(0);
  const [previewDbName, setPreviewDbName] = useState('imdb');

  const ordered = useMemo(() => sortCatalogDatabases(catalogDatabases), [catalogDatabases]);
  const previewCandidates = useMemo(() => {
    const withPoster = ordered.filter(d => schemaCardImageUrl(d.name, theme));
    return withPoster.length > 0 ? withPoster.slice(0, 3) : ordered.slice(0, 3);
  }, [ordered, theme]);

  useEffect(() => {
    if (!open) {
      setEntered(false);
      setStep(0);
      return undefined;
    }
    const defaultPreview = previewCandidates.find(d => d.name === 'imdb')?.name
      || previewCandidates[0]?.name
      || '';
    setPreviewDbName(defaultPreview);
    const t = window.setTimeout(() => setEntered(true), 40);
    return () => window.clearTimeout(t);
  }, [open, previewCandidates]);

  const dismiss = () => {
    markWorkspaceWelcomeSeen(owner);
    onClose?.();
  };

  useWorkspaceLayer(open, dismiss);

  if (!open) return null;

  const current = STEPS[step];
  const previewImg = schemaCardImageUrl(previewDbName, theme);

  return (
    <aside
      className={`anuj-guide-overlay${entered ? ' is-entered' : ''}`}
      data-theme={theme}
      role="dialog"
      aria-label="Welcome to Quarry DB Workspace"
    >
      <div className="anuj-guide-backdrop" onClick={dismiss} aria-hidden="true" />

      <div className="anuj-guide-stage">
        {/* Animated Anuj Spaceship Mascot */}
        <button
          type="button"
          className={`anuj-guide-ship${hop % 2 === 1 ? ' is-hop-a' : hop > 0 ? ' is-hop-b' : ''}`}
          onClick={() => setHop(h => h + 1)}
          aria-label="Anuj's spaceship — click to wave"
          title="Hi! Click me to wave"
        >
          <span className="anuj-guide-glow" aria-hidden="true" />
          <img
            src="/anuj-pilot.png"
            alt="Anuj Kesharwani in his animated Quarry DB spaceship"
            className="anuj-guide-img"
            draggable="false"
          />
          <span className="anuj-guide-thruster" aria-hidden="true" />
        </button>

        {/* Speech Bubble Card */}
        <div className="anuj-guide-bubble">
          <div className="anuj-guide-head">
            <span className="anuj-guide-badge">
              <Sparkles size={12} /> {current.badge}
            </span>
            <button type="button" className="icon-button anuj-guide-close" onClick={dismiss} aria-label="Skip welcome guide">
              <X size={16} />
            </button>
          </div>

          <h3>{current.title}</h3>
          <p>{current.body}</p>

          {/* Step 1: Quick Database Picker */}
          {step === 0 && ordered.length > 0 && (
            <div className="anuj-guide-dbs">
              <span className="anuj-guide-sublabel"><Database size={12} /> Choose a database to start with:</span>
              <div className="anuj-guide-chips">
                {ordered.slice(0, 5).map(db => {
                  const m = getDbCardMeta(db);
                  const isAct = db.name === activeDb;
                  return (
                    <button
                      key={db.name}
                      type="button"
                      className={`anuj-db-chip${isAct ? ' is-active' : ''}`}
                      disabled={locked}
                      onClick={() => onSelectActiveDb?.(db.name)}
                    >
                      {isAct && <Check size={12} strokeWidth={3} />}
                      <strong>{m.displayName}</strong>
                      <small>{formatRowsShort(db.total_rows)}</small>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Step 2: Interactive Schema Card Picker + Plain-English Explainer */}
          {step === 1 && (
            <div className="anuj-guide-preview">
              <div className="anuj-preview-tabs">
                {previewCandidates.map(db => (
                  <button
                    key={db.name}
                    type="button"
                    className={`anuj-preview-tab${previewDbName === db.name ? ' is-active' : ''}`}
                    onClick={() => setPreviewDbName(db.name)}
                  >
                    {getDbCardMeta(db).displayName}
                  </button>
                ))}
              </div>
              {previewDbName && (
                <div className="anuj-simple-explainer">
                  <strong>{getDbCardMeta(previewDbName).displayName}:</strong>{' '}
                  <span>
                    {SIMPLE_DB_SUMMARIES[previewDbName] || getDbCardMeta(ordered.find(d => d.name === previewDbName) || previewDbName).summary}
                  </span>
                </div>
              )}
              {previewImg ? (
                <button
                  type="button"
                  className="anuj-preview-img-btn"
                  onClick={() => {
                    onOpenSchemaCards?.(previewDbName);
                  }}
                  title="Click to inspect full schema card"
                >
                  <img src={previewImg} alt={`${previewDbName} schema card preview`} />
                  <span className="anuj-preview-hint"><Layers size={12} /> Click diagram to inspect in full</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="button outline"
                  onClick={() => {
                    onOpenSchemaCards?.(previewDbName);
                  }}
                >
                  <Layers size={14} /> Open live Schema Cards
                </button>
              )}
            </div>
          )}

          {/* Step 3: Natural Language Examples + Ready CTA */}
          {step === 2 && (
            <div className="anuj-guide-tips">
              <div className="anuj-tip"><ShieldCheck size={14} /> <span><strong>Verified automatically:</strong> 4 guardians check every query before it runs on your data.</span></div>
              {(() => {
                const targetDb = ordered.find(d => d.name === (activeDb || previewDbName)) || ordered[0];
                const samplePrompts = targetDb ? getDbCardMeta(targetDb).prompts.slice(0, 2) : [];
                return samplePrompts.length > 0 ? (
                  <div className="anuj-guide-try">
                    <span className="anuj-guide-sublabel"><Sparkles size={12} /> Try asking on <code>{targetDb.name}</code>:</span>
                    <div className="anuj-try-chips">
                      {samplePrompts.map(prompt => (
                        <button
                          key={prompt}
                          type="button"
                          className="sc-prompt-chip"
                          onClick={() => {
                            markWorkspaceWelcomeSeen(owner);
                            onClose?.();
                            onUsePrompt?.(prompt, targetDb.name);
                          }}
                        >
                          {prompt}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null;
              })()}
            </div>
          )}

          {/* Navigation Controls */}
          <div className="anuj-guide-foot">
            <div className="anuj-guide-dots" aria-hidden="true">
              {STEPS.map((s, i) => (
                <span key={s.id} className={`anuj-dot${i === step ? ' is-active' : ''}`} />
              ))}
            </div>

            <div className="anuj-guide-actions">
              <button type="button" className="micro-link" onClick={dismiss}>
                Skip
              </button>
              {step > 0 && (
                <button type="button" className="button outline anuj-btn-sm" onClick={() => setStep(s => s - 1)}>
                  <ArrowLeft size={14} /> Back
                </button>
              )}
              {step < STEPS.length - 1 ? (
                <button type="button" className="button primary anuj-btn-sm" onClick={() => setStep(s => s + 1)}>
                  Next <ArrowRight size={14} />
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="button outline anuj-btn-sm"
                    onClick={() => {
                      markWorkspaceWelcomeSeen(owner);
                      onClose?.();
                      onOpenSchemaCards?.(activeDb || 'imdb');
                    }}
                  >
                    <Layers size={14} /> Schema Cards
                  </button>
                  <button type="button" className="button primary anuj-btn-sm" onClick={dismiss}>
                    Start Exploring <ArrowRight size={14} />
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
