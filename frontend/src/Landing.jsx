import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight, ArrowUpRight, Check, ChevronDown, Database,
  FileSpreadsheet, Lock, Pause, Play, ShieldCheck, Sparkles, Terminal, Workflow,
} from 'lucide-react';
import { BrandLogo } from './BrandLogo.jsx';

const CHAPTERS = [
  { id: 'intro', label: '01 Intro', start: 0.0, target: 0.0 },
  { id: 'discover', label: '02 Drop & Discover', start: 0.22, target: 0.29 },
  { id: 'langgraph', label: '03 LangGraph & SQL', start: 0.48, target: 0.56 },
  { id: 'guardians', label: '04 4 Guardians', start: 0.72, target: 0.78 },
  { id: 'launch', label: '05 Launch', start: 0.90, target: 0.96 },
];

const DEMO_SQL = `WITH cust_rev AS (
  SELECT r.r_name AS region, c.c_name AS customer,
         ROUND(SUM(l.l_extendedprice * (1 - l.l_discount)), 2) AS revenue
  FROM region r
  JOIN nation n ON n.n_regionkey = r.r_regionkey
  JOIN customer c ON c.c_nationkey = n.n_nationkey
  JOIN orders o ON o.o_custkey = c.c_custkey
  JOIN lineitem l ON l.l_orderkey = o.o_orderkey
  GROUP BY 1, 2
)
SELECT region, customer, revenue
FROM cust_rev ORDER BY revenue DESC LIMIT 3;`;

const LANGGRAPH_NODES = ['Intent', 'Inspector', 'Planner', 'SQL Gen', '4 Guardians', 'DuckDB OLAP'];

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function segment(p, start, end) {
  return clamp01((p - start) / (end - start));
}

export function Landing({ open }) {
  const trackRef = useRef(null);
  const targetPRef = useRef(0);
  const currentPRef = useRef(0);
  const [p, setP] = useState(0);
  const [mouse, setMouse] = useState({ x: 0, y: 0 });
  const [hoveredNode, setHoveredNode] = useState(null);
  const [autoPlay, setAutoPlay] = useState(false);
  const [introStep, setIntroStep] = useState(0);

  useEffect(() => {
    const t1 = window.setTimeout(() => setIntroStep(1), 420);
    const t2 = window.setTimeout(() => setIntroStep(2), 1100);
    const t3 = window.setTimeout(() => setIntroStep(3), 1750);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(t3);
    };
  }, []);

  useEffect(() => {
    if (!autoPlay) return undefined;
    let raf = 0;
    let last = performance.now();
    const step = now => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const el = trackRef.current;
      if (!el) return;
      const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight);
      const nextTop = window.scrollY + dt * maxScroll * 0.065;
      if (nextTop >= el.offsetTop + maxScroll) {
        window.scrollTo({ top: el.offsetTop + maxScroll });
        setAutoPlay(false);
        return;
      }
      window.scrollTo({ top: nextTop });
      raf = window.requestAnimationFrame(step);
    };
    raf = window.requestAnimationFrame(step);
    const stopOnWheel = () => setAutoPlay(false);
    window.addEventListener('wheel', stopOnWheel, { passive: true });
    window.addEventListener('touchstart', stopOnWheel, { passive: true });
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('wheel', stopOnWheel);
      window.removeEventListener('touchstart', stopOnWheel);
    };
  }, [autoPlay]);

  useEffect(() => {
    let raf = 0;
    const readTarget = () => {
      const el = trackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight);
      targetPRef.current = clamp01(Math.max(0, -rect.top) / maxScroll);
    };
    const tick = () => {
      const diff = targetPRef.current - currentPRef.current;
      if (Math.abs(diff) > 0.0005) {
        currentPRef.current += diff * 0.16;
        setP(currentPRef.current);
        raf = window.requestAnimationFrame(tick);
      } else {
        currentPRef.current = targetPRef.current;
        setP(currentPRef.current);
        raf = 0;
      }
    };
    const onScroll = () => {
      readTarget();
      if (!raf) raf = window.requestAnimationFrame(tick);
    };
    readTarget();
    currentPRef.current = targetPRef.current;
    setP(currentPRef.current);
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (raf) window.cancelAnimationFrame(raf);
    };
  }, []);

  const onStageMove = event => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
    const y = ((event.clientY - rect.top) / rect.height - 0.5) * 2;
    setMouse({ x, y });
  };

  const jumpToProgress = targetP => {
    const el = trackRef.current;
    if (!el) return;
    const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight);
    window.scrollTo({ top: el.offsetTop + targetP * maxScroll, behavior: 'smooth' });
  };

  // Active chapter index
  let chapterIdx = 0;
  for (let i = 0; i < CHAPTERS.length; i += 1) {
    if (p >= CHAPTERS[i].start - 0.04) chapterIdx = i;
  }

  // Chapter opacities (smooth crossfades like a video timeline)
  const opIntro = 1 - segment(p, 0.14, 0.23);
  const opDiscover = segment(p, 0.15, 0.24) * (1 - segment(p, 0.40, 0.49));
  const opLanggraph = segment(p, 0.41, 0.50) * (1 - segment(p, 0.65, 0.73));
  const opGuardians = segment(p, 0.66, 0.74) * (1 - segment(p, 0.84, 0.91));
  const opLaunch = segment(p, 0.85, 0.93);

  // Scrubbed sub-animations inside each chapter
  const dropProgress = segment(p, 0.18, 0.36);
  const sqlChars = Math.round(segment(p, 0.45, 0.64) * DEMO_SQL.length);
  const activeNodeCount = Math.min(LANGGRAPH_NODES.length, Math.ceil(segment(p, 0.43, 0.63) * LANGGRAPH_NODES.length));
  const guardProgress = segment(p, 0.68, 0.83);

  return (
    <main id="main" className="scrolly-main" tabIndex={-1}>
      <div className="scrolly-track" ref={trackRef}>
        <div className="scrolly-stage" onMouseMove={onStageMove} onMouseLeave={() => setMouse({ x: 0, y: 0 })}>
          <div
            className="scrolly-aurora"
            aria-hidden="true"
            style={{
              transform: `translate3d(${(p - 0.5) * 14 + mouse.x * 4}%, ${(0.5 - p) * 10 + mouse.y * 4}%, 0) scale(${1 + p * 0.18})`,
            }}
          />

          {/* SCENE 1: Full-Screen Black Movie Intro */}
          <section
            className="scrolly-scene scene-intro"
            style={{
              opacity: opIntro,
              transform: `translateY(${-segment(p, 0.14, 0.23) * 40}px) scale(${1 - segment(p, 0.14, 0.23) * 0.05})`,
              pointerEvents: opIntro > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-center">
              <div className="movie-emblem is-visible"><BrandLogo size={76} animated /></div>
              <p className={`eyebrow movie-seq${introStep >= 1 ? ' is-in' : ''}`}><span className="signal-dot" /> QUARRY DB · AGENTIC DATABASE STUDIO</p>
              <h1 className={`movie-seq${introStep >= 1 ? ' is-in' : ''}`}>Query across databases. <em>Verify every answer.</em></h1>
              <p className={`scene-lead movie-seq${introStep >= 2 ? ' is-in' : ''}`}>
                Drop your SQLite, CSV, or Parquet files and scroll to watch LangGraph agents discover schemas, write checked SQL, and scan millions of rows in seconds.
              </p>
              <div className={`hero-actions movie-actions movie-seq${introStep >= 2 ? ' is-in' : ''}`}>
                <a className="button primary large" href="/workspace" onClick={e => open(e, false)}>Open workspace <ArrowUpRight size={18} /></a>
                <button type="button" className="button outline large" onClick={() => setAutoPlay(v => !v)}>
                  {autoPlay ? <><Pause size={16} /> Pause movie</> : <><Play size={16} /> Play movie tour</>}
                </button>
              </div>
            </div>
            <button type="button" className={`swipe-up-cue${introStep >= 3 ? ' is-visible' : ''}`} onClick={() => jumpToProgress(0.29)}>
              <span>Please swipe up</span>
              <ChevronDown size={17} className="swipe-chevron" />
            </button>
          </section>

          {/* SCENE 2: Drop Databases & Autonomous Discovery */}
          <section
            className="scrolly-scene scene-discover"
            style={{
              opacity: opDiscover,
              transform: `translateY(${(1 - segment(p, 0.15, 0.24)) * 36 - segment(p, 0.40, 0.49) * 36}px)`,
              pointerEvents: opDiscover > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-grid shell">
              <div className="scene-copy">
                <p className="eyebrow"><Database size={14} /> 02 · DROP &amp; DISCOVER</p>
                <h2>Drop any database.<br /><em>Watch schemas connect.</em></h2>
                <p className="scene-lead">
                  Upload <code>.db</code>, CSV, or Parquet files. Quarry DB scans millions of rows in milliseconds and draws every foreign-key link automatically.
                </p>
                <div className="discover-files">
                  <span className="file-pill" style={{ transform: `translateY(${(1 - dropProgress) * -18}px)`, opacity: 0.4 + dropProgress * 0.6 }}>
                    <Database size={14} /> tpch_sf1.db · 2.08 GB
                  </span>
                  <span className="file-pill" style={{ transform: `translateY(${(1 - dropProgress) * -12}px)`, opacity: 0.4 + dropProgress * 0.6 }}>
                    <FileSpreadsheet size={14} /> 8 Tables · 8,661,245 Rows
                  </span>
                </div>
              </div>

              <div
                className="discover-canvas reactive-card"
                style={{ transform: `perspective(900px) rotateY(${mouse.x * 2.5}deg) rotateX(${-mouse.y * 2.5}deg)` }}
              >
                <div className="schema-nodes">
                  {[
                    { label: 'region (5)', detail: 'PK: r_regionkey · 5 world regions' },
                    { label: 'nation (25)', detail: 'PK: n_nationkey -> region' },
                    { label: 'customer (150K)', detail: 'PK: c_custkey -> nation' },
                    { label: 'orders (1.5M)', detail: 'PK: o_orderkey -> customer' },
                    { label: 'lineitem (6.0M)', detail: 'PK: l_orderkey, l_linenumber -> orders, part, supplier' },
                    { label: 'supplier (10K)', detail: 'PK: s_suppkey -> nation' },
                  ].map((node, idx) => {
                    const active = dropProgress > idx * 0.14;
                    return (
                      <div
                        key={node.label}
                        className={`schema-node${active ? ' is-lit' : ''}${hoveredNode === node.label ? ' is-hovered' : ''}`}
                        onMouseEnter={() => setHoveredNode(node.label)}
                        onMouseLeave={() => setHoveredNode(null)}
                      >
                        <span className="node-pulse" />
                        <span>{node.label}</span>
                      </div>
                    );
                  })}
                </div>
                <svg className="schema-wires" viewBox="0 0 420 70" aria-hidden="true">
                  <path
                    id="wire-cyan"
                    d="M20 35 C120 5, 220 65, 400 35"
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="2.5"
                    strokeDasharray="420"
                    strokeDashoffset={420 * (1 - dropProgress)}
                  />
                  <path
                    id="wire-indigo"
                    d="M20 45 C140 70, 260 10, 400 45"
                    fill="none"
                    stroke="#818cf8"
                    strokeWidth="2"
                    strokeDasharray="420"
                    strokeDashoffset={420 * (1 - dropProgress)}
                  />
                  {dropProgress > 0.45 && (
                    <>
                      <circle r="3.5" fill="#7dd3fc">
                        <animateMotion dur="2.2s" repeatCount="indefinite" path="M20 35 C120 5, 220 65, 400 35" />
                      </circle>
                      <circle r="3" fill="#a5b4fc">
                        <animateMotion dur="2.8s" repeatCount="indefinite" path="M20 45 C140 70, 260 10, 400 45" />
                      </circle>
                    </>
                  )}
                </svg>
                <p className="canvas-caption">
                  {hoveredNode
                    ? [
                        { label: 'region (5)', detail: 'PK: r_regionkey · 5 world regions' },
                        { label: 'nation (25)', detail: 'PK: n_nationkey -> region' },
                        { label: 'customer (150K)', detail: 'PK: c_custkey -> nation' },
                        { label: 'orders (1.5M)', detail: 'PK: o_orderkey -> customer' },
                        { label: 'lineitem (6.0M)', detail: 'PK: l_orderkey, l_linenumber -> orders, part, supplier' },
                        { label: 'supplier (10K)', detail: 'PK: s_suppkey -> nation' },
                      ].find(n => n.label === hoveredNode)?.detail
                    : dropProgress > 0.75
                      ? '9 foreign-key paths mapped · Hover any table to inspect'
                      : 'Scanning tables, primary keys & relationships…'}
                </p>
              </div>
            </div>
          </section>

          {/* SCENE 3: LangGraph Backbone & Live Typing SQL */}
          <section
            className="scrolly-scene scene-langgraph"
            style={{
              opacity: opLanggraph,
              transform: `translateY(${(1 - segment(p, 0.41, 0.50)) * 36 - segment(p, 0.65, 0.73) * 36}px)`,
              pointerEvents: opLanggraph > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-grid shell">
              <div className="scene-copy">
                <p className="eyebrow"><Workflow size={14} /> 03 · LANGGRAPH BACKBONE</p>
                <h2>Multi-agent reasoning.<br /><em>Code written live.</em></h2>
                <p className="scene-lead">
                  Behind the scenes, Quarry DB&apos;s LangGraph state machine orchestrates specialized agents—planning joins, writing SQL, and executing in vectorized DuckDB.
                </p>
                <div className="lg-chain">
                  {LANGGRAPH_NODES.map((name, idx) => (
                    <span key={name} className={`lg-pill${idx < activeNodeCount ? ' is-lit' : ''}`}>
                      {idx < activeNodeCount && <Check size={11} />}
                      {name}
                    </span>
                  ))}
                </div>
              </div>

              <div
                className="live-code-card reactive-card"
                style={{ transform: `perspective(900px) rotateY(${mouse.x * 2.5}deg) rotateX(${-mouse.y * 2.5}deg)` }}
              >
                <div className="live-code-head">
                  <span><Terminal size={14} /> LANGGRAPH SQL SYNTHESIZER</span>
                  <span className="pipeline-badge"><Sparkles size={11} /> {sqlChars >= DEMO_SQL.length ? 'Verified' : 'Generating…'}</span>
                </div>
                <pre className="live-code-pre">
                  <code>{DEMO_SQL.slice(0, sqlChars)}</code>
                  <span className="prompt-caret" />
                </pre>
              </div>
            </div>
          </section>

          {/* SCENE 4: 4 Guardians & Results */}
          <section
            className="scrolly-scene scene-guardians"
            style={{
              opacity: opGuardians,
              transform: `translateY(${(1 - segment(p, 0.66, 0.74)) * 36 - segment(p, 0.84, 0.91) * 36}px)`,
              pointerEvents: opGuardians > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-grid shell">
              <div className="scene-copy">
                <p className="eyebrow"><ShieldCheck size={14} /> 04 · 4-GUARDIAN SAFETY &amp; OLAP RESULTS</p>
                <h2>Zero blind writes.<br /><em>Verified in seconds.</em></h2>
                <p className="scene-lead">
                  Every query passes AST inspection, zero-copy read locks, sandbox volume checks, and provenance verification before returning answers.
                </p>
                <div className="guard-checklist">
                  {[
                    'AST & Dialect Guardian · SQLGlot verified',
                    'Zero-Copy Read Guard · PRAGMA query_only=ON',
                    'Volume & HITL Guardian · Sandbox dry-run lock',
                    'Provenance Guardian · Grounded in live rows',
                  ].map((item, idx) => (
                    <div key={item} className={`guard-row${guardProgress > idx * 0.22 ? ' is-lit' : ''}`}>
                      <Lock size={14} />
                      <span>{item}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div
                className="olap-bars-card reactive-card"
                style={{ transform: `perspective(900px) rotateY(${mouse.x * 2.5}deg) rotateX(${-mouse.y * 2.5}deg)` }}
              >
                <div className="live-code-head">
                  <span>DUCKDB OLAP RESULT · 8.66M ROWS</span>
                  <span className="pipeline-badge">5.0s</span>
                </div>
                {[
                  { label: 'EUROPE · Customer#000092734', val: '$2,112,829', pct: 100 },
                  { label: 'MIDDLE EAST · Customer#000072274', val: '$2,018,376', pct: 95 },
                  { label: 'ASIA · Customer#000049357', val: '$2,002,299', pct: 94 },
                  { label: 'AFRICA · Customer#000088414', val: '$1,885,359', pct: 89 },
                ].map(bar => (
                  <div key={bar.label} className="olap-bar-item">
                    <div className="olap-bar-meta"><span>{bar.label}</span><strong>{bar.val}</strong></div>
                    <div className="olap-bar-track">
                      <span style={{ width: `${Math.round(bar.pct * guardProgress)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* SCENE 5: Launch */}
          <section
            className="scrolly-scene scene-launch"
            style={{
              opacity: opLaunch,
              transform: `translateY(${(1 - opLaunch) * 32}px) scale(${0.96 + opLaunch * 0.04})`,
              pointerEvents: opLaunch > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-center">
              <p className="eyebrow">05 · READY FOR YOUR DATA</p>
              <h2>Drop your databases.<br /><em>Ask better questions.</em></h2>
              <p className="scene-lead">Built by Anuj Kesharwani · SQLite, DuckDB OLAP &amp; Supabase PostgreSQL.</p>
              <div className="hero-actions movie-actions">
                <a className="button primary large" href="/workspace" onClick={e => open(e, false)}>Open workspace <ArrowUpRight size={19} /></a>
                <a className="button outline large" href="/workspace?sample=1" onClick={e => open(e, true)}>Try sample data <ArrowRight size={17} /></a>
              </div>
            </div>
          </section>

          {/* Bottom Timeline Scrubber */}
          <nav className="scrolly-timeline" aria-label="Story chapters">
            <span className="timeline-fill" style={{ width: `${Math.round(p * 100)}%` }} aria-hidden="true" />
            <button
              type="button"
              className={`timeline-play${autoPlay ? ' is-playing' : ''}`}
              aria-label={autoPlay ? 'Pause movie tour' : 'Play movie tour'}
              onClick={() => setAutoPlay(v => !v)}
            >
              {autoPlay ? <Pause size={12} /> : <Play size={12} />}
            </button>
            {CHAPTERS.map((ch, idx) => (
              <button
                key={ch.id}
                type="button"
                className={`timeline-step${idx === chapterIdx ? ' is-active' : ''}`}
                onClick={() => { setAutoPlay(false); jumpToProgress(ch.target); }}
              >
                {ch.label}
              </button>
            ))}
          </nav>
        </div>
      </div>
    </main>
  );
}
