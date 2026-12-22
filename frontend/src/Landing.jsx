import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight, ArrowUpRight, Check, ChevronDown, Code2, Database,
  FileSpreadsheet, Lock, Mail, Pause, Play, ShieldCheck, Sparkles, Terminal, Workflow,
} from 'lucide-react';

function GithubMark({ size = 16 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z" />
    </svg>
  );
}

function LinkedinMark({ size = 16 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77Z" />
    </svg>
  );
}
import { BrandLogo } from './BrandLogo.jsx';
import { SpaceshipFlight } from './SpaceshipFlight.jsx';

// Verified author links from repo metadata (paste your real email & LinkedIn URL anytime!)
const AUTHOR_CONTACTS = {
  github: 'https://github.com/Cdbrain108',
  repo: 'https://github.com/Cdbrain108/quarry-db',
  email: 'anujkeshari786@gmail.com',
  linkedin: 'https://www.linkedin.com/in/anuj-kesharwani-3a5245206/',
};

const PILOT_LINES = [
  "Hi! I'm Anuj Kesharwani",
  'Wanna build something interesting together?',
  "Let's connect! Click me",
];

const CHAPTERS = [
  { id: 'intro', label: '01 Intro', short: '01', name: 'Intro', start: 0.0, target: 0.0, midEnd: 0.15 },
  { id: 'discover', label: '02 Discover', short: '02', name: 'Drop', start: 0.15, target: 0.24, midEnd: 0.34 },
  { id: 'langgraph', label: '03 LangGraph', short: '03', name: 'Graph', start: 0.34, target: 0.43, midEnd: 0.52 },
  { id: 'guardians', label: '04 Guardians', short: '04', name: 'Guard', start: 0.52, target: 0.61, midEnd: 0.70 },
  { id: 'launch', label: '05 Launch', short: '05', name: 'Launch', start: 0.70, target: 0.79, midEnd: 0.87 },
  { id: 'about', label: '06 About', short: '06', name: 'About', start: 0.87, target: 0.96, midEnd: 1.01 },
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

export function Landing({ open, theme = 'night', particles = true }) {
  const trackRef = useRef(null);
  const targetPRef = useRef(0);
  const currentPRef = useRef(0);
  const speedRef = useRef(0);
  const [p, setP] = useState(0);
  const [warpFactor, setWarpFactor] = useState(0);
  const [mouse, setMouse] = useState({ x: 0, y: 0 });
  const [hoveredNode, setHoveredNode] = useState(null);
  const [autoPlay, setAutoPlay] = useState(false);
  const [scene5Beat, setScene5Beat] = useState(0); // 0=hidden, 1=nebula/space window, 2=station approaches, 3=text appears
  const [aboutArrived, setAboutArrived] = useState(false);
  const [pilotMsgIdx, setPilotMsgIdx] = useState(0);
  const [pilotTyped, setPilotTyped] = useState('');
  const [pilotOpen, setPilotOpen] = useState(false);
  const [pilotHop, setPilotHop] = useState(0);
  const [autoProgress, setAutoProgress] = useState({ discover: 0, langgraph: 0, guardians: 0 });
  const snapTimerRef = useRef(0);
  const autoAnimTimerRef = useRef(0);
  const autoAnimRafRef = useRef(0);
  const snappingRef = useRef(false);
  const userScrollingRef = useRef(false);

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
      speedRef.current = diff;
      if (Math.abs(diff) > 0.0005) {
        currentPRef.current += diff * 0.12;
        setP(currentPRef.current);
        setWarpFactor(diff);
        raf = window.requestAnimationFrame(tick);
      } else {
        currentPRef.current = targetPRef.current;
        speedRef.current = 0;
        setP(currentPRef.current);
        setWarpFactor(0);
        raf = 0;
      }
    };
    const scheduleSnap = () => {
      window.clearTimeout(snapTimerRef.current);
      if (snappingRef.current) return;
      snapTimerRef.current = window.setTimeout(() => {
        if (!userScrollingRef.current) return;
        const el = trackRef.current;
        if (!el) return;
        const cur = targetPRef.current;
        let nearest = CHAPTERS[0];
        let bestDist = Infinity;
        for (const ch of CHAPTERS) {
          const d = Math.abs(cur - ch.target);
          if (d < bestDist) {
            bestDist = d;
            nearest = ch;
          }
        }
        userScrollingRef.current = false;
        if (bestDist <= 0.012) return;
        snappingRef.current = true;
        const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight);
        window.scrollTo({ top: Math.round(el.offsetTop + nearest.target * maxScroll), behavior: 'smooth' });
        window.setTimeout(() => { snappingRef.current = false; }, 650);
      }, 1000);
    };
    const onScroll = () => {
      readTarget();
      if (!raf) raf = window.requestAnimationFrame(tick);
      if (!snappingRef.current) {
        userScrollingRef.current = true;
        scheduleSnap();
      }
    };
    readTarget();
    currentPRef.current = targetPRef.current;
    setP(currentPRef.current);
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      window.clearTimeout(snapTimerRef.current);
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
    window.clearTimeout(snapTimerRef.current);
    userScrollingRef.current = false;
    snappingRef.current = true;
    const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight);
    window.scrollTo({ top: Math.round(el.offsetTop + targetP * maxScroll), behavior: 'smooth' });
    window.setTimeout(() => { snappingRef.current = false; }, 650);
  };

  useEffect(() => {
    const onJump = event => {
      if (typeof event.detail === 'number') {
        setAutoPlay(false);
        jumpToProgress(event.detail);
      }
    };
    window.addEventListener('quarry:jump-chapter', onJump);
    return () => window.removeEventListener('quarry:jump-chapter', onJump);
  }, []);

  useEffect(() => {
    if (!autoPlay) return undefined;
    let raf = 0;
    let last = performance.now();
    const el = trackRef.current;
    if (!el) return undefined;
    let tourP = targetPRef.current >= 0.98 ? 0 : targetPRef.current;
    const step = now => {
      const dt = Math.min(0.05, Math.max(0.004, (now - last) / 1000));
      last = now;
      const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight);
      tourP = Math.min(1, tourP + dt * 0.068);
      targetPRef.current = tourP;
      const diff = tourP - currentPRef.current;
      speedRef.current = diff;
      currentPRef.current += diff * 0.25;
      setP(currentPRef.current);
      setWarpFactor(diff);
      window.scrollTo({ top: Math.round(el.offsetTop + tourP * maxScroll), behavior: 'instant' });
      if (tourP >= 1) {
        currentPRef.current = 1;
        speedRef.current = 0;
        setP(1);
        setWarpFactor(0);
        setAutoPlay(false);
        return;
      }
      raf = window.requestAnimationFrame(step);
    };
    const stopOnWheel = () => setAutoPlay(false);
    window.addEventListener('wheel', stopOnWheel, { passive: true, once: true });
    window.addEventListener('touchstart', stopOnWheel, { passive: true, once: true });
    raf = window.requestAnimationFrame(step);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('wheel', stopOnWheel);
      window.removeEventListener('touchstart', stopOnWheel);
    };
  }, [autoPlay]);

  // Active chapter index locked cleanly to exact transition midpoints
  let chapterIdx = 0;
  for (let i = 0; i < CHAPTERS.length; i += 1) {
    if (p >= CHAPTERS[i].start) chapterIdx = i;
  }

  // Auto-complete the current chapter's animation if the user pauses on it for 2+ seconds
  useEffect(() => {
    window.clearTimeout(autoAnimTimerRef.current);
    if (autoAnimRafRef.current) {
      window.cancelAnimationFrame(autoAnimRafRef.current);
      autoAnimRafRef.current = 0;
    }

    const chapterKey = chapterIdx === 1 ? 'discover' : chapterIdx === 2 ? 'langgraph' : chapterIdx === 3 ? 'guardians' : null;
    if (!chapterKey) {
      // Reset chapters far away so revisiting replays cleanly
      setAutoProgress(prev => (prev.discover || prev.langgraph || prev.guardians ? { discover: 0, langgraph: 0, guardians: 0 } : prev));
      return undefined;
    }

    // Clear other chapters' auto-completion when entering a new one
    setAutoProgress(prev => ({
      discover: chapterKey === 'discover' ? prev.discover : 0,
      langgraph: chapterKey === 'langgraph' ? prev.langgraph : 0,
      guardians: chapterKey === 'guardians' ? prev.guardians : 0,
    }));

    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const delayMs = reduced ? 0 : 2000;
    const durMs = chapterKey === 'langgraph' ? 1800 : 1200;

    autoAnimTimerRef.current = window.setTimeout(() => {
      if (reduced) {
        setAutoProgress(prev => ({ ...prev, [chapterKey]: 1 }));
        return;
      }
      const startTime = performance.now();
      const step = now => {
        const t = clamp01((now - startTime) / durMs);
        const eased = 1 - Math.pow(1 - t, 3);
        setAutoProgress(prev => (prev[chapterKey] >= eased ? prev : { ...prev, [chapterKey]: eased }));
        if (t < 1) {
          autoAnimRafRef.current = window.requestAnimationFrame(step);
        } else {
          autoAnimRafRef.current = 0;
        }
      };
      autoAnimRafRef.current = window.requestAnimationFrame(step);
    }, delayMs);

    return () => {
      window.clearTimeout(autoAnimTimerRef.current);
      if (autoAnimRafRef.current) {
        window.cancelAnimationFrame(autoAnimRafRef.current);
        autoAnimRafRef.current = 0;
      }
    };
  }, [chapterIdx]);

  // Non-overlapping chapter opacity windows (zero ghosted dual-chapter bleed)
  const opIntro = 1 - segment(p, 0.11, 0.15);
  const opDiscover = segment(p, 0.15, 0.19) * (1 - segment(p, 0.30, 0.34));
  const opLanggraph = segment(p, 0.34, 0.38) * (1 - segment(p, 0.48, 0.52));
  const opGuardians = segment(p, 0.52, 0.56) * (1 - segment(p, 0.66, 0.70));
  const opLaunch = segment(p, 0.70, 0.74) * (1 - segment(p, 0.83, 0.87));
  const opAbout = segment(p, 0.87, 0.91);

  const inScene5 = p >= 0.70 && p < 0.87;
  const inAbout = p >= 0.87;

  // Smooth fly-in arrival + typewriter greeting cycle for Chapter 06 About Me
  useEffect(() => {
    if (!inAbout) {
      setAboutArrived(false);
      setPilotOpen(false);
      setPilotTyped('');
      setPilotMsgIdx(0);
      return undefined;
    }
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setAboutArrived(true);
      setPilotTyped(PILOT_LINES[0]);
      return undefined;
    }
    const tArrive = window.setTimeout(() => setAboutArrived(true), 80);
    return () => window.clearTimeout(tArrive);
  }, [inAbout]);

  useEffect(() => {
    if (!inAbout || !aboutArrived || pilotOpen) return undefined;
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const full = PILOT_LINES[pilotMsgIdx];
    if (reduced) {
      setPilotTyped(full);
      return undefined;
    }
    let idx = 0;
    let typeTimer = 0;
    let nextTimer = 0;
    setPilotTyped('');
    const startTimer = window.setTimeout(() => {
      const step = () => {
        idx += 1;
        setPilotTyped(full.slice(0, idx));
        if (idx < full.length) {
          typeTimer = window.setTimeout(step, 34);
        } else {
          nextTimer = window.setTimeout(() => {
            setPilotMsgIdx(i => (i + 1) % PILOT_LINES.length);
          }, 2100);
        }
      };
      step();
    }, pilotMsgIdx === 0 ? 680 : 220);
    return () => {
      window.clearTimeout(startTimer);
      window.clearTimeout(typeTimer);
      window.clearTimeout(nextTimer);
    };
  }, [inAbout, aboutArrived, pilotMsgIdx, pilotOpen]);

  // Cinematic 3-beat Scene 05 sequence:
  // Beat 1: Pure nebula/space slide window opens (no text yet)
  // Beat 2: Rotating Endurance station / Gargantua advances close to the screen
  // Beat 3: Original headline, subtitle, and CTAs fade smoothly in over it
  useEffect(() => {
    if (!inScene5) {
      setScene5Beat(0);
      return undefined;
    }
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setScene5Beat(3);
      return undefined;
    }
    setScene5Beat(1);
    const t2 = window.setTimeout(() => setScene5Beat(2), 420);
    const t3 = window.setTimeout(() => setScene5Beat(3), 1250);
    return () => {
      window.clearTimeout(t2);
      window.clearTimeout(t3);
    };
  }, [inScene5]);

  // Scrubbed sub-animations inside each chapter, auto-completed cleanly after 2s dwell
  const dropProgress = Math.max(segment(p, 0.15, 0.25), autoProgress.discover);
  const lgProgress = Math.max(segment(p, 0.34, 0.45), autoProgress.langgraph);
  const sqlChars = Math.round(lgProgress * DEMO_SQL.length);
  const activeNodeCount = Math.min(LANGGRAPH_NODES.length, Math.ceil(lgProgress * LANGGRAPH_NODES.length));
  const guardProgress = Math.max(segment(p, 0.52, 0.62), autoProgress.guardians);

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
          <SpaceshipFlight
            progress={p}
            speedRef={speedRef}
            warpFactor={warpFactor}
            mouse={mouse}
            chapterIdx={chapterIdx}
            theme={theme}
            autoPlay={autoPlay}
            particles={particles}
            scene5Beat={scene5Beat}
          />

          {/* SCENE 1: Full-Screen Centered Movie Intro */}
          <section
            className="scrolly-scene scene-intro"
            style={{
              opacity: opIntro,
              visibility: opIntro > 0.005 ? 'visible' : 'hidden',
              transform: `translate3d(0, ${-segment(p, 0.11, 0.15) * 32}px, 0) scale(${1 - segment(p, 0.11, 0.15) * 0.03})`,
              pointerEvents: opIntro > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-center">
              <div className="movie-emblem is-visible"><BrandLogo size={60} animated /></div>
              <p className="eyebrow intro-reveal-1"><span className="signal-dot" /> QUARRY DB · AGENTIC DATABASE STUDIO</p>
              <h1 className="intro-reveal-1">Query across databases. <em>Verify every answer.</em></h1>
              <p className="scene-lead intro-reveal-2">
                Drop your SQLite, CSV, or Parquet files and scroll to watch LangGraph agents discover schemas, write checked SQL, and scan millions of rows in seconds.
              </p>
              <div className="hero-actions movie-actions intro-reveal-2">
                <a className="button primary large" href="/workspace" onClick={e => open(e, false)}>Open workspace <ArrowUpRight size={18} /></a>
                <a className="button outline large" href="/workspace?sample=1" onClick={e => open(e, true)}>Try sample data <ArrowRight size={17} /></a>
              </div>
            </div>
            <button type="button" className="swipe-up-cue is-visible" onClick={() => jumpToProgress(0.24)}>
              <span>Please swipe up</span>
              <ChevronDown size={17} className="swipe-chevron" />
            </button>
          </section>

          {/* SCENE 2: Drop Databases & Autonomous Discovery */}
          <section
            className="scrolly-scene scene-discover"
            style={{
              opacity: opDiscover,
              visibility: opDiscover > 0.005 ? 'visible' : 'hidden',
              transform: `translate3d(0, ${(1 - segment(p, 0.15, 0.19)) * 28 - segment(p, 0.30, 0.34) * 28}px, 0)`,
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
              visibility: opLanggraph > 0.005 ? 'visible' : 'hidden',
              transform: `translate3d(0, ${(1 - segment(p, 0.34, 0.38)) * 28 - segment(p, 0.48, 0.52) * 28}px, 0)`,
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
              visibility: opGuardians > 0.005 ? 'visible' : 'hidden',
              transform: `translate3d(0, ${(1 - segment(p, 0.52, 0.56)) * 28 - segment(p, 0.66, 0.70) * 28}px, 0)`,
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

          {/* SCENE 5: Launch — Text fades in cleanly ONLY after Nebula/Station reveal (Beat 3) */}
          <section
            className={`scrolly-scene scene-launch beat-${scene5Beat}`}
            style={{
              opacity: opLaunch > 0.01 && scene5Beat >= 3 ? opLaunch : 0,
              visibility: opLaunch > 0.005 && inScene5 ? 'visible' : 'hidden',
              transform: `translate3d(0, ${scene5Beat >= 3 ? 0 : 22}px, 0) scale(${scene5Beat >= 3 ? 1 : 0.97})`,
              pointerEvents: opLaunch > 0.25 && scene5Beat >= 3 ? 'auto' : 'none',
            }}
          >
            <div className="scene-center">
              <p className="eyebrow"><span className="signal-dot" /> 05 · READY FOR WARP</p>
              <h2>Drop your databases.<br /><em>Ask better questions.</em></h2>
              <p className="scene-lead">Built by Anuj Kesharwani · SQLite, DuckDB OLAP &amp; PostgreSQL / Supabase Tunnels.</p>
              <div className="hero-actions movie-actions">
                <a className="button primary large" href="/workspace" onClick={e => open(e, false)}>Open workspace <ArrowUpRight size={19} /></a>
                <a className="button outline large" href="/workspace?sample=1" onClick={e => open(e, true)}>Try sample data <ArrowRight size={17} /></a>
              </div>
              <p className="scene-launch-hint">
                {theme === 'day'
                  ? 'Open workspace to dock with Endurance in the nebula'
                  : 'Open workspace to approach Gargantua & enter the studio'}
              </p>
            </div>
          </section>

          {/* SCENE 6: About Me — Animated Cartoon Anuj waving "Hi!" from his spacecraft */}
          <section
            id="about"
            className="scrolly-scene scene-about"
            style={{
              opacity: opAbout,
              visibility: opAbout > 0.005 ? 'visible' : 'hidden',
              transform: `translate3d(0, ${(1 - opAbout) * 28}px, 0)`,
              pointerEvents: opAbout > 0.25 ? 'auto' : 'none',
            }}
          >
            <div className="scene-grid shell about-grid">
              <div className="scene-copy about-copy">
                <p className="eyebrow"><Sparkles size={14} /> 06 · ABOUT THE CREATOR</p>
                <h2>Hi, I&apos;m<br /><em>Anuj Kesharwani.</em></h2>
                <p className="about-role">AI Engineer · Portfolio Project — Quarry DB</p>
                <p className="scene-lead">
                  I designed and built Quarry DB end-to-end as my flagship AI engineering portfolio project — combining LangGraph multi-agent orchestration, SQLGlot AST verification, vectorized DuckDB OLAP, and human-in-the-loop safety across SQLite and PostgreSQL.
                </p>
                <div className="about-skills">
                  {['AI Engineer', 'LangGraph', 'Text-to-SQL', 'DuckDB OLAP', 'FastAPI', 'React'].map(skill => (
                    <span key={skill} className="about-skill-pill">{skill}</span>
                  ))}
                </div>
                <div className="about-contacts">
                  <a className="button primary" href={AUTHOR_CONTACTS.github} target="_blank" rel="noreferrer">
                    <GithubMark size={16} /> GitHub · Cdbrain108 <ArrowUpRight size={15} />
                  </a>
                  <a className="button outline" href={AUTHOR_CONTACTS.repo} target="_blank" rel="noreferrer">
                    <Code2 size={16} /> Quarry DB Repo
                  </a>
                  {AUTHOR_CONTACTS.email && (
                    <a className="button outline" href={`mailto:${AUTHOR_CONTACTS.email}`}>
                      <Mail size={16} /> {AUTHOR_CONTACTS.email}
                    </a>
                  )}
                  {AUTHOR_CONTACTS.linkedin && (
                    <a className="button outline" href={AUTHOR_CONTACTS.linkedin} target="_blank" rel="noreferrer">
                      <LinkedinMark size={16} /> LinkedIn <ArrowUpRight size={15} />
                    </a>
                  )}
                </div>
              </div>

              <div
                className={`about-mascot-stage${aboutArrived ? ' is-arrived' : ''}`}
                style={{ transform: `perspective(900px) rotateY(${mouse.x * 5}deg) rotateX(${-mouse.y * 4}deg)` }}
              >
                {aboutArrived && <span className="about-land-ring" aria-hidden="true" />}

                {pilotOpen ? (
                  <div className="about-connect-card" role="dialog" aria-label="Connect with Anuj Kesharwani">
                    <div className="about-connect-head">
                      <strong>Hi! Let&apos;s connect</strong>
                      <button type="button" className="about-connect-close" onClick={() => setPilotOpen(false)} aria-label="Close">×</button>
                    </div>
                    <p>Wanna build something interesting in AI, agents, or data systems together?</p>
                    <div className="about-connect-actions">
                      {AUTHOR_CONTACTS.linkedin ? (
                        <a className="button primary small" href={AUTHOR_CONTACTS.linkedin} target="_blank" rel="noreferrer">
                          <LinkedinMark size={14} /> LinkedIn <ArrowUpRight size={13} />
                        </a>
                      ) : (
                        <a className="button primary small" href={AUTHOR_CONTACTS.github} target="_blank" rel="noreferrer">
                          <GithubMark size={14} /> GitHub <ArrowUpRight size={13} />
                        </a>
                      )}
                      {AUTHOR_CONTACTS.email && (
                        <a className="button outline small" href={`mailto:${AUTHOR_CONTACTS.email}`}>
                          <Mail size={14} /> Email
                        </a>
                      )}
                      <a className="button outline small" href={AUTHOR_CONTACTS.repo} target="_blank" rel="noreferrer">
                        <Code2 size={14} /> Repo
                      </a>
                    </div>
                  </div>
                ) : (
                  <div className="about-speech-bubble" aria-live="polite">
                    <span>{pilotTyped || '\u00A0'}</span>
                    <span className="pilot-caret" aria-hidden="true" />
                  </div>
                )}

                <button
                  type="button"
                  className="about-mascot-btn"
                  onClick={() => {
                    setPilotHop(h => h + 1);
                    setPilotOpen(v => !v);
                  }}
                  aria-label="Click Anuj Kesharwani to say hi and connect"
                  title="Click to say hi & connect!"
                >
                  <div key={pilotHop} className={`about-mascot-hover${pilotHop > 0 ? ' is-hopping' : ''}`}>
                    <div className="about-mascot-glow" aria-hidden="true" />
                    <img
                      src="/anuj-pilot.png"
                      alt="Cartoon illustration of Anuj Kesharwani waving from a futuristic spacecraft"
                      className="about-mascot-img"
                      draggable="false"
                    />
                  </div>
                  <span className="about-click-hint">
                    {pilotOpen ? 'Click to minimize' : 'Click me to say hi & connect'}
                  </span>
                </button>
              </div>
            </div>
          </section>

          {/* Bottom Timeline Scrubber */}
          <nav className="scrolly-timeline" aria-label="Story chapters">
            <span className="timeline-progress-track" aria-hidden="true">
              <span className="timeline-fill" style={{ transform: `scaleX(${Math.max(0, Math.min(1, p))})` }} />
            </span>
            <button
              type="button"
              className={`timeline-play${autoPlay ? ' is-playing' : ''}`}
              aria-label={autoPlay ? 'Pause flight tour' : 'Play flight tour'}
              title={autoPlay ? 'Pause flight tour' : 'Auto-fly through all chapters'}
              onClick={() => {
                if (!autoPlay && p >= 0.98) {
                  const el = trackRef.current;
                  targetPRef.current = 0;
                  currentPRef.current = 0;
                  setP(0);
                  if (el) window.scrollTo({ top: el.offsetTop, behavior: 'instant' });
                }
                setAutoPlay(v => !v);
              }}
            >
              {autoPlay ? <Pause size={12} /> : <Play size={12} />}
            </button>
            {CHAPTERS.map((ch, idx) => (
              <button
                key={ch.id}
                type="button"
                className={`timeline-step${idx === chapterIdx ? ' is-active' : ''}`}
                onClick={() => jumpToProgress(ch.target)}
                aria-label={ch.label}
              >
                <span className="timeline-num">{ch.short}</span>
                <span className="timeline-txt">{ch.label.slice(3)}</span>
              </button>
            ))}
          </nav>
        </div>
      </div>
    </main>
  );
}
