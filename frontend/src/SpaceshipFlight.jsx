import { useEffect, useRef, useState } from 'react';
import { Ufo3D } from './Ufo3D.jsx';

// Precision open-sky waypoints strictly above cards (Pages 2–4 only).
// Pages 1 (Intro), 5 (Launch), and 6 (About) have NO UFO in either theme!
const WAYPOINTS = [
  // [progress, x%, y%, rollDeg, scale]
  [0.14, 72, 11, -6, 0.78],
  [0.24, 72, 12, 5, 0.88],
  [0.36, 28, 12, -6, 0.86],
  [0.44, 28, 12, 4, 0.88],
  [0.57, 72, 12, 6, 0.88],
  [0.68, 72, 12, -4, 0.84],
];

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function sampleFlight(p) {
  const clamped = Math.max(0.14, Math.min(0.68, p));
  for (let i = 0; i < WAYPOINTS.length - 1; i += 1) {
    const a = WAYPOINTS[i];
    const b = WAYPOINTS[i + 1];
    if (clamped >= a[0] && clamped <= b[0]) {
      const span = b[0] - a[0] || 1;
      const t = (clamped - a[0]) / span;
      const e = t * t * (3 - 2 * t);
      return {
        x: lerp(a[1], b[1], e),
        y: lerp(a[2], b[2], e),
        roll: lerp(a[3], b[3], e),
        scale: lerp(a[4], b[4], e),
      };
    }
  }
  const last = WAYPOINTS[WAYPOINTS.length - 1];
  return { x: last[1], y: last[2], roll: last[3], scale: last[4] };
}

function WarpStarfield({ speedRef, theme, enabled = true }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !enabled) return undefined;
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return undefined;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;

    let raf = 0;
    let w = 0;
    let h = 0;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const stars = Array.from({ length: 130 }, () => ({
      x: (Math.random() - 0.5) * 2,
      y: (Math.random() - 0.5) * 2,
      z: Math.random() * 0.95 + 0.05,
      tint: Math.random(),
    }));

    function resize() {
      w = window.innerWidth;
      h = window.innerHeight;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    resize();
    window.addEventListener('resize', resize);
    const isDark = theme === 'night';

    function draw() {
      ctx.clearRect(0, 0, w, h);
      const cx = w * 0.5;
      const cy = h * 0.48;
      const boost = Math.min(1, Math.abs(speedRef.current) * 28);
      const dz = 0.0012 + boost * 0.017;

      for (const s of stars) {
        const prevZ = s.z;
        s.z -= dz;
        if (s.z <= 0.04) {
          s.x = (Math.random() - 0.5) * 2;
          s.y = (Math.random() - 0.5) * 2;
          s.z = 1;
          continue;
        }
        const sx = cx + (s.x / s.z) * (w * 0.48);
        const sy = cy + (s.y / s.z) * (h * 0.48);
        const px = cx + (s.x / prevZ) * (w * 0.48);
        const py = cy + (s.y / prevZ) * (h * 0.48);

        if (sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) continue;
        const depthAlpha = Math.min(1, (1 - s.z) * 1.15);
        const alpha = depthAlpha * (isDark ? 0.5 + boost * 0.45 : 0.16 + boost * 0.24);
        const stroke = isDark
          ? s.tint > 0.72
            ? `rgba(56, 189, 248, ${alpha})`
            : s.tint > 0.45
              ? `rgba(129, 140, 248, ${alpha})`
              : `rgba(241, 245, 249, ${alpha})`
          : s.tint > 0.62
            ? `rgba(79, 70, 229, ${alpha})`
            : `rgba(14, 165, 233, ${alpha})`;

        if (boost > 0.05) {
          ctx.strokeStyle = stroke;
          ctx.lineWidth = Math.max(0.85, (1 - s.z) * (1.8 + boost * 1.3));
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(sx, sy);
          ctx.stroke();
        } else {
          ctx.fillStyle = stroke;
          ctx.beginPath();
          ctx.arc(sx, sy, Math.max(0.7, (1 - s.z) * 1.8), 0, Math.PI * 2);
          ctx.fill();
        }
      }
      raf = window.requestAnimationFrame(draw);
    }

    raf = window.requestAnimationFrame(draw);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
    };
  }, [speedRef, theme, enabled]);

  if (!enabled) return null;
  return <canvas ref={canvasRef} className="warp-canvas" aria-hidden="true" />;
}

export function SpaceshipFlight({ progress, speedRef, warpFactor, mouse, chapterIdx, theme, autoPlay = false, particles = true, scene5Beat = 0 }) {
  // Hide UFO completely on Page 1 (Intro), Page 5 (Launch), and Page 6 (About) in BOTH Day and Night themes
  const hideUfo = chapterIdx === 0 || progress < 0.14 || chapterIdx >= 4 || scene5Beat >= 1;
  const flight = sampleFlight(progress);
  const offsetX = mouse.x * 1.2;
  const offsetY = mouse.y * 0.8;
  const velocityBank = Math.max(-10, Math.min(10, warpFactor * 52));
  const shieldActive = chapterIdx === 3;
  const beamActive = chapterIdx === 1;
  const beamIntensity = chapterIdx === 1 ? 0.34 : 0;
  const spinSpeed = 1.1 + Math.min(1.6, Math.abs(warpFactor) * 14);
  const mach = (1.0 + progress * 8.4 + Math.min(12, Math.abs(warpFactor) * 90)).toFixed(1);
  const sector = ['ORBIT-01', 'SCAN-02', 'GRAPH-03', 'SHIELD-04', 'WARP-05', 'PILOT-06'][chapterIdx] || 'ORBIT-01';

  // Scroll-reactive presence on Pages 2–5: warps in dynamically when scrolling up/down,
  // smoothly departs when the user stays still for ~1.65s.
  const [ufoState, setUfoState] = useState('hidden');
  const [flashKey, setFlashKey] = useState(0);
  const [exitDir, setExitDir] = useState(1);
  const lastScrollYRef = useRef(0);
  const idleTimerRef = useRef(0);
  const hideTimerRef = useRef(0);

  useEffect(() => {
    const clearTimers = () => {
      window.clearTimeout(idleTimerRef.current);
      window.clearTimeout(hideTimerRef.current);
    };

    const scheduleDepart = delayMs => {
      clearTimers();
      idleTimerRef.current = window.setTimeout(() => {
        setUfoState('leaving');
        hideTimerRef.current = window.setTimeout(() => {
          setUfoState('hidden');
        }, 620);
      }, delayMs);
    };

    if (hideUfo) {
      clearTimers();
      setUfoState('hidden');
      return clearTimers;
    }

    if (autoPlay) {
      clearTimers();
      setUfoState('visible');
      return clearTimers;
    }

    lastScrollYRef.current = window.scrollY || 0;
    setUfoState(prev => {
      if (prev !== 'visible') setFlashKey(k => k + 1);
      return 'visible';
    });
    scheduleDepart(1900);

    const onScroll = () => {
      const y = window.scrollY || 0;
      const dy = y - lastScrollYRef.current;
      if (Math.abs(dy) > 1) setExitDir(dy > 0 ? 1 : -1);
      lastScrollYRef.current = y;
      setUfoState(prev => {
        if (prev !== 'visible') setFlashKey(k => k + 1);
        return 'visible';
      });
      scheduleDepart(1650);
    };

    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      clearTimers();
    };
  }, [autoPlay, hideUfo]);

  return (
    <div className="spaceship-layer" aria-hidden="true">
      <WarpStarfield speedRef={speedRef} theme={theme} enabled={particles} />

      {/* Subtle Ambient Planet Horizon Rim */}
      <div className="planet-horizon" />

      {/* Scene 05 Slide Window: Pure Nebula -> Rotating Endurance Station approaches -> Text appears (Day) */}
      {theme === 'night' ? (
        <div className={`landing-blackhole-tease beat-${scene5Beat}`}>
          <img src="/gargantua-blackhole.jpg" alt="" draggable="false" />
          <div className="landing-blackhole-scrim" />
        </div>
      ) : (
        <div
          className={`landing-nebula-tease beat-${scene5Beat}`}
          style={{
            '--mx': mouse.x.toFixed(3),
            '--my': mouse.y.toFixed(3),
          }}
        >
          <img src="/nebula-space.jpg" alt="" className="landing-nebula-bg" draggable="false" />
          <div className="landing-nebula-core-glow" />
          <div className="landing-station-stage">
            <div className="landing-station-orbit">
              <img src="/endurance-station.png" alt="" className="landing-station-img" draggable="false" />
              <div className="landing-station-hub-flare" />
            </div>
          </div>
          <div className="landing-nebula-veil" />
        </div>
      )}

      {/* Scroll-Reactive Rotating UFO — hidden on Page 1 and Day Scene 05 */}
      {!hideUfo && (
        <div
          className={`ufo-flight-node state-${ufoState}${shieldActive ? ' has-shield' : ''}`}
          style={{
            left: `${flight.x + offsetX}%`,
            top: `${flight.y + offsetY}%`,
            '--exit-dir': exitDir,
            '--flight-scale': flight.scale,
          }}
        >
          {flashKey > 0 && <span key={flashKey} className="ufo-warp-pulse" />}
          <div className="ufo-flight-motion">
            <Ufo3D
              width={148}
              theme={theme}
              shieldActive={shieldActive}
              beamActive={beamActive}
              beamIntensity={beamIntensity}
              spinSpeed={spinSpeed}
              tiltX={-mouse.y * 5}
              tiltY={mouse.x * 8 + velocityBank * 0.3}
              rollDeg={flight.roll + velocityBank * 0.24}
              heatGlow={theme === 'night' && scene5Beat >= 2 ? 0.42 : 0}
            />
          </div>
        </div>
      )}

      {/* Top-Right Flight Telemetry Pill */}
      <div className="flight-hud" aria-hidden="true">
        <span className={`hud-dot${!hideUfo && ufoState === 'visible' ? ' is-live' : ' is-cloaked'}`} />
        <span>{sector}</span>
        <span className="hud-sep">|</span>
        <span>
          {chapterIdx === 5
            ? 'ANUJ · AI ENG'
            : scene5Beat >= 1
              ? theme === 'day'
                ? scene5Beat === 1 ? 'NEBULA' : scene5Beat === 2 ? 'STATION IN' : 'DOCK READY'
                : scene5Beat === 1 ? 'HORIZON' : scene5Beat === 2 ? 'GARGANTUA' : 'WARP READY'
              : hideUfo
                ? 'STANDBY'
                : ufoState === 'visible' ? `M ${mach}` : 'CLOAKED'}
        </span>
        <span className="hud-sep">|</span>
        <span>{Math.round(progress * 100)}%</span>
      </div>
    </div>
  );
}
