import { useEffect, useRef, useState } from 'react';
import { Sparkles } from 'lucide-react';
import { Ufo3D } from './Ufo3D.jsx';

/**
 * Live HTML5 canvas particles:
 * - Night mode: Swirling amber-gold/cyan relativistic accretion vortex around Gargantua.
 * - Day mode: Sparkling colorful cosmic stardust drifting gently toward the Endurance hub.
 */
function SpaceVortexCanvas({ phase, theme }) {
  const canvasRef = useRef(null);
  const phaseRef = useRef(phase);
  phaseRef.current = phase;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return undefined;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;

    const isDay = theme === 'day';
    let raf = 0;
    let w = 0;
    let h = 0;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const particles = Array.from({ length: isDay ? 140 : 190 }, (_, i) => {
      const layer = i % 3;
      return {
        angle: Math.random() * Math.PI * 2,
        radius: isDay ? 0.08 + Math.random() * 0.44 : 0.14 + Math.random() * 0.34,
        speed: (0.004 + Math.random() * (isDay ? 0.009 : 0.016)) * (layer === 0 ? 1.35 : 0.9),
        size: isDay ? 0.9 + Math.random() * 2.2 : 0.8 + Math.random() * 2.0,
        tilt: layer === 2 ? -1 : 1,
        hue: Math.random(),
        alpha: 0.38 + Math.random() * 0.55,
      };
    });

    const stars = Array.from({ length: 100 }, () => ({
      a: Math.random() * Math.PI * 2,
      r: 0.24 + Math.random() * 0.58,
      s: 0.5 + Math.random() * 1.5,
      sp: 0.002 + Math.random() * 0.005,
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

    function draw() {
      ctx.clearRect(0, 0, w, h);
      const cx = w * 0.5;
      const cy = h * 0.49;
      const base = Math.min(w, h);
      const p = phaseRef.current;
      const warpMult = p === 'exit' ? 3.2 : p === 'plunge' ? 1.8 : p === 'approach' ? 1.25 : 1.0;

      for (const st of stars) {
        st.r -= st.sp * (p === 'exit' ? 2.6 : 0.32);
        if (st.r < 0.08) st.r = 0.72 + Math.random() * 0.16;
        const sx = cx + Math.cos(st.a) * st.r * base * 1.15;
        const sy = cy + Math.sin(st.a) * st.r * base * 0.85;
        ctx.fillStyle = isDay
          ? `rgba(255, 255, 255, ${Math.min(0.9, st.r * 0.9)})`
          : `rgba(226, 232, 240, ${Math.min(0.85, st.r)})`;
        ctx.beginPath();
        ctx.arc(sx, sy, st.s, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.save();
      ctx.translate(cx, cy);
      if (!isDay) ctx.rotate(-0.21);

      for (const pt of particles) {
        pt.angle += pt.speed * warpMult;
        if (p === 'exit') pt.radius = Math.max(0.05, pt.radius - 0.004);

        if (isDay) {
          const x = Math.cos(pt.angle) * pt.radius * base * 1.05;
          const y = Math.sin(pt.angle) * pt.radius * base * 0.92;
          const c = pt.hue > 0.72
            ? `rgba(56, 189, 248, ${pt.alpha})`
            : pt.hue > 0.46
              ? `rgba(192, 132, 252, ${pt.alpha})`
              : pt.hue > 0.22
                ? `rgba(244, 114, 182, ${pt.alpha * 0.9})`
                : `rgba(254, 240, 138, ${pt.alpha})`;
          ctx.fillStyle = c;
          ctx.beginPath();
          ctx.arc(x, y, pt.size, 0, Math.PI * 2);
          ctx.fill();
        } else {
          const rx = pt.radius * base * 1.32;
          const ry = pt.radius * base * (pt.tilt === -1 ? 0.86 : 0.21);
          const x = Math.cos(pt.angle) * rx;
          const y = Math.sin(pt.angle) * ry;
          const xPrev = Math.cos(pt.angle - pt.speed * 2.8 * warpMult) * rx;
          const yPrev = Math.sin(pt.angle - pt.speed * 2.8 * warpMult) * ry;
          const isLeft = x < -base * 0.05;
          const color = isLeft && pt.hue > 0.45
            ? `rgba(186, 230, 253, ${pt.alpha})`
            : pt.hue > 0.65
              ? `rgba(255, 247, 214, ${pt.alpha})`
              : pt.hue > 0.28
                ? `rgba(251, 191, 36, ${pt.alpha})`
                : `rgba(234, 88, 12, ${pt.alpha * 0.85})`;
          ctx.strokeStyle = color;
          ctx.lineWidth = pt.size;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(xPrev, yPrev);
          ctx.lineTo(x, y);
          ctx.stroke();
        }
      }

      ctx.restore();
      raf = window.requestAnimationFrame(draw);
    }

    raf = window.requestAnimationFrame(draw);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
    };
  }, [theme]);

  return <canvas ref={canvasRef} className="gargantua-canvas" aria-hidden="true" />;
}

/**
 * Dual-theme cinematic Workspace Entry Transition:
 * - Night theme: Interstellar Gargantua supermassive black hole approach.
 * - Day theme: Rotating Interstellar Endurance ring space station inside a colorful nebula!
 */
export function WorkspaceWarpOverlay({ activeKey, theme = 'night', isSample = false, onDone }) {
  const [phase, setPhase] = useState('enter');
  const isDay = theme === 'day';

  useEffect(() => {
    if (!activeKey) return undefined;
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      onDone?.();
      return undefined;
    }
    setPhase('enter');
    const tApproach = window.setTimeout(() => setPhase('approach'), 60);
    const tPlunge = window.setTimeout(() => setPhase('plunge'), 1080);
    const tExit = window.setTimeout(() => setPhase('exit'), 2060);
    const tDone = window.setTimeout(() => onDone?.(), 2740);

    const onKey = e => {
      if (e.key === 'Escape') onDone?.();
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.clearTimeout(tApproach);
      window.clearTimeout(tPlunge);
      window.clearTimeout(tExit);
      window.clearTimeout(tDone);
      window.removeEventListener('keydown', onKey);
    };
  }, [activeKey, onDone]);

  if (!activeKey) return null;

  return (
    <div
      className={`interstellar-overlay is-${phase}${isDay ? ' is-nebula-station' : ''}`}
      data-theme={theme}
      role="status"
      aria-live="polite"
      aria-label={isDay ? 'Docking with Endurance Station — entering Quarry DB Workspace' : 'Approaching Gargantua — entering Quarry DB Workspace'}
      onClick={() => onDone?.()}
    >
      {/* Theme-Aware Cosmic Backdrop */}
      {isDay ? (
        <div className="nebula-stage" aria-hidden="true">
          <img src="/nebula-space.jpg" alt="" className="nebula-full-img" draggable="false" />
          <div className="nebula-core-bloom" />
          <div className="endurance-3d-rig">
            <div className="endurance-spin-wrap">
              <img src="/endurance-station.png" alt="" className="endurance-full-img" draggable="false" />
              <div className="endurance-hub-beacon" />
              <div className="endurance-anamorphic-streak" />
            </div>
          </div>
        </div>
      ) : (
        <div className="gargantua-stage" aria-hidden="true">
          <img src="/gargantua-blackhole.jpg" alt="" className="gargantua-img" draggable="false" />
          <div className="gargantua-photon-ring" />
          <div className="gargantua-disk-sheen" />
        </div>
      )}

      {/* Live Vortex / Stardust Canvas */}
      <SpaceVortexCanvas phase={phase} theme={theme} />

      {/* Expanding Shock / Docking Rings */}
      <div className="warp-speed-ring bh-ring r1" aria-hidden="true" />
      <div className="warp-speed-ring bh-ring r2" aria-hidden="true" />

      {/* Night Theme only: Rotating Photorealistic UFO flying straight toward Gargantua's event horizon */}
      {!isDay && (
        <div className="interstellar-ufo-track">
          <Ufo3D
            width={236}
            theme="night"
            beamActive={phase === 'approach'}
            beamIntensity={0.28}
            tiltX={phase === 'plunge' ? 16 : 6}
            tiltY={phase === 'plunge' ? 24 : -14}
            rollDeg={phase === 'plunge' ? -22 : -10}
            spinSpeed={phase === 'plunge' ? 2.4 : phase === 'approach' ? 1.5 : 1.1}
            heatGlow={phase === 'plunge' ? 1 : phase === 'approach' ? 0.45 : 0.15}
          />
        </div>
      )}

      {/* Flash Dissolve into Live Studio */}
      <div className="gargantua-flash" aria-hidden="true" />

      {/* Telemetry Pill */}
      <div className="interstellar-caption">
        <Sparkles size={13} className="interstellar-spark" />
        <span>
          {phase === 'exit'
            ? 'Studio ready'
            : phase === 'plunge'
              ? isDay
                ? 'Docking at central hub…'
                : 'Crossing event horizon…'
              : isDay
                ? isSample
                  ? 'Approaching Endurance · Loading sample data…'
                  : 'Approaching Endurance · Entering Quarry DB Studio…'
                : isSample
                  ? 'Approaching Gargantua · Loading sample data…'
                  : 'Approaching Gargantua · Entering Quarry DB Studio…'}
        </span>
      </div>

      <span className="interstellar-skip">Click or press Esc to skip</span>
    </div>
  );
}
