import { useEffect, useRef } from 'react';

export function ParticleCanvas({ enabled = true, theme = 'night' }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!enabled) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId = 0;
    let width = 0;
    let height = 0;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pointer = { x: -9999, y: -9999, active: false };

    const count = Math.min(95, Math.max(42, Math.floor((window.innerWidth * window.innerHeight) / 18000)));
    const particles = Array.from({ length: count }, () => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      r: 0.7 + Math.random() * 1.45,
      vx: (Math.random() - 0.5) * 0.18,
      vy: -(0.1 + Math.random() * 0.28),
      alpha: 0.18 + Math.random() * 0.55,
      twinkle: Math.random() * Math.PI * 2,
      twinkleSpeed: 0.012 + Math.random() * 0.025,
      tint: Math.random(),
    }));

    function resize() {
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function onMove(event) {
      pointer.x = event.clientX;
      pointer.y = event.clientY;
      pointer.active = true;
    }

    function onLeave() {
      pointer.active = false;
    }

    resize();
    window.addEventListener('resize', resize);
    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerleave', onLeave);

    const isDark = theme === 'night';

    function frame() {
      ctx.clearRect(0, 0, width, height);
      for (const p of particles) {
        p.x += p.vx;
        p.y += p.vy;
        p.twinkle += p.twinkleSpeed;

        if (pointer.active) {
          const dx = p.x - pointer.x;
          const dy = p.y - pointer.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 130 && dist > 1) {
            const force = (130 - dist) / 130;
            p.x += (dx / dist) * force * 0.75;
            p.y += (dy / dist) * force * 0.75;
          }
        }

        if (p.y < -8) {
          p.y = height + 8;
          p.x = Math.random() * width;
        }
        if (p.x < -8) p.x = width + 8;
        if (p.x > width + 8) p.x = -8;

        const pulse = 0.55 + 0.45 * Math.sin(p.twinkle);
        const a = p.alpha * pulse * (isDark ? 0.85 : 0.45);
        if (isDark) {
          ctx.fillStyle = p.tint > 0.78
            ? `rgba(129, 140, 248, ${a})`
            : p.tint > 0.58
              ? `rgba(56, 189, 248, ${a})`
              : `rgba(255, 255, 255, ${a})`;
        } else {
          ctx.fillStyle = p.tint > 0.65
            ? `rgba(79, 70, 229, ${a})`
            : `rgba(15, 23, 42, ${a * 0.55})`;
        }
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fill();
      }
      animId = window.requestAnimationFrame(frame);
    }

    animId = window.requestAnimationFrame(frame);

    return () => {
      window.cancelAnimationFrame(animId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerleave', onLeave);
    };
  }, [enabled, theme]);

  if (!enabled) return null;
  return <canvas ref={canvasRef} className="ambient-particles" aria-hidden="true" />;
}
