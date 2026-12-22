const ORBIT_PODS = Array.from({ length: 8 }, (_, i) => i);

/**
 * Photorealistic UFO spacecraft powered by Nano Banana render (/ufo-craft.png)
 * paired with visibly rotating 3D equatorial plasma light pods, sweeping rim
 * shimmer, continuous 3D parallax banking wobble, pulsing thruster core,
 * optional tractor beam, Guardian shield sphere, and relativistic flare.
 */
export function Ufo3D({
  width = 178,
  theme = 'night',
  shieldActive = false,
  beamActive = false,
  beamIntensity = 0.65,
  tiltX = 0,
  tiltY = 0,
  rollDeg = 0,
  heatGlow = 0,
  spinSpeed = 1,
  className = '',
}) {
  const height = Math.round(width * 0.45);
  const spinDur = `${Math.max(1.2, 3.2 / Math.max(0.4, spinSpeed)).toFixed(2)}s`;

  return (
    <div
      className={`ufo-craft-root${shieldActive ? ' has-shield' : ''}${beamActive ? ' has-beam' : ''} ${className}`.trim()}
      data-theme={theme}
      style={{
        '--ufo-w': `${width}px`,
        '--ufo-h': `${height}px`,
        '--ufo-beam-alpha': Math.max(0, Math.min(1, beamIntensity)).toFixed(2),
        '--ufo-heat': Math.max(0, Math.min(1, heatGlow)).toFixed(2),
        '--ufo-spin-dur': spinDur,
      }}
      aria-hidden="true"
    >
      {/* Volumetric Tractor Beam beneath anti-gravity core */}
      <div className="ufo-beam-wrap">
        <div className="ufo-beam-cone" />
        <div className="ufo-beam-core" />
        <span className="ufo-beam-ring r1" />
        <span className="ufo-beam-ring r2" />
      </div>

      {/* Guardian Shield Sphere (Chapter 04) */}
      <div className="ufo-shield-bubble" />

      {/* Grounding Cyan/Indigo Plasma Glow */}
      <div className="ufo-engine-glow" />

      {/* Warm Relativistic Black-Hole Rim Flare (during Gargantua approach) */}
      <div className="ufo-heat-flare" />

      {/* Dynamic 3D perspective banking & continuous rotational wobble */}
      <div
        className="ufo-tilt-frame"
        style={{
          transform: `perspective(900px) rotateX(${tiltX.toFixed(2)}deg) rotateY(${tiltY.toFixed(2)}deg) rotateZ(${rollDeg.toFixed(2)}deg)`,
        }}
      >
        <div className="ufo-hover-shell">
          {/* True 3D Spinning Equatorial Light Track (back half passes behind hull) */}
          <div className="ufo-orbit-plane is-back">
            <div className="ufo-orbit-rotor">
              <div className="ufo-orbit-track" />
              {ORBIT_PODS.map(i => (
                <span
                  key={i}
                  className={`ufo-pod${i % 2 === 0 ? ' is-cyan' : ' is-indigo'}`}
                  style={{
                    transform: `rotateZ(${i * 45}deg) translateY(calc(var(--ufo-w) * -0.505))`,
                  }}
                />
              ))}
            </div>
          </div>

          {/* Subtle Continuous 3D Axial Rocking around the Crisp Titanium Saucer */}
          <div className="ufo-rock-shell">
            <img
              src="/ufo-craft.png"
              alt=""
              className="ufo-craft-img"
              width={width}
              height={height}
              draggable="false"
              decoding="async"
            />
            {/* Continuous 360° Rim Shimmer Sweep matching rotation speed */}
            <div className="ufo-rim-shimmer" />
          </div>

          {/* True 3D Spinning Equatorial Light Track (front half sweeps across front rim!) */}
          <div className="ufo-orbit-plane is-front">
            <div className="ufo-orbit-rotor">
              <div className="ufo-orbit-track" />
              {ORBIT_PODS.map(i => (
                <span
                  key={i}
                  className={`ufo-pod${i % 2 === 0 ? ' is-cyan' : ' is-indigo'}`}
                  style={{
                    transform: `rotateZ(${i * 45}deg) translateY(calc(var(--ufo-w) * -0.505))`,
                  }}
                />
              ))}
            </div>
          </div>

          {/* Spinning underside anti-gravity turbine ring */}
          <div className="ufo-turbine-plane">
            <div className="ufo-turbine-ring" />
          </div>
        </div>
      </div>
    </div>
  );
}
