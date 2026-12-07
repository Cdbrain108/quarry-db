export function BrandLogo({ size = 32, animated = true }) {
  return (
    <span
      className={`quarry-logo${animated ? ' is-animated' : ''}`}
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 64 64" width={size} height={size} focusable="false">
        <defs>
          <linearGradient id="q-bg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#070d1d" />
            <stop offset="100%" stopColor="#0f1d3a" />
          </linearGradient>
          <linearGradient id="q-arc" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#38bdf8" />
            <stop offset="52%" stopColor="#818cf8" />
            <stop offset="100%" stopColor="#2dd4bf" />
          </linearGradient>
          <linearGradient id="q-core" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#e0f2fe" />
            <stop offset="100%" stopColor="#38bdf8" />
          </linearGradient>
        </defs>
        <rect x="3" y="3" width="58" height="58" rx="17" fill="url(#q-bg)" stroke="url(#q-arc)" strokeWidth="2.2" />
        {/* Constellation Quarry Ring + Precision Query Tail */}
        <circle cx="31" cy="31" r="15.5" fill="none" stroke="url(#q-arc)" strokeWidth="4.2" strokeDasharray="76 22" strokeLinecap="round" transform="rotate(-35 31 31)" />
        <path d="M37 37 L48 48" stroke="url(#q-core)" strokeWidth="4.4" strokeLinecap="round" />
        {/* Neural Spark Core */}
        <path d="M31 21.5 L33.6 28.4 L40.5 31 L33.6 33.6 L31 40.5 L28.4 33.6 L21.5 31 L28.4 28.4 Z" fill="url(#q-core)" />
        <circle className="q-orbital-dot" cx="46.5" cy="17.5" r="2.6" fill="#2dd4bf" />
      </svg>
    </span>
  );
}
