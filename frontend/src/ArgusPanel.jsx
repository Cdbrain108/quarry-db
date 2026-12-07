import { Activity, AlertTriangle, BarChart3, CheckCircle2, Sparkles, TrendingUp } from 'lucide-react';

function BarChartSvg({ chart }) {
  const items = chart.items ?? [];
  if (!items.length) return null;
  const maxVal = Math.max(1, ...items.map(i => Math.abs(i.value)));

  return (
    <div className="argus-chart-card">
      <div className="argus-chart-head">
        <strong>{chart.title}</strong>
        <span>{chart.y_label}</span>
      </div>
      <div className="argus-bars">
        {items.map((item, idx) => {
          const pct = Math.max(4, Math.round((Math.abs(item.value) / maxVal) * 100));
          return (
            <div className="argus-bar-row" key={`${item.label}-${idx}`} style={{ '--delay': `${idx * 45}ms` }}>
              <span className="argus-bar-label" title={item.label}>{item.label}</span>
              <span className="argus-bar-track">
                <span className="argus-bar-fill" style={{ width: `${pct}%` }} />
              </span>
              <strong className="argus-bar-val">{item.value.toLocaleString()}</strong>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function LineChartSvg({ chart }) {
  const items = chart.items ?? [];
  if (items.length < 2) return null;
  const w = 420;
  const h = 150;
  const pad = 18;
  const vals = items.map(i => i.value);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = maxV - minV || 1;
  const pts = items.map((item, idx) => {
    const x = pad + (idx / (items.length - 1)) * (w - pad * 2);
    const y = h - pad - ((item.value - minV) / span) * (h - pad * 2);
    return { x, y, label: item.label, value: item.value };
  });
  const pathD = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');

  return (
    <div className="argus-chart-card">
      <div className="argus-chart-head">
        <strong>{chart.title}</strong>
        <span>{items.length} points</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="argus-svg-chart" role="img" aria-label={chart.title}>
        <defs>
          <linearGradient id={`line-${chart.id}`} x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#60a5fa" />
            <stop offset="100%" stopColor="#38bdf8" />
          </linearGradient>
        </defs>
        <path d={pathD} fill="none" stroke={`url(#line-${chart.id})`} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        {pts.map((p, idx) => (
          <circle key={idx} cx={p.x} cy={p.y} r="3.4" fill="#38bdf8">
            <title>{`${p.label}: ${p.value}`}</title>
          </circle>
        ))}
      </svg>
      <div className="argus-axis-labels">
        <span>{items[0].label}</span>
        <span>{items[items.length - 1].label}</span>
      </div>
    </div>
  );
}

function ScatterChartSvg({ chart }) {
  const points = chart.points ?? [];
  if (points.length < 2) return null;
  const w = 420;
  const h = 150;
  const pad = 18;
  const xs = points.map(p => p.x);
  const ys = points.map(p => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  return (
    <div className="argus-chart-card">
      <div className="argus-chart-head">
        <strong>{chart.title}</strong>
        <span>{points.length} pts</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="argus-svg-chart" role="img" aria-label={chart.title}>
        {points.map((pt, idx) => {
          const cx = pad + ((pt.x - minX) / spanX) * (w - pad * 2);
          const cy = h - pad - ((pt.y - minY) / spanY) * (h - pad * 2);
          return (
            <circle key={idx} cx={cx} cy={cy} r="3.5" fill="rgba(96, 165, 250, 0.8)">
              <title>{`(${pt.x}, ${pt.y})`}</title>
            </circle>
          );
        })}
      </svg>
      <div className="argus-axis-labels">
        <span>{chart.x_label}: {minX} → {maxX}</span>
        <span>{chart.y_label}: {minY} → {maxY}</span>
      </div>
    </div>
  );
}

export function ArgusPanel({ report, loading, onRunAnalyze, onAskArgus, hasResult }) {
  if (loading) {
    return (
      <div className="canvas-loading" role="status">
        <span className="orbit-loader" aria-hidden="true" />
        <p>Argus AI Analyst is profiling distributions, health & correlations…</p>
      </div>
    );
  }

  if (!report) {
    return (
      <div className="canvas-empty">
        <div className="canvas-empty-icon"><BarChart3 size={28} /></div>
        <h3>Argus AI Analyst</h3>
        <p>
          Run any SQL query (single-table or cross-database) and feed the resultant dataset into Argus for automated EDA, health scoring, anomaly detection, and grounded Q&A.
        </p>
        {hasResult && (
          <div className="canvas-empty-actions">
            <button type="button" className="button primary" onClick={onRunAnalyze}>
              <Sparkles size={15} /> Analyze latest SQL result
            </button>
          </div>
        )}
      </div>
    );
  }

  const health = report.health ?? { score: 0, missing_pct: 0, duplicate_rows: 0, outliers: 0, constant_cols: 0 };

  return (
    <div className="argus-stage">
      <div className="argus-hero-card">
        <div className="argus-score-ring" style={{ '--score': health.score }}>
          <div className="argus-score-inner">
            <strong>{health.score}</strong>
            <small>Health</small>
          </div>
        </div>
        <div className="argus-hero-copy">
          <span className="eyebrow"><Sparkles size={12} /> ARGUS AI ANALYST · DETERMINISTIC + GROUNDED</span>
          <h2>{report.headline || report.title}</h2>
          <p>{report.narrative}</p>
          <div className="argus-kpi-row">
            <span className="argus-kpi"><Activity size={13} /> <strong>{report.rows?.toLocaleString()}</strong> rows</span>
            <span className="argus-kpi"><BarChart3 size={13} /> <strong>{report.columns_count}</strong> columns</span>
            <span className="argus-kpi"><CheckCircle2 size={13} /> <strong>{health.missing_pct}%</strong> missing</span>
            <span className="argus-kpi"><AlertTriangle size={13} /> <strong>{health.outliers}</strong> outliers</span>
          </div>
        </div>
        <div className="argus-hero-actions">
          <button type="button" className="button primary" onClick={onAskArgus}>
            <Sparkles size={14} /> Ask Argus follow-up
          </button>
          <button type="button" className="button outline" onClick={onRunAnalyze}>
            Re-run profile
          </button>
        </div>
      </div>

      {report.charts?.length > 0 && (
        <div className="argus-charts-grid">
          {report.charts.map(chart => (
            chart.type === 'line'
              ? <LineChartSvg key={chart.id} chart={chart} />
              : chart.type === 'scatter'
                ? <ScatterChartSvg key={chart.id} chart={chart} />
                : <BarChartSvg key={chart.id} chart={chart} />
          ))}
        </div>
      )}

      <div className="argus-details-grid">
        <section className="argus-section-card">
          <h3><TrendingUp size={15} /> Grounded Findings & Correlations</h3>
          <ul className="argus-insights-list">
            {(report.insights ?? []).map((item, idx) => <li key={idx}>{item}</li>)}
          </ul>
          {report.correlations?.length > 0 && (
            <div className="argus-corr-list">
              {report.correlations.map((c, idx) => (
                <span key={idx} className="argus-corr-pill">
                  {c.col_a} ↔ {c.col_b} <strong>r = {c.r}</strong> ({c.strength})
                </span>
              ))}
            </div>
          )}
        </section>

        <section className="argus-section-card">
          <h3>Column Intelligence</h3>
          <div className="argus-col-table-wrap">
            <table className="argus-col-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Type</th>
                  <th>Unique</th>
                  <th>Missing</th>
                  <th>Summary</th>
                </tr>
              </thead>
              <tbody>
                {(report.columns ?? []).map(col => (
                  <tr key={col.name}>
                    <td><strong>{col.name}</strong></td>
                    <td><code>{col.logical_type}</code></td>
                    <td>{col.unique}</td>
                    <td>{col.missing_pct}%</td>
                    <td>
                      {col.mean !== undefined
                        ? `mean ${col.mean} · [${col.min}..${col.max}]`
                        : col.top_values?.length
                          ? col.top_values.slice(0, 2).map(t => `${t.value} (${t.count})`).join(', ')
                          : col.min ? `${col.min} → ${col.max}` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
