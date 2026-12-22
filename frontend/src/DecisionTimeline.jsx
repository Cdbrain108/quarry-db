import { useState } from 'react';
import { CheckCircle2, ChevronDown, ChevronRight, GitCommitHorizontal, RotateCcw, ShieldAlert } from 'lucide-react';

const ACTION_COLOR = {
  validated: 'ok',
  done: 'ok',
  repair: 'warn',
  clarify: 'warn',
  reject: 'danger',
  failed: 'danger',
  abstain: 'muted',
  cancelled: 'muted',
  continue: 'accent',
  plan: 'accent',
};

/**
 * Redacted interactive decision timeline showing how Quarry DB interpreted,
 * verified, repaired, and executed a read request without exposing private payloads.
 */
export function DecisionTimeline({ events = [] }) {
  const [open, setOpen] = useState(false);
  if (!Array.isArray(events) || events.length === 0) return null;

  const maxMs = Math.max(1, ...events.map(ev => Number(ev.elapsed_ms) || 0));
  const repairCount = events.filter(ev => ev.action === 'repair' || ev.action === 'reject').length;

  return (
    <div className="decision-timeline-wrap">
      <button
        type="button"
        className="decision-timeline-toggle"
        onClick={() => setOpen(v => !v)}
        aria-expanded={open}
      >
        <GitCommitHorizontal size={13} />
        <span>Decision timeline · {events.length} stages</span>
        {repairCount > 0 && <span className="dt-pill is-warn">{repairCount} repair{repairCount === 1 ? '' : 's'}</span>}
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
      </button>

      {open && (
        <ol className="decision-timeline-list" aria-label="Redacted decision timeline">
          {events.map((ev, idx) => {
            const tone = ACTION_COLOR[ev.action] || 'accent';
            const ms = Math.max(0, Number(ev.elapsed_ms) || 0);
            const pct = Math.min(100, Math.round((ms / maxMs) * 100));
            return (
              <li key={`${ev.seq ?? idx}-${ev.stage}`} className={`dt-item tone-${tone}`}>
                <span className="dt-icon" aria-hidden="true">
                  {tone === 'ok' ? (
                    <CheckCircle2 size={12} />
                  ) : tone === 'warn' ? (
                    <RotateCcw size={12} />
                  ) : tone === 'danger' ? (
                    <ShieldAlert size={12} />
                  ) : (
                    <GitCommitHorizontal size={12} />
                  )}
                </span>
                <div className="dt-body">
                  <div className="dt-head">
                    <strong>{ev.stage}</strong>
                    <span className={`dt-badge tone-${tone}`}>{ev.action}</span>
                    {ev.sql_phase && <span className="dt-phase">{ev.sql_phase}</span>}
                    <span className="dt-ms">{ms}ms</span>
                  </div>
                  {ev.reason && <div className="dt-reason">{ev.reason}</div>}
                  {Array.isArray(ev.rules) && ev.rules.length > 0 && (
                    <div className="dt-rules">
                      {ev.rules.map((r, rIdx) => (
                        <span key={`${r.id}-${rIdx}`} className={`dt-rule v-${r.verdict || 'unknown'}`}>
                          {r.id} · {r.verdict}
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="dt-bar"><span style={{ width: `${Math.max(4, pct)}%` }} /></div>
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
