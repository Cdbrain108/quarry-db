import { memo, useEffect, useRef, useState } from 'react';
import {
  ArrowUp, BarChart3, Check, ChevronDown, ChevronUp, CircleHelp, Code2,
  Database, Maximize2, Minimize2, Paperclip, Plus, ShieldCheck, Sparkles, Table2, X,
} from 'lucide-react';
import { BrandLogo } from './BrandLogo.jsx';
import { DecisionTimeline } from './DecisionTimeline.jsx';
import { api } from './api.js';
import { DataGrid, SqlBlock } from './Explorer.jsx';
import { useWorkspaceLayer } from './workspaceNavigation.js';
import { useTurnActivity } from './useTurnActivity.js';

function InlineText({ text }) {
  return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g).map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
    return part;
  });
}

function TurnProgress({ progress, onCancel, cancelling, reconnecting }) {
  const elapsed = progress?.timings?.elapsed_ms;
  const stage = progress?.active_stage || 'Request queued';
  const heading = reconnecting ? 'Reconnecting to Quarry' : cancelling ? 'Stopping request' : stage;
  const detail = reconnecting ? 'Waiting for the server to confirm the current status.'
    : cancelling ? 'Cancellation requested. Waiting for confirmation.' : 'Quarry · In progress';
  return (
    <div className="aurora-thinking-card">
      <div className="aurora-status-wrap" role="status" aria-atomic="true">
        <span className="aurora-core-orb" aria-hidden="true" />
        <div><strong>{heading}</strong><p className="aurora-stage-label">{detail}</p></div>
      </div>
      <div className="aurora-top-actions">
        {Number.isFinite(elapsed) && <span className="aurora-timer">{Math.floor(elapsed / 1000)}s</span>}
        {onCancel && (
          <button type="button" className="aurora-cancel-btn" onClick={onCancel} disabled={cancelling} aria-label="Cancel active turn">
            <X size={12} aria-hidden="true" /> {cancelling ? 'Stopping…' : 'Cancel'}
          </button>
        )}
      </div>
    </div>
  );
}

function TelemetrySummary({ timings, counters, stopReason }) {
  const timingEntries = Object.entries(timings || {}).filter(([, v]) => typeof v === 'number');
  const counterEntries = Object.entries(counters || {}).filter(([, v]) => v != null);
  if (!timingEntries.length && !counterEntries.length && !stopReason) return null;

  return (
    <details className="run-activity telemetry-summary">
      <summary>
        Telemetry
        {timings?.total_active_ms != null ? ` · ${(timings.total_active_ms / 1000).toFixed(2)}s` : ''}
        {stopReason ? ` · ${stopReason}` : ''}
      </summary>
      <div className="telemetry-grid">
        {stopReason && (
          <div className="telemetry-block">
            <small>Stop reason</small>
            <span>{stopReason}</span>
          </div>
        )}
        {counterEntries.length > 0 && (
          <div className="telemetry-block">
            <small>Counters</small>
            <span>{counterEntries.map(([k, v]) => `${k}: ${v}`).join(' · ')}</span>
          </div>
        )}
        {timingEntries.length > 0 && (
          <div className="telemetry-block">
            <small>Stage timings (ms)</small>
            <span>{timingEntries.map(([k, v]) => `${k}: ${Math.round(v)}ms`).join(' · ')}</span>
          </div>
        )}
      </div>
    </details>
  );
}

const Message = memo(function Message({ message, sessionId, lastRun }) {
  const assistant = message.role === 'assistant';
  const matchingRun = message.run_id && message.run_id === lastRun?.run_id ? lastRun : null;
  const [expanded, setExpanded] = useState(false);
  const [loaded, setLoaded] = useState(null);
  const [loadError, setLoadError] = useState('');
  const run = loaded || matchingRun;
  useEffect(() => {
    if (!expanded || run) return;
    const controller = new AbortController();
    api(`/session/runs/${message.run_id}`, { id: sessionId, signal: controller.signal, timeoutMs: 10000 })
      .then(value => { if (!controller.signal.aborted) setLoaded(value); })
      .catch(error => { if (!controller.signal.aborted) setLoadError(error.message); });
    return () => controller.abort();
  }, [expanded, run, sessionId, message.run_id]);
  const execStatus = message.execution_status || matchingRun?.execution_status;
  const isNeedsClarify = message.stop_reason === 'clarification_needed';
  const isDeadlineTimeout = message.stop_reason === 'budget_deadline';
  const isAbstained = execStatus === 'cannot_answer' && !isNeedsClarify && !isDeadlineTimeout;
  const isWarming = message.stop_reason === 'snapshot_warming';
  const isZeroRow = execStatus === 'zero_row_success';
  const isTruncated = execStatus === 'truncated_preview';
  const isCancelled = execStatus === 'cancelled' || message.status === 'cancelled';
  const isExecutionFailed = !isCancelled && !isAbstained && !isNeedsClarify && (isDeadlineTimeout || execStatus === 'execution_failed' || message.status === 'failed');

  const fullSets = run?.result_sets?.filter(rs => rs.columns?.length) ?? [];
  const previews = message.result_previews ?? fullSets.map(rs => ({ ...rs, rows: rs.rows.slice(0, 6) }));
  const rawSets = expanded && run ? fullSets : previews;

  return (
    <article
      className={`dock-msg ${message.role}${isExecutionFailed ? ' failed' : ''}${isAbstained ? ' is-abstained' : ''}`}
      aria-label={assistant ? 'Quarry message' : 'Your message'}
    >
      <span className="dock-msg-avatar">
        {assistant ? <BrandLogo size={20} animated={false} /> : <span>You</span>}
      </span>
      <div className="dock-msg-body">
        <div className="dock-msg-meta">
          <strong>{assistant ? 'Quarry' : 'You'}</strong>
          {message.guardian_report && message.status === 'done' && !isExecutionFailed && (
            <span className="msg-guardian-pill">
              <ShieldCheck size={11} /> 4 Guardians verified
            </span>
          )}
          {isWarming && <span className="exec-status-pill is-truncated">Preparing analytics</span>}
          {isNeedsClarify && !isWarming && <span className="exec-status-pill is-truncated">Needs clarification</span>}
          {isAbstained && !isWarming && <span className="exec-status-pill is-abstain">Cannot answer from this data</span>}
          {isCancelled && <span className="exec-status-pill">Cancelled</span>}
          {isExecutionFailed && !isWarming && <span className="exec-status-pill is-failed">{message.stop_reason === 'budget_deadline' ? 'Time limit reached' : 'Request failed'}</span>}
          {execStatus === 'partial_success' && <span className="exec-status-pill is-truncated">Partially completed</span>}
          {isZeroRow && <span className="exec-status-pill is-zero">0 rows matched</span>}
          {isTruncated && <span className="exec-status-pill is-truncated">Truncated preview</span>}
          {message.status === 'done' && !isZeroRow && !isTruncated && execStatus === 'done' && <span className="exec-status-pill">Finished</span>}
        </div>
        <p className="dock-msg-text">{assistant ? <InlineText text={message.text} /> : message.text}</p>
        {rawSets.map((rs, idx) => {
          const count = rs.row_count ?? rs.rows.length;
          return (
            <div key={`${rs.name || 'res'}-${idx}`} className="dock-inline-result">
              <div className="dock-inline-result-head">
                <span>
                  {rawSets.length > 1 ? `${rs.name || `Result ${idx + 1}`} · ` : expanded ? 'Full result ' : 'Result preview '}
                  ({count} {count === 1 ? 'row' : 'rows'})
                  {rs.rows.length < count ? ` · Showing first ${rs.rows.length}` : ''}
                  {rs.execution_status === 'zero_row_success' ? ' · 0 rows matched' : ''}
                  {rs.truncated ? ' · Preview limit reached' : ''}
                </span>
                {idx === 0 && (
                  <div className="dock-inline-actions">
                    <button type="button" className="micro-link" aria-expanded={expanded} onClick={() => {
                      setLoadError('');
                      setExpanded(open => !open);
                    }}>
                      <Code2 size={12} /> {expanded ? 'Close full view' : 'Full view'}
                    </button>
                  </div>
                )}
              </div>
              {idx === 0 && expanded && !run && <p role="status">{loadError || 'Loading this result…'}</p>}
              <DataGrid data={rs} label={rs.name || `Query result ${idx + 1}`} animateCells />
            </div>
          );
        })}
        {message.sql?.length ? (
          <details className="message-sql">
            <summary>{message.status === 'done' ? 'SQL used' : 'Inspect draft SQL'}</summary>
            <SqlBlock statements={message.sql} />
          </details>
        ) : null}
        {message.warnings?.map((warning, index) => <p className="notice" key={index}>{warning}</p>)}
      </div>
    </article>
  );
});

function Review({ pending, onDecision, disabled }) {
  const [feedback, setFeedback] = useState('');
  const volumeGuard = pending.guardian_report?.volume_guardian;
  return (
    <section className="review-card" aria-labelledby="review-title">
      <span className="review-label">
        <ShieldCheck size={15} /> {pending.backend === 'postgres' ? 'ROLLBACK PREVIEW' : 'GUARDIAN HITL CHECK'}
        {pending.revision != null && ` · REV ${pending.revision + 1}`}
        {pending.plan_hash && ` · #${pending.plan_hash.slice(0, 8)}`}
      </span>
      <h3 id="review-title">Review before applying</h3>
      <p className="muted">Target database: <strong>{pending.database}</strong></p>
      {volumeGuard?.status === 'escalated' && (
        <p className="guardian-escalate-note">
          Volume Guardian: {volumeGuard.detail}
        </p>
      )}
      {pending.actions.length > 0 && <ul>{pending.actions.map((action, index) => <li key={index}>{action}</li>)}</ul>}
      {pending.statements.length > 0 && <SqlBlock statements={pending.statements} />}
      {pending.effects.length > 0 && <ul>{pending.effects.map((effect, index) => <li key={index}>{effect}</li>)}</ul>}
      {pending.warnings.map((warning, index) => <p className="notice" key={index}>{warning}</p>)}
      <p className="muted">{pending.warning}</p>
      <label>
        Revision feedback <span className="muted">(optional)</span>
        <textarea
          rows="2"
          maxLength={4000}
          value={feedback}
          onChange={event => setFeedback(event.target.value)}
          placeholder="Tell Quarry what to change"
          disabled={disabled}
        />
      </label>
      <div className="review-actions">
        <button type="button" className="button primary" disabled={disabled} onClick={() => onDecision('approve')}>
          <Check size={15} /> Approve
        </button>
        <button type="button" className="button outline" disabled={disabled} onClick={() => onDecision('reject', feedback)}>
          Revise plan
        </button>
        <button type="button" className="button text-button" disabled={disabled} onClick={() => onDecision('cancel')}>
          Cancel
        </button>
      </div>
    </section>
  );
}

export function Conversation({
  session,
  catalogDatabases,
  selectedContext,
  onToggleTableCheck,
  onToggleDbCheck,
  onClearSelection,
  onSelectActiveDb,
  disabled,
  onTurn,
  onTurnSettled,
  onConnectionIssue,
  onUpload,
  onSample,
  composerRefExternal,
  prefillRequest,
}) {
  const draftKey = session?.id && `quarry-draft:${session.id}`;
  const [draft, setDraft] = useState(() => {
    try { return (draftKey && sessionStorage.getItem(draftKey)) || ''; } catch { return ''; }
  });
  useEffect(() => {
    if (!draftKey) return;
    try {
      if (draft) sessionStorage.setItem(draftKey, draft);
      else sessionStorage.removeItem(draftKey);
    } catch { /* Drafts still work when browser storage is unavailable. */ }
  }, [draftKey, draft]);
  const [clarifyReply, setClarifyReply] = useState('');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [tallDrawer, setTallDrawer] = useState(false);
  const [scopeOpen, setScopeOpen] = useState(false);
  const log = useRef(null);
  const composer = useRef(null);
  const clarifyInput = useRef(null);
  const scopeRef = useRef(null);
  const scopeTrigger = useRef(null);

  const pending = session?.pending;
  const clarificationId = pending?.type === 'clarify' ? pending.id : null;
  const confirming = pending?.type === 'confirm';
  const messages = session?.messages ?? [];
  const busy = !!session?.busy;
  const turnProgress = useTurnActivity(session, onTurnSettled, onConnectionIssue);
  const activity = turnProgress.activity?.activity ?? [];
  const sqlite = session?.backend !== 'postgres';
  const activeDb = session?.active_db;
  const hasConversation = messages.length > 0 || !!pending || busy;
  useWorkspaceLayer(drawerOpen && hasConversation, () => {
    setDrawerOpen(false);
    composer.current?.focus({ preventScroll: true });
  });
  useWorkspaceLayer(scopeOpen, () => {
    setScopeOpen(false);
    scopeTrigger.current?.focus({ preventScroll: true });
  });

  const selectedEntries = [];
  let totalSelectedTables = 0;
  for (const [dbName, tables] of Object.entries(selectedContext)) {
    const dbMeta = catalogDatabases.find(d => d.name === dbName);
    const totalInDb = dbMeta?.relations?.length ?? 0;
    totalSelectedTables += tables.length;
    if (tables.length === 0 || (totalInDb > 3 && tables.length === totalInDb)) {
      selectedEntries.push({ kind: 'db', db: dbName, count: tables.length });
    } else {
      for (const tbl of tables) {
        selectedEntries.push({ kind: 'table', db: dbName, table: tbl });
      }
    }
  }
  const selectedTableCount = totalSelectedTables;

  useEffect(() => {
    if (composerRefExternal) composerRefExternal.current = composer.current;
  }, [composerRefExternal]);

  useEffect(() => {
    if (!prefillRequest?.text) return;
    setDraft(prefillRequest.text);
    setDrawerOpen(true);
    setScopeOpen(false);
    window.setTimeout(() => composer.current?.focus({ preventScroll: true }), 40);
  }, [prefillRequest]);

  useEffect(() => {
    if (busy || pending) setDrawerOpen(true);
  }, [busy, pending]);

  useEffect(() => {
    if (messages.length > 0 && drawerOpen && log.current) {
      log.current.scrollTop = log.current.scrollHeight;
    }
  }, [messages.length, busy, pending?.id, drawerOpen]);

  useEffect(() => {
    setClarifyReply('');
  }, [clarificationId]);

  useEffect(() => {
    if (clarificationId && drawerOpen && !disabled) {
      clarifyInput.current?.focus({ preventScroll: true });
    }
  }, [clarificationId, drawerOpen, disabled]);

  useEffect(() => {
    const el = composer.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }, [draft]);

  useEffect(() => {
    if (!scopeOpen) return;
    function onOutside(event) {
      if (scopeRef.current && !scopeRef.current.contains(event.target)) {
        setScopeOpen(false);
      }
    }
    document.addEventListener('mousedown', onOutside);
    return () => document.removeEventListener('mousedown', onOutside);
  }, [scopeOpen]);

  async function send(event) {
    event?.preventDefault();
    const text = draft.trim();
    if (!text || disabled) return;
    setDrawerOpen(true);
    setScopeOpen(false);
    if (confirming) {
      const ok = await onTurn(text, 'discuss');
      if (ok) setDraft('');
      return;
    }
    if (await onTurn(text)) setDraft('');
  }

  async function sendClarify(event) {
    event?.preventDefault();
    const answer = clarifyReply.trim();
    if (!answer || disabled) return;
    if (await onTurn(answer)) setClarifyReply('');
  }

  function runQuickPrompt(promptText) {
    setDrawerOpen(true);
    setScopeOpen(false);
    onTurn(promptText);
  }

  const firstTable = selectedEntries.find(e => e.kind === 'table');
  const selectedNamesForHint = selectedEntries.map(e => (e.kind === 'table' ? e.table : `${e.db} (${e.count || 'all'})`));
  const suggestions = firstTable
    ? [
        { label: `Summarize ${selectedTableCount > 1 ? 'selected tables' : firstTable.table}`, prompt: `Summarize the key insights from ${selectedEntries.filter(e => e.kind === 'table').map(e => e.table).join(', ')}` },
        { label: `Top 10 rows of ${firstTable.table}`, prompt: `Show the first 10 rows from ${firstTable.table}` },
        { label: 'Show tables', prompt: 'Show tables' },
      ]
    : [
        { label: 'Show tables', prompt: 'Show tables' },
        ...(sqlite ? [{ label: 'List databases', prompt: 'List my databases' }] : []),
        ...(sqlite && !activeDb ? [{ label: 'Try sample data', action: onSample }] : []),
      ];

  const placeholderText = confirming
    ? 'Ask about the pending plan (e.g. affected rows), or click Approve / Revise / Cancel above…'
    : pending
      ? 'Reply to Quarry’s question…'
      : selectedEntries.length > 0
        ? `Ask about ${selectedNamesForHint.slice(0, 3).join(', ')}${selectedNamesForHint.length > 3 ? ` +${selectedNamesForHint.length - 3} more` : ''}…`
        : activeDb ? `Ask about ${activeDb}…` : 'Ask Quarry about your data…';

  return (
    <aside className={`chat-dock${drawerOpen && hasConversation ? ' is-open' : ''}${tallDrawer ? ' is-tall' : ''}`} aria-label="AI Assistant">
      {drawerOpen && hasConversation && (
        <div className="chat-drawer">
          <div className="drawer-header">
            <div className="drawer-title">
              <span className={`drawer-orb${busy ? ' is-busy' : ''}`} aria-hidden="true" />
              <strong>Quarry Assistant</strong>
              {activeDb && <span className="drawer-db-tag">{activeDb}</span>}
              <span className="drawer-count">{messages.length} {messages.length === 1 ? 'msg' : 'msgs'}</span>
            </div>
            <div className="drawer-controls">
              <button
                type="button"
                className="icon-button"
                title={tallDrawer ? 'Compact height' : 'Expand taller'}
                aria-label={tallDrawer ? 'Compact height' : 'Expand taller'}
                onClick={() => setTallDrawer(v => !v)}
              >
                {tallDrawer ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              </button>
              <button
                type="button"
                className="icon-button"
                title="Minimize chat drawer"
                aria-label="Minimize chat drawer"
                onClick={() => setDrawerOpen(false)}
              >
                <ChevronDown size={16} />
              </button>
            </div>
          </div>

          <div className="drawer-transcript" ref={log}>
            <div className="drawer-messages" role="log" aria-label="Conversation messages" aria-relevant="additions">
              {messages.map((message, index) => (
                <Message
                  key={message.run_id || `${session?.id}-${index}-${message.text.slice(0, 24)}`}
                  message={message}
                  sessionId={session?.id}
                  lastRun={session?.last_run}
                />
              ))}
            </div>

            {pending?.type === 'clarify' && (() => {
              const opts = [];
              for (const q of pending.questions || []) {
                const m = q.match(/Available(?:\s+databases)?:\s*([^.\n]+)/i);
                if (m) {
                  for (const item of m[1].split(',')) {
                    const clean = item.trim().replace(/^[`"']+|[`"']+$/g, '');
                    if (clean && !opts.some(opt => opt.value === clean)) opts.push({ value: clean, label: clean });
                  }
                }
              }
              const choices = pending.choices?.length ? pending.choices : opts;
              return (
                <section className="clarification clarify-card" aria-labelledby="clarify-title">
                  <span className="review-label"><CircleHelp size={15} aria-hidden="true" /> PAUSED</span>
                  <h3 id="clarify-title">Waiting for your answer</h3>
                  <ul id="clarify-questions">{pending.questions.map((q, i) => <li key={i}><InlineText text={q} /></li>)}</ul>
                  {choices.length > 0 && (
                    <div className="suggestions" style={{ marginTop: '0.5rem', marginBottom: '0.5rem' }}>
                      {choices.map(opt => (
                        <button key={opt.value} type="button" className="chip" disabled={disabled} onClick={() => onTurn(opt.value)}>
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  )}
                  <form onSubmit={sendClarify}>
                    <label htmlFor="clarify-answer">
                      Your answer
                      <textarea
                        id="clarify-answer"
                        aria-describedby="clarify-questions"
                        ref={clarifyInput}
                        rows="2"
                        maxLength={4000}
                        value={clarifyReply}
                        disabled={disabled}
                        placeholder="Type your answer…"
                        onChange={event => setClarifyReply(event.target.value)}
                        onKeyDown={event => {
                          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                            sendClarify(event);
                          }
                        }}
                      />
                    </label>
                    <div className="review-actions">
                      <button type="submit" className="button primary" disabled={disabled || !clarifyReply.trim()}>
                        Send answer
                      </button>
                      <button type="button" className="button text-button" disabled={disabled} onClick={() => onTurn('', 'cancel')}>
                        Cancel request
                      </button>
                    </div>
                  </form>
                </section>
              );
            })()}

            {confirming && (
              <Review
                key={pending.id}
                pending={pending}
                onDecision={(decision, feedback = '') => onTurn(feedback, decision)}
                disabled={disabled}
              />
            )}

            {busy && (
              <TurnProgress
                progress={turnProgress.activity}
                onCancel={session?.busy ? turnProgress.cancel : undefined}
                cancelling={turnProgress.cancelling || turnProgress.activity?.stop_reason === 'cancelled'}
                reconnecting={turnProgress.reconnecting}
              />
            )}

            {!busy && activity.length > 0 && (
              <details className="run-activity">
                <summary>Run activity ({activity.length} events)</summary>
                <ol>{activity.map((stage, i) => <li key={i}>{stage}</li>)}</ol>
              </details>
            )}

            {!busy && (
              <>
                <DecisionTimeline
                  events={(() => {
                    const okRun = session?.last_run;
                    const badRun = session?.last_failed_run;
                    const displayed = badRun && (!okRun || (badRun.timestamp || 0) >= (okRun.timestamp || 0)) ? badRun : okRun;
                    return displayed?.decision_timeline || [];
                  })()}
                />
                <TelemetrySummary
                  timings={session?.timings || session?.last_run?.timings}
                  counters={session?.counters || session?.last_run?.counters}
                  stopReason={session?.stop_reason}
                />
              </>
            )}
          </div>
        </div>
      )}

      {/* Dynamic-Island Floating Prompt Box */}
      <div
        className={`prompt-box${busy ? ' is-busy' : ''}${draft.trim() ? ' is-typing' : ''}${scopeOpen ? ' is-scope-open' : ''}${pending || confirming ? ' is-pending' : ''}`}
      >
        <div className="prompt-aurora-bg" aria-hidden="true" />
        <div className="prompt-context-strip" ref={scopeRef}>
          <span className="ctx-badge-source" title="Active target database">
            <Database size={12} />
            <span>{activeDb || 'Auto-Discover'}</span>
            <small>{sqlite ? 'SQLite' : (session?.pg_tunnel?.label || 'PostgreSQL')}</small>
          </span>

          <div className="ctx-selected-pills" aria-label="Selected databases and tables in consideration">
            {selectedEntries.length === 0 ? (
              <span className="ctx-auto-chip">
                <Sparkles size={11} /> Auto-discover across all databases
              </span>
            ) : (
              selectedEntries.map(entry => (
                <span
                  key={entry.kind === 'table' ? `${entry.db}.${entry.table}` : entry.db}
                  className="ctx-selected-chip"
                >
                  <Table2 size={11} />
                  <span>
                    {entry.kind === 'table'
                      ? (entry.db === activeDb ? entry.table : `${entry.db}.${entry.table}`)
                      : `${entry.db} (${entry.count ? `all ${entry.count}` : 'all'})`}
                  </span>
                  <button
                    type="button"
                    aria-label={`Remove ${entry.table || entry.db} from consideration`}
                    onClick={() => {
                      if (entry.kind === 'table') onToggleTableCheck(entry.db, entry.table);
                      else onToggleDbCheck(entry.db, []);
                    }}
                  >
                    <X size={11} />
                  </button>
                </span>
              ))
            )}
          </div>

          <div className="ctx-strip-actions">
            {selectedEntries.length > 0 && (
              <button type="button" className="ctx-clear-btn" onClick={onClearSelection}>Clear</button>
            )}
            <button
              type="button"
              className={`ctx-add-btn${scopeOpen ? ' is-open' : ''}`}
              ref={scopeTrigger}
              onClick={() => setScopeOpen(o => !o)}
              aria-expanded={scopeOpen}
            >
              <Plus size={12} /> Scope
            </button>
          </div>

          {scopeOpen && (
            <div className="scope-popover" role="dialog" aria-label="Select databases and tables for consideration">
              <div className="scope-popover-head">
                <strong>Select context (leave empty for Auto-Discover)</strong>
                <button type="button" className="icon-button" onClick={() => setScopeOpen(false)} aria-label="Close scope picker">
                  <X size={14} />
                </button>
              </div>
              {catalogDatabases.length === 0 ? (
                <p className="muted scope-empty">No databases available yet.</p>
              ) : (
                <div className="scope-popover-body">
                  {catalogDatabases.map(db => {
                    const checkedInDb = selectedContext[db.name] ?? [];
                    const dbChecked = db.name in selectedContext;
                    return (
                      <div key={db.name} className="scope-db-group">
                        <div className="scope-db-row">
                          <button
                            type="button"
                            className={`check-box${dbChecked ? ' is-checked' : ''}`}
                            onClick={() => onToggleDbCheck(db.name, db.relations.map(r => r.name))}
                            aria-pressed={dbChecked}
                          >
                            {dbChecked && <Check size={10} strokeWidth={3} />}
                          </button>
                          <button type="button" className="scope-db-name" onClick={() => onSelectActiveDb(db.name)}>
                            <Database size={12} /> {db.name}
                          </button>
                          <small>{checkedInDb.length}/{db.relations.length}</small>
                        </div>
                        {db.relations.length > 0 && (
                          <div className="scope-tables-wrap">
                            {db.relations.map(rel => {
                              const tblChecked = checkedInDb.includes(rel.name);
                              return (
                                <button
                                  key={rel.name}
                                  type="button"
                                  className={`scope-tbl-chip${tblChecked ? ' is-checked' : ''}`}
                                  onClick={() => onToggleTableCheck(db.name, rel.name)}
                                  aria-pressed={tblChecked}
                                >
                                  {tblChecked && <Check size={10} strokeWidth={3} />}
                                  <span>{rel.name}</span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        {!hasConversation && !draft.trim() && (
          <div className="prompt-suggestions">
            {suggestions.map(item => (
              <button
                key={item.label}
                type="button"
                className="suggestion-chip"
                disabled={disabled}
                onClick={() => (item.action ? item.action() : runQuickPrompt(item.prompt))}
              >
                <Sparkles size={12} />
                <span>{item.label}</span>
              </button>
            ))}
          </div>
        )}

        <form className="prompt-form" onSubmit={send}>
          <label className="sr-only" htmlFor="workspace-prompt">
            {pending?.type === 'clarify' ? 'Reply to the question' : 'Ask Quarry about your databases'}
          </label>
          <div className="prompt-input-wrap">
            <textarea
              id="workspace-prompt"
              ref={composer}
              rows="1"
              maxLength={4000}
              value={draft}
              disabled={disabled}
              onChange={event => setDraft(event.target.value)}
              placeholder={placeholderText}
              onKeyDown={event => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  send(event);
                }
              }}
            />
          </div>

          <div className="prompt-toolbar">
            <div className="prompt-toolbar-left">
              <button
                type="button"
                className="prompt-tool-btn"
                aria-label="Import data files"
                title="Import .db, CSV, Parquet, Excel, or JSON"
                disabled={disabled || !!pending}
                onClick={onUpload}
              >
                <Paperclip size={15} />
              </button>

              {hasConversation && !drawerOpen && (
                <button type="button" className="drawer-reopen-pill" onClick={() => setDrawerOpen(true)}>
                  <ChevronUp size={13} />
                  <span>{pending ? 'Input needed' : busy ? 'View progress' : `Chat (${messages.length})`}</span>
                </button>
              )}
            </div>

            <div className="prompt-toolbar-right">
              <span className="prompt-hint">
                <ShieldCheck size={12} />
                <span>4 Guardians</span>
              </span>
              <button
                className={`prompt-send-btn${busy ? ' is-busy' : ''}`}
                aria-label="Send message"
                title="Send message"
                disabled={disabled || !draft.trim()}
              >
                {busy ? <span className="orbit-loader tiny" aria-hidden="true" /> : <ArrowUp size={17} strokeWidth={2.4} />}
              </button>
            </div>
          </div>
        </form>
      </div>
    </aside>
  );
}
