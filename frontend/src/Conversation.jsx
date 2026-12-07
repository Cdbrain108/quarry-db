import { useEffect, useRef, useState } from 'react';
import {
  ArrowUp, BarChart3, Check, ChevronDown, ChevronUp, CircleHelp, Code2,
  Database, Maximize2, Minimize2, Paperclip, Plus, ShieldCheck, Sparkles, Table2, X,
} from 'lucide-react';
import { BrandLogo } from './BrandLogo.jsx';
import { DataGrid, SqlBlock } from './Explorer.jsx';

function InlineText({ text }) {
  return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g).map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
    return part;
  });
}

function AuroraThinkingCard({ activity, argusLoading, lastUserQuestion }) {
  const [elapsed, setElapsed] = useState(0);
  const isAnalytical = argusLoading || /\b(analy[sz]e|analysis|pattern|trend|outlier|correlat|insight|summariz|distribution|anomal|health|eda)\b/i.test(lastUserQuestion || '');
  const currentStage = argusLoading
    ? 'Argus AI Analyst is working on your dataset'
    : (activity.at(-1) || (isAnalytical ? 'Argus AI Analyst is working on your request' : 'Understanding your request'));

  useEffect(() => {
    const start = performance.now();
    const timer = window.setInterval(() => {
      setElapsed(((performance.now() - start) / 1000).toFixed(1));
    }, 100);
    return () => window.clearInterval(timer);
  }, []);

  const lowerLog = activity.join(' ').toLowerCase();
  const milestones = [
    { key: 'schema', label: 'Schema & Scope', done: /schema|discover|plan|sql|guardian|execut|prepar|result/.test(lowerLog) },
    { key: 'plan', label: 'Plan & SQL', done: /sql|guardian|execut|result/.test(lowerLog) },
    { key: 'guard', label: '4 Guardians', done: /guardian|execut|result/.test(lowerLog) },
    { key: 'run', label: 'Execute', done: /execut|result/.test(lowerLog) },
  ];

  return (
    <div className="aurora-thinking-card" role="status" aria-live="polite">
      <div className="aurora-ribbons" aria-hidden="true">
        <span className="aurora-ribbon r1" />
        <span className="aurora-ribbon r2" />
        <span className="aurora-ribbon r3" />
      </div>
      <div className="aurora-content">
        <div className="aurora-top">
          <div className="aurora-status-wrap">
            <span className="aurora-core-orb" aria-hidden="true" />
            <strong>{isAnalytical ? 'Argus AI Analyst is working…' : 'Thinking & Generating'}</strong>
          </div>
          <span className="aurora-timer">{elapsed}s</span>
        </div>
        <p className="aurora-stage-label">{currentStage}…</p>
        {!argusLoading && (
          <div className="aurora-milestones">
            {milestones.map((m, idx) => {
              const prevDone = idx === 0 || milestones[idx - 1].done;
              const active = !m.done && prevDone;
              return (
                <span key={m.key} className={`aurora-step${m.done ? ' is-done' : active ? ' is-active' : ''}`}>
                  {m.done ? <Check size={10} strokeWidth={3} /> : <span className="aurora-step-dot" />}
                  <span>{m.label}</span>
                </span>
              );
            })}
          </div>
        )}
        <div className="aurora-sweep-track" aria-hidden="true"><span className="aurora-sweep-bar" /></div>
      </div>
    </div>
  );
}

function Message({ message, isLatestAssistant, lastRun, onOpenResults, onAnalyzeWithArgus }) {
  const assistant = message.role === 'assistant';
  const sameRunSql = Boolean(
    message.sql?.length &&
    lastRun?.sql?.length &&
    message.sql.length === lastRun.sql.length &&
    message.sql.every((stmt, idx) => stmt === lastRun.sql[idx])
  );
  const showInlineGrid = isLatestAssistant && sameRunSql && lastRun?.result?.columns?.length > 0 && lastRun?.status === 'done';
  const compactResult = showInlineGrid
    ? { ...lastRun.result, rows: lastRun.result.rows.slice(0, 6), truncated: lastRun.result.rows.length > 6 || lastRun.result.truncated }
    : null;

  return (
    <article
      className={`dock-msg ${message.role}${message.status === 'failed' ? ' failed' : ''}${message.argus ? ' is-argus' : ''}`}
      aria-label={assistant ? (message.argus ? 'Argus AI message' : 'Quarry message') : 'Your message'}
    >
      <span className="dock-msg-avatar">
        {assistant ? (message.argus ? <BarChart3 size={14} /> : <BrandLogo size={20} animated={false} />) : <span>You</span>}
      </span>
      <div className="dock-msg-body">
        <div className="dock-msg-meta">
          <strong>{assistant ? (message.argus ? 'Argus AI Analyst' : 'Quarry') : 'You'}</strong>
          {message.guardian_report && (
            <span className="msg-guardian-pill">
              <ShieldCheck size={11} /> 4 Guardians verified
            </span>
          )}
        </div>
        <p className="dock-msg-text">{assistant ? <InlineText text={message.text} /> : message.text}</p>
        {compactResult && (
          <div className="dock-inline-result">
            <div className="dock-inline-result-head">
              <span>Result preview ({lastRun.result.rows.length} rows)</span>
              <div className="dock-inline-actions">
                <button type="button" className="micro-link" onClick={onOpenResults}>
                  <Code2 size={12} /> Full view
                </button>
              </div>
            </div>
            <DataGrid data={compactResult} label="Compact query result" animateCells />
          </div>
        )}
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
}

function Review({ pending, onDecision, disabled }) {
  const [feedback, setFeedback] = useState('');
  const volumeGuard = pending.guardian_report?.volume_guardian;
  return (
    <section className="review-card" aria-labelledby="review-title">
      <span className="review-label">
        <ShieldCheck size={15} /> {pending.backend === 'postgres' ? 'ROLLBACK PREVIEW' : 'GUARDIAN HITL CHECK'}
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
  chatMode,
  onChatModeChange,
  argusLoading,
  onTurn,
  onAskArgus,
  onAnalyzeWithArgus,
  onUpload,
  onSample,
  onOpenResults,
  composerRefExternal,
}) {
  const [draft, setDraft] = useState('');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [tallDrawer, setTallDrawer] = useState(false);
  const [scopeOpen, setScopeOpen] = useState(false);
  const log = useRef(null);
  const composer = useRef(null);
  const scopeRef = useRef(null);

  const pending = session?.pending;
  const confirming = pending?.type === 'confirm';
  const messages = session?.messages ?? [];
  const busy = !!session?.busy || argusLoading;
  const activity = session?.activity ?? [];
  const sqlite = session?.backend !== 'postgres';
  const activeDb = session?.active_db;
  const hasResult = !!session?.last_run?.result?.columns?.length;
  const hasConversation = messages.length > 0 || !!pending || busy;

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
    if (busy || pending) setDrawerOpen(true);
  }, [busy, pending]);

  useEffect(() => {
    if (messages.length > 0 && drawerOpen && log.current) {
      log.current.scrollTop = log.current.scrollHeight;
    }
  }, [messages.length, busy, pending?.id, drawerOpen]);

  useEffect(() => {
    if (pending?.type === 'clarify') composer.current?.focus({ preventScroll: true });
  }, [pending]);

  useEffect(() => {
    const el = composer.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }, [draft]);

  useEffect(() => {
    function onOutside(event) {
      if (scopeRef.current && !scopeRef.current.contains(event.target)) {
        setScopeOpen(false);
      }
    }
    document.addEventListener('mousedown', onOutside);
    return () => document.removeEventListener('mousedown', onOutside);
  }, []);

  async function send(event) {
    event?.preventDefault();
    const text = draft.trim();
    if (!text || disabled || argusLoading) return;
    setDrawerOpen(true);
    setScopeOpen(false);
    if (confirming) {
      let ok = false;
      if (/^(?:y|yes|yep|yeah|ok|okay|sure|approve|approved|confirm|proceed|go ahead|apply|run it)[.! ]*$/i.test(text)) {
        ok = await onTurn('', 'approve');
      } else if (/^(?:n|no|nope|cancel|stop|abort|reject|don't|dont)[.! ]*$/i.test(text)) {
        ok = await onTurn('', 'cancel');
      } else {
        ok = await onTurn(text, 'revise');
      }
      if (ok) setDraft('');
      return;
    }
    if (await onTurn(text)) setDraft('');
  }

  function runQuickPrompt(promptText) {
    setDrawerOpen(true);
    setScopeOpen(false);
    onTurn(promptText);
  }

  const latestAssistantIdx = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'assistant') return i;
    }
    return -1;
  })();

  const firstTable = selectedEntries.find(e => e.kind === 'table');
  const selectedNamesForHint = selectedEntries.map(e => (e.kind === 'table' ? e.table : `${e.db} (${e.count || 'all'})`));
  const suggestions = chatMode === 'argus'
    ? [
        { label: 'Explain key findings', prompt: 'Explain the key findings in this result' },
        { label: 'Compare top vs bottom rows', prompt: 'Compare the top and bottom rows in this result' },
        { label: 'Summarize totals & averages', prompt: 'Summarize the totals and averages across columns' },
      ]
    : firstTable
      ? [
          { label: `Summarize ${selectedTableCount > 1 ? 'selected tables' : firstTable.table}`, prompt: `Summarize the key insights from ${selectedEntries.filter(e => e.kind === 'table').map(e => e.table).join(', ')}` },
          { label: `Top 10 rows of ${firstTable.table}`, prompt: `Show the first 10 rows from ${firstTable.table}` },
          { label: 'Show tables', prompt: 'Show tables' },
        ]
      : [
          { label: 'Show tables', prompt: 'Show tables' },
          ...(sqlite ? [{ label: 'List databases', prompt: 'List my databases' }] : []),
          ...(activeDb && catalogDatabases.some(d => d.name === 'tpch_sf1')
            ? [{ label: 'Top customers by order count', prompt: 'Show top 10 customers by number of orders and total order value' }]
            : activeDb !== 'retail_demo' && sqlite
              ? [{ label: 'Try sample data', action: onSample }]
              : []),
        ];

  const staticPlaceholder = confirming
    ? "Type 'approve' to apply, 'cancel' to abort, or write revision feedback…"
    : pending
      ? 'Reply to Quarry’s question…'
      : selectedEntries.length > 0
        ? `Ask about ${selectedNamesForHint.slice(0, 3).join(', ')}${selectedNamesForHint.length > 3 ? ` +${selectedNamesForHint.length - 3} more` : ''}…`
        : null;

  const [typedHint, setTypedHint] = useState('Ask anything across your data…');
  const [hintFading, setHintFading] = useState(false);
  const activeCatalogDb = catalogDatabases.find(d => d.name === activeDb) || catalogDatabases[0] || null;
  const activeTableNames = (activeCatalogDb?.relations || activeCatalogDb?.tables || [])
    .map(r => (typeof r === 'string' ? r : r.name))
    .filter(Boolean);
  const dynamicPhrasesKey = `${activeDb || ''}|${activeTableNames.slice(0, 4).join(',')}`;

  useEffect(() => {
    if (staticPlaceholder || draft) return undefined;
    const phrases = activeDb && activeTableNames.length > 0
      ? [
          `Ask anything about ${activeDb}…`,
          `Explain ${activeDb} (${activeTableNames.length} tables)…`,
          `Explore ${activeTableNames[0]} data…`,
          ...(activeTableNames[1]
            ? [`How do ${activeTableNames[0]} & ${activeTableNames[1]} relate?`.slice(0, 36)]
            : []),
          'Query millions of rows naturally…',
        ]
      : [
          'Ask anything across your data…',
          'Upload a .db, CSV, or Parquet file…',
          'Query any database in plain English…',
        ];
    let pIdx = 0;
    let cIdx = 0;
    let timer = 0;
    setHintFading(false);
    setTypedHint('');

    const typeNext = () => {
      const target = phrases[pIdx];
      cIdx += 1;
      setTypedHint(target.slice(0, cIdx));
      if (cIdx >= target.length) {
        timer = window.setTimeout(() => {
          setHintFading(true);
          timer = window.setTimeout(() => {
            pIdx = (pIdx + 1) % phrases.length;
            cIdx = 0;
            setTypedHint('');
            setHintFading(false);
            timer = window.setTimeout(typeNext, 120);
          }, 260);
        }, 2100);
        return;
      }
      const ch = target[cIdx - 1];
      const delay = ch === ' ' ? 42 : 28 + (cIdx % 3) * 10;
      timer = window.setTimeout(typeNext, delay);
    };
    timer = window.setTimeout(typeNext, 180);
    return () => window.clearTimeout(timer);
  }, [staticPlaceholder, draft, dynamicPhrasesKey]);

  const showOverlayHint = !staticPlaceholder && !draft;
  const placeholderText = staticPlaceholder || '';

  const lastUserQuestion = [...messages].reverse().find(m => m.role === 'user')?.text || '';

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
                  key={`${session?.id}-${index}-${message.text.slice(0, 24)}`}
                  message={message}
                  isLatestAssistant={index === latestAssistantIdx}
                  lastRun={session?.last_run}
                  onOpenResults={onOpenResults}
                  onAnalyzeWithArgus={onAnalyzeWithArgus}
                />
              ))}
            </div>

            {pending?.type === 'clarify' && (
              <section className="clarification" aria-label="Clarification needed">
                <div><CircleHelp size={17} /><strong>Quarry needs one detail</strong></div>
                <ul>{pending.questions.map((q, i) => <li key={i}><InlineText text={q} /></li>)}</ul>
                <button type="button" className="button text-button" disabled={disabled} onClick={() => onTurn('', 'cancel')}>
                  Cancel request
                </button>
              </section>
            )}

            {confirming && (
              <Review
                key={pending.id}
                pending={pending}
                onDecision={(decision, feedback = '') => onTurn(feedback, decision)}
                disabled={disabled}
              />
            )}

            {busy && <AuroraThinkingCard activity={activity} argusLoading={argusLoading} lastUserQuestion={lastUserQuestion} />}

            {!busy && activity.length > 0 && (
              <details className="run-activity">
                <summary>Execution & Guardian trace ({activity.length} steps)</summary>
                <ol>{activity.map((stage, i) => <li key={i}>{stage}</li>)}</ol>
              </details>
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
            <small>{sqlite ? 'SQLite' : 'Supabase'}</small>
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
            {showOverlayHint && (
              <span className={`prompt-type-overlay${hintFading ? ' is-fading' : ''}`} aria-hidden="true">
                <span className="prompt-type-text">{typedHint}</span>
                <span className="prompt-caret" />
              </span>
            )}
            <textarea
              id="workspace-prompt"
              ref={composer}
              rows="1"
              maxLength={4000}
              value={draft}
              disabled={disabled || argusLoading}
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
                  <span>Chat ({messages.length})</span>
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
                disabled={disabled || argusLoading || !draft.trim()}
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
