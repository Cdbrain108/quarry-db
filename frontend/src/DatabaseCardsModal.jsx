import { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight, Check, Database, Film, KeyRound, Layers, Link2, Maximize2,
  Minimize2, Sparkles, Table2, X,
} from 'lucide-react';
import { WorkspaceDialog } from './WorkspaceDialog.jsx';
import {
  formatRowsShort, getDbCardMeta, isCinemaPair, schemaCardImageUrl, sortCatalogDatabases,
} from './databaseMeta.js';

function LiveSchemaGrid({ db }) {
  const relations = db?.relations ?? [];
  if (!relations.length) {
    return (
      <div className="sc-live-empty">
        <Database size={28} />
        <p>No tables found in <strong>{db?.name}</strong> yet.</p>
      </div>
    );
  }
  return (
    <div className="sc-live-grid" aria-label={`Live schema card for ${db.name}`}>
      {relations.map(rel => {
        const fkMap = new Map((rel.foreign_keys ?? []).map(f => [f.from, `${f.table}.${f.to || 'pk'}`]));
        return (
          <div key={rel.name} className="sc-live-table">
            <div className="sc-live-table-head">
              <strong><Table2 size={13} /> {rel.name}</strong>
              <span>{rel.row_count != null ? `${formatRowsShort(rel.row_count)} rows` : `${rel.columns?.length ?? 0} cols`}</span>
            </div>
            <ul>
              {(rel.columns ?? []).slice(0, 10).map(col => {
                const fk = fkMap.get(col.name);
                return (
                  <li key={col.name}>
                    <span className="sc-col-id">
                      {!!col.pk && <em className="sc-b-pk"><KeyRound size={9} /> PK</em>}
                      {fk && <em className="sc-b-fk" title={`→ ${fk}`}><Link2 size={9} /> FK</em>}
                      <span>{col.name}</span>
                    </span>
                    <code>{col.type || ''}</code>
                  </li>
                );
              })}
              {(rel.columns?.length ?? 0) > 10 && (
                <li className="sc-col-more">+{rel.columns.length - 10} more columns</li>
              )}
            </ul>
          </div>
        );
      })}
    </div>
  );
}

export function DatabaseCardsModal({
  open,
  catalogDatabases = [],
  activeDb,
  initialDb,
  theme = 'night',
  locked = false,
  onClose,
  onSelectActiveDb,
  onUsePrompt,
  onExploreDb,
}) {
  const ordered = useMemo(() => sortCatalogDatabases(catalogDatabases), [catalogDatabases]);
  const [selectedName, setSelectedName] = useState(initialDb || activeDb || ordered[0]?.name || '');
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    if (!open) {
      setZoomed(false);
      return;
    }
    const preferred = initialDb && ordered.some(d => d.name === initialDb)
      ? initialDb
      : activeDb && ordered.some(d => d.name === activeDb)
        ? activeDb
        : ordered[0]?.name || '';
    setSelectedName(preferred);
  }, [open, initialDb, activeDb, ordered]);

  if (!open) return null;

  const selectedDb = ordered.find(d => d.name === selectedName) || ordered[0] || null;
  const cinemaPair = ordered.filter(d => isCinemaPair(d.name));
  const meta = selectedDb ? getDbCardMeta(selectedDb) : null;
  const posterUrl = selectedDb ? schemaCardImageUrl(selectedDb.name, theme) : null;
  const totalCols = selectedDb?.relations?.reduce((s, r) => s + (r.columns?.length ?? 0), 0) ?? 0;

  async function handleUseDb(dbName) {
    if (!dbName || locked) return;
    if (dbName !== activeDb) await onSelectActiveDb?.(dbName);
    onExploreDb?.(dbName);
    onClose?.();
  }

  async function handlePrompt(promptText) {
    if (!selectedDb) return;
    if (selectedDb.name !== activeDb && !locked) {
      await onSelectActiveDb?.(selectedDb.name);
    }
    onUsePrompt?.(promptText, selectedDb.name);
    onClose?.();
  }

  return (
    <WorkspaceDialog
      className={`workspace-dialog schema-cards-dialog${zoomed ? ' is-zoomed' : ''}`}
      aria-labelledby="schema-cards-title"
      onDismiss={() => (zoomed ? setZoomed(false) : onClose?.())}
    >
      <div className="sc-modal-head">
        <div>
          <span className="sc-eyebrow"><Layers size={12} /> Database Model Cards</span>
          <h2 id="schema-cards-title">Database Schema Cards</h2>
          <p className="sc-sub">
            Inspect exact tables, columns, primary/foreign keys, and join paths before asking a question.
          </p>
        </div>
        <button type="button" className="icon-button sc-close-btn" onClick={onClose} aria-label="Close schema cards">
          <X size={18} />
        </button>
      </div>

      {ordered.length === 0 ? (
        <div className="sc-live-empty">
          <Database size={32} />
          <p>No databases are loaded yet. Import a <code>.db</code>, CSV, or Parquet file to generate its live schema card.</p>
        </div>
      ) : (
        <>
          {/* Featured Cinema Pair: IMDb & MovieLens side by side */}
          {cinemaPair.length > 0 && !zoomed && (
            <div className="sc-pair-banner" aria-label="Featured Cinema Dataset Pair">
              <div className="sc-pair-head">
                <Film size={14} />
                <strong>Featured Cinema Pair — IMDb &amp; MovieLens</strong>
                <span className="sc-pair-total">
                  {formatRowsShort(cinemaPair.reduce((s, d) => s + (d.total_rows ?? 0), 0))} combined rows
                </span>
              </div>
              <div className="sc-pair-grid">
                {cinemaPair.map(db => {
                  const m = getDbCardMeta(db);
                  const isSel = selectedDb?.name === db.name;
                  const img = schemaCardImageUrl(db.name, theme);
                  return (
                    <button
                      key={db.name}
                      type="button"
                      className={`sc-pair-card${isSel ? ' is-selected' : ''}`}
                      onClick={() => setSelectedName(db.name)}
                    >
                      {img && (
                        <img src={img} alt={`${m.displayName} schema diagram thumbnail`} className="sc-pair-thumb" />
                      )}
                      <div className="sc-pair-info">
                        <div className="sc-pair-title-row">
                          <strong>{m.displayName}</strong>
                          {db.name === activeDb && <span className="sc-chip-active">Active</span>}
                        </div>
                        <small>{formatRowsShort(db.total_rows)} rows · {db.relations.length} tables · {m.keyPolicy}</small>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Database Selector Strip */}
          {!zoomed && (
            <div className="sc-db-strip" role="tablist" aria-label="Select database schema card">
              {ordered.map(db => {
                const m = getDbCardMeta(db);
                const isSel = selectedDb?.name === db.name;
                return (
                  <button
                    key={db.name}
                    type="button"
                    role="tab"
                    aria-selected={isSel}
                    className={`sc-db-tab${isSel ? ' is-active' : ''}`}
                    onClick={() => setSelectedName(db.name)}
                  >
                    <Database size={13} />
                    <span>{db.name}</span>
                    <small>{formatRowsShort(db.total_rows)}</small>
                  </button>
                );
              })}
            </div>
          )}

          {/* Selected Database Model Card */}
          {selectedDb && meta && (
            <div className="sc-card-body">
              <div className="sc-meta-bar">
                <div className="sc-meta-left">
                  <div className="sc-meta-title-row">
                    <h3>{meta.displayName}</h3>
                    <code className="sc-db-code">{selectedDb.name}</code>
                    <span className="sc-badge-cat">{meta.category}</span>
                    {selectedDb.name === activeDb && (
                      <span className="sc-chip-active"><Check size={11} /> Active DB</span>
                    )}
                  </div>
                  <p>{meta.summary}</p>
                </div>
                <div className="sc-kpi-row">
                  <div className="sc-kpi">
                    <strong>{formatRowsShort(selectedDb.total_rows)}</strong>
                    <span>Rows</span>
                  </div>
                  <div className="sc-kpi">
                    <strong>{selectedDb.relations.length}</strong>
                    <span>Tables</span>
                  </div>
                  <div className="sc-kpi">
                    <strong>{totalCols}</strong>
                    <span>Columns</span>
                  </div>
                </div>
              </div>

              <div className="sc-facts-row">
                <span className="sc-fact"><KeyRound size={12} /> {meta.keyPolicy}</span>
                <span className="sc-fact"><Sparkles size={12} /> {meta.engine}</span>
                <span className="sc-fact-note">{meta.pairNote}</span>
                {posterUrl && (
                  <button
                    type="button"
                    className="sc-zoom-inline-btn"
                    onClick={() => setZoomed(z => !z)}
                    title={zoomed ? 'Exit full view' : 'Zoom schema card'}
                  >
                    {zoomed ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                    <span>{zoomed ? 'Fit' : 'Zoom'}</span>
                  </button>
                )}
              </div>

              {posterUrl ? (
                <div className={`sc-poster-wrap${zoomed ? ' is-zoomed' : ''}`}>
                  <img
                    src={posterUrl}
                    alt={`${meta.displayName} entity relationship schema card`}
                    className="sc-poster-img"
                    onClick={() => setZoomed(z => !z)}
                  />
                </div>
              ) : (
                <LiveSchemaGrid db={selectedDb} />
              )}

              {!zoomed && (
                <div className="sc-footer-row">
                  <div className="sc-prompts">
                    <span className="sc-prompts-label">Try asking:</span>
                    {meta.prompts.map(prompt => (
                      <button
                        key={prompt}
                        type="button"
                        className="sc-prompt-chip"
                        disabled={locked}
                        onClick={() => handlePrompt(prompt)}
                        title="Switch to this database and load prompt into chat"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                  <div className="sc-cta-group">
                    <button
                      type="button"
                      className="button primary"
                      disabled={locked}
                      onClick={() => handleUseDb(selectedDb.name)}
                    >
                      {selectedDb.name === activeDb ? 'Explore schema' : `Switch to ${selectedDb.name}`}
                      <ArrowRight size={15} />
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </WorkspaceDialog>
  );
}
