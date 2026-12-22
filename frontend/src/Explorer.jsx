import { memo, useDeferredValue, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import {
  ArrowRight, Check, ChevronDown, ChevronLeft, ChevronRight, CodeXml, Copy,
  Database, Film, FolderOpen, KeyRound, Layers, Link2, Play, Search, ShieldCheck, Sparkles,
  Table2, UploadCloud,
} from 'lucide-react';
import { api } from './api.js';
import { formatRowsShort, getDbCardMeta, isCinemaPair, schemaCardImageUrl } from './databaseMeta.js';

const SQL_KEYWORDS = new Set([
  'SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'FULL', 'CROSS', 'ON', 'USING',
  'AS', 'WITH', 'AND', 'OR', 'NOT', 'IN', 'IS', 'NULL', 'EXISTS', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END',
  'GROUP', 'BY', 'HAVING', 'ORDER', 'ASC', 'DESC', 'LIMIT', 'OFFSET', 'DISTINCT', 'UNION', 'ALL', 'EXCEPT',
  'INTERSECT', 'OVER', 'PARTITION', 'BETWEEN', 'LIKE', 'ILIKE', 'CAST', 'TRUE', 'FALSE', 'INSERT', 'INTO',
  'VALUES', 'UPDATE', 'SET', 'DELETE', 'CREATE', 'TABLE', 'ALTER', 'DROP', 'NULLS', 'FIRST', 'LAST', 'FILTER',
]);
const SQL_TOKEN_RE = /(--[^\n]*|'(?:''|[^'])*'|"[^"]*"|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*(?=\s*\()|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

function HighlightedSql({ text }) {
  const parts = [];
  let last = 0;
  SQL_TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = SQL_TOKEN_RE.exec(text)) !== null) {
    if (m.index > last) parts.push(text.slice(last, m.index));
    const tok = m[0];
    let cls = null;
    if (tok.startsWith('--')) cls = 'sql-tok-cmt';
    else if (tok.startsWith("'")) cls = 'sql-tok-str';
    else if (tok.startsWith('"')) cls = 'sql-tok-id';
    else if (/^\d/.test(tok)) cls = 'sql-tok-num';
    else if (SQL_KEYWORDS.has(tok.toUpperCase())) cls = 'sql-tok-kw';
    else if (text[m.index + tok.length] === '(' || /^\s*\(/.test(text.slice(m.index + tok.length, m.index + tok.length + 3))) cls = 'sql-tok-fn';
    parts.push(cls ? <span key={m.index} className={cls}>{tok}</span> : tok);
    last = m.index + tok.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

function formatCompactRows(n) {
  if (n == null || !Number.isFinite(n)) return '';
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(n >= 10_000_000_000 ? 1 : 2).replace(/\.0+$/, '')}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n >= 10_000_000 ? 1 : 2).replace(/\.0+$/, '')}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(n >= 100_000 ? 0 : 1).replace(/\.0$/, '')}K`;
  return n.toLocaleString();
}

export function SqlBlock({ statements }) {
  const [copied, setCopied] = useState(false);
  const [label, setLabel] = useState('Copy');
  const text = statements.map(value => `${value.trim().replace(/;+$/, '')};`).join('\n\n');

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setLabel('Copied');
      window.setTimeout(() => { setCopied(false); setLabel('Copy'); }, 1800);
    } catch {
      setCopied(false);
      setLabel('Select SQL to copy');
    }
  }

  return (
    <div className="sql-block">
      <div className="sql-toolbar">
        <span><CodeXml size={14} /> SQL</span>
        <button type="button" className={copied ? 'is-copied' : undefined} onClick={copy}>
          {copied ? <Check size={13} /> : <Copy size={13} />} {label}
        </button>
      </div>
      <pre tabIndex={0}><code><HighlightedSql text={text} /></code></pre>
    </div>
  );
}

const mobileGrid = globalThis.matchMedia?.('(max-width: 640px)');

function subscribeToGridLayout(listener) {
  mobileGrid?.addEventListener('change', listener);
  return () => mobileGrid?.removeEventListener('change', listener);
}

const usesMobileGrid = () => Boolean(mobileGrid?.matches);

export const DataGrid = memo(function DataGrid({ data, label, filterText = '', animateCells = false }) {
  const mobile = useSyncExternalStore(subscribeToGridLayout, usesMobileGrid);
  const query = useDeferredValue(filterText).trim().toLowerCase();
  const filteredRows = useMemo(() => {
    if (!query) return data.rows;
    return data.rows.filter(row =>
      row.some(cell => cell != null && String(cell).toLowerCase().includes(query))
    );
  }, [data.rows, query]);

  const [paging, setPaging] = useState(null);
  const pageSize = Math.min(mobile ? 20 : 40, Math.max(6, Math.floor(1200 / (data.columns.length || 1))));
  const pageCount = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const page = paging?.rows === data.rows && paging.query === query
    ? Math.min(paging.page, pageCount - 1)
    : 0;
  const start = page * pageSize;
  const pageRows = filteredRows.slice(start, start + pageSize);
  const animate = animateCells && page === 0 && !query;
  const total = filteredRows.length.toLocaleString();

  return (
    <>
      <div className="grid-controls">
        <p className="grid-caption" aria-live={pageCount > 1 ? 'polite' : undefined}>
          {pageCount > 1
            ? `${(start + 1).toLocaleString()}–${(start + pageRows.length).toLocaleString()} of ${total} rows`
            : `${total} ${filteredRows.length === 1 ? 'row' : 'rows'} shown`}
          {query ? ` (filtered from ${data.rows.length.toLocaleString()})` : ''}
          {data.truncated ? ' · Preview limit reached' : ''}
        </p>
        {pageCount > 1 && (
          <div className="grid-pagination" role="group" aria-label={`Pages for ${label}`}>
            <button type="button" className="micro-btn" aria-label="Previous rows" disabled={page === 0}
              onClick={() => setPaging({ rows: data.rows, query, page: page - 1 })}>
              <ChevronLeft size={14} />
            </button>
            <button type="button" className="micro-btn" aria-label="Next rows" disabled={page === pageCount - 1}
              onClick={() => setPaging({ rows: data.rows, query, page: page + 1 })}>
              <ChevronRight size={14} />
            </button>
          </div>
        )}
      </div>

      {!mobile ? (
      <div className="data-grid" tabIndex={0} role="region" aria-label={label}>
        <table className={animate ? 'is-animated-table' : undefined}>
          <thead>
            <tr>
              {data.columns.map((column, index) => (
                <th key={index} scope="col">{column}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {pageRows.map((row, rIdx) => (
              <tr key={start + rIdx} style={animate ? { '--row-delay': `${Math.min(rIdx, 20) * 28}ms` } : undefined}>
                {row.map((value, cIdx) => (
                  <td
                    key={cIdx}
                    style={animate ? { '--cell-delay': `${Math.min(rIdx, 18) * 24 + Math.min(cIdx, 8) * 18}ms` } : undefined}
                  >
                    {value == null ? <span className="null-value">NULL</span> : String(value)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      ) : (
      <div className="mobile-stacked-rows" role="region" aria-label={label}>
        {pageRows.map((row, rIdx) => (
          <article key={start + rIdx} className="mobile-row-card" style={animate ? { '--row-delay': `${Math.min(rIdx, 12) * 30}ms` } : undefined}>
            <div className="mobile-row-head">
              <strong>{data.columns[0]}</strong>
              <span>{row[0] == null ? <em className="null-value">NULL</em> : String(row[0])}</span>
            </div>
            <div className="mobile-row-grid">
              {data.columns.slice(1).map((col, idx) => {
                const val = row[idx + 1];
                return (
                  <div key={idx} className="mobile-row-cell">
                    <small>{col}</small>
                    <span>{val == null ? <em className="null-value">NULL</em> : String(val)}</span>
                  </div>
                );
              })}
            </div>
          </article>
        ))}
      </div>
      )}

      {!filteredRows.length && <p className="muted empty-grid">There are no rows to display.</p>}
    </>
  );
});

function GuardianStrip({ report, autoDiscovered, federatedDbs }) {
  if (!report && !autoDiscovered && !federatedDbs?.length) return null;
  const guardians = report
    ? [
        { name: 'AST Guardian', ok: report.ast_guardian?.status === 'verified', detail: report.ast_guardian?.detail },
        { name: 'Volume Guardian', ok: report.volume_guardian?.status === 'verified', detail: report.volume_guardian?.detail },
        { name: 'Isolation Guardian', ok: report.isolation_guardian?.status === 'verified', detail: report.isolation_guardian?.detail },
        { name: 'Provenance Guardian', ok: report.provenance_guardian?.status === 'verified', detail: (report.provenance_guardian?.sources || []).join(' + ') },
      ]
    : [];

  return (
    <div className="guardian-strip" aria-label="Security Guardians">
      {guardians.map(g => (
        <span key={g.name} className={`guardian-badge${g.ok ? ' is-ok' : ' is-warn'}`} title={g.detail}>
          <ShieldCheck size={13} />
          <span>{g.name}</span>
        </span>
      ))}
      {federatedDbs?.length > 1 && (
        <span className="guardian-badge is-fed">
          <Link2 size={13} /> Federated DuckDB ({federatedDbs.join(' + ')})
        </span>
      )}
      {autoDiscovered && (
        <span className="guardian-badge is-auto">
          <Sparkles size={13} /> Auto-discovered schema
        </span>
      )}
    </div>
  );
}

function EmptyState({ icon: Icon, title, children, actions }) {
  return (
    <div className="canvas-empty">
      <div className="canvas-empty-icon"><Icon size={28} /></div>
      <h3>{title}</h3>
      <p>{children}</p>
      {actions && <div className="canvas-empty-actions">{actions}</div>}
    </div>
  );
}

function TableCard({ dbName, relation, checked, change, onToggle, onInspectRows, index }) {
  const [expanded, setExpanded] = useState(false);
  const columns = relation.columns ?? [];
  const visibleColumns = expanded ? columns : columns.slice(0, 6);
  const hiddenCount = columns.length - visibleColumns.length;
  const fkMap = useMemo(() => {
    const map = new Map();
    for (const fk of relation.foreign_keys ?? []) {
      map.set(fk.from, `${fk.table}.${fk.to || 'pk'}`);
    }
    return map;
  }, [relation.foreign_keys]);

  function handlePointerMove(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    event.currentTarget.style.setProperty('--mx', `${event.clientX - rect.left}px`);
    event.currentTarget.style.setProperty('--my', `${event.clientY - rect.top}px`);
  }

  return (
    <article
      className={`table-card${checked ? ' is-selected' : ''}`}
      style={{ '--stagger': `${Math.min(index, 8) * 18}ms` }}
      onPointerMove={handlePointerMove}
    >
      <div className="table-card-head">
        <button
          type="button"
          className={`table-card-toggle${checked ? ' is-checked' : ''}`}
          onClick={() => onToggle(dbName, relation.name)}
          aria-pressed={checked}
          aria-label={`${checked ? 'Unselect' : 'Select'} ${dbName}.${relation.name} for consideration`}
        >
          <span className={`card-checkbox${checked ? ' is-checked' : ''}`}>
            {checked && <Check size={12} strokeWidth={3} />}
          </span>
          <span className="table-card-title-wrap">
            <span className="table-card-name">
              <Table2 size={15} />
              <strong>{relation.name}</strong>
            </span>
            <span
              className="table-card-sub"
              title={relation.row_count != null ? `${relation.row_count_estimated ? 'Estimated ' : ''}${relation.row_count.toLocaleString()} rows · ${columns.length} columns` : `${columns.length} columns`}
            >
              <span>{relation.kind}</span>
              <span aria-hidden="true">·</span>
              <span>{columns.length} {columns.length === 1 ? 'col' : 'cols'}</span>
              {relation.row_count != null && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>{relation.row_count_estimated ? '≈' : ''}{formatCompactRows(relation.row_count)} {relation.row_count === 1 ? 'row' : 'rows'}</span>
                </>
              )}
            </span>
          </span>
        </button>

        {change && (
          <div className="table-card-badges">
            <span className="change-tag">{change}</span>
          </div>
        )}
      </div>

      <ul className="table-columns" aria-label={`Columns in ${relation.name}`}>
        {visibleColumns.map(col => {
          const fkTarget = fkMap.get(col.name);
          return (
            <li key={col.name} className="column-row">
              <span className="column-name">
                {!!col.pk && <KeyRound size={11} className="col-pk" title="Primary key" />}
                {fkTarget && <Link2 size={11} className="col-fk" title={`References ${fkTarget}`} />}
                <span>{col.name}</span>
              </span>
              <span className="column-meta">
                {!!col.pk && <span className="pk-mini">PK</span>}
                {fkTarget && <span className="fk-badge">→ {fkTarget}</span>}
                {col.not_null && <span className="nn-dot" title="NOT NULL" />}
                <code className="col-type">{col.type || 'ANY'}</code>
              </span>
            </li>
          );
        })}
      </ul>

      {hiddenCount > 0 && (
        <button type="button" className="columns-more-btn" onClick={() => setExpanded(prev => !prev)}>
          {expanded ? 'Show fewer columns' : `Show +${hiddenCount} more columns`}
        </button>
      )}

      <div className="table-card-foot">
        <button
          type="button"
          className={`select-ctx-btn${checked ? ' is-selected' : ''}`}
          aria-pressed={checked}
          onClick={() => onToggle(dbName, relation.name)}
        >
          {checked ? 'In scope' : 'Add to scope'}
        </button>
        <div className="card-right-actions">
          <button
            type="button"
            className="inspect-rows-btn"
            onClick={() => onInspectRows(dbName, relation.name)}
          >
            Preview rows <ArrowRight size={13} />
          </button>
        </div>
      </div>
    </article>
  );
}

export function Explorer({
  session,
  catalogDatabases,
  crossDbLinks,
  loading,
  error,
  refresh,
  viewTab,
  onViewTab,
  searchQuery,
  showAllDbs,
  selectedContext,
  onToggleDbCheck,
  onToggleTableCheck,
  onSelectActiveDb,
  loadSample,
  runReport,
  onUpload,
  locked,
  theme = 'night',
  onOpenSchemaCards,
}) {
  const [previewDb, setPreviewDb] = useState('');
  const [previewTable, setPreviewTable] = useState('');
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState('');
  const [rowFilter, setRowFilter] = useState('');
  const [retry, setRetry] = useState(0);
  const [expandedDbs, setExpandedDbs] = useState(() => new Set());

  const sessionId = session?.id;
  const activeDb = session?.active_db;
  const sqlite = session?.backend !== 'postgres';
  const lastRun = session?.last_run;

  const deferredSearch = useDeferredValue(searchQuery);
  const visibleDatabases = useMemo(() => {
    const q = deferredSearch.trim().toLowerCase();
    const base = showAllDbs
      ? catalogDatabases
      : catalogDatabases.filter(db => db.name === activeDb || db.name in selectedContext);
    const list = base.length > 0 ? base : catalogDatabases;
    if (!q) return list;
    return list
      .map(db => {
        const dbMatch = db.name.toLowerCase().includes(q);
        const filteredRelations = dbMatch
          ? db.relations
          : db.relations.filter(rel =>
              rel.name.toLowerCase().includes(q) ||
              rel.columns.some(col => col.name.toLowerCase().includes(q))
            );
        return { ...db, relations: filteredRelations };
      })
      .filter(db => db.relations.length > 0 || db.name.toLowerCase().includes(q));
  }, [catalogDatabases, showAllDbs, activeDb, selectedContext, deferredSearch]);

  const targetPreviewDb = previewDb && catalogDatabases.some(d => d.name === previewDb)
    ? previewDb
    : activeDb || catalogDatabases[0]?.name || '';
  const previewDbMeta = catalogDatabases.find(d => d.name === targetPreviewDb);
  const previewRelations = previewDbMeta?.relations ?? [];
  const targetPreviewTable = previewRelations.some(r => r.name === previewTable)
    ? previewTable
    : previewRelations[0]?.name || '';

  useEffect(() => {
    if (viewTab !== 'data' || !targetPreviewDb || !targetPreviewTable || !sessionId) return;
    if (targetPreviewDb !== activeDb) return;
    const controller = new AbortController();
    setPreview(null);
    setPreviewError('');
    const query = new URLSearchParams({ database: targetPreviewDb, table: targetPreviewTable });
    api(`/explorer/rows?${query}`, { id: sessionId, signal: controller.signal, timeoutMs: 15000 })
      .then(value => {
        if (!controller.signal.aborted) {
          setPreview({ database: targetPreviewDb, table: targetPreviewTable, value });
        }
      })
      .catch(failure => {
        if (!controller.signal.aborted) setPreviewError(failure.message);
      });
    return () => controller.abort();
  }, [viewTab, targetPreviewDb, targetPreviewTable, activeDb, sessionId, catalogDatabases, retry]);

  async function inspectRows(dbName, tableName) {
    setPreviewDb(dbName);
    setPreviewTable(tableName);
    setRowFilter('');
    onViewTab('data');
    if (dbName && dbName !== activeDb) {
      await onSelectActiveDb(dbName);
    }
  }

  function toggleCollapse(dbName) {
    setExpandedDbs(prev => {
      const next = new Set(prev);
      if (next.has(dbName)) next.delete(dbName);
      else next.add(dbName);
      return next;
    });
  }

  function copyCsv(gridData) {
    if (!gridData) return;
    const escape = val => {
      const str = val == null ? '' : String(val);
      return /[",\n]/.test(str) ? `"${str.replaceAll('"', '""')}"` : str;
    };
    const lines = [
      gridData.columns.map(escape).join(','),
      ...gridData.rows.map(r => r.map(escape).join(',')),
    ];
    navigator.clipboard.writeText(lines.join('\n')).catch(() => {});
  }

  const totalTables = catalogDatabases.reduce((sum, db) => sum + db.relations.length, 0);
  const totalRows = catalogDatabases.reduce((sum, db) => sum + (db.total_rows ?? 0), 0);
  const estimatedRows = catalogDatabases.some(db => db.row_counts_estimated);
  const partialRows = catalogDatabases.some(db => db.error || db.row_counts_complete === false);
  const selectedTablesCount = Object.values(selectedContext).reduce((sum, list) => sum + list.length, 0);

  return (
    <section className="explorer-canvas" aria-label="Full-screen database explorer">
      {error && (
        <div className="canvas-alert inline-error" role="alert">
          <span>{error}</span>
          <button type="button" className="button text-button" onClick={refresh}>Retry</button>
        </div>
      )}

      {/* VIEW 1: SCHEMA GRID */}
      {viewTab === 'schema' && (
        <div className="schema-stage">
          <div className="stage-hero-bar">
            <div className="stage-stats">
              <div className="stat-pill">
                <Database size={14} />
                <strong>{catalogDatabases.length}</strong>
                <span>{catalogDatabases.length === 1 ? 'Database' : 'Databases'}</span>
              </div>
              <div className="stat-pill">
                <Table2 size={14} />
                <strong>{totalTables}</strong>
                <span>{totalTables === 1 ? 'Table' : 'Tables'}</span>
              </div>
              <div className="stat-pill">
                <strong>{estimatedRows && '≈'}{totalRows.toLocaleString()}</strong>
                <span>{partialRows ? 'Known table rows' : 'Table rows'}</span>
              </div>
              <div className={`stat-pill${selectedTablesCount > 0 ? ' is-accent' : ' is-auto'}`}>
                {selectedTablesCount > 0 ? <Check size={14} /> : <Sparkles size={14} />}
                <strong>{selectedTablesCount > 0 ? selectedTablesCount : 'Auto'}</strong>
                <span>{selectedTablesCount > 0 ? 'Selected scope' : 'Cross-DB discovery'}</span>
              </div>
            </div>

            <div className="stage-actions">
              {catalogDatabases.length > 0 && (
                <button
                  type="button"
                  className="button outline"
                  onClick={() => onOpenSchemaCards?.(activeDb)}
                >
                  <Layers size={14} /> Schema Cards
                </button>
              )}
              {sqlite && catalogDatabases.some(d => d.name === 'retail_demo') && (
                <button
                  type="button"
                  className="button outline"
                  disabled={locked}
                  onClick={async () => {
                    if (activeDb !== 'retail_demo') await onSelectActiveDb('retail_demo');
                    await runReport();
                    onViewTab('results');
                  }}
                >
                  <Play size={14} /> Sample sales report
                </button>
              )}
              {!catalogDatabases.some(d => d.name === 'retail_demo') && sqlite && (
                <button type="button" className="button outline" disabled={locked} onClick={loadSample}>
                  <Sparkles size={14} /> Load sample DB
                </button>
              )}
              <button type="button" className="button primary" disabled={locked} onClick={onUpload}>
                <UploadCloud size={14} /> Import .db / files
              </button>
            </div>
          </div>

          {catalogDatabases.some(d => isCinemaPair(d.name)) && !searchQuery.trim() && (
            <section className="cinema-spotlight" aria-label="Featured Cinema Databases">
              <div className="cinema-spotlight-head">
                <span className="cinema-spotlight-badge"><Film size={12} /> Featured Pair · IMDb &amp; MovieLens</span>
                <button type="button" className="micro-link" onClick={() => onOpenSchemaCards?.('imdb')}>
                  Open all Schema Cards <ArrowRight size={12} />
                </button>
              </div>
              <div className="cinema-spotlight-grid">
                {catalogDatabases.filter(d => isCinemaPair(d.name)).map(db => {
                  const meta = getDbCardMeta(db);
                  const img = schemaCardImageUrl(db.name, theme);
                  const isAct = db.name === activeDb;
                  return (
                    <article key={db.name} className={`cinema-card${isAct ? ' is-active' : ''}`}>
                      {img && (
                        <button
                          type="button"
                          className="cinema-card-thumb"
                          onClick={() => onOpenSchemaCards?.(db.name)}
                          aria-label={`View ${meta.displayName} schema card`}
                        >
                          <img src={img} alt={`${meta.displayName} ER schema diagram`} />
                        </button>
                      )}
                      <div className="cinema-card-body">
                        <div className="cinema-card-title">
                          <strong>{meta.displayName}</strong>
                          <code>{db.name}</code>
                          {isAct && <span className="active-db-badge">Active</span>}
                        </div>
                        <p>{formatRowsShort(db.total_rows)} rows · {db.relations.length} tables · {meta.keyPolicy}</p>
                        <div className="cinema-card-actions">
                          <button
                            type="button"
                            className="micro-btn"
                            onClick={() => onOpenSchemaCards?.(db.name)}
                          >
                            <Layers size={12} /> Schema Card
                          </button>
                          {!isAct && (
                            <button
                              type="button"
                              className="micro-btn"
                              disabled={locked}
                              onClick={() => onSelectActiveDb(db.name)}
                            >
                              Use DB
                            </button>
                          )}
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            </section>
          )}

          {crossDbLinks?.length > 0 && (
            <div className="cross-links-bar" aria-label="Detected cross-database join keys">
              <span className="links-title"><Link2 size={13} /> Cross-DB Join Attributes:</span>
              <div className="links-pills">
                {crossDbLinks.slice(0, 5).map((lnk, idx) => (
                  <span key={idx} className="link-chip">
                    {lnk.left} <b>↔</b> {lnk.right}
                  </span>
                ))}
              </div>
            </div>
          )}

          {loading && catalogDatabases.length === 0 ? (
            <div className="canvas-loading" role="status">
              <span className="orbit-loader" aria-hidden="true" />
              <p>Inspecting databases and schemas…</p>
            </div>
          ) : catalogDatabases.length === 0 ? (
            <EmptyState
              icon={FolderOpen}
              title="No databases in workspace yet"
              actions={
                <>
                  <button type="button" className="button primary" disabled={locked} onClick={onUpload}>
                    <UploadCloud size={15} /> Import .db / CSV / Parquet
                  </button>
                  <button type="button" className="button outline" disabled={locked} onClick={loadSample}>
                    <Sparkles size={15} /> Load sample database
                  </button>
                </>
              }
            >
              Upload an existing SQLite <code>.db</code> file or stream multi-million-row CSV/Parquet files, or load the built-in <code>retail_demo</code>.
            </EmptyState>
          ) : visibleDatabases.length === 0 ? (
            <EmptyState icon={Search} title="No matching tables or columns">
              Try clearing your filter query or switching back to All DBs in the top bar.
            </EmptyState>
          ) : (
            <div className="db-groups">
              {visibleDatabases.map(db => {
                const isActive = db.name === activeDb;
                const selectedInDb = selectedContext[db.name] ?? [];
                const allChecked = db.relations.length > 0 && selectedInDb.length === db.relations.length;
                const someChecked = db.name in selectedContext;
                const isCollapsed = !searchQuery.trim() && !expandedDbs.has(db.name);
                const runForDb = lastRun?.database === db.name ? lastRun : null;
                const totalCols = db.relations.reduce((s, r) => s + (r.columns?.length ?? 0), 0);

                return (
                  <section
                    key={db.name}
                    className={`db-group${isActive ? ' is-active' : ''}${someChecked ? ' is-checked' : ''}`}
                    aria-label={`Database ${db.name}`}
                  >
                    <div className="db-group-header">
                      <div className="db-group-left">
                        <button
                          type="button"
                          className={`card-checkbox${allChecked ? ' is-checked' : someChecked ? ' is-partial' : ''}`}
                          onClick={() => onToggleDbCheck(db.name, db.relations.map(r => r.name))}
                          aria-pressed={someChecked}
                          aria-label={`Toggle all tables in ${db.name} for consideration`}
                        >
                          {(allChecked || someChecked) && <Check size={12} strokeWidth={3} />}
                        </button>
                        <button
                          type="button"
                          className="db-collapse-btn"
                          onClick={() => toggleCollapse(db.name)}
                          aria-expanded={!isCollapsed}
                        >
                          {isCollapsed ? <ChevronRight size={16} /> : <ChevronDown size={16} />}
                          <Database size={16} className="db-icon" />
                          <h2>{db.name}</h2>
                        </button>
                        {isActive && <span className="active-db-badge">Active target</span>}
                        <span className="access-pill">{db.access}</span>
                        <span className="db-count-pill">
                          {db.relations.length} tbl · {totalCols} col · {(db.total_rows ?? 0).toLocaleString()} rows
                        </span>
                      </div>

                      <div className="db-group-right">
                        {!isActive && (
                          <button type="button" className="micro-btn" disabled={locked} onClick={() => onSelectActiveDb(db.name)}>
                            Set active
                          </button>
                        )}
                        <button
                          type="button"
                          className="micro-btn"
                          onClick={() => onToggleDbCheck(db.name, db.relations.map(r => r.name))}
                        >
                          {allChecked ? 'Unselect all' : 'Select all tables'}
                        </button>
                      </div>
                    </div>

                    {db.error && <p className="inline-error" role="alert">{db.error}</p>}
                    {db.notice && <p className="notice">{db.notice}</p>}

                    {!isCollapsed && (
                      db.relations.length === 0 ? (
                        <div className="db-empty-tables">
                          <p className="muted">This database has no tables yet. Ask Quarry below to create tables or seed sample rows.</p>
                        </div>
                      ) : (
                        <div className="tables-grid">
                          {db.relations.map((rel, idx) => (
                            <TableCard
                              key={`${db.name}:${rel.name}`}
                              dbName={db.name}
                              relation={rel}
                              checked={selectedInDb.includes(rel.name)}
                              change={runForDb?.changed_tables?.[rel.name.toLowerCase()]}
                              onToggle={onToggleTableCheck}
                              onInspectRows={inspectRows}
                              index={idx}
                            />
                          ))}
                        </div>
                      )
                    )}
                  </section>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* VIEW 2: DATA PREVIEW */}
      {viewTab === 'data' && (
        <div className="data-stage">
          <div className="data-stage-bar">
            <div className="data-selectors">
              <label>
                <span>Database</span>
                <select
                  value={targetPreviewDb}
                  disabled={locked || !catalogDatabases.length}
                  onChange={async event => {
                    const nextDb = event.target.value;
                    setPreviewDb(nextDb);
                    setPreviewTable('');
                    if (nextDb && nextDb !== activeDb) await onSelectActiveDb(nextDb);
                  }}
                >
                  {catalogDatabases.map(d => <option key={d.name} value={d.name}>{d.name}</option>)}
                </select>
              </label>

              <label>
                <span>Table or view</span>
                <select
                  value={targetPreviewTable}
                  disabled={!previewRelations.length}
                  onChange={event => setPreviewTable(event.target.value)}
                >
                  {previewRelations.map(r => <option key={r.name} value={r.name}>{r.name}</option>)}
                </select>
              </label>

              <div className="search-box data-filter">
                <Search size={13} />
                <input
                  type="search"
                  value={rowFilter}
                  onChange={event => setRowFilter(event.target.value)}
                  placeholder="Filter loaded rows…"
                  aria-label="Filter loaded rows"
                />
              </div>
            </div>

            <div className="data-stage-actions">
              {preview?.value && (
                <button type="button" className="button outline" onClick={() => copyCsv(preview.value)}>
                  <Copy size={14} /> Copy CSV
                </button>
              )}
              <button type="button" className="button outline" onClick={() => onViewTab('schema')}>
                Back to Explorer
              </button>
            </div>
          </div>

          {!targetPreviewDb || !targetPreviewTable ? (
            <EmptyState icon={Table2} title="No table selected">
              Choose a database and table above to browse its live rows.
            </EmptyState>
          ) : previewError ? (
            <div className="inline-error" role="alert">
              {previewError}{' '}
              <button type="button" className="button text-button" onClick={() => setRetry(v => v + 1)}>Retry</button>
            </div>
          ) : preview?.database === targetPreviewDb && preview.table === targetPreviewTable ? (
            <div className="data-panel-card">
              <DataGrid data={preview.value} label={`${targetPreviewTable} rows`} filterText={rowFilter} animateCells />
            </div>
          ) : (
            <div className="canvas-loading" role="status">
              <span className="orbit-loader" aria-hidden="true" />
              <p>Loading rows from {targetPreviewTable}…</p>
            </div>
          )}
        </div>
      )}

      {/* VIEW 3: ANIMATED RESULTS, GUARDIANS & SQL */}
      {viewTab === 'results' && (
        <div className="results-stage">
          {!lastRun ? (
            <EmptyState
              icon={CodeXml}
              title="No query executed yet"
              actions={
                sqlite && (
                  <button
                    type="button"
                    className="button primary"
                    disabled={locked}
                    onClick={async () => {
                      if (activeDb !== 'retail_demo') await loadSample();
                      await runReport();
                    }}
                  >
                    <Play size={14} /> Run sample sales report
                  </button>
                )
              }
            >
              Ask a question in the bottom chat dock or run the sample report to inspect animated result tables, 4-Guardian checks, and SQL.
            </EmptyState>
          ) : (() => {
            const execStatus = lastRun.execution_status || lastRun.status;
            const statusLabel = execStatus === 'zero_row_success'
              ? '0 Rows Matched'
              : execStatus === 'truncated_preview'
                ? 'Truncated Preview'
                : execStatus === 'cannot_answer'
                  ? 'Cannot Answer'
                  : execStatus === 'execution_failed' || execStatus === 'failed'
                    ? 'Execution Failed'
                    : execStatus === 'cancelled'
                      ? 'Cancelled'
                      : lastRun.status === 'done'
                        ? 'Verified & Executed'
                        : 'Draft';
            const statusClass = (lastRun.status === 'done' && execStatus !== 'truncated_preview') ? 'is-ok' : 'is-warn';
            const resultSets = lastRun.result_sets?.length > 0
              ? lastRun.result_sets.filter(rs => rs.columns?.length > 0)
              : (lastRun.result?.columns?.length > 0 ? [{ name: 'Latest query result', ...lastRun.result }] : []);
            const timingEntries = Object.entries(lastRun.timings || {}).filter(([, v]) => typeof v === 'number');
            const counterEntries = Object.entries(lastRun.counters || {}).filter(([, v]) => v != null);

            return (
              <div className="results-card-full">
                <div className="results-card-head">
                  <div>
                    <span className="eyebrow"><Database size={12} /> {lastRun.resolved_source || lastRun.database || activeDb}</span>
                    <h2>{lastRun.original_request || lastRun.request}</h2>
                  </div>
                  <div className="results-badges">
                    <span className={`status-tag ${statusClass}`}>
                      {statusLabel}
                    </span>
                    {Object.entries(lastRun.changed_tables ?? {}).map(([tbl, op]) => (
                      <span key={tbl} className="change-tag">{tbl}: {op}</span>
                    ))}
                    {lastRun.result?.columns?.length > 0 && resultSets.length <= 1 && (
                      <button type="button" className="button outline" onClick={() => copyCsv(resultSets[0] || lastRun.result)}>
                        <Copy size={14} /> Copy CSV
                      </button>
                    )}
                  </div>
                </div>

                <GuardianStrip
                  report={lastRun.guardian_report}
                  autoDiscovered={lastRun.auto_discovered}
                  federatedDbs={lastRun.federated_dbs}
                />

                {resultSets.map((rs, idx) => (
                  <div key={`${rs.name || 'result'}-${idx}`} className="results-grid-wrap result-set-section">
                    {(resultSets.length > 1 || rs.execution_status === 'zero_row_success') && (
                      <div className="result-set-head">
                        <strong>{rs.name || `Result ${idx + 1}`}</strong>
                        <div className="result-set-meta">
                          {rs.execution_status === 'zero_row_success' && (
                            <span className="exec-status-pill is-zero">0 rows matched</span>
                          )}
                          {rs.truncated && (
                            <span className="exec-status-pill is-truncated">Truncated</span>
                          )}
                          {resultSets.length > 1 && (
                            <button type="button" className="micro-btn" onClick={() => copyCsv(rs)}>
                              <Copy size={12} /> Copy CSV
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                    <DataGrid data={rs} label={rs.name || `Query result ${idx + 1}`} animateCells />
                  </div>
                ))}

                {lastRun.sql?.length > 0 && (
                  <div className="results-sql-wrap">
                    <SqlBlock statements={lastRun.sql} />
                  </div>
                )}

                {(timingEntries.length > 0 || counterEntries.length > 0 || lastRun.stop_reason) && (
                  <details className="results-telemetry">
                    <summary>
                      Execution telemetry
                      {lastRun.timings?.total_active_ms != null ? ` · ${(lastRun.timings.total_active_ms / 1000).toFixed(2)}s` : ''}
                      {lastRun.stop_reason ? ` · ${lastRun.stop_reason}` : ''}
                    </summary>
                    <div className="telemetry-grid">
                      {lastRun.stop_reason && (
                        <div className="telemetry-block">
                          <small>Stop reason</small>
                          <span>{lastRun.stop_reason}</span>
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
                )}
              </div>
            );
          })()}
        </div>
      )}
    </section>
  );
}
