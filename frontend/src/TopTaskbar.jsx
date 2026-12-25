import { useEffect, useRef, useState } from 'react';
import {
  Check, ChevronDown, ChevronRight, Code2, Compass, Database, KeyRound,
  Layers, LayoutGrid, Link2, LogIn, MessageSquare, PlugZap, Plus, RefreshCw, Search,
  Sparkles, Table2, UploadCloud, UserCheck, X,
} from 'lucide-react';
import { Brand } from './main.jsx';
import { ThemeToggle } from './ThemeToggle.jsx';
import { useWorkspaceLayer } from './workspaceNavigation.js';

export function TopTaskbar({
  session,
  sessionsCount,
  catalogDatabases,
  pgTunnel,
  onOpenTunnel,
  activeDb,
  selectedContext,
  viewTab,
  onViewTab,
  searchQuery,
  onSearchChange,
  showAllDbs,
  onToggleShowAllDbs,
  onSwitchBackend,
  onSelectActiveDb,
  onToggleDbCheck,
  onToggleTableCheck,
  onSelectAllTables,
  onClearSelection,
  onRefresh,
  onNewChat,
  onOpenSessions,
  onUpload,
  onSample,
  loading,
  catalogPending = false,
  locked,
  idle,
  theme,
  onToggleTheme,
  particles,
  onToggleParticles,
  onGoHome,
  hasResult,
  authUser,
  onOpenAuth,
  onOpenSchemaCards,
  onOpenGuide,
}) {
  const [dbMenuOpen, setDbMenuOpen] = useState(false);
  const [expandedDb, setExpandedDb] = useState('');
  const [expandedTable, setExpandedTable] = useState('');
  const [scrolledGlass, setScrolledGlass] = useState(false);
  const menuRef = useRef(null);
  const triggerRef = useRef(null);
  useWorkspaceLayer(dbMenuOpen, () => {
    setDbMenuOpen(false);
    triggerRef.current?.focus({ preventScroll: true });
  });
  const backend = session?.backend ?? 'sqlite';
  const busy = !!session?.busy;
  const pending = !!session?.pending;

  useEffect(() => {
    function onScroll() {
      setScrolledGlass(window.scrollY > 24);
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (dbMenuOpen && activeDb && !expandedDb) {
      setExpandedDb(activeDb);
    }
  }, [dbMenuOpen, activeDb, expandedDb]);

  useEffect(() => {
    if (!dbMenuOpen) return;
    function onOutside(event) {
      if (menuRef.current && !menuRef.current.contains(event.target)) {
        setDbMenuOpen(false);
      }
    }
    document.addEventListener('mousedown', onOutside);
    return () => document.removeEventListener('mousedown', onOutside);
  }, [dbMenuOpen]);

  const totalSelectedTables = Object.values(selectedContext).reduce((sum, list) => sum + list.length, 0);
  const selectedDbNames = Object.keys(selectedContext);
  const activeDbEntry = catalogDatabases.find(db => db.name === activeDb);
  const activeRelations = activeDbEntry?.relations ?? [];

  return (
    <header className={`top-taskbar${scrolledGlass ? ' is-scrolled-transparent' : ''}`}>
      <div className="taskbar-primary">
        <div className="taskbar-left">
          <Brand onClick={onGoHome} />
          <span className={`status-pill${busy ? ' is-busy' : pending ? ' is-warn' : ''}`} role="status">
            <span className="status-dot" />
            <span>{busy ? 'Thinking' : pending ? 'Review' : 'Ready'}</span>
          </span>

          <div className="taskbar-divider" aria-hidden="true" />

          <div className="source-pills" role="group" aria-label="Database connection">
            <button
              type="button"
              className={`source-pill${backend === 'sqlite' ? ' is-active' : ''}`}
              disabled={locked}
              onClick={() => backend !== 'sqlite' && onSwitchBackend('sqlite')}
            >
              SQLite
            </button>
            <button
              type="button"
              className={`source-pill tunnel-pill${backend === 'postgres' ? ' is-active' : ''}${pgTunnel?.connected ? ' is-connected' : ''}`}
              disabled={locked}
              title={pgTunnel?.connected ? `Connected: ${pgTunnel.masked_url} (${pgTunnel.schema})` : 'Connect your own Supabase / PostgreSQL URI via secure session tunnel'}
              onClick={onOpenTunnel}
            >
              {pgTunnel?.connected ? <span className="tunnel-live-dot" aria-hidden="true" /> : <PlugZap size={12} aria-hidden="true" />}
              <span>{pgTunnel?.connected ? (pgTunnel.label || 'PG Tunnel') : 'Connect PG Tunnel'}</span>
            </button>
          </div>

          {/* Hierarchical Schema Dropdown Menu (Databases -> Tables -> Columns/PK/FK) */}
          <div className="db-dropdown-wrap" ref={menuRef}>
            <button
              type="button"
              className={`db-trigger${dbMenuOpen ? ' is-open' : ''}`}
              ref={triggerRef}
              disabled={locked}
              onClick={() => setDbMenuOpen(open => !open)}
              aria-expanded={dbMenuOpen}
              aria-haspopup="dialog"
            >
              <Database size={14} />
              <span className="db-trigger-name">{activeDb || (catalogDatabases.length ? 'Browse Schemas' : catalogPending ? 'Loading…' : 'No databases')}</span>
              {catalogDatabases.length > 0 && (
                <span className="db-trigger-count">{catalogDatabases.length}</span>
              )}
              <ChevronDown size={14} className="db-trigger-caret" />
            </button>

            {dbMenuOpen && (
              <div className="db-popover schema-dropdown" role="dialog" aria-label="Database and Table Schema Inspector">
                <div className="db-popover-head">
                  <span>Schemas ({catalogDatabases.length} DBs)</span>
                  <button type="button" className="micro-link" onClick={onRefresh} title="Refresh schemas">
                    <RefreshCw size={12} className={loading ? 'spin' : undefined} /> Refresh
                  </button>
                </div>
                {catalogDatabases.length === 0 ? (
                  <div className="db-popover-empty">
                    {catalogPending ? (
                      <p>Inspecting databases and schemas…</p>
                    ) : (
                      <>
                        <p>No databases in workspace yet.</p>
                        <button type="button" className="button primary" onClick={() => { setDbMenuOpen(false); onSample(false); }}>
                          Load sample database
                        </button>
                      </>
                    )}
                  </div>
                ) : (
                  <div className="schema-tree-list">
                    {catalogDatabases.map(db => {
                      const isActive = db.name === activeDb;
                      const isExpanded = expandedDb === db.name;
                      const checkedTables = selectedContext[db.name] ?? [];
                      const isChecked = db.name in selectedContext;
                      const totalCols = db.relations.reduce((s, r) => s + (r.columns?.length ?? 0), 0);
                      return (
                        <div key={db.name} className={`tree-db-node${isActive ? ' is-active' : ''}`}>
                          <div className="tree-db-row">
                            <button
                              type="button"
                              className={`check-box${isChecked ? ' is-checked' : ''}`}
                              aria-label={`Include ${db.name} in consideration`}
                              aria-pressed={isChecked}
                              onClick={() => onToggleDbCheck(db.name, db.relations.map(r => r.name))}
                            >
                              {isChecked && <Check size={11} strokeWidth={3} />}
                            </button>
                            <button
                              type="button"
                              className="tree-db-expand"
                              onClick={() => {
                                setExpandedDb(prev => (prev === db.name ? '' : db.name));
                                onSelectActiveDb(db.name);
                              }}
                              aria-expanded={isExpanded}
                            >
                              {isExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                              <strong className="tree-db-name">{db.name}</strong>
                              <span className="tree-db-stats">
                                {db.relations.length} tbl · {totalCols} col · {(db.total_rows ?? 0).toLocaleString()} rows
                              </span>
                            </button>
                          </div>

                          {isExpanded && (
                            <div className="tree-tables-wrap">
                              {db.relations.length === 0 ? (
                                <p className="tree-empty muted">No tables yet</p>
                              ) : (
                                db.relations.map(rel => {
                                  const tblKey = `${db.name}.${rel.name}`;
                                  const tblOpen = expandedTable === tblKey;
                                  const tblChecked = checkedTables.includes(rel.name);
                                  return (
                                    <div key={tblKey} className="tree-table-node">
                                      <div className="tree-table-row">
                                        <button
                                          type="button"
                                          className={`check-box${tblChecked ? ' is-checked' : ''}`}
                                          aria-label={`Select ${tblKey}`}
                                          aria-pressed={tblChecked}
                                          onClick={() => onToggleTableCheck(db.name, rel.name)}
                                        >
                                          {tblChecked && <Check size={10} strokeWidth={3} />}
                                        </button>
                                        <button
                                          type="button"
                                          className="tree-table-expand"
                                          onClick={() => setExpandedTable(prev => (prev === tblKey ? '' : tblKey))}
                                          aria-expanded={tblOpen}
                                        >
                                          {tblOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                                          <Table2 size={13} />
                                          <span>{rel.name}</span>
                                          <small>
                                            {rel.columns.length} cols
                                            {rel.row_count != null ? ` · ${rel.row_count_estimated ? '≈' : ''}${rel.row_count.toLocaleString()} rows` : ''}
                                          </small>
                                        </button>
                                      </div>

                                      {tblOpen && (
                                        <ul className="tree-cols-list">
                                          {rel.columns.map(col => {
                                            const fk = rel.foreign_keys?.find(f => f.from === col.name);
                                            return (
                                              <li key={col.name}>
                                                <span className="tree-col-name">
                                                  {!!col.pk && <KeyRound size={10} className="col-pk" title="Primary Key" />}
                                                  {fk && <Link2 size={10} className="col-fk" title={`FK -> ${fk.table}.${fk.to || 'pk'}`} />}
                                                  <span>{col.name}</span>
                                                </span>
                                                <span className="tree-col-meta">
                                                  {!!col.pk && <em className="pk-tag">PK</em>}
                                                  {col.not_null && <em className="nn-tag">NN</em>}
                                                  <code>{col.type || 'ANY'}</code>
                                                </span>
                                              </li>
                                            );
                                          })}
                                        </ul>
                                      )}
                                    </div>
                                  );
                                })
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
                <div className="db-popover-foot">
                  <button type="button" className="micro-btn" onClick={() => { setDbMenuOpen(false); onUpload(); }}>
                    <UploadCloud size={13} /> Import .db / CSV
                  </button>
                  {!catalogDatabases.some(d => d.name === 'retail_demo') && (
                    <button type="button" className="micro-btn" onClick={() => { setDbMenuOpen(false); onSample(false); }}>
                      <Sparkles size={13} /> Load sample
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        <nav className="view-tabs" aria-label="Workspace view">
          <button type="button" className={`view-tab${viewTab === 'schema' ? ' is-active' : ''}`} onClick={() => onViewTab('schema')}>
            <LayoutGrid size={14} /><span>Explorer</span>
          </button>
          <button type="button" className={`view-tab${viewTab === 'data' ? ' is-active' : ''}`} onClick={() => onViewTab('data')}>
            <Table2 size={14} /><span>Data</span>
          </button>
          <button type="button" className={`view-tab${viewTab === 'results' ? ' is-active' : ''}`} onClick={() => onViewTab('results')}>
            <Code2 size={14} /><span>Results & SQL</span>
            {hasResult && <span className="tab-dot" aria-hidden="true" />}
          </button>
        </nav>

        <div className="taskbar-right">
          <button
            type="button"
            className="taskbar-btn"
            onClick={() => onOpenSchemaCards?.(activeDb)}
            title="Open Database Schema Cards (ER diagrams & key layouts)"
          >
            <Layers size={15} />
            <span className="btn-label">Cards</span>
          </button>
          <button
            type="button"
            className="icon-button"
            onClick={onOpenGuide}
            title="Workspace tour & Anuj's quick guide"
            aria-label="Open workspace guide"
          >
            <Compass size={15} />
          </button>
          <button type="button" className="taskbar-btn" onClick={onOpenSessions} title="Switch or create chat sessions">
            <MessageSquare size={15} />
            <span className="btn-label">Sessions</span>
            {sessionsCount > 1 && <span className="session-badge">{sessionsCount}</span>}
          </button>
          <button type="button" className="taskbar-btn" disabled={locked} onClick={onUpload} title="Import .db, CSV, Parquet, Excel, or JSON">
            <UploadCloud size={15} />
            <span className="btn-label">Import</span>
          </button>
          <button type="button" className="taskbar-btn" disabled={!idle} onClick={onNewChat} title="New chat session">
            <Plus size={15} />
            <span className="btn-label">New</span>
          </button>
          <button
            type="button"
            className="icon-button"
            title="Refresh schemas"
            aria-label="Refresh schemas"
            disabled={!session || loading}
            onClick={onRefresh}
          >
            <RefreshCw size={15} className={loading ? 'spin' : undefined} />
          </button>
          <button
            type="button"
            className={`pill-toggle${particles ? ' is-on' : ''}`}
            onClick={onToggleParticles}
            title={particles ? 'Hide ambient particles' : 'Show ambient particles'}
            aria-pressed={particles}
          >
            <Sparkles size={13} />
          </button>
          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          <button
            type="button"
            className={`taskbar-btn${authUser ? ' is-authed' : ''}`}
            onClick={onOpenAuth}
            title={authUser ? `Google account: ${authUser.displayName || authUser.email}` : 'Sign in with Google to save chats'}
          >
            {authUser ? <UserCheck size={15} /> : <LogIn size={15} />}
            <span className="btn-label">{authUser ? (authUser.displayName?.split(' ')[0] || 'Google') : 'Sign in'}</span>
          </button>
        </div>
      </div>

      {/* Upper Consideration Strip */}
      <div className="taskbar-consideration">
        <div className="consideration-group">
          <span className="consideration-label">
            <Layers size={12} /> DATABASES
          </span>
          <div className="consideration-pills">
            {catalogDatabases.map(db => {
              const isActive = db.name === activeDb;
              const isChecked = db.name in selectedContext;
              const selCount = (selectedContext[db.name] ?? []).length;
              return (
                <div key={db.name} className={`db-chip${isActive ? ' is-active' : ''}${isChecked ? ' is-checked' : ''}`}>
                  <button
                    type="button"
                    className={`chip-check${isChecked ? ' is-checked' : ''}`}
                    aria-label={`Check ${db.name} database for consideration`}
                    aria-pressed={isChecked}
                    disabled={locked}
                    onClick={() => onToggleDbCheck(db.name, db.relations.map(r => r.name))}
                  >
                    {isChecked && <Check size={10} strokeWidth={3} />}
                  </button>
                  <button
                    type="button"
                    className="chip-label"
                    disabled={locked}
                    onClick={() => onSelectActiveDb(db.name)}
                    title={`${db.name}: ${db.relations.length} tables, ${(db.total_rows ?? 0).toLocaleString()} rows`}
                  >
                    <span>{db.name}</span>
                    <small>{selCount > 0 ? `${selCount}/${db.relations.length}` : db.relations.length}</small>
                  </button>
                </div>
              );
            })}
            {catalogDatabases.length === 0 && (
              catalogPending ? (
                <span className="micro-pill-action" role="status">Loading…</span>
              ) : (
                <button type="button" className="micro-pill-action" disabled={locked} onClick={() => onSample(false)}>
                  <Sparkles size={12} /> Load retail_demo
                </button>
              )
            )}
          </div>
        </div>

        {activeRelations.length > 0 && (
          <div className="consideration-group consideration-tables">
            <span className="consideration-label">TABLES</span>
            <div className="consideration-pills">
              {activeRelations.slice(0, 7).map(rel => {
                const checked = (selectedContext[activeDb] ?? []).includes(rel.name);
                return (
                  <button
                    key={rel.name}
                    type="button"
                    className={`table-pill${checked ? ' is-checked' : ''}`}
                    onClick={() => onToggleTableCheck(activeDb, rel.name)}
                    aria-pressed={checked}
                  >
                    <span className="table-pill-check">{checked ? <Check size={10} strokeWidth={3} /> : <Table2 size={11} />}</span>
                    <span>{rel.name}</span>
                  </button>
                );
              })}
              {activeRelations.length > 7 && (
                <span className="more-tables-hint">+{activeRelations.length - 7} more</span>
              )}
            </div>
          </div>
        )}

        <div className="consideration-tools">
          {catalogDatabases.length > 1 && (
            <button
              type="button"
              className={`micro-toggle${showAllDbs ? ' is-on' : ''}`}
              onClick={onToggleShowAllDbs}
              title="Show all databases or only focused database"
            >
              {showAllDbs ? 'All DBs' : 'Focused DB'}
            </button>
          )}
          <div className="search-box">
            <Search size={13} />
            <input
              type="search"
              value={searchQuery}
              onChange={event => onSearchChange(event.target.value)}
              placeholder="Filter tables or columns…"
              aria-label="Filter tables or columns"
            />
            {searchQuery && (
              <button type="button" className="search-clear" onClick={() => onSearchChange('')} aria-label="Clear filter">
                <X size={12} />
              </button>
            )}
          </div>
          {(selectedDbNames.length > 0 || totalSelectedTables > 0) ? (
            <button type="button" className="micro-btn subtle" onClick={onClearSelection}>
              Clear ({totalSelectedTables || selectedDbNames.length})
            </button>
          ) : activeRelations.length > 0 ? (
            <button
              type="button"
              className="micro-btn subtle"
              onClick={() => onSelectAllTables(activeDb, activeRelations.map(r => r.name))}
            >
              Select all
            </button>
          ) : null}
        </div>
      </div>
    </header>
  );
}
