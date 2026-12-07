import { useEffect, useRef, useState } from 'react';
import { api, openSession } from './api.js';
import { Conversation } from './Conversation.jsx';
import { Explorer } from './Explorer.jsx';
import { SessionsDrawer } from './SessionsDrawer.jsx';
import { TopTaskbar } from './TopTaskbar.jsx';
import { Upload } from './Upload.jsx';
import './workspace.css';

const SESSION_KEY = 'quarry-workspace';

export default function Workspace({
  initialSample,
  focusMain,
  theme,
  onToggleTheme,
  particles,
  onToggleParticles,
  onGoHome,
}) {
  const [session, setSession] = useState(null);
  const [sessionsList, setSessionsList] = useState([]);
  const [sessionsOpen, setSessionsOpen] = useState(false);
  const [catalogData, setCatalogData] = useState(null);
  const [version, setVersion] = useState(0);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [changing, setChanging] = useState(false);
  const [argusLoading, setArgusLoading] = useState(false);
  const [upload, setUpload] = useState(false);
  const [start, setStart] = useState(0);
  const [viewTab, setViewTab] = useState('schema');
  const [chatMode, setChatMode] = useState('sql');
  const [searchQuery, setSearchQuery] = useState('');
  const [showAllDbs, setShowAllDbs] = useState(true);
  const [selectedContext, setSelectedContext] = useState({});

  const mutation = useRef(false);
  const turnAttempt = useRef(null);
  const main = useRef(null);
  const composerRef = useRef(null);
  const sampleRequested = useRef(false);

  const id = session?.id;
  const backend = session?.backend;
  const activeDb = session?.active_db;
  const busy = session?.busy;
  const idle = !!session && !busy && !changing;
  const locked = !idle || !!session?.pending;
  const catalogDatabases = catalogData?.backend === backend ? (catalogData?.databases ?? []) : [];
  const crossDbLinks = catalogData?.backend === backend ? (catalogData?.cross_db_links ?? []) : [];
  const refresh = () => setVersion(value => value + 1);

  async function refreshSessions() {
    try {
      const data = await api('/sessions');
      setSessionsList(data.sessions ?? []);
    } catch { /* ignore */ }
  }

  useEffect(() => {
    if (focusMain) main.current?.focus({ preventScroll: true });
  }, [focusMain]);

  useEffect(() => {
    let active = true;
    setError('');
    openSession()
      .then(value => {
        if (!active) return;
        setSession(value);
        if (value.selected_context && Object.keys(value.selected_context).length > 0) {
          setSelectedContext(value.selected_context);
        }
        refreshSessions();
      })
      .catch(failure => { if (active) setError(failure.message); });
    return () => { active = false; };
  }, [start]);

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    if (!catalogData) setCatalogLoading(true);
    setCatalogError('');
    api('/explorer/catalog', { id, signal: controller.signal })
      .then(data => {
        if (controller.signal.aborted) return;
        setCatalogData(data);
        if (activeDb && data.databases.length > 0 && !data.databases.some(d => d.name === activeDb)) {
          chooseDatabase(data.databases[0].name);
        }
        setSelectedContext(prev => {
          const dbMap = new Map(data.databases.map(d => [d.name, new Set(d.relations.map(r => r.name))]));
          const next = {};
          let changed = false;
          for (const [db, tables] of Object.entries(prev)) {
            const validTables = dbMap.get(db);
            if (!validTables) { changed = true; continue; }
            const kept = tables.filter(t => validTables.has(t));
            if (kept.length !== tables.length) changed = true;
            if (kept.length > 0 || tables.length === 0) next[db] = kept;
            else changed = true;
          }
          return changed ? next : prev;
        });
      })
      .catch(failure => {
        if (!controller.signal.aborted) setCatalogError(failure.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setCatalogLoading(false);
      });
    return () => controller.abort();
  }, [id, backend, activeDb, version]);

  useEffect(() => {
    if (!busy || !id) return;
    const controller = new AbortController();
    let timer;
    let pollFailures = 0;

    async function check() {
      try {
        const update = await api('/session/activity', { id, signal: controller.signal });
        if (controller.signal.aborted) return;
        pollFailures = 0;
        if (update.busy) {
          setError('');
          setSession(previous => ({ ...previous, activity: update.activity }));
          timer = window.setTimeout(check, 550);
          return;
        }
        const value = await api('/session', { id, signal: controller.signal });
        if (controller.signal.aborted) return;
        setError('');
        setSession(value);
        refreshSessions();
        if (!value.pending) setVersion(previous => previous + 1);
      } catch (failure) {
        if (controller.signal.aborted) return;
        if (failure.status === 404) {
          setSession(null);
          setError(failure.message);
          return;
        }
        pollFailures += 1;
        if (pollFailures >= 4) setError(failure.message);
        timer = window.setTimeout(check, 1500);
      }
    }

    timer = window.setTimeout(check, 320);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [id, busy]);

  async function mutate(operation, { bubble = false, reload = false } = {}) {
    if (!id || mutation.current) {
      if (bubble) throw new Error('The workspace is busy. Try again in a moment.');
      return false;
    }
    mutation.current = true;
    setChanging(true);
    setError('');
    setNotice('');
    try {
      const value = await operation();
      setSession(value);
      refreshSessions();
      if (reload) refresh();
      return true;
    } catch (failure) {
      if (failure.status === 404) {
        try { await api('/session', { id }); } catch (status) { if (status.status === 404) setSession(null); }
      }
      if (bubble) throw failure;
      setError(failure.message);
      return false;
    } finally {
      mutation.current = false;
      setChanging(false);
    }
  }

  const change = (path, body, method = 'POST') => api(path, { method, id, body });

  const chooseDatabase = database => mutate(() => change('/session/database', { database }, 'PUT'));

  const switchBackend = source => mutate(async () => {
    setSelectedContext({});
    return change('/session/source', { backend: source }, 'PUT');
  }, { reload: true });

  const send = (text, decision) => mutate(async () => {
    const selectedDatabases = Object.keys(selectedContext);
    const activeTables = activeDb ? (selectedContext[activeDb] ?? []) : [];
    const selectedTables = activeTables.length > 0
      ? activeTables
      : Object.values(selectedContext).flat();
    const turn = {
      text,
      decision,
      interrupt_id: session.pending?.id,
      selected_databases: selectedDatabases,
      selected_tables: selectedTables,
      selected_context: selectedContext,
      auto_discover: true,
    };
    const key = JSON.stringify([id, turn]);
    const retry = turnAttempt.current?.key === key;
    const requestId = retry ? turnAttempt.current.requestId : crypto.randomUUID();
    turnAttempt.current = { key, requestId };
    const value = await change('/session/turns', { ...turn, request_id: requestId });
    turnAttempt.current = null;
    if (retry && !value.busy) refresh();
    return value;
  });

  async function analyzeWithArgus(target = {}) {
    if (!id || argusLoading) return;
    setArgusLoading(true);
    setError('');
    try {
      const updated = await api('/argus/analyze', { method: 'POST', id, body: target });
      setSession(updated);
      setViewTab('argus');
      refreshSessions();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setArgusLoading(false);
    }
  }

  async function askArgus(question) {
    if (!id || argusLoading) return false;
    setArgusLoading(true);
    setError('');
    try {
      const updated = await api('/argus/ask', { method: 'POST', id, body: { question } });
      setSession(updated);
      refreshSessions();
      return true;
    } catch (failure) {
      setError(failure.message);
      return false;
    } finally {
      setArgusLoading(false);
    }
  }

  async function createNewSession() {
    if (busy || changing) return;
    try {
      const created = await api('/sessions', { method: 'POST', body: { selected_context: selectedContext } });
      try { sessionStorage.setItem(SESSION_KEY, created.id); } catch { /* ignore */ }
      setSession(created);
      setChatMode('sql');
      setSessionsOpen(false);
      refreshSessions();
      refresh();
    } catch (failure) {
      setError(failure.message);
    }
  }

  async function selectExistingSession(sessionId) {
    if (busy || changing) return;
    try {
      const loaded = await api(`/sessions/${sessionId}/select`, { method: 'POST' });
      try { sessionStorage.setItem(SESSION_KEY, loaded.id); } catch { /* ignore */ }
      setSession(loaded);
      setSelectedContext(loaded.selected_context ?? {});
      setChatMode('sql');
      setSessionsOpen(false);
      refresh();
    } catch (failure) {
      setError(failure.message);
    }
  }

  async function deleteExistingSession(sessionId) {
    try {
      await api(`/sessions/${sessionId}`, { method: 'DELETE' });
      const list = await api('/sessions');
      const remaining = list.sessions ?? [];
      setSessionsList(remaining);
      if (sessionId === id && remaining.length > 0) {
        await selectExistingSession(remaining[0].id);
      }
    } catch (failure) {
      setError(failure.message);
    }
  }

  const sample = withReport => mutate(async () => {
    const value = await change('/sample');
    setSession(value);
    setNotice('Sample database retail_demo is ready.');
    if (withReport) {
      const reported = await change('/sample/report');
      setViewTab('results');
      return reported;
    }
    return value;
  }, { reload: true });

  useEffect(() => {
    if (!initialSample || !idle || sampleRequested.current || session.pending) return;
    sampleRequested.current = true;
    window.history.replaceState(null, '', '/workspace');
    sample(true);
  }, [initialSample, idle, session?.pending]);

  function importFiles(body) {
    return mutate(async () => {
      const imported = await change('/imports', body);
      const count = imported.tables.length;
      const rowCount = imported.tables.reduce((total, table) => total + table.rows, 0);
      setSelectedContext({ [imported.session.active_db]: imported.tables.map(t => t.name) });
      setNotice(`Imported ${count} ${count === 1 ? 'table' : 'tables'} (${rowCount.toLocaleString()} rows) into ${imported.session.active_db}.`);
      setViewTab('schema');
      return imported.session;
    }, { bubble: true, reload: true });
  }

  function toggleDbCheck(dbName, allTableNames) {
    let checking = false;
    setSelectedContext(prev => {
      const existing = prev[dbName];
      const next = { ...prev };
      if (existing && (allTableNames.length === 0 || existing.length === allTableNames.length)) {
        delete next[dbName];
      } else {
        next[dbName] = [...allTableNames];
        checking = true;
      }
      return next;
    });
    if (checking && dbName !== activeDb && !locked) {
      chooseDatabase(dbName);
    }
  }

  function toggleTableCheck(dbName, tableName) {
    let checking = false;
    setSelectedContext(prev => {
      const current = prev[dbName] ?? [];
      const exists = current.includes(tableName);
      const next = { ...prev };
      if (exists) {
        const remaining = current.filter(name => name !== tableName);
        if (remaining.length > 0) next[dbName] = remaining;
        else delete next[dbName];
      } else {
        next[dbName] = [...current, tableName];
        checking = true;
      }
      return next;
    });
    if (checking && !locked && dbName !== activeDb) {
      chooseDatabase(dbName);
    }
  }

  function selectAllTables(dbName, allTableNames) {
    if (!dbName || !allTableNames.length) return;
    setSelectedContext(prev => ({ ...prev, [dbName]: [...allTableNames] }));
  }

  function clearSelection() {
    setSelectedContext({});
  }

  return (
    <div className="studio-shell">
      <TopTaskbar
        session={session}
        sessionsCount={sessionsList.length}
        catalogDatabases={catalogDatabases}
        supabaseConfigured={!!catalogData?.supabase_configured}
        activeDb={activeDb}
        selectedContext={selectedContext}
        viewTab={viewTab}
        onViewTab={setViewTab}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        showAllDbs={showAllDbs}
        onToggleShowAllDbs={() => setShowAllDbs(v => !v)}
        onSwitchBackend={switchBackend}
        onSelectActiveDb={chooseDatabase}
        onToggleDbCheck={toggleDbCheck}
        onToggleTableCheck={toggleTableCheck}
        onSelectAllTables={selectAllTables}
        onClearSelection={clearSelection}
        onRefresh={refresh}
        onNewChat={createNewSession}
        onOpenSessions={() => { refreshSessions(); setSessionsOpen(true); }}
        onUpload={() => setUpload(true)}
        onSample={sample}
        loading={catalogLoading}
        locked={locked}
        idle={idle}
        theme={theme}
        onToggleTheme={onToggleTheme}
        particles={particles}
        onToggleParticles={onToggleParticles}
        onGoHome={onGoHome}
        hasResult={!!session?.last_run}
        hasArgus={!!session?.argus_report}
      />

      <main ref={main} id="main" className="studio-main" tabIndex={-1}>
        {error && (
          <div className="studio-toast inline-error" role="alert">
            <span>{error}</span>
            {!session && (
              <button type="button" className="button text-button" onClick={() => setStart(v => v + 1)}>Reconnect</button>
            )}
          </div>
        )}
        {!session && !error && (
          <p className="studio-toast muted" role="status">Connecting to local Quarry workspace…</p>
        )}
        {notice && (
          <div className="studio-toast notice" role="status">
            <span>{notice}</span>
            <button type="button" className="micro-link" onClick={() => setNotice('')}>Dismiss</button>
          </div>
        )}

        <Explorer
          session={session}
          catalogDatabases={catalogDatabases}
          crossDbLinks={crossDbLinks}
          loading={catalogLoading}
          error={catalogError}
          refresh={refresh}
          viewTab={viewTab}
          onViewTab={setViewTab}
          searchQuery={searchQuery}
          showAllDbs={showAllDbs}
          selectedContext={selectedContext}
          onToggleDbCheck={toggleDbCheck}
          onToggleTableCheck={toggleTableCheck}
          onSelectActiveDb={chooseDatabase}
          onAnalyzeWithArgus={analyzeWithArgus}
          onAskArgusFocus={() => {
            composerRef.current?.focus();
          }}
          argusLoading={argusLoading}
          loadSample={() => sample(false)}
          runReport={() => mutate(() => change('/sample/report'))}
          onUpload={() => setUpload(true)}
          locked={locked}
        />
      </main>

      <Conversation
        session={session}
        catalogDatabases={catalogDatabases}
        selectedContext={selectedContext}
        onToggleTableCheck={toggleTableCheck}
        onToggleDbCheck={toggleDbCheck}
        onClearSelection={clearSelection}
        onSelectActiveDb={chooseDatabase}
        disabled={!idle}
        chatMode={chatMode}
        onChatModeChange={setChatMode}
        argusLoading={argusLoading}
        onTurn={send}
        onAskArgus={askArgus}
        onAnalyzeWithArgus={() => {
          composerRef.current?.focus();
        }}
        onUpload={() => setUpload(true)}
        onSample={() => sample(true)}
        onOpenResults={() => setViewTab('results')}
        composerRefExternal={composerRef}
      />

      <SessionsDrawer
        open={sessionsOpen}
        sessions={sessionsList}
        activeSessionId={id}
        onClose={() => setSessionsOpen(false)}
        onSelectSession={selectExistingSession}
        onCreateSession={createNewSession}
        onDeleteSession={deleteExistingSession}
      />

      {upload && <Upload onClose={() => setUpload(false)} onImport={importFiles} />}
    </div>
  );
}
