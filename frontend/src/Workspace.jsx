import { lazy, startTransition, Suspense, useEffect, useRef, useState } from 'react';
import {
  api,
  cacheWorkspaceState,
  getActiveOwner,
  hasSavedAccount,
  openSession,
  readCachedWorkspaceState,
  rememberSession,
  setAuthOwner,
} from './api.js';
import { Conversation } from './Conversation.jsx';
import { DatabaseCardsModal } from './DatabaseCardsModal.jsx';
import { sortCatalogDatabases } from './databaseMeta.js';
import { Explorer } from './Explorer.jsx';
import { SessionsDrawer } from './SessionsDrawer.jsx';
import { TopTaskbar } from './TopTaskbar.jsx';
import { Upload } from './Upload.jsx';
import { hasSeenWorkspaceWelcome, WorkspaceWelcomeGuide } from './WorkspaceWelcomeGuide.jsx';
import './workspace.css';

const AuthModal = lazy(() => import('./AuthModal.jsx').then(module => ({ default: module.AuthModal })));
const PostgresTunnelModal = lazy(() => import('./PostgresTunnelModal.jsx').then(module => ({ default: module.PostgresTunnelModal })));

export default function Workspace(props) {
  const [identity, setIdentity] = useState(() => hasSavedAccount() ? null : { user: null, owner: getActiveOwner() });
  useEffect(() => {
    let active = true;
    let unsubscribe;
    function applyUser(user) {
      if (!active) return;
      const isGoogleUser = Boolean(
        user?.uid && (
          !Array.isArray(user.providerData)
          || user.providerData.length === 0
          || user.providerData.some(p => p?.providerId === 'google.com')
        ),
      );
      const validUser = isGoogleUser ? user : null;
      setAuthOwner(validUser);
      const owner = getActiveOwner();
      setIdentity(current => current?.user === validUser && current?.owner === owner ? current : { user: validUser, owner });
    }
    import('./firebase.js')
      .then(({ onAuthStateChange }) => { if (active) unsubscribe = onAuthStateChange(applyUser); })
      .catch(() => applyUser(null));
    return () => { active = false; unsubscribe?.(); };
  }, []);
  if (!identity) return <main id="main" className="workspace-loading" role="status">Opening workspace…</main>;
  return <WorkspaceSession key={identity.owner} {...props} authUser={identity.user} owner={identity.owner} />;
}

function WorkspaceSession({
  initialSample,
  focusMain,
  theme,
  onToggleTheme,
  particles,
  onToggleParticles,
  onGoHome,
  authUser,
  owner,
  warpActive = false,
}) {
  const [cachedInit] = useState(readCachedWorkspaceState);
  const [session, setSession] = useState(null);
  const [connected, setConnected] = useState(false);
  const [sessionsList, setSessionsList] = useState([]);
  const [sessionsOpen, setSessionsOpen] = useState(false);
  const [catalogData, setCatalogData] = useState(() => (
    cachedInit?.catalogData?.databases?.length ? cachedInit.catalogData : null
  ));
  const [version, setVersion] = useState(0);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [changing, setChanging] = useState(false);
  const [upload, setUpload] = useState(false);
  const [start, setStart] = useState(0);
  const [viewTab, setViewTab] = useState(() => {
    const saved = cachedInit?.viewTab;
    return saved && saved !== 'argus' ? saved : 'schema';
  });
  const [searchQuery, setSearchQuery] = useState('');
  const [showAllDbs, setShowAllDbs] = useState(true);
  const [selectedContext, setSelectedContext] = useState(() => cachedInit?.selectedContext ?? {});
  const [authOpen, setAuthOpen] = useState(false);
  const [tunnelOpen, setTunnelOpen] = useState(false);
  const [authBannerDismissed, setAuthBannerDismissed] = useState(false);
  const [schemaCards, setSchemaCards] = useState({ open: false, db: '' });
  const [guideOpen, setGuideOpen] = useState(false);
  const [prefillRequest, setPrefillRequest] = useState(null);
  const welcomeChecked = useRef(false);

  const mutation = useRef(false);
  const sessionsRequest = useRef(null);
  const turnAttempt = useRef(null);
  const main = useRef(null);
  const composerRef = useRef(null);
  const sampleRequested = useRef(false);

  const id = session?.id;
  const backend = session?.backend;
  const activeDb = session?.active_db;
  const busy = session?.busy;
  const idle = connected && !!session && !busy && !changing;
  const locked = !idle || !!session?.pending;
  const effectiveBackend = backend ?? catalogData?.backend;
  const catalogReady = Boolean(catalogData && catalogData.backend === effectiveBackend);
  const catalogDatabases = catalogReady ? sortCatalogDatabases(catalogData?.databases ?? []) : [];
  const crossDbLinks = catalogReady ? (catalogData?.cross_db_links ?? []) : [];
  const catalogPending = !error && (!connected || (catalogLoading && !catalogReady) || (!catalogReady && !catalogError));
  const sourceUnavailable = activeDb && backend && catalogData?.backend === backend && !catalogDatabases.some(db => db.name === activeDb);
  const refresh = () => setVersion(value => value + 1);

  useEffect(() => {
    if (!connected || warpActive || welcomeChecked.current) return;
    welcomeChecked.current = true;
    if (hasSeenWorkspaceWelcome(owner)) return;
    const t = window.setTimeout(() => setGuideOpen(true), 260);
    return () => window.clearTimeout(t);
  }, [connected, warpActive, owner]);

  const openSchemaCards = dbName => setSchemaCards({ open: true, db: dbName || activeDb || catalogDatabases[0]?.name || '' });

  async function refreshSessions() {
    sessionsRequest.current?.abort();
    const controller = new AbortController();
    sessionsRequest.current = controller;
    try {
      const data = await api('/sessions', { owner, signal: controller.signal, timeoutMs: 10000 });
      if (!controller.signal.aborted) setSessionsList(data.sessions ?? []);
    } catch { /* ignore */ }
  }

  useEffect(() => () => sessionsRequest.current?.abort(), []);

  useEffect(() => {
    if (focusMain) main.current?.focus({ preventScroll: true });
  }, [focusMain]);

  useEffect(() => {
    if (!id || !connected) return;
    cacheWorkspaceState({
      sessionId: id,
      viewTab,
      selectedContext,
      catalogData: catalogData?.backend === backend ? catalogData : undefined,
    }, owner);
  }, [id, connected, viewTab, selectedContext, catalogData, backend, owner]);

  useEffect(() => {
    let active = true;
    setConnected(false);
    setError('');
    openSession(owner)
      .then(value => {
        if (!active) return;
        setSession(value);
        setConnected(true);
        if (value.id !== (cachedInit?.sessionId ?? cachedInit?.session?.id) || !cachedInit?.selectedContext) {
          setSelectedContext(value.selected_context ?? {});
        }
        refreshSessions();
      })
      .catch(failure => { if (active) setError(failure.message); });
    return () => { active = false; };
  }, [start, owner, cachedInit]);

  useEffect(() => {
    if (!id || !connected) return;
    const controller = new AbortController();
    setCatalogLoading(true);
    setCatalogError('');
    api('/explorer/catalog', { id, owner, signal: controller.signal, timeoutMs: 20000 })
      .then(data => {
        if (controller.signal.aborted) return;
        const dbMap = new Map(data.databases.map(d => [d.name, d.error ? null : new Set(d.relations.map(r => r.name))]));
        startTransition(() => {
          setCatalogData(data);
          setSelectedContext(prev => {
            const next = {};
            let changed = false;
            for (const [db, tables] of Object.entries(prev)) {
              if (!dbMap.has(db)) { changed = true; continue; }
              const validTables = dbMap.get(db);
              const kept = validTables ? tables.filter(t => validTables.has(t)) : tables;
              if (kept.length !== tables.length) changed = true;
              if (kept.length > 0 || tables.length === 0) next[db] = kept;
            }
            return changed ? next : prev;
          });
        });
      })
      .catch(failure => {
        if (!controller.signal.aborted) setCatalogError(failure.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setCatalogLoading(false);
      });
    return () => controller.abort();
  }, [id, connected, backend, version, owner]);

  function applySession(value) {
    const runChanged = value.last_run?.run_id !== session?.last_run?.run_id;
    const tablesChanged = Object.keys(value.last_run?.changed_tables ?? {}).length > 0;
    const databaseRemoved = session?.active_db && !value.active_db && !value.pending;
    if (value.catalog_revision !== session?.catalog_revision || (runChanged && (tablesChanged || databaseRemoved))) {
      refresh();
    }
    setSession(value);
    if (sessionsOpen) refreshSessions();
  }

  function turnConnectionIssue(failure) {
    if (failure?.status === 404 || failure?.status === 403) {
      setSession(null);
      setConnected(false);
    }
    setError(failure?.message ?? '');
  }

  async function mutate(operation, { bubble = false, reload = false, switchChat = false } = {}) {
    if (!idle || mutation.current) {
      if (bubble) throw new Error('The workspace is busy. Try again in a moment.');
      return false;
    }
    mutation.current = true;
    setChanging(true);
    setError('');
    setNotice('');
    try {
      const value = await operation();
      if (switchChat) {
        rememberSession(value.id, owner);
        setSession(value);
        setSelectedContext(value.selected_context ?? {});
        setViewTab('schema');
        setSessionsOpen(false);
        refreshSessions();
      } else {
        applySession(value);
      }
      if (reload) refresh();
      return true;
    } catch (failure) {
      if (failure.status === 404) {
        try { await api('/session', { id, owner, timeoutMs: 10000 }); }
        catch (status) { if (status.status === 404) turnConnectionIssue(status); }
      }
      if (bubble) throw failure;
      setError(failure.message);
      return false;
    } finally {
      mutation.current = false;
      setChanging(false);
    }
  }

  const change = (path, body, method = 'POST', timeoutMs) => api(path, { method, id, body, owner, timeoutMs });

  const chooseDatabase = database => mutate(() => change('/session/database', { database }, 'PUT'));

  const switchBackend = source => mutate(async () => {
    const value = await change('/session/source', { backend: source }, 'PUT');
    setSelectedContext({});
    return value;
  });

  const testTunnel = payload => change('/session/postgres/test', payload, 'POST', 15000);

  const connectTunnel = payload => mutate(async () => {
    const value = await change('/session/postgres/connect', payload, 'POST', 20000);
    setSelectedContext({});
    setNotice(`Connected PostgreSQL tunnel (${value.pg_tunnel?.label || value.active_db}). Read-only mode active.`);
    return value;
  }, { bubble: true, reload: true });

  const disconnectTunnel = () => mutate(async () => {
    const value = await change('/session/postgres', undefined, 'DELETE', 10000);
    setSelectedContext({});
    setNotice('PostgreSQL tunnel disconnected. Credentials cleared from memory.');
    return value;
  }, { bubble: true, reload: true });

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
      ...(decision === 'approve' && session.pending
        ? {
            plan_hash: session.pending.plan_hash,
            revision: session.pending.revision,
            database: session.pending.database,
          }
        : {}),
      selected_databases: selectedDatabases,
      selected_tables: selectedTables,
      selected_context: selectedContext,
      auto_discover: true,
    };
    const key = JSON.stringify([id, turn]);
    const retry = turnAttempt.current?.key === key;
    const requestId = retry ? turnAttempt.current.requestId : (crypto.randomUUID?.() ?? Math.random().toString(36).slice(2));
    turnAttempt.current = { key, requestId };
    const value = await change('/session/turns', { ...turn, request_id: requestId }, 'POST', 10000);
    turnAttempt.current = null;
    return value;
  });

  const createNewSession = () => mutate(
    () => api('/sessions', { method: 'POST', owner, body: { selected_context: selectedContext } }),
    { switchChat: true },
  );
  const selectExistingSession = sessionId => mutate(
    () => api(`/sessions/${sessionId}/select`, { method: 'POST', owner }),
    { switchChat: true },
  );

  async function deleteExistingSession(sessionId) {
    try {
      await api(`/sessions/${sessionId}`, { method: 'DELETE', owner });
      const list = await api('/sessions', { owner });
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
    window.history.replaceState(window.history.state, '', '/workspace');
    sample(true);
  }, [initialSample, idle, session?.pending]);

  function applyImportedResult(imported) {
    const count = imported.tables.length;
    const rowCount = imported.tables.reduce((total, table) => total + table.rows, 0);
    setSelectedContext({ [imported.session.active_db]: imported.tables.map(t => t.name) });
    setNotice(`Imported ${count} ${count === 1 ? 'table' : 'tables'} (${rowCount.toLocaleString()} rows) into ${imported.session.active_db}.`);
    setViewTab('schema');
    setSession(imported.session);
    return reload();
  }

  function importFiles(body) {
    return mutate(async () => {
      const imported = await change('/imports', body);
      return applyImportedResult(imported);
    }, { bubble: true, reload: true });
  }

  function toggleDbCheck(dbName, allTableNames) {
    const existing = selectedContext[dbName];
    const removing = existing && (allTableNames.length === 0 || existing.length === allTableNames.length);
    setSelectedContext(prev => {
      const next = { ...prev };
      if (removing) delete next[dbName];
      else next[dbName] = [...allTableNames];
      return next;
    });
    if (!removing && dbName !== activeDb && !locked) {
      chooseDatabase(dbName);
    }
  }

  function toggleTableCheck(dbName, tableName) {
    const removing = selectedContext[dbName]?.includes(tableName);
    setSelectedContext(prev => {
      const current = prev[dbName] ?? [];
      const next = { ...prev };
      if (removing) {
        const remaining = current.filter(name => name !== tableName);
        if (remaining.length > 0) next[dbName] = remaining;
        else delete next[dbName];
      } else {
        next[dbName] = [...current, tableName];
      }
      return next;
    });
    if (!removing && !locked && dbName !== activeDb) {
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
        pgTunnel={session?.pg_tunnel}
        onOpenTunnel={() => setTunnelOpen(true)}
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
        catalogPending={catalogPending}
        locked={locked}
        idle={idle}
        theme={theme}
        onToggleTheme={onToggleTheme}
        particles={particles}
        onToggleParticles={onToggleParticles}
        onGoHome={onGoHome}
        hasResult={!!session?.last_run?.result?.columns?.length}
        authUser={authUser}
        onOpenAuth={() => setAuthOpen(true)}
        onOpenSchemaCards={openSchemaCards}
        onOpenGuide={() => setGuideOpen(true)}
      />

      <main ref={main} id="main" className="studio-main" tabIndex={-1}>
        {!authUser && !authBannerDismissed && (
          <div className="studio-toast guest-auth-banner" role="status">
            <span>Guest session · Sign in with Google to save your chats. Guest history is not saved to an account.</span>
            <div className="guest-auth-actions">
              <button type="button" className="micro-btn" onClick={() => setAuthOpen(true)}>Sign in with Google</button>
              <button type="button" className="micro-link" onClick={() => setAuthBannerDismissed(true)}>Dismiss</button>
            </div>
          </div>
        )}
        {error && (
          <div className="studio-toast inline-error" role="alert">
            <span>{error}</span>
            {!connected && (
              <button type="button" className="button text-button" onClick={() => setStart(v => v + 1)}>Reconnect</button>
            )}
          </div>
        )}
        {!session && !error && (
          <p className="studio-toast muted" role="status">Connecting to Quarry workspace…</p>
        )}
        {notice && (
          <div className="studio-toast notice" role="status">
            <span>{notice}</span>
            <button type="button" className="micro-link" onClick={() => setNotice('')}>Dismiss</button>
          </div>
        )}
        {sourceUnavailable && (
          <p className="studio-toast notice" role="status">
            {activeDb} is unavailable. Select another database in the workspace.
          </p>
        )}

        <Explorer
          session={session}
          catalogDatabases={catalogDatabases}
          crossDbLinks={crossDbLinks}
          loading={catalogPending || (catalogLoading && catalogDatabases.length === 0)}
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
          loadSample={() => sample(false)}
          runReport={() => mutate(() => change('/sample/report'))}
          onUpload={() => setUpload(true)}
          locked={locked}
          theme={theme}
          onOpenSchemaCards={openSchemaCards}
        />
      </main>

      <Conversation
        key={id ?? 'connecting'}
        session={session}
        catalogDatabases={catalogDatabases}
        selectedContext={selectedContext}
        onToggleTableCheck={toggleTableCheck}
        onToggleDbCheck={toggleDbCheck}
        onClearSelection={clearSelection}
        onSelectActiveDb={chooseDatabase}
        disabled={!idle}
        onTurn={send}
        onTurnSettled={value => { setError(''); applySession(value); }}
        onConnectionIssue={turnConnectionIssue}
        onUpload={() => setUpload(true)}
        onSample={() => sample(true)}
        composerRefExternal={composerRef}
        prefillRequest={prefillRequest}
      />

      <SessionsDrawer
        open={sessionsOpen}
        sessions={sessionsList}
        activeSessionId={id}
        authUser={authUser}
        onOpenAuth={() => setAuthOpen(true)}
        disabled={!idle}
        onClose={() => setSessionsOpen(false)}
        onSelectSession={selectExistingSession}
        onCreateSession={createNewSession}
        onDeleteSession={deleteExistingSession}
      />

      {upload && (
        <Upload
          sessionId={session.id}
          onClose={() => setUpload(false)}
          onImport={importFiles}
          onImportComplete={applyImportedResult}
        />
      )}

      {tunnelOpen && (
        <Suspense fallback={<p className="studio-toast" role="status">Opening PostgreSQL tunnel…</p>}>
          <PostgresTunnelModal
            open
            activeTunnel={session?.pg_tunnel}
            busy={!idle}
            onClose={() => setTunnelOpen(false)}
            onTest={testTunnel}
            onConnect={connectTunnel}
            onDisconnect={disconnectTunnel}
          />
        </Suspense>
      )}

      {authOpen && (
        <Suspense fallback={<p className="studio-toast" role="status">Opening sign-in…</p>}>
          <AuthModal
            open
            user={authUser}
            onClose={() => setAuthOpen(false)}
            onSignOut={async () => {
              try { await api('/session/postgres/clear-owner', { method: 'POST', owner }); } catch { /* best-effort */ }
              setSessionsList([]);
              await import('./firebase.js').then(({ logoutUser }) => logoutUser());
            }}
          />
        </Suspense>
      )}

      <DatabaseCardsModal
        open={schemaCards.open}
        catalogDatabases={catalogDatabases}
        activeDb={activeDb}
        initialDb={schemaCards.db}
        theme={theme}
        locked={locked}
        onClose={() => setSchemaCards(prev => ({ ...prev, open: false }))}
        onSelectActiveDb={chooseDatabase}
        onUsePrompt={text => setPrefillRequest({ text, seq: Date.now() })}
        onExploreDb={() => setViewTab('schema')}
      />

      <WorkspaceWelcomeGuide
        open={guideOpen}
        catalogDatabases={catalogDatabases}
        activeDb={activeDb}
        theme={theme}
        locked={locked}
        owner={owner}
        onSelectActiveDb={chooseDatabase}
        onOpenSchemaCards={openSchemaCards}
        onUsePrompt={text => setPrefillRequest({ text, seq: Date.now() })}
        onClose={() => setGuideOpen(false)}
      />

    </div>
  );
}
