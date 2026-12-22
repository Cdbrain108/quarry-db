import { Database, LogIn, MessageSquare, Plus, ShieldCheck, Trash2, X } from 'lucide-react';
import { WorkspaceDialog } from './WorkspaceDialog.jsx';

export function SessionsDrawer({
  open,
  sessions,
  activeSessionId,
  authUser,
  onOpenAuth,
  disabled,
  onClose,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
}) {
  if (!open) return null;

  return (
    <WorkspaceDialog className="sessions-drawer" aria-label="Chat sessions history" onDismiss={onClose}>
      <div className="sessions-head">
        <div className="sessions-head-title">
          <MessageSquare size={16} />
          <h2>Chat Sessions</h2>
          <span className="sessions-count">{sessions.length}</span>
        </div>
        <div className="sessions-head-actions">
          <button type="button" className="button primary micro" onClick={onCreateSession} disabled={disabled}>
            <Plus size={14} /> New
          </button>
          <button type="button" className="icon-button" aria-label="Close sessions drawer" onClick={onClose}>
            <X size={17} />
          </button>
        </div>
      </div>

      {authUser ? (
        <div className="sessions-account-strip">
          <ShieldCheck size={13} />
          <span>Saved to <strong>{authUser.email || authUser.displayName || 'Google account'}</strong></span>
        </div>
      ) : (
        <div className="sessions-google-gate">
          <p>
            <strong>Guest session.</strong> Chats are saved only when you sign in with Google.
          </p>
          <button
            type="button"
            className="button primary micro"
            onClick={() => { onClose(); onOpenAuth?.(); }}
          >
            <LogIn size={13} /> Sign in with Google
          </button>
        </div>
      )}

      <div className="sessions-list">
        {sessions.length === 0 ? (
          <p className="muted sessions-empty">No chat sessions yet.</p>
        ) : (
          sessions.map(item => {
            const active = item.id === activeSessionId;
            const selectedCount = Object.values(item.selected_context ?? {}).reduce((s, a) => s + a.length, 0);
            return (
              <div key={item.id} className={`session-item${active ? ' is-active' : ''}`}>
                <button
                  type="button"
                  className="session-select-btn"
                  onClick={() => onSelectSession(item.id)}
                  disabled={disabled}
                >
                  <strong className="session-title">{item.title || 'New investigation'}</strong>
                  <span className="session-meta">
                    {item.active_db && (
                      <span><Database size={11} /> {item.active_db}</span>
                    )}
                    <span>{item.message_count} msgs</span>
                    {selectedCount > 0 && <span>{selectedCount} sel</span>}
                    {item.has_pg_tunnel && <span className="tunnel-mini-tag">PG Tunnel</span>}
                  </span>
                </button>
                {sessions.length > 1 && (
                  <button
                    type="button"
                    className="icon-button session-del-btn"
                    title="Delete session"
                    aria-label={`Delete ${item.title}`}
                    onClick={() => onDeleteSession(item.id)}
                    disabled={disabled}
                  >
                    <Trash2 size={14} />
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>
    </WorkspaceDialog>
  );
}
