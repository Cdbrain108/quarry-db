import { Database, MessageSquare, Plus, Sparkles, Trash2, X } from 'lucide-react';

export function SessionsDrawer({
  open,
  sessions,
  activeSessionId,
  onClose,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
}) {
  if (!open) return null;

  return (
    <div className="sessions-backdrop" onClick={onClose} role="presentation">
      <aside
        className="sessions-drawer"
        aria-label="Chat sessions history"
        onClick={event => event.stopPropagation()}
      >
        <div className="sessions-head">
          <div className="sessions-head-title">
            <MessageSquare size={16} />
            <h2>Chat Sessions</h2>
            <span className="sessions-count">{sessions.length}</span>
          </div>
          <div className="sessions-head-actions">
            <button type="button" className="button primary micro" onClick={onCreateSession}>
              <Plus size={14} /> New
            </button>
            <button type="button" className="icon-button" aria-label="Close sessions drawer" onClick={onClose}>
              <X size={17} />
            </button>
          </div>
        </div>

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
                  >
                    <strong className="session-title">{item.title || 'New investigation'}</strong>
                    <span className="session-meta">
                      {item.active_db && (
                        <span><Database size={11} /> {item.active_db}</span>
                      )}
                      <span>{item.message_count} msgs</span>
                      {selectedCount > 0 && <span>{selectedCount} sel</span>}
                      {item.has_argus && <span className="argus-mini-tag"><Sparkles size={10} /> Argus</span>}
                    </span>
                  </button>
                  {sessions.length > 1 && (
                    <button
                      type="button"
                      className="icon-button session-del-btn"
                      title="Delete session"
                      aria-label={`Delete ${item.title}`}
                      onClick={() => onDeleteSession(item.id)}
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
