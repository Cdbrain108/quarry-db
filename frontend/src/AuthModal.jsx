import { useState } from 'react';
import { LogIn, ShieldCheck, UserCheck, X } from 'lucide-react';
import { signInWithGoogle } from './firebase.js';
import { WorkspaceDialog } from './WorkspaceDialog.jsx';

export function AuthModal({ open, user, onClose, onSignOut }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  if (!open) return null;

  async function handleGoogle() {
    setBusy(true);
    setError('');
    const res = await signInWithGoogle();
    setBusy(false);
    if (res.error) {
      setError(res.error);
    } else if (res.user) {
      onClose();
    }
  }

  return (
    <WorkspaceDialog className="workspace-dialog auth-dialog" aria-labelledby="auth-dialog-title" onDismiss={onClose}>
      <div className="dialog-heading">
        <div>
          <span className="eyebrow-tag">
            <ShieldCheck size={12} /> GOOGLE ACCOUNT
          </span>
          <h2 id="auth-dialog-title">
            {user ? 'Signed in with Google' : 'Sign in with Google to save chats'}
          </h2>
        </div>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close sign in dialog">
          <X size={16} />
        </button>
      </div>

      {user ? (
        <div className="auth-profile-box">
          <div className="auth-profile-row">
            {user.photoURL ? (
              <img src={user.photoURL} alt="" className="auth-avatar" referrerPolicy="no-referrer" />
            ) : (
              <span className="auth-avatar auth-avatar-fallback">
                <UserCheck size={18} />
              </span>
            )}
            <div>
              <strong>{user.displayName || user.email || 'Google User'}</strong>
              {user.email && <p className="muted" style={{ margin: 0 }}>{user.email}</p>}
              <span className="auth-google-badge">Google-verified chat storage</span>
            </div>
          </div>
          <p className="muted" style={{ fontSize: '.85rem', margin: 0 }}>
            Your saved chat sessions are private to this Google account. Signing out also clears any active PostgreSQL tunnel from memory.
          </p>
          <div className="dialog-actions">
            <button
              type="button"
              className="button outline"
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                await onSignOut();
                setBusy(false);
                onClose();
              }}
            >
              Sign out
            </button>
            <button type="button" className="button primary" onClick={onClose}>
              Continue
            </button>
          </div>
        </div>
      ) : (
        <div className="auth-body">
          <p className="muted" style={{ marginTop: 0, fontSize: '.88rem', lineHeight: 1.55 }}>
            Chats are saved exclusively to your <strong>Google account</strong>. Sign in to keep and reopen your investigations privately, or continue as a guest for a temporary session.
          </p>

          {error && <p className="auth-error" role="alert">{error}</p>}

          <button
            type="button"
            className="button primary auth-google-btn"
            disabled={busy}
            onClick={handleGoogle}
          >
            <LogIn size={16} />
            <span>{busy ? 'Connecting to Google…' : 'Continue with Google'}</span>
          </button>

          <div className="dialog-actions" style={{ justifyContent: 'flex-end' }}>
            <button type="button" className="button outline" disabled={busy} onClick={onClose}>
              Continue as guest
            </button>
          </div>
        </div>
      )}
    </WorkspaceDialog>
  );
}
