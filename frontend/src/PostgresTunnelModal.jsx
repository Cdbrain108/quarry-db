import { useState } from 'react';
import {
  CheckCircle2, Database, Eye, EyeOff, Lock, PlugZap, ShieldCheck, Unplug, X,
} from 'lucide-react';
import { WorkspaceDialog } from './WorkspaceDialog.jsx';

export function PostgresTunnelModal({
  open,
  activeTunnel,
  busy,
  onClose,
  onTest,
  onConnect,
  onDisconnect,
}) {
  const [url, setUrl] = useState('');
  const [schema, setSchema] = useState(activeTunnel?.schema || 'public');
  const [label, setLabel] = useState(activeTunnel?.label || '');
  const [showUrl, setShowUrl] = useState(false);
  const [testing, setTesting] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [error, setError] = useState('');

  if (!open) return null;

  const working = busy || testing || connecting || disconnecting;

  function dismiss() {
    setUrl('');
    setTestResult(null);
    setError('');
    onClose();
  }

  async function handleTest() {
    if (!url.trim()) {
      setError('Paste a PostgreSQL or Supabase connection URI first.');
      return;
    }
    setTesting(true);
    setError('');
    setTestResult(null);
    try {
      const result = await onTest({
        url: url.trim(),
        schema: schema.trim() || 'public',
        label: label.trim() || undefined,
      });
      setTestResult(result);
    } catch (failure) {
      setError(failure?.message || 'Could not verify the PostgreSQL connection.');
    } finally {
      setTesting(false);
    }
  }

  async function handleConnect(event) {
    event.preventDefault();
    if (!url.trim()) {
      setError('Paste a PostgreSQL or Supabase connection URI to connect.');
      return;
    }
    setConnecting(true);
    setError('');
    try {
      await onConnect({
        url: url.trim(),
        schema: schema.trim() || 'public',
        label: label.trim() || undefined,
      });
      setUrl('');
      setTestResult(null);
      onClose();
    } catch (failure) {
      setError(failure?.message || 'Could not open the PostgreSQL tunnel.');
    } finally {
      setConnecting(false);
    }
  }

  async function handleDisconnect() {
    setDisconnecting(true);
    setError('');
    try {
      await onDisconnect();
      setUrl('');
      setTestResult(null);
      onClose();
    } catch (failure) {
      setError(failure?.message || 'Could not disconnect the tunnel.');
    } finally {
      setDisconnecting(false);
    }
  }

  return (
    <WorkspaceDialog
      className="workspace-dialog tunnel-dialog"
      aria-labelledby="tunnel-dialog-title"
      onDismiss={dismiss}
    >
      <div className="dialog-heading">
        <div>
          <span className="eyebrow-tag">
            <ShieldCheck size={12} /> SECURE SESSION TUNNEL
          </span>
          <h2 id="tunnel-dialog-title">
            {activeTunnel?.connected ? 'PostgreSQL / Supabase Tunnel' : 'Connect PostgreSQL / Supabase'}
          </h2>
        </div>
        <button type="button" className="icon-button" onClick={dismiss} aria-label="Close PostgreSQL tunnel dialog">
          <X size={16} />
        </button>
      </div>

      <div className="tunnel-security-chips" aria-label="Security guarantees">
        <span><Lock size={11} /> In-memory only</span>
        <span><ShieldCheck size={11} /> Never logged or saved</span>
        <span><Database size={11} /> Read-only session</span>
      </div>

      {activeTunnel?.connected && (
        <div className="tunnel-active-card" role="status">
          <div className="tunnel-active-head">
            <span className="tunnel-status-dot" />
            <strong>{activeTunnel.label || activeTunnel.target}</strong>
            <span className="tunnel-mode-tag">READ-ONLY</span>
          </div>
          <div className="tunnel-meta-grid">
            <div><small>Host</small><code>{activeTunnel.masked_url}</code></div>
            <div><small>Schema</small><code>{activeTunnel.schema}</code></div>
            <div><small>Database</small><span>{activeTunnel.database || 'postgres'}</span></div>
            <div><small>Tables</small><span>{activeTunnel.table_count ?? 0}</span></div>
            <div><small>PostgreSQL</small><span>{activeTunnel.server_version || 'connected'}</span></div>
            <div><small>TLS</small><span>{activeTunnel.ssl ? 'Encrypted' : 'Local / plain'}</span></div>
          </div>
          {activeTunnel.warning && <p className="notice">{activeTunnel.warning}</p>}
          <div className="tunnel-active-actions">
            <button
              type="button"
              className="button outline"
              disabled={working}
              onClick={handleDisconnect}
            >
              <Unplug size={15} /> {disconnecting ? 'Disconnecting…' : 'Disconnect tunnel'}
            </button>
          </div>
        </div>
      )}

      <form onSubmit={handleConnect} className="tunnel-form" autoComplete="off">
        <label className="auth-field">
          <span>{activeTunnel?.connected ? 'Replace connection URI' : 'Supabase / PostgreSQL connection URI'}</span>
          <div className="tunnel-uri-wrap">
            <input
              type={showUrl ? 'text' : 'password'}
              value={url}
              onChange={event => { setUrl(event.target.value); setTestResult(null); }}
              placeholder="postgresql://postgres.[ref]:[password]@aws-0-...pooler.supabase.com:6543/postgres?sslmode=require"
              autoComplete="off"
              spellCheck="false"
              disabled={working}
              required
            />
            <button
              type="button"
              className="icon-button tunnel-eye-btn"
              onClick={() => setShowUrl(v => !v)}
              aria-label={showUrl ? 'Hide connection URI' : 'Show connection URI'}
            >
              {showUrl ? <EyeOff size={15} /> : <Eye size={15} />}
            </button>
          </div>
        </label>

        <div className="tunnel-row">
          <label className="auth-field">
            <span>Schema</span>
            <input
              type="text"
              maxLength={63}
              value={schema}
              onChange={event => { setSchema(event.target.value); setTestResult(null); }}
              placeholder="public"
              disabled={working}
            />
          </label>
          <label className="auth-field">
            <span>Label <small className="muted">(optional)</small></span>
            <input
              type="text"
              maxLength={48}
              value={label}
              onChange={event => setLabel(event.target.value)}
              placeholder="e.g. Supabase Prod"
              disabled={working}
            />
          </label>
        </div>

        <p className="muted tunnel-hint">
          In Supabase, copy your <strong>Session</strong> or <strong>Transaction pooler</strong> URI from Project Settings &rarr; Database.
          Credentials stay strictly in memory for this browser session and clear immediately on disconnect or sign-out.
        </p>

        {error && <p className="auth-error" role="alert">{error}</p>}

        {testResult?.ok && (
          <div className="tunnel-test-card" role="status">
            <div className="tunnel-test-head">
              <CheckCircle2 size={15} />
              <strong>Connection verified</strong>
              <span>{testResult.table_count} {testResult.table_count === 1 ? 'table' : 'tables'} in <code>{testResult.schema}</code></span>
            </div>
            <div className="tunnel-meta-grid">
              <div><small>Host</small><code>{testResult.masked_url}</code></div>
              <div><small>Version</small><span>PG {testResult.server_version}</span></div>
              <div><small>TLS</small><span>{testResult.ssl ? 'Encrypted' : 'Local / plain'}</span></div>
              <div><small>Read access</small><span>{testResult.read_access ? 'Ready' : 'Check grants'}</span></div>
            </div>
            {testResult.warning && <p className="notice">{testResult.warning}</p>}
          </div>
        )}

        <div className="dialog-actions tunnel-actions">
          <button type="button" className="button outline" disabled={working} onClick={handleTest}>
            {testing ? 'Testing…' : 'Test connection'}
          </button>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button type="button" className="button text-button" disabled={working} onClick={dismiss}>
              Cancel
            </button>
            <button type="submit" className="button primary" disabled={working}>
              <PlugZap size={15} /> {connecting ? 'Connecting…' : 'Connect tunnel'}
            </button>
          </div>
        </div>
      </form>
    </WorkspaceDialog>
  );
}
