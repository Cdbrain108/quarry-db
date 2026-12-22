import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Layers,
  Loader2,
  Sparkles,
  UploadCloud,
  X,
  Zap,
} from 'lucide-react';
import { api, uploadFormWithProgress } from './api.js';
import { WorkspaceDialog } from './WorkspaceDialog.jsx';

const ACCEPTED = '.csv,.tsv,.xlsx,.json,.parquet,.db,.sqlite,.sqlite3';
const MAX_BYTES = 250 * 1024 * 1024;
const MAX_FILES = 12;

const PIPELINE_STEPS = [
  { key: 'uploading', label: 'Upload' },
  { key: 'inspecting', label: 'Inspect' },
  { key: 'converting', label: 'Convert' },
  { key: 'loading', label: 'Load' },
];

const STAGE_INDEX = {
  uploading: 0,
  inspecting: 1,
  converting: 2,
  loading: 3,
  ready: 4,
};

function formatMeta(fileName) {
  const ext = (fileName.split('.').pop() || '').toLowerCase();
  if (ext === 'parquet') return { badge: 'PARQUET', target: 'SQLite + DuckDB OLAP', fast: true };
  if (ext === 'csv' || ext === 'tsv') return { badge: ext.toUpperCase(), target: 'SQLite + DuckDB OLAP', fast: true };
  if (ext === 'db' || ext === 'sqlite' || ext === 'sqlite3') return { badge: 'SQLITE DB', target: 'Verify + DuckDB OLAP', fast: true };
  if (ext === 'xlsx') return { badge: 'EXCEL', target: 'SQLite + DuckDB OLAP', fast: false };
  if (ext === 'json') return { badge: 'JSON', target: 'SQLite + DuckDB OLAP', fast: false };
  return { badge: ext.toUpperCase() || 'FILE', target: 'SQLite', fast: false };
}

function humanSize(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.ceil(bytes / 1024))} KB`;
}

export function Upload({ sessionId, onClose, onImport, onImportComplete }) {
  const input = useRef(null);
  const pollTimer = useRef(null);
  const [files, setFiles] = useState([]);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [job, setJob] = useState(null);

  useEffect(() => () => {
    if (pollTimer.current) clearTimeout(pollTimer.current);
  }, []);

  function add(selection) {
    const merged = [...files];
    for (const file of selection) {
      if (!/\.(csv|tsv|xlsx|json|parquet|db|sqlite|sqlite3)$/i.test(file.name)) {
        setError('Choose CSV, TSV, Excel (.xlsx), JSON, Parquet, or SQLite (.db / .sqlite) files.');
        return;
      }
      if (/\.(db|sqlite|sqlite3)$/i.test(file.name) && (selection.length > 1 || merged.length > 0)) {
        setError('Upload one SQLite (.db / .sqlite) database file at a time.');
        return;
      }
      if (merged.some(item => /\.(db|sqlite|sqlite3)$/i.test(item.name))) {
        setError('Upload one SQLite (.db / .sqlite) database file at a time.');
        return;
      }
      if (!merged.some(item => item.name === file.name && item.size === file.size && item.lastModified === file.lastModified)) {
        merged.push(file);
      }
    }
    if (merged.length > MAX_FILES || merged.reduce((size, file) => size + file.size, 0) > MAX_BYTES) {
      setError('Select up to 12 files, with a combined size of 250 MiB or less.');
      return;
    }
    setFiles(merged);
    setError('');
  }

  async function pollJob(jobId) {
    try {
      const snap = await api(`/imports/jobs/${jobId}`, { id: sessionId, timeoutMs: 15000 });
      setJob(snap);
      if (snap.status === 'done' && snap.result) {
        await new Promise(resolve => setTimeout(resolve, 650));
        if (onImportComplete) await onImportComplete(snap.result);
        onClose();
        return;
      }
      if (snap.status === 'error') {
        setError(snap.error || 'Import failed.');
        setLoading(false);
        return;
      }
      pollTimer.current = setTimeout(() => pollJob(jobId), 220);
    } catch (failure) {
      setError(failure.message || 'Lost connection while converting files.');
      setLoading(false);
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (loading || !files.length) return;
    const body = new FormData();
    files.forEach(file => body.append('files', file));
    setLoading(true);
    setError('');

    // Use live async progress pipeline when sessionId + callback are wired
    if (sessionId && onImportComplete) {
      setJob({
        stage: 'uploading',
        progress_pct: 4,
        rows_done: 0,
        table_rows_done: 0,
        table_rows_total: 0,
        rows_per_sec: 0,
        tables: [],
        files: files.map(f => f.name),
        elapsed_ms: 0,
      });
      try {
        const started = await uploadFormWithProgress('/imports/start', body, {
          id: sessionId,
          onProgress: ({ pct }) => {
            setJob(prev => (prev && prev.stage === 'uploading'
              ? { ...prev, progress_pct: Math.max(4, Math.min(14, Math.round((pct / 100) * 14))) }
              : prev));
          },
        });
        setJob(started);
        pollJob(started.job_id);
      } catch (failure) {
        setError(failure.message || 'Failed to upload files.');
        setLoading(false);
        setJob(null);
      }
      return;
    }

    // Fallback to legacy synchronous import
    try {
      await onImport(body);
      onClose();
    } catch (failure) {
      setError(failure.message);
      setLoading(false);
    }
  }

  const activeIdx = job ? (STAGE_INDEX[job.stage] ?? 0) : 0;
  const pct = job ? Math.max(4, Math.min(100, Number(job.progress_pct || 0))) : 0;
  const isReady = job?.stage === 'ready';
  const stageCaption = (() => {
    if (!job) return '';
    if (job.stage === 'uploading') return 'Streaming files into staging area…';
    if (job.stage === 'inspecting') return job.message || `Inspecting ${job.file || 'schema'}…`;
    if (job.stage === 'converting') {
      return job.table
        ? `Converting ${job.table} into SQLite + DuckDB OLAP…`
        : 'Vectorizing rows into Quarry format…';
    }
    if (job.stage === 'loading') return job.message || 'Loading verified database into workspace…';
    if (job.stage === 'ready') return `Ready — loaded ${job.database || 'database'} into workspace!`;
    return 'Processing…';
  })();

  return (
    <WorkspaceDialog
      className="upload-dialog"
      aria-labelledby="upload-title"
      aria-describedby="upload-description"
      onDismiss={() => { if (!loading) onClose(); }}
    >
      <form onSubmit={submit}>
        <div className="dialog-heading">
          <div className="icon-box"><UploadCloud size={22} /></div>
          <button type="button" className="icon-button" aria-label="Close upload" disabled={loading} onClick={onClose}>
            <X size={20} />
          </button>
        </div>
        <h2 id="upload-title">{loading && job ? (isReady ? 'Database ready' : 'Converting data') : 'Import organizational data'}</h2>
        <p id="upload-description">
          {loading && job
            ? 'Files are vectorized with DuckDB C++ readers, verified for SQLite safety, and mounted straight into your workspace.'
            : <>Upload SQLite <code>.db</code> files directly, or convert CSV, TSV, Parquet, Excel, and JSON into SQLite + DuckDB OLAP (up to 2M rows / 250 MiB).</>}
        </p>

        {loading && job ? (
          <div className={`import-pipeline${isReady ? ' is-ready' : ''}`} role="status" aria-live="polite">
            <div className="pipeline-orb-wrap" aria-hidden="true">
              <div className="pipeline-ring ring-outer" />
              <div className="pipeline-ring ring-inner" />
              <div className="pipeline-core">
                {isReady ? <CheckCircle2 size={28} /> : job.stage === 'converting' ? <Zap size={24} /> : <Loader2 size={24} className="spin" />}
              </div>
            </div>

            <div className="pipeline-stepper">
              {PIPELINE_STEPS.map((step, i) => {
                const done = activeIdx > i || isReady;
                const current = activeIdx === i && !isReady;
                return (
                  <div key={step.key} className={`pipeline-step${done ? ' is-done' : ''}${current ? ' is-active' : ''}`}>
                    <div className="pipeline-dot">
                      {done ? <CheckCircle2 size={13} /> : <span>{i + 1}</span>}
                    </div>
                    <small>{step.label}</small>
                    {i < PIPELINE_STEPS.length - 1 && <div className="pipeline-line" />}
                  </div>
                );
              })}
            </div>

            <div className="pipeline-status-row">
              <span className="pipeline-caption">{stageCaption}</span>
              <strong className="pipeline-pct">{pct}%</strong>
            </div>
            <div className="pipeline-bar-track">
              <div className="pipeline-bar-fill" style={{ width: `${pct}%` }} />
            </div>

            <div className="pipeline-metrics">
              <span>
                <Layers size={13} /> {(job.rows_done || 0).toLocaleString()} rows
              </span>
              {job.rows_per_sec > 0 && (
                <span>
                  <Zap size={13} /> {Number(job.rows_per_sec).toLocaleString()} rows/s
                </span>
              )}
              <span>
                <Sparkles size={13} /> {((job.elapsed_ms || 0) / 1000).toFixed(1)}s
              </span>
            </div>

            {Array.isArray(job.tables) && job.tables.length > 0 && (
              <div className="pipeline-tables" aria-label="Converted tables">
                {job.tables.map(tbl => (
                  <span key={tbl.name} className="pipeline-table-chip">
                    <CheckCircle2 size={12} />
                    <strong>{tbl.name}</strong>
                    <small>{(tbl.rows || 0).toLocaleString()} rows</small>
                  </span>
                ))}
              </div>
            )}
          </div>
        ) : (
          <>
            <div
              className={`dropzone${dragging ? ' dragging' : ''}`}
              onDragOver={event => { event.preventDefault(); if (!loading) setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={event => { event.preventDefault(); setDragging(false); if (!loading) add(event.dataTransfer.files); }}
            >
              <Database size={26} />
              <input
                ref={input}
                className="sr-only"
                type="file"
                multiple
                accept={ACCEPTED}
                tabIndex={-1}
                aria-label="Data files"
                onChange={event => { add(event.target.files); event.target.value = ''; }}
              />
              <button type="button" className="button outline" disabled={loading} onClick={() => input.current.click()}>
                Choose files or .db
              </button>
              <span>or drop files here</span>
              <small>SQLite (.db/.sqlite), CSV, TSV, Parquet, Excel, JSON · Fast DuckDB conversion</small>
            </div>
            {files.length > 0 && (
              <ul className="file-list" aria-label="Selected files">
                {files.map((file, index) => {
                  const meta = formatMeta(file.name);
                  return (
                    <li key={`${file.name}-${file.lastModified}-${file.size}`} className="file-row-rich">
                      <FileSpreadsheet size={16} />
                      <div className="file-row-info">
                        <span>{file.name}</span>
                        <div className="file-row-tags">
                          <span className={`fmt-badge${meta.fast ? ' is-fast' : ''}`}>{meta.badge}</span>
                          <ArrowRight size={11} />
                          <small>{meta.target}</small>
                        </div>
                      </div>
                      <small>{humanSize(file.size)}</small>
                      <button
                        type="button"
                        className="icon-button"
                        aria-label={`Remove ${file.name}`}
                        disabled={loading}
                        onClick={() => { setFiles(items => items.filter((_, current) => index !== current)); setError(''); }}
                      >
                        <X size={15} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </>
        )}

        {error && <p className="inline-error" role="alert">{error}</p>}
        <div className="dialog-actions">
          <button type="button" className="button outline" disabled={loading} onClick={onClose}>Cancel</button>
          {!loading && (
            <button className="button primary" disabled={!files.length}>
              <Zap size={15} /> Convert &amp; load
            </button>
          )}
        </div>
      </form>
    </WorkspaceDialog>
  );
}
