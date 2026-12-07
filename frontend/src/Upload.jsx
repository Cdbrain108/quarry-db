import { useEffect, useRef, useState } from 'react';
import { Database, FileSpreadsheet, UploadCloud, X } from 'lucide-react';

const ACCEPTED = '.csv,.tsv,.xlsx,.json,.parquet,.db,.sqlite,.sqlite3';
const MAX_BYTES = 250 * 1024 * 1024;
const MAX_FILES = 12;

export function Upload({ onClose, onImport }) {
  const dialog = useRef(null);
  const input = useRef(null);
  const [files, setFiles] = useState([]);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const element = dialog.current;
    const opener = document.activeElement;
    element.showModal();
    return () => {
      element.close();
      opener?.focus({ preventScroll: true });
    };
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

  async function submit(event) {
    event.preventDefault();
    if (loading || !files.length) return;
    const body = new FormData();
    files.forEach(file => body.append('files', file));
    setLoading(true);
    setError('');
    try {
      await onImport(body);
      onClose();
    } catch (failure) {
      setError(failure.message);
      setLoading(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      className="upload-dialog"
      aria-labelledby="upload-title"
      aria-describedby="upload-description"
      onCancel={event => { event.preventDefault(); if (!loading) onClose(); }}
    >
      <form onSubmit={submit}>
        <div className="dialog-heading">
          <div className="icon-box"><UploadCloud size={22} /></div>
          <button type="button" className="icon-button" aria-label="Close upload" disabled={loading} onClick={onClose}>
            <X size={20} />
          </button>
        </div>
        <h2 id="upload-title">Import organizational data</h2>
        <p id="upload-description">
          Upload an existing SQLite <code>.db</code> file directly, or stream CSV, TSV, Parquet, Excel, and JSON files (up to 2M rows / 250 MiB).
        </p>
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
          <small>SQLite (.db/.sqlite), CSV, TSV, Parquet, Excel, JSON · Up to 250 MiB</small>
        </div>
        {files.length > 0 && (
          <ul className="file-list" aria-label="Selected files">
            {files.map((file, index) => (
              <li key={`${file.name}-${file.lastModified}-${file.size}`}>
                <FileSpreadsheet size={16} />
                <span>{file.name}</span>
                <small>{file.size > 1024 * 1024 ? `${(file.size / (1024 * 1024)).toFixed(1)} MB` : `${Math.max(1, Math.ceil(file.size / 1024))} KB`}</small>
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
            ))}
          </ul>
        )}
        {error && <p className="inline-error" role="alert">{error}</p>}
        <div className="dialog-actions">
          <button type="button" className="button outline" disabled={loading} onClick={onClose}>Cancel</button>
          <button className="button primary" disabled={!files.length || loading}>
            {loading ? 'Streaming import…' : 'Import data'}
          </button>
        </div>
      </form>
    </dialog>
  );
}
