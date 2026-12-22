"""Durable SQLite persistence for Quarry DB workspace sessions."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock
from time import time
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workspace_sessions (
    session_id TEXT PRIMARY KEY,
    owner_id TEXT,
    updated_at REAL NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_workspace_sessions_owner
    ON workspace_sessions(owner_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS resume_inbox (
    session_id TEXT NOT NULL REFERENCES workspace_sessions(session_id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL,
    owner_id TEXT,
    interrupt_id TEXT NOT NULL,
    draft_revision INTEGER,
    request_id TEXT NOT NULL,
    request_hash TEXT,
    approval_nonce TEXT UNIQUE,
    consumed INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(session_id, request_id)
);
CREATE TABLE IF NOT EXISTS read_decision_traces (
    session_id TEXT NOT NULL REFERENCES workspace_sessions(session_id) ON DELETE CASCADE,
    owner_id TEXT,
    turn_id TEXT NOT NULL,
    segment INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY(session_id, turn_id, segment)
);
CREATE INDEX IF NOT EXISTS idx_read_decision_traces_expires
    ON read_decision_traces(expires_at);
"""


class SessionConflict(RuntimeError):
    """Another writer changed or deleted this session; do not replay its action."""


def normalize_owner_id(owner_id: str | None) -> str | None:
    if owner_id is None:
        return None
    clean = str(owner_id).strip()
    return clean[:64] if clean else None


def serialize_workspace(session: Any) -> dict[str, Any]:
    """Extract a JSON-serializable snapshot of a Workspace."""
    return {
        "session_id": str(session.session_id).strip(),
        "thread_id": str(session.thread_id).strip(),
        "owner_id": normalize_owner_id(session.owner_id),
        "allowed_dbs": sorted(session.allowed_dbs) if session.allowed_dbs is not None else None,
        "title": session.title,
        "backend": session.backend,
        "active_db": session.active_db,
        "selected_context": {k: list(v) for k, v in (session.selected_context or {}).items()},
        "messages": list(session.messages or []),
        "graph_messages": list(session.graph_messages or []),
        "pending": session.pending,
        'inbox': getattr(session, 'inbox', None),
        'in_flight': bool(getattr(session, 'busy', False)),
        "last_turn_id": session.last_turn_id,
        "last_run": session.last_run,
        "last_failed_run": session.last_failed_run,
        "run_history": list(session.run_history or []),
        "confirmed_definitions": list(session.confirmed_definitions or []),
        "timings": dict(session.timings or {}),
        "counters": dict(session.counters or {}),
        "stop_reason": session.stop_reason,
        "turn_counter": int(session.turn_counter or 0),
        "catalog_revision": int(session.catalog_revision or 0),
        "updated_at": float(session.updated_at or time()),
    }


class SessionStore:
    """Thread-safe SQLite store for persisting Workspace sessions across restarts."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._lock = Lock()
        self._save_count = 0
        self._last_purge_at = 0.0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute('PRAGMA foreign_keys=ON')
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.execute('BEGIN IMMEDIATE')
            if 'revision' not in {r[1] for r in conn.execute('PRAGMA table_info(workspace_sessions)')}:
                conn.execute('ALTER TABLE workspace_sessions ADD COLUMN revision INTEGER NOT NULL DEFAULT 1')
            conn.commit()

    def already_received(self, session, request_id, request_hash) -> bool:
        with closing(self._connect()) as conn:
            row = conn.execute('SELECT request_hash FROM resume_inbox WHERE session_id=? AND owner_id IS ? AND request_id=?',
                               (session.session_id, session.owner_id, request_id)).fetchone()
        if row and row[0] != request_hash:
            raise SessionConflict('This request ID already identifies a different submission.')
        return row is not None

    def save(self, session: Any, *, claim=None, stamp_delivery=None, decision_trace: dict[str, Any] | None = None) -> str | None:
        payload = serialize_workspace(session)
        blob = json.dumps(payload, ensure_ascii=False, default=str)
        expected = getattr(session, 'store_revision', 0)
        trace_status: str | None = None
        with self._lock, closing(self._connect()) as conn:
            if expected == 0:
                saved = conn.execute('INSERT INTO workspace_sessions(session_id, owner_id, updated_at, payload_json) '
                                     'VALUES (?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING',
                                     (session.session_id, payload['owner_id'], payload['updated_at'], blob))
            else:
                saved = conn.execute('UPDATE workspace_sessions SET updated_at=?, payload_json=?, revision=revision+1 '
                                     'WHERE session_id=? AND owner_id IS ? AND revision=?',
                                     (payload['updated_at'], blob, session.session_id, payload['owner_id'], expected))
            if saved.rowcount != 1:
                raise SessionConflict('Session changed or was deleted. Reload the workspace.')
            if claim is not None:
                try:
                    conn.execute('INSERT INTO resume_inbox (session_id, thread_id, owner_id, interrupt_id, draft_revision, '
                                 'request_id, request_hash, approval_nonce) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                                 (session.session_id, session.thread_id, session.owner_id, claim['card_id'],
                                  claim['revision'], claim['request_id'], claim['request_hash'], claim['approval_nonce']))
                except sqlite3.IntegrityError as exc:
                    raise SessionConflict('This review submission has already been accepted.') from exc
            elif payload['inbox'] is None:
                conn.execute('UPDATE resume_inbox SET consumed=1 WHERE session_id=? AND consumed=0', (session.session_id,))
            if decision_trace is not None:
                trace_status = self._insert_trace_in_savepoint(conn, session.session_id, payload['owner_id'], decision_trace)
            if stamp_delivery is not None:
                # Stamp inside the same transaction, after serialization, the writer wait and the large payload write.
                fields = stamp_delivery()
                arguments = [part for item in fields.items() for part in item]
                marks = ', '.join('?' for _ in arguments)
                conn.execute(f'UPDATE workspace_sessions SET payload_json=json_set(payload_json, {marks}) WHERE session_id=?',
                             [*arguments, session.session_id])
            self._save_count += 1
            now_ts = time()
            if self._save_count % 64 == 0 or (now_ts - self._last_purge_at) >= 300.0:
                conn.execute(
                    "DELETE FROM read_decision_traces WHERE rowid IN ("
                    "SELECT rowid FROM read_decision_traces WHERE expires_at <= ? LIMIT 200)",
                    (int(now_ts),),
                )
                self._last_purge_at = now_ts
            conn.commit()
            session.store_revision = expected + 1
        return trace_status

    def _insert_trace_in_savepoint(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        owner_id: str | None,
        trace: dict[str, Any],
        *,
        max_bytes: int = 1024 * 1024,
        ttl_sec: int = 24 * 3600,
    ) -> str:
        """Insert a decision trace inside a SAVEPOINT of the caller's session transaction."""
        from agent.decision_trace import canonical_json, digest_object, record_trace_loss, trace_expiry, validate_trace_envelope

        conn.execute("SAVEPOINT trace_save")
        try:
            validated = validate_trace_envelope(trace)
            raw = canonical_json(validated.model_dump(mode="python"))
            raw_bytes = raw.encode("utf-8")
            if len(raw_bytes) > max_bytes:
                conn.execute("RELEASE SAVEPOINT trace_save")
                record_trace_loss()
                return "oversized"
            sha, _ = digest_object(validated.model_dump(mode="python"))
            owner = normalize_owner_id(owner_id)
            expires = trace_expiry(ttl_sec=ttl_sec)
            existing = conn.execute(
                "SELECT content_sha256 FROM read_decision_traces "
                "WHERE session_id=? AND owner_id IS ? AND turn_id=? AND segment=?",
                (session_id, owner, validated.turn_id, validated.segment),
            ).fetchone()
            if existing:
                conn.execute("RELEASE SAVEPOINT trace_save")
                return "duplicate" if existing[0] == sha else "conflict"
            conn.execute(
                "INSERT INTO read_decision_traces "
                "(session_id, owner_id, turn_id, segment, content_sha256, expires_at, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, owner, validated.turn_id, validated.segment, sha, expires, raw),
            )
            conn.execute("RELEASE SAVEPOINT trace_save")
            return "saved"
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT trace_save")
            conn.execute("RELEASE SAVEPOINT trace_save")
            record_trace_loss()
            logger.exception("Failed saving decision trace inside session transaction")
            return "error"

    def save_decision_trace(
        self,
        session_id: str,
        owner_id: str | None,
        trace: dict[str, Any],
        *,
        max_bytes: int = 1024 * 1024,
        ttl_sec: int = 24 * 3600,
    ) -> str:
        """Persist a validated decision trace segment inside a savepoint.

        Returns 'saved', 'duplicate', 'conflict', 'oversized', or 'error'.
        Never silently truncates a fixture and never blocks session commit.
        """
        from agent.decision_trace import canonical_json, digest_object, record_trace_loss, trace_expiry, validate_trace_envelope

        try:
            validated = validate_trace_envelope(trace)
            raw = canonical_json(validated.model_dump(mode="python"))
            raw_bytes = raw.encode("utf-8")
            if len(raw_bytes) > max_bytes:
                record_trace_loss()
                logger.warning("Decision trace %s/%s exceeded %d bytes (%d)", validated.turn_id, validated.segment, max_bytes, len(raw_bytes))
                return "oversized"
            sha, _ = digest_object(validated.model_dump(mode="python"))
            owner = normalize_owner_id(owner_id)
            expires = trace_expiry(ttl_sec=ttl_sec)
            with self._lock, closing(self._connect()) as conn:
                conn.execute("SAVEPOINT trace_save")
                try:
                    existing = conn.execute(
                        "SELECT content_sha256 FROM read_decision_traces "
                        "WHERE session_id=? AND owner_id IS ? AND turn_id=? AND segment=?",
                        (session_id, owner, validated.turn_id, validated.segment),
                    ).fetchone()
                    if existing:
                        conn.execute("RELEASE SAVEPOINT trace_save")
                        if existing[0] == sha:
                            return "duplicate"
                        logger.warning("Decision trace digest conflict for %s/%s/%s", session_id, validated.turn_id, validated.segment)
                        return "conflict"
                    conn.execute(
                        "INSERT INTO read_decision_traces "
                        "(session_id, owner_id, turn_id, segment, content_sha256, expires_at, payload_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (session_id, owner, validated.turn_id, validated.segment, sha, expires, raw),
                    )
                    conn.execute("RELEASE SAVEPOINT trace_save")
                    conn.commit()
                    return "saved"
                except Exception:
                    conn.execute("ROLLBACK TO SAVEPOINT trace_save")
                    conn.execute("RELEASE SAVEPOINT trace_save")
                    record_trace_loss()
                    logger.exception("Failed saving decision trace %s/%s", validated.turn_id, validated.segment)
                    return "error"
        except Exception:
            record_trace_loss()
            logger.exception("Invalid decision trace payload skipped")
            return "error"

    def get_decision_trace(
        self,
        session_id: str,
        owner_id: str | None,
        turn_id: str,
        segment: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch non-expired owner-scoped decision trace segments in ascending segment order."""
        now = int(time())
        owner = normalize_owner_id(owner_id)
        with self._lock, closing(self._connect()) as conn:
            if segment is None:
                rows = conn.execute(
                    "SELECT payload_json FROM read_decision_traces "
                    "WHERE session_id=? AND owner_id IS ? AND turn_id=? AND expires_at > ? "
                    "ORDER BY segment ASC",
                    (session_id, owner, turn_id, now),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM read_decision_traces "
                    "WHERE session_id=? AND owner_id IS ? AND turn_id=? AND segment=? AND expires_at > ?",
                    (session_id, owner, turn_id, int(segment), now),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for (blob,) in rows:
            try:
                parsed = json.loads(blob)
                if isinstance(parsed, dict):
                    out.append(parsed)
            except (ValueError, TypeError):
                continue
        return out

    def list_decision_traces(self, session_id: str, owner_id: str | None, limit: int = 20) -> list[dict[str, Any]]:
        now = int(time())
        owner = normalize_owner_id(owner_id)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT turn_id, segment, content_sha256, expires_at FROM read_decision_traces "
                "WHERE session_id=? AND owner_id IS ? AND expires_at > ? "
                "ORDER BY expires_at DESC, segment DESC LIMIT ?",
                (session_id, owner, now, max(1, min(100, int(limit)))),
            ).fetchall()
        return [
            {"turn_id": tid, "segment": seg, "content_sha256": sha, "expires_at": exp}
            for tid, seg, sha, exp in rows
        ]

    def clear_decision_traces(self, session_id: str, owner_id: str | None) -> int:
        owner = normalize_owner_id(owner_id)
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "DELETE FROM read_decision_traces WHERE session_id=? AND owner_id IS ?",
                (session_id, owner),
            )
            conn.commit()
            return cur.rowcount

    def purge_expired_traces(self, now: float | None = None) -> int:
        cutoff = int(time() if now is None else now)
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM read_decision_traces WHERE expires_at <= ?", (cutoff,))
            conn.commit()
            return cur.rowcount

    def delete(self, session_id: str, *, revision: int, owner_id: str | None) -> None:
        key = str(session_id or "").strip()
        if not key:
            return
        with self._lock, closing(self._connect()) as conn:
            deleted = conn.execute('DELETE FROM workspace_sessions WHERE session_id=? AND owner_id IS ? AND revision=?',
                                   (key, normalize_owner_id(owner_id), revision))
            if deleted.rowcount != 1:
                raise SessionConflict('Session changed or was deleted. Reload the workspace.')
            conn.execute(
                "DELETE FROM read_decision_traces WHERE session_id=? AND owner_id IS ?",
                (key, normalize_owner_id(owner_id)),
            )
            conn.commit()

    def load_all(self, session_id: str | None = None) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                'SELECT session_id, owner_id, updated_at, revision, payload_json FROM workspace_sessions '
                + ('WHERE session_id=? ' if session_id is not None else '') + 'ORDER BY updated_at DESC',
                (session_id,) if session_id is not None else (),
            ).fetchall()
        for session_id, owner_id, updated_at, revision, payload_json in rows:
            try:
                data = json.loads(payload_json)
                if not isinstance(data, dict):
                    continue
                data['session_id'] = session_id
                data['store_revision'] = revision
                data['owner_id'] = normalize_owner_id(owner_id)
                data.setdefault("updated_at", updated_at)
                records.append(data)
            except (ValueError, TypeError):
                logger.warning("Skipping corrupt workspace session row %s", session_id)
        return records

    def import_snapshot_file(self, snapshot_path: Path) -> int:
        """One-time migration helper for legacy JSON snapshot exports."""
        raw = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
        items = raw.get("sessions", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return 0
        imported = 0
        with self._lock, closing(self._connect()) as conn:
            for item in items:
                if not isinstance(item, dict):
                    continue
                sid = str(item.get("session_id") or item.get("id") or "").strip()
                if not sid:
                    continue
                owner = normalize_owner_id(item.get("owner_id"))
                updated_at = float(item.get("updated_at") or time())
                normalized = {**item, "session_id": sid, "owner_id": owner, "updated_at": updated_at}
                inserted = conn.execute(
                    """
                    INSERT INTO workspace_sessions (session_id, owner_id, updated_at, payload_json)
                    VALUES (?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING
                    """,
                    (sid, owner, updated_at, json.dumps(normalized, ensure_ascii=False, default=str)),
                )
                imported += inserted.rowcount
            conn.commit()
        return imported
