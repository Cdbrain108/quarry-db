"""SQLite FTS5 approved-example memory store scoped strictly by database fingerprint."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import sqlite3
import unicodedata
from typing import Any

import config
from agent.grounding import grounding_text, words
from db.class_profile import _stamp
from db.manager import database_path

_LOG = logging.getLogger(__name__)
_DEFAULT_WORKSPACE_DIR = config.WORKSPACE_DIR
_DEFAULT_MEMORY_DIR = getattr(config, "MEMORY_DIR", config.WORKSPACE_DIR / ".memory")
_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "for",
    "on", "with", "me", "my", "please", "can", "you", "could", "would", "that", "this",
})
_APPROVAL_SOURCES = frozenset({"explicit_approval", "post_clarification"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS approved_examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    question_norm TEXT NOT NULL,
    spec_json TEXT NOT NULL DEFAULT '',
    validated_sql TEXT NOT NULL,
    db_fingerprint TEXT NOT NULL,
    owner_id TEXT NOT NULL DEFAULT '',
    approval_source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_approved_examples_fp
    ON approved_examples (db_fingerprint);
CREATE VIRTUAL TABLE IF NOT EXISTS examples_fts USING fts5(
    question,
    content='approved_examples',
    content_rowid='id',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS approved_examples_ai AFTER INSERT ON approved_examples BEGIN
    INSERT INTO examples_fts(rowid, question) VALUES (new.id, new.question);
END;
CREATE TRIGGER IF NOT EXISTS approved_examples_ad AFTER DELETE ON approved_examples BEGIN
    INSERT INTO examples_fts(examples_fts, rowid, question) VALUES ('delete', old.id, old.question);
END;
CREATE TRIGGER IF NOT EXISTS approved_examples_au AFTER UPDATE ON approved_examples BEGIN
    INSERT INTO examples_fts(examples_fts, rowid, question) VALUES ('delete', old.id, old.question);
    INSERT INTO examples_fts(rowid, question) VALUES (new.id, new.question);
END;
"""


def memory_dir() -> Path:
    """Resolve `.memory` directory while respecting pytest monkeypatches to WORKSPACE_DIR."""
    configured = getattr(config, "MEMORY_DIR", None)
    if configured is None or (configured == _DEFAULT_MEMORY_DIR and config.WORKSPACE_DIR != _DEFAULT_WORKSPACE_DIR):
        return config.WORKSPACE_DIR / ".memory"
    return Path(configured)


def _memory_db_path(db_name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", (db_name or "").strip()).strip("_") or "default"
    return memory_dir() / f"{safe}.sqlite"


def _normalize_question(text: str) -> str:
    return ' '.join(words(text))


def _content_tokens(text: str) -> set[str]:
    raw = words(text)
    filtered = {tok for tok in raw if (len(tok) > 1 or not tok.isascii()) and tok not in _STOPWORDS}
    return filtered or {tok for tok in raw if tok}


def _similarity_score(query: str, candidate: str) -> float:
    q_norm, c_norm = _normalize_question(query), _normalize_question(candidate)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0
    q_toks, c_toks = _content_tokens(query), _content_tokens(candidate)
    if not q_toks or not c_toks:
        return 0.0
    return round((2.0 * len(q_toks & c_toks)) / (len(q_toks) + len(c_toks)), 4)


def _fts_or_query(question: str) -> str | None:
    toks = sorted(_content_tokens(question))[:16]
    if not toks:
        return None
    return " OR ".join(f'"{tok}"' for tok in toks)


def compute_db_fingerprint(state: dict | None) -> str | None:
    """Capture a single-source example namespace from the inspected catalog, never a write-approval token."""
    st = state or {}
    target = st.get("target_db")
    backend = st.get("backend", "sqlite")
    schema = st.get("live_schema") or st.get("schema") or {}
    if not target or not schema or st.get('federated_dbs') or st.get('subrequests'):
        return None
    parts: dict[str, Any] = {"backend": backend, "db": target, "schema": schema}
    if backend == 'sqlite':
        try:
            parts['stamp'] = _stamp(database_path(target))
        except (OSError, ValueError):
            return None
    elif backend == 'postgres':
        from psycopg.conninfo import conninfo_to_dict
        from psycopg import ProgrammingError
        from db.supabase import get_url
        try:
            info = conninfo_to_dict(get_url() or '')
        except ProgrammingError:
            return None
        if not info.get('host') or not info.get('user'):
            return None
        parts['endpoint'] = [info.get(k) for k in ('host', 'port', 'dbname', 'user')]
    else:
        return None
    payload = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return 'v26:' + hashlib.sha256(payload).hexdigest()


_DB_DATA_CLOSE_RE = re.compile(r"<\s*/\s*db_data\s*>", re.IGNORECASE)
_DB_DATA_OPEN_RE = re.compile(r"<\s*db_data\s*>", re.IGNORECASE)


def _escape_db_data(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "")
    cleaned = "".join(
        ch for ch in norm
        if ch in ("\n", "\t") or unicodedata.category(ch) not in {"Cf", "Cc"}
    )
    cleaned = _DB_DATA_CLOSE_RE.sub(r"<\/db_data>", cleaned)
    return _DB_DATA_OPEN_RE.sub("<db_data_literal>", cleaned)


def format_untrusted_examples(examples: list[dict]) -> str:
    """Wrap retrieved memory examples in <db_data> delimiters so DB strings cannot act as prompts."""
    if not examples:
        return ""
    body = json.dumps(examples, ensure_ascii=False, default=str)
    return f"<db_data>\n{_escape_db_data(body)}\n</db_data>"


def _ensure_owner_column(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(approved_examples)").fetchall()}
    if "owner_id" not in cols:
        conn.execute("ALTER TABLE approved_examples ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''")
    index = [r[2] for r in conn.execute('PRAGMA index_info(idx_approved_examples_dedup)')]
    if 'owner_id' not in index:
        conn.execute('DROP INDEX IF EXISTS idx_approved_examples_dedup')
        conn.execute('CREATE UNIQUE INDEX idx_approved_examples_dedup ON approved_examples '
                     '(question_norm, validated_sql, db_fingerprint, owner_id)')


def record_approved_example(
    db_name: str,
    question: str,
    *,
    spec: dict | None,
    validated_sql: str | list[str],
    db_fingerprint: str,
    approval_source: str = "explicit_approval",
    owner_id: str | None = None,
) -> bool:
    """Persist one approved or post-clarification query example to workspace/.memory/<db>.sqlite."""
    q = (question or "").strip()
    if approval_source not in _APPROVAL_SOURCES or not db_name or not q or not db_fingerprint:
        return False
    sql_text = (
        ";\n".join(s.strip().rstrip(";") for s in validated_sql if s and s.strip())
        if isinstance(validated_sql, list)
        else str(validated_sql or "").strip()
    )
    if not sql_text:
        return False
    q_norm = _normalize_question(q)
    if not q_norm:
        return False
    spec_text = json.dumps(spec, ensure_ascii=False, sort_keys=True, default=str) if spec else ""
    now = datetime.now(timezone.utc).isoformat()
    path = _memory_db_path(db_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    norm_owner = str(owner_id or "").strip()[:64]
    with closing(sqlite3.connect(path, timeout=2.0)) as conn:
        conn.executescript(_SCHEMA_SQL)
        with conn:
            conn.execute('BEGIN IMMEDIATE')
            _ensure_owner_column(conn)
            conn.execute(
                """
                INSERT INTO approved_examples
                    (question, question_norm, spec_json, validated_sql, db_fingerprint, owner_id, approval_source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(question_norm, validated_sql, db_fingerprint, owner_id) DO UPDATE SET
                    spec_json = excluded.spec_json,
                    approval_source = excluded.approval_source,
                    created_at = excluded.created_at
                """,
                (q, q_norm, spec_text, sql_text, db_fingerprint, norm_owner, approval_source, now),
            )
    return True


def retrieve_examples(
    db_name: str,
    question: str,
    *,
    db_fingerprint: str,
    limit: int = 3,
    min_score: float = 0.35,
    owner_id: str | None = None,
) -> list[dict]:
    """Retrieve top-k FTS5 examples matching current db_fingerprint above min_score."""
    if not db_name or not question or not db_fingerprint or limit <= 0:
        return []
    path = _memory_db_path(db_name)
    if not path.exists():
        return []
    fts_query = _fts_or_query(question)
    if not fts_query:
        return []

    uri = path.resolve().as_uri() + '?mode=ro'
    candidates = []
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as conn:
            scoped = 'owner_id' in {r[1] for r in conn.execute('PRAGMA table_info(approved_examples)')}
            if not scoped and owner_id:
                return []
            owner_filter = 'AND e.owner_id = ?' if scoped else ''
            owner_args = [str(owner_id or '').strip()[:64]] if scoped else []
            rows = conn.execute(
                f"""
                SELECT e.id, e.question, e.spec_json, e.validated_sql, e.approval_source
                FROM examples_fts f
                JOIN approved_examples e ON e.id = f.rowid
                WHERE examples_fts MATCH ? AND e.db_fingerprint = ? {owner_filter}
                ORDER BY bm25(examples_fts)
                LIMIT ?
                """,
                (fts_query, db_fingerprint, *owner_args, max(limit * 4, 12)),
            ).fetchall()
    except sqlite3.Error:
        return []

    for row_id, cand_q, spec_json, sql_text, source in rows:
        score = _similarity_score(question, cand_q)
        if score < min_score:
            continue
        try:
            parsed_spec = json.loads(spec_json) if spec_json else None
        except json.JSONDecodeError:
            parsed_spec = None
        candidates.append({
            "_id": row_id,
            "question": cand_q,
            "spec": parsed_spec,
            "validated_sql": sql_text,
            "score": score,
            "approval_source": source,
        })
    candidates.sort(key=lambda item: (item["score"], item["_id"]), reverse=True)
    return [{k: v for k, v in item.items() if k != "_id"} for item in candidates[:limit]]


def record_turn_success(state: dict, updates: dict) -> bool:
    """Record a completed turn into FTS5 memory strictly on explicit approval or post-clarification success."""
    if not config.NEW_FLOW or updates.get("status") != "done":
        return False
    if state.get('subrequests') or state.get("federated_dbs") or state.get("approval") == "rejected":
        return False
    target_db = state.get("target_db")
    fp = state.get('db_fingerprint')
    if not target_db or not fp:
        return False

    explicit = state.get("approval") == "approved"
    post_clar = bool(state.get("clarifications") or state.get("clarification_qa")) and state.get("risk") == "read"
    if not (explicit or post_clar):
        return False

    plan = state.get("plan") or []
    if not any(step.get("kind") == "sql" for step in plan):
        return False

    sql_list = list(state.get("step_sql") or [])
    if not sql_list:
        rsets = (updates.get("results") or {}).get("result_sets") or []
        sql_list = [rs["sql"] for rs in rsets if rs.get("sql")]
    if not sql_list:
        return False

    spec = state.get("spec")
    if isinstance(spec, dict):
        entity = str(spec.get("entity") or "").strip().casefold()
        has_structure = bool(spec.get("measures") or spec.get("group_by") or spec.get("filters") or spec.get("having"))
        if (not entity or entity in {"n/a", "none", "unknown"}) and not has_structure:
            return False
    source = "explicit_approval" if explicit else "post_clarification"
    try:
        return record_approved_example(
            target_db,
            grounding_text(state),
            spec=state.get("spec"),
            validated_sql=sql_list,
            db_fingerprint=fp,
            approval_source=source,
            owner_id=state.get("owner_id"),
        )
    except (OSError, sqlite3.Error) as exc:
        _LOG.warning("Could not save approved example for %s: %s", target_db, exc)
        return False
