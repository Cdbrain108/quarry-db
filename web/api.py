import hashlib
import logging
import math
import sqlite3
from contextlib import asynccontextmanager
from time import monotonic, time
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware

import config
from agent.memory_store import compute_db_fingerprint, record_approved_example
from agent.llm import route_diagnostics
from db import demo, manager, pg_tunnel, supabase
from db.backends import get_backend
from db.backends.base import BackendError
from db.discovery import infer_cross_db_links
from db.import_files import MAX_BYTES, MAX_FILES, import_dataset
from db.inspector import cached_catalog_metadata
from db.sandbox import cleanup_stale_sandboxes, display_cell
from web.identity import verified_owner
from web.session import Workspace, Workspaces, _CASUAL_ACK_RE, discuss_pending_confirm, prepare_turn
from web.session_store import SessionConflict, normalize_owner_id


class Source(BaseModel):
    backend: Literal["sqlite", "postgres"]


class PostgresTunnelRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    schema_name: str = Field(default="public", alias="schema", min_length=1, max_length=63)
    label: str | None = Field(default=None, max_length=64)
    model_config = {"populate_by_name": True}


class Selection(BaseModel):
    database: str | None = Field(default=None, max_length=80)


class SessionMeta(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=80)
    selected_context: dict[str, list[str]] | None = None


class Turn(BaseModel):
    text: str = Field(default="", max_length=4000)
    decision: Literal["approve", "reject", "cancel", "revise", "discuss"] | None = None
    interrupt_id: str | None = Field(default=None, max_length=64)
    request_id: str | None = Field(default=None, min_length=1, max_length=64)
    plan_hash: str | None = Field(default=None, max_length=128)
    revision: int | None = Field(default=None, ge=0)
    database: str | None = Field(default=None, max_length=80)
    selected_databases: list[str] = Field(default_factory=list, max_length=20)
    selected_tables: list[str] = Field(default_factory=list, max_length=100)
    selected_context: dict[str, list[str]] = Field(default_factory=dict)
    auto_discover: bool = True


def _allowed_origins() -> list[str]:
    raw = config.get_setting("ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def local_origin(request: Request):
    origin = request.headers.get("origin")
    if not origin:
        return
    allowed = _allowed_origins()
    if origin.rstrip("/") in allowed:
        return
    if urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower():
        raise HTTPException(403, "Open this workspace directly to use its API.")


def _auth_mode() -> str:
    return config.get_setting("QUARRY_AUTH_MODE", config.AUTH_MODE).lower()


def _owner(request: Request) -> str | None:
    mode = _auth_mode()
    if mode == "local":
        return normalize_owner_id(request.headers.get("x-workspace-owner"))
    if mode == "demo" and "authorization" not in request.headers:
        return None
    if not hasattr(request.state, 'owner'):
        request.state.owner = verified_owner(request.headers.get('authorization', ''))
    return request.state.owner


def _allowed_dbs_for(request: Request) -> set[str] | None:
    if _auth_mode() == "demo" and not _owner(request):
        return set(config.DEMO_DATABASES)
    return None


def _check_db_permission(session: Workspace, database: str | None) -> None:
    if database and session.allowed_dbs is not None and database.lower() not in session.allowed_dbs:
        raise HTTPException(403, f"Database `{database}` is not accessible in this workspace.")


def workspace(request: Request) -> Workspace:
    strict = _auth_mode() != "local"
    actor = _owner(request)
    try:
        manager = request.app.state.workspaces
        session = manager.find((request.headers.get('x-workspace-session') or '').strip() or None, owner_id=actor, strict=strict, pin=True)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    if session is None:
        raise HTTPException(404, "This workspace session expired. Reopen the workspace to start again.")
    try:
        yield session
    finally:
        with manager.lock:
            session.pins -= 1


def require_idle(session, *, allow_pending=False):
    if session.busy or (session.pending and not allow_pending):
        raise HTTPException(409, "Finish or cancel the current request first.")


def web_cell(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        return str(value)
    return display_cell(value)


def grid(columns, rows, *, truncated=False):
    return {
        "columns": columns,
        "rows": [[web_cell(value) for value in row] for row in rows],
        "truncated": truncated,
    }


def _sanitize_result_set(rs):
    sanitized = grid(
        list(rs.get("columns") or []),
        list(rs.get("rows") or []),
        truncated=bool(rs.get("truncated")),
    )
    return {
        **rs,
        "columns": sanitized["columns"],
        "rows": sanitized["rows"],
        "truncated": sanitized["truncated"],
        "row_count": rs.get("row_count", len(sanitized["rows"])),
    }


def _sanitize_run(run, *, include_subrequests=True):
    if not run:
        return run
    out = dict(run)
    if out.get("result"):
        result = out["result"]
        out["result"] = grid(
            list(result.get("columns") or []),
            list(result.get("rows") or []),
            truncated=bool(result.get("truncated")),
        )
        risk = out.get('risk')
        committed_write = risk in {'write', 'destructive'} if risk else bool(out.get('changed_tables'))
        if out.get('status') == 'done' and committed_write and 'effects' in result:
            out['result']['effects'] = list(result['effects'])
    if out.get("result_sets"):
        out["result_sets"] = [_sanitize_result_set(rs) for rs in out["result_sets"]]
    if not include_subrequests:
        out.pop("subrequests", None)
    elif out.get("subrequests"):
        out["subrequests"] = [_sanitize_run(part) for part in out["subrequests"]]
    return out


def view(session, request: Request):
    compact = request.headers.get("x-workspace-view") == "compact"
    data = session.view(include_history=not compact)
    runs = {run['run_id']: run for run in session.run_history}
    for index, message in enumerate(data['messages']):
        run = runs.get(message.get('run_id'))
        if not run or message['role'] != 'assistant':
            continue
        previews = []
        for result in run.get('result_sets') or []:
            if result.get('columns'):
                rows = result.get('rows') or []
                previews.append({**grid(result['columns'], rows[:config.CHAT_PREVIEW_ROWS], truncated=result.get('truncated', False)),
                                 'row_count': len(rows), 'name': result.get('name'), 'execution_status': result.get('execution_status')})
        if previews:
            data['messages'][index] = {**message, 'result_previews': previews}
    if data.get("last_run"):
        data["last_run"] = _sanitize_run(data["last_run"], include_subrequests=not compact)
    if data.get("last_failed_run"):
        data["last_failed_run"] = _sanitize_run(data["last_failed_run"])
    if data.get("run_history"):
        data["run_history"] = [_sanitize_run(run) for run in data["run_history"]]
    return data


Session = Annotated[Workspace, Depends(workspace)]
router = APIRouter(prefix="/api", dependencies=[Depends(local_origin)])


@router.post("/session", status_code=201)
def create_session(request: Request):
    actor = _owner(request)
    allowed = _allowed_dbs_for(request)
    available = [db for db in get_backend("sqlite").list_databases() if allowed is None or db.lower() in allowed]
    default_db = available[0] if len(available) == 1 else None
    if session := request.app.state.workspaces.create(active_db=default_db, owner_id=actor, allowed_dbs=allowed):
        return view(session, request)
    raise HTTPException(503, "There are too many open workspace sessions. Try again later.")


@router.get("/sessions")
def list_sessions(request: Request):
    strict = _auth_mode() != "local"
    actor = _owner(request)
    return {"sessions": request.app.state.workspaces.list_summaries(owner_id=actor, strict=strict)}


@router.post("/sessions", status_code=201)
def create_named_session(request: Request, payload: SessionMeta | None = None):
    actor = _owner(request)
    allowed = _allowed_dbs_for(request)
    title = payload.title if payload and payload.title else None
    available = [db for db in get_backend("sqlite").list_databases() if allowed is None or db.lower() in allowed]
    default_db = available[0] if len(available) == 1 else None
    if session := request.app.state.workspaces.create(title=title, active_db=default_db, owner_id=actor,
            allowed_dbs=allowed, selected_context=payload.selected_context if payload else None):
        return view(session, request)
    raise HTTPException(503, "There are too many open workspace sessions. Try again later.")


@router.post("/sessions/{session_id}/select")
def select_named_session(session_id: str, request: Request):
    strict = _auth_mode() != "local"
    actor = _owner(request)
    try:
        session = request.app.state.workspaces.find(session_id, owner_id=actor, strict=strict)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    if session is None:
        raise HTTPException(404, "That chat session could not be found.")
    with session.lock:
        return view(session, request)


@router.patch("/sessions/{session_id}")
def update_named_session(session_id: str, payload: SessionMeta, request: Request):
    strict = _auth_mode() != "local"
    actor = _owner(request)
    try:
        session = request.app.state.workspaces.find(session_id, owner_id=actor, strict=strict)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    if session is None:
        raise HTTPException(404, "That chat session could not be found.")
    with session.lock:
        if payload.title:
            session.title = payload.title.strip()
        if payload.selected_context is not None:
            session.selected_context = {k: list(v) for k, v in payload.selected_context.items()}
        request.app.state.workspaces._persist(session)
        return view(session, request)


@router.delete("/sessions/{session_id}")
def delete_named_session(session_id: str, request: Request):
    strict = _auth_mode() != "local"
    actor = _owner(request)
    try:
        deleted = request.app.state.workspaces.delete(session_id, owner_id=actor, strict=strict)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "That chat session could not be found.")
    return {"deleted": session_id}


@router.get("/session")
def get_session(request: Request, session: Session):
    with session.lock:
        return view(session, request)


@router.get("/health")
def health():
    """Expose liveness and DuckDB OLAP cache health."""
    from db.olap_cache import get_olap_health
    return {"status": "ok", "olap": get_olap_health()}


@router.get("/diagnostics")
def diagnostics():
    """Show which model routes and how many credentials the running process loaded."""
    from agent.contracts.bindings import intent_mode_status
    from db.olap_cache import get_olap_health
    return {**route_diagnostics(), "olap": get_olap_health(), "intent_mode": intent_mode_status()}


@router.get('/session/runs/{run_id}')
def get_session_run(run_id: str, session: Session):
    with session.lock:
        for run in reversed(session.run_history):
            if run['run_id'] == run_id:
                return _sanitize_run(run, include_subrequests=False)
    raise HTTPException(404, 'This result is no longer in the chat history.')


@router.post('/session/runs/{run_id}/approve')
def approve_session_run(run_id: str, request: Request, session: Session):
    """Certify a successful run into the fingerprint-scoped FTS5 approved-example memory store."""
    if _auth_mode() == 'demo' and not _owner(request):
        raise HTTPException(403, 'Example certification requires authentication.')

    with session.lock:
        run = next((r for r in reversed(session.run_history) if r['run_id'] == run_id), None)
        if run is None and session.last_run and session.last_run.get("run_id") == run_id:
            run = session.last_run
        if run is None:
            raise HTTPException(404, 'This result is no longer in the chat history.')
        sql_list = run.get('validated_sql')
        db_name = run.get('resolved_source')
        question = run.get('original_request')
        if (run.get('status') != 'done' or run.get('execution_status') not in {'ok', 'done', 'zero_row_success', 'truncated_preview'}
                or run.get('federated_dbs') or run.get('subrequests') or not sql_list or not db_name or not question):
            raise HTTPException(422, 'Only completed single-source SQL runs can be certified.')
        fp = run.get('db_fingerprint')
        if not fp:
            raise HTTPException(409, 'This run has no inspected source fingerprint. Run the question again.')
        saved = record_approved_example(
            db_name,
            question,
            spec=run.get('spec'),
            validated_sql=sql_list,
            db_fingerprint=fp,
            approval_source="explicit_approval",
            owner_id=session.owner_id,
        )
    return {"approved": bool(saved), "run_id": run_id, "database": db_name}


@router.get("/session/activity")
def get_activity(request: Request, session: Session, include_session: bool = False):
    with session.lock:
        timings = dict(session.timings)
        if session.busy and session.turn_started_mono is not None:
            timings["elapsed_ms"] = round((monotonic() - session.turn_started_mono) * 1000, 2)
        activity = {
            "busy": session.busy,
            "active_stage": session.active_stage,
            "activity": session.activity[:],
            "timings": timings,
            "counters": dict(session.counters),
            "stop_reason": session.stop_reason,
        }
        if include_session and not session.busy:
            activity["session"] = view(session, request)
        return activity


@router.post("/session/cancel")
def cancel_turn(request: Request, session: Session):
    with session.lock:
        request.app.state.workspaces.cancel_turn(session)
        return view(session, request)


@router.post("/session/reset")
def reset_session(request: Request, session: Session):
    with session.lock:
        require_idle(session, allow_pending=True)
        request.app.state.workspaces.clear(session)
        return view(session, request)


@router.put("/session/source")
def pick_source(payload: Source, request: Request, session: Session):
    with session.lock:
        require_idle(session)
        if payload.backend != session.backend:
            if payload.backend == 'postgres' and session.allowed_dbs is not None:
                raise HTTPException(403, 'Public demo sessions use the demo SQLite databases.')
            tunnel = pg_tunnel.get_tunnel(session.owner_id, session.session_id)
            with pg_tunnel.use_tunnel(tunnel):
                choices = get_backend(payload.backend).list_databases()
            if payload.backend == "postgres" and not choices:
                raise HTTPException(409, "Connect a PostgreSQL tunnel in the workspace first.")
            request.app.state.workspaces.clear(session, persist=False, keep_tunnel=(payload.backend == "postgres"))
            session.backend = payload.backend
            session.active_db = choices[0] if payload.backend == "postgres" else None
            session.selected_context = {}
            request.app.state.workspaces._persist(session)
        return view(session, request)


@router.post("/session/postgres/test")
def test_postgres_tunnel(payload: PostgresTunnelRequest, session: Session):
    if session.allowed_dbs is not None:
        raise HTTPException(403, "Public demo sessions cannot open external PostgreSQL tunnels.")
    try:
        return pg_tunnel.test_tunnel_connection(payload.url, payload.schema_name, label=payload.label)
    except pg_tunnel.TunnelError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/session/postgres/connect")
def connect_postgres_tunnel(payload: PostgresTunnelRequest, request: Request, session: Session):
    with session.lock:
        require_idle(session)
        if session.allowed_dbs is not None:
            raise HTTPException(403, "Public demo sessions cannot open external PostgreSQL tunnels.")
        try:
            entry = pg_tunnel.connect_tunnel(
                session.owner_id,
                session.session_id,
                payload.url,
                payload.schema_name,
                label=payload.label,
            )
        except pg_tunnel.TunnelError as exc:
            raise HTTPException(422, str(exc)) from None
        request.app.state.workspaces.clear(session, persist=False, keep_tunnel=True)
        session.backend = "postgres"
        session.active_db = entry.target
        session.selected_context = {}
        session.catalog_revision += 1
        request.app.state.workspaces._persist(session)
        return view(session, request)


@router.delete("/session/postgres")
def disconnect_postgres_tunnel(request: Request, session: Session):
    with session.lock:
        require_idle(session)
        pg_tunnel.clear_tunnel(session.owner_id, session.session_id)
        if session.backend == "postgres":
            request.app.state.workspaces.clear(session, persist=False)
            session.backend = "sqlite"
            session.active_db = None
            session.selected_context = {}
            session.catalog_revision += 1
            request.app.state.workspaces._persist(session)
        return view(session, request)


@router.post("/session/postgres/clear-owner")
def clear_owner_postgres_tunnels(request: Request):
    actor = _owner(request)
    cleared = pg_tunnel.clear_owner_tunnels(actor)
    return {"cleared": cleared}


@router.put("/session/database")
def pick_database(payload: Selection, request: Request, session: Session):
    with session.lock:
        require_idle(session)
        _check_db_permission(session, payload.database)
        with pg_tunnel.use_tunnel(pg_tunnel.get_tunnel(session.owner_id, session.session_id)):
            available = get_backend(session.backend).list_databases()
        if payload.database not in available:
            if payload.database is not None or session.backend != "sqlite":
                raise HTTPException(404, "Choose an available database.")
        session.active_db = payload.database
        if (
            session.backend == "sqlite"
            and payload.database
            and config.get_setting("QUARRY_OLAP_PREWARM", "1") != "0"
        ):
            try:
                from db.olap_cache import schedule_olap_refresh
                schedule_olap_refresh(manager.database_path(payload.database))
            except Exception:
                pass
        request.app.state.workspaces._persist(session)
        return view(session, request)


@router.post("/session/turns", status_code=202)
def start_turn(payload: Turn, request: Request, session: Session):
    with session.lock:
        manager = request.app.state.workspaces
        request_hash = hashlib.sha256(payload.model_dump_json(exclude={'request_id'}).encode()).hexdigest()
        if payload.request_id:
            if manager.store and manager.store.already_received(session, payload.request_id, request_hash):
                return view(session, request)
            if payload.request_id == session.last_turn_id:
                return view(session, request)
        if _auth_mode() == "demo" and not _owner(request):
            if payload.decision == "approve":
                raise HTTPException(403, "Public demo mode is read-only. Approvals require authentication.")
        for db in [*payload.selected_databases, *payload.selected_context.keys()]:
            _check_db_permission(session, db)
        require_idle(session, allow_pending=True)
        pending = session.pending
        approval = None
        if (pending and pending["id"] != payload.interrupt_id) or (not pending and payload.interrupt_id):
            raise HTTPException(409, "This review or question changed. Refresh the workspace before responding.")
        if pending and pending["type"] == "confirm":
            if payload.decision == 'discuss' or (payload.decision is None and _CASUAL_ACK_RE.fullmatch(payload.text.strip())):
                clean_text = payload.text.strip()
                if not clean_text:
                    raise HTTPException(422, "Enter a question or revision request about the pending plan.")
                discuss_pending_confirm(session, clean_text)
                session.last_turn_id = payload.request_id
                request.app.state.workspaces._persist(session)
                return view(session, request)
            if payload.decision == "approve":
                if payload.text.strip() or not payload.plan_hash or payload.revision is None or not payload.database:
                    raise HTTPException(400, 'Approval requires the displayed plan hash, revision and database, without edit text.')
                if _owner(request) != session.owner_id:
                    raise HTTPException(403, 'This review belongs to a different owner.')
                if time() >= (pending.get('expires') or 0):
                    raise HTTPException(409, 'This preview expired. Request a fresh preview.')
                if payload.plan_hash != pending.get('plan_hash'):
                    raise HTTPException(409, "The reviewed plan changed. Refresh the review card before approving.")
                if payload.revision is not None and payload.revision != pending.get("revision"):
                    raise HTTPException(409, "The plan revision changed. Refresh the review card before approving.")
                if payload.database is not None and payload.database != pending.get("database"):
                    raise HTTPException(409, "The target database changed. Refresh the review card before approving.")
                approval = {'approved': True, 'interrupt_id': payload.interrupt_id, 'plan_hash': payload.plan_hash,
                            'revision': payload.revision, 'database': payload.database, 'owner_id': _owner(request)}
        elif payload.decision and (not pending or payload.decision != "cancel"):
            raise HTTPException(409, "There is no review waiting for that decision.")
        elif not payload.decision and not payload.text.strip():
            raise HTTPException(422, "Enter a question or database task.")
        context_map = {
            db: list(dict.fromkeys(t for t in tables if t))
            for db, tables in payload.selected_context.items()
            if db
        }
        for db in payload.selected_databases:
            if db and db not in context_map:
                context_map[db] = []
        if not context_map and payload.selected_tables and session.active_db:
            context_map[session.active_db] = list(dict.fromkeys(t for t in payload.selected_tables if t))
        if not pending:
            session.selected_context = {k: list(v) for k, v in context_map.items()}
        selected_tables = list(dict.fromkeys(payload.selected_tables))
        if not selected_tables and session.active_db and session.active_db in context_map:
            selected_tables = context_map[session.active_db]
        graph_input, display = prepare_turn(
            session,
            payload.decision,
            payload.text.strip(),
            approval=approval,
            selected_tables=selected_tables,
            selected_context=context_map,
            auto_discover=payload.auto_discover,
        )
        manager.submit(session, graph_input, display, request_id=payload.request_id, request_hash=request_hash)
        return view(session, request)


@router.get("/explorer")
def explorer(session: Session):
    with session.lock:
        source, active = session.backend, session.active_db
        tunnel = pg_tunnel.get_tunnel(session.owner_id, session.session_id)
    backend = get_backend(source)
    with pg_tunnel.use_tunnel(tunnel):
        databases = [db for db in backend.list_databases() if session.allowed_dbs is None or db.lower() in session.allowed_dbs]
        data = {
            "backend": source,
            "database": active,
            "databases": databases,
            "relations": [],
            "access": "Local SQLite",
            "notice": "",
            "error": "",
            "supabase_configured": bool(supabase.get_url()),
            "pg_tunnel": tunnel.public_meta() if tunnel is not None else None,
        }
        if not active:
            return data
        if active not in databases:
            return {**data, "error": "The selected database is no longer available. Choose another database."}
        try:
            if source == "postgres":
                report, schema = backend.inspect_source(active)
                data["access"] = "Read/write" if report.write_access else "Read-only" if report.mode == "read" else "Write grants incomplete"
                if report.missing_read_grants:
                    data["notice"] = "Only tables this role can read are shown."
                counts, estimates = {}, frozenset()
            else:
                metadata = cached_catalog_metadata(manager.database_path(active))
                schema, counts, estimates = metadata.schema, metadata.counts, metadata.estimated_counts
        except BackendError as exc:
            return {**data, "error": str(exc)}
        except (sqlite3.Error, ValueError, OSError):
            return {**data, "error": "This database could not be opened. Check that it is a valid, available SQLite file."}
        data["relations"] = [
            {"name": name, **entry, "row_count": counts.get(name), "row_count_estimated": name in estimates}
            for name, entry in schema.items()
            if entry["kind"] != "index"
        ]
        return data


@router.get("/explorer/catalog")
def explorer_catalog(session: Session):
    """Return cached schemas, fast row counts, and cross-DB join links for every available database."""
    with session.lock:
        source, active = session.backend, session.active_db
        tunnel = pg_tunnel.get_tunnel(session.owner_id, session.session_id)
    backend = get_backend(source)
    with pg_tunnel.use_tunnel(tunnel):
        databases = [db for db in backend.list_databases() if session.allowed_dbs is None or db.lower() in session.allowed_dbs]
        items = []
        catalog_for_links = {}
        for db_name in databases:
            entry = {"name": db_name, "access": "Local SQLite", "relations": [], "notice": "", "error": "", "total_rows": 0}
            try:
                if source == "postgres":
                    report, schema = backend.inspect_source(db_name)
                    entry["access"] = "Read/write" if report.write_access else "Read-only" if report.mode == "read" else "Write grants incomplete"
                    if report.missing_read_grants:
                        entry["notice"] = "Only tables this role can read are shown."
                    counts, estimates = {}, frozenset()
                else:
                    metadata = cached_catalog_metadata(manager.database_path(db_name))
                    schema, counts, estimates = metadata.schema, metadata.counts, metadata.estimated_counts
                catalog_for_links[db_name] = {"schema": schema, "counts": counts}
                relations = []
                total_rows = 0
                for rel_name, rel_meta in schema.items():
                    if rel_meta["kind"] == "index":
                        continue
                    cnt = counts.get(rel_name)
                    if cnt is not None:
                        total_rows += cnt
                    relations.append({
                        "name": rel_name, **rel_meta, "row_count": cnt, "row_count_estimated": rel_name in estimates,
                    })
                entry["relations"] = relations
                entry["total_rows"] = total_rows
                entry["row_counts_complete"] = all(
                    relation["row_count"] is not None for relation in relations if relation["kind"] != "view"
                )
                entry["row_counts_estimated"] = bool(estimates)
            except BackendError as exc:
                entry["error"] = str(exc)
            except (sqlite3.Error, ValueError, OSError):
                entry["error"] = "This database could not be opened."
            items.append(entry)
        return {
            "backend": source,
            "active_db": active,
            "supabase_configured": bool(supabase.get_url()),
            "pg_tunnel": tunnel.public_meta() if tunnel is not None else None,
            "databases": items,
            "cross_db_links": infer_cross_db_links(catalog_for_links) if source == "sqlite" else [],
        }


def active_backend(session, database):
    with session.lock:
        target, source = session.active_db, session.backend
    if not target or database != target:
        raise HTTPException(409, "Select the database before previewing its rows.")
    return get_backend(source)


TableName = Annotated[str, Field(min_length=1, max_length=512)]


@router.get("/explorer/rows")
def rows(session: Session, database: str, table: TableName):
    backend = active_backend(session, database)
    with pg_tunnel.use_tunnel(pg_tunnel.get_tunnel(session.owner_id, session.session_id)):
        columns, values = backend.read_table(database, table, config.UI_TABLE_PREVIEW_ROWS)
    return grid(columns, values, truncated=len(values) == config.UI_TABLE_PREVIEW_ROWS)


@router.get("/explorer/count")
def row_count(session: Session, database: str, table: TableName):
    with pg_tunnel.use_tunnel(pg_tunnel.get_tunnel(session.owner_id, session.session_id)):
        return {"count": active_backend(session, database).row_count(database, table)}


def use_sqlite(request, session, database):
    if session.backend != "sqlite":
        request.app.state.workspaces.clear(session, persist=False)
        session.backend = "sqlite"
        session.selected_context = {}
    session.active_db = database


@router.post("/sample")
def load_sample(request: Request, session: Session):
    with session.lock:
        require_idle(session)
        _check_db_permission(session, demo.NAME)
        demo.load_sample()
        use_sqlite(request, session, demo.NAME)
        request.app.state.workspaces._persist(session)
        return view(session, request)


@router.post("/sample/report")
def sample_report(request: Request, session: Session):
    with session.lock:
        require_idle(session)
        if session.backend != "sqlite" or session.active_db != demo.NAME:
            raise HTTPException(409, "Load the sample database first.")
        source = {'backend': 'sqlite', 'target_db': demo.NAME, 'schema': get_backend('sqlite').get_schema(demo.NAME)}
        fp = compute_db_fingerprint(source)
        result = demo.run_example()
        sample_grid = grid(result.columns, result.rows, truncated=result.truncated)
        session.last_run = {
            "run_id": uuid4().hex,
            "turn_index": session.turn_counter + 1,
            "timestamp": time(),
            "original_request": "Sample sales by product category",
            "resolved_source": demo.NAME,
            "db_fingerprint": fp,
            "spec": None,
            "backend": "sqlite",
            "resolved_filters": [],
            "referenced_run_ids": [],
            "validated_sql": [demo.QUERY],
            "actual_engine_sql": result.actual_engine_sql,
            "result_sets": [{**result.result_sets[0], "name": "Sample sales by product category"}],
            "truncated": sample_grid["truncated"],
            "execution_status": "done",
            "evidence_refs": [],
            "stop_reason": "completed",
            "timings": {},
            "counters": {"model_calls": 0, "data_statements": 1},
            "database": demo.NAME,
            "request": "Sample sales by product category",
            "status": "done",
            "result": sample_grid,
            "sql": [demo.QUERY],
            "changed_tables": {},
            "federated_dbs": [],
            "auto_discovered": False,
            "guardian_report": {
                "ast_guardian": {"status": "verified", "detail": "Verified read-only demo SQL"},
                "volume_guardian": {"status": "verified", "max_rows_affected": 0, "threshold": config.BULK_WRITE_CONFIRM_THRESHOLD, "detail": "Read-only query"},
                "isolation_guardian": {"status": "verified", "detail": "Zero-copy read-only mode"},
                "provenance_guardian": {"status": "verified", "sources": [demo.NAME], "tables_touched": ["orders", "products"]},
            },
        }
        request.app.state.workspaces._persist(session)
        return view(session, request)


def save_import(request, session, files):
    with session.lock:
        require_idle(session)
        database, tables = import_dataset(files)
        use_sqlite(request, session, database)
        request.app.state.workspaces._persist(session)
        try:
            import threading
            from db.olap_cache import ensure_duckdb_cache

            db_path = manager.database_path(database)
            threading.Thread(target=ensure_duckdb_cache, args=(db_path,), daemon=True).start()
        except Exception:
            pass
        return {"session": view(session, request), "tables": tables}


@router.get("/traces")
def list_traces(request: Request, session: Session, limit: int = 20):
    store = request.app.state.workspaces.store
    if store is None:
        return {"traces": []}
    return {"traces": store.list_decision_traces(session.session_id, session.owner_id, limit=limit)}


@router.get("/traces/{turn_id}")
def get_trace(turn_id: str, request: Request, session: Session):
    from agent.decision_trace import redact_trace_for_summary

    store = request.app.state.workspaces.store
    if store is None:
        raise HTTPException(404, "Decision trace store is not enabled.")
    segments = store.get_decision_trace(session.session_id, session.owner_id, turn_id)
    if not segments:
        raise HTTPException(404, "Decision trace not found.")
    return {"turn_id": turn_id, "segments": [redact_trace_for_summary(s) for s in segments if s]}


# Bounded owner-scoped async import job tracker for live UI conversion progress
import shutil as _shutil
import threading as _threading
from pathlib import Path as _Path, PurePosixPath as _PurePosixPath
from tempfile import mkdtemp as _mkdtemp
from time import monotonic as _monotonic
from db.import_files import FORMATS as _IMPORT_FORMATS, _stream_to_disk as _stream_import_file, import_staged_files as _import_staged_files

_IMPORT_JOBS_LOCK = _threading.Lock()
_IMPORT_JOBS: dict[str, dict] = {}
_MAX_IMPORT_JOBS = 64


def _set_job(job_id: str, **updates) -> None:
    with _IMPORT_JOBS_LOCK:
        job = _IMPORT_JOBS.get(job_id)
        if job is not None:
            job.update(updates)
            job["updated_at"] = time()


def _run_import_job(job_id: str, app, session, owner_id: str | None, stage_dir: _Path, staged_files: list[tuple[str, _Path]], started_mono: float) -> None:
    def _on_progress(ev: dict) -> None:
        stage = ev.get("stage") or "converting"
        pct = 15
        if stage == "inspecting":
            pct = 20
        elif stage == "converting":
            t_done = ev.get("table_rows_done")
            t_tot = ev.get("table_rows_total")
            if isinstance(t_done, int) and isinstance(t_tot, int) and t_tot > 0:
                pct = min(88, 25 + int(round((t_done / t_tot) * 63)))
            else:
                pct = 75
        elif stage == "loading":
            pct = 92
        upd = {
            "stage": stage,
            "progress_pct": pct,
            "elapsed_ms": round((_monotonic() - started_mono) * 1000.0, 1),
        }
        for key in ("file", "file_index", "files_total", "table", "rows_done", "table_rows_done", "table_rows_total", "rows_per_sec", "tables", "message"):
            if key in ev:
                upd[key] = ev[key]
        _set_job(job_id, **upd)

    try:
        database, tables = _import_staged_files(staged_files, on_progress=_on_progress)
        with session.lock:
            require_idle(session)
            session.backend = "sqlite"
            session.active_db = database
            session.selected_context = {database: [t["name"] for t in tables]}
            app.state.workspaces._persist(session)
            # Minimal view matching save_import
            sess_view = session.view(include_history=False)
        try:
            from db.olap_cache import ensure_duckdb_cache
            db_path = manager.database_path(database)
            _threading.Thread(target=ensure_duckdb_cache, args=(db_path,), daemon=True).start()
        except Exception:
            pass
        elapsed_ms = round((_monotonic() - started_mono) * 1000.0, 1)
        _set_job(
            job_id,
            status="done",
            stage="ready",
            progress_pct=100,
            database=database,
            tables=tables,
            rows_done=sum(t.get("rows", 0) for t in tables),
            elapsed_ms=elapsed_ms,
            result={"session": sess_view, "tables": tables, "database": database, "elapsed_ms": elapsed_ms},
        )
    except Exception as exc:
        _set_job(
            job_id,
            status="error",
            stage="error",
            error=str(exc) or type(exc).__name__,
            elapsed_ms=round((_monotonic() - started_mono) * 1000.0, 1),
        )
    finally:
        _shutil.rmtree(stage_dir, ignore_errors=True)


@router.post("/imports/start", status_code=202)
async def start_import(request: Request, session: Session):
    if _auth_mode() == "demo" and not _owner(request):
        raise HTTPException(403, "Public demo mode is read-only. File imports require authentication.")
    manager.require_writes()
    with session.lock:
        require_idle(session)
    content_length = request.headers.get("content-length", "")
    if not content_length.isascii() or not content_length.isdecimal():
        raise HTTPException(411, "The upload must include its content length.")
    if len(content_length) > 12 or int(content_length) > MAX_BYTES + 256 * 1024:
        raise HTTPException(413, f"The combined upload limit is {MAX_BYTES // (1024 * 1024)} MiB.")
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
        raise HTTPException(415, "Select files in the upload panel.")

    config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = _Path(_mkdtemp(prefix=".stage-job-", dir=config.WORKSPACE_DIR))
    staged_files: list[tuple[str, _Path]] = []
    remaining_bytes = MAX_BYTES
    try:
        async with request.form(max_files=MAX_FILES, max_fields=0) as form:
            files = [
                (item.filename, item.file)
                for key, item in form.multi_items()
                if key == "files" and isinstance(item, UploadFile) and item.filename
            ]
            if not 1 <= len(files) <= MAX_FILES:
                raise HTTPException(400, f"Select one to {MAX_FILES} files.")
            for idx, (filename, file_obj) in enumerate(files):
                ext = _PurePosixPath(filename.replace("\\", "/")).suffix.lower()
                if ext not in _IMPORT_FORMATS:
                    raise HTTPException(400, "Upload CSV, TSV, Excel (.xlsx), JSON, Parquet, or SQLite (.db) files.")
                dest = stage_dir / f"upload_{idx}{ext}"
                written = await run_in_threadpool(_stream_import_file, file_obj, dest, remaining_bytes)
                remaining_bytes -= written
                staged_files.append((filename, dest))
    except Exception:
        _shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    job_id = uuid4().hex
    owner_id = _owner(request)
    started_mono = _monotonic()
    file_names = [fn for fn, _ in staged_files]
    job_record = {
        "job_id": job_id,
        "session_id": session.session_id,
        "owner_id": owner_id,
        "status": "running",
        "stage": "uploading",
        "progress_pct": 12,
        "files": file_names,
        "tables": [],
        "rows_done": 0,
        "table_rows_done": 0,
        "table_rows_total": 0,
        "rows_per_sec": 0,
        "elapsed_ms": 0.0,
        "engine_targets": ["sqlite", "duckdb_olap"],
        "error": None,
        "result": None,
        "updated_at": time(),
    }
    with _IMPORT_JOBS_LOCK:
        _IMPORT_JOBS[job_id] = job_record
        if len(_IMPORT_JOBS) > _MAX_IMPORT_JOBS:
            oldest = next(iter(_IMPORT_JOBS))
            if oldest != job_id:
                _IMPORT_JOBS.pop(oldest, None)

    _threading.Thread(
        target=_run_import_job,
        args=(job_id, request.app, session, owner_id, stage_dir, staged_files, started_mono),
        daemon=True,
    ).start()
    return {k: v for k, v in job_record.items() if k != "owner_id"}


@router.get("/imports/jobs/{job_id}")
def get_import_job(job_id: str, request: Request, session: Session):
    owner_id = _owner(request)
    with _IMPORT_JOBS_LOCK:
        job = _IMPORT_JOBS.get(job_id)
        if job is None or job.get("session_id") != session.session_id or job.get("owner_id") != owner_id:
            raise HTTPException(404, "Import job not found.")
        return {k: v for k, v in dict(job).items() if k != "owner_id"}


@router.post("/imports", status_code=201)
async def upload(request: Request, session: Session):
    if _auth_mode() == "demo" and not _owner(request):
        raise HTTPException(403, "Public demo mode is read-only. File imports require authentication.")
    manager.require_writes()
    content_length = request.headers.get("content-length", "")
    if not content_length.isascii() or not content_length.isdecimal():
        raise HTTPException(411, "The upload must include its content length.")
    if len(content_length) > 12 or int(content_length) > MAX_BYTES + 256 * 1024:
        raise HTTPException(413, f"The combined upload limit is {MAX_BYTES // (1024 * 1024)} MiB.")
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
        raise HTTPException(415, "Select files in the upload panel.")
    async with request.form(max_files=MAX_FILES, max_fields=0) as form:
        files = [
            (item.filename, item.file)
            for key, item in form.multi_items()
            if key == "files" and isinstance(item, UploadFile) and item.filename
        ]
        return await run_in_threadpool(save_import, request, session, files)


def create_app(llm=None):
    @asynccontextmanager
    async def lifespan(app):
        mode = _auth_mode()
        if mode not in {'local', 'demo', 'shared'}:
            raise RuntimeError('QUARRY_AUTH_MODE must be local, demo or shared.')
        if config.get_setting('QUARRY_DEPLOYMENT') == 'production':
            if mode == 'local' or not config.NEW_FLOW or not config.get_setting('QUARRY_FIREBASE_PROJECT_ID'):
                raise RuntimeError('Production requires shared/demo auth, QUARRY_FIREBASE_PROJECT_ID and QUARRY_NEW_FLOW=1.')
        supabase.get_mode()
        cleanup_stale_sandboxes()
        app.state.workspaces = Workspaces(llm)
        llm_log = logging.getLogger("agent.llm")
        if not llm_log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
            llm_log.addHandler(handler)
        llm_log.setLevel(logging.INFO)
        logging.getLogger("uvicorn.error").info("Quarry model routes: %s", route_diagnostics())
        if llm is None:
            from threading import Thread
            from db.discovery import build_sqlite_catalog

            Thread(target=build_sqlite_catalog, daemon=True).start()
        try:
            yield
        finally:
            await run_in_threadpool(app.state.workspaces.close)

    app = FastAPI(title="Quarry DB", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=4096, compresslevel=3)
    extra_hosts = [h.strip() for h in config.get_setting("ALLOWED_HOSTS", "").split(",") if h.strip()]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", *extra_hosts])
    origins = _allowed_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Accept", "Authorization", "Content-Type", "X-Workspace-Session", "X-Workspace-Owner", "X-Workspace-View"],
        )
    app.include_router(router)

    @app.exception_handler(SessionConflict)
    async def session_conflict(_, exc):
        return JSONResponse({'detail': str(exc)}, status_code=409)

    @app.exception_handler(manager.ReadOnlyWorkspace)
    async def readonly_workspace(_, exc):
        return JSONResponse({'detail': str(exc)}, status_code=403)

    @app.exception_handler(BackendError)
    @app.exception_handler(ValueError)
    async def bad_request(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(sqlite3.Error)
    @app.exception_handler(OSError)
    async def database_error(_, exc):
        return JSONResponse(
            {"detail": "The database operation could not finish. Check the workspace and try again."},
            status_code=422,
        )

    dist = config.ROOT / "frontend" / "dist"
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")
    schema_cards_dir = dist / "schema-cards"
    if not schema_cards_dir.is_dir():
        schema_cards_dir = config.ROOT / "frontend" / "public" / "schema-cards"
    if schema_cards_dir.is_dir():
        app.mount("/schema-cards", StaticFiles(directory=schema_cards_dir), name="schema-cards")

    @app.get("/quarry.svg", include_in_schema=False)
    @app.get("/quarry-day.svg", include_in_schema=False)
    def logo():
        return FileResponse(config.ROOT / "frontend" / "public" / "quarry-day.svg")

    @app.get("/quarry-night.svg", include_in_schema=False)
    def logo_night():
        return FileResponse(config.ROOT / "frontend" / "public" / "quarry-night.svg")

    @app.get("/quarry-logo.png", include_in_schema=False)
    def logo_png():
        return FileResponse(config.ROOT / "frontend" / "public" / "quarry-logo.png")

    @app.get("/ufo-craft.png", include_in_schema=False)
    def ufo_craft_png():
        return FileResponse(config.ROOT / "frontend" / "public" / "ufo-craft.png")

    @app.get("/gargantua-blackhole.jpg", include_in_schema=False)
    def gargantua_blackhole_jpg():
        return FileResponse(config.ROOT / "frontend" / "public" / "gargantua-blackhole.jpg")

    @app.get("/endurance-station.png", include_in_schema=False)
    def endurance_station_png():
        return FileResponse(config.ROOT / "frontend" / "public" / "endurance-station.png")

    @app.get("/nebula-space.jpg", include_in_schema=False)
    def nebula_space_jpg():
        return FileResponse(config.ROOT / "frontend" / "public" / "nebula-space.jpg")

    @app.get("/anuj-pilot.png", include_in_schema=False)
    def anuj_pilot_png():
        return FileResponse(config.ROOT / "frontend" / "public" / "anuj-pilot.png")

    @app.get("/", include_in_schema=False)
    @app.get("/workspace", include_in_schema=False)
    def frontend():
        index = dist / "index.html"
        if not index.is_file():
            return JSONResponse(
                {"detail": "Build the frontend with npm --prefix frontend run build, or start Vite."},
                status_code=503,
            )
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
