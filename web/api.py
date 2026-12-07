import math
import sqlite3
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware

import config
from agent.argus_analyst import analyze_result, answer_argus_question
from db import demo, manager, supabase
from db.backends import get_backend
from db.backends.base import BackendError
from db.discovery import infer_cross_db_links
from db.import_files import MAX_BYTES, MAX_FILES, import_dataset
from db.inspector import cached_schema_and_counts
from db.sandbox import cleanup_stale_sandboxes, display_cell
from web.session import Workspace, Workspaces, prepare_turn


class Source(BaseModel):
    backend: Literal["sqlite", "postgres"]


class Selection(BaseModel):
    database: str | None = Field(default=None, max_length=80)


class SessionMeta(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=80)
    selected_context: dict[str, list[str]] | None = None


class Turn(BaseModel):
    text: str = Field(default="", max_length=4000)
    decision: Literal["approve", "reject", "cancel", "revise"] | None = None
    interrupt_id: str | None = Field(default=None, max_length=32)
    request_id: str | None = Field(default=None, min_length=1, max_length=64)
    selected_databases: list[str] = Field(default_factory=list, max_length=20)
    selected_tables: list[str] = Field(default_factory=list, max_length=100)
    selected_context: dict[str, list[str]] = Field(default_factory=dict)
    auto_discover: bool = True


class ArgusRequest(BaseModel):
    database: str | None = Field(default=None, max_length=80)
    table: str | None = Field(default=None, max_length=200)
    question: str = Field(default="", max_length=2000)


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


def workspace(request: Request) -> Workspace:
    session = request.app.state.workspaces.find(request.headers.get("x-workspace-session"))
    if session is None:
        raise HTTPException(404, "This workspace session expired. Reopen the workspace to start again.")
    return session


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


def view(session):
    data = session.view()
    run = data["last_run"]
    if run and run["result"]:
        result = run["result"]
        data["last_run"] = {**run, "result": grid(result["columns"], result["rows"], truncated=result["truncated"])}
    return data


Session = Annotated[Workspace, Depends(workspace)]
router = APIRouter(prefix="/api", dependencies=[Depends(local_origin)])


@router.post("/session", status_code=201)
def create_session(request: Request):
    available = get_backend("sqlite").list_databases()
    default_db = available[0] if len(available) == 1 else None
    if session := request.app.state.workspaces.create(active_db=default_db):
        return session.view()
    raise HTTPException(503, "There are too many open workspace sessions. Try again later.")


@router.get("/sessions")
def list_sessions(request: Request):
    return {"sessions": request.app.state.workspaces.list_summaries()}


@router.post("/sessions", status_code=201)
def create_named_session(request: Request, payload: SessionMeta | None = None):
    title = payload.title if payload and payload.title else None
    available = get_backend("sqlite").list_databases()
    default_db = available[0] if len(available) == 1 else None
    if session := request.app.state.workspaces.create(title=title, active_db=default_db):
        if payload and payload.selected_context:
            session.selected_context = {k: list(v) for k, v in payload.selected_context.items()}
        return session.view()
    raise HTTPException(503, "There are too many open workspace sessions. Try again later.")


@router.post("/sessions/{session_id}/select")
def select_named_session(session_id: str, request: Request):
    session = request.app.state.workspaces.find(session_id)
    if session is None:
        raise HTTPException(404, "That chat session could not be found.")
    with session.lock:
        return view(session)


@router.patch("/sessions/{session_id}")
def update_named_session(session_id: str, payload: SessionMeta, request: Request):
    session = request.app.state.workspaces.find(session_id)
    if session is None:
        raise HTTPException(404, "That chat session could not be found.")
    with session.lock:
        if payload.title:
            session.title = payload.title.strip()
        if payload.selected_context is not None:
            session.selected_context = {k: list(v) for k, v in payload.selected_context.items()}
        return view(session)


@router.delete("/sessions/{session_id}")
def delete_named_session(session_id: str, request: Request):
    if not request.app.state.workspaces.delete(session_id):
        raise HTTPException(404, "That chat session could not be found.")
    return {"deleted": session_id}


@router.get("/session")
def get_session(session: Session):
    with session.lock:
        return view(session)


@router.get("/session/activity")
def get_activity(session: Session):
    with session.lock:
        return {"busy": session.busy, "activity": session.activity[:]}


@router.post("/session/reset")
def reset_session(request: Request, session: Session):
    with session.lock:
        require_idle(session, allow_pending=True)
        request.app.state.workspaces.clear(session)
        return session.view()


@router.put("/session/source")
def pick_source(payload: Source, request: Request, session: Session):
    with session.lock:
        require_idle(session)
        if payload.backend != session.backend:
            choices = get_backend(payload.backend).list_databases()
            if payload.backend == "postgres" and not choices:
                raise HTTPException(409, "Set DATABASE_URL in .env to enable Supabase.")
            request.app.state.workspaces.clear(session)
            session.backend = payload.backend
            session.active_db = choices[0] if payload.backend == "postgres" else None
            session.selected_context = {}
        return view(session)


@router.put("/session/database")
def pick_database(payload: Selection, session: Session):
    with session.lock:
        require_idle(session)
        if payload.database not in get_backend(session.backend).list_databases():
            if payload.database is not None or session.backend != "sqlite":
                raise HTTPException(404, "Choose an available database.")
        session.active_db = payload.database
        return view(session)


@router.post("/session/turns", status_code=202)
def start_turn(payload: Turn, request: Request, session: Session):
    with session.lock:
        if payload.request_id and payload.request_id == session.last_turn_id:
            return view(session)
        require_idle(session, allow_pending=True)
        pending = session.pending
        if (pending and pending["id"] != payload.interrupt_id) or (not pending and payload.interrupt_id):
            raise HTTPException(409, "This review or question changed. Refresh the workspace before responding.")
        if pending and pending["type"] == "confirm":
            if not payload.decision:
                raise HTTPException(409, "Choose Approve, Revise or Cancel on the review card.")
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
            selected_tables=selected_tables,
            selected_context=context_map,
            auto_discover=payload.auto_discover,
        )
        request.app.state.workspaces.submit(session, graph_input, display)
        session.last_turn_id = payload.request_id
        return view(session)


@router.get("/explorer")
def explorer(session: Session):
    with session.lock:
        source, active = session.backend, session.active_db
    backend = get_backend(source)
    databases = backend.list_databases()
    data = {
        "backend": source,
        "database": active,
        "databases": databases,
        "relations": [],
        "access": "Local SQLite",
        "notice": "",
        "error": "",
        "supabase_configured": bool(supabase.get_url()),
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
            counts = {}
        else:
            schema, counts = cached_schema_and_counts(manager.database_path(active))
    except BackendError as exc:
        return {**data, "error": str(exc)}
    except (sqlite3.Error, ValueError, OSError):
        return {**data, "error": "This database could not be opened. Check that it is a valid, available SQLite file."}
    data["relations"] = [
        {"name": name, **entry, "row_count": counts.get(name)}
        for name, entry in schema.items()
        if entry["kind"] != "index"
    ]
    return data


@router.get("/explorer/catalog")
def explorer_catalog(session: Session):
    """Return cached schemas, fast row counts, and cross-DB join links for every available database."""
    with session.lock:
        source, active = session.backend, session.active_db
    backend = get_backend(source)
    databases = backend.list_databases()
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
                counts = {}
            else:
                schema, counts = cached_schema_and_counts(manager.database_path(db_name))
            catalog_for_links[db_name] = {"schema": schema, "counts": counts}
            relations = []
            total_rows = 0
            for rel_name, rel_meta in schema.items():
                if rel_meta["kind"] == "index":
                    continue
                cnt = counts.get(rel_name)
                if cnt is not None:
                    total_rows += cnt
                relations.append({"name": rel_name, **rel_meta, "row_count": cnt})
            entry["relations"] = relations
            entry["total_rows"] = total_rows
        except BackendError as exc:
            entry["error"] = str(exc)
        except (sqlite3.Error, ValueError, OSError):
            entry["error"] = "This database could not be opened."
        items.append(entry)
    return {
        "backend": source,
        "active_db": active,
        "supabase_configured": bool(supabase.get_url()),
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
    columns, values = backend.read_table(database, table, config.UI_TABLE_PREVIEW_ROWS)
    return grid(columns, values, truncated=len(values) == config.UI_TABLE_PREVIEW_ROWS)


@router.get("/explorer/count")
def row_count(session: Session, database: str, table: TableName):
    return {"count": active_backend(session, database).row_count(database, table)}


def _argus_source_data(session: Workspace, payload: ArgusRequest):
    if payload.database and payload.table:
        backend = get_backend(session.backend)
        cols, vals = backend.read_table(payload.database, payload.table, config.UI_TABLE_PREVIEW_ROWS)
        return cols, vals, f"{payload.database}.{payload.table}"
    run = session.last_run
    if run and run.get("result") and run["result"].get("columns"):
        res = run["result"]
        return res["columns"], res["rows"], run.get("request") or "Latest Query Result"
    raise HTTPException(409, "Run a SQL query or select a table before launching Argus AI Analyst.")


@router.post("/argus/analyze")
def argus_analyze(payload: ArgusRequest, request: Request, session: Session):
    with session.lock:
        require_idle(session)
        cols, vals, title = _argus_source_data(session, payload)
        llm = request.app.state.workspaces.llm
    report = analyze_result(cols, vals, title=title, llm=llm)
    with session.lock:
        session.argus_report = report
        return view(session)


@router.post("/argus/ask")
def argus_ask(payload: ArgusRequest, request: Request, session: Session):
    question = payload.question.strip()
    if not question:
        raise HTTPException(422, "Enter an analytical question for Argus AI Analyst.")
    with session.lock:
        require_idle(session)
        cols, vals, title = _argus_source_data(session, payload)
        llm = request.app.state.workspaces.llm
    reply = answer_argus_question(cols, vals, question, title=title, llm=llm)
    with session.lock:
        session.add_message("user", f"[Argus] {question}")
        session.add_message(
            "assistant",
            reply["answer"],
            status="done",
            argus=True,
        )
        session.argus_report = reply["profile"]
        return view(session)


def use_sqlite(request, session, database):
    if session.backend != "sqlite":
        request.app.state.workspaces.clear(session)
        session.backend = "sqlite"
    session.active_db = database


@router.post("/sample")
def load_sample(request: Request, session: Session):
    with session.lock:
        require_idle(session)
        demo.load_sample()
        use_sqlite(request, session, demo.NAME)
        return view(session)


@router.post("/sample/report")
def sample_report(session: Session):
    with session.lock:
        require_idle(session)
        if session.backend != "sqlite" or session.active_db != demo.NAME:
            raise HTTPException(409, "Load the sample database first.")
        result = demo.run_example()
        session.last_run = {
            "database": demo.NAME,
            "request": "Sample sales by product category",
            "status": "done",
            "result": grid(result.columns, result.rows, truncated=result.truncated),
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
        session.argus_report = None
        return view(session)


def save_import(request, session, files):
    with session.lock:
        require_idle(session)
        database, tables = import_dataset(files)
        use_sqlite(request, session, database)
        try:
            import threading
            from db.olap_cache import ensure_duckdb_cache

            db_path = manager.database_path(database)
            threading.Thread(target=ensure_duckdb_cache, args=(db_path,), daemon=True).start()
        except Exception:
            pass
        return {"session": view(session), "tables": tables}


@router.post("/imports", status_code=201)
async def upload(request: Request, session: Session):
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
        cleanup_stale_sandboxes()
        app.state.workspaces = Workspaces(llm)
        try:
            yield
        finally:
            await run_in_threadpool(app.state.workspaces.close)

    app = FastAPI(title="Quarry DB", lifespan=lifespan)
    extra_hosts = [h.strip() for h in config.get_setting("ALLOWED_HOSTS", "").split(",") if h.strip()]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", *extra_hosts])
    origins = _allowed_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=["Accept", "Content-Type", "X-Workspace-Session"],
        )
    app.include_router(router)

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
