import hashlib
import inspect
import json
import logging
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from time import monotonic, time
from uuid import uuid4

import sqlite3
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from agent.evidence import compute_plan_hash as _canonical_plan_hash
from langgraph.types import Command

from agent.definitions import applied_definitions
from agent.failures import classify_failure
from agent.graph import build_graph, discard_thread, pending_interrupt, thread_config
from agent.state import new_turn_state
from agent.telemetry import ensure_telemetry, finalize_telemetry, get_cancel_event, register_cancel_event, resume_turn_clock, unregister_cancel_event
import config
from db import pg_tunnel
from db.sandbox import drop_sandbox
from db.operation_lock import try_lock
from web.session_store import SessionConflict, SessionStore, normalize_owner_id


_CASUAL_ACK_RE = re.compile(
    r"^(?:y|yes|yep|yeah|ok|okay|sure|k|kk|alright|fine|sounds\s+good|looks\s+good|go\s+ahead|proceed|apply|run\s+it|confirm|approve|approved)[.! ]*$",
    re.IGNORECASE,
)


def compute_plan_hash(pending: dict, state: dict | None = None) -> str:
    """Delegate to canonical agent.evidence.compute_plan_hash so graph, API, and session digests match."""
    state = state or {}
    revision = pending.get("revision")
    if revision is None:
        revision = state.get("revision_rounds", 0)
    return _canonical_plan_hash(
        pending.get("database") or state.get("target_db") or "",
        pending.get("backend") or state.get("backend") or "sqlite",
        list(pending.get("statements") or state.get("step_sql") or []),
        list(pending.get("effects") or state.get("sandbox_effects") or []),
        int(revision or 0),
    )


def _normalize_result_sets(state: dict, result: dict | None, statements: list[str]) -> list[dict]:
    raw_sets = (result or {}).get("result_sets") or state.get("result_sets") or []
    normalized: list[dict] = []
    if raw_sets:
        for idx, entry in enumerate(raw_sets, 1):
            cols = list(entry.get("columns") or [])
            rows = list(entry.get("rows") or [])
            truncated = bool(entry.get("truncated"))
            row_count = entry.get("row_count", len(rows))
            exec_status = entry.get("execution_status") or (
                "truncated_preview" if truncated else ("zero_row_success" if cols and not rows else "ok")
            )
            grid = {
                "name": entry.get("name") or f"Result {idx}",
                "sql": entry.get("sql") or (statements[idx - 1] if idx - 1 < len(statements) else ""),
                "columns": cols,
                "rows": rows,
                "truncated": truncated,
                "row_count": row_count,
                "execution_status": exec_status,
            }
            eng = entry.get("engine") or (result or {}).get("engine")
            if eng:
                grid["engine"] = eng
            normalized.append(grid)
        return normalized

    all_previews = (result or {}).get("all_previews") or []
    if len(all_previews) > 1:
        for idx, entry in enumerate(all_previews, 1):
            cols = list(entry.get("columns") or [])
            rows = list(entry.get("rows") or [])
            is_last = idx == len(all_previews)
            if is_last and result and result.get("columns") == cols and len(result.get("rows") or []) >= len(rows):
                rows = list(result.get("rows") or [])
            truncated = bool(entry.get("truncated")) or (is_last and bool((result or {}).get("truncated")))
            grid = {
                "name": entry.get("name") or f"Result {idx}",
                "sql": entry.get("sql") or (statements[idx - 1] if idx - 1 < len(statements) else ""),
                "columns": cols,
                "rows": rows,
                "truncated": truncated,
                "row_count": len(rows),
                "execution_status": "truncated_preview" if truncated else ("zero_row_success" if cols and not rows else "ok"),
            }
            eng = entry.get("engine") or (result or {}).get("engine")
            if eng:
                grid["engine"] = eng
            normalized.append(grid)
        return normalized

    if result and result.get("columns"):
        cols = list(result.get("columns") or [])
        rows = list(result.get("rows") or [])
        truncated = bool(result.get("truncated"))
        grid = {
            "name": "Result 1",
            "sql": statements[0] if statements else "",
            "columns": cols,
            "rows": rows,
            "truncated": truncated,
            "row_count": len(rows),
            "execution_status": "truncated_preview" if truncated else ("zero_row_success" if not rows else "ok"),
        }
        eng = (result or {}).get("engine")
        if eng:
            grid["engine"] = eng
        normalized.append(grid)
    return normalized


def _extract_evidence_refs(state: dict) -> list[dict]:
    if state.get("evidence_refs"):
        return list(state["evidence_refs"])
    refs: list[dict] = []
    for entry in (state.get("evidence_ledger") or [])[:12]:
        if isinstance(entry, dict):
            refs.append({
                "source": entry.get("source"),
                "target": entry.get("target"),
                "finding": entry.get("finding"),
            })
    for obs in (state.get("column_observations") or [])[:8]:
        if isinstance(obs, dict):
            refs.append({
                "source": "column_inspection",
                "target": f"{obs.get('table', '')}.{obs.get('column', '')}".strip("."),
                "status": obs.get("status"),
            })
    return refs


def _project_timeline(events):
    from agent.decision_trace import project_event_summary
    return project_event_summary(events)


def build_run_record(session: "Workspace", state: dict, *, turn_elapsed_ms: float | None = None) -> dict:
    status = state.get("status") or "done"
    success = status == "done"
    statements = list(
        state.get("step_sql") or []
        if success
        else (state.get("current_sql") or state.get("rejected_sql") or state.get("step_sql") or [])
    )
    result = state.get("results")
    result_sets = _normalize_result_sets(state, result, statements)
    truncated = bool((result or {}).get("truncated")) or any(rs.get("truncated") for rs in result_sets)

    execution_status = state.get("execution_status")
    if not execution_status:
        if status == "cancelled":
            execution_status = "cancelled"
        elif status == "failed":
            execution_status = "cannot_answer" if state.get("cannot_do_reason") else "execution_failed"
        elif truncated:
            execution_status = "truncated_preview"
        elif result_sets and all(rs.get("columns") and not rs.get("rows") for rs in result_sets):
            execution_status = "zero_row_success"
        elif result and result.get("columns") and not result.get("rows"):
            execution_status = "zero_row_success"
        else:
            execution_status = "done"

    telemetry = state.get("telemetry") or {}
    timings = dict(session.timings)
    for k, v in (telemetry.get("timings_ms") or telemetry.get("timings") or {}).items():
        timings[k] = v
    if "total_active_ms" not in timings and turn_elapsed_ms is not None:
        timings["total_active_ms"] = round(turn_elapsed_ms, 2)

    counters = dict(session.counters)
    for k, v in (telemetry.get("counters") or {}).items():
        counters[k] = v
    if "model_calls" not in counters and "actual_model_requests" not in counters:
        counters["model_calls"] = state.get("model_calls", 0)
    elif "model_calls" not in counters:
        counters["model_calls"] = counters.get("actual_model_requests", state.get("model_calls", 0))

    stop_reason = (
        state.get("stop_reason")
        or telemetry.get("stop_reason")
        or session.stop_reason
        or (
            "cancelled" if status == "cancelled"
            else "insufficient_evidence" if state.get("cannot_do_reason")
            else "execution_error" if status == "failed"
            else "completed"
        )
    )

    error_text = state.get("last_error") or state.get("cannot_do_reason")
    failure_outcome = None
    if not success:
        failure_outcome = state.get("failure_outcome") or classify_failure(
            error_text,
            stage=str(state.get("active_stage") or telemetry.get("last_stage") or "pipeline"),
            stop_reason=stop_reason,
            cannot_do_reason=state.get("cannot_do_reason"),
            last_sql=statements,
        )
    federated = list(state.get("federated_dbs") or [])
    subrequests = list(state.get("subrequest_results") or [])
    definitions = ([definition for part in subrequests for definition in part.get("business_definitions", [])]
                   if subrequests else applied_definitions(state, status))
    completed_source = next((part.get("database") for part in reversed(subrequests)
                             if part.get("actual_engine_sql") and part.get("database")), None)
    target = completed_source or state.get("target_db")
    resolved_source = target or (", ".join(federated) if federated else state.get("active_db"))
    request = state.get("original_request") or state.get("user_request") or ""
    actual_engine_sql = list(
        state.get("actual_engine_sql")
        or (result or {}).get("actual_engine_sql")
        or (statements if success else [])
    )

    return {
        "run_id": state.get("run_id") or uuid4().hex,
        "turn_index": session.turn_counter,
        "timestamp": time(),
        "original_request": request,
        "resolved_source": resolved_source,
        "db_fingerprint": state.get('db_fingerprint') if success and not (federated or subrequests) else None,
        "spec": state.get('spec') if success and not (federated or subrequests) else None,
        "failed_spec": state.get("spec") if not success and state.get("intent") == "data_question" else None,
        "backend": state.get("backend") or session.backend,
        "resolved_filters": list(state.get("resolved_filters") or []),
        "referenced_run_ids": list(state.get("referenced_run_ids") or []),
        "validated_sql": statements if success else [],
        "actual_engine_sql": actual_engine_sql,
        "result_sets": result_sets,
        "result": result,
        "truncated": truncated,
        "execution_status": execution_status,
        "evidence_refs": _extract_evidence_refs(state),
        "stop_reason": stop_reason,
        "subrequests": subrequests,
        "business_definitions": definitions,
        "error": state.get("last_error") or state.get("cannot_do_reason"),
        "risk": state.get("risk"),
        "changed_tables": dict(state.get("changed_tables") or {}),
        "federated_dbs": federated,
        "auto_discovered": bool(state.get("auto_discovered")),
        "guardian_report": state.get("guardian_report"),
        "failure_outcome": failure_outcome,
        "timings": timings,
        "counters": counters,
        "model_attempts": list(telemetry.get("model_attempts") or []),
        "trace_turn_id": state.get("trace_turn_id"),
        "trace_segment": int(state.get("trace_segment") or 0),
        "decision_timeline": _project_timeline(state.get("read_events")),
        # Backward-compat fields
        "database": target,
        "request": request,
        "sql": statements,
        "status": status,
    }


def discuss_pending_confirm(session: "Workspace", text: str) -> str:
    pending = session.pending or {}
    db = pending.get("database") or session.active_db or "the target database"
    rev = (pending.get("revision") or 0) + 1
    statements = list(pending.get("statements") or [])
    actions = list(pending.get("actions") or [])
    effects = list(pending.get("effects") or [])
    warnings = list(pending.get("warnings") or [])
    guardian = pending.get("guardian_report") or {}
    clean = text.strip()

    if _CASUAL_ACK_RE.fullmatch(clean):
        reply = (
            f"No changes have been applied to `{db}` yet (pending plan revision {rev}). "
            "Chat messages do not approve writes — click **Approve** on the review card to execute, "
            "**Revise plan** to change it, or **Cancel** to discard."
        )
    else:
        lower = clean.lower()
        parts: list[str] = []
        wants_sql = any(tok in lower for tok in ("sql", "statement", "query", "command", "code"))
        wants_impact = any(
            tok in lower
            for tok in ("row", "rows", "affect", "impact", "effect", "delete", "update", "insert", "drop", "alter", "change", "many", "count", "table")
        )
        wants_safety = any(tok in lower for tok in ("warn", "safe", "backup", "guardian", "risk", "rollback"))

        if wants_impact or not (wants_sql or wants_safety):
            summary_items = actions + effects
            if summary_items:
                parts.append(f"Pending impact on `{db}` (revision {rev}): " + "; ".join(summary_items) + ".")
            else:
                parts.append(f"Pending plan on `{db}` (revision {rev}) has {len(statements)} statement(s) queued.")
            vol = guardian.get("volume_guardian") or {}
            if vol.get("detail"):
                parts.append(f"Volume Guardian: {vol['detail']}.")

        if wants_sql and statements:
            stmt_preview = "\n".join(f"- `{s}`" for s in statements[:8])
            parts.append(f"Pending SQL for `{db}`:\n{stmt_preview}")

        if (wants_safety or warnings) and (warnings or pending.get("warning")):
            w_items = warnings + ([pending["warning"]] if pending.get("warning") else [])
            parts.append("Safety & warnings: " + " ".join(w_items))

        parts.append("This review is still pending — click **Approve** to apply, **Revise plan** to modify it, or **Cancel**.")
        reply = "\n\n".join(parts)

    session.add_message("user", clean)
    session.add_message("assistant", reply, status="pending", pending_review=True)
    return reply


STAGES = {
    "intent_check": "Understanding the request",
    "inspect_env": "Reading schemas & discovering tables",
    "dual_interpret": "Interpreting the question",
    "reconcile_node": "Reconciling interpretation",
    "planner": "Planning the steps",
    "clarify": "Checking the clarification",
    "confirm": "Checking the plan decision",
    "prepare_sandbox": "Preparing safe execution",
    "generate_sql": "Drafting SQL",
    "static_check": "AST & Dialect Guardian check",
    "review_read": "Reviewing SQL semantics",
    "sandbox_run": "Running SQL or previewing changes",
    "review_result": "Verifying query results",
    "risk_gate": "Volume & Isolation Guardians check",
    "execute_real": "Executing verified plan",
    "respond": "Preparing the result",
    "advance_subrequest": "Advancing next subrequest",
}


@dataclass
class Workspace:
    session_id: str = field(default_factory=lambda: uuid4().hex)
    thread_id: str = field(default_factory=lambda: uuid4().hex)
    retired_thread: str | None = None
    owner_id: str | None = None
    allowed_dbs: set[str] | None = None
    title: str = "New investigation"
    backend: str = "sqlite"
    active_db: str | None = None
    selected_context: dict[str, list[str]] = field(default_factory=dict)
    messages: list = field(default_factory=list)
    graph_messages: list = field(default_factory=list)
    pending: dict | None = None
    inbox: dict | None = None
    needs_recovery: bool = False
    worker_lock: sqlite3.Connection | None = field(default=None, repr=False)
    worker: Future | None = field(default=None, repr=False)
    pins: int = 0
    pending_since: float | None = field(default=None, repr=False)
    last_turn_id: str | None = None
    last_run: dict | None = None
    last_failed_run: dict | None = None
    run_history: list[dict] = field(default_factory=list)
    confirmed_definitions: list[dict] = field(default_factory=list)
    activity: list[str] = field(default_factory=list)
    active_stage: str | None = None
    timings: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)
    stop_reason: str | None = None
    cancel_event: Event | None = field(default=None, repr=False)
    turn_started_mono: float | None = field(default=None, repr=False)
    turn_counter: int = 0
    catalog_revision: int = 0
    store_revision: int = 0
    reload_required: bool = False
    busy: bool = False
    touched: float = field(default_factory=monotonic)
    updated_at: float = field(default_factory=time)
    lock: Lock = field(default_factory=Lock)

    def view(self, *, include_history: bool = True):
        tunnel = pg_tunnel.get_tunnel(self.owner_id, self.session_id)
        data = {
            "id": self.session_id,
            "title": self.title,
            "backend": self.backend,
            "active_db": self.active_db,
            "pg_tunnel": tunnel.public_meta() if tunnel is not None else None,
            "selected_context": {k: list(v) for k, v in self.selected_context.items()},
            "messages": self.messages[:],
            "pending": self.pending,
            "last_run": self.last_run,
            "activity": self.activity[:],
            "active_stage": self.active_stage,
            "timings": dict(self.timings),
            "counters": dict(self.counters),
            "stop_reason": self.stop_reason,
            "busy": self.busy,
            "catalog_revision": self.catalog_revision,
            "revision": self.store_revision,
        }
        if include_history:
            data["last_failed_run"] = self.last_failed_run
            data["run_history"] = [dict(r) for r in self.run_history]
        return data

    def summary(self):
        return {
            "id": self.session_id,
            "title": self.title,
            "backend": self.backend,
            "active_db": self.active_db,
            "has_pg_tunnel": pg_tunnel.get_tunnel(self.owner_id, self.session_id) is not None,
            "selected_context": {k: list(v) for k, v in self.selected_context.items()},
            "message_count": len(self.messages),
            "revision": self.store_revision,
            "has_result": bool(self.last_run),
            "busy": self.busy,
            "updated_at": self.updated_at,
        }

    def add_message(self, role, text, **extra):
        self.messages.append({"role": role, "text": text, **extra})
        del self.messages[:-40]
        self.updated_at = time()
        if role == "user" and self.title == "New investigation" and text.strip():
            clean = " ".join(text.strip().split())
            self.title = clean[:46] + ("…" if len(clean) > 46 else "")

    def stamp_delivery(self, clock):
        """Update the public clock and return the corresponding numeric fields of the stored projection."""
        elapsed = finalize_telemetry(clock)['timings_ms']['total_active_ms']
        self.timings['total_active_ms'] = elapsed
        fields = {'$.timings.total_active_ms': elapsed}
        if self.pending is not None:
            remaining = max(0.0, clock['deadline_sec'] - elapsed / 1000)
            # Match the reported clock's 0.01 ms precision across JSON/SQLite round trips.
            self.pending['budget_left_sec'] = round(min(self.pending.get('budget_left_sec', remaining), remaining), 5)
            fields['$.pending.budget_left_sec'] = self.pending['budget_left_sec']
        elif self.run_history:
            # finish() shares the timing dict with the message and every copy of this run.
            run = self.run_history[-1]
            fields['$.run_history[#-1].timings.total_active_ms'] = elapsed
            if self.messages and self.messages[-1].get('run_id') == run['run_id']:
                fields['$.messages[#-1].timings.total_active_ms'] = elapsed
            for key in ('last_run', 'last_failed_run'):
                if getattr(self, key) is run:
                    fields[f'$.{key}.timings.total_active_ms'] = elapsed
        return fields


class Workspaces:
    def __init__(self, llm=None, *, store_path: Path | None = None, checkpoint_path: Path | None = None):
        self.llm = llm
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="quarry")
        self.sessions: dict[str, Workspace] = {}
        self.lock = Lock()
        self.store: SessionStore | None = None
        self._checkpoint_conn: sqlite3.Connection | None = None
        self.max_hot_sessions = min(96, max(1, int(config.get_setting('QUARRY_MAX_HOT_SESSIONS', '64'))))
        if store_path is not None:
            self.store = SessionStore(store_path)
        elif config.get_setting("QUARRY_PERSIST_SESSIONS", "1") == "1":
            mode = config.get_setting('QUARRY_AUTH_MODE', 'local').lower()
            name = '.sessions.sqlite' if mode == 'local' else f'.sessions.{mode}.sqlite'
            self.store = SessionStore(config.WORKSPACE_DIR / name)
        checkpointer = self._build_checkpointer(checkpoint_path)
        self.graph = build_graph(checkpointer, llm)

    def _build_checkpointer(self, checkpoint_path: Path | None = None):
        use_durable = (
            config.get_setting("QUARRY_DURABLE_CHECKPOINTS", "1") != "0"
            and (checkpoint_path is not None or self.store is not None)
        )
        if not use_durable:
            return InMemorySaver()
        cp_path = Path(checkpoint_path) if checkpoint_path is not None else (
            self.store.db_path.with_name(f"{self.store.db_path.stem}.checkpoints.sqlite")
        )
        cp_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(cp_path), check_same_thread=False, timeout=10.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        saver = SqliteSaver(conn)
        saver.setup()
        self._checkpoint_conn = conn
        return saver

    def _persist(self, session: Workspace, *, claim=None, delivery_clock=None, decision_trace=None) -> str | None:
        trace_status = None
        if self.store is None:
            if delivery_clock is not None:
                session.stamp_delivery(delivery_clock)
            session.store_revision += 1
        else:
            try:
                trace_status = self.store.save(
                    session,
                    claim=claim,
                    stamp_delivery=(lambda: session.stamp_delivery(delivery_clock))
                    if delivery_clock is not None else None,
                    decision_trace=decision_trace,
                )
            except Exception:
                session.reload_required = True
                raise
        if session.retired_thread:
            discard_thread(self.graph, thread_config(session.retired_thread))
            session.retired_thread = None
        return trace_status

    def _evict_hot_lru_locked(self, target_limit: int) -> None:
        """Only evict a pending review when both the projection and checkpoint are durable."""
        if len(self.sessions) < target_limit:
            return
        candidates = sorted(
            (s for s in self.sessions.values() if not s.busy and not s.pins
             and (not s.pending or (self.store is not None and self._checkpoint_conn is not None))),
            key=lambda s: (s.updated_at, s.touched),
        )
        for cand in candidates:
            if len(self.sessions) < target_limit:
                break
            if cand.lock.acquire(blocking=False):
                try:
                    if not cand.busy and not cand.pins:
                        if self.store is None:
                            discard_thread(self.graph, thread_config(cand.thread_id))
                        self.sessions.pop(cand.session_id, None)
                finally:
                    cand.lock.release()

    def restore_workspace(self, data: dict, *, persist: bool = True) -> Workspace:
        """Restore a serialized workspace with normalized owner_id and fresh monotonic touch clock."""
        session = self._from_record(data)
        if persist:
            self._persist(session)
            if self.store is not None:
                try:
                    self.store.clear_decision_traces(session.session_id, session.owner_id)
                except Exception:
                    logging.getLogger(__name__).warning("Could not clear decision traces for %s", session.session_id)
        if self.store is not None:
            try:
                self.store.clear_decision_traces(session.session_id, session.owner_id)
            except Exception:
                logging.getLogger(__name__).warning("Could not clear decision traces on reset for %s", session.session_id)
        with self.lock:
            self.sessions[session.session_id] = session
        return session

    @staticmethod
    def _from_record(data: dict) -> Workspace:
        sid = str(data.get("session_id") or data.get("id") or uuid4().hex).strip()
        allowed = data.get("allowed_dbs")
        return Workspace(
            session_id=sid,
            thread_id=str(data.get("thread_id") or uuid4().hex).strip(),
            owner_id=normalize_owner_id(data.get("owner_id")),
            allowed_dbs=set(allowed) if allowed is not None else None,
            title=str(data.get("title") or "New investigation"),
            backend=str(data.get("backend") or "sqlite"),
            active_db=data.get("active_db"),
            selected_context={k: list(v) for k, v in (data.get("selected_context") or {}).items()},
            messages=list(data.get("messages") or [])[-40:],
            graph_messages=list(data.get("graph_messages") or [])[-16:],
            pending=data.get("pending"),
            inbox=data.get('inbox'),
            needs_recovery=bool(data.get('in_flight') or data.get('pending')),
            last_turn_id=data.get("last_turn_id"),
            last_run=data.get("last_run"),
            last_failed_run=data.get("last_failed_run"),
            run_history=list(data.get("run_history") or [])[-20:],
            confirmed_definitions=list(data.get("confirmed_definitions") or []),
            timings=dict(data.get("timings") or {}),
            counters=dict(data.get("counters") or {}),
            stop_reason=data.get("stop_reason"),
            turn_counter=int(data.get("turn_counter") or 0),
            catalog_revision=int(data.get("catalog_revision") or 0),
            store_revision=int(data.get('store_revision') or 0),
            busy=bool(data.get('in_flight')),
            touched=monotonic(),
            updated_at=float(data.get("updated_at") or time()),
        )

    def create(self, *, title: str | None = None, backend: str = "sqlite", active_db: str | None = None,
               owner_id: str | None = None, allowed_dbs: set[str] | None = None, selected_context=None):
        with self.lock:
            self._evict_hot_lru_locked(self.max_hot_sessions)
            if len(self.sessions) >= self.max_hot_sessions:
                return None
            session = Workspace(
                owner_id=normalize_owner_id(owner_id),
                allowed_dbs=set(allowed_dbs) if allowed_dbs is not None else None,
                title=title or "New investigation",
                backend=backend,
                active_db=active_db,
                selected_context={k: list(v) for k, v in (selected_context or {}).items()},
            )
            self._persist(session)
            self.sessions[session.session_id] = session
            return session

    def list_summaries(self, owner_id: str | None = None, *, strict: bool = False):
        norm_owner = normalize_owner_id(owner_id)
        with self.lock:
            for key in list(self.sessions):
                self._refresh_locked(key)
            merged: dict[str, Workspace] = dict(self.sessions)
            if self.store is not None:
                for row in self.store.load_all():
                    sid = row.get("session_id")
                    if sid and sid not in merged:
                        merged[sid] = self._from_record(row)
            if strict:
                items = [s for s in merged.values() if norm_owner is not None and normalize_owner_id(s.owner_id) == norm_owner]
            else:
                items = [
                    s for s in merged.values()
                    if norm_owner is None or normalize_owner_id(s.owner_id) in (None, norm_owner)
                ]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return [s.summary() for s in items]

    def _refresh_locked(self, key):
        session = self.sessions.get(key)
        if session is None and self.store is not None and key:
            rows = self.store.load_all(key)
            if not rows:
                return None
            self._evict_hot_lru_locked(self.max_hot_sessions)
            if len(self.sessions) >= self.max_hot_sessions:
                raise SessionConflict('All resident sessions are active. Retry when a turn finishes.')
            session = self.sessions[key] = self._from_record(rows[0])
            return session
        if session and session.reload_required and self.store:
            rows = self.store.load_all(key)
            if not rows:
                del self.sessions[key]
                return None
            session = self.sessions[key] = self._from_record(rows[0])
        return session

    def find(self, key, owner_id: str | None = None, *, strict: bool = False, pin: bool = False):
        clean_key = key.strip() if isinstance(key, str) else key
        norm_owner = normalize_owner_id(owner_id)
        with self.lock:
            session = self._refresh_locked(clean_key)
            if session is not None:
                sess_owner = normalize_owner_id(session.owner_id)
                if strict and sess_owner != norm_owner:
                    raise PermissionError("Not authorized to access this workspace session.")
                if norm_owner is not None and sess_owner is not None and sess_owner != norm_owner:
                    raise PermissionError("Not authorized to access this workspace session.")
                session.touched = monotonic()
                if session.needs_recovery:
                    with session.lock:
                        self._recover(session)
                if pin:
                    session.pins += 1
            return session

    def _recover(self, session):
        if not self._take_worker_lock(session):
            # A different server is still dispatching. Refresh its projection on the next poll.
            session.busy = session.reload_required = True
            return
        try:
            self._recover_checkpoint(session)
        finally:
            if not session.busy:
                self._release_worker_lock(session)

    def _take_worker_lock(self, session):
        if self.store is None:
            return True
        key = hashlib.sha256(session.session_id.encode()).hexdigest()
        directory = self.store.db_path.with_suffix('.locks')
        session.worker_lock = try_lock(directory / key)
        return session.worker_lock is not None

    @staticmethod
    def _release_worker_lock(session):
        if session.worker_lock is not None:
            session.worker_lock.close()
            session.worker_lock = None

    def _recover_checkpoint(self, session):
        options = thread_config(session.thread_id)
        snapshot = self.graph.get_state(options)
        card = pending_interrupt(snapshot)
        claim = session.inbox
        was_in_flight = session.busy
        session.busy = False
        session.needs_recovery = False
        if card and card.get('id') and (not claim or card['id'] != claim['card_id'] or
                                        card['checkpoint_interrupt_id'] != claim.get('checkpoint_interrupt_id')):
            if not was_in_flight and not claim and session.pending:
                delivered = dict(card)
                if 'budget_left_sec' in card:
                    delivered['budget_left_sec'] = session.pending.get('budget_left_sec')
                if delivered == session.pending:
                    return  # Publication charged the work following this exact checkpoint.
            session.pending = card
            session.inbox = None
        elif not snapshot.next and not card and snapshot.values.get('final_message'):
            self.finish(session, snapshot.values)
        elif snapshot.values and (snapshot.next or snapshot.tasks) and (claim or not card):
            # A durable claim precedes queueing; resume only the recorded event or its checkpointed continuation.
            if card:
                session.pending = card
                cmd = self._resume_with_clock(session, Command(resume=claim['event']), claimed_at=claim['claimed_at'])
            else:
                # The live graph restores active clocks from their wall deadline at the next node.
                cmd = None
                telemetry = snapshot.values.get('telemetry') or {}
                if telemetry.get('deadline_wall') is None:
                    # Older checkpoints carry only a process-local deadline. A claim can still identify its window.
                    left = float((session.pending or {}).get('budget_left_sec') or 0.0) if claim else 0.0
                    claimed_at = claim['claimed_at'] if claim else None
                    cmd = Command(update={'telemetry': resume_turn_clock(telemetry, budget_left_sec=left,
                                                                         claimed_at=claimed_at)})
            session.busy = True
            session.cancel_event = Event()
            try:
                self._persist(session)
                register_cancel_event(session.thread_id, session.cancel_event)
                session.worker = self.executor.submit(self.run, session, cmd)
            except Exception:
                session.busy = False
                session.reload_required = True
                raise
            return
        else:
            session.pending = session.inbox = None
            session.add_message('assistant', 'The review could not be recovered. Request a fresh preview before applying changes.')
        if card or snapshot.values.get('final_message'):
            if self._publish_response(session, snapshot):
                self.executor.submit(self._retire_completed_turn, session.session_id, options, session.run_history[-1])
        else:
            self._persist(session)

    def delete(self, key, owner_id: str | None = None, *, strict: bool = False):
        clean_key = key.strip() if isinstance(key, str) else key
        norm_owner = normalize_owner_id(owner_id)
        with self.lock:
            existing = self._refresh_locked(clean_key)
            if existing is None:
                return False
            sess_owner = normalize_owner_id(existing.owner_id)
            if strict and sess_owner != norm_owner:
                raise PermissionError("Not authorized to delete this workspace session.")
            if norm_owner is not None and sess_owner is not None and sess_owner != norm_owner:
                raise PermissionError("Not authorized to delete this workspace session.")
            with existing.lock:
                if existing.busy:
                    raise SessionConflict('Finish or cancel the current turn before deleting this session.')
                if self.store is not None:
                    try:
                        self.store.delete(clean_key, revision=existing.store_revision, owner_id=existing.owner_id)
                    except SessionConflict:
                        existing.reload_required = True
                        raise
                del self.sessions[clean_key]
                pg_tunnel.clear_tunnel(existing.owner_id, existing.session_id)
                discard_thread(self.graph, thread_config(existing.thread_id))
        return True

    def clear(self, session, *, persist=True, keep_tunnel=False):
        if session.cancel_event is not None:
            session.cancel_event.set()
        if not keep_tunnel:
            pg_tunnel.clear_tunnel(session.owner_id, session.session_id)
        unregister_cancel_event(session.thread_id)
        # Discard only after the replacement projection passes its revision check.
        session.retired_thread = session.thread_id
        session.thread_id = uuid4().hex
        session.title = "New investigation"
        session.messages.clear()
        session.graph_messages.clear()
        session.pending = session.last_run = session.last_failed_run = None
        session.pending_since = None
        session.inbox = None
        session.run_history.clear()
        session.confirmed_definitions.clear()
        session.last_turn_id = None
        session.activity.clear()
        session.active_stage = None
        session.timings = {}
        session.counters = {}
        session.stop_reason = None
        session.cancel_event = None
        session.turn_started_mono = None
        session.turn_counter = 0
        session.updated_at = time()
        if persist:
            self._persist(session)

    def cancel_turn(self, session_or_id: str | Workspace) -> Workspace | None:
        if isinstance(session_or_id, Workspace):
            session = session_or_id
        else:
            with self.lock:
                session = self.sessions.get(session_or_id)
        if session is None:
            return None
        if session.cancel_event is None:
            session.cancel_event = Event()
        session.cancel_event.set()
        if session.busy:
            session.stop_reason = "cancelled"
        return session

    def _resume_with_clock(self, session, graph_input, *, claimed_at=None):
        """Credit human wait time back to the shared turn deadline before resuming an interrupt (restart-safe)."""
        if not isinstance(graph_input, Command) or session.pending is None:
            return graph_input
        snapshot = self.graph.get_state(thread_config(session.thread_id))
        telemetry = dict((snapshot.values or {}).get("telemetry") or {})
        if not telemetry:
            prev_vals = snapshot.values or {}
            update = dict(graph_input.update or {})
            if prev_vals.get("trace_turn_id"):
                update["trace_turn_id"] = prev_vals["trace_turn_id"]
            update["trace_segment"] = int(prev_vals.get("trace_segment") or 0) + 1
            return Command(
                graph=graph_input.graph,
                resume=graph_input.resume,
                update=update,
                goto=graph_input.goto,
            )
        if 'budget_left_sec' in session.pending or session.pending_since is None:
            left = float(session.pending.get('budget_left_sec') or 0)
            # The checkpoint's interrupt precedes delivery. A durable claim carries the
            # actual remaining time even if the worker restarts after acceptance.
            if session.inbox and 'budget_left_sec' in session.inbox:
                left = min(left, session.inbox['budget_left_sec'])
            elif elapsed := session.timings.get('total_active_ms'):
                left = min(left, float(telemetry['deadline_sec']) - elapsed / 1000)
            telemetry = resume_turn_clock(telemetry, budget_left_sec=left, claimed_at=claimed_at)
        else:
            paused_sec = max(0.0, monotonic() - session.pending_since)
            if paused_sec < 0.05:
                return graph_input
            if telemetry.get("deadline_mono") is not None:
                telemetry["deadline_mono"] = float(telemetry["deadline_mono"]) + paused_sec
            telemetry["paused_total_sec"] = float(telemetry.get("paused_total_sec") or 0.0) + paused_sec
            telemetry["paused_at_mono"] = None
        update = dict(graph_input.update or {})
        update["telemetry"] = telemetry
        prev_vals = snapshot.values or {}
        if prev_vals.get("trace_turn_id"):
            update["trace_turn_id"] = prev_vals["trace_turn_id"]
        update["trace_segment"] = int(prev_vals.get("trace_segment") or 0) + 1
        return Command(
            graph=graph_input.graph,
            resume=graph_input.resume,
            update=update,
            goto=graph_input.goto,
        )

    def submit(self, session, graph_input, display, *, request_id=None, request_hash=None):
        claim = None
        if isinstance(graph_input, Command):
            accepted_at = time()
            card = pending_interrupt(self.graph.get_state(thread_config(session.thread_id)))
            if not card or not session.pending or card['id'] != session.pending.get('id'):
                raise SessionConflict('The review checkpoint changed. Request a fresh preview.')
            event = graph_input.resume
            approved = isinstance(event, dict) and event.get('approved') is True
            claim = {'event': event, 'card_id': card['id'], 'checkpoint_interrupt_id': card['checkpoint_interrupt_id'],
                     'claimed_at': accepted_at, 'revision': card.get('revision'), 'request_id': request_id or uuid4().hex,
                     'request_hash': request_hash, 'approval_nonce': card['id'] if approved else None}
        graph_input = self._resume_with_clock(session, graph_input, claimed_at=claim['claimed_at'] if claim else None)
        if claim and (clock := (graph_input.update or {}).get('telemetry')) and clock.get('deadline_wall') is not None:
            claim['budget_left_sec'] = clock['deadline_wall'] - claim['claimed_at']
        if not self._take_worker_lock(session):
            session.reload_required = True
            raise SessionConflict('This workspace already has an active worker.')
        session.inbox = claim
        cancel_event = Event()
        session.cancel_event = cancel_event
        session.busy = True
        session.activity = []
        session.active_stage = "Request queued"
        session.timings = {}
        session.counters = {}
        session.stop_reason = None
        session.turn_started_mono = monotonic()
        if session.pending and session.pending["type"] == "clarify":
            session.add_message("assistant", "\n".join(session.pending["questions"]))
        session.add_message("user", display)
        session.last_turn_id = request_id
        if isinstance(graph_input, dict):
            graph_input = {
                **graph_input,
                "run_history": [dict(r) for r in session.run_history[-20:]],
                "cancel_token": session.thread_id,
            }
        try:
            self._persist(session, claim=claim)
            register_cancel_event(session.thread_id, cancel_event)
            session.worker = self.executor.submit(self.run, session, graph_input)
        except Exception:
            session.busy = False
            session.reload_required = True
            self._release_worker_lock(session)
            raise

    def run(self, session, graph_input):
        options = thread_config(session.thread_id)
        turn_started = session.turn_started_mono or monotonic()
        snapshot = None
        completed = None
        try:
            provider = None
            shown_attempts = 0
            starts = {}
            tunnel = pg_tunnel.get_tunnel(session.owner_id, session.session_id)
            with pg_tunnel.use_tunnel(tunnel):
                stream = self.graph.stream(graph_input, options, stream_mode='tasks', durability='sync')
                try:
                    for task in stream:
                        if session.cancel_event is not None and session.cancel_event.is_set():
                            with session.lock:
                                session.stop_reason = "cancelled"
                            if "input" in task and task.get("name") != "respond":
                                break
                        stage = STAGES.get(task["name"])
                        if stage is None:
                            continue
                        now = monotonic()
                        with session.lock:
                            if "input" in task:
                                starts[task["id"]] = now
                                session.active_stage = stage
                                continue
                            result_dict = task.get("result") or {}
                            if isinstance(result_dict, dict):
                                route = result_dict.get("model_route")
                                if route and route != provider:
                                    provider = route
                                    session.activity.append(f"Model provider · {route}")
                                if "model_calls" in result_dict:
                                    session.counters["model_calls"] = result_dict["model_calls"]
                                telemetry = result_dict.get("telemetry")
                                if isinstance(telemetry, dict):
                                    session.timings.update(telemetry.get("timings_ms") or telemetry.get("timings") or {})
                                    session.counters.update(telemetry.get("counters") or {})
                                    attempts = telemetry.get("model_attempts") or []
                                    for attempt in attempts[shown_attempts:]:
                                        if attempt["reasoning_effort"]:
                                            session.activity.append(
                                                f"Reasoning · {attempt['model']} ({attempt['provider']}, "
                                                f"{attempt['reasoning_effort']}) · {attempt['outcome']}"
                                            )
                                    shown_attempts = len(attempts)
                                    if telemetry.get("stop_reason"):
                                        session.stop_reason = telemetry["stop_reason"]
                                if result_dict.get("stop_reason"):
                                    session.stop_reason = result_dict["stop_reason"]
                            started = starts.pop(task["id"], None)
                            if started is not None:
                                elapsed_s = now - started
                                session.timings[task["name"]] = round(
                                    session.timings.get(task["name"], 0.0) + elapsed_s * 1000, 2
                                )
                                session.activity.append(f"{stage} ({elapsed_s:.2f}s)")
                            else:
                                session.activity.append(stage)
                            session.timings["total_active_ms"] = round((now - turn_started) * 1000, 2)
                finally:
                    if hasattr(stream, "close"):
                        stream.close()

            turn_elapsed_ms = (monotonic() - turn_started) * 1000
            snapshot = self.graph.get_state(options)
            with session.lock:
                cancelled = session.cancel_event is not None and session.cancel_event.is_set()
                if pending := pending_interrupt(snapshot):
                    if cancelled:
                        cancelled_state = {
                            **snapshot.values,
                            "status": "cancelled",
                            "execution_status": "cancelled",
                            "stop_reason": "cancelled",
                            "final_message": "Turn cancelled. The live database was not changed.",
                        }
                        self.finish(session, cancelled_state, turn_elapsed_ms=turn_elapsed_ms)
                    else:
                        session.pending = pending
                        session.pending_since = monotonic()
                else:
                    vals = dict(snapshot.values)
                    if cancelled and vals.get("status") not in ("done", "cancelled"):
                        vals.update(status="cancelled", execution_status="cancelled", stop_reason="cancelled",
                                    final_message="Turn cancelled.")
                    self.finish(session, vals, turn_elapsed_ms=turn_elapsed_ms)
        except Exception as exc:
            logging.getLogger(__name__).exception("Unexpected agent workflow error")
            turn_elapsed_ms = (monotonic() - turn_started) * 1000
            snapshot = self.graph.get_state(options)
            with session.lock:
                if snapshot.values.get("status") == "done" and snapshot.values.get("results") is not None:
                    self.finish(session, snapshot.values, turn_elapsed_ms=turn_elapsed_ms)
                else:
                    cancelled = session.cancel_event is not None and session.cancel_event.is_set()
                    detail = str(exc).strip() or type(exc).__name__
                    err_msg = (
                        "Turn cancelled. No changes were made to your live database."
                        if cancelled
                        else (
                            f"I ran into an unexpected error ({type(exc).__name__}: {detail[:240]}). "
                             "Check the database and the last verified result before retrying."
                        )
                    )
                    user_msg = next((m["text"] for m in reversed(session.messages) if m.get("role") == "user"), "")
                    session.graph_messages = (
                        session.graph_messages
                        + [{"role": "user", "content": user_msg}, {"role": "assistant", "content": err_msg}]
                    )[-16:]
                    failed_state = {
                        **dict(snapshot.values or {}),
                        "user_request": user_msg,
                        "status": "cancelled" if cancelled else "failed",
                        "execution_status": "cancelled" if cancelled else "execution_failed",
                        "stop_reason": "cancelled" if cancelled else "execution_error",
                        "final_message": err_msg,
                    }
                    session.turn_counter += 1
                    failed_record = build_run_record(session, failed_state, turn_elapsed_ms=turn_elapsed_ms)
                    session.last_failed_run = failed_record
                    session.run_history.append(failed_record)
                    del session.run_history[:-20]
                    session.timings = failed_record["timings"]
                    session.counters = dict(failed_record["counters"])
                    session.stop_reason = failed_record["stop_reason"]
                    session.add_message(
                        "assistant",
                        err_msg,
                        status=failed_state["status"],
                        execution_status=failed_state["execution_status"],
                        stop_reason=failed_record["stop_reason"],
                        sql=failed_record["sql"],
                        failure_outcome=failed_record["failure_outcome"],
                        run_id=failed_record["run_id"],
                        timings=session.timings,
                    )
                session.pending = None
        finally:
            unregister_cancel_event(session.thread_id)
            with session.lock:
                session.busy = False
                session.inbox = None
                session.active_stage = None
                session.updated_at = time()
                try:
                    if self._publish_response(session, snapshot):
                        completed = session.run_history[-1] if session.run_history else {}
                except SessionConflict:
                    logging.getLogger(__name__).warning('Session %s changed during the turn; reload required. No replay.',
                                                        session.session_id)
                finally:
                    session.turn_started_mono = None
                    self._release_worker_lock(session)
            if completed is not None:
                self._retire_completed_turn(session.session_id, options, completed)

    def _build_pending_trace(self, session, values: dict, *, pending: bool) -> dict | None:
        """Build an optional decision trace segment without consuming private objects before commit."""
        if self.store is None or not isinstance(values, dict):
            return None
        try:
            from agent.decision_trace import build_trace_segment, trace_mode

            mode = trace_mode()
            if mode == "off":
                return None
            last_rec = session.run_history[-1] if session.run_history else {}
            cancelled = str(last_rec.get("status") or values.get("status") or "") == "cancelled"
            timings = last_rec.get("timings") or session.timings or {}
            pending_kind = (session.pending or {}).get("type") if pending and isinstance(session.pending, dict) else None
            wall_ms = (monotonic() - session.turn_started_mono) * 1000 if session.turn_started_mono is not None else timings.get("total_active_ms")
            return build_trace_segment(
                values,
                mode=mode,
                pending=pending,
                pending_kind=pending_kind,
                cancelled=cancelled,
                active_ms=timings.get("total_active_ms"),
                wall_ms=wall_ms,
                consume_sink=False,
            )
        except Exception:
            logging.getLogger(__name__).warning("Decision trace build skipped for %s", session.session_id)
            return None

    def _publish_response(self, session, snapshot):
        values = snapshot.values if snapshot is not None else {}
        clock = ensure_telemetry(values) if values.get('telemetry') else None
        trace = self._build_pending_trace(session, values, pending=bool(session.pending))
        if not session.pending:
            # Only retire a completed checkpoint after the replacement projection commits.
            # A prompt follow-up can now start on its own thread while cleanup runs.
            session.thread_id = uuid4().hex
        self._persist(session, delivery_clock=clock, decision_trace=trace)
        if trace is not None:
            from agent.decision_trace import pop_private_objects
            # Only discard segment-local private objects after persistence has committed.
            pop_private_objects(trace.get("turn_id"))
        return not session.pending

    @staticmethod
    def finish(session, state, *, turn_elapsed_ms: float | None = None):
        session.pending = session.pending_since = session.inbox = None
        status = state.get("status", "done")
        success = status == "done"
        session.turn_counter += 1
        run_record = build_run_record(session, state, turn_elapsed_ms=turn_elapsed_ms)
        session.run_history.append(run_record)
        del session.run_history[:-20]
        session.timings = run_record["timings"]
        session.counters = dict(run_record["counters"])
        session.stop_reason = run_record["stop_reason"]
        if "confirmed_definitions" in state:
            session.confirmed_definitions = state["confirmed_definitions"]

        statements = run_record["sql"]
        session.graph_messages = state.get("messages", [])
        if "active_db" in state:
            session.active_db = state["active_db"]
        session.add_message(
            "assistant",
            state.get("final_message") or "Finished the request.",
            status=status,
            execution_status=run_record["execution_status"],
            stop_reason=run_record["stop_reason"],
            run_id=run_record["run_id"],
            sql=statements,
            failure_outcome=run_record["failure_outcome"],
            warnings=state.get("warnings", []),
            guardian_report=state.get("guardian_report"),
            timings=run_record["timings"],
            counters=run_record["counters"],
        )
        if success:
            database_change = (
                bool((state.get("results") or {}).get("effects"))
                and any(step["kind"] in {"create_database", "drop_database"} for step in state.get("plan", []))
            )
            if database_change or run_record["changed_tables"]:
                session.catalog_revision += 1
            if statements or run_record["result"] is not None or run_record["result_sets"]:
                session.last_run = run_record
            elif state.get("db_action") == "create":
                session.last_run = None
        else:
            session.last_failed_run = run_record

    def _retire_completed_turn(self, session_id, options, run_record):
        discard_thread(self.graph, options)
        if run_record and config.get_setting("QUARRY_SAVE_RUN_JOURNALS", "0") == "1":
            try:
                runs_dir = config.WORKSPACE_DIR / ".runs"
                runs_dir.mkdir(parents=True, exist_ok=True)
                journal_file = runs_dir / f"{session_id}_{run_record['run_id']}.json"
                import json as _json
                journal_file.write_text(
                    _json.dumps(run_record, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
            except Exception:
                logging.getLogger(__name__).exception("Failed to write per-turn run journal")

    def close(self):
        for session in self.sessions.values():
            if session.cancel_event is not None:
                session.cancel_event.set()
        self.executor.shutdown(wait=True)
        for session in self.sessions.values():
            if self._checkpoint_conn is not None:
                continue
            snapshot = self.graph.get_state(thread_config(session.thread_id))
            if path := snapshot.values.get("sandbox_path"):
                drop_sandbox(Path(path))
        if self._checkpoint_conn is not None:
            try:
                self._checkpoint_conn.close()
            except sqlite3.Error:
                pass
            self._checkpoint_conn = None


def prepare_turn(session, decision, text, *, approval=None, selected_tables=None, selected_context=None, auto_discover=False):
    if not session.pending:
        kwargs = {
            "selected_tables": selected_tables,
            "selected_context": selected_context,
            "auto_discover": auto_discover,
        }
        sig = inspect.signature(new_turn_state)
        if "run_history" in sig.parameters:
            kwargs["run_history"] = [dict(r) for r in session.run_history[-20:]]
        state = new_turn_state(
            text,
            session.active_db,
            session.backend,
            **kwargs,
        )
        return {
            **state,
            'owner_id': session.owner_id,
            "messages": session.graph_messages,
            "allowed_databases": sorted(session.allowed_dbs) if session.allowed_dbs is not None else None,
            "run_history": [dict(r) for r in session.run_history[-20:]],
            "last_successful_run": session.last_run,
            "confirmed_definitions": list(session.confirmed_definitions),
        }, text
    if session.pending["type"] == "clarify":
        return Command(resume=decision or text), "Cancelled the request." if decision else text
    if decision == "approve":
        return Command(resume=approval), 'Approved the plan.'
    if decision is None:
        return Command(resume=text), text
    if decision == 'cancel' or (decision == 'reject' and not text):
        return Command(resume={"approved": False, "cancelled": True}), "Cancelled the request."
    return Command(resume={"approved": False, "feedback": text}), text or "Requested a revision."
