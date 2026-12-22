"""Turn budget, stage timing, counter telemetry, and cooperative cancellation registry."""

from __future__ import annotations

import hashlib
import inspect
import threading
from concurrent.futures import Future
from contextvars import copy_context
from threading import Lock
from time import monotonic, time
from uuid import uuid4

import config

_CANCEL_LOCK = Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_METADATA_SLOTS = threading.BoundedSemaphore(4)
_QUERY_SLOTS = threading.BoundedSemaphore(4)
_CLOCK_ID = uuid4().hex
# Blocking work must release the caller before the turn deadline so the graph can
# record the stop and prepare its response. This reserve is shared by every stage.
_FINALIZE_RESERVE_SEC = 0.25


def register_cancel_event(
    token: str | None = None,
    event: threading.Event | None = None,
) -> tuple[str, threading.Event]:
    """Register (or create) a cancellation Event keyed by a serializable token."""
    tok = token or uuid4().hex
    ev = event or threading.Event()
    with _CANCEL_LOCK:
        _CANCEL_EVENTS[tok] = ev
    return tok, ev


def get_cancel_event(state_or_token: dict | str | None) -> threading.Event | None:
    if state_or_token is None:
        return None
    if isinstance(state_or_token, str):
        with _CANCEL_LOCK:
            return _CANCEL_EVENTS.get(state_or_token)
    if isinstance(state_or_token, dict):
        direct = state_or_token.get("cancel_event")
        if isinstance(direct, threading.Event):
            return direct
        tok = state_or_token.get("cancel_token")
        if tok:
            with _CANCEL_LOCK:
                return _CANCEL_EVENTS.get(tok)
    return None


def cancel_turn(token: str | None) -> bool:
    if not token:
        return False
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.get(token)
    if ev is None:
        return False
    ev.set()
    return True


def unregister_cancel_event(token: str | None) -> None:
    if not token:
        return
    with _CANCEL_LOCK:
        _CANCEL_EVENTS.pop(token, None)


def is_cancelled(state: dict | None) -> bool:
    ev = get_cancel_event(state)
    return bool(ev is not None and ev.is_set())


def init_telemetry(deadline_sec: float | None = None) -> dict:
    sec = float(config.TURN_DEADLINE_SEC if deadline_sec is None else deadline_sec)
    now = monotonic()
    budget = max(0.0, sec)
    return {
        "deadline_sec": sec,
        "deadline_mono": now + budget,
        "deadline_wall": time() + budget,
        "clock_id": _CLOCK_ID,
        "active_started_mono": now,
        "paused_at_mono": None,
        "paused_total_sec": 0.0,
        "budget_left_sec": budget,
        "timings_ms": {
            "provider_wait_ms": 0.0,
            "sql_exec_ms": 0.0,
            "value_inspect_ms": 0.0,
            "schema_introspect_ms": 0.0,
            "answer_prep_ms": 0.0,
            "total_active_ms": 0.0,
        },
        "counters": {
            "actual_model_requests": 0,
            "reasoning_model_requests": 0,
            "model_retries": 0,
            "data_statements": 0,
            "value_inspections": 0,
            "schema_introspections": 0,
        },
        "model_attempts": [],
        "boundary_events": [],
        "narration_error": None,
    }


def ensure_telemetry(state: dict | None) -> dict:
    raw = (state or {}).get("telemetry")
    if not isinstance(raw, dict) or "counters" not in raw or "timings_ms" not in raw:
        return {**init_telemetry(), "cancel_token": (state or {}).get("cancel_token")}
    raw = _restore_active_clock(raw)
    timings = dict(raw.get("timings_ms") or {})
    for key in (
        "provider_wait_ms",
        "sql_exec_ms",
        "value_inspect_ms",
        "schema_introspect_ms",
        "answer_prep_ms",
        "total_active_ms",
    ):
        timings.setdefault(key, 0.0)
    counters = dict(raw.get("counters") or {})
    for key in (
        "actual_model_requests",
        "reasoning_model_requests",
        "model_retries",
        "data_statements",
        "value_inspections",
        "schema_introspections",
    ):
        counters.setdefault(key, 0)
    return {
        "deadline_sec": raw.get("deadline_sec", float(config.TURN_DEADLINE_SEC)),
        "cancel_token": state.get("cancel_token") or raw.get("cancel_token"),
        "deadline_mono": raw.get("deadline_mono"),
        "deadline_wall": raw.get("deadline_wall"),
        "clock_id": raw.get("clock_id"),
        "active_started_mono": raw.get("active_started_mono", monotonic()),
        "paused_at_mono": raw.get("paused_at_mono"),
        "paused_total_sec": float(raw.get("paused_total_sec") or 0.0),
        "budget_left_sec": raw.get("budget_left_sec"),
        "timings_ms": timings,
        "counters": counters,
        "model_attempts": list(raw.get("model_attempts") or []),
        "boundary_events": list(raw.get("boundary_events") or [])[-120:],
        "narration_error": raw.get("narration_error"),
    }


def sql_digest(statements: list[str] | str | None) -> str | None:
    """Return a short deterministic SHA-256 digest of SQL statements without storing raw literals or rows."""
    if not statements:
        return None
    items = [statements] if isinstance(statements, str) else list(statements)
    joined = ";\n".join(" ".join(str(s or "").split()) for s in items if str(s or "").strip())
    if not joined:
        return None
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


def record_boundary_event(
    telemetry: dict,
    *,
    stage: str,
    state: dict | None = None,
    sql_phase: str | None = None,
    sql: list[str] | str | None = None,
    evidence_code: str | None = None,
    target_entity: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Append a structured stage/SQL boundary event to telemetry without storing secrets or raw DB rows."""
    st = state or {}
    events = telemetry.setdefault("boundary_events", [])
    contract = st.get("read_contract") or {}
    step_list = st.get("plan") or []
    step_idx = int(st.get("step_index") or 0)
    cur_step = step_list[step_idx] if 0 <= step_idx < len(step_list) else {}
    rem = remaining_deadline_sec(telemetry)
    entry = {
        "part": int(st.get("subrequest_index") or 0),
        "stage": stage,
        "attempt": int(st.get("attempts") or 0),
        "revision": int(st.get("revision_rounds") or 0),
        "contract_digest": contract.get("contract_hash"),
        "source_generation": st.get("source_fingerprint") or st.get("db_fingerprint"),
        "plan_digest": st.get("plan_hash"),
        "target_entity": target_entity or cur_step.get("target_entity") or st.get("requested_entity"),
        "route": st.get("model_route"),
        "sql_phase": sql_phase,
        "sql_digest": sql_digest(sql),
        "evidence_code": evidence_code,
        "remaining_budget_sec": round(max(0.0, rem), 3) if rem is not None else None,
    }
    if extra:
        for k, v in extra.items():
            if k not in entry and v is not None:
                entry[k] = v
    events.append(entry)
    if len(events) > 120:
        del events[:-120]
    return telemetry


def deadline_mono_of(state_or_telemetry: dict | None) -> float | None:
    if not state_or_telemetry:
        return None
    telemetry = state_or_telemetry.get("telemetry")
    if not isinstance(telemetry, dict):
        telemetry = state_or_telemetry
    telemetry = _restore_active_clock(telemetry)
    deadline = telemetry.get('deadline_mono')
    duration = max(0.0, float(telemetry.get('deadline_sec') or 0.0))
    return None if deadline is None else deadline - min(_FINALIZE_RESERVE_SEC, duration * 0.05)


def remaining_deadline_sec(state_or_telemetry: dict | None) -> float | None:
    dl = deadline_mono_of(state_or_telemetry)
    if dl is None:
        return None
    return dl - monotonic()


def deadline_exhausted(state_or_telemetry: dict | None) -> bool:
    rem = remaining_deadline_sec(state_or_telemetry)
    return rem is not None and rem <= 0.0


def pause_turn_clock(telemetry: dict) -> dict:
    """Pause the active turn clock before entering a human interrupt() and record restart-safe budget_left_sec."""
    t = ensure_telemetry({"telemetry": telemetry})
    now = monotonic()
    if t.get("deadline_mono") is not None:
        t["budget_left_sec"] = max(0.0, float(t["deadline_mono"]) - now)
    if t.get("paused_at_mono") is None:
        t["paused_at_mono"] = now
    return finalize_telemetry(t)


def _bind_active_clock(telemetry: dict, deadline_wall: float, budget_cap: float) -> dict:
    duration = max(0.0, float(telemetry.get("deadline_sec", config.TURN_DEADLINE_SEC)))
    left = min(duration, budget_cap, deadline_wall - time())
    now = monotonic()
    return {**telemetry, "clock_id": _CLOCK_ID, "deadline_wall": deadline_wall,
            "deadline_mono": now + left, "active_started_mono": now - (duration - left),
            "paused_total_sec": 0.0, "paused_at_mono": None, "budget_left_sec": max(0.0, left)}


def _restore_active_clock(telemetry: dict) -> dict:
    deadline_wall = telemetry.get("deadline_wall")
    if deadline_wall is None or telemetry.get("clock_id") == _CLOCK_ID or telemetry.get("paused_at_mono") is not None:
        return telemetry
    return _bind_active_clock(telemetry, deadline_wall, float(telemetry.get("budget_left_sec") or 0.0))


def resume_turn_clock(telemetry: dict, *, budget_left_sec: float | None = None,
                      claimed_at: float | None = None) -> dict:
    """Start the remaining budget at acceptance of the reply, before any worker queueing."""
    if budget_left_sec is None:
        budget_left_sec = float(telemetry.get("budget_left_sec") or 0.0)
    started = time() if claimed_at is None else claimed_at
    return _bind_active_clock(telemetry, started + budget_left_sec, budget_left_sec)


def add_timing(telemetry: dict, key: str, ms: float) -> dict:
    timings = telemetry.setdefault("timings_ms", {})
    timings[key] = round(float(timings.get(key, 0.0)) + max(0.0, float(ms)), 3)
    return telemetry


def add_counter(telemetry: dict, key: str, delta: int = 1) -> dict:
    counters = telemetry.setdefault("counters", {})
    counters[key] = int(counters.get(key, 0)) + int(delta)
    return telemetry


def finalize_telemetry(telemetry: dict) -> dict:
    started = telemetry.get("active_started_mono")
    if started is not None:
        end_ref = telemetry.get("paused_at_mono") or monotonic()
        paused_total = float(telemetry.get("paused_total_sec") or 0.0)
        active_ms = max(0.0, (float(end_ref) - float(started) - paused_total) * 1000.0)
        telemetry.setdefault("timings_ms", {})["total_active_ms"] = round(active_ms, 2)
    return telemetry


def call_with_cancel_and_deadline(fn, *args, cancel_event=None, deadline_mono=None, **kwargs):
    """Invoke a DB/inspector function, forwarding cancel_event/deadline_mono only if accepted."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if cancel_event is not None and (accepts_kwargs or "cancel_event" in params):
            kwargs["cancel_event"] = cancel_event
        if deadline_mono is not None and (accepts_kwargs or "deadline_mono" in params):
            kwargs["deadline_mono"] = deadline_mono
    except (TypeError, ValueError):
        pass
    return fn(*args, **kwargs)


def read_metadata(fn, *args, cancel_event=None, deadline_mono=None, **kwargs):
    """Bound the caller's wait even when a read-only adapter is blocked opening a database."""
    return _bounded_read(fn, args, kwargs, _METADATA_SLOTS, "metadata inspection", cancel_event, deadline_mono)


def read_query(fn, *args, cancel_event=None, deadline_mono=None, **kwargs):
    """Stop waiting for a read-only query even if the engine is blocked in I/O or cleanup."""
    return _bounded_read(fn, args, kwargs, _QUERY_SLOTS, "read-only query", cancel_event, deadline_mono)


def _bounded_read(fn, args, kwargs, slots, name, cancel_event, deadline_mono):
    if cancel_event is None and deadline_mono is None:
        return fn(*args, **kwargs)

    def read(stop):
        return call_with_cancel_and_deadline(fn, *args, cancel_event=stop, deadline_mono=deadline_mono, **kwargs)

    return bounded_io(read, slots, name, cancel_event, deadline_mono)


def bounded_io(operation, slots, name, cancel_event, deadline_mono, *, on_start=None):
    """A blocked adapter retains its worker slot, never the caller or a queue of new workers."""
    def wait_interval():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError(f"Turn cancelled during {name}.")
        remaining = deadline_mono - monotonic() if deadline_mono is not None else None
        if remaining is not None and remaining <= 0:
            raise TimeoutError(f"Time budget exceeded during {name}.")
        return min(0.02, remaining) if remaining is not None else 0.02

    while not slots.acquire(timeout=wait_interval()):
        pass
    stop = threading.Event()
    start_lock = Lock()
    finished = threading.Event()
    result = Future()

    def read():
        try:
            with start_lock:
                if stop.is_set():
                    return
                wait_interval()
                if on_start is not None:
                    on_start()
            result.set_result(operation(stop))
        except BaseException as exc:
            result.set_exception(exc)
        finally:
            slots.release()
            finished.set()

    try:
        threading.Thread(target=copy_context().run, args=(read,), name=f"quarry-{name}", daemon=True).start()
    except BaseException:
        slots.release()
        raise
    try:
        while not finished.wait(wait_interval()):
            pass
        wait_interval()
        return result.result()
    finally:
        with start_lock:
            stop.set()
