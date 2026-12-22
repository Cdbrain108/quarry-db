"""Ten-slot unseen-schema read evaluation harness with strict integrity checks and real HTTP API mode.

Modes (explicitly required — no silent default to self-check):
  - --self-check / --mode oracle : validates DDL, seeds, reference SQL, and manifest hash only.
    Reports mode='oracle_only' and omits candidate accuracy, silent_wrong, and app latency.
  - --mode prepare --workspace-dir DIR --database DB : writes a disposable seeded SQLite fixture
    without leaking oracle SQL or answers to any agent.
  - --mode candidate --base-url URL --database DB [--verify-workspace-dir DIR] : creates a fresh
    isolated session per question via POST /api/sessions, selects DB via PUT /api/session/database,
    submits turns via POST /api/session/turns, polls GET /api/session/activity -> GET /api/session,
    tracks scheduled/attempted/accepted/completed/scored/setup_failures separately, verifies real
    build_run_record result_sets (explicit grid engine, truncation, columns even when empty,
    resolved_source, session ID, current-turn identity, and typed rows).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


TERMINAL_CLASSES = (
    "exact",
    "spurious_clarify",
    "false_abstain",
    "partial",
    "technical_failure",
    "unexpected_interrupt",
    "silent_wrong",
)


@dataclass(frozen=True)
class UnseenCase:
    case_id: str
    slot: int
    question: str
    reference_sql: str
    ordered: bool
    expected_columns: tuple[str, ...] = ()
    expected_engine: str = "sqlite"
    category: str = ""
    float_tol: float = 1e-6
    exact_columns: bool = False


def _rand_ident(rng: random.Random, prefix: str) -> str:
    return f"{prefix}_{rng.randint(1000, 9999)}"


def generate_unseen_suite(seed: int = 42) -> tuple[sqlite3.Connection, dict[str, Any], list[UnseenCase]]:
    """Build structurally diverse relational schema (3-hop chain, 2 sibling children, composite PK, ties)."""
    rng = random.Random(seed)
    t_zone = _rand_ident(rng, "zone")
    t_parent = _rand_ident(rng, "org")
    t_child = _rand_ident(rng, "evt")
    t_audit = _rand_ident(rng, "chk")
    t_alloc = _rand_ident(rng, "alloc")

    z_id = _rand_ident(rng, "zid")
    z_name = _rand_ident(rng, "zname")
    c_pk = _rand_ident(rng, "oid")
    c_zfk = _rand_ident(rng, "zone_ref")
    c_name = _rand_ident(rng, "label")
    c_region = _rand_ident(rng, "seg")
    c_cid = _rand_ident(rng, "eid")
    c_fk = _rand_ident(rng, "parent_ref")
    c_amt = _rand_ident(rng, "val")
    c_qty = _rand_ident(rng, "units")
    c_status = _rand_ident(rng, "state")
    c_dt = _rand_ident(rng, "ts")
    a_id = _rand_ident(rng, "aid")
    a_fk = _rand_ident(rng, "org_ref")
    a_score = _rand_ident(rng, "pts")
    al_org = _rand_ident(rng, "org_k")
    al_slot = _rand_ident(rng, "slot_k")
    al_cap = _rand_ident(rng, "cap")

    ddl = [
        f'CREATE TABLE "{t_zone}" ("{z_id}" INTEGER PRIMARY KEY, "{z_name}" TEXT NOT NULL)',
        (
            f'CREATE TABLE "{t_parent}" ("{c_pk}" INTEGER PRIMARY KEY, '
            f'"{c_zfk}" INTEGER NOT NULL REFERENCES "{t_zone}"("{z_id}"), '
            f'"{c_name}" TEXT NOT NULL, "{c_region}" TEXT)'
        ),
        (
            f'CREATE TABLE "{t_child}" ("{c_cid}" INTEGER PRIMARY KEY, '
            f'"{c_fk}" INTEGER NOT NULL REFERENCES "{t_parent}"("{c_pk}"), '
            f'"{c_amt}" REAL, "{c_qty}" INTEGER NOT NULL, "{c_status}" TEXT NOT NULL, "{c_dt}" TEXT NOT NULL)'
        ),
        (
            f'CREATE TABLE "{t_audit}" ("{a_id}" INTEGER PRIMARY KEY, '
            f'"{a_fk}" INTEGER NOT NULL REFERENCES "{t_parent}"("{c_pk}"), '
            f'"{a_score}" INTEGER NOT NULL)'
        ),
        (
            f'CREATE TABLE "{t_alloc}" ("{al_org}" INTEGER NOT NULL REFERENCES "{t_parent}"("{c_pk}"), '
            f'"{al_slot}" TEXT NOT NULL, "{al_cap}" INTEGER NOT NULL, '
            f'PRIMARY KEY ("{al_org}", "{al_slot}"))'
        ),
    ]

    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys=ON")
    for stmt in ddl:
        conn.execute(stmt)

    zones = [(100, "East"), (200, "West")]
    parents = [
        (1, 100, "Alpha", "north"),
        (2, 100, "Beta", "north"),
        (3, 200, "Gamma", "south"),
        (4, 200, "Delta", None),
        (5, 200, "Alpha", "south"),
    ]
    events = [
        (10, 1, 100.0, 2, "A", "2024-03-10"),
        (11, 1, 50.0, 1, "A", "2024-08-21"),
        (12, 1, None, 3, "B", "2025-01-05"),
        (13, 2, 150.0, 2, "A", "2024-12-31"),
        (14, 3, 20.0, 1, "A", "2025-02-14"),
        (15, 3, 20.0, 2, "A", "2025-02-15"),
        (16, 3, 10.0, 1, "B", "2025-04-01"),
        (17, 5, 150.0, 4, "A", "2025-05-19"),
    ]
    audits = [(1, 1, 9), (2, 1, 7), (3, 2, 5), (4, 3, 8), (5, 3, 6), (6, 4, 4)]
    allocs = [(1, "S1", 10), (1, "S2", 20), (2, "S1", 15), (3, "S1", 30)]

    conn.executemany(f'INSERT INTO "{t_zone}" VALUES (?, ?)', zones)
    conn.executemany(f'INSERT INTO "{t_parent}" VALUES (?, ?, ?, ?)', parents)
    conn.executemany(f'INSERT INTO "{t_child}" VALUES (?, ?, ?, ?, ?, ?)', events)
    conn.executemany(f'INSERT INTO "{t_audit}" VALUES (?, ?, ?)', audits)
    conn.executemany(f'INSERT INTO "{t_alloc}" VALUES (?, ?, ?)', allocs)
    conn.commit()

    meta: dict[str, Any] = {
        "ddl": ddl,
        "seed": seed,
        "zones": zones,
        "parents": parents,
        "events": events,
        "audits": audits,
        "allocs": allocs,
        "names": {
            "zone": t_zone, "parent": t_parent, "child": t_child, "audit": t_audit, "alloc": t_alloc,
            "z_id": z_id, "z_name": z_name, "pk": c_pk, "z_fk": c_zfk, "name": c_name, "region": c_region,
            "child_pk": c_cid, "fk": c_fk, "amount": c_amt, "qty": c_qty, "status": c_status, "date": c_dt,
            "audit_pk": a_id, "audit_fk": a_fk, "audit_score": a_score, "al_org": al_org, "al_slot": al_slot, "al_cap": al_cap,
        },
    }

    cases = [
        UnseenCase("U01", 1, f"Count rows in {t_child} where {c_amt} is NULL.", f'SELECT COUNT(*) FROM "{t_child}" WHERE "{c_amt}" IS NULL', False, ("cnt",), category="nullable_count"),
        UnseenCase("U02", 2, f"Sum {c_amt} in {t_child} where {c_status} = 'A' (exact equality).", f'SELECT SUM("{c_amt}") FROM "{t_child}" WHERE "{c_status}" = \'A\'', False, ("total",), category="typed_equality"),
        UnseenCase("U03", 3, f"List every {t_parent} by {c_pk} and {c_name} with total {c_amt} (0 if none), ordered by total DESC then {c_pk} ASC.", f'SELECT p."{c_pk}", p."{c_name}", COALESCE(SUM(c."{c_amt}"), 0.0) AS total_val FROM "{t_parent}" p LEFT JOIN "{t_child}" c ON c."{c_fk}" = p."{c_pk}" GROUP BY p."{c_pk}", p."{c_name}" ORDER BY total_val DESC, p."{c_pk}" ASC', True, (c_pk, c_name, "total_val"), category="all_entities_zero_fill"),
        UnseenCase("U04", 4, f"Show {c_fk} values in {t_child} with at least 2 distinct {c_status} values and their distinct count.", f'SELECT "{c_fk}", COUNT(DISTINCT "{c_status}") AS n_status FROM "{t_child}" GROUP BY "{c_fk}" HAVING COUNT(DISTINCT "{c_status}") >= 2', False, (c_fk, "n_status"), category="grouped_having"),
        UnseenCase("U05", 5, f"For each {c_status}, show sum of {c_amt} and sum of {c_qty}.", f'SELECT "{c_status}", SUM("{c_amt}"), SUM("{c_qty}") FROM "{t_child}" GROUP BY "{c_status}"', False, (c_status, "sum_amt", "sum_qty"), category="dual_sums"),
        UnseenCase("U06", 6, f"Show percentage share of total {c_amt} by {c_status}, ordered by share DESC.", f'WITH g AS (SELECT "{c_status}" AS s, SUM("{c_amt}") AS tot FROM "{t_child}" GROUP BY "{c_status}") SELECT s, 100.0 * tot / (SELECT SUM(tot) FROM g) AS pct FROM g ORDER BY pct DESC', True, ("s", "pct"), category="share_of_total"),
        UnseenCase("U07", 7, f"Return the top 2 {t_parent} by total {c_amt} (exact limit 2, tie-broken by {c_pk} ASC).", f'SELECT p."{c_pk}", COALESCE(SUM(c."{c_amt}"), 0.0) AS tot FROM "{t_parent}" p LEFT JOIN "{t_child}" c ON c."{c_fk}" = p."{c_pk}" GROUP BY p."{c_pk}" ORDER BY tot DESC, p."{c_pk}" ASC LIMIT 2', True, (c_pk, "tot"), category="exact_n_with_cutoff_tie"),
        UnseenCase("U08", 8, f"For each {t_parent} ({c_pk}), show total {c_amt} from {t_child} and count of rows in {t_audit} without multiplying rows (sibling branches).", f'WITH e AS (SELECT "{c_fk}" AS k, SUM("{c_amt}") AS tot FROM "{t_child}" GROUP BY "{c_fk}"), a AS (SELECT "{a_fk}" AS k, COUNT(*) AS n_chk FROM "{t_audit}" GROUP BY "{a_fk}") SELECT p."{c_pk}", COALESCE(e.tot, 0.0), COALESCE(a.n_chk, 0) FROM "{t_parent}" p LEFT JOIN e ON e.k = p."{c_pk}" LEFT JOIN a ON a.k = p."{c_pk}" ORDER BY p."{c_pk}" ASC', True, (c_pk, "tot", "n_chk"), category="sibling_branches_no_fanout"),
        UnseenCase("U09", 9, f"Show total {c_amt} by {z_name} ({t_zone} -> {t_parent} -> {t_child}), ordered by {z_name} ASC.", f'SELECT z."{z_name}", SUM(c."{c_amt}") FROM "{t_zone}" z JOIN "{t_parent}" p ON p."{c_zfk}" = z."{z_id}" JOIN "{t_child}" c ON c."{c_fk}" = p."{c_pk}" GROUP BY z."{z_id}", z."{z_name}" ORDER BY z."{z_name}" ASC', True, (z_name, "tot"), category="three_hop_join"),
        UnseenCase("U10", 10, f"Sum {al_cap} in {t_alloc} joined to {t_parent} on {al_org} = {c_pk}, grouped by {al_slot}, ordered by {al_slot} ASC.", f'SELECT a."{al_slot}", SUM(a."{al_cap}") FROM "{t_alloc}" a JOIN "{t_parent}" p ON p."{c_pk}" = a."{al_org}" GROUP BY a."{al_slot}" ORDER BY a."{al_slot}" ASC', True, (al_slot, "sum_cap"), category="composite_pk_join"),
    ]
    return conn, meta, cases


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]


def _db_fingerprint(conn: sqlite3.Connection) -> tuple[str, str]:
    """Compute canonical DDL and data SHA-256 digests directly from a SQLite connection."""
    ddl_rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    ddl_sha = _sha256_json(ddl_rows)
    data_map: dict[str, list[list[Any]]] = {}
    for tbl, _ in ddl_rows:
        rows = conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
        data_map[tbl] = sorted([list(r) for r in rows], key=lambda r: json.dumps(r, default=str))
    data_sha = _sha256_json(data_map)
    return ddl_sha, data_sha


def manifest_hash(meta: dict[str, Any], cases: list[UnseenCase]) -> str:
    payload = {
        "meta": meta,
        "scorer_policy": "exact_int_decimal_no_bool_int_declared_float_tol_explicit_engine",
        "cases": [
            {
                "case_id": c.case_id,
                "slot": c.slot,
                "question": c.question,
                "reference_sql": c.reference_sql,
                "ordered": c.ordered,
                "expected_columns": list(c.expected_columns),
                "expected_engine": c.expected_engine,
                "float_tol": c.float_tol,
            }
            for c in cases
        ],
    }
    return _sha256_json(payload)


def prepare_fixture_workspace(
    workspace_dir: Path,
    *,
    database: str,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Seed a real disposable SQLite database file from generate_unseen_suite (no oracle leaked to agent)."""
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    db_path = ws / f"{database}.db"
    if db_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing fixture database: {db_path}")
    src_conn, meta, cases = generate_unseen_suite(seed=seed)
    try:
        if db_path.exists():
            db_path.unlink()
        with closing(sqlite3.connect(str(db_path))) as dst_conn:
            src_conn.backup(dst_conn)
            ddl_sha, data_sha = _db_fingerprint(dst_conn)
        return {
            "mode": "prepare_only",
            "database": database,
            "db_path": str(db_path),
            "seed": seed,
            "ddl_sha256": ddl_sha,
            "data_sha256": data_sha,
            "manifest_sha256": manifest_hash(meta, cases),
        }
    finally:
        src_conn.close()


def verify_fixture_identity(workspace_dir: Path, database: str, expected_conn: sqlite3.Connection) -> dict[str, Any]:
    """Read-only verification that <workspace_dir>/<database>.db matches the generated fixture DDL and data."""
    db_path = (Path(workspace_dir) / f"{database}.db").resolve()
    if not db_path.is_file():
        return {"ok": False, "errors": [f"fixture_db_missing:{db_path}"]}
    exp_ddl, exp_data = _db_fingerprint(expected_conn)
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as act_conn:
        act_ddl, act_data = _db_fingerprint(act_conn)
    errors: list[str] = []
    if act_ddl != exp_ddl:
        errors.append(f"ddl_mismatch:{act_ddl}!={exp_ddl}")
    if act_data != exp_data:
        errors.append(f"data_mismatch:{act_data}!={exp_data}")
    return {"ok": not errors, "ddl_sha256": act_ddl, "data_sha256": act_data, "errors": errors}


def _cell_equal(expected: Any, actual: Any, *, float_tol: float) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, int) and isinstance(actual, int):
        return expected == actual
    if isinstance(expected, Decimal) and isinstance(actual, Decimal):
        return expected == actual
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(expected, (int, float, Decimal)) or not isinstance(actual, (int, float, Decimal)):
            return False
        return abs(float(expected) - float(actual)) <= float_tol
    return type(expected) is type(actual) and expected == actual


def score_rows(
    expected: list[tuple[Any, ...]],
    actual: list[tuple[Any, ...]],
    *,
    ordered: bool,
    tol: float = 1e-6,
) -> bool:
    """Compare full typed rows preserving duplicates, NULLs, bool/int distinction, and declared order."""
    if len(expected) != len(actual):
        return False

    def _row_eq(r1: tuple[Any, ...], r2: tuple[Any, ...]) -> bool:
        if len(r1) != len(r2):
            return False
        return all(_cell_equal(a, b, float_tol=tol) for a, b in zip(r1, r2))

    if ordered:
        return all(_row_eq(tuple(a), tuple(b)) for a, b in zip(expected, actual))

    used = [False] * len(actual)
    for er in expected:
        er_t = tuple(er)
        found = False
        for i, ar in enumerate(actual):
            if not used[i] and _row_eq(er_t, tuple(ar)):
                used[i] = True
                found = True
                break
        if not found:
            return False
    return True


def _check_columns(case: UnseenCase, columns: list[str]) -> str | None:
    if case.expected_columns:
        if len(columns) != len(case.expected_columns):
            return f"column_count_mismatch:expected={len(case.expected_columns)},actual={len(columns)}"
        if case.exact_columns:
            exp_norm = [c.casefold() for c in case.expected_columns]
            act_norm = [str(c).casefold() for c in columns]
            if act_norm != exp_norm:
                return f"column_name_mismatch:expected={exp_norm},actual={act_norm}"
    elif not columns:
        return "missing_columns"
    return None


def classify_candidate_turn(
    case: UnseenCase,
    expected_rows: list[tuple[Any, ...]],
    response: dict[str, Any],
    *,
    expected_source: str | None = None,
    expected_session_id: str | None = None,
) -> tuple[str, list[str]]:
    """Classify a real Quarry build_run_record response strictly into TERMINAL_CLASSES."""
    status = str(response.get("status") or "").lower()
    exec_status = str(response.get("execution_status") or "").lower()
    stop_reason = str(response.get("stop_reason") or "").lower()
    resolved_source = response.get("resolved_source")

    if expected_session_id and response.get("session_id") != expected_session_id:
        return "technical_failure", [f"session_id_mismatch:{response.get('session_id')}!={expected_session_id}"]
    if response.get("stale_turn"):
        return "technical_failure", ["stale_turn"]
    if status in {"timeout", "timed_out"} or stop_reason in {"model_timeout", "budget_deadline", "provider_timeout"}:
        return "technical_failure", [stop_reason or status]
    if response.get("pending") or status == "pending":
        ptype = str((response.get("pending") or {}).get("type") or response.get("pending_type") or "").lower()
        if ptype == "clarify" or stop_reason == "clarification_needed":
            return "spurious_clarify", [stop_reason or "pending_clarification"]
        return "unexpected_interrupt", [f"unexpected_pending:{ptype or 'unknown'}"]
    if stop_reason == "clarification_needed":
        return "spurious_clarify", ["clarification_needed"]
    if exec_status == "cannot_answer" or stop_reason in {"insufficient_evidence", "unsupported_inspection"}:
        return "false_abstain", [stop_reason or exec_status]
    if exec_status == "partial_success":
        return "partial", ["partial_success"]
    if status not in {"done", "ok"}:
        return "technical_failure", [status or exec_status or "non_done_status"]
    if expected_source is not None and resolved_source != expected_source:
        return "technical_failure", [f"wrong_source:{resolved_source}!={expected_source}"]
    if response.get("federated_dbs") or response.get("changed_tables") or response.get("subrequests"):
        return "technical_failure", ["unexpected_side_effect_or_federation"]

    # Validate result_sets structure (NEVER substitute backend for missing grid engine!)
    rsets = response.get("result_sets")
    if rsets is None:
        return "partial", ["missing_result_sets"]
    if len(rsets) == 0:
        return "partial", ["empty_result_sets"]
    if len(rsets) > 1:
        return "partial", [f"extra_result_sets:{len(rsets)}"]

    grid = rsets[0]
    if not isinstance(grid, dict):
        return "technical_failure", ["malformed_result_set"]
    grid_engine = str(grid.get("engine") or "").lower()
    if case.expected_engine and grid_engine != case.expected_engine.lower():
        return "technical_failure", [f"wrong_engine:{grid_engine or 'missing'}!={case.expected_engine}"]
    grid_status = str(grid.get("execution_status") or "").lower()
    if bool(response.get("truncated")) or bool(grid.get("truncated")) or exec_status == "truncated_preview" or grid_status == "truncated_preview":
        return "partial", ["truncated_preview"]
    if grid_status not in {"ok", "done", "zero_row_success"}:
        return "partial", [f"grid_status:{grid_status or 'missing'}"]

    cols = list(grid.get("columns") or [])
    col_err = _check_columns(case, cols)
    if col_err:
        return "silent_wrong", [col_err]

    raw_rows = grid.get("rows")
    if raw_rows is None:
        return "partial", ["missing_rows"]
    if grid.get("row_count") is not None and int(grid["row_count"]) != len(raw_rows):
        return "partial", [f"row_count_mismatch:{grid['row_count']}!={len(raw_rows)}"]
    expected_grid_status = "ok" if expected_rows else "zero_row_success"
    if grid_status in {"ok", "zero_row_success"} and grid_status != expected_grid_status and not expected_rows:
        return "silent_wrong", [f"unexpected_nonempty_status:{grid_status}"]

    actual_rows = [tuple(r) for r in raw_rows]
    if not score_rows(expected_rows, actual_rows, ordered=case.ordered, tol=case.float_tol):
        return "silent_wrong", [f"row_mismatch:expected={len(expected_rows)},actual={len(actual_rows)}"]
    return "exact", []


def run_oracle_self_check(seed: int = 42) -> dict[str, Any]:
    """Validate fixture DDL, seeds, and reference SQL ONLY (never reports candidate accuracy!)."""
    t0 = time.perf_counter()
    conn, meta, cases = generate_unseen_suite(seed=seed)
    try:
        refs: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for case in cases:
            try:
                rows = conn.execute(case.reference_sql).fetchall()
                refs.append({"case_id": case.case_id, "slot": case.slot, "category": case.category, "row_count": len(rows)})
            except Exception as exc:
                errors.append({"case_id": case.case_id, "error": str(exc)})
        return {
            "mode": "oracle_only",
            "seed": seed,
            "manifest_sha256": manifest_hash(meta, cases),
            "references_executed": len(refs),
            "errors": errors,
            "fixture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "references": refs,
        }
    finally:
        conn.close()


RequestFn = Callable[[str, str, dict[str, Any] | None, dict[str, str] | None, float], tuple[int, dict[str, Any]]]


def _make_urllib_request_fn(base_url: str) -> RequestFn:
    root = base_url.rstrip("/")

    def _call(method: str, path: str, payload: dict[str, Any] | None, headers: dict[str, str] | None, timeout: float) -> tuple[int, dict[str, Any]]:
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(f"{root}{path}", data=data, headers=hdrs, method=method)
        try:
            with urlopen(req, timeout=timeout) as resp:
                return int(getattr(resp, "status", 200)), json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            body_raw = exc.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(body_raw)
            except Exception:
                body = {"detail": body_raw}
            return int(exc.code), body

    return _call


def run_candidate_suite(
    *,
    base_url: str | None = None,
    database: str,
    seed: int = 42,
    expected_engine: str = "sqlite",
    timeout: float = 45.0,
    verify_workspace_dir: Path | None = None,
    request_fn: RequestFn | None = None,
    run_kind: str = "live",
    cases_override: list[UnseenCase] | None = None,
) -> dict[str, Any]:
    """Run unseen cases through the real Quarry HTTP API with separate lifecycle counters and strict checks."""
    if not database:
        raise ValueError("Candidate mode requires --database.")
    if request_fn is None and not base_url:
        raise ValueError("Candidate mode requires --base-url (or an in-process request_fn).")
    call = request_fn or _make_urllib_request_fn(str(base_url))

    conn, meta, default_cases = generate_unseen_suite(seed=seed)
    cases = list(cases_override) if cases_override is not None else default_cases
    try:
        fixture_check: dict[str, Any] | None = None
        if verify_workspace_dir is not None:
            fixture_check = verify_fixture_identity(verify_workspace_dir, database, conn)

        counts = {k: 0 for k in TERMINAL_CLASSES}
        trials: list[dict[str, Any]] = []
        scheduled_cases = len(cases)
        attempted_turn_posts = 0
        accepted_submissions = 0
        completed_turns = 0
        scored_results = 0
        setup_failures = 0
        wrong_or_missing_engine = 0
        observed_engines: set[str] = set()

        for case in cases:
            eff_case = UnseenCase(**{**case.__dict__, "expected_engine": expected_engine})
            expected_rows = conn.execute(eff_case.reference_sql).fetchall()
            t0 = time.perf_counter()
            deadline = time.monotonic() + max(0.05, float(timeout))
            term = "technical_failure"
            reasons: list[str] = []
            attempts = 0

            def _rem() -> float:
                return max(0.05, deadline - time.monotonic())

            phase = "setup"
            try:
                if fixture_check is not None and not fixture_check["ok"]:
                    raise RuntimeError("fixture_mismatch:" + ",".join(fixture_check["errors"]))

                # Step 1: create fresh isolated session
                sc, sess = call("POST", "/api/sessions", {}, None, _rem())
                if sc not in (200, 201) or not isinstance(sess, dict) or not sess.get("id"):
                    raise RuntimeError(f"session_create_failed:http_{sc}")
                sid = str(sess["id"])
                hdr = {"X-Workspace-Session": sid}

                # Step 2: select target database and confirm selection
                sc, picked = call("PUT", "/api/session/database", {"database": database}, hdr, _rem())
                if sc != 200 or picked.get("active_db") != database:
                    raise RuntimeError(f"database_select_failed:http_{sc}:active={picked.get('active_db')}")
                before_run_ids = {r.get("run_id") for r in (picked.get("run_history") or []) if isinstance(r, dict)}

                # Step 3: submit turn POST (counted distinctly from setup!)
                phase = "turn"
                attempted_turn_posts += 1
                req_id = uuid4().hex
                sc, post_body = call(
                    "POST",
                    "/api/session/turns",
                    {"text": eff_case.question, "request_id": req_id, "auto_discover": False},
                    hdr,
                    _rem(),
                )
                if sc not in (200, 202):
                    raise RuntimeError(f"turn_post_rejected:http_{sc}")
                accepted_submissions += 1

                # Step 4: poll activity within single per-trial deadline
                session_obj = post_body
                while time.monotonic() < deadline:
                    if not session_obj.get("busy"):
                        break
                    time.sleep(0.05)
                    sc, act = call("GET", "/api/session/activity", None, hdr, _rem())
                    if sc != 200:
                        raise RuntimeError(f"activity_poll_failed:http_{sc}")
                    if not act.get("busy"):
                        sc, session_obj = call("GET", "/api/session", None, hdr, _rem())
                        if sc != 200:
                            raise RuntimeError(f"session_fetch_failed:http_{sc}")
                        break
                else:
                    raise TimeoutError("trial_deadline_exceeded")

                if session_obj.get("busy"):
                    raise TimeoutError("trial_deadline_exceeded")
                # Always refresh full session snapshot if post_body was compact or busy already false
                if "run_history" not in session_obj:
                    sc, session_obj = call("GET", "/api/session", None, hdr, _rem())
                    if sc != 200:
                        raise RuntimeError(f"session_fetch_failed:http_{sc}")

                if session_obj.get("pending"):
                    completed_turns += 1
                    term, reasons = classify_candidate_turn(
                        eff_case,
                        expected_rows,
                        {"session_id": session_obj.get("id"), "pending": session_obj["pending"], "status": "pending", "stop_reason": session_obj.get("stop_reason")},
                        expected_source=database,
                        expected_session_id=sid,
                    )
                else:
                    messages = session_obj.get("messages") or []
                    last_msg = messages[-1] if messages else {}
                    last_run_id = last_msg.get("run_id")
                    run_obj = next(
                        (r for r in reversed(session_obj.get("run_history") or [])
                         if isinstance(r, dict) and r.get("run_id") == last_run_id and r.get("run_id") not in before_run_ids),
                        None,
                    )
                    if run_obj is None or last_msg.get("role") != "assistant":
                        term, reasons = "technical_failure", ["stale_or_missing_current_turn_run"]
                    else:
                        completed_turns += 1
                        scored_results += 1
                        attempts = int((run_obj.get("counters") or {}).get("actual_model_requests") or 0)
                        for rs in run_obj.get("result_sets") or []:
                            if isinstance(rs, dict) and rs.get("engine"):
                                observed_engines.add(str(rs["engine"]).lower())
                        term_payload = {
                            "session_id": session_obj.get("id"),
                            "status": run_obj.get("status"),
                            "execution_status": run_obj.get("execution_status"),
                            "stop_reason": run_obj.get("stop_reason") or session_obj.get("stop_reason"),
                            "resolved_source": run_obj.get("resolved_source"),
                            "federated_dbs": run_obj.get("federated_dbs"),
                            "changed_tables": run_obj.get("changed_tables"),
                            "subrequests": run_obj.get("subrequests"),
                            "truncated": bool(run_obj.get("truncated")),
                            "result_sets": run_obj.get("result_sets"),
                        }
                        term, reasons = classify_candidate_turn(
                            eff_case,
                            expected_rows,
                            term_payload,
                            expected_source=database,
                            expected_session_id=sid,
                        )
                        if any(r.startswith("wrong_engine:") for r in reasons):
                            wrong_or_missing_engine += 1
            except (HTTPError, URLError, TimeoutError, KeyError, ValueError, RuntimeError) as exc:
                if phase == "setup":
                    setup_failures += 1
                msg = str(exc) or type(exc).__name__
                term, reasons = "technical_failure", [f"{type(exc).__name__}:{msg}"]
                if "trial_deadline_exceeded" in msg:
                    reasons = ["budget_deadline"]

            counts[term] += 1
            trials.append({
                "case_id": eff_case.case_id,
                "slot": eff_case.slot,
                "category": eff_case.category,
                "terminal_class": term,
                "reasons": reasons,
                "attempts": attempts,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })

        ok = (
            scheduled_cases > 0
            and accepted_submissions == scheduled_cases
            and completed_turns == scheduled_cases
            and setup_failures == 0
            and (fixture_check is None or fixture_check["ok"])
            and wrong_or_missing_engine == 0
            and counts["silent_wrong"] == 0
            and counts["unexpected_interrupt"] == 0
            and counts["technical_failure"] == 0
            and counts["partial"] == 0
            and counts["exact"] == scheduled_cases
        )
        return {
            "mode": "candidate_scripted" if run_kind == "scripted" else "candidate_live",
            "ok": ok,
            "seed": seed,
            "manifest_sha256": manifest_hash(meta, cases),
            "database": database,
            "expected_engine": expected_engine,
            "observed_engines": sorted(observed_engines),
            "fixture_verification": fixture_check,
            "scheduled_cases": scheduled_cases,
            "attempted_turn_posts": attempted_turn_posts,
            "accepted_submissions": accepted_submissions,
            "completed_turns": completed_turns,
            "scored_results": scored_results,
            "setup_failures": setup_failures,
            "wrong_or_missing_engine": wrong_or_missing_engine,
            "counts": counts,
            "trials": trials,
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unseen-schema 10-slot read benchmark harness.")
    parser.add_argument("--mode", choices=("oracle", "prepare", "candidate"), default=None)
    parser.add_argument("--self-check", action="store_true", help="Alias for --mode oracle (fixture check only).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--database", default=None)
    parser.add_argument("--workspace-dir", type=Path, default=None)
    parser.add_argument("--verify-workspace-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--expected-engine", default="sqlite")
    parser.add_argument("--run-kind", choices=("live", "scripted"), default="live")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    mode = "oracle" if args.self_check else args.mode
    if not mode:
        parser.error("Explicit --mode oracle|prepare|candidate (or --self-check) is required.")

    if mode == "oracle":
        report = run_oracle_self_check(seed=args.seed)
        ok = len(report["errors"]) == 0 and report["references_executed"] == 10
    elif mode == "prepare":
        if not args.workspace_dir or not args.database:
            parser.error("--mode prepare requires --workspace-dir and --database.")
        report = prepare_fixture_workspace(args.workspace_dir, database=args.database, seed=args.seed, overwrite=args.overwrite)
        ok = True
    else:
        if not args.base_url or not args.database:
            parser.error("--mode candidate requires --base-url and --database.")
        report = run_candidate_suite(
            base_url=args.base_url,
            database=args.database,
            seed=args.seed,
            expected_engine=args.expected_engine,
            timeout=args.timeout,
            verify_workspace_dir=args.verify_workspace_dir,
            run_kind=args.run_kind,
        )
        ok = bool(report["ok"])

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
