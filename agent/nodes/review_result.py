"""Post-execution deterministic result reviewer with empty-result filter isolation and sandbox rollback."""
from contextlib import closing
import json
from pathlib import Path
import re
from time import monotonic

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

from agent.spec_schemas import Check, ResultReview
from db import manager
from db.backends import get_backend
from db.class_profile import _destination, probe_distinct_like
from db.inspector import quote, readonly


def _cached_top_values(db_path: Path, table: str, column: str) -> list[str]:
    try:
        cache = _destination(db_path)
        if not cache.exists():
            return []
        data = json.loads(cache.read_bytes())
        for sample in data.get("samples") or []:
            if sample.get("table", "").casefold() == table.casefold() and sample.get("column", "").casefold() == column.casefold():
                return list(sample.get("values") or [])[:10]
    except Exception:
        pass
    return []


def _extract_string_probe_target(node: exp.Expression, alias_map: dict[str, str], default_table: str | None) -> tuple[str | None, str | None, str | None]:
    """Extract (table, column, literal_value) from simple equality/LIKE filter expressions."""
    if not isinstance(node, (exp.EQ, exp.Like, exp.ILike)):
        return None, None, None
    col_node = node.this.find(exp.Column)
    lit_node = node.expression if isinstance(node.expression, exp.Literal) and node.expression.is_string else None
    if not col_node or not lit_node:
        return None, None, None
    tbl_alias = (col_node.table or "").casefold()
    table = alias_map.get(tbl_alias) if tbl_alias else default_table
    return table, col_node.name, lit_node.this


def _strip_table_qualifiers(node: exp.Expression) -> exp.Expression:
    cloned = node.copy()
    for col in cloned.find_all(exp.Column):
        col.set("table", None)
    return cloned


def _split_conjuncts(node: exp.Expression) -> list[exp.Expression]:
    if isinstance(node, exp.Paren):
        return _split_conjuncts(node.this)
    if isinstance(node, exp.And):
        return _split_conjuncts(node.this) + _split_conjuncts(node.expression)
    return [node]


def isolate_empty_filters(
    db_path: Path,
    sql: str,
    schema: dict,
    *,
    max_filters: int = 3,
    per_probe_sec: float = 0.5,
) -> dict | None:
    """Run bounded per-filter COUNT(*) + probe_distinct_like to pinpoint which filter killed 0-row results."""
    try:
        parsed = parse_one(sql, read="sqlite")
    except SqlglotError:
        return None
    if not isinstance(parsed, exp.Select):
        return None

    alias_map: dict[str, str] = {}
    phys_tables: list[str] = []
    valid_tables = {t.casefold(): t for t, m in (schema or {}).items() if m.get("kind") in {"table", "view"}}
    for tbl in parsed.find_all(exp.Table):
        real = valid_tables.get(tbl.name.casefold())
        if real:
            phys_tables.append(real)
            alias_map[tbl.name.casefold()] = real
            if tbl.alias:
                alias_map[tbl.alias.casefold()] = real
    phys_tables = list(dict.fromkeys(phys_tables))
    has_joins = bool(list(parsed.find_all(exp.Join))) or len(phys_tables) > 1
    default_table = phys_tables[0] if len(phys_tables) == 1 else None

    where = parsed.args.get("where")
    base_has_rows: bool | None = None
    if phys_tables:
        known_cnt = (schema.get(phys_tables[0]) or {}).get("row_count")
        if known_cnt is not None:
            base_has_rows = int(known_cnt) > 0
        else:
            try:
                with closing(readonly(db_path, deadline_mono=monotonic() + per_probe_sec)) as conn:
                    base_has_rows = bool(conn.execute(f"SELECT 1 FROM {quote(phys_tables[0])} LIMIT 1").fetchone())
            except Exception:
                base_has_rows = None
    if base_has_rows is False:
        return {"findings": [], "has_joins": has_joins, "base_has_rows": False}
    if not where or not where.this:
        return {"findings": [], "has_joins": has_joins, "base_has_rows": base_has_rows}

    conjuncts = _split_conjuncts(where.this)[:max_filters]
    findings = []
    for pred in conjuncts:
        cols = list(pred.find_all(exp.Column))
        owners = set()
        for c in cols:
            if c.table:
                owner = alias_map.get(c.table.casefold())
                if owner:
                    owners.add(owner)
            elif default_table:
                owners.add(default_table)
            else:
                # Resolve unqualified column across referenced physical tables
                cand = [t for t in phys_tables if any(cm["name"].casefold() == c.name.casefold() for cm in (schema.get(t) or {}).get("columns", []))]
                if len(cand) == 1:
                    owners.add(cand[0])
        if len(owners) != 1:
            continue
        table = next(iter(owners))
        if not any(cm["name"].casefold() == cols[0].name.casefold() for cm in (schema.get(table) or {}).get("columns", [])) if cols else False:
            continue

        bare_sql = _strip_table_qualifiers(pred).sql(dialect="sqlite")
        frag_sql = pred.sql(dialect="sqlite")
        cnt = None
        try:
            with closing(readonly(db_path, deadline_mono=monotonic() + per_probe_sec)) as conn:
                row = conn.execute(f"SELECT COUNT(*) FROM {quote(table)} WHERE {bare_sql}").fetchone()
                cnt = int(row[0]) if row else 0
        except Exception:
            cnt = None

        ptable, pcol, lit_val = _extract_string_probe_target(pred, alias_map, table)
        stored_matches: list[str] = []
        if ptable and pcol and lit_val:
            search_term = lit_val.strip("%_")
            try:
                stored_matches = probe_distinct_like(
                    db_path, ptable, pcol, search_term, limit=5, deadline_mono=monotonic() + per_probe_sec
                )
                if not stored_matches and re.search(r"[-_]", search_term):
                    alt_term = re.sub(r"[-_]+", " ", search_term)
                    stored_matches = probe_distinct_like(
                        db_path, ptable, pcol, alt_term, limit=5, deadline_mono=monotonic() + per_probe_sec
                    )
            except Exception:
                stored_matches = []
            # Keep only stored spellings that actually differ from the literal used (unless query used LIKE)
            if isinstance(pred, exp.EQ):
                stored_matches = [m for m in stored_matches if m != lit_val]
            if cnt == 0 and not stored_matches:
                # Check cached profile top_values as extra context
                cached = _cached_top_values(db_path, ptable, pcol)
                if cached:
                    findings.append({
                        "filter_sql": frag_sql, "table": table, "column": pcol, "literal": lit_val,
                        "count": cnt, "stored_matches": [], "cached_top_values": cached,
                    })
                    continue
        findings.append({
            "filter_sql": frag_sql, "table": table, "column": pcol, "literal": lit_val,
            "count": cnt, "stored_matches": stored_matches, "cached_top_values": [],
        })
    return {"findings": findings, "has_joins": has_joins, "base_has_rows": base_has_rows}


def isolate_empty_filters_remote(
    backend_obj,
    target: str,
    sql: str,
    schema: dict,
    *,
    max_filters: int = 3,
    per_probe_sec: float = 0.5,
) -> dict | None:
    """Use backend.probe_distinct_like to surface stored spelling hints on empty remote results."""
    try:
        parsed = parse_one(sql, read="postgres")
    except SqlglotError:
        return None
    if not isinstance(parsed, exp.Select) or not hasattr(backend_obj, "probe_distinct_like"):
        return None
    alias_map: dict[str, str] = {}
    phys_tables: list[str] = []
    valid_tables = {t.casefold(): t for t, m in (schema or {}).items() if m.get("kind") in {"table", "view"}}
    for tbl in parsed.find_all(exp.Table):
        if real := valid_tables.get(tbl.name.casefold()):
            phys_tables.append(real)
            alias_map[tbl.name.casefold()] = real
            if tbl.alias:
                alias_map[tbl.alias.casefold()] = real
    default_table = phys_tables[0] if len(dict.fromkeys(phys_tables)) == 1 else None
    where = parsed.args.get("where")
    if not where or not where.this:
        return None
    findings = []
    for pred in _split_conjuncts(where.this)[:max_filters]:
        ptable, pcol, lit_val = _extract_string_probe_target(pred, alias_map, default_table)
        if not (ptable and pcol and lit_val):
            continue
        try:
            matches = backend_obj.probe_distinct_like(
                target, ptable, pcol, lit_val.strip("%_"),
                limit=5, deadline_mono=monotonic() + per_probe_sec, schema=schema,
            )
        except TypeError:
            matches = backend_obj.probe_distinct_like(
                target, ptable, pcol, lit_val.strip("%_"), limit=5, deadline_mono=monotonic() + per_probe_sec,
            )
        except Exception:
            matches = []
        if isinstance(pred, exp.EQ):
            matches = [m for m in matches if m != lit_val]
        if matches:
            findings.append({
                "filter_sql": pred.sql(dialect="postgres"), "table": ptable, "column": pcol,
                "literal": lit_val, "count": 0, "stored_matches": matches, "cached_top_values": [],
            })
    if not findings:
        return None
    has_joins = bool(list(parsed.find_all(exp.Join))) or len(set(phys_tables)) > 1
    return {"findings": findings, "has_joins": has_joins, "base_has_rows": True}


def _resolve_key_positions(columns: list[str], key_columns: list[str] | tuple[str, ...] | None) -> tuple[int, ...]:
    """Map declared composite grain columns onto result grid positions; fall back to `(0,)` for single-entity."""
    if not key_columns or len(key_columns) < 2:
        return (0,)
    col_map = {str(name).casefold(): idx for idx, name in enumerate(columns)}
    matched: list[int] = []
    for k in key_columns:
        kl = str(k).casefold()
        if kl in col_map and col_map[kl] not in matched:
            matched.append(col_map[kl])
    if len(matched) >= 2:
        return tuple(matched)
    # Keys were kept hidden from display while multiple grouping columns were used: cannot judge uniqueness on r[0].
    return ()


def evaluate_result_deterministically(
    *,
    rows: list,
    columns: list[str],
    expected_entity: str | None = None,
    expected_grain: str | None = None,
    entity_row_count: int | None = None,
    limit: int | None = None,
    truncated: bool = False,
    filter_isolation: dict | None = None,
    key_columns: list[str] | tuple[str, ...] | None = None,
) -> ResultReview:
    """Check materialized preview rows for silent SQL errors before returning to the user."""
    checks: list[Check] = []

    # 1. Limit check
    if limit is not None and len(rows) > limit:
        checks.append(Check(name="row_limit", passed=False, detail=f"Returned {len(rows)} rows, exceeding limit {limit}."))
        return ResultReview(verdict="retry", checks=checks,
                            retry_reason=f"Query returned {len(rows)} rows but requested limit was {limit}.")
    checks.append(Check(name="row_limit", passed=True))

    # 2. Empty result check + filter isolation when base table has rows
    has_actionable_iso = bool(
        filter_isolation
        and filter_isolation.get("base_has_rows") is not False
        and (filter_isolation.get("findings") or filter_isolation.get("has_joins"))
    )
    if len(rows) == 0 and ((entity_row_count and entity_row_count > 0) or has_actionable_iso):
        if filter_isolation is not None:
            findings = filter_isolation.get("findings") or []
            has_joins = bool(filter_isolation.get("has_joins"))
            spelling_hits = [f for f in findings if f.get("count") == 0 and f.get("stored_matches")]
            zero_filters = [f for f in findings if f.get("count") == 0]
            nonzero_filters = [f for f in findings if (f.get("count") or 0) > 0]

            if spelling_hits:
                first = spelling_hits[0]
                reason = (
                    f"Filter {first['filter_sql']} matched 0 rows in {first['table']}; "
                    f"stored spellings include {first['stored_matches'][:5]}. Use exact observed values or case-insensitive matching."
                )
                checks.append(Check(name="empty_result_filter_isolation", passed=False, detail=reason))
                return ResultReview(verdict="retry", checks=checks, retry_reason=reason)

            if len(findings) >= 2 and zero_filters and nonzero_filters:
                first = zero_filters[0]
                top = first.get("cached_top_values") or []
                hint = f" Observed sample values for {first['table']}.{first['column']}: {top[:5]}." if top else ""
                reason = (
                    f"Filter isolation found {first['filter_sql']} matched 0 rows in {first['table']} "
                    f"(other filters matched rows independently).{hint}"
                )
                checks.append(Check(name="empty_result_filter_isolation", passed=False, detail=reason))
                return ResultReview(verdict="retry", checks=checks, retry_reason=reason)

            if len(findings) == 1 and zero_filters and not has_joins:
                checks.append(Check(
                    name="empty_result_filter_isolation",
                    passed=True,
                    detail=f"Single filter {zero_filters[0]['filter_sql']} legitimately matched 0 rows.",
                ))
            elif nonzero_filters and not zero_filters and (has_joins or len(findings) >= 2):
                summary = ", ".join(f"{item['filter_sql']}: {item['count']}" for item in nonzero_filters)
                reason = (
                    f"Query returned 0 rows despite individual filters matching rows ({summary}). "
                    "Verify join keys, LEFT JOIN preservation, or combined predicates."
                )
                checks.append(Check(name="empty_result_filter_isolation", passed=False, detail=reason))
                return ResultReview(verdict="retry", checks=checks, retry_reason=reason)
            elif not findings:
                reason = (
                    f"Query returned 0 rows despite '{expected_entity}' having {entity_row_count} rows. "
                    "Verify filter literal spelling/case and join conditions."
                )
                checks.append(Check(name="non_empty_check", passed=False, detail=reason))
                return ResultReview(verdict="retry", checks=checks, retry_reason=reason)
            else:
                checks.append(Check(name="non_empty_check", passed=True))
        else:
            checks.append(Check(
                name="non_empty_check",
                passed=False,
                detail=f"Query returned 0 rows even though '{expected_entity}' has {entity_row_count} rows.",
            ))
            return ResultReview(
                verdict="retry",
                checks=checks,
                retry_reason=(
                    f"Query returned 0 rows despite '{expected_entity}' having {entity_row_count} rows. "
                    "Verify filter literal spelling/case (use LOWER(col) = LOWER(...) or observed values) and join conditions."
                ),
            )
    else:
        checks.append(Check(name="non_empty_check", passed=True))

    # 3. Per-entity / composite-grain uniqueness check
    if expected_grain == "per_entity" and rows and columns:
        key_pos = _resolve_key_positions(columns, key_columns)
        if key_pos:
            key_vals = [tuple(r[i] for i in key_pos) for r in rows if all(i < len(r) for i in key_pos)]
            if len(key_vals) != len(set(key_vals)):
                key_label = ", ".join(columns[i] for i in key_pos if i < len(columns))
                checks.append(Check(
                    name="entity_grain_uniqueness",
                    passed=False,
                    detail=f"Duplicate values detected in entity key ({key_label}); likely join fanout.",
                ))
                return ResultReview(
                    verdict="retry",
                    checks=checks,
                    retry_reason=(
                        f"Result has duplicate ({key_label}) keys for a per-entity query. "
                        "Pre-aggregate child tables in separate CTEs before joining onto the parent entity."
                    ),
                )
            if len(key_pos) == 1 and not truncated and entity_row_count is not None and len(rows) > entity_row_count:
                checks.append(Check(
                    name="join_fanout_bound",
                    passed=False,
                    detail=f"Returned {len(rows)} rows for '{expected_entity}', exceeding table row count {entity_row_count}.",
                ))
                return ResultReview(
                    verdict="retry",
                    checks=checks,
                    retry_reason=(
                        f"Join fanout detected: returned {len(rows)} rows for entity '{expected_entity}' "
                        f"(only {entity_row_count} rows exist). Aggregate child tables separately before joining."
                    ),
                )
        checks.append(Check(name="entity_grain_uniqueness", passed=True))

    # 4. All-NULL computed measure check (check last column when >= 2 columns)
    if rows and len(columns) >= 2:
        sample = rows[:20]
        if all(r[-1] is None for r in sample):
            checks.append(Check(
                name="non_null_measure",
                passed=False,
                detail=f"Output measure column '{columns[-1]}' is NULL for every preview row.",
            ))
            return ResultReview(
                verdict="retry",
                checks=checks,
                retry_reason=(
                    f"Measure column '{columns[-1]}' is NULL across all returned rows. "
                    "Check join keys or wrap aggregate with COALESCE(..., 0) if zero-fill is requested."
                ),
            )
        checks.append(Check(name="non_null_measure", passed=True))

    return ResultReview(verdict="accept", checks=checks)


def rollback_sandbox_step(state: dict, retry_reason: str) -> dict:
    """Cleanly roll back sandbox_run's committed step state before looping back to generate_sql."""
    step_index = max(0, int(state.get("step_index") or 1) - 1)
    sql_batches = list(state.get("sql_batches") or [])
    last_batch = sql_batches.pop() if sql_batches else []
    n_stmts = len(last_batch)
    step_sql = list(state.get("step_sql") or [])
    if n_stmts and len(step_sql) >= n_stmts:
        step_sql = step_sql[:-n_stmts]
    actual_engine_sql = list(state.get("actual_engine_sql") or [])
    if n_stmts and len(actual_engine_sql) >= n_stmts:
        actual_engine_sql = actual_engine_sql[:-n_stmts]
    preview = dict(state.get("read_preview") or {})
    rsets = list(preview.get("result_sets") or [])
    if rsets:
        rsets.pop()
    preview["result_sets"] = rsets
    if not rsets:
        preview = None
    stage_bindings = [
        b for b in (state.get("stage_bindings") or [])
        if int(b.get("step_index", -1)) < step_index
    ]
    from agent.failures import build_failure_updates, merge_rejected_sql

    fail_upd = build_failure_updates(
        state,
        stage="review_result",
        error=retry_reason,
        last_sql=last_batch,
        checker_verdict="retry",
        repairable=True,
    )
    return {
        "step_index": step_index,
        "sql_batches": sql_batches,
        "step_sql": step_sql,
        "actual_engine_sql": actual_engine_sql,
        "read_preview": preview,
        "stage_bindings": stage_bindings,
        "last_error": retry_reason,
        "rejected_sql": merge_rejected_sql(state, last_batch),
        "failure_outcome": fail_upd["failure_outcome"],
        "critic_rounds": int(state.get("critic_rounds") or 0) + 1,
    }


def review_result(state: dict) -> dict:
    """LangGraph node: review executed read preview after sandbox_run, rolling back cleanly on retry."""
    if state.get("intent") != "data_question" or int(state.get("critic_rounds") or 0) >= 1:
        return {"result_review": {"verdict": "accept", "checks": [], "retry_reason": ""}}

    preview = state.get("read_preview") or {}
    rsets = preview.get("result_sets") or []
    if not rsets:
        return {"result_review": {"verdict": "accept", "checks": [], "retry_reason": ""}}

    latest = rsets[-1]
    plan = state.get("plan") or []
    prev_idx = max(0, int(state.get("step_index") or 1) - 1)
    step = plan[prev_idx] if prev_idx < len(plan) else {}
    entity = step.get("target_entity") or state.get("requested_entity")
    schema = state.get("live_schema") or state.get("schema") or {}
    entity_rows = (schema.get(entity) or {}).get("row_count") if entity else None

    rows = latest.get("rows") or []
    isolation = None
    if (
        len(rows) == 0
        and (entity_rows is None or entity_rows > 0)
        and not state.get("federated_dbs")
        and latest.get("sql")
    ):
        backend_name = state.get("backend", "sqlite")
        if backend_name == "sqlite":
            db_path = Path(state["sandbox_path"]) if state.get("sandbox_path") else (
                manager.database_path(state["target_db"]) if state.get("target_db") else None
            )
            if db_path and db_path.exists():
                isolation = isolate_empty_filters(db_path, latest["sql"], schema)
        elif backend_name == "postgres" and state.get("target_db"):
            isolation = isolate_empty_filters_remote(get_backend("postgres"), state["target_db"], latest["sql"], schema)

    key_cols = [
        str(g["column"])
        for g in (step.get("group_by") or [])
        if isinstance(g, dict) and g.get("column")
    ] or None
    review = evaluate_result_deterministically(
        rows=rows,
        columns=latest.get("columns") or [],
        expected_entity=entity,
        expected_grain=step.get("expected_grain"),
        entity_row_count=entity_rows,
        limit=step.get("limit"),
        truncated=bool(latest.get("truncated")),
        filter_isolation=isolation,
        key_columns=key_cols,
    )
    if review.verdict == "retry":
        return {**rollback_sandbox_step(state, review.retry_reason), "result_review": review.model_dump()}
    return {"result_review": review.model_dump(), "last_error": None}
