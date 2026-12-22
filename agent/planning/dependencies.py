"""Typed multi-stage dependency validation and binding resolution."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.evidence import executed_sql, extract_result_bindings

UNBOUND_INTERMEDIATE_REF_RE = re.compile(
    r"\b(?:from\s+step\s+\d+|previous\s+step|prior\s+step|step\s+\d+(?:'s)?\s+(?:result|output|winner|value)|"
    r"found\s+in\s+step\s+\d+|the\s+winning\s+\w+|that\s+(?:winning|selected|identified|top)\s+\w+|"
    r"from\s+(?:the\s+)?(?:previous|earlier|first|prior)\s+step|"
    r"for\s+(?:that|those|each\s+of\s+(?:those|the))\s+(?:actor|director|movie|result|row|record|item|entity)|"
    r"using\s+(?:step\s+\d+|the\s+above)\s+results?)\b",
    re.IGNORECASE,
)


class StageEdge(BaseModel):
    """Verified producer-to-consumer edge between two read stages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_step_id: int = Field(ge=0)
    to_step_id: int = Field(ge=1)
    source_run_id: str = ""
    source_name: str = ""
    column: str = ""
    role: str = ""
    value_type: Literal["", "scalar", "entity_id", "row_set"] = ""
    resolved_table: str = ""


def _available_verified_runs(state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(state, dict):
        return {}
    runs: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for key in ("subrequest_results", "run_history"):
        candidates.extend(r for r in (state.get(key) or []) if isinstance(r, dict))
    if isinstance(state.get("last_successful_run"), dict):
        candidates.append(state["last_successful_run"])
    for item in candidates:
        parts = item.get("subrequests") or [item]
        for part in parts:
            if not isinstance(part, dict):
                continue
            run_id = str(part.get("run_id") or "").strip()
            if run_id and executed_sql(part):
                runs[run_id] = part
    return runs


def find_referenced_run(ref: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any] | None:
    run_id = str(ref.get("source_run_id") or "").strip()
    if not run_id:
        return None
    return _available_verified_runs(state).get(run_id)


def find_stage_binding(ref: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(state, dict):
        return None
    ref_id = ref.get("source_step_id")
    ref_name = str(ref.get("source_name") or "").strip()
    for entry in reversed(list(state.get("stage_bindings") or [])):
        if not isinstance(entry, dict):
            continue
        if ref_id is not None and entry.get("step_id") != ref_id:
            continue
        if ref_name and str(entry.get("result_name") or "").strip() != ref_name:
            continue
        if ref_id is not None or ref_name:
            return entry
    return None


def _binding_from_run(run_rec: dict[str, Any]) -> dict[str, Any]:
    bindings = run_rec.get("result_bindings")
    if isinstance(bindings, dict) and bindings:
        return bindings
    return extract_result_bindings(run_rec) or {}


def _check_binding_compatibility(
    ref: dict[str, Any],
    binding: dict[str, Any],
    result_set: dict[str, Any] | None = None,
    *,
    label: str,
) -> str | None:
    columns = list(binding.get("columns") or (result_set or {}).get("columns") or [])
    rows = list((result_set or {}).get("rows") or binding.get("sample_rows") or [])
    roles = binding.get("roles") if isinstance(binding.get("roles"), dict) else {}
    req_role = str(ref.get("role") or "").strip().casefold()
    req_col = str(ref.get("column") or "").strip().casefold()
    req_type = str(ref.get("value_type") or "").strip()

    if req_role and roles:
        role_keys = {k.casefold(): v for k, v in roles.items()}
        matched_role = role_keys.get(req_role)
        if matched_role is None:
            typed_matches = [
                rv for rv in role_keys.values()
                if isinstance(rv, dict) and str(rv.get("value_type") or "").strip().casefold() == req_role
            ]
            if req_col and len(typed_matches) > 1:
                col_matches = [
                    rv for rv in typed_matches
                    if any(str(c).casefold() == req_col for c in (rv.get("columns") or ()))
                ]
                if col_matches:
                    typed_matches = col_matches
            if len(typed_matches) == 1:
                matched_role = typed_matches[0]
        if matched_role is None:
            return f"Result reference role `{ref.get('role')}` is missing from {label}."
        if req_col:
            role_cols = {str(c).casefold() for c in (matched_role.get("columns") or [])}
            all_cols = {str(c).casefold() for c in columns}
            if req_col not in role_cols and req_col not in all_cols:
                return f"Result reference column `{ref.get('column')}` is missing from {label}."
    elif req_col and columns:
        all_cols = {str(c).casefold() for c in columns}
        if req_col not in all_cols:
            return f"Result reference column `{ref.get('column')}` is missing from {label}."

    if req_type == "scalar":
        row_count = binding.get("row_count")
        if columns and len(columns) != 1 and not (req_col or req_role):
            return f"Scalar result reference requires 1 column from {label}, found {len(columns)}."
        if row_count is not None and row_count > 1:
            return f"Scalar result reference requires at most 1 row from {label}, found {row_count}."
        if rows and len(rows) > 1 and not binding.get("truncated"):
            return f"Scalar result reference requires at most 1 row from {label}."
    return None


def validate_stage_dependencies(
    plan: list[dict[str, Any]],
    state: dict[str, Any] | None = None,
    *,
    visible_schema: dict[str, Any] | None = None,
    require_known_run_id: bool = True,
) -> tuple[list[StageEdge], str | None]:
    """Validate stage dependency edges, DAG ordering, run bindings, and slot types."""
    del visible_schema
    if not plan:
        return [], None
    sql_indices = [idx for idx, step in enumerate(plan) if step.get("kind") == "sql"]
    if not sql_indices:
        return [], None

    edges: list[StageEdge] = []
    first_sql = sql_indices[0]
    seen_ids: set[int] = set()
    for idx in sql_indices:
        step = plan[idx]
        step_id = step.get("id")
        if step_id is not None:
            try:
                sid_int = int(step_id)
            except (TypeError, ValueError):
                return [], f"Step at index {idx} has an invalid numeric step id `{step_id}`."
            if sid_int in seen_ids:
                return [], f"Duplicate SQL step id `{sid_int}` in multi-stage plan."
            seen_ids.add(sid_int)

        if step.get("verified_read_sql"):
            continue

        ref = step.get("result_ref")
        if isinstance(ref, dict):
            ref_id = ref.get("source_step_id")
            ref_name = str(ref.get("source_name") or "").strip()
            ref_run = str(ref.get("source_run_id") or "").strip()
            if (
                ref_id is None and not ref_name and not ref_run
                and (idx == first_sql or not any(str(ref.get(k) or "").strip() for k in ("column", "role", "value_type")))
            ):
                step["result_ref"] = None
                continue
            if ref_run and (ref_id is not None or ref_name):
                return [], f"Step {step_id or idx + 1} mixes `source_run_id` with an in-plan producer reference."

            if ref_run:
                if require_known_run_id:
                    run_rec = find_referenced_run(ref, state)
                    if not run_rec:
                        return [], f"Referenced `source_run_id` `{ref_run}` does not match any verified run."
                    if state and not state.get("federated_dbs"):
                        state_db = state.get("target_db") or state.get("active_db")
                        run_db = run_rec.get("resolved_source") or run_rec.get("database")
                        if state_db and run_db and state_db != run_db:
                            return [], f"Referenced run `{ref_run}` belongs to `{run_db}`, not `{state_db}`."
                        state_fp = str(state.get("db_fingerprint") or "").strip()
                        run_fp = str(run_rec.get("db_fingerprint") or "").strip()
                        if state_fp and run_fp and state_fp != run_fp:
                            return [], f"Referenced run `{ref_run}` does not match the current database snapshot."
                    binding = _binding_from_run(run_rec)
                    rsets = list(run_rec.get("result_sets") or [])
                    rs = rsets[0] if len(rsets) == 1 else None
                    if binding or rs:
                        compat_err = _check_binding_compatibility(ref, binding, rs, label=f"run `{ref_run}`")
                        if compat_err:
                            return [], compat_err
                edges.append(
                    StageEdge(
                        from_step_id=0,
                        to_step_id=int(step_id or (idx + 1)),
                        source_run_id=ref_run,
                        column=str(ref.get("column") or ""),
                        role=str(ref.get("role") or ""),
                        value_type=str(ref.get("value_type") or ""),
                    )
                )
                continue

            prior_sql = [s for s in plan[:idx] if s.get("kind") == "sql"]
            by_id = [s for s in prior_sql if ref_id is not None and s.get("id") == ref_id]
            by_name = [s for s in prior_sql if ref_name and str(s.get("result_name") or "").strip() == ref_name]
            if ref_id is not None and not by_id:
                return [], f"Step {step_id or idx + 1} references unknown or future `source_step_id` `{ref_id}`."
            if ref_name and not by_name:
                return [], f"Step {step_id or idx + 1} references unknown or future `source_name` `{ref_name}`."
            if len(by_name) > 1:
                return [], f"Multiple prior steps share `result_name` `{ref_name}`."
            producer: dict[str, Any] | None = by_id[0] if by_id else (by_name[0] if by_name else None)
            if producer is None:
                return [], f"Step {step_id or idx + 1} has an empty `result_ref`."
            if by_id and by_name and by_id[0] is not by_name[0]:
                return [], (
                    f"Step {step_id or idx + 1} has conflicting `source_step_id` `{ref_id}` "
                    f"and `source_name` `{ref_name}`."
                )
            if producer.get("write_actions"):
                return [], "Consumer read step cannot depend on a write step."

            to_id = int(step_id or (idx + 1))
            from_id = int(producer.get("id") or 1)
            if from_id == to_id:
                return [], f"Self-referencing `result_ref` on step `{to_id}`."

            # If producer already executed (has stage_bindings entry), verify slot types strictly.
            if stage_entry := find_stage_binding(ref, state):
                binding = stage_entry.get("bindings") or {}
                compat_err = _check_binding_compatibility(ref, binding, stage_entry, label=f"step `{from_id}`")
                if compat_err:
                    return [], compat_err

            edges.append(
                StageEdge(
                    from_step_id=from_id,
                    to_step_id=to_id,
                    source_name=ref_name or str(producer.get("result_name") or ""),
                    column=str(ref.get("column") or ""),
                    role=str(ref.get("role") or ""),
                    value_type=str(ref.get("value_type") or ""),
                    resolved_table=str(producer.get("target_entity") or ""),
                )
            )
            continue

        desc = step.get("description") or ""
        if idx > first_sql and UNBOUND_INTERMEDIATE_REF_RE.search(desc):
            return [], "Dependent multi-step reads require a single combined CTE/subquery step or a bound producer."

    return edges, None


def build_stage_edges(plan: list[dict[str, Any]], state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    edges, err = validate_stage_dependencies(plan, state)
    return [] if err else [edge.model_dump() for edge in edges]


def validate_runtime_stage_binding(step: dict[str, Any], state: dict[str, Any] | None) -> tuple[bool, str | None]:
    """Verify runtime producer output exists and matches consumer ResultRef before execution."""
    ref = step.get("result_ref")
    if not isinstance(ref, dict) or not any(
        ref.get(k) is not None and str(ref.get(k)).strip() != ""
        for k in ("source_step_id", "source_name", "source_run_id", "column", "role", "value_type")
    ):
        return True, None
    ref_run = str(ref.get("source_run_id") or "").strip()
    if ref_run:
        run_rec = find_referenced_run(ref, state)
        if not run_rec:
            return False, f"Referenced `source_run_id` `{ref_run}` is not available as a verified run."
        binding = _binding_from_run(run_rec)
        rsets = list(run_rec.get("result_sets") or [])
        rs = rsets[0] if len(rsets) == 1 else None
        if binding or rs:
            err = _check_binding_compatibility(ref, binding, rs, label=f"run `{ref_run}`")
            if err:
                return False, err
        return True, None

    stage_entry = find_stage_binding(ref, state)
    if not stage_entry:
        label = ref.get("source_name") or ref.get("source_step_id") or "prior step"
        return False, f"Missing executed stage binding for referenced producer `{label}`."
    err = _check_binding_compatibility(
        ref,
        stage_entry.get("bindings") or {},
        stage_entry,
        label=f"stage `{stage_entry.get('result_name') or stage_entry.get('step_id')}`",
    )
    if err:
        return False, err
    return True, None


def assign_read_requirements_to_steps(
    plan: list[dict[str, Any]],
    requirements: list[Any],
    visible_schema: dict[str, Any],
    quotes: list[str],
    schema_binding_fn: Any,
) -> tuple[bool, str | None]:
    """Ground read_requirements onto single or validly chained multi-stage SQL steps."""
    if not plan or any(step.get("kind") != "sql" or step.get("write_actions") for step in plan):
        return False, "The checked requirements need read-only SQL steps."

    grounded: list[dict[str, Any]] = []
    for req in requirements:
        quote = req.quote if hasattr(req, "quote") else req.get("quote", "")
        if not any(quote.casefold() in text.casefold() for text in quotes):
            continue
        req_cols = req.columns if hasattr(req, "columns") else (req.get("columns") or [])
        columns = []
        for col in req_cols:
            col_dict = col.model_dump() if hasattr(col, "model_dump") else dict(col)
            binding = schema_binding_fn(col_dict, visible_schema, allow_table_rows=True)
            if binding is None:
                return False, (
                    "A proposed requirement refers to a column outside the inspected schema: "
                    f"{col_dict.get('table')}.{col_dict.get('column')}."
                )
            columns.append(binding)
        req_dict = req.model_dump() if hasattr(req, "model_dump") else dict(req)
        req_dict["columns"] = columns
        grounded.append(req_dict)

    if len(plan) > 1 and grounded:
        edges = [step for step in plan[1:] if isinstance(step.get("result_ref"), dict) or step.get("verified_read_sql")]
        if not edges:
            return False, "Multi-step checked requirements require an explicit bound dependency edge."

    if len(plan) == 1:
        plan[0]["read_requirements"] = grounded
        return True, None

    # Assign each grounded requirement to the matching step(s) by table references (defaulting to final step).
    per_step: list[list[dict[str, Any]]] = [[] for _ in plan]
    for req_dict in grounded:
        req_tables = {c["table"] for c in req_dict.get("columns") or [] if isinstance(c, dict) and c.get("table")}
        matched = False
        for idx, step in enumerate(plan):
            step_tables = set()
            if step.get("target_entity"):
                step_tables.add(step["target_entity"])
            for field in ("predicates", "aggregates", "group_by", "order_by"):
                for item in step.get(field) or []:
                    if isinstance(item, dict) and item.get("table"):
                        step_tables.add(item["table"])
            if req_tables & step_tables:
                per_step[idx].append(req_dict)
                matched = True
        if not matched:
            per_step[-1].append(req_dict)
    for idx, items in enumerate(per_step):
        if items:
            plan[idx]["read_requirements"] = items
    return True, None
