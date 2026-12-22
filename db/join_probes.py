"""Schema-driven, SQLGlot-compiled read-only probes for join candidates, multiplicity, and grain.

Implements the deterministic inspection engine from docs/QUARRY_INTELLIGENT_ROUTER_DESIGN.md.
Zero hardcoding of table names, column names, or domains. All identifiers are quoted via SQLGlot
against the inspected live schema.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Literal

from sqlglot import exp

JoinType = Literal["inner", "left", "right", "full", "cross"]

_INT_TYPES = ("int", "serial", "bigint", "smallint", "tinyint", "mediumint")
_NUM_TYPES = _INT_TYPES + ("real", "float", "double", "numeric", "decimal", "number")
_STR_TYPES = ("char", "text", "varchar", "clob", "string", "uuid")
_DATE_TYPES = ("date", "time", "timestamp")


class ProbeError(ValueError):
    """Raised when a requested inspection probe is invalid or unsupported."""


def _type_family(raw_type: str | None) -> str:
    low = (raw_type or "").strip().lower()
    if not low:
        return "any"
    if any(t in low for t in _INT_TYPES):
        return "integer"
    if any(t in low for t in _NUM_TYPES):
        return "numeric"
    if any(t in low for t in _DATE_TYPES):
        return "temporal"
    if any(t in low for t in _STR_TYPES):
        return "text"
    if "bool" in low:
        return "boolean"
    return "other"


def _types_compatible(type_a: str | None, type_b: str | None) -> Literal["exact", "compatible", "mismatch", "unknown"]:
    fa, fb = _type_family(type_a), _type_family(type_b)
    if fa == "any" or fb == "any":
        return "unknown"
    if fa == fb:
        return "exact"
    if {fa, fb} == {"integer", "numeric"}:
        return "compatible"
    return "mismatch"


def _col_map(schema: dict, table: str) -> dict[str, dict]:
    meta = (schema or {}).get(table)
    if not meta or meta.get("kind") == "index":
        raise ProbeError(f"Table `{table}` is not available in the inspected schema.")
    return {c["name"]: c for c in (meta.get("columns") or []) if c.get("name")}


def _unique_key_sets(schema: dict, table: str) -> set[tuple[str, ...]]:
    meta = (schema or {}).get(table) or {}
    cols = meta.get("columns") or []
    pk_cols = [c for c in cols if c.get("pk")]
    pk_cols.sort(key=lambda c: int(c.get("pk") or 0))
    uniques: set[tuple[str, ...]] = set()
    if pk_cols:
        uniques.add(tuple(c["name"].casefold() for c in pk_cols))
    for uq in meta.get("unique_indexes") or []:
        if isinstance(uq, (list, tuple)) and uq:
            uniques.add(tuple(str(c).casefold() for c in uq))
    return uniques


def _is_unique_subset(uniques: set[tuple[str, ...]], cols: list[str]) -> bool:
    if not cols:
        return False
    col_set = {c.casefold() for c in cols}
    return any(set(uq).issubset(col_set) for uq in uniques)


def inspect_join_candidates(
    left: str,
    right: str,
    schema: dict,
    *,
    schema_generation: str | None = None,
) -> dict[str, Any]:
    """Return declared FKs, multi-hop paths, type-compatible common columns, and conflicts."""
    left_cols = _col_map(schema, left)
    right_cols = _col_map(schema, right)
    left_uniques = _unique_key_sets(schema, left)
    right_uniques = _unique_key_sets(schema, right)

    common_columns: list[dict[str, Any]] = []
    right_by_fold = {name.casefold(): name for name in right_cols}
    for lname, lmeta in left_cols.items():
        rname = right_by_fold.get(lname.casefold())
        if not rname:
            continue
        rmeta = right_cols[rname]
        compat = _types_compatible(lmeta.get("type"), rmeta.get("type"))
        common_columns.append({
            "left": lname,
            "right": rname,
            "left_type": lmeta.get("type") or "",
            "right_type": rmeta.get("type") or "",
            "type_compatibility": compat,
            "left_nullable": not bool(lmeta.get("not_null") or lmeta.get("pk")),
            "right_nullable": not bool(rmeta.get("not_null") or rmeta.get("pk")),
        })

    edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[tuple[str, str], ...]] = set()

    def _add_fk_edges(src_tbl: str, dst_tbl: str, *, reversed_dir: bool) -> None:
        meta = schema.get(src_tbl) or {}
        grouped: dict[Any, list[dict]] = {}
        for fk in meta.get("foreign_keys") or []:
            if fk.get("table") == dst_tbl and fk.get("from"):
                grouped.setdefault(fk.get("id", 0), []).append(fk)
        for fk_rows in grouped.values():
            fk_rows.sort(key=lambda r: int(r.get("seq") or 0))
            pairs: list[tuple[str, str]] = []
            valid = True
            for fk in fk_rows:
                sc = fk.get("from")
                tc = fk.get("to")
                if not tc:
                    dst_pks = sorted(
                        (c for c in (schema.get(dst_tbl) or {}).get("columns", []) if c.get("pk")),
                        key=lambda c: int(c.get("pk") or 0),
                    )
                    tc = dst_pks[int(fk.get("seq") or 0)]["name"] if len(dst_pks) > int(fk.get("seq") or 0) else None
                if not sc or not tc:
                    valid = False
                    break
                pairs.append((tc, sc) if reversed_dir else (sc, tc))
            if not valid or not pairs:
                continue
            key_sig = tuple(sorted((a.casefold(), b.casefold()) for a, b in pairs))
            if key_sig in seen_pairs:
                continue
            seen_pairs.add(key_sig)
            l_key_cols = [a for a, _ in pairs]
            r_key_cols = [b for _, b in pairs]
            compat_vals = [
                _types_compatible(left_cols.get(a, {}).get("type"), right_cols.get(b, {}).get("type"))
                for a, b in pairs
            ]
            edges.append({
                "pairs": [[a, b] for a, b in pairs],
                "basis": "declared_fk",
                "direction": "right_to_left" if reversed_dir else "left_to_right",
                "left_unique": _is_unique_subset(left_uniques, l_key_cols),
                "right_unique": _is_unique_subset(right_uniques, r_key_cols),
                "nullable": any(
                    not (left_cols.get(a, {}).get("not_null") or left_cols.get(a, {}).get("pk"))
                    or not (right_cols.get(b, {}).get("not_null") or right_cols.get(b, {}).get("pk"))
                    for a, b in pairs
                ),
                "type_compatibility": "mismatch" if "mismatch" in compat_vals else (
                    "compatible" if "compatible" in compat_vals else ("exact" if all(v == "exact" for v in compat_vals) else "unknown")
                ),
                "path": [left, right],
            })

    if left != right:
        _add_fk_edges(left, right, reversed_dir=False)
        _add_fk_edges(right, left, reversed_dir=True)
    else:
        _add_fk_edges(left, right, reversed_dir=False)

    # Also surface compatible same-name column hypotheses (never promoted to declared FK!)
    for cc in common_columns:
        if cc["type_compatibility"] == "mismatch":
            continue
        key_sig = ((cc["left"].casefold(), cc["right"].casefold()),)
        if key_sig in seen_pairs:
            continue
        seen_pairs.add(key_sig)
        edges.append({
            "pairs": [[cc["left"], cc["right"]]],
            "basis": "name_hypothesis",
            "direction": "undirected",
            "left_unique": _is_unique_subset(left_uniques, [cc["left"]]),
            "right_unique": _is_unique_subset(right_uniques, [cc["right"]]),
            "nullable": cc["left_nullable"] or cc["right_nullable"],
            "type_compatibility": cc["type_compatibility"],
            "path": [left, right],
        })

    # Enumerate multi-hop declared FK paths (bidirectional BFS) if no direct declared FK exists
    declared_direct = [e for e in edges if e["basis"] == "declared_fk"]
    multi_hop_paths: list[list[str]] = []
    if not declared_direct and left != right:
        adj: dict[str, set[str]] = {}
        for tbl_name, meta in (schema or {}).items():
            if meta.get("kind") == "index":
                continue
            for fk in meta.get("foreign_keys") or []:
                dst = fk.get("table")
                if dst and dst in schema and dst != tbl_name:
                    adj.setdefault(tbl_name, set()).add(dst)
                    adj.setdefault(dst, set()).add(tbl_name)
        queue: deque[list[str]] = deque([[left]])
        while queue and len(multi_hop_paths) < 5:
            path = queue.popleft()
            if len(path) > 4:
                continue
            cur = path[-1]
            for nxt in sorted(adj.get(cur, ())):
                if nxt in path:
                    continue
                new_path = [*path, nxt]
                if nxt == right:
                    if len(new_path) > 2:
                        multi_hop_paths.append(new_path)
                elif len(new_path) <= 4:
                    queue.append(new_path)

    conflicts: list[str] = []
    for cc in common_columns:
        if cc["type_compatibility"] == "mismatch":
            conflicts.append(
                f"Column `{cc['left']}` has incompatible types ({cc['left_type']} vs {cc['right_type']})."
            )
    if len(declared_direct) > 1:
        conflicts.append(f"Multiple declared foreign keys connect `{left}` and `{right}`.")

    return {
        "left": left,
        "right": right,
        "schema_generation": schema_generation,
        "common_columns": common_columns,
        "edges": edges,
        "multi_hop_paths": multi_hop_paths[:5],
        "conflicts": conflicts,
    }


def _ident(name: str) -> exp.Identifier:
    return exp.to_identifier(name, quoted=True)


def _table_expr(name: str, alias: str | None = None, *, schema_name: str | None = None) -> exp.Table:
    tbl = exp.Table(
        this=_ident(name),
        db=_ident(schema_name) if schema_name else None,
        alias=exp.TableAlias(this=_ident(alias)) if alias else None,
    )
    return tbl


def _safe_alias(base: str, forbidden: set[str]) -> str:
    cand = base
    idx = 0
    while cand.casefold() in forbidden:
        idx += 1
        cand = f"{base}_{idx}"
    forbidden.add(cand.casefold())
    return cand


def _validate_pairs(left: str, right: str, key_pairs: list[tuple[str, str]], schema: dict) -> list[tuple[str, str]]:
    if not key_pairs:
        raise ProbeError("At least one join key column pair is required.")
    lcols = _col_map(schema, left)
    rcols = _col_map(schema, right)
    cleaned: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for lcol, rcol in key_pairs:
        if lcol not in lcols:
            raise ProbeError(f"Column `{lcol}` does not exist on `{left}`.")
        if rcol not in rcols:
            raise ProbeError(f"Column `{rcol}` does not exist on `{right}`.")
        compat = _types_compatible(lcols[lcol].get("type"), rcols[rcol].get("type"))
        if compat == "mismatch":
            raise ProbeError(
                f"Incompatible join key types: `{left}.{lcol}` ({lcols[lcol].get('type')}) vs "
                f"`{right}.{rcol}` ({rcols[rcol].get('type')})."
            )
        sig = (lcol.casefold(), rcol.casefold())
        if sig in seen:
            raise ProbeError(f"Duplicate join key pair: `{lcol}` = `{rcol}`.")
        seen.add(sig)
        cleaned.append((lcol, rcol))
    return cleaned


def compile_cross_count_sql(
    left: str,
    right: str,
    schema: dict,
    *,
    dialect: str = "sqlite",
    schema_name: str | None = None,
) -> str:
    """Compile a single read-only statement returning exact input row counts for CROSS JOIN."""
    _col_map(schema, left)
    _col_map(schema, right)
    left_arm = (
        exp.select(
            exp.alias_(exp.Literal.number(0), "tag"),
            exp.alias_(exp.Count(this=exp.Star()), "a"),
            exp.alias_(exp.Literal.number(0), "b"),
            exp.alias_(exp.Literal.number(0), "c"),
        )
        .from_(_table_expr(left, schema_name=schema_name))
    )
    right_arm = (
        exp.select(
            exp.Literal.number(1),
            exp.Count(this=exp.Star()),
            exp.Literal.number(0),
            exp.Literal.number(0),
        )
        .from_(_table_expr(right, schema_name=schema_name))
    )
    return exp.union(left_arm, right_arm, distinct=False).sql(dialect=dialect)


def compile_join_histogram_sql(
    left: str,
    right: str,
    key_pairs: list[tuple[str, str]],
    schema: dict,
    *,
    dialect: str = "sqlite",
    schema_name: str | None = None,
    max_histogram_rows: int = 128,
) -> str:
    """Build the 3-arm tagged frequency-histogram SQL via SQLGlot AST (zero string interpolation)."""
    pairs = _validate_pairs(left, right, key_pairs, schema)
    forbidden = {left.casefold(), right.casefold()} | {t.casefold() for t in schema}
    lf_name = _safe_alias("__q_lf", forbidden)
    rf_name = _safe_alias("__q_rf", forbidden)
    cnt_l = _safe_alias("__q_nl", forbidden)
    cnt_r = _safe_alias("__q_nr", forbidden)

    # Canonical synthetic key aliases (__q_k0, __q_k1, ...) handle differently named columns cleanly!
    key_aliases = [_safe_alias(f"__q_k{i}", forbidden) for i in range(len(pairs))]

    lf_selects = [exp.alias_(exp.column(lcol), ka, quoted=True) for (lcol, _), ka in zip(pairs, key_aliases)]
    lf_selects.append(exp.alias_(exp.Count(this=exp.Star()), cnt_l, quoted=True))
    lf_cte = (
        exp.select(*lf_selects)
        .from_(_table_expr(left, schema_name=schema_name))
        .group_by(*[exp.column(lcol, quoted=True) for lcol, _ in pairs])
    )

    rf_selects = [exp.alias_(exp.column(rcol), ka, quoted=True) for (_, rcol), ka in zip(pairs, key_aliases)]
    rf_selects.append(exp.alias_(exp.Count(this=exp.Star()), cnt_r, quoted=True))
    rf_cte = (
        exp.select(*rf_selects)
        .from_(_table_expr(right, schema_name=schema_name))
        .group_by(*[exp.column(rcol, quoted=True) for _, rcol in pairs])
    )

    def _valid_expr() -> exp.Expression:
        conds = [exp.Not(this=exp.Is(this=exp.column(ka, quoted=True), expression=exp.Null())) for ka in key_aliases]
        expr = conds[0]
        for c in conds[1:]:
            expr = exp.And(this=expr, expression=c)
        return expr

    valid_l = _valid_expr()
    valid_r = _valid_expr()

    arm0 = (
        exp.select(
            exp.alias_(exp.Literal.number(0), "tag"),
            exp.alias_(exp.Coalesce(this=exp.Sum(this=exp.column(cnt_l, quoted=True)), expressions=[exp.Literal.number(0)]), "a"),
            exp.alias_(exp.Count(this=exp.Case(ifs=[exp.If(this=valid_l, true=exp.Literal.number(1))])), "b"),
            exp.alias_(
                exp.Coalesce(
                    this=exp.Sum(this=exp.Case(ifs=[exp.If(this=valid_l, true=exp.Literal.number(0))], default=exp.column(cnt_l, quoted=True))),
                    expressions=[exp.Literal.number(0)],
                ),
                "c",
            ),
        )
        .from_(_table_expr(lf_name))
    )
    arm1 = (
        exp.select(
            exp.Literal.number(1),
            exp.Coalesce(this=exp.Sum(this=exp.column(cnt_r, quoted=True)), expressions=[exp.Literal.number(0)]),
            exp.Count(this=exp.Case(ifs=[exp.If(this=valid_r, true=exp.Literal.number(1))])),
            exp.Coalesce(
                this=exp.Sum(this=exp.Case(ifs=[exp.If(this=valid_r, true=exp.Literal.number(0))], default=exp.column(cnt_r, quoted=True))),
                expressions=[exp.Literal.number(0)],
            ),
        )
        .from_(_table_expr(rf_name))
    )

    on_conds = [
        exp.EQ(
            this=exp.column(ka, table=lf_name, quoted=True),
            expression=exp.column(ka, table=rf_name, quoted=True),
        )
        for ka in key_aliases
    ]
    on_expr = on_conds[0]
    for cond in on_conds[1:]:
        on_expr = exp.And(this=on_expr, expression=cond)

    arm2 = (
        exp.select(
            exp.Literal.number(2),
            exp.column(cnt_l, table=lf_name, quoted=True),
            exp.column(cnt_r, table=rf_name, quoted=True),
            exp.Count(this=exp.Star()),
        )
        .from_(_table_expr(lf_name))
        .join(_table_expr(rf_name), on=on_expr, kind="INNER")
        .group_by(
            exp.column(cnt_l, table=lf_name, quoted=True),
            exp.column(cnt_r, table=rf_name, quoted=True),
        )
    )

    query = (
        exp.union(exp.union(arm0, arm1, distinct=False), arm2, distinct=False)
        .with_(lf_name, as_=lf_cte)
        .with_(rf_name, as_=rf_cte)
    )
    if max_histogram_rows and max_histogram_rows > 0:
        query = query.limit(int(max_histogram_rows) + 1)
    return query.sql(dialect=dialect)


def _as_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, str)):
        if hasattr(val, "__int__") and not isinstance(val, float):
            val = int(val)
        else:
            raise ProbeError(f"Invalid non-integer {label}: {val!r}")
    if isinstance(val, str):
        if not val.strip().isdigit():
            raise ProbeError(f"Invalid numeric {label}: {val!r}")
        val = int(val.strip())
    if val < 0:
        raise ProbeError(f"Negative {label}: {val}")
    return int(val)


def reduce_join_histogram(
    rows: list[tuple[Any, Any, Any, Any]] | list[list[Any]],
    *,
    join_type: JoinType = "left",
    max_histogram_rows: int = 128,
) -> dict[str, Any]:
    """Reduce tagged histogram rows with exact Python integer arithmetic and strict invariant checks."""
    if max_histogram_rows and len(rows) > max_histogram_rows:
        return {
            "status": "truncated",
            "precision": "unavailable",
            "join_type": join_type,
            "reason": f"Frequency histogram exceeded the {max_histogram_rows}-row safety cap.",
        }
    totals: dict[int, tuple[int, int, int]] = {}
    seen_freqs: set[tuple[int, int]] = set()
    inner = matched_l = matched_r = shared = many_many = 0
    rep_l_rows = rep_r_rows = 0
    max_matches_l = max_matches_r = 0

    for raw in rows:
        if len(raw) != 4:
            raise ProbeError("Histogram row must contain exactly 4 columns (tag, a, b, c).")
        tag = _as_nonneg_int(raw[0], "tag")
        a = _as_nonneg_int(raw[1], "a")
        b = _as_nonneg_int(raw[2], "b")
        c = _as_nonneg_int(raw[3], "c")
        if tag in (0, 1):
            if tag in totals:
                raise ProbeError(f"Duplicate total row for tag {tag}.")
            totals[tag] = (a, b, c)
        elif tag == 2:
            if min(a, b, c) <= 0:
                raise ProbeError("Histogram frequency rows must have strictly positive counts.")
            if (a, b) in seen_freqs:
                raise ProbeError(f"Duplicate frequency bucket ({a}, {b}).")
            seen_freqs.add((a, b))
            inner += a * b * c
            matched_l += a * c
            matched_r += b * c
            shared += c
            if b > 1:
                rep_l_rows += a * c
            if a > 1:
                rep_r_rows += b * c
            if a > 1 and b > 1:
                many_many += c
            if b > max_matches_l:
                max_matches_l = b
            if a > max_matches_r:
                max_matches_r = a
        else:
            raise ProbeError(f"Unexpected histogram tag: {tag}")

    if 0 not in totals or 1 not in totals:
        raise ProbeError("Incomplete histogram: missing tag 0 or tag 1 totals.")

    l_rows, l_keys, l_null = totals[0]
    r_rows, r_keys, r_null = totals[1]
    if join_type == "cross":
        result_rows = l_rows * r_rows
        return {
            "status": "ok",
            "precision": "exact",
            "join_type": "cross",
            "input_rows": {"left": l_rows, "right": r_rows},
            "result_rows": result_rows,
            "all_join_counts": {"cross": result_rows},
            "matched_rows": None,
            "unmatched_rows": None,
            "unmatched_nonnull_keys": None,
            "null_key_rows": None,
            "repeated_match_keys": None,
            "many_many_keys": None,
            "max_matches_per_row": {"left": r_rows, "right": l_rows},
            "fanout": None,
            "bounds": {"cross": [result_rows, result_rows]},
        }

    ul = l_rows - matched_l
    ur = r_rows - matched_r
    if ul < 0 or ur < 0 or inner > l_rows * r_rows:
        raise ProbeError("Inconsistent histogram totals detected.")
    if l_keys < shared or r_keys < shared:
        raise ProbeError("Shared key count exceeds distinct non-null keys on one side.")

    counts = {
        "inner": inner,
        "left": inner + ul,
        "right": inner + ur,
        "full": inner + ul + ur,
        "cross": l_rows * r_rows,
    }
    bounds = {
        "inner": [0, l_rows * r_rows],
        "left": [l_rows, l_rows * max(1, r_rows)],
        "right": [r_rows, r_rows * max(1, l_rows)],
        "full": [max(l_rows, r_rows), l_rows * r_rows + l_rows + r_rows],
        "cross": [l_rows * r_rows, l_rows * r_rows],
    }
    return {
        "status": "ok",
        "precision": "exact",
        "join_type": join_type,
        "input_rows": {"left": l_rows, "right": r_rows},
        "matched_rows": {"left": matched_l, "right": matched_r},
        "result_rows": counts[join_type],
        "all_join_counts": counts,
        "unmatched_rows": {"left": ul, "right": ur},
        "unmatched_nonnull_keys": {"left": l_keys - shared, "right": r_keys - shared},
        "null_key_rows": {"left": l_null, "right": r_null},
        "shared_keys": shared,
        "repeated_match_rows": {"left": rep_l_rows, "right": rep_r_rows},
        "many_many_keys": many_many,
        "max_matches_per_row": {"left": max_matches_l, "right": max_matches_r},
        "fanout": {
            "left": round(inner / matched_l, 4) if matched_l > 0 else None,
            "right": round(inner / matched_r, 4) if matched_r > 0 else None,
            "left_output_ratio": round(counts["left"] / l_rows, 4) if l_rows > 0 else None,
        },
        "bounds": bounds,
    }


def compile_grain_example_sql(
    table: str,
    key_cols: list[str],
    value_col: str,
    schema: dict,
    *,
    mode: Literal["example", "most_distinct"] = "example",
    limit: int = 128,
    dialect: str = "sqlite",
    schema_name: str | None = None,
) -> str:
    """Compile a guarded SQL query explaining why a key has multiple values/timestamps."""
    cols = _col_map(schema, table)
    if not key_cols:
        raise ProbeError("At least one key column is required.")
    for kc in key_cols:
        if kc not in cols:
            raise ProbeError(f"Column `{kc}` does not exist on `{table}`.")
    if value_col not in cols:
        raise ProbeError(f"Column `{value_col}` does not exist on `{table}`.")

    if mode == "most_distinct":
        selects = [exp.column(kc, quoted=True) for kc in key_cols]
        selects.extend([
            exp.alias_(exp.Count(this=exp.Distinct(expressions=[exp.column(value_col, quoted=True)])), "distinct_values"),
            exp.alias_(exp.Count(this=exp.Star()), "total_rows"),
            exp.alias_(exp.Min(this=exp.column(value_col, quoted=True)), "min_value"),
            exp.alias_(exp.Max(this=exp.column(value_col, quoted=True)), "max_value"),
        ])
        valid = exp.Not(this=exp.Is(this=exp.column(value_col, quoted=True), expression=exp.Null()))
        for kc in key_cols:
            valid = exp.And(
                this=valid,
                expression=exp.Not(this=exp.Is(this=exp.column(kc, quoted=True), expression=exp.Null())),
            )
        q = (
            exp.select(*selects)
            .from_(_table_expr(table, schema_name=schema_name))
            .where(valid)
            .group_by(*[exp.column(kc, quoted=True) for kc in key_cols])
            .having(exp.GT(this=exp.Count(this=exp.Distinct(expressions=[exp.column(value_col, quoted=True)])), expression=exp.Literal.number(1)))
            .order_by(
                exp.Ordered(this=exp.column("distinct_values"), desc=True),
                *[exp.Ordered(this=exp.column(kc, quoted=True), desc=False) for kc in key_cols],
            )
            .limit(max(1, min(int(limit), 10)))
        )
        return q.sql(dialect=dialect)

    selects = [exp.column(kc, quoted=True) for kc in key_cols] + [exp.column(value_col, quoted=True)]
    valid = exp.Not(this=exp.Is(this=exp.column(value_col, quoted=True), expression=exp.Null()))
    for kc in key_cols:
        valid = exp.And(
            this=valid,
            expression=exp.Not(this=exp.Is(this=exp.column(kc, quoted=True), expression=exp.Null())),
        )
    return (
        exp.select(*selects)
        .from_(_table_expr(table, schema_name=schema_name))
        .where(valid)
        .limit(max(2, min(int(limit), 128)))
        .sql(dialect=dialect)
    )
