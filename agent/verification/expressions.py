"""AST-level verification for requested period/decade bucketing and scoped conditional metrics."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

_UNRESOLVED = object()

_PERIOD_REQUEST_RE = re.compile(
    r"\b(?P<period>decade\w*|centur(?:y|ies)|(?P<num>\d+)[- ]year\s+(?:bucket|bin|interval|band)\w*)\b",
    re.I,
)
_GROUPED_PERIOD_HINT_RE = re.compile(
    r"\b(?:by|per|each|every|across)\s+(?:\w+\s+){0,2}(?:decade\w*|centur(?:y|ies)|bucket\w*|bin\w*|interval\w*)\b",
    re.I,
)


class PeriodBucket(BaseModel):
    """Expected bucketed period interval constraint on a numeric/year attribute."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    table: str
    column: str
    width: int = Field(default=10, ge=2)
    granularity: Literal["decade", "century", "bucket"] = "decade"


def _requested_period_spec(request: str) -> tuple[Literal["decade", "century", "bucket"], int] | None:
    text = str(request or "")
    if not _GROUPED_PERIOD_HINT_RE.search(text):
        # Also allow explicit "year_decade" / "decade" grouping when "group" appears nearby
        if not (re.search(r"\bgroup(?:ed)?\b", text, re.I) and _PERIOD_REQUEST_RE.search(text)):
            return None
    m = _PERIOD_REQUEST_RE.search(text)
    if not m:
        return None
    word = m.group("period").casefold()
    if m.group("num"):
        width = int(m.group("num"))
        return ("bucket", width) if width >= 2 else None
    if word.startswith("centur"):
        return ("century", 100)
    return ("decade", 10)


def _walk_in_scope(node: exp.Expression | None):
    if node is None:
        return
    yield node
    for child in node.iter_expressions():
        if isinstance(child, (exp.Select, exp.Subquery, exp.CTE)):
            continue
        yield from _walk_in_scope(child)


def _eval_bucket_ast(
    node: exp.Expression | None,
    target_col: tuple[str, str],
    scope: Scope,
    schema: dict[str, Any],
    sample_val: int,
    column_owner_fn: Any,
    derived_expressions_fn: Any,
    seen: frozenset[Any] = frozenset(),
) -> Any:
    """Safely evaluate a scalar SQL expression at a synthetic integer year probe value."""
    if node is None or scope in seen:
        return _UNRESOLVED
    node = node.unnest()
    if isinstance(node, exp.Paren):
        return _eval_bucket_ast(
            node.this, target_col, scope, schema, sample_val, column_owner_fn, derived_expressions_fn, seen
        )
    if isinstance(node, exp.Column):
        owner = column_owner_fn(scope, node, schema)
        if owner is not None:
            if (owner[0].casefold(), owner[1].casefold()) == (target_col[0].casefold(), target_col[1].casefold()):
                return sample_val
            return _UNRESOLVED
        for src_scope, projection, visited in derived_expressions_fn(scope, node, seen):
            val = _eval_bucket_ast(
                projection, target_col, src_scope, schema, sample_val,
                column_owner_fn, derived_expressions_fn, visited - {src_scope},
            )
            if val is not _UNRESOLVED:
                return val
        return _UNRESOLVED
    if isinstance(node, exp.Literal):
        raw = str(node.this)
        if node.is_int:
            try:
                return int(raw)
            except ValueError:
                return _UNRESOLVED
        if node.is_number:
            try:
                return float(raw)
            except ValueError:
                return _UNRESOLVED
        return raw
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Neg):
        v = _eval_bucket_ast(
            node.this, target_col, scope, schema, sample_val, column_owner_fn, derived_expressions_fn, seen
        )
        return _UNRESOLVED if v is _UNRESOLVED or v is None else -v

    def _ev(sub: exp.Expression | None) -> Any:
        return _eval_bucket_ast(
            sub, target_col, scope, schema, sample_val, column_owner_fn, derived_expressions_fn, seen
        )

    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.IntDiv, exp.Mod)):
        a, b = _ev(node.this), _ev(node.expression)
        if a is _UNRESOLVED or b is _UNRESOLVED or a is None or b is None:
            return _UNRESOLVED
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return _UNRESOLVED
        if isinstance(node, exp.Add):
            return a + b
        if isinstance(node, exp.Sub):
            return a - b
        if isinstance(node, exp.Mul):
            return a * b
        if isinstance(node, exp.Div):
            if b == 0:
                return _UNRESOLVED
            # Integer division semantics when both AST operands are integers
            return int(a // b) if isinstance(a, int) and isinstance(b, int) else a / b
        if isinstance(node, exp.IntDiv):
            return _UNRESOLVED if b == 0 else int(a // b)
        if isinstance(node, exp.Mod):
            return _UNRESOLVED if b == 0 else a % b

    if isinstance(node, (exp.Floor, exp.Ceil)):
        v = _ev(node.this)
        if not isinstance(v, (int, float)):
            return _UNRESOLVED
        return math.floor(v) if isinstance(node, exp.Floor) else math.ceil(v)

    if isinstance(node, exp.Round):
        v = _ev(node.this)
        if not isinstance(v, (int, float)):
            return _UNRESOLVED
        decimals = _ev(node.args.get("decimals"))
        if decimals is _UNRESOLVED or decimals is None:
            return round(v)
        return round(v, int(decimals))

    if isinstance(node, (exp.Cast, exp.TryCast)):
        v = _ev(node.this)
        if v is _UNRESOLVED or v is None:
            return v
        to_sql = str(node.to.sql() if node.to else "").upper()
        if any(tok in to_sql for tok in ("INT", "BIGINT", "SMALLINT")):
            try:
                return int(float(v))
            except (TypeError, ValueError):
                return _UNRESOLVED
        if any(tok in to_sql for tok in ("REAL", "FLOAT", "DOUBLE", "NUM", "DEC")):
            try:
                return float(v)
            except (TypeError, ValueError):
                return _UNRESOLVED
        if any(tok in to_sql for tok in ("CHAR", "TEXT", "STR", "VARCHAR")):
            return str(v)
        return v

    if isinstance(node, exp.DPipe):
        a, b = _ev(node.this), _ev(node.expression)
        if a is _UNRESOLVED or b is _UNRESOLVED or a is None or b is None:
            return _UNRESOLVED
        return f"{a}{b}"

    if isinstance(node, exp.Substring):
        s = _ev(node.this)
        start = _ev(node.args.get("start"))
        length = _ev(node.args.get("length"))
        if s is _UNRESOLVED or start is _UNRESOLVED or s is None or not isinstance(start, int):
            return _UNRESOLVED
        idx = max(0, start - 1) if start >= 1 else max(0, len(str(s)) + start)
        if length is _UNRESOLVED or length is None:
            return str(s)[idx:]
        if isinstance(length, int):
            return str(s)[idx : idx + max(0, length)]
        return _UNRESOLVED

    if isinstance(node, exp.Anonymous):
        fn = (node.name or "").upper()
        args = [_ev(arg) for arg in (node.expressions or ())]
        if any(a is _UNRESOLVED for a in args):
            return _UNRESOLVED
        if fn == "FLOOR" and len(args) == 1 and isinstance(args[0], (int, float)):
            return math.floor(args[0])
        if fn in {"CEIL", "CEILING"} and len(args) == 1 and isinstance(args[0], (int, float)):
            return math.ceil(args[0])
        if fn == "TRUNC" and len(args) >= 1 and isinstance(args[0], (int, float)):
            return math.trunc(args[0])
        if fn in {"SUBSTR", "SUBSTRING"} and len(args) >= 2 and isinstance(args[1], int):
            s = str(args[0])
            start = args[1]
            idx = max(0, start - 1) if start >= 1 else max(0, len(s) + start)
            if len(args) >= 3 and isinstance(args[2], int):
                return s[idx : idx + max(0, args[2])]
            return s[idx:]
        if fn == "PRINTF" and len(args) == 2 and str(args[0]) == "%d":
            try:
                return str(int(args[1]))
            except (TypeError, ValueError):
                return _UNRESOLVED
        return _UNRESOLVED

    if isinstance(node, (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ)):
        a, b = _ev(node.this), _ev(node.expression)
        if a is _UNRESOLVED or b is _UNRESOLVED or a is None or b is None:
            return _UNRESOLVED
        try:
            if isinstance(node, exp.GT):
                return a > b
            if isinstance(node, exp.GTE):
                return a >= b
            if isinstance(node, exp.LT):
                return a < b
            if isinstance(node, exp.LTE):
                return a <= b
            if isinstance(node, exp.EQ):
                return a == b
            return a != b
        except TypeError:
            return _UNRESOLVED

    if isinstance(node, exp.Between):
        v, lo, hi = _ev(node.this), _ev(node.args.get("low")), _ev(node.args.get("high"))
        if _UNRESOLVED in (v, lo, hi) or None in (v, lo, hi):
            return _UNRESOLVED
        try:
            return lo <= v <= hi
        except TypeError:
            return _UNRESOLVED

    if isinstance(node, exp.And):
        a, b = _ev(node.this), _ev(node.expression)
        return _UNRESOLVED if _UNRESOLVED in (a, b) else bool(a and b)
    if isinstance(node, exp.Or):
        a, b = _ev(node.this), _ev(node.expression)
        return _UNRESOLVED if _UNRESOLVED in (a, b) else bool(a or b)
    if isinstance(node, exp.Not):
        a = _ev(node.this)
        return _UNRESOLVED if a is _UNRESOLVED else not bool(a)

    if isinstance(node, exp.Case):
        switched = _ev(node.this) if node.this is not None else None
        if node.this is not None and switched is _UNRESOLVED:
            return _UNRESOLVED
        for cond_if in node.args.get("ifs") or []:
            cond_val = _ev(cond_if.this)
            if cond_val is _UNRESOLVED:
                return _UNRESOLVED
            matched = (switched == cond_val) if node.this is not None else bool(cond_val)
            if matched:
                return _ev(cond_if.args.get("true"))
        default = node.args.get("default")
        return None if default is None else _ev(default)

    return _UNRESOLVED


def _probes_satisfy_period_width(
    node: exp.Expression,
    target_col: tuple[str, str],
    scope: Scope,
    schema: dict[str, Any],
    width: int,
    column_owner_fn: Any,
    derived_expressions_fn: Any,
) -> tuple[bool, bool]:
    """Return (looks_like_raw_value, valid_bucket_mapping)."""
    # Test multiple standard consecutive bucket transitions to accommodate explicit CASE branches.
    pairs = [
        (1970, 1970 + width - 1, 1970 + width, 1970 + 2 * width - 1),
        (1980, 1980 + width - 1, 1980 + width, 1980 + 2 * width - 1),
        (1990, 1990 + width - 1, 1990 + width, 1990 + 2 * width - 1),
        (2000, 2000 + width - 1, 2000 + width, 2000 + 2 * width - 1),
    ]
    if width >= 100:
        pairs = [(1800, 1899, 1900, 1999), (1900, 1999, 2000, 2099)]

    def eval_at(y: int) -> Any:
        return _eval_bucket_ast(
            node, target_col, scope, schema, y, column_owner_fn, derived_expressions_fn
        )

    probe_1980, probe_1989 = eval_at(1980), eval_at(1989 if width == 10 else 1980 + width - 1)
    if probe_1980 == 1980 and probe_1989 == (1989 if width == 10 else 1980 + width - 1):
        return True, False

    any_full_pair_valid = False
    for a0, a1, b0, b1 in pairs:
        v0, v1, v2, v3 = eval_at(a0), eval_at(a1), eval_at(b0), eval_at(b1)
        if _UNRESOLVED in (v0, v1, v2, v3):
            continue
        if None in (v0, v1, v2, v3):
            # Incomplete CASE (covers only some periods) is OK as long as covered adjacent buckets don't collide
            if v1 is not None and v2 is not None and v1 == v2:
                return False, False
            if v0 is not None and v1 is not None and v0 != v1:
                return False, False
            if v2 is not None and v3 is not None and v2 != v3:
                return False, False
            continue
        if v0 == v1 == v2 == v3:
            # All 4 sample values mapped to one fallback bucket (e.g. CASE ELSE 'other' outside covered decades)
            continue
        if v0 != v1 or v2 != v3 or v1 == v2:
            return False, False
        any_full_pair_valid = True
    return False, any_full_pair_valid


def period_bucket_error(
    root: Scope,
    schema: dict[str, Any],
    request: str,
    step: dict[str, Any],
    *,
    group_items_fn: Any,
    column_owner_fn: Any,
    derived_expressions_fn: Any,
) -> str | None:
    """Reject raw-year or overlapping boundary grouping when period/decade bucketing is requested."""
    spec = _requested_period_spec(request)
    step_buckets = [
        (b["table"], b["column"])
        for b in (step.get("bucket_groups") or [])
        if isinstance(b, dict) and b.get("table") and b.get("column")
    ]
    if not spec and not step_buckets:
        return None
    group_exprs = list(group_items_fn(root, schema))
    if not group_exprs and not step_buckets:
        return None

    granularity, width = spec if spec else ("decade", 10)
    targets: list[tuple[str, str]] = list(dict.fromkeys(step_buckets))
    if not targets:
        # Discover which schema column is referenced inside GROUP BY (only consider numeric/integer attributes)
        for item in group_exprs:
            for sub in _walk_in_scope(item):
                if not isinstance(sub, exp.Column) or sub.is_star:
                    continue
                owner = column_owner_fn(root, sub, schema)
                if owner is None:
                    for src_scope, projection, visited in derived_expressions_fn(root, sub, frozenset()):
                        for inner_c in _walk_in_scope(projection):
                            if isinstance(inner_c, exp.Column) and not inner_c.is_star:
                                owner = column_owner_fn(src_scope, inner_c, schema)
                                if owner:
                                    break
                        if owner:
                            break
                if owner and owner not in targets:
                    col_meta = next(
                        (
                            c
                            for c in (schema.get(owner[0], {}).get("columns") or [])
                            if c["name"].casefold() == owner[1].casefold()
                        ),
                        None,
                    )
                    ctype = str((col_meta or {}).get("type") or "").upper()
                    if any(tok in ctype for tok in ("INT", "NUM", "DEC", "REAL", "FLOAT", "DOUBLE")):
                        targets.append(owner)
    if len(targets) != 1:
        return None

    target_col = targets[0]
    if not group_exprs:
        return (
            f"Group by a {granularity} bucket expression on {target_col[0]}.{target_col[1]} "
            f"(for example ({target_col[0]}.{target_col[1]} / {width}) * {width})."
        )

    saw_valid_bucket = False
    for g_expr in group_exprs:
        # Check if this expression directly depends on target_col
        is_raw, is_valid = _probes_satisfy_period_width(
            g_expr, target_col, root, schema, width, column_owner_fn, derived_expressions_fn
        )
        if is_raw:
            return (
                f"Group by the requested {granularity} expression on {target_col[0]}.{target_col[1]} "
                f"(such as CAST({target_col[0]}.{target_col[1]} / {width} AS INT) * {width}) "
                f"instead of raw {target_col[0]}.{target_col[1]}."
            )
        if is_valid:
            saw_valid_bucket = True

    if not saw_valid_bucket:
        return (
            f"Grouping does not form valid non-overlapping {width}-unit {granularity} buckets "
            f"on {target_col[0]}.{target_col[1]}."
        )
    return None


def conditional_metric_scope_errors(root: Scope) -> str | None:
    """Catch SQL conditional aggregation bugs (COUNT CASE ELSE 0, AVG col ELSE 0)."""
    for scope in traverse_scope(root.expression):
        if not isinstance(scope.expression, exp.Select):
            continue
        clauses = [*scope.expression.selects]
        if having := scope.expression.args.get("having"):
            clauses.append(having.this)
        for clause in clauses:
            for agg in _walk_in_scope(clause):
                if isinstance(agg, exp.Count):
                    inner = agg.this
                    if isinstance(inner, exp.Distinct) and len(inner.expressions) == 1:
                        inner = inner.expressions[0]
                    inner_u = inner.unnest() if inner else None
                    if isinstance(inner_u, exp.Case) and not inner_u.this:
                        default = inner_u.args.get("default")
                        if default is not None and not isinstance(default.unnest(), exp.Null):
                            return (
                                "COUNT(CASE WHEN ...) with a non-NULL ELSE branch counts FALSE rows too. "
                                "Omit ELSE (or use ELSE NULL), or use SUM(CASE WHEN ... THEN 1 ELSE 0 END)."
                            )
                elif isinstance(agg, exp.Avg):
                    inner = agg.this
                    inner_u = inner.unnest() if inner else None
                    if isinstance(inner_u, exp.Case) and not inner_u.this:
                        branches = inner_u.args.get("ifs") or []
                        default = inner_u.args.get("default")
                        if len(branches) == 1 and default is not None and not isinstance(default.unnest(), exp.Null):
                            true_expr = branches[0].args.get("true")
                            true_u = true_expr.unnest() if true_expr else None
                            # Percentage indicators (THEN 1|100 ELSE 0) are valid; column values with ELSE 0 dilute AVG.
                            if isinstance(true_u, exp.Column) or (
                                not (isinstance(true_u, exp.Literal) and str(true_u.this) in {"1", "1.0", "100", "100.0"})
                                and any(isinstance(c, exp.Column) for c in _walk_in_scope(true_u))
                            ):
                                return (
                                    "AVG(CASE WHEN ... THEN <column> ELSE <fallback> END) distorts the mean with "
                                    "fallback values. Use ELSE NULL or filter matching rows before AVG(...)."
                                )
    return None
