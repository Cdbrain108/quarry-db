"""Check the parts of a read request that can be compared with a SQL AST."""

from __future__ import annotations

import re
from calendar import month_name
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope, walk_in_scope

from agent.grain_guard import detect_multi_child_fanout
from agent.grounding import grounding_text
from agent.intent_ir import group_threshold
from db.class_profile import fresh_samples
from db.discovery import catalog_year_patterns, load_glossary_entries
from db.manager import database_path
from db.relationships import declared_metric_paths, resolve_contribution_plan, resolve_metric_relationship


COMPARISONS = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<="}
REVERSED = {">": "<", ">=": "<=", "<": ">", "<=": ">="}
NEGATED = {"=": "!=", "!=": "=", ">": "<=", ">=": "<", "<": ">=", "<=": ">"}
AGGREGATES = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Stddev, exp.StddevSamp, exp.StddevPop)
METRIC_WORDS = {
    "sum": "SUM", "total": "SUM", "count": "COUNT", "average": "AVG", "avg": "AVG",
    "minimum": "MIN", "min": "MIN", "maximum": "MAX", "max": "MAX", "stddev": "STDDEV",
}
COUNT_WORDS = {word: i for i, word in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
     "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")
)}
COUNT_TOKEN = rf"(?:[0-9]{{1,9}}|{'|'.join(COUNT_WORDS)})\b"
OUTCOME_FIELDS = {"outcome", "status", "state", "result", "disposition", "decision"}
OUTCOME_VALUES = {"accepted", "approved", "rejected", "denied", "passed", "failed", "completed", "cancelled",
                  "posted", "voided", "pending", "cleared", "paid", "settled", "confirmed", "finalized", "released",
                  "delivered", "verified", "upheld"}
COUNTRY_NAMES = {
    "Indian": ("India", "IN", "IND"), "Japanese": ("Japan", "JP", "JPN"), "French": ("France", "FR", "FRA"),
    "British": ("United Kingdom", "GB", "GBR", "UK"), "American": ("United States", "US", "USA"),
    "German": ("Germany", "DE", "DEU"), "Italian": ("Italy", "IT", "ITA"), "Canadian": ("Canada", "CA", "CAN"),
    "Brazilian": ("Brazil", "BR", "BRA"), "Pakistani": ("Pakistan", "PK", "PAK"),
}
MONTHS = {name.casefold(): i for i, name in enumerate(month_name) if i}
TIED_RESULTS = re.compile(r"\b(?:with|include|including) (?:all )?ties\b|\b(?:all|every)\b[^?.!;]*\btied\b", re.I)
EXTREME = r"highest|largest|greatest|lowest|smallest"
SORT_FIRST = rf"(?:{EXTREME})\s+first"
_DISPLAY_SORT = re.compile(rf"\b{SORT_FIRST}\b", re.I)
METRIC_TOKEN = "|".join(METRIC_WORDS)
NUMBER = r"[-+]?\d+(?:\.\d+)?"
SQL_LITERAL = rf"""(?:"(?P<double>[^"]+)"|'(?P<single>[^']+)'|(?P<number>{NUMBER})(?!\w|\.\d))"""
USER_OPERATORS = {
    "is": "=", "equals": "=", "equal to": "=", "is not": "!=", "not equal to": "!=",
    "at least": ">=", "at most": "<=", "greater than": ">", "more than": ">", "above": ">", "over": ">",
    "less than": "<", "below": "<", "under": "<", "<>": "!=",
}
OPERATOR_PATTERN = "|".join(
    [r">=|<=|!=|<>|=|>|<"] + [re.escape(op) for op in sorted(USER_OPERATORS, key=len, reverse=True)]
)
QUALIFIER_SKIP = {
    "a", "all", "an", "any", "by", "each", "every", "first", "for", "from", "in", "last", "many",
    "most", "my", "of", "on", "one", "only", "or", "other", "our", "some", "the", "these", "this",
    "those", "top", "two", "with", "your", "list", "show", "count", "find", "display", "get",
    "give", "select", "which", "what", "return", "compare", "average", "summarize", "total",
    "across", "exclude", "excluding", "include", "including", "keep", "keeping", "per", "without",
}



def _is_distinct_set_op(node) -> bool:
    return isinstance(node, (exp.Union, exp.Intersect, exp.Except)) and bool(node.args.get("distinct"))


def _set_op_output_cols(node) -> set[str] | None:
    cur = node
    while isinstance(cur, (exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        cur = cur.this
    if not isinstance(cur, exp.Select) or not cur.selects:
        return None
    cols: set[str] = set()
    for sel in cur.selects:
        if isinstance(sel, exp.Star) or isinstance(sel.unnest(), exp.Star):
            return None
        name = (sel.alias_or_name or "").strip().casefold()
        if not name:
            return None
        cols.add(name)
    return cols if cols else None


def _set_op_guarantees_distinct(root) -> bool:
    """Prove uniqueness when the root outputs all rows of a deduplicating UNION/INTERSECT/EXCEPT."""
    expr = root.expression
    if _is_distinct_set_op(expr):
        return True
    if not isinstance(expr, exp.Select) or expr.args.get("joins"):
        return False
    from_clause = expr.args.get("from_")
    if from_clause is None:
        return False
    src_node = from_clause.this
    src_expr = None
    if isinstance(src_node, exp.Subquery):
        src_expr = src_node.this
    elif isinstance(src_node, exp.Table):
        ref = (root.sources or {}).get(src_node.alias_or_name) or (root.sources or {}).get(src_node.name)
        if ref is not None and not isinstance(ref, exp.Table):
            src_expr = getattr(ref, "expression", None)
    while isinstance(src_expr, exp.Subquery):
        src_expr = src_expr.this
    if not _is_distinct_set_op(src_expr):
        return False
    sels = list(expr.selects or [])
    if len(sels) == 1 and isinstance(sels[0].unnest(), exp.Star):
        return True
    src_cols = _set_op_output_cols(src_expr)
    if not src_cols or not sels:
        return False
    proj_cols: set[str] = set()
    for sel in sels:
        inner = sel.unalias().unnest()
        if not isinstance(inner, exp.Column):
            return False
        proj_cols.add((inner.name or "").strip().casefold())
    return proj_cols == src_cols



def relation_name(table: exp.Table, schema: dict) -> str | None:
    if not isinstance(table.this, exp.Identifier):
        return None
    candidates = (f"{table.db}.{table.name}", table.name) if table.db else (table.name,)
    for candidate in candidates:
        if candidate in schema:
            return candidate
        matches = [name for name in schema if name.lower() == candidate.lower()]
        if len(matches) == 1:
            return matches[0]
    return None


def result_tables(scope: Scope, schema: dict, seen=None) -> set[str]:
    """Follow used FROM sources and scalar projections, including CTEs and derived relations."""
    seen = set() if seen is None else seen
    if scope in seen:
        return set()
    seen.add(scope)
    if scope.set_operation_scopes:
        branches = scope.set_operation_scopes
        if isinstance(scope.expression, exp.Except):
            branches = branches[:1]
        return set().union(*(result_tables(branch, schema, seen) for branch in branches))
    tables = set()
    for _, source in scope.selected_sources.values():
        if isinstance(source, Scope):
            tables.update(result_tables(source, schema, seen))
        elif name := relation_name(source, schema):
            tables.add(name)
    if not scope.selected_sources:
        projections = scope.expression.selects
        for subquery in scope.subquery_scopes:
            if any(subquery.expression is node for item in projections for node in item.walk()):
                tables.update(result_tables(subquery, schema, seen))
    return tables


def _direct_columns(schema: dict, table: str):
    return [col["name"] for col in schema.get(table, {}).get("columns", [])]


def table_name_forms(name: str) -> set[str]:
    name = name.strip().lower()
    forms = {name, name.replace("_", " ")}
    if name.endswith("ies") and len(name) > 4:
        forms.update({name[:-3] + "y", name[:-1]})
    elif name.endswith("ses") and len(name) > 4:
        forms.add(name[:-2])
    elif name.endswith("s") and len(name) > 3:
        forms.add(name[:-1])
    else:
        forms.add(name + "s")
    return forms


def _named_table(name, schema):
    matches = [table for table, meta in schema.items() if meta.get("kind") != "index" and name.casefold() in table_name_forms(table)]
    return matches[0] if len(matches) == 1 else None


def _column_sources(scope: Scope, column: exp.Column):
    sources = scope.selected_sources
    if not column.table:
        return [source for _, source in sources.values()]
    if column.table in sources:
        return [sources[column.table][1]]
    matches = [source for alias, (_, source) in sources.items() if alias.lower() == column.table.lower()]
    if matches:
        return matches
    if scope.can_be_correlated and scope.parent is not None:
        return _column_sources(scope.parent, column)
    return []


def _projected(scope: Scope, column_name: str):
    for index, item in enumerate(scope.expression.selects):
        names = scope.outer_columns
        exported = names[index] if index < len(names) else item.alias_or_name
        if item.is_star or exported.lower() == column_name.lower():
            yield item.unalias()


def _set_column_owner(scope, index, schema, seen):
    """Set operations line up columns by position; every contributing arm must agree."""
    branches = scope.set_operation_scopes
    if branches:
        arms = branches[:1] if isinstance(scope.expression, exp.Except) else branches
        owners = {_set_column_owner(arm, index, schema, seen) for arm in arms}
        return owners.pop() if len(owners) == 1 else None
    items = scope.expression.selects
    if index < len(items) and isinstance(item := items[index].unalias(), exp.Column) and not item.is_star:
        return column_owner(scope, item, schema, seen)
    return None


def column_owner(scope: Scope, column: exp.Column, schema: dict, seen=frozenset()) -> tuple[str, str] | None:
    """Resolve a direct column or a projection alias to its declared relation."""
    key = (scope, column.table, column.name)
    if key in seen:
        return None
    owners = []
    for source in _column_sources(scope, column):
        if isinstance(source, Scope) and source.set_operation_scopes:
            names = source.outer_columns or [item.output_name for item in source.expression.selects]
            for i, name in enumerate(names):
                if name.casefold() == column.name.casefold() and (owner := _set_column_owner(source, i, schema, seen | {key})):
                    owners.append(owner)
        elif isinstance(source, Scope):
            for projection in _projected(source, column.name):
                direct = projection
                if projection.is_star:
                    qualifier = projection.table if isinstance(projection, exp.Column) else None
                    direct = exp.column(column.name, table=qualifier)
                if isinstance(direct, exp.Column) and (owner := column_owner(source, direct, schema, seen | {key})):
                    owners.append(owner)
        elif table := relation_name(source, schema):
            matches = [col for col in _direct_columns(schema, table) if col.lower() == column.name.lower()]
            if column.name in matches or len(matches) == 1:
                owners.append((table, column.name if column.name in matches else matches[0]))
    return owners[0] if len(owners) == 1 else None


def _value(value):
    if isinstance(value, str):
        return value.casefold()
    if isinstance(value, bool):
        return value
    return Decimal(str(value))


def _sql_operand(node):
    while isinstance(node, (exp.Paren, exp.Lower, exp.Upper, exp.Collate)):
        node = node.this
    return node


def _sql_literal(node):
    node = _sql_operand(node)
    if isinstance(node, exp.Literal):
        try:
            return _value(node.this) if node.is_string else Decimal(node.this)
        except InvalidOperation:
            return None
    if isinstance(node, exp.Neg):
        value = _sql_literal(node.this)
        return -value if isinstance(value, Decimal) else None
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    return None


def _date_part(node, length, *, prefix_only=False):
    if (isinstance(node, exp.Substring) and _sql_literal(node.args.get("start")) == 1
            and _sql_literal(node.args.get("length")) == length):
        return node.this
    if prefix_only:
        return None  # DATE/STRFTIME can shift an explicit text prefix across midnight.
    if isinstance(node, exp.Date) and length == 10 and list(node.iter_expressions()) == [node.this]:
        return node.this
    if isinstance(node, exp.TimeToStr) and node.text("format") == {4: '%Y', 7: '%Y-%m', 10: '%Y-%m-%d'}.get(length):
        return node.this.this if isinstance(node.this, exp.TsOrDsToTimestamp) else node.this
    return None


def _month_bounds(month):
    start = date.fromisoformat(month + "-01")
    end = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
    return start.isoformat(), end.isoformat()


def _comparison(scope, left, op, right, schema):
    # A function on the literal alone also changes the comparison under SQLite's default binary collation.
    for field, literal in ((left, right), (right, left)):
        if isinstance(field.unnest(), exp.Column) and isinstance(fold := literal.unnest(), (exp.Lower, exp.Upper)):
            if isinstance(fold.this, exp.Literal) and fold.this.is_string:
                raw = fold.this.this
                if raw != (raw.lower() if isinstance(fold, exp.Lower) else raw.upper()):
                    return set()
    column = _sql_operand(left)
    value = _sql_literal(right)
    if not isinstance(column, exp.Column) and isinstance(_sql_operand(right), exp.Column):
        column, value = _sql_operand(right), _sql_literal(left)
        op = REVERSED.get(op, op)
    if isinstance(column, exp.Column) and value is not None and (owner := column_owner(scope, column, schema)):
        return {(*owner, op, value)}
    if op == '=' and isinstance(value, str) and re.fullmatch(r'\d{4}', value) and 0 < int(value) < 9999:
        year_column = _date_part(column, 4)
        if isinstance(year_column, exp.Column) and (owner := column_owner(scope, year_column, schema)):
            return {(*owner, '>=', value + '-01-01'), (*owner, '<', f'{int(value) + 1:04d}-01-01')}
    if op == "=" and isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}", value):
        month_column = _date_part(column, 7)
        if isinstance(month_column, exp.Column) and (owner := column_owner(scope, month_column, schema)):
            try:
                start, end = _month_bounds(value)
            except ValueError:
                return set()
            return {(*owner, ">=", start), (*owner, "<", end)}
    if op in {">=", "<", "<="} and isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        day_column = _date_part(column, 10)
        if isinstance(day_column, exp.Column) and (owner := column_owner(scope, day_column, schema)):
            if op == "<=":
                try:
                    value = (date.fromisoformat(value) + timedelta(days=1)).isoformat()
                except (ValueError, OverflowError):
                    return set()
                op = "<"
            return {(*owner, op, value)}
    return set()


def _conditions(node, scope, schema, scopes_by_expression, seen, negated=False):
    if isinstance(node, exp.Paren):
        return _conditions(node.this, scope, schema, scopes_by_expression, seen, negated)
    if isinstance(node, exp.Not):
        return _conditions(node.this, scope, schema, scopes_by_expression, seen, not negated)
    if isinstance(node, (exp.And, exp.Or)):
        left = _conditions(node.this, scope, schema, scopes_by_expression, seen, negated)
        right = _conditions(node.expression, scope, schema, scopes_by_expression, seen, negated)
        return left | right if isinstance(node, exp.And) != negated else left & right
    if op := COMPARISONS.get(type(node)):
        return _comparison(scope, node.this, NEGATED[op] if negated else op, node.expression, schema)
    if isinstance(node, exp.Between) and not negated:
        return _comparison(scope, node.this, ">=", node.args["low"], schema) | _comparison(
            scope, node.this, "<=", node.args["high"], schema
        )
    if isinstance(node, exp.Is) and isinstance(node.expression.unnest(), exp.Null):
        col = node.this.unnest()
        if isinstance(col, exp.Column):
            owner = column_owner(scope, col, schema)
            if owner:
                return {(*owner, "not_null" if negated else "is_null", "")}
    if isinstance(node, exp.In) and len(node.expressions) == 1 and not node.args.get("query"):
        return _comparison(scope, node.this, "!=" if negated else "=", node.expressions[0], schema)
    if isinstance(node, (exp.Like, exp.ILike)) and not (negated or node.args.get('negate')):
        value = _sql_literal(node.expression)
        if (isinstance(node, exp.Like) and isinstance(node.this, exp.Column) and isinstance(value, str)
                and isinstance(node.expression.unnest(), (exp.Literal, exp.Collate)) and not isinstance(node.parent, exp.Escape)):
            owner = column_owner(scope, node.this, schema)
            if owner:
                pattern = {(*owner, 'like', _sql_operand(node.expression).this)}
                return pattern if set(value) & {'%', '_'} else pattern | _comparison(scope, node.this, '=', node.expression, schema)
        if isinstance(value, str) and not set(value) & {"%", "_"}:
            return _comparison(scope, node.this, "=", node.expression, schema)
    if isinstance(node, exp.Exists) and not negated:
        inner = scopes_by_expression.get(id(node.this))
        if inner and any(col.table for col in inner.external_columns):
            return {item for item in _required_conditions(inner, schema, scopes_by_expression, seen)
                    if item[0] not in result_tables(scope, schema)}
    return set()


def _required_conditions(scope, schema, scopes_by_expression, seen=frozenset()):
    if scope in seen:
        return set()
    seen = seen | {scope}
    if scope.set_operation_scopes:
        left, right = scope.set_operation_scopes
        left_conditions = _required_conditions(left, schema, scopes_by_expression, seen)
        if isinstance(scope.expression, exp.Except):
            return left_conditions
        right_conditions = _required_conditions(right, schema, scopes_by_expression, seen)
        return left_conditions & right_conditions if isinstance(scope.expression, exp.Union) else left_conditions | right_conditions

    where = scope.expression.args.get("where")
    conditions = _conditions(where.this, scope, schema, scopes_by_expression, seen) if where else set()
    joins = scope.expression.args.get("joins") or []
    if any(join.side in {"RIGHT", "FULL"} for join in joins):
        return conditions
    optional_sources = {join.this.alias_or_name for join in joins if join.side == "LEFT"}
    for alias, (_, source) in scope.selected_sources.items():
        if alias not in optional_sources and isinstance(source, Scope):
            conditions |= _required_conditions(source, schema, scopes_by_expression, seen)
    for join in joins:
        if not join.side and (on := join.args.get("on")):
            conditions |= _conditions(on, scope, schema, scopes_by_expression, seen)
    return conditions


def _where_terms(scope):
    where = scope.expression.args.get("where")
    return _conjuncts(where.this if where else None)


def _correlated_columns(inner, outer, schema):
    """Yield mandatory equalities from the outer row to the subquery's local row."""
    for term in _where_terms(inner):
        if not isinstance(term, exp.EQ):
            continue
        for remote, local in ((term.this, term.expression), (term.expression, term.this)):
            if not isinstance(remote, exp.Column) or not remote.table or remote not in inner.external_columns:
                continue
            if _local_column(outer, remote, schema) and _local_column(inner, local, schema):
                yield remote, local


def _correlated_keys(inner, outer, schema):
    return {(remote_owner, local_owner) for remote, local in _correlated_columns(inner, outer, schema)
            if (remote_owner := column_owner(outer, remote, schema))
            and (local_owner := column_owner(inner, local, schema))}


def _exists_scope(term, by_expression, *, negated=False):
    if negated and isinstance(term, exp.Not):
        term = term.this.unnest()
    elif negated:
        return None
    return by_expression.get(id(term.this)) if isinstance(term, exp.Exists) else None


def _self_join_comparison(scope, schema, predicate):
    """A planner may describe the other row's column in a pair as alias.column."""
    table, column, op, value = predicate
    if not isinstance(value, str) or not re.fullmatch(r"\w+\.\w+", value):
        return False
    alias, other_column = value.split(".")
    terms = list(_where_terms(scope))
    for join in scope.expression.args.get("joins") or []:
        if not join.side:
            terms.extend(_conjuncts(join.args.get("on")))
    for term in terms:
        operator = COMPARISONS.get(type(term))
        if not operator:
            continue
        for left, right, direction in ((term.this, term.expression, operator),
                                       (term.expression, term.this, REVERSED.get(operator, operator))):
            if (direction == op and isinstance(left, exp.Column) and isinstance(right, exp.Column)
                    and left.table and left.table.casefold() != alias and right.table.casefold() == alias
                    and column_owner(scope, left, schema) == (table, column)
                    and column_owner(scope, right, schema) == (table, right.name) and right.name.casefold() == other_column):
                return True
    return False


def _first_row_lag(scopes, schema):
    """A scalar lookup at the start of a sequence cannot return the previous row's value."""
    for scope in scopes:
        query = scope.expression
        if (not isinstance(query.parent, exp.Subquery) or not scope.is_subquery or len(query.selects) != 1
                or query.args.get("offset") or not query.args.get("limit")):
            continue
        window = query.selects[0].unalias()
        if not isinstance(window, exp.Window) or not isinstance(window.this, exp.Lag):
            continue
        order = query.args.get("order")
        sequence = window.args.get("order")
        if not order or not sequence or len(order.expressions) != len(sequence.expressions):
            continue
        if all((key := _local_column(scope, _clause_item(scope, returned.this, schema), schema))
               and key == _local_column(scope, ranked.this, schema)
               and all(bool(returned.args.get(flag)) == bool(ranked.args.get(flag)) for flag in ("desc", "nulls_first"))
               for returned, ranked in zip(order.expressions, sequence.expressions)):
            return True
    return False


def _distinct_count_column(scope, schema):
    items = scope.expression.selects
    if len(items) == 1 and isinstance(count := items[0].unalias(), exp.Count) and _one_result_row(scope):
        if isinstance(arg := count.this, exp.Distinct) and len(arg.expressions) == 1:
            column = arg.expressions[0]
            if _local_column(scope, column, schema):
                return column_owner(scope, column, schema)
    return None


def _coverage_count_filters(term, outer, schema, by_expression):
    if not isinstance(term, exp.EQ) or not all(isinstance(node, exp.Subquery) for node in term.iter_expressions()):
        return set()
    left, right = (by_expression.get(id(node.this)) for node in (term.this, term.expression))
    if not left or not right:
        return set()
    for required, observed in ((left, right), (right, left)):
        target = _distinct_count_column(required, schema)
        actual = _distinct_count_column(observed, schema)
        keys = _correlated_keys(required, outer, schema)
        if not target or not actual or not keys or not _correlated_keys(observed, outer, schema):
            continue
        for condition in _where_terms(observed):
            member = _exists_scope(condition, by_expression)
            if (member and keys <= _correlated_keys(member, outer, schema)
                    and (actual, target) in _correlated_keys(member, observed, schema)):
                return _required_conditions(observed, schema, by_expression)
    return set()


def _counted_domain_error(scope, schema, request, by_expression):
    """A row count of the dimension is not a count of its distinct attribute values."""
    having = scope.expression.args.get("having")
    for term in _conjuncts(having.this if having else None):
        if not isinstance(term, exp.EQ):
            continue
        for observed, population in ((term.this, term.expression), (term.expression, term.this)):
            if not isinstance(observed, exp.Count) or not isinstance(population, exp.Subquery):
                continue
            inner = by_expression.get(id(population.this))
            if not inner or len(inner.selected_sources) != 1 or len(inner.expression.selects) != 1 or not _one_result_row(inner):
                continue
            source = next(iter(inner.selected_sources.values()))[1]
            total = inner.expression.selects[0].unalias()
            if not isinstance(source, exp.Table) or not isinstance(total, exp.Count):
                continue
            for _, table, col, distinct in _aggregate_bindings(scope, observed, schema):
                if not distinct or relation_name(source, schema) != table or not re.search(
                    rf"\b(?:every|all)\s+(?:distinct\s+)?{re.escape(col)}s?\b", request, re.I,
                ):
                    continue
                if ("COUNT", table, col, True) in _aggregate_bindings(inner, total, schema):
                    continue
                if _entity_identity(schema, table, ()) == {(table, col)} and _column_not_null(schema, (table, col)) and (
                    ("COUNT", table, "*", False) in _aggregate_bindings(inner, total, schema)
                ):
                    continue
                return f"Compare the number of distinct {col} values with COUNT(DISTINCT {table}.{col}) over the required population."
    return None


def interval_requirement(request, schema):
    """Bind explicitly named inclusion/exclusion boundaries on the same inspected relation."""
    field = r'(?:(\w+)\.)?[`"]?(\w+)[`"]?\s+(?:is\s+)?(inclusive|exclusive)\b'
    pair = re.search(rf'\b{field}(?:\s*,\s*(?:and\s+)?|\s+and\s+){field}', request, re.I)
    if not pair or pair[2].casefold() == pair[5].casefold():
        return None
    matches = []
    for table in schema:
        if any(name and name.casefold() != table.casefold() for name in (pair[1], pair[4])):
            continue
        columns = {col.casefold(): col for col in _direct_columns(schema, table)}
        if all(name.casefold() in columns for name in (pair[2], pair[5])):
            matches.append([{'table': table, 'column': columns[name.casefold()]} for name in (pair[2], pair[5])])
    if len(matches) == 1:
        return {'quote': pair[0], 'columns': matches[0],
                'rule': 'Check interval membership at the same instant with both stated boundaries, including '
                        'touching intervals. Verify the requested distinctness, grouping and inclusion of idle groups.'}
    return None


def concurrent_peak_requirement(request, schema):
    """Ground a peak-concurrency request as an event-point sweep over interval starts.

    Occupancy can only increase at a qualifying start, so no snapshot/instant
    column is needed: evaluate membership at each distinct qualifying start
    with the stated inclusive/exclusive boundaries, count each resource once,
    and keep idle parent groups at zero. Requires the named boundary pair plus
    explicit peak + same-instant + distinct wording; otherwise returns None
    and the existing interval guard alone applies.
    """
    base = interval_requirement(request, schema)
    if not base:
        return None
    if not re.search(r"\b(?:largest|maximum|max|peak|most)\b", request, re.I):
        return None
    if not re.search(r"\b(?:same instant|simultan\w*|concurren\w*)\b", request, re.I):
        return None
    if not re.search(r"\b(?:distinct|different|unique)\b", request, re.I):
        return None
    start_col, end_col = (c['column'] for c in base['columns'])
    return {**base, 'rule': (
        f'Peak occupancy only increases at a qualifying start. Sweep each distinct qualifying start t; '
        f'at t count every resource once with {start_col} <= t AND t < {end_col} (respecting each stated '
        f'inclusive/exclusive boundary), using EXISTS per resource so repeat intervals in one resource '
        f'count once. Take the per-group maximum and keep groups with no qualifying interval at zero. '
        f'Do not require a snapshot/instant column and do not group intervals by start alone.')}


def second_distinct_rank_requirement(request, schema):
    """Ground a second-largest-distinct-value request as a single-pass rank requirement.

    Bindings are phrase- and type-anchored, never mention-order: the measure is
    only the numeric column named in "distinct <measure> values", the partition
    only the column named after within/per/for-each, and the row key only the
    measure table's sole primary key. Any ambiguity returns None (no
    schema-order fallback), leaving the request to the ordinary planner path.
    """
    if not re.search(r"\b(?:second[- ](?:largest|highest|greatest)|2nd[- ](?:largest|highest|greatest))\b",
                     request, re.I):
        return None
    if not re.search(r"\bdistinct\b", request, re.I):
        return None
    match = re.search(r"\bdistinct\s+([A-Za-z_]\w*)(?:\s+values?)?\b", request, re.I)
    if not match:
        return None
    measures = [(table, col) for table in schema if schema[table].get("kind") != "index"
                for col in schema[table].get("columns", [])
                if col["name"].casefold() == match[1].casefold()
                and re.search(r"int|real|float|double|numeric|decimal", col.get("type") or "", re.I)]
    if len(measures) != 1:
        return None
    measure_table, measure_meta = measures[0]
    measure = measure_meta["name"]
    part_match = re.search(r"\b(?:within\s+(?:an|a|each|every)|per|for\s+each)\s+([A-Za-z_]\w*)\b",
                           request, re.I)
    if not part_match:
        return None
    parts = [(table, col["name"]) for table in schema if schema[table].get("kind") != "index"
             for col in schema[table].get("columns", [])
             if col["name"].casefold() == part_match[1].casefold() and not col.get("pk")
             and (table, col["name"]) != (measure_table, measure)]
    if len(parts) != 1:
        return None
    partition_table, partition = parts[0]
    keys = [col["name"] for col in schema[measure_table].get("columns", []) if col.get("pk")]
    if len(keys) != 1:
        return None
    rule = (f"Compute distinct {measure} per {partition} via a single-pass DENSE_RANK() OVER "
            f"(PARTITION BY {partition} ORDER BY {measure} DESC), keep rank=2 preserving ties, "
            f"skip {partition} groups with fewer than two distinct {measure} values, "
            f"do not self-join without {keys[0]}. Preserve the requested output ordering.")
    if len(rule) > 450:
        return None
    return {"quote": request.strip()[:240],
            "columns": [{"table": partition_table, "column": partition},
                        {"table": measure_table, "column": measure},
                        {"table": measure_table, "column": keys[0]}],
            "rule": rule}


def _interval_grain_error(root, schema, requirement):
    endpoints = {(c['table'], c['column']) for c in requirement['columns']}
    interval_table = requirement['columns'][0]['table']
    used = set()
    for scope in _used_query_scopes(root, set()):
        used.update(column_owner(scope, col, schema) for col in scope.columns)
        if not scope.expression.args.get('group'):
            continue
        groups = {_local_column(scope, item, schema) for item in _group_items(scope, schema)}
        for item in scope.expression.selects:
            col = item.unalias()
            if not isinstance(col, exp.Column) or not (key := _local_column(scope, col, schema)) or key in groups:
                continue
            source = scope.selected_sources[key[0]][1]
            if isinstance(source, exp.Table) and relation_name(source, schema) == interval_table:
                identity = _source_key(source, schema, (), {})
                if not identity or not all((key[0], name) in groups for name in identity):
                    return (f'{col.sql()} is an arbitrary member of an interval group. Join on the keys of the '
                            'grouped result; count eligible resources at the same instant before taking the peak.')
    if not endpoints <= used:
        return (f'Apply both interval boundaries ({requirement["quote"]}) at the same instant. '
                'Grouping only by the start misses intervals already in progress.')
    return None


def _interval_endpoints(schema, table):
    fields = _direct_columns(schema, table)
    starts = [name for name in fields if re.search(r'(?:^|_)(?:starts?|begins?|opened|from)(?:_|$)', name, re.I)]
    ends = [name for name in fields if re.search(r'(?:^|_)(?:ends?|stops?|closed|until)(?:_|$)', name, re.I)]
    return (starts[0], ends[0]) if len(starts) == len(ends) == 1 and starts[0] != ends[0] else None


def _pair_overlap_error(root, schema, request):
    """With touching excluded, both starts must be strictly before the opposite end."""
    if not (re.search(r'\bpairs?\b', request, re.I) and re.search(r'\boverlap\w*\b', request, re.I)
            and re.search(r"\btouching (?:endpoints|intervals) (?:are (?:fine|allowed)|do(?: not|n't) (?:count|overlap))\b",
                          request, re.I)):
        return None
    for scope in _used_query_scopes(root, set()):
        aliases = {}
        for alias, (_, source) in scope.selected_sources.items():
            if isinstance(source, exp.Table) and (table := relation_name(source, schema)):
                aliases.setdefault(table, []).append(alias)
        for table, pair in aliases.items():
            if len(pair) != 2 or not (endpoints := _interval_endpoints(schema, table)):
                continue
            start, end = map(str.casefold, endpoints)
            first, second = pair
            required = {((first, start), (second, end)), ((second, start), (first, end))}
            terms = list(_where_terms(scope))
            for join in scope.expression.args.get('joins') or []:
                if not join.side:
                    terms.extend(_conjuncts(join.args.get('on')))
            for term in terms:
                if not isinstance(term, (exp.LT, exp.GT)):
                    continue
                lower, upper = (term.this, term.expression) if isinstance(term, exp.LT) else (term.expression, term.this)
                lower, upper = lower.unnest(), upper.unnest()
                required.discard((_local_column(scope, lower, schema), _local_column(scope, upper, schema)))
                if isinstance(lower, exp.Greatest) and isinstance(upper, exp.Least) and (
                    {_local_column(scope, arg, schema) for arg in lower.iter_expressions()} == {(alias, start) for alias in pair}
                    and {_local_column(scope, arg, schema) for arg in upper.iter_expressions()} == {(alias, end) for alias in pair}
                ):
                    required.clear()
            if required:
                return (f'Touching endpoints do not overlap. Require {first}.{start} < {second}.{end} AND '
                        f'{second}.{start} < {first}.{end} for each returned pair.')
    return None


def _coverage_filters(root, schema, by_expression):
    """Find fact filters used to prove coverage of all required related values."""
    filters = set()
    for term in _where_terms(root):
        filters |= _coverage_count_filters(term, root, schema, by_expression)
        missing = _exists_scope(term, by_expression, negated=True)
        if not missing:
            continue
        if isinstance(missing.expression, exp.Except):
            required, observed = missing.set_operation_scopes
            if _correlated_keys(required, root, schema) and _correlated_keys(observed, root, schema):
                filters |= _required_conditions(observed, schema, by_expression)
        elif _correlated_keys(missing, root, schema):
            for condition in _where_terms(missing):
                match = _exists_scope(condition, by_expression, negated=True)
                if match and _correlated_keys(match, root, schema) and _correlated_keys(match, missing, schema):
                    filters |= _required_conditions(match, schema, by_expression)
    return filters


@dataclass(frozen=True)
class CoverageCount:
    # Each edge is (dimension primary key, matching fact foreign key).
    entity: tuple
    domain: tuple
    domain_filter: tuple
    fact_filters: frozenset


def requested_coverage_count(request, schema):
    """Count entities covering every member of a named dimension category via the same fact."""
    match = re.search(r"\bhow many (\w+)\b([^.!?;]*?)\b(?:on|for|in) (?:every|all) (\w+) "
                      r"in (?:the )?[`'\"]?([\w-]+)[`'\"]? (\w+)\b", request, re.I)
    if not match:
        return None
    entity, domain = (_named_table(match[i], schema) for i in (1, 3))
    if not entity or not domain or entity == domain:
        return None
    category = next((c for c in _direct_columns(schema, domain) if c.casefold() == match[5].casefold()), None)
    if not category:
        return None
    facts = []
    for table in schema:
        if not any(re.search(rf"\b{re.escape(name)}\b", match[2], re.I) for name in table_name_forms(table)):
            continue
        edges = []
        for parent in (entity, domain):
            link = resolve_metric_relationship(schema, parent, table)
            if link and _entity_identity(schema, parent, ()) == {(parent, link['entity_column'])}:
                edges.append(((parent, link['entity_column']), (table, link['fact_column'])))
        if len(edges) == 2:
            facts.append((table, *edges))
    if len(facts) != 1:
        return None
    fact, entity_key, domain_key = facts[0]
    filters = _dated_fact_filters(match[2], schema, fact, _cohort_date(match[2], schema, fact))
    return CoverageCount(entity_key, domain_key, (domain, category, '=', match[4].casefold()), frozenset(filters))


def _global_coverage_filters(root, coverage, schema, by_expression):
    """An entity qualifies when the requested domain minus its eligible facts is empty."""
    entity_key, _ = coverage.entity
    items = root.expression.selects
    if len(items) != 1 or not isinstance(count := items[0].unalias(), exp.Count) or not _one_result_row(root):
        return None
    tables = result_tables(root, schema)
    if entity_key[0] not in tables or (len(tables) > 1 and not _preserves_unmatched(
        root, by_expression.values(), schema, entity_key[0], tables - {entity_key[0]},
    )):
        return None
    argument, guard, distinct = _aggregate_input(count)
    if guard is not None or not (isinstance(argument, exp.Star) and not distinct or (
        isinstance(argument, exp.Column) and column_owner(root, argument, schema) == entity_key
        and _column_not_null(schema, entity_key)
    )):
        return None
    if not distinct:
        keys = _lookup_keys(root, schema, (), {}, before_aggregation=True)
        if {column_owner(root, exp.column(c, table=a), schema) for a, c in keys} != {entity_key}:
            return None
    for term in _where_terms(root):
        missing = _exists_scope(term, by_expression, negated=True)
        if not missing:
            continue
        if isinstance(missing.expression, exp.Except):
            required, observed = missing.set_operation_scopes
            if not (_projects_only_column(required, schema, coverage.domain[0])
                    and _projects_only_column(observed, schema, coverage.domain[1])):
                continue
        else:
            required = missing
            observed = next((inner for item in _where_terms(required)
                             if (inner := _exists_scope(item, by_expression, negated=True))
                             and coverage.domain in _correlated_keys(inner, required, schema)), None)
        if not observed or coverage.entity not in _correlated_keys(observed, root, schema):
            continue
        if any(s.expression.args.get(k) for s in (required, observed) for k in ('limit', 'offset', 'having', 'group')):
            continue
        domain = _required_conditions(required, schema, by_expression)
        facts = _required_conditions(observed, schema, by_expression)
        if coverage.domain_filter in domain and coverage.fact_filters <= facts:
            return domain | facts
    return None


def _requires_missing_join_row(scope, schema, alias, source, join_keys, where_terms):
    for term in where_terms:
        if not isinstance(term, exp.Is) or not isinstance(term.expression, exp.Null):
            continue
        marker = _local_column(scope, term.this, schema)
        if not marker or marker[0] != alias:
            continue
        owner = column_owner(scope, term.this, schema)
        if marker in join_keys or (isinstance(source, exp.Table) and owner and _column_not_null(schema, owner)):
            return True
    return False


def _left_anti_join_filters(scope, schema, scopes, parent, child, where_terms):
    def from_joined_alias(column, owner, alias):
        return (column.table.casefold() == alias.casefold() if column.table else
                column_owner(scope, exp.column(column.name, table=alias), schema) == owner)

    for join in scope.expression.args.get("joins") or []:
        on = join.args.get("on")
        alias = join.this.alias_or_name
        source = scope.selected_sources.get(alias, (None, None))[1]
        if join.side != "LEFT" or on is None or source is None:
            continue
        if not any(isinstance(key, exp.EQ) and all(isinstance(col, exp.Column) for col in key.iter_expressions())
                   and {column_owner(scope, col, schema) for col in key.iter_expressions()} == {parent, child}
                   and any(from_joined_alias(col, child, alias) for col in key.iter_expressions()
                           if column_owner(scope, col, schema) == child)
                   for key in _conjuncts(on)):
            continue
        if _requires_missing_join_row(scope, schema, alias, source, {(alias, child[1].casefold())}, where_terms):
            filters = _conditions(on, scope, schema, scopes, frozenset())
            return filters | (_required_conditions(source, schema, scopes) if isinstance(source, Scope) else set())
    return None


def _absent_match_filters(root, schema, scopes_by_expression, link):
    """Find filters on a related match that the result explicitly excludes."""
    parent = (link["entity_table"], link["entity_column"])
    child = (link["fact_table"], link["fact_column"])
    pending, seen = [root], set()
    while pending:
        scope = pending.pop()
        if scope in seen:
            continue
        seen.add(scope)
        terms = list(_where_terms(scope))
        if (filters := _left_anti_join_filters(scope, schema, scopes_by_expression, parent, child, terms)) is not None:
            return filters
        for term in terms:
            if (inner := _exists_scope(term, scopes_by_expression)) and _correlated_keys(inner, scope, schema):
                pending.append(inner)
            if not isinstance(term, exp.Not):
                continue
            match = term.this.unnest()
            if isinstance(match, exp.Exists):
                inner = scopes_by_expression.get(id(match.this))
                if inner and (parent, child) in _correlated_keys(inner, scope, schema):
                    return _required_conditions(inner, schema, scopes_by_expression)
            if isinstance(match, exp.In) and isinstance(match.this, exp.Column) and (
                column_owner(scope, match.this, schema) == parent and isinstance(query := match.args.get("query"), exp.Subquery)
            ):
                inner = scopes_by_expression.get(id(query.this))
                output = inner.expression.selects if inner else []
                if len(output) == 1 and isinstance(key := output[0].unalias(), exp.Column) and (
                    column_owner(inner, key, schema) == child and _column_not_null(schema, child)
                    and len(inner.selected_sources) == 1 and not inner.expression.args.get("joins")
                ):
                    return _required_conditions(inner, schema, scopes_by_expression)
        if source := _projection_source(scope):
            pending.append(source)
    return None


def requested_absence_parent(request, schema, entity, fact):
    names = "|".join(re.escape(form).replace(r"\_", "[_ ]") for form in sorted(table_name_forms(fact)))
    if re.search(rf"\b(?:(?:with|have|has|had) no|without(?: any)?)\s+(?:matching\s+)?(?:{names})\b", request, re.I) or (
        re.search(r"\b(?:free|available|unoccupied)\b", request, re.I)
        and re.search(rf"\b(?:{names})\s+(?:block|prevent)\b", request, re.I)
    ):
        return entity
    if not re.search(rf"\b(?:never\s+(?:got|received|had)\s+(?:(?:a|an|any)(?:\s+single)?\s+(?:[a-z]+\s+)?)?|for which no\s+)(?:{names})\b",
                     request, re.I):
        return None
    parents = {fk["table"].casefold() for fk in schema[fact].get("foreign_keys", [])}
    candidates = [name for name in schema if name.casefold() in parents and any(
        re.search(rf"\b{re.escape(form)}\b", request, re.I) for form in table_name_forms(name)
    )]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and entity and any(re.search(rf'\b{re.escape(name)}\b', request, re.I) for name in table_name_forms(entity)):
        return entity
    return None


def _requested_absence_link(request, schema, entity, fact):
    parent = requested_absence_parent(request, schema, entity, fact)
    return resolve_metric_relationship(schema, parent, fact) if parent else None


def requested_slot_overlap(request, schema, entity):
    """Bind a numeric slot and its expressly stated blocking rows to a related interval table."""
    if not entity or not re.search(r'\b(?:free|available|unoccupied)\b', request, re.I):
        return None
    slot = re.search(rf'\b({NUMBER})\s+to\s+({NUMBER})\s+(?:time\s+)?slot\b', request, re.I)
    blocking = re.search(r'\bonly\s+([\w-]+)\s+([\w-]+)\s+(?:blocks?|prevents?)\b', request, re.I)
    if not slot or not blocking or (low := Decimal(slot[1])) >= (high := Decimal(slot[2])):
        return None
    touching = re.search(r'\btouching (?:endpoints|intervals) (?:are (?:fine|allowed)|do(?: not|n\'t) (?:count|overlap))\b',
                         request, re.I)
    if not touching and not re.search(
        rf"\bends? at {re.escape(slot[1])}\s+or\s+(?:starts?|begins?) at {re.escape(slot[2])}\s+"
        r"does(?: not|n't) (?:get in the way|block|conflict|overlap)\b", request, re.I,
    ):
        return None
    fact = _named_table(blocking[2], schema)
    if not fact or not (link := _requested_absence_link(request, schema, entity, fact)):
        return None
    endpoints = _interval_endpoints(schema, fact)
    status = [c for c in _direct_columns(schema, fact) if c.casefold() in OUTCOME_FIELDS]
    if not endpoints or len(status) != 1:
        return None
    numeric = {c['name'] for c in schema[fact]['columns'] if re.search(r'INT|REAL|FLOA|DOUB|NUM|DEC', c.get('type') or '', re.I)}
    if not set(endpoints) <= numeric:
        return None
    start, end = endpoints
    return link, {(fact, start, '<', high), (fact, end, '>', low), (fact, status[0], '=', _value(blocking[1]))}


def stated_absent_outcomes(request, schema, entity):
    """A named decision describes the rows inside NOT EXISTS; absence doesn't invert that decision."""
    if not entity or not re.search(r"\b(?:no|without|never)\b", request, re.I) or re.search(r"\bor\b", request, re.I):
        return set()
    outcomes = set()
    for match in re.finditer(r"\b(\w+)[. ](\w+)\s*(?:=\s*)?(['\"])([^'\"]+)\3", request, re.I):
        fact = _named_table(match[1], schema)
        if not fact or match[2].casefold() not in OUTCOME_FIELDS:
            continue
        column = next((c for c in _direct_columns(schema, fact) if c.casefold() == match[2].casefold()), None)
        if column and _requested_absence_link(request, schema, entity, fact):
            outcomes.add((fact, column, "=", match[4].casefold()))
    return outcomes


def _optional_match_filters(scope, facts, schema, scopes_by_expression):
    """An optional fact's ON/CTE filters define its contribution, not entity survival."""
    filters, seen = set(), set()
    while scope is not None and scope not in seen:
        seen.add(scope)
        for join in scope.expression.args.get("joins") or []:
            if join.side != "LEFT" or join.this.alias_or_name not in scope.selected_sources:
                continue
            _, source = scope.selected_sources[join.this.alias_or_name]
            if _unmatched_source_tables(source, schema) & facts:
                if on := join.args.get("on"):
                    filters |= _conditions(on, scope, schema, scopes_by_expression, frozenset())
                if isinstance(source, Scope):
                    filters |= _required_conditions(source, schema, scopes_by_expression)
        scope = _projection_source(scope)
    return {item for item in filters if item[0] in facts}


def _column_not_null(schema, owner):
    table, name = owner
    columns = schema[table].get("columns", [])
    single_pk = sum(bool(col.get("pk")) for col in columns) == 1
    return any(col["name"] == name and (col.get("not_null") or (
        single_pk and col.get("pk") and (col.get("type") or "").upper() == "INTEGER"
    )) for col in columns)


def _filters_out_nulls(scope, schema, owner):
    """Follow a filter through a single-source projection such as a CTE."""
    seen = set()
    while scope is not None and scope not in seen:
        seen.add(scope)
        where = scope.expression.args.get("where")
        for term in _conjuncts(where.this if where else None):
            if isinstance(term, exp.Not) and isinstance(test := term.this.unnest(), exp.Is):
                if (isinstance(test.expression, exp.Null) and isinstance(test.this, exp.Column)
                        and column_owner(scope, test.this, schema) == owner):
                    return True
        scope = _projection_source(scope)
    return False


def _count_of_unique_keys(scope, node, schema):
    """Recognize a count over a subquery that emits each eligible ID once."""
    if len(scope.selected_sources) != 1 or scope.expression.args.get("joins"):
        return set()
    source = next(iter(scope.selected_sources.values()))[1]
    if not isinstance(source, Scope) or source.set_operation_scopes:
        return set()
    select = source.expression
    group = select.args.get("group")
    if group and len(group.expressions) == 1 and not any(group.args.get(k) for k in ("cube", "rollup", "grouping_sets", "totals")):
        key = _clause_item(source, group.expressions[0], schema, grouping=True)
    elif select.args.get("distinct") and len(select.selects) == 1:
        key = select.selects[0].unalias()
    else:
        return set()
    owner = column_owner(source, key, schema) if isinstance(key, exp.Column) else None
    if owner is None:
        return set()
    argument = node.this
    matches_key = isinstance(argument, exp.Column) and column_owner(scope, argument, schema) == owner
    if isinstance(argument, exp.Star) or _sql_literal(argument) is not None:
        # A distinct NULL is still a row in the subquery. COUNT(key) ignores it.
        matches_key = _filters_out_nulls(source, schema, owner)
        if not matches_key and len(source.selected_sources) == 1 and not select.args.get("joins"):
            _, base = next(iter(source.selected_sources.values()))
            matches_key = isinstance(base, exp.Table) and _column_not_null(schema, owner)
    return {("COUNT", *owner, True)} if matches_key else set()


def _aggregate_input(node):
    """Unwrap the rows that contribute to a filtered aggregate or conditional count."""
    argument = node.this
    distinct = isinstance(argument, exp.Distinct)
    if distinct and len(argument.expressions) == 1:
        argument = argument.expressions[0]
    guard = node.parent.expression.this if isinstance(node.parent, exp.Filter) else None
    if isinstance(node, exp.Count) and isinstance(argument, exp.Case) and not argument.this:
        branches = argument.args.get("ifs") or []
        default = argument.args.get("default")
        if len(branches) == 1 and (default is None or isinstance(default, exp.Null)):
            condition = branches[0].this
            guard = exp.and_(guard, condition) if guard is not None else condition
            argument = branches[0].args["true"]
    return argument, guard, distinct


def _guarded_count_owner(scope, condition, schema):
    # A guaranteed comparison against a literal (or IS NOT NULL) excludes the NULL-extended row.
    owners = {table for table, _, op, _ in _conditions(condition, scope, schema, {}, frozenset()) if op != "is_null"}
    return next(iter(owners)) if len(owners) == 1 else None


def _count_star_bindings(schema, tables):
    bindings = {("COUNT", table, "*", False) for table in tables}
    if len(tables) == 1:
        table = next(iter(tables))
        bindings |= {("COUNT", table, column, False) for column in _direct_columns(schema, table)
                     if _column_not_null(schema, (table, column))}
    return bindings


def _aggregate_bindings(scope, node, schema):
    """The direct source column (or row count) measured by this aggregate."""
    argument, guard, distinct = _aggregate_input(node)
    unique = _count_of_unique_keys(scope, node, schema) if isinstance(node, exp.Count) and not (distinct or guard) else set()
    if (isinstance(node, exp.Count) and not distinct and isinstance(argument, exp.Column)
            and isinstance(argument.this, exp.Star)):
        # COUNT(r.*) parses as a qualified star column; resolve its alias like a column.
        tables = set()
        for source in _column_sources(scope, argument):
            if isinstance(source, Scope):
                tables |= result_tables(source, schema)
            elif table := relation_name(source, schema):
                tables.add(table)
        return _count_star_bindings(schema, tables) if len(scope.selected_sources) == 1 else {
            ("COUNT", table, "*", False) for table in tables}
    if isinstance(argument, exp.Column) and (owner := column_owner(scope, argument, schema)):
        fn_key = "STDDEV" if isinstance(node, (exp.Stddev, exp.StddevSamp, exp.StddevPop)) else node.key.upper()
        bindings = {(fn_key, *owner, distinct)}
        if isinstance(node, exp.Count) and (_column_not_null(schema, owner) or (
            not distinct and guard is None and _inner_join_key(scope, argument, schema)
        )):
            if not distinct or _lookup_keys(scope, schema, (), {}, before_aggregation=True) == {_local_column(scope, argument, schema)}:
                bindings.add(("COUNT", owner[0], "*", False))
        if isinstance(node, exp.Count) and not distinct:
            equivalents = _left_join_count_columns(scope, argument, schema, owner[0])
            if owner[1] in equivalents:
                bindings |= {('COUNT', owner[0], column, False) for column in equivalents | {'*'}}
        return bindings | unique
    if isinstance(node, exp.Count) and not distinct and (
        isinstance(argument, exp.Star) or _sql_literal(argument) is not None
    ):
        if guard is not None:
            table = _guarded_count_owner(scope, guard, schema)
            if not table:
                return set()
            return {("COUNT", table, "*", False)} | {("COUNT", table, column, False)
                    for column in _direct_columns(schema, table) if _column_not_null(schema, (table, column))}
        tables = result_tables(scope, schema)
        for join in scope.expression.args.get("joins") or []:
            if join.side == "FULL":
                return set()
            entry = scope.selected_sources.get(join.this.alias_or_name)
            if entry and join.side in {"LEFT", "RIGHT"}:
                joined = _unmatched_source_tables(entry[1], schema)
                tables = tables - joined if join.side == "LEFT" else tables & joined
        return _count_star_bindings(schema, tables) | unique
    if (isinstance(node, exp.Sum) and not distinct and guard is None and isinstance(argument, exp.Column)
            and not column_owner(scope, argument, schema)):
        derived_bindings = set()
        for src, projection, visited in _derived_expressions(scope, argument, frozenset()):
            if isinstance(projection, exp.Count) and not projection.args.get("distinct"):
                for tbl in result_tables(src, schema):
                    derived_bindings.add(("COUNT", tbl, "*", False))
            elif isinstance(projection, exp.Sum) and not projection.args.get("distinct"):
                derived_bindings |= {b for b in _aggregate_bindings(src, projection, schema) if b[0] == "SUM"}
        if derived_bindings:
            return derived_bindings
    return set()


def _aggregate_applies_filter(scope, node, schema, predicate, by_expression):
    argument, guard, _ = _aggregate_input(node)
    if _comparison_filter_applies(scope, guard, schema, predicate, by_expression):
        return True
    if predicate in _required_conditions(scope, schema, by_expression):
        return True
    key = _local_column(scope, argument, schema)
    return _optional_column_has_filter(scope, key, schema, predicate, by_expression)


def _optional_column_has_filter(scope, key, schema, predicate, by_expression):
    if not key:
        return False
    for join in scope.expression.args.get("joins") or []:
        if join.side != "LEFT" or join.this.alias_or_name != key[0]:
            continue
        if _comparison_filter_applies(scope, join.args.get("on"), schema, predicate, by_expression):
            return True
        source = scope.selected_sources[key[0]][1]
        return isinstance(source, Scope) and predicate in _required_conditions(source, schema, by_expression)
    return False


def _presence_condition(node):
    """Return the test that contributes exactly one or zero to the sum."""
    if not isinstance(node, exp.Sum) or not isinstance(case := node.this, exp.Case) or case.this:
        return None
    branches = case.args.get("ifs") or []
    if len(branches) != 1 or _sql_literal(case.args.get("default")) != 0 or _sql_literal(branches[0].args.get("true")) != 1:
        return None
    return branches[0].this.unnest()


def _presence_filter_binding(scope, node, schema, predicate, by_expression):
    if isinstance(node, exp.Count):
        # Counting a distinct parent key conditional on a related child's value counts
        # qualifying parents once, regardless of the number of matching children.
        argument, guard, distinct = _aggregate_input(node)
        if not distinct or not _comparison_filter_applies(scope, guard, schema, predicate, by_expression):
            return None
        parent_key = _local_column(scope, argument, schema)
        parent = column_owner(scope, argument, schema) if parent_key else None
        link = parent and resolve_metric_relationship(schema, parent[0], predicate[0])
        if not link or parent[1] != link['entity_column']:
            return None
        for join in scope.expression.args.get('joins') or []:
            child_alias = join.this.alias_or_name
            for child, other in _join_equalities(scope, join, schema, {parent_key[0]}):
                child_column = exp.column(child[1], table=child_alias)
                if (other == parent_key and column_owner(scope, child_column, schema) == (predicate[0], link['fact_column'])
                        and any(_local_column(scope, col, schema) == (child_alias, predicate[1].casefold())
                                for col in guard.find_all(exp.Column))):
                    return ('COUNT', *parent, True)
        return None
    condition = _presence_condition(node)
    if isinstance(condition, exp.Exists) and (inner := by_expression.get(id(condition.this))):
        if predicate not in _required_conditions(inner, schema, by_expression):
            return None
        for parent, child in _correlated_keys(inner, scope, schema):
            if child[0] == predicate[0] and parent[0] != child[0]:
                link = resolve_metric_relationship(schema, parent[0], child[0])
                if link and (link['entity_column'], link['fact_column']) == (parent[1], child[1]):
                    return ('COUNT', *child, False)
    if isinstance(condition, exp.Not) and isinstance(test := condition.this.unnest(), exp.Is) and isinstance(test.expression, exp.Null):
        key = test.this
        if isinstance(key, exp.Column) and (owner := column_owner(scope, key, schema)) and owner[0] == predicate[0]:
            if _optional_column_has_filter(scope, _local_column(scope, key, schema), schema, predicate, by_expression):
                return ('COUNT', *owner, False)
    return None


def _comparison_filter_applies(scope, condition, schema, predicate, by_expression):
    return condition is not None and predicate in _conditions(condition, scope, schema, by_expression, frozenset())


def _conditional_sum_guard(node):
    """Return the condition inside SUM(CASE WHEN cond THEN 1|100 [ELSE 0] END) or SUM(...) FILTER (WHERE cond)."""
    if isinstance(node.parent, exp.Filter) and node.parent.expression:
        cond = node.parent.expression.this
        return cond.unnest() if cond is not None else None
    if not isinstance(node, exp.Sum):
        return None
    inner = node.this.unnest() if node.this else None
    if not isinstance(inner, exp.Case) or inner.this:
        return None
    branches = inner.args.get("ifs") or []
    default = inner.args.get("default")
    if len(branches) != 1:
        return None
    if default is not None and not isinstance(default, exp.Null) and _sql_literal(default) != 0:
        return None
    if _sql_literal(branches[0].args.get("true")) not in (1, 100):
        return None
    return branches[0].this.unnest()


def _conditional_avg_guard(node):
    """Return the condition inside AVG(CASE WHEN cond THEN 1|100 ELSE 0 END) (requires ELSE 0)."""
    if not isinstance(node, exp.Avg):
        return None
    inner = node.this.unnest() if node.this else None
    if not isinstance(inner, exp.Case) or inner.this:
        return None
    branches = inner.args.get("ifs") or []
    default = inner.args.get("default")
    if len(branches) != 1 or _sql_literal(default) != 0:
        return None
    if _sql_literal(branches[0].args.get("true")) not in (1, 100):
        return None
    return branches[0].this.unnest()


def _ratio_expr_parts(scope, node, by_expression, seen=frozenset()):
    """Yield (expr_scope, numerator, denominator_or_None) for ratio/share projections."""
    if node is None:
        return
    node = node.unnest()
    while isinstance(node, (exp.Round, exp.Coalesce, exp.Cast, exp.TryCast)):
        node = node.this.unnest()
    if isinstance(node, exp.Case) and not node.this and len(node.args.get("ifs") or []) == 1 and node.args.get("default"):
        yield from _ratio_expr_parts(scope, node.args["default"], by_expression, seen)
        return
    if isinstance(node, exp.Div):
        yield scope, node.this.unnest(), node.expression.unnest()
        return
    if isinstance(node, exp.Mul):
        for arg in node.iter_expressions():
            u = arg.unnest()
            if isinstance(u, exp.Div):
                yield scope, u.this.unnest(), u.expression.unnest()
                return
        for arg in node.iter_expressions():
            yield from _ratio_expr_parts(scope, arg, by_expression, seen)
        return
    if isinstance(node, exp.Avg) and _conditional_avg_guard(node) is not None:
        yield scope, node, None
        return
    if isinstance(node, exp.Column) and scope not in seen:
        for source, projection, visited in _derived_expressions(scope, node, seen | {scope}):
            if source not in seen:
                yield from _ratio_expr_parts(source, projection, by_expression, visited)


def _node_aggregates(scope, expr, schema, by_expression, seen=frozenset()):
    """Collect (agg_scope, agg_node) reachable from expr within scope or derived sources."""
    if scope in seen or expr is None:
        return []
    seen = seen | {scope}
    out = []
    for sub in walk_in_scope(expr):
        if isinstance(sub, (exp.Count, exp.Sum, exp.Avg)):
            out.append((scope, sub))
        elif isinstance(sub, exp.Subquery) and (inner := by_expression.get(id(sub.this))) and _one_result_row(inner):
            for item in inner.expression.selects:
                out.extend(_node_aggregates(inner, item.unalias(), schema, by_expression, seen))
        elif isinstance(sub, exp.Column):
            for source, projection, visited in _derived_expressions(scope, sub, seen):
                out.extend(_node_aggregates(source, projection, schema, by_expression, visited))
    return out


def _conditional_metric_predicate_ok(root, schema, candidates, by_expression):
    """True when a scoped SELECT projects an unguarded aggregate alongside a conditional COUNT/SUM satisfying candidates."""
    for scope in _used_query_scopes(root, set()):
        has_unconditional = False
        guards = []
        for item in scope.expression.selects:
            for node in walk_in_scope(item.unalias()):
                if isinstance(node, exp.Sum):
                    cond = _conditional_sum_guard(node)
                    if cond is not None:
                        guards.append((scope, cond))
                    else:
                        has_unconditional = True
                elif isinstance(node, exp.Count):
                    _, cond, _ = _aggregate_input(node)
                    if cond is not None:
                        guards.append((scope, cond))
                    else:
                        has_unconditional = True
                elif isinstance(node, exp.Avg):
                    cond = _conditional_avg_guard(node)
                    if cond is not None:
                        guards.append((scope, cond))
                    else:
                        has_unconditional = True
        if has_unconditional and any(
            _comparison_filter_applies(g_scope, cond, schema, cand, by_expression)
            for g_scope, cond in guards
            for cand in candidates
        ):
            return True
    return False


def _conditional_ratio_predicate_ok(root, schema, candidates, by_expression):
    """True when any SELECT item computes a conditional ratio whose numerator proves candidates."""
    for item in root.expression.selects:
        for r_scope, num, denom in _ratio_expr_parts(root, item.unalias(), by_expression):
            if denom is not None and not any(
                isinstance(dnode, (exp.Count, exp.Sum, exp.Avg))
                for _, dnode in _node_aggregates(r_scope, denom, schema, by_expression)
            ):
                continue
            num_nodes = list(_node_aggregates(r_scope, num, schema, by_expression))
            if not num_nodes:
                seen_cols = set()
                stack = [(r_scope, num, {r_scope})]
                while stack:
                    c_sc, c_ex, c_seen = stack.pop()
                    for c_col in walk_in_scope(c_ex):
                        if isinstance(c_col, exp.Column) and not c_col.is_star:
                            for d_src, d_proj, d_seen in _derived_expressions(c_sc, c_col, c_seen):
                                if (id(d_src), d_proj) not in seen_cols:
                                    seen_cols.add((id(d_src), d_proj))
                                    found = list(_node_aggregates(d_src, d_proj, schema, by_expression))
                                    if found:
                                        num_nodes.extend(found)
                                    else:
                                        stack.append((d_src, d_proj, d_seen))
            for n_scope, n_node in num_nodes:
                cond = None
                if isinstance(n_node, exp.Count):
                    _, cond, _ = _aggregate_input(n_node)
                elif isinstance(n_node, exp.Sum):
                    cond = _conditional_sum_guard(n_node)
                elif isinstance(n_node, exp.Avg):
                    cond = _conditional_avg_guard(n_node)
                if cond is None:
                    continue
                if any(_comparison_filter_applies(n_scope, cond, schema, cand, by_expression) for cand in candidates):
                    return True
    return False


def _has_conditional_sum_projection(root, schema, table, column, by_expression):
    """True when root projects SUM(CASE WHEN ... THEN table.column [ELSE 0|NULL] END)."""
    target = (table.casefold(), column.casefold())
    for s_scope, node, _ in _returned_aggregates(root, schema, by_expression):
        if not isinstance(node, exp.Sum):
            continue
        arg = node.this.unnest() if node.this else None
        if not isinstance(arg, exp.Case) or arg.this is not None:
            continue
        ifs = arg.args.get("ifs") or []
        if not ifs:
            continue
        default = arg.args.get("default")
        if default is not None and not isinstance(default.unnest(), exp.Null) and _sql_literal(default.unnest()) != 0:
            continue
        matched = False
        valid = True
        for cond_if in ifs:
            val_expr = cond_if.args.get("true")
            val_expr = val_expr.unnest() if val_expr is not None else None
            if not isinstance(val_expr, exp.Column):
                valid = False
                break
            owner = column_owner(s_scope, val_expr, schema)
            if owner and (owner[0].casefold(), owner[1].casefold()) == target:
                matched = True
            else:
                valid = False
                break
        if valid and matched:
            return True
    return False


def _has_conditional_ratio_projection(root, schema, table, by_expression):
    """True when root projects a valid percentage/share ratio aggregating rows from table."""
    for item in root.expression.selects:
        for r_scope, num, denom in _ratio_expr_parts(root, item.unalias(), by_expression):
            num_aggs = _node_aggregates(r_scope, num, schema, by_expression)
            denom_aggs = _node_aggregates(r_scope, denom, schema, by_expression) if denom is not None else num_aggs
            if denom is not None and (not denom_aggs or not num_aggs):
                continue
            for s_scope, s_node in (*num_aggs, *denom_aggs):
                if table in result_tables(s_scope, schema):
                    return True
    return False


def _projection_aggregates(scope, schema, items=None, seen=frozenset(), *, predicate=None, by_expression=None):
    if scope in seen:
        return set()
    seen = seen | {scope}
    if scope.set_operation_scopes:
        left, right = scope.set_operation_scopes
        return _projection_aggregates(left, schema, seen=seen, predicate=predicate, by_expression=by_expression) & (
            _projection_aggregates(right, schema, seen=seen, predicate=predicate, by_expression=by_expression)
        )
    aggregates = set()
    for item in scope.expression.selects if items is None else items:
        for node in walk_in_scope(item):
            if isinstance(node, exp.Div) and not isinstance(node.parent, exp.Window):
                def _unwrap_agg(expr_node):
                    cur = expr_node.unnest() if expr_node is not None else None
                    while isinstance(cur, (exp.Nullif, exp.Cast, exp.TryCast, exp.Coalesce)):
                        cur = cur.this.unnest() if cur.this is not None else None
                    return cur

                num_agg = _unwrap_agg(node.this)
                den_agg = _unwrap_agg(node.expression)
                if isinstance(num_agg, exp.Sum) and isinstance(den_agg, (exp.Sum, exp.Count)):
                    num_b = _aggregate_bindings(scope, num_agg, schema)
                    den_b = _aggregate_bindings(scope, den_agg, schema)
                    for fn_n, tbl_n, col_n, d_n in num_b:
                        if fn_n == "SUM" and not d_n and any(
                            fn_d == "COUNT" and tbl_d == tbl_n and not d_d for fn_d, tbl_d, _, d_d in den_b
                        ):
                            avg_b = ("AVG", tbl_n, col_n, False)
                            if predicate is None or (tbl_n == predicate[0] and _aggregate_applies_filter(scope, num_agg, schema, predicate, by_expression)):
                                aggregates.add(avg_b)
            parent = node.parent.parent if isinstance(node.parent, exp.Filter) else node.parent
            if isinstance(node, AGGREGATES) and not isinstance(parent, exp.Window):
                bindings = _aggregate_bindings(scope, node, schema)
                if predicate is not None:
                    bindings = {binding for binding in bindings if binding[1] == predicate[0]}
                    if bindings and not _aggregate_applies_filter(scope, node, schema, predicate, by_expression):
                        bindings = set()
                    if presence := _presence_filter_binding(scope, node, schema, predicate, by_expression):
                        bindings.add(presence)
                aggregates |= bindings
            if (predicate is not None and isinstance(node, exp.Subquery) and (inner := by_expression.get(id(node.this)))
                    and _one_result_row(inner) and _correlated_keys(inner, scope, schema)):
                aggregates |= _projection_aggregates(inner, schema, seen=seen, predicate=predicate, by_expression=by_expression)
            for source, projection, visited in _derived_expressions(scope, node, seen):
                aggregates |= _projection_aggregates(source, schema, (projection,), visited - {source},
                                                     predicate=predicate, by_expression=by_expression)
        projection = item.unalias()
        if projection.is_star:
            sources = _column_sources(scope, projection) if isinstance(projection, exp.Column) else (
                source for _, source in scope.selected_sources.values()
            )
            for source in sources:
                if isinstance(source, Scope):
                    aggregates |= _projection_aggregates(source, schema, seen=seen, predicate=predicate,
                                                         by_expression=by_expression)
    return aggregates


def _derived_expressions(scope, node, seen):
    if not isinstance(node, exp.Column) or node.is_star:
        return
    for source in _column_sources(scope, node):
        if isinstance(source, Scope) and source not in seen:
            for projection in _projected(source, node.name):
                if projection.is_star:
                    qualifier = projection.table if isinstance(projection, exp.Column) else None
                    projection = exp.column(node.name, table=qualifier)
                yield source, projection, seen | {source}


def _uses_amount_product(scope, node, schema, operands, seen):
    node = node.unnest()
    if isinstance(node, exp.Cast):
        return _uses_amount_product(scope, node.this, schema, operands, seen)
    if isinstance(node, (exp.Case, exp.If)):
        branches = []
        if isinstance(node, exp.Case):
            branches.extend(if_node.args.get("true") for if_node in (node.args.get("ifs") or []) if if_node.args.get("true") is not None)
            if node.args.get("default") is not None:
                branches.append(node.args.get("default"))
        else:
            for key in ("true", "false"):
                if node.args.get(key) is not None:
                    branches.append(node.args[key])
        return bool(branches) and any(_uses_amount_product(scope, b, schema, operands, seen) for b in branches)
    if isinstance(node, exp.Coalesce):
        args = [node.this, *(node.expressions or [])]
        return any(a is not None and _uses_amount_product(scope, a, schema, operands, seen) for a in args)
    if isinstance(node, exp.Mul) and all(isinstance(arg.unnest(), exp.Column) for arg in node.iter_expressions()):
        return {column_owner(scope, arg.unnest(), schema) for arg in node.iter_expressions()} == operands
    return any(_uses_amount_product(src, expr, schema, operands, visited)
               for src, expr, visited in _derived_expressions(scope, node, seen))


def amount_product_sum(scope, node, schema, columns):
    node = node.unnest()
    if isinstance(node, exp.Filter):
        node = node.this.unnest()
    return isinstance(node, exp.Sum) and _uses_amount_product(
        scope, node.this, schema, {tuple(col) for col in columns}, {scope},
    )


def _matches_amount_product(scope, node, schema, columns, seen):
    node = node.unnest()
    if isinstance(node, exp.Round) and _sql_literal(node.args.get("decimals")) == 2:
        return _matches_amount_product(scope, node.this, schema, columns, seen)
    if isinstance(node, exp.Coalesce) and len(node.expressions) == 1 and _sql_literal(node.expressions[0]) == 0:
        return _matches_amount_product(scope, node.this, schema, columns, seen)
    return amount_product_sum(scope, node, schema, columns) or any(
        _matches_amount_product(src, expr, schema, columns, visited)
        for src, expr, visited in _derived_expressions(scope, node, seen)
    )


def _returns_amount_product(scope, schema, columns):
    if scope.set_operation_scopes:
        return all(_returns_amount_product(branch, schema, columns) for branch in scope.set_operation_scopes)
    return any(_matches_amount_product(scope, item.unalias(), schema, columns, {scope})
               for item in scope.expression.selects)


def _product_rank_projection_error(root, scopes, schema, state, step, columns):
    """Product-ranked steps project exactly their output contract (item 4).

    Allowed: the amount-product measure itself, executed plain measures
    (step aggregates / spec plain measures, incl. a separately requested
    operand SUM), and present label/group outputs. Hidden group keys stay
    internal via the existing hide-key rule. Unresolvable projections
    (stars, set operations, computed items with no aggregate) decline:
    existing shape checks own them. Only positively-uncontracted
    projections reject, so plain/non-ranked product steps are untouched.
    """
    if root.set_operation_scopes:
        return None
    selects = root.expression.selects
    if any(item.unalias().is_star for item in selects):
        return None
    operands = {(str(t).casefold(), str(c).casefold()) for t, c in columns}
    if len(operands) != 2:
        return None
    quantity, price = (".".join(pair) for pair in columns)
    request = " ".join([state.get("user_request") or "",
                        *(state.get("clarifications") or [])])
    groups = {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
              for g in step.get("group_by") or [] if isinstance(g, dict)}
    executed = {(str(a.get("function") or "").upper(), str(a.get("table") or "").casefold(),
                 str(a.get("column") or "").casefold())
                for a in step.get("aggregates") or [] if isinstance(a, dict)}
    spec = state.get("spec") or {}
    # A requested label need not be a grouping key or a separate NONE measure.
    # Keep negated output clauses out of the positive label matcher.
    entity = step.get("target_entity") or spec.get("entity")
    if entity in schema:
        positive = re.sub(r"\b(?:no|not|never|don['\u2019]t|without|except|exclud\w*|omit\w*)\b[^.!?;]*",
                          "", request, flags=re.I)
        groups.update((t.casefold(), c.casefold()) for t, c in _stated_entity_labels(positive, schema, entity))
    for g in spec.get("group_by") or []:
        if isinstance(g, dict):
            groups.add((str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold()))
    for m in spec.get("measures") or []:
        if not isinstance(m, dict) or "*" in (m.get("formula") or ""):
            continue
        col = m.get("column") or {}
        if not isinstance(col, dict) or not col.get("table") or not col.get("column"):
            continue
        owner = (str(col["table"]).casefold(), str(col["column"]).casefold())
        if str(m.get("aggregate") or "").upper() == "NONE":
            groups.add(owner)
        else:
            executed.add((str(m.get("aggregate") or "").upper(), *owner))
    by_expression = {id(scope.expression): scope for scope in scopes}

    def _aggregate_reject(scope, agg):
        if amount_product_sum(scope, agg, schema, columns):
            return None
        bindings = {(f.upper(), t.casefold(), c.casefold())
                    for f, t, c, _distinct in _aggregate_bindings(scope, agg, schema)}
        if not bindings:
            return None  # Decline: existing checks own unresolvable aggregates.
        if bindings & executed:
            return None
        if isinstance(agg, exp.Sum) and any(
                (t, c) in operands and separate_sum_requested(request, c)
                for _f, t, c in bindings):
            return None  # Separately requested plain operand SUM stays.
        operand_bindings = {b for b in bindings if b[1:] in operands}
        extra = min(operand_bindings or bindings, key=str)
        return (f"Return only the requested columns and SUM({quantity} * {price}) as the "
                f"product measure. Do not project an extra {extra[1]}.{extra[2]} aggregate.")

    # Heading contract (rank/product steps only): when the spec declares the
    # product measure by name, its heading must be that name -- not a
    # model/planner-decorated variant (e.g. customer_-prefixed result_name
    # copied as the column alias). Decline when no spec product measure is
    # declared, when the projection is unaliased/computed, or when the user
    # explicitly named the heading (existing requested-columns contract owns it).
    spec_product_headings = set()
    for m in spec.get("measures") or []:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        if str(m.get("aggregate") or "").upper() != "SUM":
            continue
        _formula = (m.get("formula") or "").strip().strip("()").strip()
        _formula = re.sub(r"^sum\s*\(", "", _formula, flags=re.I).rstrip(")").strip()
        _terms = {t.strip().casefold() for t in _formula.split("*") if t.strip()}
        if _terms == {f"{t}.{c}" for t, c in operands}:
            spec_product_headings.add(str(m["name"]).casefold())
    _user_named = set(requested_result_columns(request))

    for item in selects:
        node = item.unalias()
        if _matches_amount_product(root, node, schema, columns, {root}):
            if spec_product_headings and item.alias and item.alias.casefold() not in spec_product_headings \
                    and item.alias.casefold() not in _user_named:
                expected_heading = sorted(spec_product_headings)[0]
                return (f"Alias SUM({quantity} * {price}) as {expected_heading}, the spec measure name. "
                        f"Do not alias it {item.alias}; keep the requested heading exactly.")
            continue
        if isinstance(node, exp.Column):
            aggs = list(_returned_aggregates(root, schema, by_expression, items=[item]))
            if aggs:
                for scope, agg, _peak in aggs:
                    if error := _aggregate_reject(scope, agg):
                        return error
                continue
            owner = column_owner(root, node, schema)
            if owner is None:
                continue
            owner_cf = (owner[0].casefold(), owner[1].casefold())
            if owner_cf in groups:
                continue
            return (f"Return only the requested columns and SUM({quantity} * {price}) as the "
                    f"product measure. Do not project {owner[0]}.{owner[1]} unless requested.")
        for scope, agg, _peak in _returned_aggregates(root, schema, by_expression, items=[item]):
            if error := _aggregate_reject(scope, agg):
                return error
    return None


def requested_distinct_id(request, schema):
    """Bind a scalar distinct-entity count only when its identifier is unambiguous."""
    match = re.search(r"(?:^|[.!?;\n])\s*(?:please\s+)?how many (?:distinct|unique) ([\w-]+)\b", request, re.I)
    if not match or not match[1].casefold().endswith("s") or re.search(
        r"\b(?:per|(?:for|in) each|grouped by|broken down by)\b", request[match.end():], re.I,
    ):
        return None
    noun = re.sub(r"[_-]", "", match[1].casefold())
    names = {noun, noun.removesuffix("s")}
    if noun.endswith("ies"):
        names.add(noun[:-3] + "y")
    keys = {name + suffix for name in names for suffix in ("id", "key")}
    owners = [(table, col) for table in schema for col in _direct_columns(schema, table)
              if re.sub(r"[_-]", "", col.casefold()) in keys]
    return owners[0] if len(owners) == 1 else None


def requested_only_column(request, schema):
    """Bind a single named output field, optionally followed by its sort direction."""
    match = re.search(
        r"\b(?:(?:list|return|show(?:\s+me)?|give\s+me|include|display)\s+(?:only|just)|"
        r"(?:only|just)\s+(?:list|return|show|display))\s+(?:the\s+)?"
        r"(?:(?P<table>\w+)\.)?[`\"]?(?P<column>\w+)[`\"]?"
        r"(?:\s+once (?:each|per \w+))?(?:,?\s+in\s+(?P<direction>ascending|descending|alphabetical)(?:\s+order)?)?"
        r"(?=\s*(?:[?!;]|\.(?:\s|$)|,\s*(?:sorted|ordered)\b|$))",
        request, re.I,
    )
    if not match:
        match = re.search(r"\b(?:show|list|return|display)\s+each\s+(?:(?P<table>\w+)\.)?[`\"]?(?P<column>\w+)[`\"]?\s+once"
                          r"(?:,?\s+(?:sorted|ordered)\s+(?P<direction>ascending|descending|alphabetically))?"
                          r"(?=\s*(?:[.!?;]|$))", request, re.I)
    if not match:
        # A list of one named field for entities that satisfy a condition is
        # still one output column, even when that condition has its own groups.
        match = re.search(r"\blist\s+(?:(?P<table>\w+)\.)?[`\"]?(?P<column>\w+)[`\"]?"
                          r"\s+for\s+\w+\s+(?:where|that|which)\b", request, re.I)
    if not match:
        # Prefer a schema-resolved name column when the projection uses prose.
        label = re.search(r"\b(?:list|show|return)\s+(?:the\s+)?([\w ]+?)\s+names?\s+where\b", request, re.I)
        if not label:
            label = re.search(r"\b(?:(?:i|we) (?:only|just) (?:need|want)|(?:list|return|give me) (?:only|just)) "
                              r"(?:the )?(\w+) names?\b(?: once each)?(?:,? (alphabetically))?(?=\s*(?:[.?!;]|$))", request, re.I)
        if label:
            noun = label[1].casefold()
            owners = [(table, col) for table in schema if noun in table_name_forms(table)
                       for col in _direct_columns(schema, table) if col.casefold() in {"name", noun.replace(" ", "_") + "_name"}]
            if not owners:
                owners = [(table, col) for table in schema for col in _direct_columns(schema, table)
                          if col.casefold() in {noun, noun + "_name"}]
            if len(owners) == 1:
                table, column = owners[0]
                return table, column, False if label.lastindex == 2 else None
        return None
    owners = [(table, col) for table in schema for col in _direct_columns(schema, table)
              if col.casefold() == match["column"].casefold()
              and (not match["table"] or table.casefold() == match["table"].casefold())]
    if len(owners) == 1:
        direction = match.groupdict().get("direction")
        table, column = owners[0]
        return table, column, direction.casefold() == "descending" if direction else None
    return None


def requests_scalar_percentage(request):
    return bool(re.search(r"\b(?:return|show|give(?: me)?)\s+(?:one|a single)\s+(?:column (?:named|called) )?percentage\b",
                          request, re.I))


def requested_result_columns(request):
    """An explicit final list of identifiers (including user-named computed columns)."""
    match = re.search(r"\breturn\s+(?:(?:just|only)\s+)?(?P<names>[a-z_]\w*(?:(?:,\s*(?:and\s+)?|\s+and\s+)[a-z_]\w*)+)"
                      r"(?=\s*(?:,?\s*(?:ordered|sorted)\s+by\b|[.!?;]|$))", request, re.I)
    if match:
        return re.split(r",\s*(?:and\s+)?|\s+and\s+", match["names"].casefold())
    return []


def aggregate_heading(function, table, column, proposed, request, *, single_metric, derive=True):
    """Use explicit output names when given; otherwise identify the aggregate by its bound input."""
    labels = re.findall(
        r'''\b(?:call|label|name|alias)\s+(?:it|the (?:result|count|column|measure))\s+(?:as\s+)?'''
        r'''(?:["`]([^"`]+)["`]|([a-z_]\w*))''', request, re.I,
    )
    names = [quoted or bare for quoted, bare in labels]
    if single_metric and len(names) == 1:
        return names[0]
    if proposed and (proposed.casefold() in requested_result_columns(request)
                     or any(name.casefold() == proposed.casefold() for name in names)
                     or re.search(rf'''\b(?:as|named|called|labeled|labelled|heading)\s+["`']?{re.escape(proposed)}(?:["`']|\b)''',
                                  request, re.I)):
        return proposed
    if not derive:
        return proposed
    return f'{table}_count' if function == 'COUNT' and column == '*' else f'{function.lower()}_{column}'


def normalize_scalar_count_heading(expression, schema, request):
    if not isinstance(expression, exp.Select) or len(expression.selects) != 1 or expression.args.get('group'):
        return None
    item = expression.selects[0]
    count = item.unalias()
    if not isinstance(count, exp.Count):
        return None
    scopes = traverse_scope(expression)
    if not scopes:
        return None
    root = scopes[-1]
    if isinstance(count.this, exp.Star) and len(root.selected_sources) == 1:
        source = next(iter(root.selected_sources.values()))[1]
        entity = relation_name(source, schema) if isinstance(source, exp.Table) else None
        if entity and requests_fact_count(request, entity) and any(
            requested_absence_parent(request, schema, entity, fact) == entity for fact in schema if fact != entity
        ):
            heading = aggregate_heading('COUNT', entity, '*', item.alias, request,
                                        single_metric=True, derive=bool(item.alias))
            return _replace_projection_heading(expression, item, heading)
    if not isinstance(count.this, exp.Distinct):
        return None
    args = count.this.expressions
    if len(args) != 1 or not isinstance(args[0], exp.Column):
        return None
    owner = column_owner(root, args[0], schema)
    if not owner:
        return None
    heading = aggregate_heading('COUNT_DISTINCT', *owner, item.alias, request, single_metric=True)
    return _replace_projection_heading(expression, item, heading)


def normalize_grouped_total_heading(expression, schema, request):
    """Identify a directly requested grouped total by the name of its source field."""
    if not isinstance(expression, exp.Select) or not expression.args.get('group'):
        return None
    sums = [item for item in expression.selects if isinstance(item.unalias(), exp.Sum)]
    if len(sums) != 1 or any(item is not sums[0] and not isinstance(item.unalias(), exp.Column)
                             for item in expression.selects):
        return None
    item, = sums
    argument = item.unalias().this
    if not isinstance(argument, exp.Column):
        return None
    scopes = traverse_scope(expression)
    if not scopes or not (owner := column_owner(scopes[-1], argument, schema)):
        return None
    table, column = owner
    if not re.search(rf'\b(?:sum|total)\s+(?:of\s+)?(?:{re.escape(table)}\.)?\b{re.escape(column)}\b', request, re.I):
        return None
    heading = aggregate_heading('SUM', table, column, item.alias, request, single_metric=True)
    return _replace_projection_heading(expression, item, heading)


def _replace_projection_heading(expression, item, heading):
    if not heading or heading == item.alias:
        return None
    if any(not col.table and col.name.casefold() in {item.alias.casefold(), heading.casefold()}
           for col in expression.find_all(exp.Column)):
        return None  # Renaming a referenced SQL alias could change the selection or ordering.
    if any(other is not item and other.output_name.casefold() == heading.casefold() for other in expression.selects):
        return None
    items = [exp.alias_(item.unalias(), heading, quoted=True) if other is item else other for other in expression.selects]
    return expression.select(*items, append=False).sql(dialect='sqlite')


_SUM_DIFFERENCE = re.compile(r"\b(?:sum\s+of|(?P<positive>positive\s+part\s+of))\s+"
                             r"[`\"]?(\w+)[`\"]?\s+minus\s+[`\"]?(\w+)[`\"]?\b"
                             r"(?!\s*(?:[-+*/]|minus\b|plus\b|times\b|divided\b))", re.I)


def requested_sum_difference(request, schema):
    """Bind an explicitly supplied per-row subtraction when both operands have a unique source."""
    matches = list(_SUM_DIFFERENCE.finditer(request))
    if len(matches) != 1:
        return None
    match = matches[0]
    left, right = (name.casefold() for name in match.groups()[1:])
    candidates = []
    for table in schema:
        columns = {col.casefold(): col for col in _direct_columns(schema, table)}
        if left != right and left in columns and right in columns:
            candidates.append((table, columns[left], columns[right], bool(match["positive"])))
    return candidates[0] if len(candidates) == 1 else None


def separate_sum_requested(request, column):
    return re.search(rf"\b(?:sum|total)\s+(?:of\s+)?[`\"]?{re.escape(column)}\b", _SUM_DIFFERENCE.sub("", request), re.I)


def invented_operand_zero_bounds(request, predicates, formula):
    """Find a zero floor on an operand only described as known outside the formula."""
    table, left, right, clipped = formula
    if not clipped:
        return set()
    eligibility = _SUM_DIFFERENCE.sub("", request)
    known = set()
    for column in (left, right):
        name = re.escape(column).replace("_", "[_ ]")
        other, matches = re.subn(rf"\bknown\s+[`\"]?{name}\b[`\"]?", "", eligibility, flags=re.I)
        if matches and not re.search(rf"\b{name}\b", other, re.I):
            known.add((table, column))
    return {p for p in predicates if p[:2] in known and p[2] in {">", ">="} and p[3] in (0, "0")}


def _row_difference(scope, node, schema, formula):
    table, left, right = formula
    node = node.unnest()
    if not isinstance(node, exp.Sub) or not all(isinstance(arg, exp.Column) for arg in (node.this, node.expression)):
        return False
    lhs, rhs = (_local_column(scope, arg, schema) for arg in (node.this, node.expression))
    return (lhs and rhs and lhs[0] == rhs[0] and column_owner(scope, node.this, schema) == (table, left)
            and column_owner(scope, node.expression, schema) == (table, right))


def _clipped_difference(scope, node, schema, formula):
    if isinstance(node, exp.Greatest):
        args = list(node.iter_expressions())
        return len(args) == 2 and any(_sql_literal(zero) == 0 and _row_difference(scope, diff, schema, formula)
                                      for zero, diff in (args, args[::-1]))
    if isinstance(node, exp.Case) and not node.this and len(node.args["ifs"]) == 1:
        branch = node.args["ifs"][0]
        test, diff = branch.this.unnest(), branch.args["true"].unnest()
        if _sql_literal(node.args.get("default")) != 0 or not _row_difference(scope, diff, schema, formula):
            return False
        left, right = test.this, test.expression
        if isinstance(test, (exp.LT, exp.LTE)):
            left, right = right, left
        if isinstance(test, (exp.GT, exp.GTE, exp.LT, exp.LTE)):
            return (left.unnest() == diff and _sql_literal(right) == 0) or (
                left.unnest() == diff.this and right.unnest() == diff.expression
            )
    return False


def _sum_difference_filters(scope, node, schema, formula, by_expression, seen, *, inside_sum=False, needs_zero=False):
    """Return the proved filters on a row-wise sum, or None if the formula does not match."""
    node = node.unnest()
    if inside_sum:
        matches = _clipped_difference if formula[3] else _row_difference
        if matches(scope, node, schema, formula[:3]):
            return set()
        if isinstance(node, exp.Case) and not node.this and len(node.args["ifs"]) == 1:
            branch = node.args["ifs"][0]
            fallback = node.args.get("default")
            value = branch.args["true"]
            if (fallback is None or isinstance(fallback, exp.Null) or _sql_literal(fallback) == 0) and matches(
                scope, value.unnest(), schema, formula[:3],
            ):
                aliases = {key[0] for column in value.find_all(exp.Column) if (key := _local_column(scope, column, schema))}
                terms = (term for term in _conjuncts(branch.this) if all(
                    (key := _local_column(scope, column, schema)) and key[0] in aliases for column in term.find_all(exp.Column)
                ))
                return set().union(*(_conditions(term, scope, schema, by_expression, frozenset()) for term in terms))
    else:
        if isinstance(node, exp.Sum) and not needs_zero:
            return _sum_difference_filters(scope, node.this, schema, formula, by_expression, seen, inside_sum=True)
        if isinstance(node, exp.Coalesce) and len(node.expressions) == 1 and _sql_literal(node.expressions[0]) == 0:
            return _sum_difference_filters(scope, node.this, schema, formula, by_expression, seen)
        if isinstance(node, exp.Subquery):
            inner = by_expression.get(id(node.this))
            if inner and _one_result_row(inner) and _correlated_keys(inner, scope, schema) and len(node.this.selects) == 1:
                filters = _sum_difference_filters(inner, node.this.selects[0].unalias(), schema, formula,
                                                  by_expression, seen | {inner}, needs_zero=needs_zero)
                if filters is not None:
                    return filters | _required_conditions(inner, schema, by_expression)
    for source, projection, visited in _derived_expressions(scope, node, seen):
        filters = _sum_difference_filters(source, projection, schema, formula, by_expression, visited,
                                          inside_sum=inside_sum, needs_zero=needs_zero)
        if filters is not None:
            return filters
    return None


def _percentage_ratio(scope, node, decimals, needs_zero, seen):
    """Find the returned division, including a rounding/empty-population wrapper."""
    node = node.unnest()
    if isinstance(node, exp.Round):
        places = _sql_literal(node.args.get("decimals"))
        if decimals is None or places == decimals or (decimals == 0 and places is None):
            return _percentage_ratio(scope, node.this, None, needs_zero, seen)
    elif isinstance(node, exp.Coalesce) and len(node.expressions) == 1 and _sql_literal(node.expressions[0]) == 0:
        return _percentage_ratio(scope, node.this, decimals, False, seen)
    elif isinstance(node, exp.Case) and not node.this and len(node.args.get("ifs") or []) == 1:
        branch = node.args["ifs"][0]
        test = branch.this.unnest()
        if isinstance(test, exp.EQ) and _sql_literal(branch.args.get("true")) == 0 and node.args.get("default"):
            ratio = _percentage_ratio(scope, node.args["default"], decimals, False, seen)
            if ratio and ratio[0] == scope and any(
                    _sql_literal(zero) == 0 and denominator.unnest() == ratio[1].expression.unnest()
                              for zero, denominator in ((test.this, test.expression), (test.expression, test.this))):
                return ratio
    elif isinstance(node, exp.Div) and decimals is None and not needs_zero:
        # The common percentage form scales the numerator before dividing.
        numerator = node.this.unnest()
        if isinstance(numerator, exp.Mul) and sum(_sql_literal(arg) == 100 for arg in numerator.iter_expressions()) == 1:
            return scope, node
    elif isinstance(node, exp.Column):
        for source, projection, visited in _derived_expressions(scope, node, seen):
            if ratio := _percentage_ratio(source, projection, decimals, needs_zero, visited):
                return ratio
    return None


def _one_result_row(scope, seen=frozenset()):
    if scope in seen or scope.set_operation_scopes:
        return False
    select = scope.expression
    if any(select.args.get(key) for key in ("group", "having", "qualify", "limit", "offset")):
        return False
    if not select.args.get("from_") or any(
        isinstance(node, exp.AggFunc) and not isinstance(node.parent, exp.Window)
        for item in select.selects for node in walk_in_scope(item)
    ):
        return not select.args.get("where") or bool(select.args.get("from_"))
    source = _projection_source(scope)
    return bool(source and not select.args.get("where") and _one_result_row(source, seen | {scope}))


@dataclass(frozen=True)
class PercentageCohorts:
    entity: str
    keys: set
    base_filters: set
    member_filters: set
    distinct_days: tuple | None
    member_absent: bool
    member_link: tuple | None = None  # (base row key, child foreign key) when the member qualifies an event.


@dataclass(frozen=True)
class _CohortFact:
    table: str
    filters: set
    distinct_days: bool
    absent: bool = False


def _cohort_date(clause, schema, table):
    dates = {field["name"] for field in schema[table]["columns"] if re.search(
        r"(?:^|_)(?:date|time|timestamp)$|_(?:on|at)$", field["name"], re.I,
    ) or (field.get("type") or "").upper() in {"DATE", "DATETIME", "TIMESTAMP"}}
    named = {name for name in dates if re.search(rf"\b{re.escape(name)}\b", clause, re.I)}
    dates = named or dates
    return (table, next(iter(dates))) if len(dates) == 1 else None


def _cohort_month(clause):
    match = re.search(rf"\b({'|'.join(MONTHS)})\s+(\d{{4}})\b", clause, re.I)
    if not match:
        return None
    return f"{match[2]}-{MONTHS[match[1].casefold()]:02d}"


_CALENDAR_PERIOD = re.compile(rf"\b(?:during|in|for)\s+(?:(?:the\s+)?(?:calendar year|year|month of)\s+)?"
                              rf"(?:(?P<month>{'|'.join(MONTHS)})\s+)?(?P<year>\d{{4}})\b", re.I)


def requested_date_interval(request, schema, target=None):
    """Bind one calendar period to a named field or an unambiguous date on the requested relation."""
    iso = r'\d{4}-\d{2}-\d{2}'
    explicit = re.search(rf'\b(?:(\w+)\.)?(\w+)\s+(?:dates?\s+)?from\s+({iso})\s+inclusive\s+to\s+({iso})\s+exclusive\b', request, re.I)
    if explicit:
        table, column, start, end = explicit.groups()
        if len(re.findall(iso, request)) != 2:
            return None
        owners = [(t, c) for t in schema if not table or t.casefold() == table.casefold()
                  for c in _direct_columns(schema, t) if c.casefold() == column.casefold()]
        try:
            if date.fromisoformat(start) >= date.fromisoformat(end):
                return None
        except ValueError:
            return None
    else:
        period = _CALENDAR_PERIOD.search(request)
        if not period or len(re.findall(r'\b\d{4}\b', request)) != 1 or re.search(iso, request):
            return None
        if re.search(r'\b(?:fiscal|quarter|except|excluding)\b', request, re.I):
            return None
        owners = [field for t in schema if (field := _cohort_date(request, schema, t))
                  and re.search(rf'\b{re.escape(field[1])}\b', request, re.I)]
        if not owners:
            # Anchor an implicit field to the subject immediately before the period. A date on
            # another table is not evidence for a release, placement or other requested event.
            before = re.split(r'[.!?;,]', request[:period.start()])[-1].strip()
            relations = [t for t in schema if any(re.search(rf'\b{re.escape(name)}(?:\s+[\w-]+){{0,2}}$', before, re.I)
                                                  for name in table_name_forms(t))]
            if len(relations) != 1:
                return None
            table, = relations
            dates = {c['name'] for c in schema[table]['columns'] if (c.get('type') or '').upper() in {'TIMESTAMP', 'DATETIME', 'DATE'}}
            if target:
                dates.update(s['column'] for s in fresh_samples(database_path(target)) if s.get('table') == table
                             and s.get('column') in _direct_columns(schema, table) and s.get('role') == 'time'
                             and s.get('values') and all(isinstance(v, str) and re.fullmatch(r'\d{4}-\d\d-\d\d(?:[ T].+)?', v)
                                                         for v in s['values']))
            owners = [(table, c) for c in dates]
        try:
            year = int(period['year'])
            if period['month']:
                start, end = _month_bounds(f"{year:04d}-{MONTHS[period['month'].casefold()]:02d}")
            else:
                start, end = date(year, 1, 1).isoformat(), date(year + 1, 1, 1).isoformat()
        except ValueError:
            return None
    return (*owners[0], start, end) if len(owners) == 1 else None


def explicit_calendar_month(request):
    """Recognise one explicit calendar month in text, without binding a field.

    Mirrors requested_date_interval's calendar guards (one year token, no ISO
    date, no fiscal/quarter/exclusion); binding to a typed schema column, a
    user-named field, or fresh time-role evidence remains that function's job.
    Returns (start, end) ISO bounds or None.
    """
    request = request or ""
    period = _CALENDAR_PERIOD.search(request)
    if not period or not period["month"]:
        return None
    if len(re.findall(r"\b\d{4}\b", request)) != 1 or re.search(r"\d{4}-\d{2}-\d{2}", request):
        return None
    if re.search(r"\b(?:fiscal|quarter|except|excluding)\b", request, re.I):
        return None
    try:
        return _month_bounds(f"{int(period['year']):04d}-{MONTHS[period['month'].casefold()]:02d}")
    except ValueError:
        return None


def ground_spec_interval(spec, interval):
    if not interval:
        return spec
    table, column, start, end = interval
    ref = {'table': table, 'column': column}
    timed = spec.get('time_range') or {}
    if timed and timed['column'] != ref:
        return spec
    last_day = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    month = start[:7] if start.endswith('-01') and _month_bounds(start[:7]) == (start, end) else None
    pair = rf'''\s*[\[(]?\s*['"]?{start}['"]?\s*(?:[,|]|\band\b|\s+)\s*['"]?(?:{end}|{last_day}(?:[ T]23:59:59)?)['"]?\s*[\])]?\s*'''
    filters = []
    for f in spec.get('filters') or []:
        op, value = f['operator'], f.get('value')
        if f['column'] == ref and ((op == '>=' and value == start) or (op == '<' and value == end)
                or (op in {'<=', '<'} and value == last_day)
                or (month and op == 'like' and value in {month + '%', month + '-%'})
                or (op in {'between', 'in'} and re.fullmatch(pair, str(value), re.I))):
            continue
        filters.append(f)
    if not timed and len(filters) == len(spec.get('filters') or []):
        return spec
    return {**spec, 'filters': filters, 'time_range': {'meaning': timed.get('meaning') or 'requested calendar interval',
            'column': ref, 'start': start, 'end': end}}


def ground_calendar_month_bounds(request, predicates, *, interval=None):
    """Normalize bounds on the planner's date field without changing explicit additional cutoffs."""
    if interval:
        table, column, start, end = interval
        fields = {(table, column)}
    else:
        if not (month := _cohort_month(request)) or re.search(r"\b\d{4}-\d\d-\d\d\b", request):
            return predicates
        try:
            start, end = _month_bounds(month)
        except ValueError:
            return predicates
        fields = {(p['table'], p['column']) for p in predicates if p['operator'] == '>=' and p['value'] == start}
    last_day = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    return [dict(p, operator='<', value=end) if p['operator'] in {'<', '<='} and p['value'] == last_day
            and (p['table'], p['column']) in fields else p for p in predicates]


def _cohort_literal_filters(clause, schema, table):
    clause = re.sub(rf"\b({COUNT_TOKEN})\s+or more\b", r"at least \1", clause, flags=re.I)
    filters, _ = _explicit_requirements(re.sub(r"\bwas\b", "is", clause, flags=re.I), schema, table)
    status = {col for col in _direct_columns(schema, table) if col.casefold() in OUTCOME_FIELDS}
    names = "|".join(re.escape(name) for name in sorted(table_name_forms(table)))
    if len(status) == 1 and not re.search(r"\b(?:or|not|without|except|exclud\w*)\b", clause, re.I):
        match = re.search(rf"\b({'|'.join(sorted(OUTCOME_VALUES))})\s+(?:{names})\b", clause, re.I)
        if match:
            filters.add((table, next(iter(status)), "=", match[1].casefold()))
    return filters


def _dated_fact_filters(clause, schema, fact, day):
    month = _cohort_month(clause)
    # Preserve an adjacent status and fact name in either "verified March 2026 events" or "March 2026 verified events".
    without_month = re.sub(rf"\b(?:{'|'.join(MONTHS)})\s+\d{{4}}\s+", "", clause, flags=re.I)
    filters = _cohort_literal_filters(without_month, schema, fact)
    if month and day:
        try:
            start, end = _month_bounds(month)
        except ValueError:
            return filters
        filters.update({(*day, ">=", start), (*day, "<", end)})
    return filters


def requested_adjacent_dates(request, schema):
    if not re.search(r'\b(?:two|2) consecutive calendar (?:dates|days)\b', request, re.I):
        return None
    subject = re.search(r'\bwhich\s+(\w+)', request, re.I)
    entity = _named_table(subject[1], schema) if subject else None
    if not entity:
        return None
    facts = [t for t in schema if t != entity and any(re.search(rf'\b{re.escape(form)}\b', request, re.I)
                                                       for form in table_name_forms(t))]
    if len(facts) != 1 or not (day := _cohort_date(request, schema, facts[0])):
        return None
    link = resolve_metric_relationship(schema, entity, facts[0])
    if link:
        return link, day, _dated_fact_filters(request.split('?')[0], schema, facts[0], day)


def _calendar_projection(scope, node, schema, day, seen, *, prefix_only=False):
    column = _date_part(node.unnest(), 10, prefix_only=prefix_only)
    if isinstance(column, exp.Column) and column_owner(scope, column, schema) == day:
        return True
    return any(_calendar_projection(source, item, schema, day, visited, prefix_only=prefix_only)
               for source, item, visited in _derived_expressions(scope, node, seen))


def _neighbor_day(scope, node, schema, day, key, direction, filters, by_expression, seen):
    if isinstance(node, exp.Window) and isinstance(node.this, (exp.Lead, exp.Lag)):
        partition = node.args.get('partition_by') or []
        order = node.args.get('order')
        if (len(partition) != 1 or not isinstance(partition[0], exp.Column) or column_owner(scope, partition[0], schema) != key
                or not order or len(order.expressions) != 1 or node.this.args.get('default') is not None
                or node.this.args.get('offset') and _sql_literal(node.this.args['offset']) != 1):
            return False
        first = order.expressions[0]
        later = isinstance(node.this, exp.Lead) != bool(first.args.get('desc'))
        return (later == (direction == 1) and filters <= _required_conditions(scope, schema, by_expression)
                and all(_calendar_projection(scope, col, schema, day, seen) for col in (node.this.this, first.this)))
    return any(_neighbor_day(src, item, schema, day, key, direction, filters, by_expression, visited)
               for src, item, visited in _derived_expressions(scope, node, seen))


def _eligible_date_alias(scope, node, schema, day, filters, terms, by_expression, *, shifted):
    column = node if isinstance(node, exp.Column) else _date_part(node, 10)
    local = _local_column(scope, column, schema)
    if not local or not (_calendar_projection(scope, node, schema, day, {scope}) or
                         (shifted and column_owner(scope, column, schema) == day)):
        return None
    alias = local[0]
    _, source = scope.selected_sources[alias]
    applied = _required_conditions(source, schema, by_expression) if isinstance(source, Scope) else set()
    for term in terms:
        columns = list(term.find_all(exp.Column))
        if columns and all((local := _local_column(scope, col, schema)) and local[0] == alias for col in columns):
            applied |= _conditions(term, scope, schema, by_expression, frozenset())
    return alias if filters <= applied else None


def _adjacent_dates_error(root, schema, spec, by_expression):
    link, day, filters = spec
    key = link['fact_table'], link['fact_column']
    # Two aliases of the same eligible dates guarantee that both ends satisfy the
    # same month and status. Require a one-day comparison and an equality on entity.
    for scope in _used_query_scopes(root, set()):
        terms = list(_where_terms(scope))
        for join in scope.expression.args.get('joins') or []:
            if not join.side:
                terms.extend(_conjuncts(join.args.get('on')))
        equalities = [term for term in terms if isinstance(term, exp.EQ)]
        for term in equalities:
            for shift, other in ((term.this, term.expression), (term.expression, term.this)):
                if not (isinstance(shift, exp.Anonymous) and shift.name.casefold() == 'date' and len(shift.expressions) == 2
                        and _sql_literal(shift.expressions[1]) in {'+1 day', '-1 day', '+1 days', '-1 days'}):
                    continue
                dates = [shift.expressions[0], other]
                if (all(isinstance(col, exp.Column) for col in dates)
                        and _column_sources(scope, dates[0]) == _column_sources(scope, dates[1])):
                    shift_by = 1 if _sql_literal(shift.expressions[1]).startswith('+') else -1
                    for current, neighbor, direction in ((dates[0], other, shift_by), (other, dates[0], -shift_by)):
                        if (_calendar_projection(scope, current, schema, day, {scope}) and
                                _neighbor_day(scope, neighbor, schema, day, key, direction, filters, by_expression, {scope})):
                            return None
                aliases = {_eligible_date_alias(scope, col, schema, day, filters, terms, by_expression, shifted=i == 0)
                           for i, col in enumerate(dates)}
                if len(aliases) != 2 or None in aliases:
                    continue
                pairs, endpoints = [], set()
                for equality in equalities:
                    columns = [equality.this, equality.expression]
                    if not all(isinstance(col, exp.Column) and col.table for col in columns):
                        continue
                    pairs.append(tuple((col.table, col.name.casefold()) for col in columns))
                    endpoints.update((col.table, col.name.casefold()) for col in columns if col.table in aliases
                                     and column_owner(scope, col, schema) == key)
                # a.key = parent.id = b.key is as strong as a.key = b.key. Retain SQL aliases:
                # two independent rows of the same parent table do not establish equality.
                if any(other[0] != start[0] for start in endpoints
                       for other in endpoints & _equivalent_owners(start, pairs)):
                    return None
    return (f"Select eligible {key[0]} rows into one CTE with DISTINCT {key[1]} and DATE({day[1]}) AS day. "
            f"Join that CTE as a and b ON a.{key[1]}=b.{key[1]} AND b.day=DATE(a.day,'+1 day'). "
            f"Join {link['entity_table']} on its key and return each matching entity once. Other dates do not disqualify the pair.")


def requested_percentage_cohorts(request, schema):
    """Bind a stated base population and a dated qualifying child to declared entity keys."""
    match = re.search(r"\b(?:of|among)\s+(?:the\s+)?(?P<entity>\w+)\b(?P<base>[^.!?;]+?),\s*"
                      r"(?:what|which) percentage\s+(?P<member>[^.!?;]+)", request, re.I)
    if not match:
        match = re.search(r"\b(?:look at|consider|among)\s+(?:the\s+)?(?P<entity>\w+)\b(?P<base>[^.!?;]+)[.?]\s*"
                          r"what percentage of (?:those|these) (?P=entity)\s+(?P<member>[^.!?;]+)", request, re.I)
    if not match or not (base_month := _cohort_month(match["base"])):
        return None
    base, member = match["base"], match["member"]
    absence = re.match(r"\s*(?:(?:had|has|have)\s+no\s+(?!(?:more|fewer|less)\b)|"
                       r"(?:did|does|do)\s+not\s+have\s+(?:(?:a|an|any)\s+)?)", member, re.I)
    if absence:
        member = member[absence.end():]
    if any(re.search(r"\b(?:no|not|without|never)\b", re.sub(r"'[^']*'|\"[^\"]*\"", " ", clause), re.I)
           for clause in (base, member)):
        return None
    entities = [table for table in schema if match["entity"].casefold() in table_name_forms(table)]
    if len(entities) != 1:
        return None
    entity = entities[0]
    identity = _entity_identity(schema, entity, ())
    if len(identity) != 1:
        return None
    links = {table: link for table in schema if (link := resolve_metric_relationship(schema, entity, table))
             and (entity, link["entity_column"]) in identity}
    subject = re.search(r"\s+(?:on|against|for)\s+(?:any of\s+)?(?:their|those|these)\s+(.+)$", member, re.I) if absence else None
    if subject:
        member = member[:subject.start()]
    facts = {}
    for role, clause in (("base", base), ("member", member)):
        names = [table for table in links if any(re.search(rf"\b{re.escape(form)}\b", clause, re.I)
                                                  for form in table_name_forms(table))]
        if len(names) > 1:
            return None
        facts[role] = names[0] if names else None
    member_fact = facts["member"]
    base_fact = facts["base"]
    if not base_fact:
        # Verbs like "visited" or "fired" can identify the event through its date column.
        event_dates = [table for table in links if (day := _cohort_date(base, schema, table))
                       and re.search(rf"\b{re.escape(re.sub(r'_(?:on|at|date|time|timestamp)$', '', day[1]))}\b",
                                     base, re.I)]
        base_fact = event_dates[0] if len(event_dates) == 1 else member_fact if len(links) == 1 else None
    member_link = None
    if subject and base_fact and not member_fact:
        children = [t for t in schema if any(re.search(rf"\b{re.escape(form)}\b", member, re.I) for form in table_name_forms(t))]
        if len(children) != 1 or not any(re.search(rf"\b{re.escape(form)}\b", subject[1], re.I) for form in table_name_forms(base_fact)):
            return None
        member_fact = children[0]
        link = resolve_metric_relationship(schema, base_fact, member_fact)
        if not link or (base_fact, link["entity_column"]) not in _entity_identity(schema, base_fact, ()):
            return None
        member_link = ((base_fact, link["entity_column"]), (member_fact, link["fact_column"]))
    if not member_fact or not base_fact or not (base_date := _cohort_date(base, schema, base_fact)):
        return None
    member_month = _cohort_month(member)
    if not member_month and re.search(r"\b(?:that|the same) month\b", member, re.I):
        member_month = base_month
    member_date = _cohort_date(member, schema, member_fact) if member_month else None
    if member_month and (member_date is None or (not absence and base_fact == member_fact and base_month != member_month)):
        return None
    base_filters = _cohort_literal_filters(base, schema, base_fact)
    member_filters = _cohort_literal_filters(member, schema, member_fact)
    if not member_filters or (not absence and member_filters <= base_filters):
        return None
    try:
        start, end = _month_bounds(base_month)
        base_filters |= {(*base_date, ">=", start), (*base_date, "<", end)}
        if member_date:
            start, end = _month_bounds(member_month)
            member_filters |= {(*member_date, ">=", start), (*member_date, "<", end)}
    except ValueError:
        return None
    minimum = re.search(rf"\b(?:at least\s+({COUNT_TOKEN})|({COUNT_TOKEN})\s+or more)\s+"
                        r"(?:distinct|different)\s+calendar\s+(?:dates|days)\b", base, re.I)
    days = None
    if minimum:
        number = (minimum[1] or minimum[2]).casefold()
        days = (base_date, int(number) if number.isdecimal() else COUNT_WORDS[number])
    keys = identity | {(base_fact, links[base_fact]["fact_column"])}
    if member_link:
        # “Those readings” inherits the stated population; “their verified March readings” restates it.
        if "their" in subject[0].casefold().split():
            months = {MONTHS[word] for word in re.findall(r"\w+", subject[1].casefold()) if word in MONTHS}
            qualifiers = {str(v) for _, _, op, v in base_filters if op == "="}
            if months != {int(base_month[-2:])} or not qualifiers <= set(subject[1].casefold().split()):
                return None
        member_filters |= base_filters
    else:
        keys.add((member_fact, links[member_fact]["fact_column"]))
    return PercentageCohorts(entity, keys, base_filters, member_filters, days, bool(absence), member_link)


def _percentage_count(scope, node, by_expression, seen):
    """Trace one side of the ratio to its own aggregate, through scalar aliases and subqueries."""
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.Cast) or (isinstance(node, exp.Nullif) and _sql_literal(node.expression) == 0):
        return _percentage_count(scope, node.this, by_expression, seen)
    if isinstance(node, exp.Filter):
        node = node.this
    if isinstance(node, exp.Count) or _presence_condition(node) is not None:
        return (scope, node) if _one_result_row(scope) else None
    if isinstance(node, exp.Subquery):
        inner = by_expression.get(id(node.this))
        if inner and inner not in seen and len(inner.expression.selects) == 1:
            return _percentage_count(inner, inner.expression.selects[0].unalias(), by_expression, seen | {inner})
    for source, item, visited in _derived_expressions(scope, node, seen):
        if count := _percentage_count(source, item, by_expression, visited):
            return count
    return None


def _cohort_join_scope(scope, term, schema, keys, connected, by_expression):
    if inner := _exists_scope(term, by_expression):
        if inner.expression.args.get("group") or not _one_result_row(inner):
            for remote, local in _correlated_columns(inner, scope, schema):
                if _local_column(scope, remote, schema) in connected and column_owner(inner, local, schema) in keys:
                    return inner, _local_column(inner, local, schema)
    if isinstance(term, exp.In) and isinstance(query := term.args.get("query"), exp.Subquery):
        inner = by_expression.get(id(query.this))
        items = inner.expression.selects if inner else []
        if (len(items) == 1 and _local_column(scope, term.this, schema) in connected
                and (key := _local_column(inner, column := items[0].unalias(), schema))
                and column_owner(inner, column, schema) in keys):
            return inner, key
    return None


def _cohort_day_counts(scope, schema, cohort):
    if not cohort.distinct_days:
        return
    _, minimum = cohort.distinct_days
    for count, keys, threshold in _group_count_minimums(scope, schema):
        if (len(keys) == 1 and isinstance(key := keys[0], exp.Column)
                and column_owner(scope, key, schema) in cohort.keys and threshold == minimum
                and isinstance(count.this, exp.Distinct) and len(count.this.expressions) == 1):
            yield key, count.this.expressions[0].unnest()


def _cohort_calendar_days(scope, schema, cohort, connected):
    for group_key, expression in _cohort_day_counts(scope, schema, cohort):
        column = expression if isinstance(expression, exp.Column) else _date_part(expression, 10)
        if (_local_column(scope, group_key, schema) in connected
                and _calendar_projection(scope, expression, schema, cohort.distinct_days[0], {scope})
                and (key := _local_column(scope, column, schema))):
            return key[0]
    return None


def _qualify_columns(term, alias):
    term = term.copy()
    for column in term.find_all(exp.Column):
        column.set("table", exp.to_identifier(alias, quoted=True))
    return term


def _cohort_event_filters(scope, schema, event, entity_key, new_alias, required):
    """Carry the outer event's eligibility into a second scan of the same events."""
    terms = list(_where_terms(scope))
    for join in scope.expression.args.get("joins") or []:
        if join.side:
            return None
        terms.extend(_conjuncts(join.args.get("on")))
    filters, bindings = [], set()
    for term in terms:
        columns = [c for c in walk_in_scope(term) if isinstance(c, exp.Column)]
        local = [c for c in columns if (key := _local_column(scope, c, schema)) and key[0] == event]
        if not local:
            continue
        if len(local) == len(columns) and not term.find(exp.Query):
            bindings |= _conditions(term, scope, schema, {}, frozenset())
            filters.append(_qualify_columns(term, new_alias))
        elif any(c.name.casefold() != entity_key.casefold() for c in local):
            return None  # Only the entity's membership in the outer population may be left outside.
    return filters if required <= bindings else None


def _normalize_event_absence(root, scopes, schema, cohort):
    """When the draft tests a child of one event, test all eligible events of that entity instead."""
    ratio = _percentage_ratio(root, root.expression.selects[0].unalias(), None, False, {root})
    if not ratio or ratio[0] is not root or not _one_result_row(root):
        return False
    numerator = next(arg.unnest() for arg in ratio[1].this.unnest().iter_expressions() if _sql_literal(arg) != 100)
    denominator = ratio[1].expression.unnest()
    if isinstance(denominator, exp.Nullif) and _sql_literal(denominator.expression) == 0:
        denominator = denominator.this.unnest()
    if not isinstance(denominator, exp.Count):
        return False
    condition = _aggregate_input(numerator)[1] if isinstance(numerator, exp.Count) else _presence_condition(numerator)
    member = _exists_scope(condition, {id(s.expression): s for s in scopes}, negated=True)
    if not member or len(member.selected_sources) != 1 or any(member.expression.args.get(name) for name in (
        "group", "having", "limit", "offset", "with_",
    )) or len(member.expression.selects) != 1 or _sql_literal(member.expression.selects[0]) != 1:
        return False
    (event_table, event_id), (child_table, _) = cohort.member_link
    edges = list(_correlated_columns(member, root, schema))
    if len(edges) != 1 or _correlated_keys(member, root, schema) != {cohort.member_link}:
        return False
    remote, local = edges[0]
    event = _local_column(root, remote, schema)[0]
    event_source = root.selected_sources[event][1]
    child_alias, (_, child_source) = next(iter(member.selected_sources.items()))
    if (not isinstance(event_source, exp.Table) or relation_name(event_source, schema) != event_table
            or not isinstance(child_source, exp.Table) or relation_name(child_source, schema) != child_table):
        return False
    entity_fk = next(col for table, col in cohort.keys if table == event_table)
    entity_key = exp.column(entity_fk, table=event, quoted=True)
    if not _column_not_null(schema, (event_table, entity_fk)):
        return False
    # Keep unrelated denominators and conditional measures on the regular rejection/retry path.
    for count in (denominator, numerator):
        if isinstance(count, exp.Count):
            argument, _, distinct = _aggregate_input(count)
            if not (isinstance(argument, exp.Star) and not distinct) and _local_column(root, argument, schema) != (event, entity_fk.casefold()):
                return False
    alias = "matching_event"
    if alias in {name.casefold() for name in (*member.selected_sources, *root.selected_sources)}:
        return False
    filters = _cohort_event_filters(root, schema, event, entity_fk, alias, cohort.base_filters)
    if filters is None:
        return False
    for term in _where_terms(member):
        if term is remote.parent:
            continue
        if term.find(exp.Query) or not all(_local_column(member, c, schema) for c in term.find_all(exp.Column)):
            return False
        filters.append(_qualify_columns(term, child_alias))
    match = (exp.select(exp.Literal.number(1)).from_(child_source)
             .join(exp.alias_(event_source, alias, table=True),
                   on=exp.column(local.name, table=child_alias, quoted=True).eq(exp.column(event_id, table=alias, quoted=True)))
             .where(exp.column(entity_fk, table=alias, quoted=True).eq(entity_key), *filters))
    qualifies = exp.case().when(exp.not_(exp.Exists(this=match)), entity_key)
    numerator.replace(exp.Count(this=exp.Distinct(expressions=[qualifies])))
    denominator.replace(exp.Count(this=exp.Distinct(expressions=[entity_key.copy()])))
    return True


def normalize_percentage_sql(expression, schema, request, clarifications=()):
    """Apply the stated date/entity grain and label before independently verifying the amended SQL."""
    if not (isinstance(expression, exp.Select) and len(expression.selects) == 1 and requests_scalar_percentage(request)):
        return None
    cohort = requested_percentage_cohorts(request, schema)
    if not cohort:
        return None
    amended = expression.copy()
    changed = False
    try:
        if cohort.distinct_days:
            for scope in traverse_scope(amended):
                for _, column in _cohort_day_counts(scope, schema, cohort):
                    if isinstance(column, exp.Column) and column_owner(scope, column, schema) == cohort.distinct_days[0]:
                        column.replace(exp.Date(this=column.copy()))
                        changed = True
        if cohort.member_link and cohort.member_absent:
            scopes = traverse_scope(amended)
            changed = _normalize_event_absence(scopes[-1], scopes, schema, cohort) or changed
        item = amended.selects[0]
        alias = item.alias.casefold()
        label_requested = re.search(r"\b(?:as|call\w*|name\w*|label\w*|alias\w*|heading)\b",
                                    " ".join([request, *clarifications]), re.I)
        if alias != "percentage" and not label_requested and not any(
            not col.table and col.name.casefold() == alias for col in amended.find_all(exp.Column)
        ):
            item.replace(exp.alias_(item.unalias().copy(), "percentage"))
            changed = True
        return amended.sql(dialect="sqlite") if changed else None
    except (SqlglotError, RecursionError):
        # Leave SQL we cannot normalize to the ordinary verifier and retry path.
        return None


def _cohort_paths(scope, counted_key, schema, cohort, by_expression, guard=None, matched_alias=None,
                  inherited=frozenset(), days=False, seen=frozenset()):
    """Follow the counted key through its own joins and filters, keeping fact aliases separate."""
    if scope in seen or scope.set_operation_scopes:
        return []
    seen = seen | {scope}
    terms = [*_where_terms(scope), *_conjuncts(guard)]
    matched_aliases = {matched_alias}
    for term in terms:
        if (isinstance(term, exp.Not) and isinstance(test := term.this.unnest(), exp.Is)
                and isinstance(test.expression, exp.Null) and (key := _local_column(scope, test.this, schema))):
            matched_aliases.add(key[0])
        elif type(term) in COMPARISONS and _conditions(term, scope, schema, {}, frozenset()):
            matched_aliases.update(key[0] for col in walk_in_scope(term) if (key := _local_column(scope, col, schema)))
    sources = dict(scope.selected_sources)
    base = scope.expression.args.get("from_")
    previous = {base.this.alias_or_name} if base else set()
    equalities = []
    for join in scope.expression.args.get("joins") or []:
        alias = join.this.alias_or_name
        if join.side and (join.side != "LEFT" or alias not in matched_aliases):
            sources.pop(alias, None)
        else:
            terms.extend(_conjuncts(join.args.get("on")))
            equalities.extend(_join_equalities(scope, join, schema, previous))
            previous.add(alias)
    for term in terms:
        if isinstance(term, exp.EQ):
            left = _local_column(scope, term.this.unnest(), schema)
            right = _local_column(scope, term.expression.unnest(), schema)
            if left and right and left[0] in sources and right[0] in sources:
                equalities.append((left, right))
    pairs = {(left, right) for left, right in equalities if all(
        column_owner(scope, exp.column(field, table=alias), schema) in cohort.keys for alias, field in (left, right)
    )}
    connected = _equivalent_owners(counted_key, pairs)

    calendar_alias = _cohort_calendar_days(scope, schema, cohort, connected)
    paths = []
    filters_by_alias = {alias: set() for alias in sources}
    for term in terms:
        if not isinstance(term, exp.Not):
            if match := _cohort_join_scope(scope, term, schema, cohort.keys, connected, by_expression):
                paths.extend(_cohort_paths(*match, schema, cohort, by_expression, seen=seen))
        elif inner := _exists_scope(term, by_expression, negated=True):
            if any(inner.expression.args.get(arg) for arg in ("group", "having", "limit", "offset")):
                continue
            if match := _cohort_join_scope(scope, term.this.unnest(), schema, cohort.keys, connected, by_expression):
                if cohort.member_link and len(inner.selected_sources) == 2 and cohort.member_link in _join_key_pairs(inner, schema):
                    owner = column_owner(inner, exp.column(match[1][1], table=match[1][0]), schema)
                    parent, child = cohort.member_link
                    if owner and owner[0] == parent[0]:
                        paths.append(_CohortFact(child[0], _required_conditions(inner, schema, by_expression), False, absent=True))
                elif len(inner.selected_sources) == 1:
                    paths.extend(replace(path, absent=True) for path in
                                 _cohort_paths(*match, schema, cohort, by_expression, seen=seen) if not path.absent)
        aliases = {_local_column(scope, col, schema) for col in walk_in_scope(term) if isinstance(col, exp.Column)}
        aliases = {key[0] if key else None for key in aliases}
        if len(aliases) == 1 and (alias := next(iter(aliases))) in sources:
            filters_by_alias[alias] |= _conditions(term, scope, schema, {}, frozenset())

    for alias, field in sorted(connected):
        if alias not in sources:
            continue
        _, source = sources[alias]
        filters = filters_by_alias[alias] | inherited
        counts_days = calendar_alias == alias or days
        if isinstance(source, Scope):
            carry = len(source.selected_sources) == 1
            for item in _projected(source, field):
                column = exp.column(field, table=item.table if isinstance(item, exp.Column) else None) if item.is_star else item
                if inner_key := _local_column(source, column, schema):
                    paths.extend(_cohort_paths(source, inner_key, schema, cohort, by_expression,
                                               inherited=filters if carry else frozenset(), days=counts_days and carry, seen=seen))
        elif table := relation_name(source, schema):
            paths.append(_CohortFact(table, {item for item in filters if item[0] == table}, counts_days))
    return paths


def _counted_cohort(operand, scope, schema, by_expression, cohort):
    traced = _percentage_count(scope, operand, by_expression, {scope})
    if not traced:
        return None
    scope, count = traced
    if isinstance(count, exp.Count):
        argument, guard, distinct = _aggregate_input(count)
    else:
        argument, guard, distinct = exp.Star(), _presence_condition(count), False
    key = _local_column(scope, argument, schema)
    matched_alias = key[0] if key else None
    if distinct:
        if not key or column_owner(scope, argument, schema) not in cohort.keys:
            return None
    else:
        row_keys = _lookup_keys(scope, schema, (), {}, before_aggregation=True)
        if len(row_keys) != 1 or (key and key not in row_keys):
            return None
        key = next(iter(row_keys))
        alias, field = key
        owner = column_owner(scope, exp.column(field, table=alias), schema)
        if owner not in cohort.keys or (
            not matched_alias and not isinstance(argument, exp.Star) and _sql_literal(argument) is None
        ):
            return None
        if not matched_alias and not (_column_not_null(schema, owner) or _filters_out_nulls(scope, schema, owner)):
            return None
    return _cohort_paths(scope, key, schema, cohort, by_expression, guard=guard, matched_alias=matched_alias)


def _check_percentage_cohorts(scope, ratio, schema, by_expression, cohort):
    scale, numerator = sorted(ratio.this.unnest().iter_expressions(), key=lambda arg: _sql_literal(arg) != 100)
    if scale.is_int and not any(isinstance(node, exp.Cast) and node.to.this in {
        exp.DType.FLOAT, exp.DType.DOUBLE,
    } for node in (numerator.unnest(), ratio.expression.unnest())):
        return "Use 100.0 to keep fractional percentages in SQLite."
    for operand, filtered in ((ratio.expression, False), (numerator, True)):
        paths = _counted_cohort(operand, scope, schema, by_expression, cohort)
        if paths is None:
            return f"Count each {cohort.entity} key once in both parts of the percentage. Use distinct keys or one row per key."
        expected = cohort.base_filters | cohort.member_filters if filtered and not cohort.member_absent else cohort.base_filters
        for fact in sorted({item[0] for item in expected}):
            required = {item for item in expected if item[0] == fact}
            check_days = cohort.distinct_days and cohort.distinct_days[0][0] == fact
            if not any(not path.absent and path.table == fact and required <= path.filters
                       and (not check_days or path.distinct_days) for path in paths):
                name = "numerator" if filtered else "denominator"
                detail = " and count distinct calendar dates before counting entities" if check_days else ""
                return f"Apply the requested {fact} eligibility to the {name}{detail}. Keep a fact's filters on the same rows."
        if filtered and cohort.member_absent and not any(
            path.absent and path.filters == cohort.member_filters for path in paths
        ):
            return "Use a correlated NOT EXISTS on the qualifying rows to count eligible entities with no match."
        if not filtered:
            member_columns = {item[:2] for item in cohort.member_filters}
            member_only_tables = {table for table, _ in member_columns} - {item[0] for item in cohort.base_filters}
            if any(path.table in member_only_tables or any(item[:2] in member_columns for item in path.filters - cohort.base_filters)
                   for path in paths):
                return "Use the full eligible population in the denominator. Apply the qualifying condition only to the numerator."
    return None


def _check_scalar_percentage(root, request, schema, by_expression, cohort):
    rounding = re.search(rf"\bround(?:ed)?\s+to\s+({COUNT_TOKEN})\s+decimal", request, re.I)
    decimals = None
    if rounding:
        token = rounding[1].casefold()
        decimals = int(token) if token.isdecimal() else COUNT_WORDS[token]
    zero = bool(re.search(r"\b(?:or|return|show|use)\s+(?:zero|0)\s+(?:if|when)\b|"
                          r"\bif (?:none|nobody|no\b)[^.!?;]*?,\s*(?:use|return|show)\s+(?:zero|0)\b", request, re.I))
    items = root.expression.selects
    if len(items) == 1 and _one_result_row(root):
        if ratio := _percentage_ratio(root, items[0].unalias(), decimals, zero, {root}):
            return _check_percentage_cohorts(*ratio, schema, by_expression, cohort) if cohort else None
    precision = f" rounded to {decimals} decimal places" if decimals is not None else ""
    fallback = " and return zero when the denominator is empty" if zero else ""
    return (f"Return one percentage{precision}{fallback}. Divide 100.0 times the qualifying count by the "
            "full eligible count; keep both counts out of the final SELECT list.")


def _scalar_source_filters(root, schema, by_expression):
    """Filters on the related rows contributing to a scalar calculation."""
    def used_filters(scope, item, seen):
        filters = set()
        for node in walk_in_scope(item):
            if isinstance(node, exp.Exists):
                filters |= _conditions(node, scope, schema, by_expression, seen)
            if isinstance(node, exp.Subquery) and (inner := by_expression.get(id(node.this))):
                filters |= _required_conditions(inner, schema, by_expression, seen)
            for source, projection, visited in _derived_expressions(scope, node, seen):
                filters |= used_filters(source, projection, visited)
        return filters

    return set().union(*(used_filters(root, item, {root}) for item in root.expression.selects))


def requested_median(request, schema):
    match = re.search(r"\bmedian\s+(?:of\s+(?:the\s+)?)?[`\"]?(\w+)\b", request, re.I)
    if not match:
        return None
    owners = [(table, col) for table in schema for col in _direct_columns(schema, table)
              if col.casefold() == match[1].casefold()]
    return owners[0] if len(owners) == 1 else None


def requested_known_average(request, schema):
    match = re.search(r"\b(?:average|mean)\s+(?:of\s+(?:the\s+)?)?known\s+[`\"]?(\w+)\b", request, re.I)
    if not match:
        return None
    owners = [(t, c) for t in schema for c in _direct_columns(schema, t) if c.casefold() == match[1].casefold()]
    return owners[0] if len(owners) == 1 else None


def _compared_average_key(root, request, schema, reading, by_expression):
    """An average used to select individual rows is not an output measure or result group."""
    match = re.search(r"\b(exceed(?:s|ed)?|above|greater than|longer than|below|less than|shorter than)\s+"
                      r"(?:the )?(?:average|mean)\b[^?!;.]*?\b(?:the|that) same (\w+)", request, re.I)
    if not match or root.expression.args.get('group') or not (parent := _named_table(match[2], schema)):
        return None
    link = resolve_metric_relationship(schema, parent, reading[0])
    if not link:
        return None
    key = reading[0], link['fact_column']
    below = match[1].casefold() in {'below', 'less than', 'shorter than'}
    required = _dated_fact_filters(request.split('?')[0], schema, reading[0], _cohort_date(request, schema, reading[0]))
    outer_filters = _required_conditions(root, schema, by_expression)
    for term in _where_terms(root):
        if not isinstance(term, (exp.GT, exp.LT)):
            continue
        value, average = (term.this, term.expression) if isinstance(term, exp.LT) == below else (term.expression, term.this)
        if not isinstance(value, exp.Column) or column_owner(root, value, schema) != reading:
            continue
        if not isinstance(average, exp.Subquery) or not (inner := by_expression.get(id(average.this))):
            continue
        items = inner.expression.selects
        if (len(items) == 1 and isinstance(agg := items[0].unalias(), exp.Avg) and _one_result_row(inner)
                and isinstance(agg.this, exp.Column) and column_owner(inner, agg.this, schema) == reading
                and len(inner.selected_sources) == 1 and _correlated_keys(inner, root, schema) == {(key, key)}
                and required <= outer_filters and _required_conditions(inner, schema, by_expression) == outer_filters):
            return key
    return None


def invented_zero_bounds(request, predicates, reading):
    """Reject implicit zero bounds when the requested restriction is missing values."""
    if not re.search(r"\b(?:known|nulls?|(?:ignore|skip|omit) missing)\b", request, re.I) or re.search(
        r"\b(?:zero|0|positive|negative|non[- ]?(?:zero|positive|negative))\b", request, re.I,
    ):
        return set()
    return {p for p in predicates if p[:2] == reading and p[3] in (0, "0") and p[2] in {"=", "!=", ">", ">=", "<", "<="}}


def _median_rank(scope, node, schema, reading):
    for source, window, _ in _derived_expressions(scope, node.unnest(), {scope}):
        if not isinstance(window, exp.Window) or not isinstance(window.this, exp.RowNumber):
            continue
        order = window.args.get("order")
        if not order or _check_order(source, schema, [(None, *reading, None, None)], window_order=order):
            continue
        if _column_not_null(schema, reading) or _filters_out_nulls(source, schema, reading):
            yield source, window


def _median_bound(scope, node, source, rank, addend, schema, reading):
    node = node.unnest()
    if not isinstance(node, exp.Div) or _sql_literal(node.expression) != 2 or not node.expression.is_int:
        return False
    numerator = node.this.unnest()
    if not isinstance(numerator, exp.Add):
        return False
    for literal, count in ((numerator.this, numerator.expression), (numerator.expression, numerator.this)):
        if _sql_literal(literal) != addend or not literal.is_int:
            continue
        for inner, total, _ in _derived_expressions(scope, count.unnest(), {scope}):
            if (inner is source and isinstance(total, exp.Window) and isinstance(total.this, exp.Count)
                    and not total.args.get("order") and not total.args.get("spec")
                    and total.args.get("partition_by") == rank.args.get("partition_by")
                    and (isinstance(total.this.this, exp.Star) or (
                        isinstance(total.this.this, exp.Column) and column_owner(source, total.this.this, schema) == reading
                    ))):
                return True
    return False


def _keeps_middle_rows(scope, value, schema, reading, seen, partition):
    value_key = _local_column(scope, value, schema)
    if not value_key or column_owner(scope, value, schema) != reading:
        return False
    for term in _where_terms(scope):
        if isinstance(term, exp.Between):
            bounds = (term.args["low"], term.args["high"])
        elif isinstance(term, exp.In) and len(term.expressions) == 2:
            bounds = term.expressions
        else:
            continue
        rank_key = _local_column(scope, term.this.unnest(), schema)
        if not rank_key or rank_key[0] != value_key[0]:
            continue
        for source, rank in _median_rank(scope, term.this, schema, reading):
            keys = rank.args.get("partition_by") or []
            if partition and (len(keys) != 1 or not isinstance(keys[0], exp.Column)
                              or column_owner(source, keys[0], schema) not in partition):
                continue
            if all(_median_bound(scope, bound, source, rank, offset, schema, reading)
                   for offset, bound in enumerate(bounds, 1)):
                return True
    return any(_keeps_middle_rows(source, projection, schema, reading, visited, partition)
               for source, projection, visited in _derived_expressions(scope, value, seen)
               if not source.set_operation_scopes and not any(source.expression.args.get(key) for key in
                   ("distinct", "group", "having", "qualify", "limit", "offset")))


def _outputs_median(scope, node, schema, reading, seen, partition=None):
    node = node.unnest()
    if isinstance(node, exp.Median):
        return isinstance(node.this, exp.Column) and column_owner(scope, node.this, schema) == reading
    if isinstance(node, exp.Avg):
        return _keeps_middle_rows(scope, node.this.unnest(), schema, reading, seen, partition)
    return any(_outputs_median(src, item, schema, reading, visited, partition)
               for src, item, visited in _derived_expressions(scope, node, seen))


def _projects_only_column(scope, schema, expected):
    branches = scope.set_operation_scopes
    if branches:
        if isinstance(scope.expression, (exp.Except, exp.Intersect)):
            branches = branches[:1]
        return all(_projects_only_column(branch, schema, expected) for branch in branches)
    items = scope.expression.selects
    return (len(items) == 1 and isinstance(node := items[0].unalias(), exp.Column)
            and column_owner(scope, node, schema) == expected)


def stated_sum_status(request, schema):
    """Bind a named workflow status in a supplied signed-sum formula."""
    if not re.search(r"\bsum\b[^?.!;]*\bminus\b", request, re.I):
        return None
    status = r"posted|approved|settled|paid|completed|accepted|confirmed|cleared|finalized"
    for table in schema:
        columns = _direct_columns(schema, table)
        states = [column for column in columns if column.casefold() in {"state", "status"}]
        if len(states) != 1:
            continue
        singular = table[:-3] + "y" if table.casefold().endswith("ies") else table.removesuffix("s")
        fact = "|".join(re.escape(name).replace("_", "[_ ]") for name in (table, singular))
        for column in columns:
            amount = re.escape(column).replace("_", "[_ ]")
            if match := re.search(rf"\bsum\s+(?:of\s+)?({status})\s+(?:{fact})\s+{amount}\s+minus\b", request, re.I):
                return (table, column), (table, states[0]), match[1].casefold()
    return None


def stated_group_sum_difference(request, schema, sum_status):
    """Bind an explicit group-total-minus-entity-value test against zero."""
    if not sum_status:
        return None
    amount, _, _ = sum_status
    match = re.search(rf'\b{re.escape(amount[1])}\s+minus\s+(?:the\s+)?(?:(\w+)\.)?[`"]?(\w+)[`"]?'
                      r'\s*(?:is\s+greater\s+than|>)\s*(?:zero|0)\b(?!\.\d|\s*[+*/-])', request, re.I)
    if not match:
        return None
    owners = [(t, c) for t in schema if t != amount[0] and (not match[1] or t.casefold() == match[1].casefold())
              for c in _direct_columns(schema, t) if c.casefold() == match[2].casefold()]
    return (amount, owners[0]) if len(owners) == 1 else None


def is_flat_group_sum_zero(item, amount, request):
    """Recognize a flat SUM > 0 standing in for an already bound SUM minus value comparison."""
    ref = item['column']
    return (item['aggregate'] == 'SUM' and item['operator'] == '>' and item['threshold'] == 0
            and (ref['table'].casefold(), ref['column'].casefold()) == tuple(name.casefold() for name in amount)
            and len(re.findall(r'\b(?:sum|total)\b', request, re.I)) == 1
            and len(re.findall(r'\b(?:0|zero|(?:non[ -]?)?(?:positive|negative))\b', request, re.I)) == 1)


def _group_sum_difference_error(root, schema, operands):
    amount, allocation = operands

    def is_sum(scope, node):
        return _signed_total(scope, node, schema, amount, {scope}) == (1, False)

    def is_allocation(scope, node):
        return isinstance(node, exp.Column) and column_owner(scope, node, schema) == allocation

    def is_difference(scope, node, seen):
        node = node.unnest()
        if isinstance(node, exp.Sub) and is_sum(scope, node.this) and is_allocation(scope, node.expression.unnest()):
            return True
        return any(is_difference(source, expr, visited) for source, expr, visited in _derived_expressions(scope, node, seen))

    if not any(is_difference(root, item.unalias(), {root}) for item in root.expression.selects):
        return f"Return SUM({'.'.join(amount)}) minus {'.'.join(allocation)} as the computed measure."
    scope = root
    seen = set()
    while scope and scope not in seen:
        seen.add(scope)
        for field in ('where', 'having'):
            clause = scope.expression.args.get(field)
            for term in _conjuncts(clause.this if clause else None):
                if not isinstance(term, (exp.GT, exp.LT)):
                    continue
                left, right = term.this.unnest(), term.expression.unnest()
                if isinstance(term, exp.LT):
                    left, right = right, left
                if isinstance(left, exp.Column):
                    left = _clause_item(scope, left, schema, grouping=True)
                if _sql_literal(right) == 0 and is_difference(scope, left, {scope}):
                    return None
                if is_allocation(scope, right) and is_sum(scope, left):
                    return None
        scope = _projection_source(scope)
    return "Filter on the computed difference being greater than zero, or compare the group sum directly with the allocation."


def _signed_total(scope, node, schema, amount, seen):
    """Return sign relative to the stored total and whether it defaults to zero."""
    node = node.unnest()
    if isinstance(node, exp.Sum):
        value = node.this.unnest()
        sign = -1 if isinstance(value, (exp.Abs, exp.Neg)) else 1
        column = value.this.unnest() if sign == -1 else value
        if isinstance(column, exp.Column) and column_owner(scope, column, schema) == amount:
            return sign, False
    if isinstance(node, (exp.Abs, exp.Neg, exp.Coalesce, exp.Mul)):
        value, sign, zero = node.this, 1, False
        if isinstance(node, exp.Coalesce):
            if len(node.expressions) != 1 or _sql_literal(node.expressions[0]) != 0:
                return None
            zero = True
        elif isinstance(node, exp.Mul):
            scale = node.expression
            if _sql_literal(value) == -1:
                value, scale = scale, value
            if _sql_literal(scale) != -1:
                return None
            sign = -1
        elif isinstance(node, exp.Neg):
            sign = -1
        result = _signed_total(scope, value, schema, amount, seen)
        if result:
            return (-1 if isinstance(node, exp.Abs) else sign * result[0]), zero or result[1]
    for source, expression, visited in _derived_expressions(scope, node, seen):
        if result := _signed_total(source, expression, schema, amount, visited):
            return result
    return None


def _explicit_requirements(request, schema, entity):
    predicates, aggregates = set(), set()
    for table in schema:
        for column in _direct_columns(schema, table):
            name = rf"\b{re.escape(column).replace('_', '[_ ]')}\b"
            if not re.search(name, request, re.I):
                continue
            if not re.search(r"\bor\b", request, re.I):
                for match in re.finditer(rf"{name}\s*(?P<op>{OPERATOR_PATTERN})\s*{SQL_LITERAL}", request, re.I):
                    op = USER_OPERATORS.get(match["op"].lower(), match["op"])
                    value = Decimal(match["number"]) if match["number"] is not None else _value(match["single"] or match["double"])
                    predicates.add((table, column, op, value))
            if not entity or table == entity:
                for match in re.finditer(rf"\b(?P<metric>count|sum|average|avg|minimum|min|maximum|max)\s+(?:of\s+)?{name}", request, re.I):
                    metric = match["metric"].upper()
                    aggregates.add(({"AVERAGE": "AVG", "MINIMUM": "MIN", "MAXIMUM": "MAX"}.get(metric, metric), table, column, None))
    # A naked column name shared by several relations does not specify another owner.
    predicates = {item for item in predicates if item[0] == entity or sum(item[1:] == other[1:] for other in predicates) == 1}
    if not entity:
        aggregates = {item for item in aggregates if sum(item[0] == other[0] and item[2:] == other[2:] for other in aggregates) == 1}
    return predicates, aggregates


def requested_positive_sum(request, filters):
    if not re.search(r'\b(?:total|sum)\b[^?.!;]*\bas (?:a )?positive (?:amount|magnitude)\b', request, re.I):
        return None
    amounts = {(t, c) for t, c, op, value in filters if op == '<' and value == 0}
    return next(iter(amounts)) if len(amounts) == 1 else None


def zero_on_empty_sum(request):
    return bool(re.search(r"\b(?:return|show|use) (?:zero|0) (?:if|when)\b[^.;!?]*\b(?:no|nothing|none|empty)\b", request, re.I))


def normalize_positive_total_heading(expression, schema, request):
    if not isinstance(expression, exp.Select) or len(expression.selects) != 1 or expression.args.get('group'):
        return None
    item = expression.selects[0]
    label = re.search(r'\b(?:return|show|give me)\s+(?:the\s+)?(total|sum)\s+(?:of\s+)?'
                      r'([\w]+(?:[ -]+[\w]+){0,5})\s+as (?:a )?positive (?:amount|magnitude)\b', request, re.I)
    if not label or not (amount := requested_positive_sum(request, _explicit_requirements(request, schema, None)[0])):
        return None
    scopes = traverse_scope(expression)
    if not scopes or not (total := _signed_total(scopes[-1], item.unalias(), schema, amount, {scopes[-1]})) or total[0] != -1:
        return None
    heading = aggregate_heading('SUM', *amount, item.alias, request, single_metric=True)
    if heading == f'sum_{amount[1]}' and not re.search(rf'\b{re.escape(heading)}\b', request, re.I):
        heading = re.sub(r'[ -]+', '_', f'{label[1]} {label[2]}'.casefold())
    return _replace_projection_heading(expression, item, heading)


def filtered_row_field(request, schema, projection):
    """A single projected field with a simple local WHERE comparison retains base-row multiplicity."""
    if not projection or re.search(r'\b(?:distinct|unique|once|per|each|group(?:ed)?|top|bottom|limit)\b', request, re.I):
        return None
    table, column, _ = projection
    condition = re.search(rf'\bwhere\s+(?:(\w+)\.)?(\w+)\s*(?:{OPERATOR_PATTERN})\s*{SQL_LITERAL}\s*[.!?]?\s*$', request, re.I)
    if condition and (not condition[1] or condition[1].casefold() == table.casefold()) and any(
        c.casefold() == condition[2].casefold() for c in _direct_columns(schema, table)
    ):
        return table, column
    return None


def _request_shape(request, schema, entity, entity_names):
    """Recover explicit result requirements grounded in uniquely named columns."""
    # Quoted filter values can themselves contain instructions such as 'top 2'.
    text = re.sub(r"'[^']*'|\"[^\"]*\"", " ", request.casefold()).replace("_", " ")
    groups, ordering, metrics = set(), [], set()
    if not re.search(rf"\b(?:by|per|each|top|bottom|first|last|limit(?:ed)?|{EXTREME}|{METRIC_TOKEN})\b", text):
        return groups, ordering, None, metrics
    sizes = next((m for m in re.finditer(rf"\b(?:top|bottom|first|last|limit(?:ed)?(?: to)?)\s+({COUNT_TOKEN})", text)
                  if not re.search(r"\b(?:skip(?:ping)?|after)(?: the)?\s*$", text[:m.start()])
                  and not re.match(r"\s+(?:seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?|"
                                   r"characters?|digits?|letters?|bytes?|words?)\b", text[m.end():])), None)
    if not sizes:
        cand = re.search(rf"\b(?:which|list|show|return|find|give me)\s+(?:the\s+)?({COUNT_TOKEN}|single\b)"
                         rf"(?=[^?.!]*\b(?:{EXTREME})\b)", text)
        if cand and cand[1] not in {"0", "zero"} and not re.match(
            r"\s+(?:for|if|when|where|otherwise|instead)\b", text[cand.end():]
        ):
            sizes = cand
    per_group = bool(sizes and re.search(r"\b(?:per|(?:in|for|within|of) each)\b", text))
    limit = None
    if sizes and not per_group and not re.match(r"\s*(?:%|percent\b)", text[sizes.end():]) and not TIED_RESULTS.search(text):
        token = "one" if sizes[1] == "single" else sizes[1]
        limit = int(token) if token.isdecimal() else COUNT_WORDS[token]

    names = {}
    for table in schema:
        for column in _direct_columns(schema, table):
            bare = column.casefold().replace("_", " ")
            if bare not in text:
                continue
            names.setdefault(bare, set()).add((table, column))
    # "Order amount" can name orders.amount when no actual order_amount column exists.
    for name, owners in list(names.items()):
        for alias in entity_names:
            qualified = f"{alias.replace('_', ' ')} {name}"
            if qualified in text and any(t == entity for t, _ in owners):
                names.setdefault(qualified, {pair for pair in owners if pair[0] == entity})
    unique = {name: next(iter(owners)) for name, owners in names.items() if len(owners) == 1}
    if not unique:
        return groups, ordering, limit, metrics
    column = "(?:" + "|".join(re.escape(n) for n in sorted(unique, key=len, reverse=True)) + r")\b"
    key = rf"(?:(?P<metric>{METRIC_TOKEN})\s+(?:of\s+)?(?:distinct\s+)?(?P<measure>{column})|(?P<col>{column})(?:\s+(?P<post_metric>{METRIC_TOKEN}))?)"
    def order_key(match, descending):
        metric_tok = match["metric"] or match["post_metric"]
        col_tok = match["measure"] or match["col"]
        return METRIC_WORDS.get(metric_tok), *unique[col_tok], None, descending

    shared = rf"\b(?P<metrics>(?:{METRIC_TOKEN})(?:\s*(?:,|and)\s*(?:{METRIC_TOKEN}))+)\s+(?:of\s+)?(?P<col>{column})"
    for match in re.finditer(shared, text):
        # A phrase such as "visit count and total cents" contains two different measures.
        if not re.search(r"(?:^|[.?!;]|\b(?:show(?: me)?|give(?: me)?|return|calculate|list|what (?:are|is))\b)"
                         r"\s*(?:(?:the|both)\s+)*$", text[:match.start()]):
            continue
        for word in re.findall(rf"\b(?:{METRIC_TOKEN})\b", match["metrics"]):
            metrics.add((METRIC_WORDS[word], *unique[match["col"]], None))

    if not per_group:
        direction = (rf"(?:\s*,?\s*(?:in\s+)?(?P<dir>desc(?:ending)?|asc(?:ending)?|"
                     rf"{SORT_FIRST})(?:\s+order)?)?")
        objects = "|".join(re.escape(term.replace("_", " ")) for term in sorted(entity_names))
        sort_object = rf"(?:(?:the )?(?:rows?|records?|results?{('|' + objects) if objects else ''})\s+)?"
        sort_start = rf"\b(?:sort(?:ed)?|order(?:ed)?)\s+{sort_object}by\s+"
        explicit_sort = re.search(sort_start + key + direction, text)
        ranked = re.search(rf"\b(?P<rank>{EXTREME})\s+{key}", text) if limit is not None else None
        if not ranked and limit is not None:
            ranked = re.search(rf"\b(?P<rank>top|bottom)\s+{COUNT_TOKEN}[^?.!]*?\bby\s+{key}", text)
        if explicit_sort:
            match = explicit_sort
            next_key = re.compile(r"(?:,\s*(?:then\s+)?|\s+(?:and(?:\s+then)?|then)\s+)(?:by\s+)?" + key + direction)
            while match:
                stated = match["dir"]
                descending = stated.startswith(("desc", "highest", "largest", "greatest")) if stated else None
                if descending is None and ranked and order_key(ranked, None) == order_key(match, None):
                    descending = ranked["rank"] in {"top", "highest", "largest", "greatest"}
                ordering.append(order_key(match, descending))
                match = next_key.match(text, match.end())
        elif ranked:
            descending = ranked["rank"] in {"top", "highest", "largest", "greatest"}
            ordering.append(order_key(ranked, descending))
        if not ordering:
            # Anaphoric display order: "edition_code and batch_no, ascending by
            # those two fields" / "imprint and batch_no, sorted ascending by
            # both". Resolve "those/both" to the uniquely named columns in the
            # same sentence before the direction phrase, in mention order.
            anaphora = re.search(
                r"\b(?P<adir>ascending|descending|increasing|decreasing)\s+by\s+"
                r"(?P<acount>those|these|both|all|one|two|three|four|five|six)?\s*"
                r"(?P<anum>one|two|three|four|five|six)?\s*"
                r"(?:fields?|columns?|values?)?\b", text)
            if anaphora:
                sentence_start = max(
                    text.rfind(".", 0, anaphora.start()), text.rfind("?", 0, anaphora.start()),
                    text.rfind("!", 0, anaphora.start()), text.rfind(";", 0, anaphora.start())) + 1
                mentioned = []
                for hit in re.finditer(column, text[sentence_start:anaphora.start()]):
                    binding = unique.get(hit.group(0))
                    if binding and binding not in mentioned:
                        mentioned.append(binding)
                acount = anaphora["acount"]
                expected = (COUNT_WORDS.get(anaphora["anum"]) if anaphora["anum"] else
                            COUNT_WORDS.get(acount) if acount in COUNT_WORDS else
                            2 if acount == "both" else None)
                # An explicit stated count ("those two fields", "by both")
                # must match the columns named in the sentence; a mismatch
                # is not resolved.
                if mentioned and (expected is None or expected == len(mentioned)):
                    descending = anaphora["adir"].startswith(("desc", "decr"))
                    ordering = [(None, table, col, None, descending) for table, col in mentioned]

        for match in re.finditer(rf"\b(?P<by>group(?:ed)? by|for each|per|by)\s+"
                                 rf"(?P<cols>{column}(?:\s*(?:,|and)\s*(?:the\s+)?{column})*)", text):
            before = text[:match.start()]
            if match["by"] == "by" and (
                (explicit_sort and explicit_sort.start() <= match.start() < explicit_sort.end())
                or (ranked and ranked.start() <= match.start() < ranked.end())
                or re.search(r"\brank(?:ed)?\s*$", before)
            ):
                continue
            if not match["by"].startswith("group") and not re.search(rf"\b(?:{METRIC_TOKEN}|how many)\b", text):
                continue
            groups.update(unique[name] for name in re.findall(column, match["cols"]))
        if groups and not (ranked or explicit_sort):
            for match in re.finditer(rf"\b(?P<metric>{METRIC_TOKEN})\s+(?:of\s+(?:the\s+)?)?(?P<col>{column})", text):
                if match[0] not in unique:
                    metrics.add((METRIC_WORDS[match["metric"]], *unique[match["col"]], None))
    return groups, ordering, limit, metrics


def _clause_item(scope, node, schema, *, grouping=False):
    """Resolve a GROUP/ORDER BY output alias or ordinal in its own select."""
    items = scope.expression.selects
    if isinstance(node, exp.Literal) and node.is_int:
        ordinal = int(node.this)
        return items[ordinal - 1].unalias() if 1 <= ordinal <= len(items) else None
    if isinstance(node, exp.Column) and not node.table:
        if grouping and column_owner(scope, node, schema):
            return node
        aliases = [item.this for item in items if isinstance(item, exp.Alias) and item.alias.casefold() == node.name.casefold()]
        if len(aliases) == 1:
            return aliases[0]
    return node


def _sort_bindings(scope, node, schema, seen=frozenset(), derived_groups=frozenset(), calendar_derived=frozenset()):
    if isinstance(node, AGGREGATES):
        return _aggregate_bindings(scope, node, schema)
    if not isinstance(node, exp.Column) or scope in seen:
        if (derived_groups or calendar_derived) and not isinstance(node, exp.Column) and scope not in seen:
            if owner := _derived_bucket_owner(
                scope, node, schema, derived_groups, seen, calendar_derived=calendar_derived,
            ):
                return {(None, *owner, False)}
        return set()
    if owner := column_owner(scope, node, schema):
        return {(None, *owner, False)}
    # An outer SELECT may order by a grouped metric projected from a CTE or a UNION/set-op subquery.
    bindings = set()
    def _set_op_column_names(set_scope):
        cur = set_scope
        guard = set()
        while cur.set_operation_scopes and cur not in guard:
            guard.add(cur)
            cur = cur.set_operation_scopes[0]
        return [item.alias_or_name.casefold() for item in getattr(cur.expression, "selects", ())]

    def _set_op_sort_bindings(set_scope, idx, visited):
        if set_scope in visited:
            return set()
        if set_scope.set_operation_scopes:
            arms = set_scope.set_operation_scopes[:1] if isinstance(set_scope.expression, exp.Except) else set_scope.set_operation_scopes
            out = set()
            for arm in arms:
                out |= _set_op_sort_bindings(arm, idx, visited | {set_scope})
            return out
        items = getattr(set_scope.expression, "selects", ())
        if 0 <= idx < len(items):
            return _sort_bindings(set_scope, items[idx].unalias(), schema, visited, derived_groups, calendar_derived)
        return set()

    for source in _column_sources(scope, node):
        if isinstance(source, Scope):
            if source.set_operation_scopes:
                names = [n.casefold() for n in (source.outer_columns or ())] or _set_op_column_names(source)
                col_cf = node.name.casefold()
                if col_cf in names:
                    bindings |= _set_op_sort_bindings(source, names.index(col_cf), seen | {scope})
                continue
            for projection in _projected(source, node.name):
                if projection.is_star:
                    projection = exp.column(node.name, table=projection.table if isinstance(projection, exp.Column) else None)
                bindings |= _sort_bindings(source, projection, schema, seen | {scope}, derived_groups, calendar_derived)
    if not bindings and (derived_groups or calendar_derived):
        if owner := _derived_bucket_owner(
            scope, node, schema, derived_groups, seen, calendar_derived=calendar_derived,
        ):
            return {(None, *owner, False)}
    return bindings


_NON_MINIMUM_LEAD_WORDS = (
    "show|list|return|give|find|get|fetch|select|display|include|exclude|name|count|tell|"
    "has|have|had|"
    "on|in|for|over|during|within|before|after|since|from|to|by|per|across|between|among|"
    "of|only|not|than|least|most"
)


def requested_group_minimums(request, schema):
    """Return each fact's explicit row minimum, with later user replies taking precedence."""
    if not re.search(r"\bat least\b", request, re.I):
        return
    for fact, meta in schema.items():
        if meta.get('kind') == 'index':
            continue
        labels = '|'.join(re.escape(form) for form in table_name_forms(fact))
        matches = re.findall(
            rf"(?:\b(?!{_NON_MINIMUM_LEAD_WORDS}\b)[a-z]+\s+|^[ \t]*)at least\s+({COUNT_TOKEN})\s+"
            rf"(?:{labels})\b(?!\s+(?:in|for|from|of|across|at)\s+(?:every|each|all)\b)",
            request,
            re.I | re.M,
        )
        if matches:
            token = matches[-1].casefold()
            minimum = int(token) if token.isdecimal() else COUNT_WORDS[token]
            yield fact, minimum


def requests_fact_count(request, fact):
    """Recognize a named output count separately from a group's minimum size."""
    names = '|'.join(re.escape(form) for form in table_name_forms(fact))
    return bool(re.search(rf"\b(?:(?:number of|count of|how many)\s+(?:{names})|(?:{names})[ _]+counts?)\b",
                          request, re.I))


def requested_ranking_average(request, schema):
    """Bind a named average when a ranking also specifies minimum fact-row eligibility."""
    match = re.search(r"\b(?:highest|lowest)\s+(?:average|avg)\s+(?:of\s+)?[`\"]?(\w+)\b", request, re.I)
    if not match:
        return None
    facts = {table for table, _ in requested_group_minimums(request, schema)}
    columns = [(table, col) for table in facts for col in _direct_columns(schema, table)
               if col.casefold() == match[1].casefold()]
    return columns[0] if len(columns) == 1 else None


def _metric_terms(scope):
    yield from _where_terms(scope)
    for join in scope.expression.args.get('joins') or []:
        if not join.side:
            yield from _conjuncts(join.args.get('on'))


def _input_filters(scope, schema, alias, seen=frozenset()):
    """Only mandatory terms on this exact input. A sibling or EXISTS cannot supply its filters."""
    if scope in seen:
        return set()
    result = set()
    for term in _metric_terms(scope):
        columns = list(term.find_all(exp.Column))
        if columns and all((key := _local_column(scope, c, schema)) and key[0] == alias for c in columns):
            result |= _conditions(term, scope, schema, {}, frozenset())
    source = scope.selected_sources[alias][1]
    if isinstance(source, Scope) and len(source.selected_sources) == 1 and not source.set_operation_scopes:
        result |= _input_filters(source, schema, next(iter(source.selected_sources)), seen | {scope})
    return result


def _returned_aggregates(scope, schema, by_expression, items=None, seen=frozenset(), peak=False):
    """Follow projected values through renames and scalar counts, ignoring unused CTEs."""
    for item in scope.expression.selects if items is None else items:
        node = item.unalias().unnest()
        if isinstance(node, exp.Coalesce) and len(node.expressions) == 1 and _sql_literal(node.expressions[0]) == 0:
            node = node.this.unnest()
        if isinstance(node, exp.Max):
            yield from _returned_aggregates(scope, schema, by_expression, [node.this], seen, True)
        elif isinstance(node, exp.Select):
            inner = by_expression.get(id(node))
            if inner and _one_result_row(inner) and _correlated_keys(inner, scope, schema):
                yield from _returned_aggregates(inner, schema, by_expression, seen=seen, peak=peak)
        elif isinstance(node, (exp.Sum, exp.Count)):
            yield scope, node, peak
        else:
            for src, expr, visited in _derived_expressions(scope, node, seen | {scope}):
                yield from _returned_aggregates(src, schema, by_expression, [expr], visited, peak)


def _peak_filter_proof(scope, count, schema, by_expression, endpoints, required):
    """Prove both interval tests and the filter on one row linked to the counted resource."""
    arg, guard, distinct = _aggregate_input(count)
    owner = column_owner(scope, arg, schema) if isinstance(arg, exp.Column) else None
    first, last = endpoints
    table = first['table']
    terms = [*_metric_terms(scope), *_conjuncts(guard)]
    # Identify any LEFT JOIN targeting `table` (valid when COUNT(DISTINCT table.col) ignores NULL unmatched rows).
    left_join_terms: dict[str, list[exp.Expression]] = {}
    other_outer_join = False
    for join in scope.expression.args.get('joins') or []:
        if join.side:
            j_alias = join.this.alias_or_name if hasattr(join.this, 'alias_or_name') else None
            src_rel = scope.selected_sources.get(j_alias)[1] if j_alias and j_alias in scope.selected_sources else None
            if join.side.upper() == 'LEFT' and src_rel is not None and _branch_tables(src_rel, schema) == {table}:
                left_join_terms[j_alias] = list(_conjuncts(join.args.get('on')))
            else:
                other_outer_join = True
    candidates = [(scope, terms)]
    for term in terms:
        if isinstance(term, exp.Exists) and (inner := by_expression.get(id(term.this))):
            if not inner.expression.args.get('group') and not _one_result_row(inner):
                candidates.append((inner, list(_metric_terms(inner))))
    for source, tests in candidates:
        joins_in_src = source.expression.args.get('joins') or [] if source is scope else []
        if source is scope and (not distinct or other_outer_join):
            continue
        for alias, (_, rel) in source.selected_sources.items():
            if _branch_tables(rel, schema) != {table}:
                continue
            alias_filters = _input_filters(source, schema, alias)
            extra_terms: list[exp.Expression] = []
            if source is scope and alias in left_join_terms:
                if owner is None or owner[0] != table:
                    continue
                extra_terms = left_join_terms[alias]
                for term in extra_terms:
                    cols = list(term.find_all(exp.Column))
                    if cols and all((key := _local_column(source, c, schema)) and key[0] == alias for c in cols):
                        alias_filters |= _conditions(term, source, schema, {}, frozenset())
            elif source is scope and any(join.side for join in joins_in_src):
                continue
            if not required <= alias_filters:
                continue
            starts, ends, linked = set(), set(), False
            for test in [*tests, *extra_terms]:
                op = COMPARISONS.get(type(test))
                if not op:
                    continue
                for a, b, cmp in ((test.this, test.expression, op), (test.expression, test.this, REVERSED.get(op, op))):
                    key = _local_column(source, a, schema)
                    if not key or key[0] != alias or not isinstance(b, exp.Column):
                        continue
                    remote = _local_column(source, b, schema)
                    if remote and remote[0] == alias:
                        continue
                    bound = column_owner(source, a, schema)
                    if bound == (table, first['column']) and cmp == '<=':
                        starts.add(b)
                    if bound == (table, last['column']) and cmp == '>':
                        ends.add(b)
                    if cmp != '=' or (source is not scope and remote):
                        continue
                    resource = column_owner(scope, b, schema)
                    if not resource or (resource != owner and not isinstance(arg, exp.Star)):
                        continue
                    if owner and _local_column(scope, b, schema) != _local_column(scope, arg, schema):
                        continue
                    linked |= any(bound == (table, fk.get('from')) and (fk.get('table'), fk.get('to')) == resource
                                  for fk in schema[table].get('foreign_keys') or [])
            if linked and starts & ends:
                return True
    return False


def _missing_group_threshold(root, schema, metric, operator, threshold, *, links=(), calendar_day=None, group_key=None,
                             prefix_only=False, day_filters=(), metric_scopes=None):
    """Prove a typed eligibility comparison constrains the returned groups."""
    function, table, column, distinct = metric
    aggregate = "COUNT_DISTINCT" if function == "COUNT" and distinct else function
    required = group_threshold(aggregate, operator, Decimal(str(threshold)))
    multiplied = False

    def _shares_entity_fk(tbl_a: str, col_a: str, tbl_b: str) -> bool:
        if tbl_a == tbl_b:
            return True
        parents_a = {
            (fk.get("table"), fk.get("to"))
            for fk in (schema.get(tbl_a) or {}).get("foreign_keys") or []
            if fk.get("from") == col_a
        }
        parents_b = {
            (fk.get("table"), fk.get("to"))
            for fk in (schema.get(tbl_b) or {}).get("foreign_keys") or []
        }
        return bool(parents_a & parents_b)

    def matches(scope, node, seen):
        nonlocal multiplied
        if not isinstance(node, AGGREGATES):
            return any(matches(source, item, visited) for source, item, visited in _derived_expressions(scope, node, seen))
        if metric_scopes is not None:
            if scope not in metric_scopes:
                return False
            operand = _local_column(scope, _aggregate_input(node)[0], schema)
            if operand and operand[0] not in metric_scopes[scope]:
                return False
        if calendar_day and metric == ('COUNT', *calendar_day, True):
            if day_filters:
                if len(scope.selected_sources) != 1:
                    return False
                available = _input_filters(scope, schema, next(iter(scope.selected_sources)))
                for t, c, op, value in tuple(available):
                    if op == 'like' and re.fullmatch(r'\d{4}-(?:0[1-9]|1[012])-%', value):
                        try:
                            start, end = _month_bounds(value[:7])
                        except ValueError:
                            continue
                        available |= {(t, c, '>=', start), (t, c, '<', end)}
                if not day_filters <= available:
                    return False
            argument, guard, is_distinct = _aggregate_input(node)
            keys = _group_items(scope, schema)
            return (isinstance(node, exp.Count) and is_distinct and guard is None
                    and (not group_key or len(keys) == 1 and isinstance(keys[0], exp.Column)
                         and column_owner(scope, keys[0], schema) == group_key)
                    and _calendar_projection(scope, argument, schema, calendar_day, {scope}, prefix_only=prefix_only))
        if function == "COUNT" and isinstance(node, exp.Count):
            argument, guard, is_distinct = _aggregate_input(node)
            if guard is not None and _guarded_count_owner(scope, guard, schema) == table:
                if isinstance(argument, exp.Star) or _sql_literal(argument) is not None:
                    return True
                if isinstance(argument, exp.Column) and (owner := column_owner(scope, argument, schema)):
                    if owner[0] == table or (is_distinct and _shares_entity_fk(owner[0], owner[1], table)):
                        return True
        if metric == ("COUNT", table, "*", False) and isinstance(node, exp.Count):
            from agent.verification.contributions import count_preserves_fact_minimum

            if count_preserves_fact_minimum(
                scope,
                node,
                table,
                schema,
                links,
                column_owner,
                relation_name,
                _entity_identity,
                _group_items,
            ):
                return True
        if metric not in _aggregate_bindings(scope, node, schema):
            return False
        if metric == ('COUNT', table, '*', False) and not _counts_fact_rows(scope, table, schema, links):
            multiplied = True
            return False
        return True

    def _has_positive_semi_join(scope):
        if metric != ("COUNT", table, "*", False) or required != (">=", Decimal("1")):
            return False
        where = scope.expression.args.get("where")
        if not where:
            return False
        for term in _conjuncts(where.this):
            term = term.unnest()
            if isinstance(term, exp.Exists):
                raw_q = term.this
            elif isinstance(term, exp.In) and term.args.get("query") is not None:
                raw_q = term.args.get("query")
            else:
                continue
            inner_expr = raw_q.this if isinstance(raw_q, exp.Subquery) else raw_q
            sub = next((s for s in scope.subquery_scopes if s.expression is inner_expr), None)
            if sub is None:
                continue
            for used in _used_query_scopes(sub, set()):
                for _, src in used.selected_sources.values():
                    if isinstance(src, exp.Table) and relation_name(src, schema) == table:
                        return True
        return False

    def _has_negative_anti_join(scope):
        if function != "COUNT" or distinct or required not in {("=", Decimal("0")), ("<=", Decimal("0"))}:
            return False

        def _refs_table(sub_scope):
            for used in _used_query_scopes(sub_scope, set()):
                for _, src in used.selected_sources.values():
                    if isinstance(src, exp.Table) and relation_name(src, schema) == table:
                        return True
            return False

        for used_root in _used_query_scopes(scope, set()):
            if used_root.set_operation_scopes and isinstance(used_root.expression, exp.Except):
                if len(used_root.set_operation_scopes) >= 2 and _refs_table(used_root.set_operation_scopes[1]):
                    return True
            joins = used_root.expression.args.get("joins") or []
            left_aliases = {
                j.this.alias_or_name for j in joins
                if j.side == "LEFT" and isinstance(j.this, exp.Table) and relation_name(j.this, schema) == table
            }
            where = used_root.expression.args.get("where")
            if not where:
                continue
            for term in _conjuncts(where.this):
                term = term.unnest()
                if left_aliases and isinstance(term, exp.Is) and isinstance(term.expression.unnest(), exp.Null):
                    col_n = term.this.unnest()
                    if isinstance(col_n, exp.Column) and (col_n.table in left_aliases or (column_owner(used_root, col_n, schema) or (None,))[0] == table):
                        return True
                if isinstance(term, exp.Not):
                    inner = term.this.unnest()
                    raw_q = inner.this if isinstance(inner, exp.Exists) else (inner.args.get("query") if isinstance(inner, exp.In) else None)
                    if raw_q is not None:
                        inner_expr = raw_q.this if isinstance(raw_q, exp.Subquery) else raw_q
                        sub = next((s for s in used_root.subquery_scopes if s.expression is inner_expr), None)
                        if sub is not None and _refs_table(sub):
                            return True
        return False

    def applies(scope, seen):
        if scope in seen:
            return False
        if scope.set_operation_scopes:
            return all(applies(branch, seen | {scope}) for branch in scope.set_operation_scopes)
        if _has_positive_semi_join(scope) or _has_negative_anti_join(scope):
            return True
        for field in ("having", "where"):
            clause = scope.expression.args.get(field)
            for term in _conjuncts(clause.this if clause else None):
                comparison = COMPARISONS.get(type(term))
                if comparison is None:
                    continue
                key, number = term.this.unnest(), _sql_literal(term.expression)
                if not isinstance(number, Decimal):
                    key, number = term.expression.unnest(), _sql_literal(term.this)
                    comparison = REVERSED.get(comparison, comparison)
                if (isinstance(number, Decimal) and group_threshold(aggregate, comparison, number) == required
                        and matches(scope, _clause_item(scope, key, schema), {scope})):
                    return True
        if calendar_day and group_key:
            # An IN (SELECT key ... GROUP BY key HAVING ...) conjunct gates exactly the counted identifiers.
            where = scope.expression.args.get("where")
            for term in _conjuncts(where.this if where else None):
                term = term.unnest()
                if not isinstance(term, exp.In) or not isinstance(term.this, exp.Column):
                    continue
                if column_owner(scope, term.this, schema) != group_key:
                    continue
                query = term.args.get("query")
                inner_select = query.this if isinstance(query, exp.Subquery) else query
                inner = next((sub for sub in scope.subquery_scopes if sub.expression is inner_select), None)
                if (inner is not None and len(inner.expression.selects) == 1
                        and isinstance(projected := inner.expression.selects[0].unalias(), exp.Column)
                        and column_owner(inner, projected, schema) == group_key and applies(inner, seen | {scope})):
                    return True
        if day_filters and len(scope.selected_sources) != 1:
            return False
        joins = scope.expression.args.get("joins") or []
        if any(join.side in {"RIGHT", "FULL"} for join in joins):
            return False
        optional = {join.this.alias_or_name for join in joins if join.side == "LEFT"}
        return any(alias not in optional and isinstance(source, Scope) and applies(source, seen | {scope})
                   for alias, (_, source) in scope.selected_sources.items())

    if not applies(root, set()):
        if multiplied:
            return FanoutStop(f'Join fanout: count {table} rows before joining other facts. Use a correlated EXISTS, '
                    'a deduplicated membership key, or a lookup on its complete unique key.')
        if metric == ('COUNT', table, '*', False):
            return (f'Filter with COUNT(*) {operator} {threshold} over one row per {table} fact, '
                    'or count a non-null fact key in a join that preserves fact rows.')
        return f"Filter the grouped results with {aggregate}({table}.{column}) {operator} {threshold}."
    return None


def _missing_count_minimum(root, request, schema, links=()):
    """Check explicit minimum group sizes without requiring the count as an output column."""
    for fact, minimum in requested_group_minimums(request, schema):
        if _missing_group_threshold(root, schema, ("COUNT", fact, "*", False), ">=", minimum, links=links):
            return f"Keep groups with at least {minimum} {fact} rows using COUNT(*) or a non-null fact key in a grouped filter."
    return None


def _group_count_minimums(scope, schema):
    """Find simple HAVING clauses that require at least two counted values."""
    group = scope.expression.args.get("group")
    having = scope.expression.args.get("having")
    if group and having and not any(group.args.get(k) for k in ("cube", "rollup", "grouping_sets", "totals")):
        keys = [_clause_item(scope, key.unnest(), schema, grouping=True) for key in group.expressions]
        for term in _conjuncts(having.this):
            operator = COMPARISONS.get(type(term))
            left, right = term.this, term.expression
            if operator in {"<", "<="}:
                left, right, operator = right, left, REVERSED[operator]
            minimum = _sql_literal(right)
            if not isinstance(minimum, Decimal) or not (
                (operator == ">=" and minimum > 1) or (operator == ">" and minimum >= 1)
            ):
                continue
            count = _clause_item(scope, left.unnest(), schema)
            if isinstance(count, exp.Count):
                yield count, keys, int(minimum) + (operator == ">" or minimum != int(minimum))


def _used_query_scopes(root, seen):
    if root in seen:
        return
    seen.add(root)
    yield root
    for source in (*root.set_operation_scopes, *root.subquery_scopes,
                   *(source for _, source in root.selected_sources.values() if isinstance(source, Scope))):
        yield from _used_query_scopes(source, seen)


def _groups_by_counted_value(count, keys, scope, schema):
    if not isinstance(count.this, exp.Distinct):
        return False
    for argument in count.this.expressions:
        item = argument.unnest()
        if item in keys or (isinstance(item, exp.Column) and (column := _local_column(scope, item, schema)) and any(
            _local_column(scope, key, schema) == column for key in keys
        )):
            return True
    return False


_DATE_PREFIX = re.compile(r'''\bfirst (?:10|ten) characters of\s+[`"]?(\w+)\b''', re.I)


def requested_calendar_day_eligibility(request, schema):
    if not re.search(r"\b(?:different|distinct|multiple)(?:\s+\w+){0,2}\s+(?:dates|days)\b", request, re.I):
        return None
    names = _DATE_PREFIX.findall(request)
    if re.search(r"\b(?:one|same|single)\b[^?.!;]*\bcalendar (?:date|day)\b", request, re.I):
        names.extend(re.findall(r"\b(?:use|using|from)\s+[`\"]?(\w+)\b", request, re.I))
    columns = [(table, column) for table in schema for column in _direct_columns(schema, table)
               if column.casefold() in {name.casefold() for name in names}]
    return columns[0] if len(columns) == 1 else None


def _distinct_day_minimum(request):
    bounds = re.findall(rf"\b(at least|more than)\s+({COUNT_TOKEN})\s+(?:distinct|different)\s+"
                        r"(?:calendar\s+)?(?:dates?|days?)\b", request.casefold())
    if len(bounds) == 1 and not re.search(r'\bor\b', request, re.I):
        relation, number = bounds[0]
        return (int(number) if number.isdecimal() else COUNT_WORDS[number]) + (relation == 'more than')
    return None


def _calendar_day_eligibility_error(root, schema, day):
    date = ".".join(day)
    for scope in _used_query_scopes(root, set()):
        for count, keys, _ in _group_count_minimums(scope, schema):
            if _groups_by_counted_value(count, keys, scope, schema):
                return "Count distinct calendar dates within the requested group without grouping by the counted date."
            counted = count.this.expressions if isinstance(count.this, exp.Distinct) else []
            if any(isinstance(item, exp.Column) and column_owner(scope, item, schema) == day for item in (*keys, *counted)):
                return (f"Use the calendar date of {date}, not the full timestamp. Group by calendar date only for the "
                        "same-day row count; for the across-day test count distinct dates within the requested group.")
    return None


_DERIVED_GROUP_PHRASE = re.compile(
    r"\b(?:decade\w*|centur(?:y|ies)|bucket\w*|bin(?:s|ned|ning)?|interval\w*|tier\w*|band\w*|"
    r"bracket\w*|age\s+group\w*|score\s+group\w*|rating\s+group\w*|year\s+group\w*|"
    r"floor|ceil(?:ing)?|case\s+when)\b|/\s*\d+",
    re.I,
)

_CALENDAR_UNIT_PHRASE = re.compile(
    r"\b(?:(?:by|per|each(?:\s+of\s+(?:those|the|these)(?:\s+\w+){0,2})?|every|across)\s+"
    r"(?:year|years|month|months|quarter|quarters|week|weeks|day|days)|"
    r"grouped?\s+by\s+(?:the\s+)?(?:year|month|quarter|week|day)|"
    r"annual(?:ly)?|monthly|quarterly|weekly|daily|yearly)\b",
    re.I,
)


def _requests_derived_group(text: str) -> bool:
    return bool(text and _DERIVED_GROUP_PHRASE.search(text))


def _requests_calendar_group(text: str) -> bool:
    return bool(text and _CALENDAR_UNIT_PHRASE.search(text))


def _is_calendar_extraction(node: exp.Expression) -> bool:
    cal_types = tuple(
        cls for cls in (
            getattr(exp, name, None)
            for name in ("TimeToStr", "Strftime", "Extract", "DateTrunc", "Year", "Month", "Quarter")
        )
        if cls is not None
    )
    if cal_types and isinstance(node, cal_types):
        return True
    if isinstance(node, (exp.Cast, exp.TryCast)):
        return any(tok in str(node.args.get("to") or "").upper() for tok in ("DATE", "TIME", "YEAR"))
    if isinstance(node, exp.Substring):
        length = node.args.get("length")
        if isinstance(length, exp.Literal) and length.is_int and str(length.this) == "3":
            return False
        return True
    if isinstance(node, exp.Anonymous):
        name = node.name.casefold()
        if name in {"strftime", "date", "date_trunc", "extract", "year", "month", "quarter", "week", "day"}:
            return True
        if name in {"substr", "substring"}:
            exprs = node.expressions or []
            if len(exprs) >= 3 and isinstance(exprs[2], exp.Literal) and exprs[2].is_int and str(exprs[2].this) == "3":
                return False
            return True
    return False


def _derived_bucket_owner(scope, node, schema, allowed_derived, seen=frozenset(), calendar_derived=frozenset()):
    """Resolve a single-column bucket/interval/CASE or calendar-part grouping expression when allowed by the request."""
    if not (allowed_derived or calendar_derived) or scope in seen or node is None:
        return None
    node = node.unnest()
    if isinstance(node, (exp.AggFunc, exp.Window)):
        return None
    if isinstance(node, exp.Column):
        if owner := column_owner(scope, node, schema):
            return owner if owner in (allowed_derived | calendar_derived) else None
        for source, projection, visited in _derived_expressions(scope, node, seen):
            if owner := _derived_bucket_owner(
                source, projection, schema, allowed_derived, visited - {source}, calendar_derived=calendar_derived,
            ):
                return owner
        return None
    scalar_bucket_types = tuple(
        cls for cls in (
            getattr(exp, name, None)
            for name in (
                "Case", "Floor", "Ceil", "Round", "Mul", "Div", "IntDiv",
                "Add", "Sub", "Anonymous", "Substring", "TimeToStr", "Strftime",
                "Extract", "Cast", "TryCast", "Mod",
            )
        )
        if cls is not None
    )
    cal_ok = bool(calendar_derived) and _is_calendar_extraction(node)
    if not (isinstance(node, scalar_bucket_types) or cal_ok):
        return None
    if any(isinstance(sub, (exp.AggFunc, exp.Window)) for sub in walk_in_scope(node)):
        return None
    owners = set()
    for col in walk_in_scope(node):
        if not isinstance(col, exp.Column) or col.is_star:
            continue
        owner = column_owner(scope, col, schema)
        if not owner:
            for source, projection, visited in _derived_expressions(scope, col, seen):
                if resolved := _derived_bucket_owner(
                    source, projection, schema, allowed_derived, visited - {source}, calendar_derived=calendar_derived,
                ):
                    owner = resolved
                    break
        if not owner:
            return None
        owners.add(owner)
    if len(owners) != 1:
        return None
    sole = next(iter(owners))
    if sole in allowed_derived and isinstance(node, scalar_bucket_types):
        return sole
    if sole in calendar_derived and cal_ok:
        return sole
    return None


def _projected_columns(scope, schema, seen=frozenset(), derived_groups=frozenset(), calendar_derived=frozenset()):
    if scope in seen:
        return set()
    columns = set()
    for item in scope.expression.selects:
        node = item.unalias()
        if node.is_star:
            for alias, (_, source) in scope.selected_sources.items():
                if isinstance(node, exp.Column) and node.table and alias.casefold() != node.table.casefold():
                    continue
                if isinstance(source, Scope):
                    columns |= _projected_columns(source, schema, seen | {scope}, derived_groups, calendar_derived)
                elif isinstance(source, exp.Table) and (name := relation_name(source, schema)):
                    columns.update((name, col) for col in _direct_columns(schema, name))
        elif owner := (
            (column_owner(scope, node, schema) if isinstance(node, exp.Column) else None)
            or _derived_bucket_owner(scope, node, schema, derived_groups, seen, calendar_derived=calendar_derived)
        ):
            columns.add(owner)
        elif isinstance(node, (exp.DPipe, exp.Concat)) and not node.find(exp.AggFunc):
            for col_node in node.find_all(exp.Column):
                if c_owner := column_owner(scope, col_node, schema):
                    columns.add(c_owner)
    return columns


def _projection_source(scope):
    """A grouped source can retain its grain through a simple outer projection."""
    if len(scope.selected_sources) == 1 and not scope.set_operation_scopes and not scope.expression.args.get("group") and not any(
        isinstance(node, exp.AggFunc) and not isinstance(node.parent, exp.Window)
        for projection in scope.expression.selects for node in walk_in_scope(projection)
    ):
        _, source = next(iter(scope.selected_sources.values()))
        return source if isinstance(source, Scope) else None
    return None


def _group_labels_projected(scope, groups, schema, entity_key=frozenset(), derived_groups=frozenset(), calendar_derived=frozenset()):
    from agent.verification.contributions import composite_fk_labels_projected

    projected = _projected_columns(scope, schema, derived_groups=derived_groups, calendar_derived=calendar_derived)
    if entity_key:
        entity = next(iter(entity_key))[0]
        if groups - entity_key <= projected and any(table == entity for table, _ in projected):
            return True
        if composite_fk_labels_projected(groups, projected, schema):
            return True
        if len(entity_key) == 1 and groups - entity_key <= projected:
            pairs = _join_key_pairs(scope, schema)
            for (t1, c1), (t2, c2) in pairs:
                if (t2, c2) in entity_key and t1 != entity and any(table == t1 for table, _ in projected):
                    if _entity_identity(schema, t1, ()) == {(t1, c1)}:
                        return True
        return False
    if composite_fk_labels_projected(groups, projected, schema):
        return True
    if len(groups) == 1:
        g_pair = next(iter(groups))
        pairs = _join_key_pairs(scope, schema)
        for (t1, c1), (t2, c2) in pairs:
            if (t2, c2) == g_pair and t1 != g_pair[0] and any(table == t1 for table, _ in projected):
                if _entity_identity(schema, t1, ()) == {(t1, c1)}:
                    return True
    pairs = _join_key_pairs(scope, schema)
    equiv_groups = set(groups)
    for g_t, g_c in list(groups - projected):
        for (t1, c1), (t2, c2) in pairs:
            if (t2, c2) == (g_t, g_c) and t1 != g_t and any(table == t1 for table, _ in projected):
                if _entity_identity(schema, t1, ()) == {(t1, c1)}:
                    equiv_groups.discard((g_t, g_c))
                    equiv_groups.add((t1, c1))
                    break
    for table in {owner for owner, _ in equiv_groups - projected}:
        primary_key = {(table, col["name"]) for col in schema[table]["columns"] if col.get("pk")}
        if not primary_key or not primary_key <= equiv_groups or not any(owner == table for owner, _ in equiv_groups & projected):
            return False
    return True


def _group_items(scope, schema):
    group = scope.expression.args.get("group")
    if not group or any(group.args.get(k) for k in ("grouping_sets", "cube", "rollup", "totals")):
        return []
    if group.args.get("all"):
        return [item.unalias() for item in scope.expression.selects if not item.find(exp.AggFunc)]
    return [_clause_item(scope, item, schema, grouping=True) for item in group.expressions]


def _local_column(scope, column, schema):
    """Resolve a column to its source alias, even when two aliases use the same CTE."""
    if not isinstance(column, exp.Column) or column.is_star:
        return None
    name = column.name.casefold()
    matches = []
    for alias, (_, source) in scope.selected_sources.items():
        if column.table and column.table.casefold() != alias.casefold():
            continue
        if isinstance(source, Scope):
            present = any(not item.is_star for item in _projected(source, name)) or bool(
                column_owner(scope, exp.column(name, table=alias), schema)
            )
        elif isinstance(source, exp.Table):
            present = any(col.casefold() == name for col in _direct_columns(schema, relation_name(source, schema)))
        else:
            continue
        if present:
            matches.append((alias, name))
    return matches[0] if len(matches) == 1 else None


def _join_equalities(scope, join, schema, previous):
    joined = join.this.alias_or_name
    for term in _conjuncts(join.args.get("on")):
        if isinstance(term, exp.EQ):
            left = _local_column(scope, term.this.unnest(), schema)
            right = _local_column(scope, term.expression.unnest(), schema)
            if left and right:
                for match, other in ((left, right), (right, left)):
                    if match[0] == joined and other[0] in previous:
                        yield match, other
    for column in join.args.get("using") or []:
        left = [_local_column(scope, exp.column(column.name, table=alias), schema) for alias in previous]
        matches = [key for key in left if key]
        if len(matches) == 1 and (right := _local_column(scope, exp.column(column.name, table=joined), schema)):
                yield right, matches[0]


def _inner_join_key(scope, column, schema):
    """An equality required of every matched row excludes NULL on both operands."""
    joins = scope.expression.args.get('joins') or []
    if not joins or any(join.side or join.kind not in {'', 'INNER', 'CROSS'} for join in joins):
        return False
    key = _local_column(scope, column, schema)
    if not key or not isinstance(scope.selected_sources[key[0]][1], exp.Table):
        return False
    previous = {scope.expression.args['from_'].this.alias_or_name}
    for join in joins:
        if any(key in pair for pair in _join_equalities(scope, join, schema, previous)):
            return True
        previous.add(join.this.alias_or_name)
    return False


def _left_join_count_columns(scope, column, schema, table):
    """Direct child columns that are non-null on matches, null on unmatched rows."""
    joins = scope.expression.args.get('joins') or []
    if not joins:
        return set()
    key = _local_column(scope, column, schema)
    if not key or not isinstance(scope.selected_sources[key[0]][1], exp.Table):
        return set()
    previous = {scope.expression.args['from_'].this.alias_or_name}
    for join in joins:
        alias = join.this.alias_or_name
        if alias == key[0] and join.side == 'LEFT':
            match_columns = {left[1] for left, _ in _join_equalities(scope, join, schema, previous)}
            return {name for name in _direct_columns(schema, table)
                    if name.casefold() in match_columns or _column_not_null(schema, (table, name))}
        previous.add(alias)
    return set()


def _branch_join_pairs(scope, schema):
    """Guaranteed equalities, kept together by JOIN and by source alias pair."""
    base = scope.expression.args.get("from_")
    if not base:
        return
    previous = {base.this.alias_or_name}
    for join in scope.expression.args.get("joins") or []:
        pairs = {}
        for left, right in _join_equalities(scope, join, schema, previous):
            for child, parent in ((left, right), (right, left)):
                child_col = column_owner(scope, exp.column(child[1], table=child[0]), schema)
                parent_col = column_owner(scope, exp.column(parent[1], table=parent[0]), schema)
                if child_col and parent_col:
                    pairs.setdefault((child[0], parent[0]), set()).add((child[1], child_col, parent_col))
        yield from pairs.items()
        previous.add(join.this.alias_or_name)


def _edge_pairs(path):
    edges = {}
    for link in path:
        fact, parent = link['fact_table'], link['entity_table']
        edges.setdefault((fact, parent), set()).add(((fact, link['fact_column']), (parent, link['entity_column'])))
    return list(edges.values())


def _branch_tables(source, schema):
    if isinstance(source, Scope):
        return result_tables(source, schema)
    name = relation_name(source, schema)
    return {name} if name else set()


def _measure_inputs(root, schema, links):
    """Recover metric inputs from the used SQL when a planner omitted part of the contract."""
    facts, sensitive = set(), set()
    for scope in _used_query_scopes(root, set()):
        for item in scope.expression.selects:
            for agg in walk_in_scope(item):
                if not isinstance(agg, AGGREGATES) or isinstance(agg.parent, exp.Window):
                    continue
                arg, _, distinct = _aggregate_input(agg)
                tables = {owner[0] for col in arg.find_all(exp.Column) if (owner := column_owner(scope, col, schema))} if arg else set()
                if isinstance(arg, exp.Star) and len(scope.selected_sources) == 1:
                    tables = _branch_tables(next(iter(scope.selected_sources.values()))[1], schema)
                if len(tables) > 1:
                    # A measure over an event and its key-preserving lookups has one row per event.
                    # Test the actual ON clauses; the existence of a catalog path alone is insufficient.
                    drivers = {table for table in tables if _branch_inner_edges(scope, table, schema, links, {}) is not None}
                    if len(drivers) == 1:
                        tables = drivers
                facts.update(tables)
                if not distinct and isinstance(agg, (exp.Sum, exp.Count, exp.Avg, exp.Stddev, exp.StddevSamp, exp.StddevPop)):
                    sensitive.update(tables)
    return facts, sensitive


def _fact_lookup_edges(scope, fact, schema, links, cache):
    """Trace required join equalities from the fact to inputs with a complete lookup key."""
    sources = {alias: src for alias, (_, src) in scope.selected_sources.items()}
    drivers = {alias for alias, src in sources.items() if fact in _branch_tables(src, schema)}
    if len(drivers) != 1:
        return None
    edges = []
    lookups = []
    for (child, parent), pairs in _branch_join_pairs(scope, schema):
        edges.append({(left, right) for _, left, right in pairs})
        key = _source_key(sources[child], schema, links, cache)
        if key and key <= {name for name, _, _ in pairs}:
            lookups.append((parent, child))
    while more := {lookup for driver, lookup in lookups if driver in drivers} - drivers:
        drivers.update(more)
    return edges if drivers == sources.keys() else None


def _counts_fact_rows(scope, fact, schema, links):
    """Only the driving FROM input supplies counted rows; EXISTS never multiplies them."""
    cache = {}
    while scope:
        if _fact_lookup_edges(scope, fact, schema, links, cache) is None:
            return False
        source = next(src for _, src in scope.selected_sources.values() if fact in _branch_tables(src, schema))
        if isinstance(source, exp.Table):
            return True
        if (source.set_operation_scopes or any(source.expression.args.get(k) for k in ('group', 'distinct', 'limit', 'offset'))
                or any(isinstance(node, exp.AggFunc) and not isinstance(node.parent, exp.Window)
                       for item in source.expression.selects for node in walk_in_scope(item))):
            return False
        scope = source
    return False


def _branch_inner_edges(source, fact, schema, links, cache):
    """Every join before grouping must preserve the driving fact's multiplicity."""
    edges = []
    for scope in _used_query_scopes(source, set()):
        if len(scope.selected_sources) < 2:
            continue
        joins = _fact_lookup_edges(scope, fact, schema, links, cache)
        if joins is None:
            return None
        edges.extend(joins)
    return edges


def grouped_fact_count_preserves_grain(scope, schema, fact, links):
    """A grouped COUNT(*) counts fact rows when every join is an inner lookup from that fact."""
    joins = scope.expression.args.get("joins") or []
    return (
        bool(_group_items(scope, schema))
        and all(not join.side for join in joins)
        and any(isinstance(source, exp.Table) and relation_name(source, schema) == fact
                for _, source in scope.selected_sources.values())
        and _branch_inner_edges(scope, fact, schema, links, {}) is not None
    )


class FanoutStop(str):
    """A fan-out rejection without a repairable branch witness."""


def independent_branch_error(root, schema, step, entity):
    return branch_diagnosis(root, schema, step, entity, {})


def branch_diagnosis(root, schema, step, entity, witness):
    """Prove the grain at the first relational meeting of independent metric branches."""
    if not entity:
        group_tables = {owner[0] for item in _group_items(root, schema) if isinstance(item, exp.Column)
                        and (owner := column_owner(root, item, schema))}
        if len(group_tables) != 1:
            return None
        entity = group_tables.pop()
    measures = step.get('aggregates') or []
    links = [*(step.get('metric_relationships') or []), *(step.get('required_joins') or [])]
    facts, sensitive = _measure_inputs(root, schema, links)
    facts.update(a['table'] for a in measures if a['table'] in schema)
    sensitive.update(a['table'] for a in measures if a['table'] in schema and a['function'] in {'SUM', 'COUNT', 'AVG', 'STDDEV'} and not a.get('distinct'))
    for item in step.get('having') or []:
        h_table = (item.get('column') or {}).get('table')
        if h_table in schema:
            facts.add(h_table)
            if item['aggregate'] in {'SUM', 'COUNT', 'AVG'} and not item.get('distinct'):
                sensitive.add(h_table)
    facts.discard(entity)
    if len(facts) < 2 or not facts & sensitive:
        return None
    branches = detect_multi_child_fanout(schema, entity, facts)['branches']
    if not branches:
        return None
    edges = {}
    assoc_facts: dict[str, dict] = {}
    grouped_on_root = {
        owner
        for g in _group_items(root, schema)
        if isinstance(g_col := g.unnest(), exp.Column) and (owner := column_owner(root, g_col, schema))
    }
    single_sensitive = len(sensitive & facts) <= 1
    for fact, *_ in branches:
        paths = declared_metric_paths(schema, fact, entity)
        if paths == []:
            verified = [link for link in links if link.get('source') == 'verified_key'
                        and link['fact_table'] == fact and link['entity_table'] == entity]
            if len(verified) == 1:
                paths = [verified]
            else:
                contrib = resolve_contribution_plan(schema, entity, fact)
                if contrib.get('outcome') == 'ok' and contrib.get('kind') == 'association_bridge' and not contrib.get('needs_dedup'):
                    assoc_facts[fact] = contrib
                    continue
        if not paths or len(paths) != 1:
            witness.update(code="unknown_path")
            return f'Join fanout: cannot prove a unique key path from {fact} to {entity}.'
        if single_sensitive and fact not in sensitive:
            link_fact_cols = {lnk['fact_column'].casefold() for lnk in paths[0] if lnk.get('fact_table') == fact}
            fact_grouped_cols = {col.casefold() for tbl, col in grouped_on_root if tbl == fact}
            covered_cols = link_fact_cols | fact_grouped_cols
            fact_meta = schema.get(fact) or {}
            pk_cols = {c['name'].casefold() for c in fact_meta.get('columns', []) if c.get('pk')}
            unique_sets = ([pk_cols] if pk_cols else []) + [
                {col.casefold() for col in ucols} for ucols in fact_meta.get('unique_indexes') or [] if ucols
            ]
            if link_fact_cols and fact_grouped_cols and any(uset <= covered_cols for uset in unique_sets):
                # A non-sensitive dimension child whose join + GROUP BY covers a complete unique key
                # adds at most one row per (entity, group) and cannot multiply a single fact branch.
                continue
        edges[fact] = _edge_pairs(paths[0])
    if len(edges) + len(assoc_facts) < 2 and not assoc_facts:
        return None

    if assoc_facts:
        # An association-bridge attribute (e.g. movies_genres via movies_directors -> movies) is safe
        # when pre-aggregated to its hub key in a subquery/CTE or when all branch aggregates are DISTINCT.
        cache = {}
        for fact, contrib in assoc_facts.items():
            hub = contrib.get('hub_table') or contrib.get('bridge_table')
            reduced = False
            if contrib.get('hub_table') is None:
                fact_links = contrib.get('fact_links') or []
                if (len(fact_links) == 1 and fact_links[0].get('entity_table') == fact
                        and _entity_identity(schema, fact, ()) == {(fact, fact_links[0].get('entity_column'))}):
                    # M:1 onto fact's complete PK from the unique bridge adds at most 1 row per bridge tuple.
                    reduced = True
            for scope in _used_query_scopes(root, set()):
                if reduced:
                    break
                for alias, src in scope.selected_sources.items():
                    actual_src = src[1] if isinstance(src, tuple) else src
                    if isinstance(actual_src, Scope) and fact in _branch_tables(actual_src, schema):
                        skey = _source_key(actual_src, schema, links, cache)
                        if skey and any(
                            fk['table'] == hub and fk['from'].casefold() in skey
                            for fk in schema.get(fact, {}).get('foreign_keys', [])
                        ):
                            reduced = True
            if not reduced:
                # Also safe if SQL contains no un-distinct COUNT/SUM/AVG across the unreduced attribute branch
                distinct_only = all(
                    isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct)
                    for scope in _used_query_scopes(root, set())
                    for agg in scope.expression.find_all(exp.AggFunc)
                    if agg.find_ancestor(exp.Select) is scope.expression
                )
                if not distinct_only:
                    return (f"Join fanout: pre-aggregate `{fact}` to one row per `{hub or entity}` key in a CTE "
                            "before joining the association branch.")
        if len(edges) < 2:
            return None

    witness.update(code="independent_branches_multiply", entity=entity, facts=sorted(facts),
                   sensitive=sorted(sensitive), edges={f: [sorted(e) for e in path] for f, path in edges.items()})
    reason = (f'Join fanout: aggregate {", ".join(sorted(edges))} independently to one row per {entity} '
              'key before combining them. Group and join on every component of the proven key.')
    cache = {}
    proved = set()
    for scope in _used_query_scopes(root, set()):
        sources = {alias: source for alias, (_, source) in scope.selected_sources.items()}
        inputs = {alias: edges.keys() & _branch_tables(source, schema) for alias, source in sources.items()}
        active = {alias: leaves for alias, leaves in inputs.items() if leaves}
        if len(active) < 2 or len(set.union(*active.values())) < 2:
            continue
        # Each fact must arrive on its own keyed input and meet the same entity alias.
        anchors = {alias for alias, source in sources.items()
                   if isinstance(source, exp.Table) and relation_name(source, schema) == entity}
        joins = list(_branch_join_pairs(scope, schema))
        for alias, leaves in active.items():
            if len(leaves) != 1:
                return reason
            fact = next(iter(leaves))
            source = sources[alias]
            key = _source_key(source, schema, links, cache)
            inner_edges = _branch_inner_edges(source, fact, schema, links, cache) if isinstance(source, Scope) else []
            if inner_edges is None or not all(any(edge <= found for found in inner_edges) for edge in edges[fact][:-1]):
                return reason
            terminal = edges[fact][-1]
            allowed = [terminal]
            if any(terminal <= found for found in inner_edges):
                allowed.append({(parent, parent) for _, parent in terminal})
            anchors &= {other for (child, other), pairs in joins if child == alias and key and any(
                expected <= {(left, right) for _, left, right in pairs} and
                key <= {name for name, left, right in pairs if (left, right) in expected} for expected in allowed)}
            proved.add(fact)
        if not anchors:
            return reason
    return None if proved == edges.keys() else reason


def branch_shape(root, schema, step, witness, *, repaired):
    """Only direct siblings. Fingerprint physical inputs at their first meeting."""
    query = root.expression
    parent, joins = query.args.get("from_"), query.args.get("joins") or []
    metrics = {(a["function"], a["table"], a["column"]) for a in step.get("aggregates", [])}
    base = parent and root.selected_sources.get(parent.this.alias_or_name, (None, None))[1]
    if (not isinstance(base, exp.Table) or relation_name(base, schema) != witness["entity"]
            or not isinstance(query, exp.Select) or query.args.get("where")
            or query.find(exp.Having, exp.Window, exp.Distinct) or len(joins) != len(witness["edges"])
            or {t for _, t, _ in metrics} != set(witness["edges"]) or any(a.get("distinct") for a in step["aggregates"])):
        return None
    pairs, shape = dict(_branch_join_pairs(root, schema)), {}
    for join in joins:
        source = root.selected_sources.get(join.this.alias_or_name, (None, None))[1]
        tables = _branch_tables(source, schema) if source else set()
        if (join.side != ("LEFT" if step.get("include_unmatched") else "")
                or len(tables) != 1 or isinstance(source, Scope) != repaired):
            return None
        fact = next(iter(tables))
        keys = {(left, right) for _, left, right in pairs.get((join.this.alias_or_name, parent.this.alias_or_name), ())}
        if not keys or [sorted(keys)] != witness["edges"].get(fact) or fact in shape:
            return None
        filters = [p for p in step.get("predicates", []) if p["table"] == fact]
        if repaired:
            branch = source.expression
            groups = [column_owner(source, g, schema) for g in _group_items(source, schema) if isinstance(g, exp.Column)]
            required = {(fact, p["column"], p["operator"], _value(p["value"])) for p in filters}
            if (not isinstance(branch, exp.Select) or len(source.selected_sources) != 1
                    or not isinstance(next(iter(source.selected_sources.values()))[1], exp.Table)
                    or set(groups) != {left for left, _ in keys} or len(groups) != len(_group_items(source, schema))
                    or branch.args.get("limit") or branch.args.get("offset") or not branch.find(exp.AggFunc)
                    or len(list(_conjuncts(join.args.get("on")))) != len(keys)
                    or len(list(_where_terms(source))) != len(required) or _required_conditions(source, schema, {}) != required
                    or any(not isinstance(s.unalias(), (exp.Column, *AGGREGATES)) for s in branch.selects)
                    or any(not isinstance(a.this, (exp.Column, exp.Star)) for a in branch.find_all(exp.AggFunc))):
                return None
        shape[fact] = [join.side, sorted(keys), sorted(groups) if repaired else [],
                       "where" if repaired else "on", filters, sorted(m for m in metrics if m[1] == fact)]
    if not metrics <= {m[:3] for m in _projection_aggregates(root, schema)} or (repaired and query.args.get("group")):
        return None
    for item in query.selects if repaired else ():
        value = item.unalias()
        if step.get("include_unmatched") and any(m[0] == "COUNT" for m in _projection_aggregates(root, schema, [item])):
            if not isinstance(value, exp.Coalesce) or value.expressions != [exp.Literal.number(0)]:
                return None
            value = value.this
        if not isinstance(value, exp.Column):
            return None
    return shape


def sibling_aggregate_fanout(scope, schema):
    """Find independent child measures multiplied by another child of the same parent."""
    base = scope.expression.args.get("from_")
    joins = scope.expression.args.get("joins") or []
    if not base or len(joins) < 2:
        return None
    sources = {alias: source for alias, (_, source) in scope.selected_sources.items()}
    children_by_parent = {}
    matched_keys = {}
    tables = {}
    previous = {base.this.alias_or_name}
    for join in joins:
        for left, right in _join_equalities(scope, join, schema, previous):
            for (child, child_key), (parent, parent_key) in ((left, right), (right, left)):
                child_owner = column_owner(scope, exp.column(child_key, table=child), schema)
                parent_owner = column_owner(scope, exp.column(parent_key, table=parent), schema)
                if not child_owner or not parent_owner or child_owner[0] == parent_owner[0]:
                    continue
                fact, entity = child_owner[0], parent_owner[0]
                if any(fk["table"].casefold() == entity.casefold() and fk["from"].casefold() == child_owner[1].casefold()
                       for fk in schema[fact].get("foreign_keys", [])):
                    link = resolve_metric_relationship(schema, entity, fact)
                    if link and (link["entity_column"], link["fact_column"]) == (parent_owner[1], child_owner[1]):
                        tables[parent], tables[child] = entity, fact
                        children_by_parent.setdefault(parent, set()).add(child)
                        matched_keys.setdefault((parent, child), set()).add((child, child_key))
        previous.add(join.this.alias_or_name)
    if not any(len(children) > 1 for children in children_by_parent.values()):
        return None

    measures, sensitive = set(), set()
    for item in scope.expression.selects:
        for agg in walk_in_scope(item):
            if not isinstance(agg, (exp.Count, exp.Sum, exp.Max, exp.Min)) or isinstance(agg.parent, exp.Window):
                continue
            columns = {_local_column(scope, col, schema) for col in agg.this.find_all(exp.Column)} if agg.this else set()
            aliases = {column[0] if column else None for column in columns}
            if len(aliases) == 1 and (alias := next(iter(aliases))) in sources:
                measures.add(alias)
                if isinstance(agg, (exp.Sum, exp.Count)) and not isinstance(agg.this, exp.Distinct):
                    sensitive.add(alias)

    grouped_keys = {_local_column(scope, item, schema) for item in _group_items(scope, schema)}
    for parent, children in children_by_parent.items():
        if len(children & measures) < 2:
            continue
        for other in sorted(children):
            if not (sensitive & (children - {other})):
                continue
            identity = {(other, key) for key in _source_key(sources[other], schema, (), {})}
            if not identity or not identity <= (grouped_keys | matched_keys[parent, other]):
                facts = ", ".join(sorted({tables[child] for child in children}))
                return (f"Join fanout: aggregate {facts} independently by their key for {tables[parent]} before joining "
                        "the measures, or calculate each measure in a correlated subquery.")
    return None


def _joins_grouped_facts_on_entity_key(scope, source, equalities, schema, links):
    if not isinstance(source, Scope) or not source.expression.args.get("group"):
        return True
    facts = result_tables(source, schema)
    for (group_alias, group_column), (parent_alias, parent_column) in equalities:
        parent = scope.selected_sources[parent_alias][1]
        if not isinstance(parent, exp.Table) or not (entity := relation_name(parent, schema)):
            continue
        parent_key = column_owner(scope, exp.column(parent_column, table=parent_alias), schema)
        if parent_key not in _entity_identity(schema, entity, links):
            continue
        relationships = [*links, *(resolve_metric_relationship(schema, entity, fact) for fact in facts)]
        related_keys = {(link["fact_table"], link["fact_column"]) for link in relationships if link
                        and link["fact_table"] in facts and (link["entity_table"], link["entity_column"]) == parent_key}
        group_key = column_owner(scope, exp.column(group_column, table=group_alias), schema)
        if related_keys and group_key not in related_keys | {parent_key}:
            return False
    return True


def _is_id_or_key_col(name: str) -> bool:
    return bool(re.search(r"(?:^|_)(?:id|key)$", name, re.I) or re.search(r"[a-z0-9](?:Id|Key)$", name))


def _is_numeric_col(schema: dict, table: str, column: str) -> bool:
    meta = (schema or {}).get(table) or {}
    for col in meta.get("columns") or ():
        if str(col.get("name") or "").casefold() == column.casefold():
            dtype = str(col.get("type") or "")
            return bool(re.search(r"\b(?:INT(?:EGER|2|4|8)?|BIGINT|SMALLINT|TINYINT|REAL|FLOAT|DOUBLE|NUMERIC|DECIMAL|NUMBER)\b", dtype, re.I))
    return False


def _exported_source_columns(source, schema):
    mapping = {}
    outputs = source.outer_columns or []
    for index, item in enumerate(source.expression.selects):
        projection = item.unalias()
        if isinstance(projection, exp.Star) or (isinstance(projection, exp.Column) and projection.is_star):
            if len(source.selected_sources) == 1 and not outputs:
                return None
            continue
        key = _local_column(source, projection, schema)
        if key:
            name = outputs[index] if index < len(outputs) else item.alias_or_name
            if name and name != "*":
                mapping.setdefault(key, set()).add(name.casefold())
    return mapping


def _window_partition_keys(scope, target_source, schema):
    """Yield sets of exported column names partitioned 1-to-1 by rn = 1 ROW_NUMBER() windows."""
    if not isinstance(target_source, Scope) or target_source.set_operation_scopes:
        return []
    if target_source.expression.args.get("group") or target_source.expression.args.get("having"):
        return []
    if any(isinstance(n, exp.AggFunc) and not isinstance(n.parent, exp.Window)
           for it in target_source.expression.selects for n in walk_in_scope(it)):
        return []
    exported = _exported_source_columns(target_source, schema)
    keys = []
    for win_scope, window in _filtered_rank_windows(scope, schema, first_only=True):
        if win_scope is not target_source or not isinstance(window.this, exp.RowNumber):
            continue
        partition = window.args.get("partition_by") or []
        if not partition or not all(isinstance(p.unnest(), exp.Column) for p in partition):
            continue
        local_cols = [_local_column(target_source, p.unnest(), schema) for p in partition]
        if None in local_cols:
            continue
        if exported is None:
            cols = {c for _, c in local_cols}
            if len(cols) == len(local_cols):
                keys.append(cols)
        else:
            mapped = [exported.get(k) for k in local_cols]
            if all(mapped):
                keys.append([sorted(m) for m in mapped])
    return keys


def _window_key_matches(wkeys, equalities):
    for spec in wkeys:
        if isinstance(spec, set):
            if spec <= {match[1] for match, _ in equalities if match[1] in spec}:
                return True
        else:
            matched_names = {match[1] for match, _ in equalities}
            if all(any(name in matched_names for name in names) for names in spec):
                return True
    return False


def _count_unique_per_group(root, schema, table, column, links):
    """True when (table, column) + outer GROUP BY covers a declared PK/unique index and joins do not multiply."""
    if root.set_operation_scopes or not root.expression.args.get("group"):
        return False
    sources = root.selected_sources
    table_aliases = [
        alias for alias, (_, src) in sources.items()
        if isinstance(src, exp.Table) and relation_name(src, schema) == table
    ]
    if len(table_aliases) != 1:
        return False
    t_alias = table_aliases[0]
    joins = root.expression.args.get("joins") or []
    if any(j.side not in {"", "LEFT"} for j in joins):
        return False
    base = root.expression.args.get("from_")
    if not base:
        return False
    base_alias = base.this.alias_or_name
    where = root.expression.args.get("where")
    where_terms = list(_conjuncts(where.this if where else None))
    eq_clauses = [where.this if where else None, *(j.args.get("on") for j in joins if j.side == "")]
    adj = {}
    for clause in eq_clauses:
        for term in _conjuncts(clause):
            if isinstance(term, exp.EQ) and isinstance(term.this, exp.Column) and isinstance(term.expression, exp.Column):
                k1, k2 = _local_column(root, term.this, schema), _local_column(root, term.expression, schema)
                if k1 and k2:
                    adj.setdefault(k1, set()).add(k2)
                    adj.setdefault(k2, set()).add(k1)
    grouped = set()
    queue = [k for g in _group_items(root, schema) if isinstance(g.unnest(), exp.Column) and (k := _local_column(root, g.unnest(), schema))]
    while queue:
        cur = queue.pop()
        if cur in grouped:
            continue
        grouped.add(cur)
        queue.extend(adj.get(cur, set()) - grouped)
    grouped_on_table = {col for al, col in grouped if al == t_alias}
    cols_covered = {column.casefold()} | grouped_on_table
    meta = schema.get(table) or {}
    pk_cols = {c["name"].casefold() for c in meta.get("columns") or () if c.get("pk")}
    uq_sets = [
        {c.casefold() for c in (idx.get("columns") if isinstance(idx, dict) else idx) or ()}
        for idx in meta.get("unique_indexes") or ()
    ]
    key_covered = (bool(pk_cols) and pk_cols <= cols_covered) or any(bool(uq) and uq <= cols_covered for uq in uq_sets)
    if not key_covered:
        return False
    cache = {}
    if base_alias != t_alias:
        base_key = _source_key(sources[base_alias][1], schema, links, cache)
        # Base source isn't the entity table unless equated completely to a post-join source.
        if not base_key:
            return False
    previous = {base_alias}
    for join in joins:
        joined = join.this.alias_or_name
        if joined not in sources:
            return False
        if joined == t_alias:
            previous.add(joined)
            continue
        source = sources[joined][1]
        equalities = list(_join_equalities(root, join, schema, previous))
        if join.side == "LEFT" and _requires_missing_join_row(root, schema, joined, source, {k for k, _ in equalities}, where_terms):
            previous.add(joined)
            continue
        key = _source_key(source, schema, links, cache)
        matches = [(m, o) for m, o in equalities if m[1] in key]
        if not (key and key <= {m[1] for m, _ in matches} and _joins_grouped_facts_on_entity_key(root, source, matches, schema, links)):
            if not (isinstance(source, Scope) and _window_key_matches(_window_partition_keys(root, source, schema), equalities)):
                return False
        previous.add(joined)
    return True


def _lookup_keys(scope, schema, links, cache, *, before_aggregation=False):
    """Identify the driving key of a projection with only many-to-one lookups."""
    select = scope.expression
    base = select.args.get("from_")
    if not base or select.args.get("group") or select.args.get("having") or (not before_aggregation and any(
        isinstance(node, exp.AggFunc) and not isinstance(node.parent, exp.Window)
        for item in select.selects for node in walk_in_scope(item)
    )):
        return set()
    alias = base.this.alias_or_name
    sources = scope.selected_sources
    if alias not in sources:
        return set()
    first_key = _source_key(sources[alias][1], schema, links, cache)
    if not first_key:
        return set()
    previous = {alias}
    where = select.args.get("where")
    where_terms = list(_conjuncts(where.this if where else None))
    for join in select.args.get("joins") or []:
        joined = join.this.alias_or_name
        if join.side not in {"", "LEFT"} or joined not in sources:
            return set()
        source = sources[joined][1]
        equalities = list(_join_equalities(scope, join, schema, previous))
        if join.side == "LEFT" and _requires_missing_join_row(scope, schema, joined, source,
                                                              {key for key, _ in equalities}, where_terms):
            previous.add(joined)
            continue
        key = _source_key(source, schema, links, cache)
        matches = [(match, other) for match, other in equalities if match[1] in key]
        if not (key and key <= {match[1] for match, _ in matches}
                and _joins_grouped_facts_on_entity_key(scope, source, matches, schema, links)):
            if not (isinstance(source, Scope) and _window_key_matches(_window_partition_keys(scope, source, schema), equalities)):
                return set()
        previous.add(joined)
    return {(alias, name) for name in first_key}


def _group_key(scope, schema, links):
    keys = {_local_column(scope, item, schema) for item in _group_items(scope, schema)}
    if None in keys:
        return set()
    # Same-table attributes do not increase a group that already contains the
    # base table's full key. Keep distinct aliases separate in a self-join.
    aliases = {alias for alias, _ in keys}
    if len(aliases) == 1:
        alias = next(iter(aliases))
        source = scope.selected_sources[alias][1]
        if isinstance(source, exp.Table) and (table := relation_name(source, schema)):
            primary_key = {(alias, name.casefold()) for _, name in _entity_identity(schema, table, links)}
            if primary_key and primary_key <= keys:
                return primary_key
    return keys


def _source_key(source, schema, links, cache):
    if isinstance(source, exp.Table):
        table = relation_name(source, schema)
        return {column.casefold() for _, column in _entity_identity(schema, table, links)} if table else set()
    if not isinstance(source, Scope) or source.set_operation_scopes:
        return set()
    if source in cache:
        return cache[source]
    cache[source] = set()
    distinct = source.expression.args.get("distinct")
    if distinct and not distinct.args.get("on"):
        outputs = source.outer_columns or [item.output_name for item in source.expression.selects]
        names = {name.casefold() for name in outputs}
        if len(names) == len(source.expression.selects) and not (names & {"", "*"}):
            cache[source] = names
    if source.expression.args.get("group"):
        keys = _group_key(source, schema, links)
    else:
        keys = _lookup_keys(source, schema, links, cache)
    if not keys and len(source.selected_sources) == 1:
        _, inner_src = next(iter(source.selected_sources.values()))
        wkeys = _window_partition_keys(source, inner_src, schema)
        if wkeys:
            exported_top = _exported_source_columns(source, schema)
            inner_al = next(iter(source.selected_sources))
            for spec in wkeys:
                col_sets = [[c] for c in sorted(spec)] if isinstance(spec, set) else spec
                resolved_names = set()
                if exported_top is None:
                    resolved_names = {names[0] for names in col_sets if names}
                else:
                    for names in col_sets:
                        found = next((next(iter(exported_top[(inner_al, n)])) for n in names if (inner_al, n) in exported_top), None)
                        if found:
                            resolved_names.add(found)
                if len(resolved_names) == len(col_sets):
                    cache[source] = resolved_names
                    return cache[source]
    if not keys:
        return cache[source]
    exported = {}
    for index, item in enumerate(source.expression.selects):
        projection = item.unalias()
        if projection.is_star:
            # An unambiguous wildcard exposes the key under its existing name.
            if len(source.selected_sources) == 1 and not source.outer_columns and (
                not isinstance(projection, exp.Column) or projection.table in source.selected_sources
            ):
                exported.update({key: key[1] for key in keys})
        elif (key := _local_column(source, projection, schema)) in keys:
            name = source.outer_columns[index] if index < len(source.outer_columns) else item.alias_or_name
            exported[key] = name.casefold()
    if keys <= exported.keys():
        cache[source] = set(exported.values())
    return cache[source]


def _has_per_entity_grain(request, schema, entity, entity_names):
    if not entity_names:
        return False
    other_endings = {re.split(r"[_ ]", table.casefold())[-1].removesuffix("s") for table in schema if table != entity}
    short_names = {name.split("_")[-1] for name in entity_names if "_" in name}
    short_names = {name for name in short_names if name.removesuffix("s") not in other_endings}
    names = "|".join(re.escape(name).replace("_", "[_ ]") for name in entity_names | short_names)
    return bool(re.search(rf"\b(?:(?:for\s+(?:each|every)|per|which)\s+(?:[\w-]+\s+){{0,3}}(?:{names})\b"
                          rf"|what\s+(?:is|are|were)\s+(?:the\s+)?(?:[\w-]+\s+){{0,3}}(?:{names})\b"
                          rf"|for\s+(?:{names})\s+(?:where|that|which)\b)", request, re.I))


def _stated_entity_labels(request, schema, entity):
    """Identify named result fields so inferred grouping attributes can stay internal."""
    labels = set()
    columns = list(_direct_columns(schema, entity))
    col_names = {c.casefold() for c in columns}
    entity_low = (entity or "").casefold()
    entity_words = {entity_low, entity_low[:-3] + "y" if entity_low.endswith("ies") else entity_low.removesuffix("s")}
    other_words = set()
    for table in schema or {}:
        t_low = table.casefold()
        if t_low == entity_low:
            continue
        sing = t_low[:-3] + "y" if t_low.endswith("ies") else t_low.removesuffix("s")
        for form in (t_low, sing, t_low.replace("_", " "), sing.replace("_", " ")):
            if form and form not in entity_words and form not in col_names:
                other_words.add(form)
    for m_clause in re.finditer(
        r"\b(?:return|list|show(?: me)?|display|give(?: me)?|include(?:\s+(?:its|their|the|also))?)\s+((?:[^.!?;]|(?<=\w)\.(?=\w))+)",
        request, re.I,
    ):
        if re.search(r"\b(?:no|not|never|don['’]t|without)\s+(?:also\s+)?$", request[:m_clause.start()], re.I):
            continue
        projection = re.split(r"\b(?:sorted|ordered|where|whose)\b", m_clause.group(1), maxsplit=1, flags=re.I)[0]
        projection = re.sub(r"\b(?:no|not|never|without|except|exclud\w*|omit\w*)\b[^,;.!?]*", "", projection, flags=re.I)
        for column in columns:
            name = re.escape(column).replace("_", "[_ ]")
            for match in re.finditer(rf"\b{name}\b", projection, re.I):
                prefix = projection[:match.start()]
                suffix = projection[match.end():]
                if re.match(r"^\s*(?:=|!=|>=|<=|<|>|\bis\b|\bin\b|\blike\b|\bbetween\b)", suffix, re.I):
                    continue
                if dot := re.search(r"([a-z_][a-z0-9_]*)\s*\.\s*$", prefix, re.I):
                    if dot.group(1).casefold() != entity_low:
                        continue
                else:
                    if mod := re.search(r"\b([a-z_][a-z0-9_]*)(?:['’]s|['’])?\s+$", prefix, re.I):
                        if mod.group(1).casefold() in other_words:
                            continue
                    if of_m := re.match(r"^\s+of\s+(?:the\s+|each\s+|every\s+|a\s+|an\s+)?([a-z_][a-z0-9_]*)\b", suffix, re.I):
                        if of_m.group(1).casefold() in other_words:
                            continue
                labels.add((entity, column))
                break
    return labels


def _entity_identity(schema, entity, links):
    primary_key = {(entity, col["name"]) for col in schema[entity]["columns"] if col.get("pk")}
    if primary_key:
        return primary_key
    # Imports can have a verified unique key without a declared primary key.
    verified = {(entity, link["entity_column"]) for link in links
                if link["entity_table"] == entity and link.get("source") == "verified_key"}
    return verified if len(verified) == 1 else set()


def _tied_partition_column(request, schema):
    if not TIED_RESULTS.search(request):
        return None
    match = re.search(r"\b(?:within|for) each\s+[`\"]?(\w+)\b(?:\s+[`\"]?(\w+)\b)?", request, re.I)
    if not match:
        return None
    table = _named_table(match[1], schema) if match[2] else None
    name = match[2] if table else match[1]
    labels = [(t, c) for t in ([table] if table else schema) for c in _direct_columns(schema, t) if c.casefold() == name.casefold()]
    return labels[0] if len(labels) == 1 else None


def requested_tied_groups(request, schema, partition=None):
    """Find the partition and named entity key for a tied ranking."""
    partition = partition or _tied_partition_column(request, schema)
    if not partition:
        return set()
    keys = set()
    for table in schema:
        identity = _entity_identity(schema, table, ())
        if len(identity) == 1:
            _, column = next(iter(identity))
            if column.casefold() not in {"id", "key"} and re.search(
                rf"\b(?:show|return|list|include)\b[^?.!;]*\b{re.escape(column)}\b", request, re.I,
            ):
                keys |= identity
    return {partition, *keys} if len(keys) == 1 else set()


def _joins_partition_maximum(scope, schema, partition, measures):
    """The grouped maximum and the returned score must come from the same tally."""
    base = scope.expression.args.get('from_')
    previous = {base.this.alias_or_name} if base else set()
    for join in scope.expression.args.get('joins') or []:
        pairs = list(_join_equalities(scope, join, schema, previous)) if not join.side else []
        previous.add(join.this.alias_or_name)
        for joined, earlier in pairs:
            for (ma, maximum), (ta, tally) in ((joined, earlier), (earlier, joined)):
                peaks = scope.selected_sources[ma][1]
                scores = scope.selected_sources[ta][1]
                if not isinstance(peaks, Scope) or not isinstance(scores, Scope) or len(peaks.selected_sources) != 1:
                    continue
                if next(iter(peaks.selected_sources.values()))[1] is not scores:
                    continue
                keys = _group_items(peaks, schema)
                if len(keys) != 1 or not isinstance(keys[0], exp.Column) or column_owner(peaks, keys[0], schema) != partition:
                    continue
                if not any(isinstance(m, exp.Max) and isinstance(m.this, exp.Column) and m.this.name.casefold() == tally
                           for m in _projected(peaks, maximum)):
                    continue
                if not measures & _sort_bindings(scope, exp.column(tally, table=ta), schema):
                    continue
                if any({a, b} == {ma, ta} and all(column_owner(scope, exp.column(c, table=t), schema) == partition
                                                  for t, c in ((a, x), (b, y))) for (a, x), (b, y) in pairs):
                    return True
    return False


def _second_distinct_bindings(step, schema):
    """Yield (partition, measure, protected_row_keys) casefold owners per requirement.

    Only requirements whose quote/rule describes a second-largest distinct
    ranking (or an explicit DENSE_RANK rank=2 rule) qualify. Columns are
    canonicalized against the schema; ambiguous bindings are skipped.
    """
    bindings = []
    for requirement in step.get("read_requirements") or []:
        if not isinstance(requirement, dict):
            continue
        text = f"{requirement.get('quote') or ''} {requirement.get('rule') or ''}"
        ranked = re.search(r"\bsecond[- ](?:largest|highest|greatest)\b|\b2nd[- ](?:largest|highest|greatest)\b"
                           r"|\bsecond[- ]distinct\b", text, re.I)
        dense = "dense_rank" in text.casefold() and re.search(r"\b(?:rank\s*=\s*2|rk\s*=\s*2)\b", text, re.I)
        if not (ranked or dense):
            continue
        columns = []
        for column in requirement.get("columns") or []:
            if not isinstance(column, dict) or not column.get("table") or not column.get("column"):
                continue
            table = next((name for name in schema if name.casefold() == str(column["table"]).casefold()), None)
            if table is None:
                continue
            name = next((name for name in _direct_columns(schema, table)
                         if name.casefold() == str(column["column"]).casefold()), None)
            if name:
                columns.append((table.casefold(), name.casefold()))
        columns = list(dict.fromkeys(columns))
        if len(columns) < 2:
            continue

        def is_pk(owner):
            table = next(name for name in schema if name.casefold() == owner[0])
            return any(col["name"].casefold() == owner[1] and col.get("pk")
                       for col in schema[table].get("columns", []))

        non_pk = [owner for owner in columns if not is_pk(owner)]
        if len(columns) >= 3 and len(non_pk) == 2:
            partition, measure = non_pk
        else:
            partition, measure = columns[0], columns[1]
        protected = set()
        measure_table = next(name for name in schema if name.casefold() == measure[0])
        for col in schema[measure_table].get("columns", []):
            if col.get("pk"):
                protected.add((measure_table.casefold(), col["name"].casefold()))
        bindings.append((partition, measure, protected))
    return bindings


def _fanout_unwrap_scope(source):
    """Follow single-source projection wrappers (derived tables) to the underlying scope."""
    seen = set()
    while isinstance(source, Scope) and source not in seen:
        seen.add(source)
        unwrapped = _projection_source(source)
        if unwrapped is None or unwrapped is source:
            break
        source = unwrapped
    return source


def _fanout_scope_owners(scope, schema):
    owners = set()
    for item in _group_items(scope, schema):
        if isinstance(item, exp.Column) and (owner := column_owner(scope, item, schema)):
            owners.add((owner[0].casefold(), owner[1].casefold()))
    return owners


def _fanout_scope_is_dedup(scope, schema, partition, measure):
    """One output row per (partition, measure): GROUP BY exactly that pair, or
    SELECT DISTINCT of exactly that pair. Any extra grouping column keeps the
    scope per-row for fanout purposes."""
    if len(_group_items(scope, schema)) == 2 and _fanout_scope_owners(scope, schema) == {partition, measure}:
        return True
    if (scope.expression.args.get("distinct") and len(scope.expression.selects) == 2
            and all(isinstance(item.unalias(), exp.Column) for item in scope.expression.selects)):
        projected = {(table.casefold(), column.casefold())
                     for table, column in _projected_columns(scope, schema)}
        return projected == {partition, measure}
    return False


def _fanout_scope_is_grouped_max(scope, schema, partition, measure):
    """Grouped partition MAX(measure) summary (the _joins_partition_maximum shape)."""
    if len(_group_items(scope, schema)) != 1 or _fanout_scope_owners(scope, schema) != {partition}:
        return False
    for item in scope.expression.selects:
        node = item.unalias()
        if isinstance(node, exp.Max) and isinstance(node.this, exp.Column):
            owner = column_owner(scope, node.this, schema)
            if owner and (owner[0].casefold(), owner[1].casefold()) == measure:
                return True
    return False


def _second_distinct_fanout_error(scopes, schema, step):
    """Reject self-joining a per-row CTE/derived scope on (partition, measure)
    without a row-key equality, for second-distinct requirement steps only.

    Uses sqlglot scopes (traverse_scope via _used_query_scopes): identical
    underlying scopes (including derived-table wrappers) and CTE-vs-base-table
    pairs are matched; legit grouped-MAX summary joins, exact (partition,
    measure) dedup CTEs, row-key joins, and correlated COUNT(DISTINCT)
    subqueries (single-source scopes) pass.
    """
    bindings = _second_distinct_bindings(step, schema)
    if not bindings or not scopes:
        return None
    root = scopes[-1]

    def owner_of(scope, node):
        local = _local_column(scope, node, schema)
        if not local:
            return None, None
        owner = column_owner(scope, exp.column(local[1], table=local[0]), schema)
        return local[0].casefold(), ((owner[0].casefold(), owner[1].casefold()) if owner else None)

    for scope in _used_query_scopes(root, set()):
        try:
            aliases = list(scope.selected_sources)
            if len(aliases) < 2:
                continue
            equalities = {}

            def record(left_node, right_node, scope=scope, equalities=equalities):
                if not isinstance(left_node, exp.Column) or not isinstance(right_node, exp.Column):
                    return
                left_alias, left_owner = owner_of(scope, left_node.unnest())
                right_alias, right_owner = owner_of(scope, right_node.unnest())
                if not left_alias or not right_alias or left_alias == right_alias:
                    return
                key = tuple(sorted((left_alias, right_alias)))
                owners = equalities.setdefault(key, set())
                if left_owner is not None and left_owner == right_owner:
                    owners.add(left_owner)

            terms = list(_where_terms(scope))
            for join in scope.expression.args.get("joins") or []:
                terms.extend(_conjuncts(join.args.get("on")))
                for column in join.args.get("using") or []:
                    joined = join.this.alias_or_name
                    for alias in aliases:
                        if alias.casefold() != joined.casefold():
                            record(exp.column(column.name, table=joined),
                                   exp.column(column.name, table=alias))
            for term in terms:
                if isinstance(term, exp.EQ):
                    record(term.this, term.expression)

            sources = {alias: _fanout_unwrap_scope(scope.selected_sources[alias][1]) for alias in aliases}
            for partition, measure, protected in bindings:
                for index, alias_a in enumerate(aliases):
                    for alias_b in aliases[index + 1:]:
                        source_a, source_b = sources[alias_a], sources[alias_b]
                        same_scope = isinstance(source_a, Scope) and source_a is source_b
                        cte_vs_base = False
                        per_row = None
                        for scope_source, other in ((source_a, source_b), (source_b, source_a)):
                            if isinstance(scope_source, Scope) and isinstance(other, exp.Table):
                                base = relation_name(other, schema)
                                if base and base.casefold() in {
                                        table.casefold() for table in result_tables(scope_source, schema)}:
                                    cte_vs_base = True
                                    per_row = scope_source
                        if not (same_scope or cte_vs_base):
                            continue
                        if same_scope:
                            per_row = source_a
                        scopes_in_pair = [source for source in (source_a, source_b) if isinstance(source, Scope)]
                        key = tuple(sorted((alias_a.casefold(), alias_b.casefold())))
                        owners = equalities.get(key, set())
                        if protected and protected <= owners:
                            continue
                        if any((_fanout_scope_is_dedup(item, schema, partition, measure)
                                and {partition, measure} <= owners)
                               or (_fanout_scope_is_grouped_max(item, schema, partition, measure)
                                   and partition in owners) for item in scopes_in_pair):
                            continue
                        if not owners or owners & ({partition, measure} | protected):
                            kind = "CTE-vs-base-table join" if cte_vs_base else "per-row CTE self-join"
                            protected_names = ", ".join(".".join(owner) for owner in sorted(protected)) or "the row key"
                            return (f"Fanout risk: {kind} ({alias_a}, {alias_b}) joins on "
                                    f"{'.'.join(partition)} / {'.'.join(measure)} without the unique row key "
                                    f"({protected_names}), multiplying tied rows. Filter a single-pass "
                                    "DENSE_RANK() CTE to rank = 2, or use a correlated COUNT(DISTINCT ...) "
                                    "subquery, instead of self-joining the per-row CTE.")
        except (ValueError, KeyError, TypeError, AttributeError):
            return "Fanout risk: unable to prove the join key. Use a single ranked source."
    return None


def _returns_tally(scope, field, measures, schema):
    base = scope.expression.args.get("from_")
    previous = {base.this.alias_or_name} if base else set()
    equalities = []
    for join in scope.expression.args.get("joins") or []:
        if not join.side:
            equalities.extend(_join_equalities(scope, join, schema, previous))
        previous.add(join.this.alias_or_name)
    for item in _projected(scope, field):
        if item.is_star:
            item = exp.column(field, table=item.table if isinstance(item, exp.Column) else None)
        if measures & _sort_bindings(scope, item, schema):
            return True
        if key := _local_column(scope, item, schema):
            # A join on tally = partition maximum can display either side of that equality.
            if any(measures & _sort_bindings(scope, exp.column(c, table=a), schema)
                   for a, c in _equivalent_owners(key, equalities) - {key}):
                return True
    return False


def _tied_distinct_count_error(root, request, schema, partition, groups):
    match = re.search(r"\bmost distinct (\w+)\b", request, re.I)
    table = _named_table(match[1], schema) if match else None
    keys = _entity_identity(schema, table, ()) if table else set()
    if len(keys) != 1:
        return None
    primary = next(iter(keys))
    for scope in _used_query_scopes(root, set()):
        for fact, parent in _join_key_pairs(scope, schema):
            if parent == primary and _linked_keys({fact}, schema, table, ()).get(fact) == primary:
                keys.add(fact)
    measures = {('COUNT', *key, True) for key in keys}
    output = set(requested_result_columns(request))
    labels = {col.casefold() for _, col in groups}
    if labels and labels < output and len(output - labels) == 1:
        tally = next(iter(output - labels))
        if not _returns_tally(root, tally, measures, schema):
            return f"Return the distinct count used to rank the winners as {tally}."
    scope = root
    while scope:
        for source, window in _filtered_rank_windows(scope, schema):
            parts = window.args.get('partition_by') or []
            order = window.args.get('order')
            if (isinstance(window.this, (exp.Rank, exp.DenseRank)) and len(parts) == 1 and isinstance(parts[0], exp.Column)
                    and column_owner(source, parts[0], schema) == partition and order and len(order.expressions) == 1):
                score = order.expressions[0]
                if score.args.get('desc') and measures & _sort_bindings(source, score.this, schema):
                    return None
        if _joins_partition_maximum(scope, schema, partition, measures):
            return None
        scope = _projection_source(scope)
    return (f"Count distinct {'.'.join(primary)} values per entity and {'.'.join(partition)}. Keep every rank 1 "
            "within that partition, ordered by the count descending, or join its maximum on both partition and score.")


def _linked_keys(keys, schema, entity, links):
    """Translate only confirmed fact keys for the same result entity."""
    mapped = {}
    for owner in keys - {None}:
        table, column = owner
        if table == entity:
            continue
        declared = resolve_metric_relationship(schema, entity, table)
        for link in [*links, declared]:
            if link and (link["entity_table"], link["fact_table"], link["fact_column"]) == (entity, table, column):
                mapped[owner] = (entity, link["entity_column"])
    return mapped


def _join_key_pairs(scope, schema):
    """Base-column equalities guaranteed for each output row of an inner join."""
    base = scope.expression.args.get("from_")
    if not base:
        return set()
    previous = {base.this.alias_or_name}
    pairs = set()
    for join in scope.expression.args.get("joins") or []:
        if not join.side:
            for eq in _join_equalities(scope, join, schema, previous):
                left, right = (column_owner(scope, exp.column(name, table=alias), schema) for alias, name in eq)
                if left and right:
                    pairs.update(((left, right), (right, left)))
        previous.add(join.this.alias_or_name)
    return pairs


_ZERO_FOR_NO_MATCH = re.compile(r"\b(?:use|return|show|give) (?:zero|0) for (?:no|missing|unmatched)\b", re.I)
_ZERO_FOR_EMPTY_ENTITY = re.compile(r"\b(?:zero|0) (?:if|when)\b[^.!?;]*\b(?:had|has|have) no qualifying\b", re.I)
_ZERO_SCORE = re.compile(r"\bwith none (?:scores?|gets?|receives?) (?:zero|0)\b", re.I)
_UNMATCHED_PATTERNS = (
    _ZERO_FOR_NO_MATCH,
    _ZERO_FOR_EMPTY_ENTITY,
    _ZERO_SCORE,
    re.compile(r"\b(?:including|include|even)\s+(?:[\w-]+\s+){1,3}with none\b", re.I),
    re.compile(r"\beven (?:ones|those) (?:that )?(?:were idle|sat idle)\b", re.I),
    re.compile(r"\b(?:include|including|even)\s+(?:[\w-]+\s+){1,3}(?:with|(?:that|who)\s+(?:have|has|had))\s+(?:no|zero)\b", re.I),
    re.compile(r"\b(?:include|including)\b[^?!.;]*\b(?:unrated|nobody\s+rated|never\s+rated|not\s+rated|"
               r"no\s+(?:ratings?|matches|related\s+rows?|orders?|loans?|purchases?|records?|rows?)|"
               r"without\s+(?:any\s+)?(?:ratings?|matches|related\s+rows?|orders?|loans?|purchases?)|"
               r"zero\s+(?:ratings?|matches|related\s+rows?|orders?|loans?|purchases?|rows?|count))\b", re.I),
    re.compile(r"\beven\s+(?:if|those|ones)\b[^?!.;]*\b(?:no|none|nobody|never|not|zero)\b[^?!.;]*"
               r"\b(?:rated|ratings?|matches|orders?|loans?|purchases?|rows?|records?|related)\b", re.I),
    re.compile(r"\bwith (?:no|zero)\s+(?:[\w-]+\s+){1,3}as (?:zero|0)\b", re.I),
)


def requests_include_unmatched(text: str) -> bool:
    """True when the wording asks to keep entities that have no related rows."""
    return bool(text) and any(pattern.search(text) for pattern in _UNMATCHED_PATTERNS)


def _unmatched_source_tables(source, schema):
    if isinstance(source, Scope):
        return result_tables(source, schema)
    if isinstance(source, exp.Table) and (name := relation_name(source, schema)):
        return {name}
    return set()


def _unmatched_filtered(scope, scopes, schema, facts):
    """A WHERE/HAVING clause on the fact side (or a fact EXISTS/IN) drops unmatched entities."""
    by_expression = {id(item.expression): item for item in scopes}
    where = scope.expression.args.get("where")
    if where:
        for node in walk_in_scope(where.this):
            if isinstance(node, exp.Exists):
                inner = by_expression.get(id(node.this))
                if inner and result_tables(inner, schema) & facts:
                    return True
            if isinstance(node, exp.In) and node.args.get("query"):
                inner = by_expression.get(id(node.args["query"].this))
                if inner and result_tables(inner, schema) & facts:
                    return True
            if isinstance(node, exp.Column) and (owner := column_owner(scope, node, schema)) and owner[0] in facts:
                return True
    having = scope.expression.args.get("having")
    if having:
        for node in walk_in_scope(having.this):
            if not isinstance(node, (exp.GT, exp.GTE, exp.NEQ)):
                continue
            symbol = COMPARISONS[type(node)]
            for aggregate, other, operator in (
                (node.this, node.expression, symbol),
                (node.expression, node.this, REVERSED.get(symbol, symbol)),
            ):
                threshold = _sql_literal(other)
                if threshold is None or not isinstance(aggregate, AGGREGATES):
                    continue
                rejects_zero = (
                    (operator == ">" and threshold >= 0)
                    or (operator == ">=" and threshold >= 1)
                    or (operator == "!=" and threshold == 0)
                )
                if rejects_zero and any(
                    (column_owner(scope, column, schema) or (None,))[0] in facts
                    for column in aggregate.find_all(exp.Column)
                ):
                    return True
    return False


def _scope_preserves_unmatched(scope, scopes, schema, entity, facts):
    tables_by_alias = {
        alias.lower(): _unmatched_source_tables(source, schema)
        for alias, (_, source) in scope.selected_sources.items()
    }
    entity_aliases = {alias for alias, tables in tables_by_alias.items() if tables == {entity}}
    if not entity_aliases:
        return False
    joins = scope.expression.args.get("joins") or []
    if len(tables_by_alias) == 1 and not joins:
        return not _unmatched_filtered(scope, scopes, schema, facts)
    for join in joins:
        target = (join.this.alias_or_name or "").casefold()
        side = (join.args.get("side") or "").upper()
        if side in {"LEFT", "FULL"} and tables_by_alias.get(target, set()) & facts and target not in entity_aliases:
            if not _unmatched_filtered(scope, scopes, schema, facts):
                return True
        if side in {"RIGHT", "FULL"} and target in entity_aliases:
            base_tables = set().union(*(tables for alias, tables in tables_by_alias.items() if alias != target))
            if base_tables & facts and not _unmatched_filtered(scope, scopes, schema, facts):
                return True
    return False


def _preserves_unmatched(root, scopes, schema, entity, facts):
    """Follow the result path only, so an unused preserving CTE cannot excuse an inner join."""
    if root.set_operation_scopes:
        branches = root.set_operation_scopes
        if isinstance(root.expression, exp.Except):
            branches = branches[:1]
        return all(_preserves_unmatched(branch, scopes, schema, entity, facts) for branch in branches)
    scope, seen = root, set()
    while scope and scope not in seen:
        seen.add(scope)
        if _scope_preserves_unmatched(scope, scopes, schema, entity, facts):
            return True
        scope = _projection_source(scope)
    return False


def _partition_pick_order(request, schema):
    """Bind explicitly named keys for selecting the latest or earliest row within a group."""
    latest = re.search(r"\b(latest|earliest)\s+[`\"]?(\w+)\b", request, re.I)
    recency = re.search(r"\b(?:use|using)\s+[`\"]?(\w+)[`\"]?\s+for recency\b", request, re.I)
    if recency and re.search(r"\b(?:latest|most recent)\b", request, re.I):
        keys = [(recency[1], True)]
    elif latest:
        keys = [(latest[2], latest[1].casefold() == "latest")]
    else:
        return []
    if tie := re.search(r"\b(?:when\b[^?.!;]*?\btie(?:s)?|break(?:ing)?\s+ties)\b[^?.!;]*?"
                        r"\b(higher|lower|highest|lowest|larger|smaller)\s+[`\"]?(\w+)\b", request, re.I) or re.search(
        r"\b(higher|lower|larger|smaller)\s+[`\"]?(\w+)[`\"]?\s+when\b[^.?!;]*\btie\b", request, re.I,
    ):
        keys.append((tie[2], tie[1].casefold() in {"higher", "highest", "larger"}))
    order = []
    for name, desc in keys:
        owners = [(table, col) for table in schema for col in _direct_columns(schema, table) if col.casefold() == name.casefold()]
        if len(owners) > 1 and order:
            owners = [owner for owner in owners if owner[0] == order[0][1]]
        if len(owners) != 1:
            return []
        order.append((None, *owners[0], None, desc))
    return order


def _filtered_rank_windows(scope, schema, *, first_only=True):
    """Yield windows whose output is directly constrained by a rank cutoff."""
    clauses = [(field, clause.this, None) for field in ("where", "qualify") if (clause := scope.expression.args.get(field))]
    clauses.extend(("on", join.args.get("on"), join.this.alias_or_name if join.side else None)
                   for join in scope.expression.args.get("joins") or [] if join.side in {"", "LEFT"})
    for field, condition, optional_alias in clauses:
        for term in _conjuncts(condition):
            if not isinstance(term, exp.EQ if first_only else (exp.EQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
                continue
            for candidate, rank in ((term.this.unnest(), term.expression), (term.expression.unnest(), term.this)):
                if not isinstance(rank, exp.Literal) or not rank.is_int or (first_only and _sql_literal(rank) != 1):
                    continue
                if optional_alias and (not (key := _local_column(scope, candidate, schema)) or key[0] != optional_alias):
                    continue  # An ON test on the preserved side does not filter those rows.
                for source, projection, _ in _derived_expressions(scope, candidate, {scope}):
                    if isinstance(projection, exp.Window):
                        yield source, projection
                if field == "qualify" and isinstance(window := _clause_item(scope, candidate, schema), exp.Window):
                    yield scope, window


def _partition_matches(scope, source, window, entity_key, schema, links):
    partition = window.args.get("partition_by") or []
    if not all(isinstance(key, exp.Column) for key in partition):
        return False
    keys = {column_owner(source, key, schema) for key in partition}
    if keys == entity_key and len(scope.selected_sources) == 1:
        return True
    # A rank on the related key often runs before the entity's display table
    # is joined. Prove the actual equality and the one-row label lookup.
    entity = next(iter(entity_key))[0]
    if scope == source or len(scope.selected_sources) != 2 or not keys:
        return False
    mapping = _linked_keys(keys, schema, entity, links)
    pairs = _join_key_pairs(scope, schema)
    return (set(mapping) == keys and set(mapping.values()) == entity_key
            and all((fact, parent) in pairs for fact, parent in mapping.items())
            and any(isinstance(item, exp.Table) and relation_name(item, schema) == entity
                    for _, item in scope.selected_sources.values()))


def _latest_phrase(request):
    match = re.search(r"\bfor\s+(?:each|every)\s+([a-z][a-z0-9_ -]*?)"
                      r"(?=\s+(?:with|where|that|who|whose|return|keep|retain)\b|\s*[,.;]|$)", request, re.I)
    return re.sub(r"\s+", " ", match.group(1).strip().casefold()) if match else None


def _latest_entity_phrase(request, schema):
    phrase = _latest_phrase(request)
    if not phrase:
        return None
    last = phrase.split()[-1]
    variants = {phrase, last, last[:-1] if last.endswith("s") else last + "s"}
    matches = []
    for table, meta in schema.items():
        if meta.get("kind") == "index":
            continue
        forms = table_name_forms(table)
        suffixes = {form.replace("-", " ").split()[-1].split("_")[-1] for form in forms if form.split()}
        if variants & (forms | suffixes):
            matches.append(table)
    return matches[0] if len(matches) == 1 else None


def _latest_partition_pairs(request, root, schema, child, links, entity_key):
    pairs = set()
    phrase_table = _latest_entity_phrase(request, schema)

    def add_link(parent):
        link = next((item for item in links or [] if item.get("entity_table") == parent
                     and item.get("fact_table") == child), None) or resolve_metric_relationship(schema, parent, child)
        if link:
            parent_key = (parent, link["entity_column"])
            child_key = (child, link["fact_column"])
            pairs.update({(parent_key, child_key), (child_key, child_key)})

    if phrase_table and phrase_table != child:
        add_link(phrase_table)
    elif not phrase_table:
        phrase = _latest_phrase(request)
        if phrase:
            last = phrase.split()[-1]
            owners = [(table, col) for table in schema if schema[table].get("kind") != "index"
                      for col in _direct_columns(schema, table) if col.casefold() == last]
            if len(owners) == 1:
                pairs.add((owners[0], owners[0]))
        if not pairs:
            projected_tables = {table for table, _ in _projected_columns(root, schema)}
            for parent in result_tables(root, schema) | projected_tables:
                if parent != child:
                    add_link(parent)
    identity = _entity_identity(schema, child, links)
    if phrase_table == child and len(identity) == 1:
        owner = next(iter(identity))
        pairs.add((owner, owner))
    if entity_key and len(entity_key) == 1:
        owner = next(iter(entity_key))
        pairs.add((owner, owner))
    return pairs


def _equivalent_owners(owner, pairs):
    seen = {owner}
    frontier = [owner]
    while frontier:
        current = frontier.pop()
        for left, right in pairs:
            other = right if left == current else left if right == current else None
            if other and other not in seen:
                seen.add(other)
                frontier.append(other)
    return seen


def _normalized_correlated_keys(inner, outer, schema):
    outer_pairs = _join_key_pairs(outer, schema)
    inner_pairs = _join_key_pairs(inner, schema)
    return {(outer_key, inner_key) for outer_key, inner_key in _correlated_keys(inner, outer, schema)
            for outer_key in _equivalent_owners(outer_key, outer_pairs)
            for inner_key in _equivalent_owners(inner_key, inner_pairs)}


def _latest_filter_satisfied(inner, outer, required, outer_conditions, schema, by_expression):
    if required in _required_conditions(inner, schema, by_expression):
        return True
    for term in _where_terms(inner):
        if not isinstance(term, exp.EQ):
            continue
        for local, remote in ((term.this, term.expression), (term.expression, term.this)):
            if (isinstance(local.unnest(), exp.Column) and isinstance(remote.unnest(), exp.Column)
                    and column_owner(inner, local.unnest(), schema) == required[:2]
                    and column_owner(outer, remote.unnest(), schema) == required[:2]
                    and required in outer_conditions):
                return True
    return False


def _latest_filters_satisfied(inner, outer, required_filters, outer_conditions, schema, by_expression):
    return all(_latest_filter_satisfied(inner, outer, required, outer_conditions, schema, by_expression)
               for required in required_filters)


def _better_row_indices(inner, outer, node, partition_order, schema):
    node = node.unnest()
    if isinstance(node, exp.Or):
        def parts(item):
            item = item.unnest()
            if isinstance(item, exp.Or):
                yield from parts(item.this)
                yield from parts(item.expression)
            else:
                yield item

        indices = set()
        for part in parts(node):
            covered = _better_row_indices(inner, outer, part, partition_order, schema)
            if covered is None:
                return None
            indices |= covered
        return indices
    if isinstance(node, exp.And):
        equalities, better = set(), None
        for term in _conjuncts(node):
            if isinstance(term, exp.EQ):
                owners = []
                for candidate, scope in ((term.this, inner), (term.expression, outer)):
                    owners.append(column_owner(scope, candidate.unnest(), schema)
                                  if isinstance(candidate.unnest(), exp.Column) else None)
                if owners[0] and owners[1]:
                    equalities.add((owners[0], owners[1]))
                continue
            covered = _better_row_indices(inner, outer, term, partition_order, schema)
            if covered is None or len(covered) != 1 or better is not None:
                return None
            better = next(iter(covered))
        if better is None:
            return None
        # Owners are plain (table, column) pairs here, unlike partition_order entries.
        expected = {(partition_order[j][1], partition_order[j][2]) for j in range(better)}
        return {better} if equalities == {(owner, owner) for owner in expected} else None
    operator = COMPARISONS.get(type(node))
    if operator not in {">", "<"}:
        return None
    left, right = node.this.unnest(), node.expression.unnest()
    if isinstance(left, exp.Tuple) and isinstance(right, exp.Tuple):
        if len(left.expressions) != len(partition_order) or len(right.expressions) != len(partition_order):
            return None
        directions = {entry[4] for entry in partition_order}
        if directions not in ({True}, {False}):
            return None
        for other_node, root_node, entry in zip(left.expressions, right.expressions, partition_order):
            if not (isinstance(other_node.unnest(), exp.Column) and isinstance(root_node.unnest(), exp.Column)
                    and column_owner(inner, other_node.unnest(), schema) == entry[1:3]
                    and column_owner(outer, root_node.unnest(), schema) == entry[1:3]):
                return None
        wanted = ">" if directions == {True} else "<"
        return set(range(len(partition_order))) if operator == wanted else None
    if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
        return None
    for other_node, root_node, other_first in ((left, right, True), (right, left, False)):
        inner_owner = column_owner(inner, other_node, schema)
        outer_owner = column_owner(outer, root_node, schema)
        if not inner_owner or inner_owner != outer_owner:
            continue
        index = next((i for i, entry in enumerate(partition_order) if entry[1:3] == inner_owner), None)
        if index is None:
            return None
        effective = operator if other_first else REVERSED.get(operator)
        return {index} if effective == (">" if partition_order[index][4] else "<") else None
    return None


def _check_latest_selection(scopes, schema, request, partition_order, required_filters, links, entity_key):
    """Require a proven one-row-per-partition winner for an explicit latest-row request."""
    root = scopes[-1]
    child = partition_order[0][1]
    accepted_pairs = _latest_partition_pairs(request, root, schema, child, links, entity_key)
    # In a rollup of retained facts the outer dimension is also part of the inner partition.
    retained = re.search(r"\bsum\s+(?:the\s+)?(?:retained|selected)\s+(\w+)\s+(?:per|for each)\s+(\w+)\b", request, re.I)
    composite = set()
    if retained and (rollup := _named_table(retained[2], schema)) and (
        amount := next((c for c in _direct_columns(schema, child) if c.casefold() == retained[1].casefold()), None)
    ):
        names = {_latest_entity_phrase(request, schema), rollup}
        for parent in names - {None, child}:
            if link := resolve_metric_relationship(schema, parent, child):
                fact_key = (child, link["fact_column"])
                accepted_pairs.update({((parent, link["entity_column"]), fact_key), (fact_key, fact_key)})
                composite.add(fact_key)
        eligibility = re.split(r"[.!?;]", request[:retained.start()])
        for clause in eligibility:
            if re.search(r"\b(?:latest|most recent|earliest)\b", clause, re.I):
                required_filters |= _dated_fact_filters(clause, schema, child, partition_order[0][1:3])
        zero = bool(_ZERO_SCORE.search(request) or _ZERO_FOR_NO_MATCH.search(request))
        totals = [_signed_total(root, item.unalias(), schema, (child, amount), {root}) for item in root.expression.selects]
        if not any(total and total[0] == 1 and (not zero or total[1]) for total in totals):
            return f"Sum the retained {child}.{amount} values with the requested empty-set fallback.", False
        if zero and not _preserves_unmatched(root, scopes, schema, rollup, {child}):
            return f"Start from {rollup} and keep entities without qualifying {child}.", False
        group = _entity_identity(schema, rollup, links)
        if group and (error := _check_groups(root, group, schema, True, links, group, [], False)):
            return error, False
    known = {(child, c) for c in _direct_columns(schema, child) if re.search(rf"\bknown\s+{re.escape(c)}\b", request, re.I)}
    if not accepted_pairs:
        return None, False
    by_expression = {id(scope.expression): scope for scope in scopes}
    identity = _entity_identity(schema, child, links)
    order_owners = [entry[1:3] for entry in partition_order]

    def subquery_scope(node):
        node = node.unnest()
        return by_expression.get(id(node.this if isinstance(node, exp.Subquery) else node))

    def has_partition(inner, outer):
        matches = _normalized_correlated_keys(inner, outer, schema) & accepted_pairs
        return composite <= {local for _, local in matches} if composite else bool(matches)

    def filters_ok(inner, outer, outer_conditions):
        return (_latest_filters_satisfied(inner, outer, required_filters, outer_conditions, schema, by_expression)
                and all(_filters_out_nulls(inner, schema, owner) for owner in known))

    def window_proves(source, window):
        if not isinstance(window.this, exp.RowNumber):
            return False
        partition = window.args.get("partition_by") or []
        local_owners = {column_owner(source, key, schema) if isinstance(key.unnest(), exp.Column) else None
                        for key in partition}
        accepted_local = {owner for pair in accepted_pairs for owner in pair}
        partition_ok = local_owners == composite if composite else local_owners <= accepted_local and len(local_owners) == 1
        return (partition_ok and window.args.get("order") is not None
                and _check_order(source, schema, partition_order, window_order=window.args.get("order")) is None
                and required_filters <= _required_conditions(source, schema, by_expression)
                and all(_filters_out_nulls(source, schema, owner) for owner in known))

    connected, stack, connected_seen = [], [root], set()
    while stack:
        current = stack.pop()
        if id(current) in connected_seen:
            continue
        connected_seen.add(id(current))
        connected.append(current)
        stack.extend(source for _, source in current.selected_sources.values() if isinstance(source, Scope))

    parent_keys = [(parent, fact) for parent, fact in accepted_pairs if parent[0] != child and fact[0] == child]
    for connected_scope in connected:
        if error := _latest_label_join_error(connected_scope, schema, parent_keys):
            return error, False
    for connected_scope in connected:
        for source, window in _filtered_rank_windows(connected_scope, schema):
            if window_proves(source, window):
                return None, True

    scope, seen = root, set()
    while scope and scope not in seen:
        seen.add(scope)
        scope_conditions = _required_conditions(scope, schema, by_expression)
        terms = list(_conjuncts((scope.expression.args.get("where") or exp.Where()).this)) \
            if scope.expression.args.get("where") else []
        extreme_proofs = {}
        for term in terms:
            # NOT EXISTS (no strictly better related row) proof.
            if (better_scope := _exists_scope(term, by_expression, negated=True)) is not None:
                if (child in result_tables(better_scope, schema) and has_partition(better_scope, scope)
                        and filters_ok(better_scope, scope, scope_conditions)):
                    for comparison in _where_terms(better_scope):
                        covered = _better_row_indices(better_scope, scope, comparison, partition_order, schema)
                        if covered == set(range(len(partition_order))):
                            return None, True
                continue
            if not isinstance(term, exp.EQ):
                continue
            for candidate, other in ((term.this, term.expression), (term.expression, term.this)):
                candidate = candidate.unnest()
                inner = subquery_scope(other.unnest())
                if not isinstance(candidate, exp.Column) or inner is None or inner.set_operation_scopes:
                    continue
                candidate_owner = column_owner(scope, candidate, schema)
                if not candidate_owner or candidate_owner[0] != child:
                    continue
                selects = inner.expression.selects
                if len(selects) != 1 or child not in result_tables(inner, schema):
                    continue
                if not has_partition(inner, scope) or not filters_ok(inner, scope, scope_conditions):
                    continue
                projected = selects[0].unalias()
                # Correlated top-one proof: the candidate equals the sole ordered winner's key.
                if (isinstance(projected, exp.Column) and not inner.expression.args.get("group")
                        and column_owner(inner, projected, schema) == candidate_owner
                        and len(identity) == 1 and candidate_owner in identity):
                    limit = inner.expression.args.get("limit")
                    count = limit and (limit.args.get("expression") or limit.args.get("count"))
                    if (_sql_literal(count) == 1
                            and _check_order(inner, schema, partition_order,
                                             window_order=inner.expression.args.get("order")) is None):
                        return None, True
                # Chained-extremum proof: every requested key is pinned in order.
                aggregate = projected.this if isinstance(projected, exp.Distinct) and len(projected.expressions) == 1 else projected
                if isinstance(aggregate, exp.AggFunc) and candidate_owner in order_owners:
                    index = order_owners.index(candidate_owner)
                    wanted = exp.Max if partition_order[index][4] else exp.Min
                    argument = aggregate.this
                    if isinstance(argument, exp.Distinct) and len(argument.expressions) == 1:
                        argument = argument.expressions[0]
                    if (isinstance(aggregate, wanted) and isinstance(argument.unnest(), exp.Column)
                            and column_owner(inner, argument.unnest(), schema) == candidate_owner
                            and not inner.expression.args.get("group")):
                        correlated = _normalized_correlated_keys(inner, scope, schema)
                        if all((owner, owner) in correlated for owner in order_owners[:index]):
                            extreme_proofs[index] = True
        if len(extreme_proofs) == len(partition_order):
            return None, True
        scope = _projection_source(scope)
    local = {owner for pair in accepted_pairs for owner in pair}
    columns = ", ".join(f"{entry[1]}.{entry[2]} {'DESC' if entry[4] else 'ASC'}" for entry in partition_order)
    return (f"Select one latest row per {', '.join(sorted(f'{t}.{c}' for t, c in local))} ordered by {columns}: use "
            "ROW_NUMBER partitioned by that key, a correlated top-one equality, chained MAX/MIN equalities, or "
            "NOT EXISTS with no strictly better row. Apply the requested filters inside the selection and include "
            "every requested tie-breaker."), False


def _latest_label_join_error(scope, schema, parent_keys):
    """Check the actual edge where a ranked fact and its label table meet, in either join order."""
    base = scope.expression.args.get("from_")
    if not parent_keys or not base or not scope.expression.args.get("joins"):
        return None
    sources = {alias: _unmatched_source_tables(source, schema) for alias, (_, source) in scope.selected_sources.items()}
    previous = {base.this.alias_or_name}
    left = set(sources.get(base.this.alias_or_name, ()))
    for join in scope.expression.args["joins"]:
        alias = join.this.alias_or_name
        right = sources.get(alias, set())
        pairs = {frozenset(column_owner(scope, exp.column(name, table=table), schema) for table, name in equality)
                 for equality in _join_equalities(scope, join, schema, previous)}
        for parent, fact in parent_keys:
            if ((parent[0] in left and fact[0] in right) or (fact[0] in left and parent[0] in right)) and (
                frozenset((parent, fact)) not in pairs
            ):
                return f"Join the selected row to its label using {'.'.join(fact)} = {'.'.join(parent)}."
        left.update(right)
        previous.add(alias)
    return None


def _check_groups(root, groups, schema, complete, links, entity_key, partition_order, latest_proved, derived_groups=frozenset(), calendar_derived=frozenset(), *, limit=None):
    from agent.verification.aggregate_grain import grouped_source_with_total

    scope = root
    seen = set()
    cache = {}
    labels_projected = _group_labels_projected(root, groups, schema, entity_key, derived_groups, calendar_derived)
    # Complete-key grain grouped internally (hide-key): the entity identity is
    # grouped but not projected, while every other declared label is projected.
    # _group_labels_projected requires an entity-table column in the projection,
    # which a cross-table label (e.g. the partition) does not satisfy.
    projected_cols = _projected_columns(root, schema, derived_groups=derived_groups, calendar_derived=calendar_derived)
    complete_grouped = bool(
        entity_key and groups - entity_key and entity_key <= groups
        and groups - entity_key <= projected_cols
    )
    if not (labels_projected or complete_grouped) and entity_key and len(entity_key) == 1 and groups == entity_key:
        ent_pair = next(iter(entity_key))
        root_pairs = _join_key_pairs(root, schema)
        complete_grouped = any(
            (p_tbl, p_pk) != ent_pair
            and _entity_identity(schema, p_tbl, links) == {(p_tbl, p_pk)}
            and any(col_tbl == p_tbl and col_name != p_pk for col_tbl, col_name in projected_cols)
            for (p_tbl, p_pk), right_pair in root_pairs
            if right_pair == ent_pair
        )
    while scope and scope not in seen:
        seen.add(scope)
        if complete:
            cap = scope.expression.args.get("limit")
            skip = scope.expression.args.get("offset")
            if (cap and _sql_literal(cap.expression) != -1 and cap.text("expression").upper() != "ALL") or (
                skip and _sql_literal(skip.expression) != 0
            ):
                return "Return every requested group. Remove the unrequested result limit or offset."
        if latest_proved and labels_projected:
            return None
        if partition_order and entity_key:
            for source, window in _filtered_rank_windows(scope, schema):
                order = window.args.get("order")
                if (isinstance(window.this, exp.RowNumber) and order
                        and _partition_matches(scope, source, window, entity_key, schema, links)
                        and labels_projected
                        and _check_order(source, schema, partition_order, window_order=order) is None):
                    return None
        elif labels_projected or complete_grouped:
            group = scope.expression.args.get("group")
            if group:
                actual = {
                    (column_owner(scope, node, schema) if isinstance(node, exp.Column) else None)
                    or _derived_bucket_owner(scope, node, schema, derived_groups, calendar_derived=calendar_derived)
                    for node in _group_items(scope, schema)
                }
            elif scope.expression.args.get("distinct") and not scope.expression.args["distinct"].args.get("on") and all(
                isinstance(item.unalias(), exp.Column) and not item.is_star for item in scope.expression.selects
            ):
                # A DISTINCT entity key has its own grain even when a joined child has many matches.
                actual = {column_owner(scope, item.unalias(), schema) for item in scope.expression.selects}
                if entity_key and len(actual) != 1:
                    actual = set()  # Additional projections may split a key (e.g. a second alias in a self-join).
            elif not complete or not _projection_source(scope):
                actual = {column_owner(scope, exp.column(name, table=alias), schema)
                          for alias, name in _lookup_keys(scope, schema, links, cache)}
                if actual and not entity_key and actual <= groups:
                    return None  # The returned lookup key uniquely determines every other requested label.
            else:
                actual = set()
            if entity_key:
                from agent.verification.contributions import extra_columns_functionally_determined

                owner = next(iter(entity_key))[0]
                if any(key and key[0] != owner for key in actual):
                    pairs = _join_key_pairs(scope, schema)
                    mapping = {key: parent for key, parent in _linked_keys(actual, schema, owner, links).items()
                               if (key, parent) in pairs}
                    # Keep the joined parent's unique/PK column alongside its child FK key
                    # so functional-dependency checks can still validate projected parent labels.
                    parent_mapped_keys = set()
                    for (t1, c1), (t2, c2) in pairs:
                        if t2 == owner and (t2, c2) in entity_key and (t1, c1) in actual:
                            p_id = _entity_identity(schema, t1, links)
                            if p_id == {(t1, c1)} and len(entity_key) == 1:
                                mapping[(t1, c1)] = (t2, c2)
                                parent_mapped_keys.add((t1, c1))
                    actual = {mapping.get(key, key) for key in actual} | parent_mapped_keys
                # Attributes of the same entity (or tables whose full identity PK is also grouped) cannot split groups.
                if entity_key <= actual and (
                    (groups <= actual and extra_columns_functionally_determined(
                        {k for k in actual if k and k[0] != owner}, actual, owner, groups, schema, links, _linked_keys, _entity_identity
                    ))
                    or all(key and key[0] == owner for key in actual)
                ):
                    return None
                # Complete key grouped internally: identity plus every declared
                # label is in GROUP BY (hidden identity stays unprojected).
                # Extra grouping columns may be attributes of `owner` or another grouped table whose PK is present.
                def _complete_grain(grouped):
                    extra = {key for key in grouped if key and key not in groups}
                    return entity_key <= grouped and groups <= grouped and extra_columns_functionally_determined(
                        extra, grouped, owner, groups, schema, links, _linked_keys, _entity_identity
                    )

                if _complete_grain(actual):
                    return None
                # Tail shape: this scope re-groups the labels over a source
                # already grouped by the complete key.
                for _, source in scope.selected_sources.values():
                    if not isinstance(source, Scope) or not source.expression.args.get("group"):
                        continue
                    inner = {
                        (column_owner(source, node, schema) if isinstance(node, exp.Column) else None)
                        or _derived_bucket_owner(source, node, schema, derived_groups, calendar_derived=calendar_derived)
                        for node in _group_items(source, schema)
                    }
                    if None in inner:
                        continue
                    mapped_inner = _linked_keys(inner, schema, owner, links)
                    inner_actual = {mapped_inner.get(key, key) for key in inner}
                    if _complete_grain(inner_actual):
                        return None
            elif actual and len(actual) >= len(groups):
                if groups == actual:
                    return None
                from agent.verification.contributions import extra_columns_functionally_determined

                pairs = _join_key_pairs(scope, schema)
                if len(groups) == len(actual):
                    # An inner lookup or join can expose the dimension PK instead of the grouped fact FK.
                    mapped = {}
                    for table, _ in groups - actual:
                        for fk, pk in _linked_keys(actual - groups, schema, table, links).items():
                            if (fk, pk) in pairs and pk in groups:
                                mapped[fk] = pk
                    for (t1, c1), (t2, c2) in pairs:
                        if (t1, c1) in actual and (t2, c2) in groups and _entity_identity(schema, t1, links) == {(t1, c1)}:
                            mapped[(t1, c1)] = (t2, c2)
                    if {mapped.get(key, key) for key in actual} == groups:
                        return None
                mapped_actual = set(actual)
                parent_pk_to_group = {}
                for (t1, c1), (t2, c2) in pairs:
                    if (t1, c1) in actual and (t2, c2) in groups and _entity_identity(schema, t1, links) == {(t1, c1)}:
                        parent_pk_to_group[(t1, c1)] = (t2, c2)
                norm_actual = {parent_pk_to_group.get(k, k) for k in actual}
                if (len(actual) > len(groups) or parent_pk_to_group) and groups <= norm_actual:
                    for gt_tbl in {t for t, _ in actual}:
                        for fk, pk in _linked_keys(groups, schema, gt_tbl, links).items():
                            if (fk, pk) in pairs:
                                mapped_actual.add(pk)
                    owner_hint = next(iter(groups))[0]
                    if extra_columns_functionally_determined(
                        norm_actual - groups, mapped_actual, owner_hint, groups, schema, links, _linked_keys, _entity_identity,
                        require_owner_pk=True,
                    ):
                        return None
        scope = _projection_source(scope) or grouped_source_with_total(scope)
    from agent.verification.contributions import supports_ranked_expansion_shape

    if supports_ranked_expansion_shape(root, groups, complete, limit, schema, _projected_columns, relation_name):
        return None
    labels = ", ".join(f"{table}.{col}" for table, col in sorted(entity_key or groups))
    if partition_order:
        columns = ", ".join(f"{table}.{column} {'DESC' if desc else 'ASC'}" for _, table, column, _, desc in partition_order)
        return (f"Select one row per {labels} with ROW_NUMBER over that key, ordered by {columns}. "
                "Filter the row number to 1 and return only the requested fields.")
    if not root.expression.args.get("group") and (joins := root.expression.args.get("joins")):
        projected_tbls = {
            t for t, _ in _projected_columns(root, schema, derived_groups=derived_groups, calendar_derived=calendar_derived)
        }
        filter_joins = {
            tbl
            for join in joins
            if (src := (root.selected_sources.get(join.this.alias_or_name) or (None, None))[1]) is not None
            and isinstance(src, exp.Table)
            and (tbl := relation_name(src, schema))
            and tbl not in projected_tbls
        }
        if filter_joins:
            return (f"Return one row per {labels}, with the requested labels in the result. "
                    f"Filtering via flat JOIN on {', '.join(sorted(filter_joins))} without grouping can "
                    f"multiply rows; move that filter into EXISTS (...) or IN (...), or GROUP BY {labels}.")
    return f"Return one row per {labels}, with the requested labels in the result."


def _is_year_extraction(node):
    """Return True when `node` extracts a 4-digit calendar year rather than passing a raw date/timestamp."""
    node = node.unnest()
    if _date_part(node, 4) is not None:
        return True
    if isinstance(node, (exp.Year,)):
        return True
    if isinstance(node, exp.Extract) and str(node.name or "").casefold() == "year":
        return True
    if isinstance(node, exp.DateTrunc):
        unit = node.args.get("unit")
        if unit is not None and str(unit.name or unit.this or "").strip("'\"").casefold() == "year":
            return True
    if isinstance(node, exp.Anonymous) and str(node.name or "").casefold() in {"left", "year"}:
        args = list(node.expressions)
        if str(node.name).casefold() == "year" and len(args) == 1:
            return True
        if str(node.name).casefold() == "left" and len(args) == 2 and _sql_literal(args[1]) == 4:
            return True
    return False


_DATE_VALUE_RE = re.compile(r"^\d{4}[-/]\d{2}[-/]\d{2}(?:[T ]\d{2}:\d{2})?")
_YEAR_VALUE_RE = re.compile(r"^\d{4}$")
_YEAR_COL_NAME_RE = re.compile(r"(?:^|_)(?:yr|year|years|fy|fiscal_year|calendar_year)(?:$|_)", re.I)
_DATE_TYPE_RE = re.compile(r"\b(?:date|datetime|timestamp|timestamptz)\b", re.I)
_DATE_COL_NAME_RE = re.compile(r"(?:^|_)(?:on|at|date|dated|dt|day|timestamp|time|ts|created|updated|recorded|rated|ordered|posted|booked|logged|occurred)(?:$|_)", re.I)


def _column_looks_like_full_date(table, col, schema, state):
    """True when schema metadata or observed/sampled values show full dates (not 4-digit years)."""
    if _YEAR_COL_NAME_RE.search(col):
        return False
    col_meta = next(
        (c for c in (schema.get(table) or {}).get("columns", []) if str(c.get("name") or "").casefold() == col.casefold()),
        None,
    )
    ctype = str((col_meta or {}).get("type") or "")
    if _DATE_TYPE_RE.search(ctype):
        return True
    samples = []
    for obs in [*(state.get("column_observations") or []), *(state.get("profile_value_hits") or [])]:
        if isinstance(obs, dict) and str(obs.get("table") or "").casefold() == table.casefold() and str(obs.get("column") or "").casefold() == col.casefold():
            samples.extend(v for v in (obs.get("values") or obs.get("matches") or []) if isinstance(v, str))
    for s in samples:
        st = s.strip()
        if _DATE_VALUE_RE.match(st):
            return True
        if _YEAR_VALUE_RE.match(st):
            return False
    return False


def _raw_calendar_year_group_error(root, request, schema, state):
    """Reject GROUP BY on a raw date/timestamp column when the user asked to group by calendar year."""
    if not re.search(r"\b(?:calendar\s+year|(?:which|what|per|by|each)\s+(?:calendar\s+)?year)\b", request or "", re.I):
        return None
    if re.search(r"\b(?:day|date|month|week|quarter|daily|monthly|weekly|quarterly)\b", request or "", re.I):
        return None
    scope = root
    visited = set()
    while scope and id(scope) not in visited:
        visited.add(id(scope))
        group = scope.expression.args.get("group")
        if group:
            # Map projected aliases (e.g., `rated_on AS year`) so we detect raw date columns disguised as `year`.
            year_aliases = set()
            for sel in scope.expression.selects or []:
                if isinstance(sel, exp.Alias) and re.fullmatch(r"(?:calendar_)?year|yr", str(sel.alias or ""), re.I):
                    inner = sel.this.unnest()
                    if isinstance(inner, exp.Column) and not _is_year_extraction(inner):
                        year_aliases.add(str(inner.name or "").casefold())
            for key in group.expressions:
                g_expr = _clause_item(scope, key, schema, grouping=True)
                if g_expr is None or _is_year_extraction(g_expr):
                    continue
                if isinstance(g_expr, exp.Column):
                    owner = column_owner(scope, g_expr, schema)
                    if not owner:
                        continue
                    tbl, col = owner
                    if _YEAR_COL_NAME_RE.search(col):
                        continue
                    is_aliased_year = col.casefold() in year_aliases
                    is_full_date = _column_looks_like_full_date(tbl, col, schema, state)
                    looks_date_named = is_aliased_year and bool(_DATE_COL_NAME_RE.search(col))
                    if is_full_date or looks_date_named:
                        return (
                            f"Group by the 4-digit calendar year extracted from {tbl}.{col} "
                            f"(for example SUBSTR({col}, 1, 4), STRFTIME('%Y', {col}), or EXTRACT(YEAR FROM {col})), "
                            f"not the raw date/timestamp column `{col}`."
                        )
        scope = _projection_source(scope)
    return None


def _requested_month(request, schema):
    match = re.search(r"\b(?:calendar|yyyy-mm) month\s+(?:of|from)\s+[`\"]?(\w+)", request, re.I)
    if not match:
        return None
    owners = [(table, col) for table in schema for col in _direct_columns(schema, table)
              if col.casefold() == match[1].casefold()]
    return owners[0] if len(owners) == 1 else None


def is_month_formula(formula, owner):
    """Recognize only the requested column's year-month expression, without executing it."""
    try:
        source = _date_part(parse_one(formula, read='sqlite'), 7)
    except SqlglotError:
        return False
    table, column = owner
    return (isinstance(source, exp.Column) and not source.db and not source.catalog
            and source.name.casefold() == column.casefold() and source.table.casefold() in {'', table.casefold()})


def _projects_grouped_month(root, owner, schema, other_groups, seen=frozenset()):
    if root in seen:
        return False

    def matches(scope, node):
        source = _date_part(node, 7)
        return isinstance(source, exp.Column) and column_owner(scope, source, schema) == owner

    def projected(scope, node, seen):
        node = node.unnest()
        if matches(scope, node):
            group = scope.expression.args.get("group")
            if not group or any(group.args.get(k) for k in ("grouping_sets", "cube", "rollup", "totals")):
                return False
            keys = [_clause_item(scope, key, schema, grouping=True) for key in group.expressions]
            return (any(matches(scope, key) for key in keys)
                    and {column_owner(scope, key, schema) if isinstance(key, exp.Column) else None
                         for key in keys if not matches(scope, key)} == other_groups)
        return any(projected(src, item, visited) for src, item, visited in _derived_expressions(scope, node, seen))

    for item in root.expression.selects:
        node = item.unalias()
        if projected(root, node, {root}):
            return True
        if node.is_star and any(isinstance(src, Scope) and _projects_grouped_month(src, owner, schema, other_groups, seen | {root})
                                for src in (_column_sources(root, node) if isinstance(node, exp.Column)
                                            else [source for _, source in root.selected_sources.values()])):
            return True
    return False


def _breaks_score_ties(inner, outer, schema):
    """Find a lexicographic better-row test between two references to the same cohort."""
    def matched_column(left, right):
        left, right = left.unnest(), right.unnest()
        if isinstance(left, exp.Neg) and isinstance(right, exp.Neg):
            left, right = left.this.unnest(), right.this.unnest()
        for candidate, current in ((left, right), (right, left)):
            a, b = _local_column(inner, candidate, schema), _local_column(outer, current, schema)
            if a and b and a[0] != b[0] and a[1] == b[1]:
                source = inner.selected_sources[a[0]][1]
                if isinstance(source, Scope) and source is outer.selected_sources[b[0]][1]:
                    return a[1]
        return None

    for term in _where_terms(inner):
        if isinstance(term, (exp.GT, exp.GTE, exp.LT, exp.LTE)):
            left, right = term.this.unnest(), term.expression.unnest()
            if (isinstance(left, exp.Tuple) and isinstance(right, exp.Tuple)
                    and len(left.expressions) == len(right.expressions) > 1):
                keys = [matched_column(a, b) for a, b in zip(left.expressions, right.expressions)]
                if all(keys) and len(set(keys)) > 1:
                    return True
        elif isinstance(term, exp.Or):
            arms = [list(_conjuncts(arm)) for arm in term.flatten()]
            better = {matched_column(arm[0].this, arm[0].expression) for arm in arms
                      if len(arm) == 1 and isinstance(arm[0], (exp.GT, exp.LT))} - {None}
            for arm in arms:
                same = {matched_column(t.this, t.expression) for t in arm if isinstance(t, exp.EQ)} - {None}
                ordered = {matched_column(t.this, t.expression) for t in arm if isinstance(t, (exp.GT, exp.LT))} - {None}
                if same & better and ordered - better:
                    return True
    return False


def _cuts_ties(scope, schema, by_expression):
    seen = set()
    while scope is not None and scope not in seen:
        seen.add(scope)
        for _, window in _filtered_rank_windows(scope, schema, first_only=False):
            if isinstance(window.this, exp.RowNumber):
                return True
            order = window.args.get('order')
            if isinstance(window.this, (exp.Rank, exp.DenseRank)) and order and len(order.expressions) > 1:
                redundant = {order.expressions[0].this.unnest(), *(window.args.get('partition_by') or [])}
                if any(key.this.unnest() not in redundant and not isinstance(key.this.unnest(), exp.Literal)
                       for key in order.expressions[1:]):
                    return True
        for term in _where_terms(scope):
            if (isinstance(term, exp.Not) and isinstance(exists := term.this.unnest(), exp.Exists)
                    and (inner := by_expression.get(id(exists.this))) and _breaks_score_ties(inner, scope, schema)):
                return True
        clause = scope.expression.args.get("limit")
        offset = scope.expression.args.get("offset")
        if offset and _sql_literal(offset.expression) != 0:
            return True
        if clause and _sql_literal(clause.args.get("expression")) != -1 and clause.text("expression").upper() != "ALL":
            options = clause.args.get("limit_options")
            order = scope.expression.args.get("order")
            if not (options and options.args.get("with_ties") and order and len(order.expressions) == 1):
                return True
        scope = _projection_source(scope)
    return False


def _fk_order_equivalent(schema, table, column, other_table, other_column):
    """A child FK column and the parent column it references carry equal values
    on every joined row, so sorting by either yields the identical order."""
    wanted = {(table.casefold(), column.casefold()), (other_table.casefold(), other_column.casefold())}
    if len(wanted) < 2:
        return True
    for child, meta in schema.items():
        for fk in meta.get("foreign_keys") or []:
            pair = {(str(child).casefold(), str(fk.get("from") or "").casefold()),
                    (str(fk.get("table") or "").casefold(), str(fk.get("to") or "").casefold())}
            if pair == wanted:
                return True
    return False


def _check_order(scope, schema, ordering, *, window_order=None, derived_groups=frozenset(), calendar_derived=frozenset()):
    order = window_order if window_order is not None else scope.expression.args.get("order")
    actual = order.expressions if order else []
    for index, (function, table, column, distinct, descending) in enumerate(ordering):
        item = actual[index] if index < len(actual) else None
        if item is not None and (descending is None or bool(item.args.get("desc")) == descending):
            keys = _sort_bindings(
                scope, _clause_item(scope, item.this, schema), schema,
                derived_groups=derived_groups, calendar_derived=calendar_derived,
            )
            if any(key[0] == function and (distinct is None or key[3] == distinct)
                   and _fk_order_equivalent(schema, table, column, key[1], key[2]) for key in keys):
                continue
        key = f"{table}.{column}"
        label = f"{function}({key})" if function else key
        direction = "" if descending is None else (" DESC" if descending else " ASC")
        return f"Use {label}{direction} as result sort key {index + 1}."
    return None


def _check_prior_result_order(root, schema, state, ranking):
    prior = state.get("prior_run") or {}
    statements = prior.get("validated_sql") or []
    previous = _projection_source(root)
    if (prior.get("database") != state.get("target_db") or prior.get("result_truncated") is not False
            or len(statements) != 1 or previous is None):
        return "Rank the complete previous result from the selected database."
    try:
        reference = parse_one(statements[0], read="sqlite")
    except SqlglotError:
        return "Rank the complete previous result from the selected database."
    if previous.expression != reference:
        return "Keep the previous result's SQL as the source of the ranking."
    order = root.expression.args.get("order")
    actual = order.expressions if order else []
    for index, (column, direction) in enumerate(ranking):
        item = actual[index] if index < len(actual) else None
        if item is not None and bool(item.args.get("desc")) == (direction == "DESC"):
            key = _clause_item(root, item.this, schema)
            if (isinstance(key, exp.Column) and key.name.casefold() == column.casefold()
                    and _column_sources(root, key) == [previous]):
                continue
        return f"Use previous result column {column} {direction} as result sort key {index + 1}."
    return None


def _refinement_shape(scope, schema, extra_tables=()):
    """Remove only the additional lookup sources and row filters; keep the full SELECT semantics."""
    select = scope.expression.copy()
    if not isinstance(select, exp.Select):
        return None, set()
    # Resolve ordinals and output aliases before discarding cosmetic output headings.
    if order := select.args.get('order'):
        for item in order.expressions:
            item.set('this', _clause_item(scope, item.this, schema).copy())
    if group := select.args.get('group'):
        group.set('expressions', [_clause_item(scope, item, schema, grouping=True).copy() for item in group.expressions])
    select.set('expressions', [item.unalias() for item in select.selects])
    aliases = {alias: relation_name(src, schema) for alias, (_, src) in scope.selected_sources.items() if isinstance(src, exp.Table)}
    unique = {alias: name for alias, name in aliases.items() if name and list(aliases.values()).count(name) == 1}
    for node in list(walk_in_scope(select)):
        if isinstance(node, exp.Column) and (local := _local_column(scope, node, schema)) and local[0] in unique:
            node.replace(exp.column(local[1], table=unique[local[0]]))
        elif isinstance(node, exp.Table) and node.alias_or_name in unique:
            node.set('alias', None)
    select.set('joins', [join for join in select.args.get('joins') or [] if not (
        isinstance(join.this, exp.Table) and relation_name(join.this, schema) in extra_tables)] or None)
    where = select.args.get('where')
    select.set('where', None)
    return select, set(_conjuncts(where.this if where else None))


def _check_filter_refinement(root, previous, schema, step, period):
    message = 'Keep the previous SELECT columns, grouping, measures, filters and result order. Add only the requested row filter.'
    prior_tables = result_tables(previous, schema)
    new_tables = result_tables(root, schema) - prior_tables
    if new_tables:
        # A filter on a parent may use a lookup. Its complete declared relationship must be used;
        # joining another child can repeat a fact and silently change the previous aggregate.
        if any(isinstance(item.unalias(), exp.Star) for item in root.expression.selects):
            return message
        connected = set(prior_tables)
        pairs = _join_key_pairs(root, schema)
        for join in root.expression.args.get('joins') or []:
            parent = relation_name(join.this, schema) if isinstance(join.this, exp.Table) else None
            if parent not in new_tables:
                continue
            paths = [path for child in connected for path in (declared_metric_paths(schema, child, parent) or [])
                     if all(link['fact_table'] == child for link in path)]
            if (join.side or join.kind not in {'', 'INNER'} or len(paths) != 1 or not all(
                ((link['fact_table'], link['fact_column']), (parent, link['entity_column'])) in pairs for link in paths[0]
            )):
                return 'Apply the extra filter through a verified lookup on its complete key without multiplying prior rows.'
            connected.add(parent)
        if not new_tables <= connected:
            return message
    prior_shape, prior_terms = _refinement_shape(previous, schema)
    shape, terms = _refinement_shape(root, schema, new_tables)
    if shape is None or shape != prior_shape or not prior_terms <= terms or not (terms - prior_terms or step.get('predicates') and terms):
        return message
    if period:
        table, column, start, end = period
        ref = exp.column(column, table=table)
        bounds = {exp.GTE(this=ref.copy(), expression=exp.Literal.string(start)),
                  exp.LT(this=ref, expression=exp.Literal.string(end))}
        if terms != prior_terms | bounds:
            return f'Add only the requested period on {table}.{column}: >= {start!r} and < {end!r}.'
    return None


def _declared_complete_key(step, schema, entity, links, groups, texts):
    """Complete result grain declared by the plan (tied/rank winners per entity).

    Returns the declared groups completed with the entity identity when the
    step declares a rank grain: tie_policy=all_ties, a read requirement whose
    quote/rule ranks by partition (DENSE_RANK/RANK/PARTITION BY/ties) and names
    the entity identity column, or tied wording in the request texts. The
    identity comes from _entity_identity, whose verified_key link fallback is
    the group_keys equivalent for schemas without a declared primary key.
    Returns an empty set when nothing is declared (plain regional aggregates
    keep their declared grain untouched).
    """
    if not entity or entity not in schema:
        return set()
    identity = _entity_identity(schema, entity, links)
    if not identity:
        return set()
    all_ties = str(step.get("tie_policy") or "").casefold() == "all_ties"
    req_owners = set()
    req_ranked = False
    for requirement in step.get("read_requirements") or []:
        if not isinstance(requirement, dict):
            continue
        text = f"{requirement.get('quote') or ''} {requirement.get('rule') or ''}"
        if re.search(r"\bdense_rank\b|\brank\s*\(|\bpartition\s+by\b|\btied\b|\bties\b", text, re.I):
            req_ranked = True
        for column in requirement.get("columns") or []:
            if not isinstance(column, dict) or not column.get("table") or not column.get("column"):
                continue
            table = next((name for name in schema if name.casefold() == str(column["table"]).casefold()), None)
            if table is None:
                continue
            name = next((n for n in _direct_columns(schema, table)
                         if n.casefold() == str(column["column"]).casefold()), None)
            if name:
                req_owners.add((table, name))
    tied = any(TIED_RESULTS.search(text) for text in texts if text)
    if not (all_ties or req_ranked or tied):
        return set()
    if not (all_ties or identity <= req_owners):
        return set()
    return set(groups) | identity


def _wrong_grain_having_error(root, schema, entity, links, complete):
    """Reject HAVING drafts grouped coarser than the declared complete key.

    Only GROUP BY scopes that carry a HAVING threshold on the result path
    (the _projection_source chain, as in _check_groups) are inspected, so
    scalar aggregates, ungrouped membership EXISTS shapes, and window-rank
    drafts are unaffected. Group owners are translated through
    _linked_keys, so a fact foreign key stands for the entity key it joins
    to (proven-equivalent grain); same-entity labels covered by the entity
    identity need not be repeated in GROUP BY.
    """
    if not complete:
        return None
    wanted = {(t.casefold(), c.casefold()) for t, c in complete}
    identity = {(t.casefold(), c.casefold()) for t, c in _entity_identity(schema, entity, links)} if entity else set()
    scope, seen = root, set()
    while scope and scope not in seen:
        seen.add(scope)
        group = scope.expression.args.get("group")
        having = scope.expression.args.get("having")
        if group and having and not any(
            group.args.get(k) for k in ("grouping_sets", "cube", "rollup", "totals")
        ):
            owners = set()
            for item in _group_items(scope, schema):
                if not isinstance(item, exp.Column) or not (owner := column_owner(scope, item, schema)):
                    owners = None
                    break
                owners.add(owner)
            if owners is not None:
                mapped = _linked_keys(owners, schema, entity, links)
                have = {(t.casefold(), c.casefold()) for t, c in (mapped.get(o, o) for o in owners)}
                missing = wanted - have
                same_entity_covered = (
                    identity and identity <= have
                    and all(table == entity.casefold() for table, _ in missing)
                )
                if missing and not same_entity_covered:
                    labels = ", ".join(f"{t}.{c}" for t, c in sorted(complete))
                    missing_labels = ", ".join(
                        f"{t}.{c}" for t, c in sorted(complete)
                        if (t.casefold(), c.casefold()) in missing
                    )
                    return (f"Group by the complete key ({labels}) before applying the HAVING threshold: "
                            f"the draft grouping is missing {missing_labels}, so the threshold compares "
                            "aggregates across distinct entities (for example a regional total) instead of "
                            "the requested per-entity sums. Add the missing key to GROUP BY (the entity key "
                            "may stay internal to GROUP BY when it is not projected).")
        scope = _projection_source(scope)
    return None


def _check_result_shape(root, schema, groups, ordering, limit, offset, complete_groups, links, entity_key,
                        partition_order, latest_proved, derived_groups=frozenset(), calendar_derived=frozenset()):
    if groups and (error := _check_groups(root, groups, schema, complete_groups, links, entity_key, partition_order, latest_proved, derived_groups=derived_groups, calendar_derived=calendar_derived, limit=limit)):
        return error
    if ordering and (error := _check_order(root, schema, ordering, derived_groups=derived_groups, calendar_derived=calendar_derived)):
        return error
    if limit is None:
        skip = root.expression.args.get("offset")
        if offset is not None and (_sql_literal(skip.expression) if skip else 0) != offset:
            return f"The requested result must skip {offset} rows."
        return None
    scope, seen, found = root, set(), False
    while scope and scope not in seen:
        seen.add(scope)
        clause = scope.expression.args.get("limit")
        skipped = scope.expression.args.get("offset")
        count = clause and (clause.args.get("expression") or clause.args.get("count"))
        options = clause and clause.args.get("limit_options")
        if clause or skipped:
            expected_offset = 0 if found else offset
            actual_offset = _sql_literal(skipped.expression) if skipped else 0
            if expected_offset is not None and actual_offset != expected_offset:
                return f"The requested result must skip {expected_offset} rows."
        if clause:
            amount = int(count.this) if isinstance(count, exp.Literal) and count.is_int else None
            if (amount is None or (amount < limit if found else amount != limit)) or (
                options and (options.args.get("percent") or options.args.get("with_ties"))
            ):
                return f"Limit the final result to the requested {limit} rows."
            # Ordering outside a CTE cannot restore winners discarded by an inner limit.
            if scope is not root and ordering and (error := _check_order(scope, schema, ordering, derived_groups=derived_groups, calendar_derived=calendar_derived)):
                return error
            found = True
        if skipped or any(scope.expression.args.get(k) for k in ("where", "having", "qualify", "distinct")):
            break
        scope = _projection_source(scope)
    if not found:
        from agent.verification.contributions import supports_ranked_expansion_shape

        if supports_ranked_expansion_shape(root, groups, complete_groups, limit, schema, _projected_columns, relation_name):
            return None
        return f"Limit the final result to the requested {limit} rows."
    return None


def is_origin_country(column):
    return column.casefold().replace("_", "") in {"productioncountry", "countryofproduction", "countryoforigin", "origincountry"}


def _observed_aliases(requested, table, column, state):
    # Observing a proposed literal proves it exists, but does not prove an arbitrary synonym.
    canonical = re.sub(r"[\W_]+", "", requested)
    if not canonical:
        return set()
    spellings = {canonical}
    if is_origin_country(column):
        spellings.update(re.sub(r"[\W_]+", "", v.casefold()) for v in COUNTRY_NAMES.get(requested.title(), ()))
    aliases = set()
    for observation in state.get("column_observations") or []:
        if (observation.get("status"), observation.get("table"), observation.get("column")) != ("observed", table, column):
            continue
        for observed in observation.get("values") or []:
            if isinstance(observed, str) and re.sub(r"[\W_]+", "", observed.casefold()) in spellings:
                aliases.add(observed.casefold())
    return aliases


def _conjuncts(node):
    if isinstance(node, exp.Paren):
        yield from _conjuncts(node.this)
    elif isinstance(node, exp.And):
        yield from _conjuncts(node.this)
        yield from _conjuncts(node.expression)
    elif node is not None:
        yield node


def _invented_id_filter(conditions, schema, texts, prior_conditions):
    numbers = {Decimal(match) for text in texts if text for match in re.findall(
        rf"(?<!\w){NUMBER}(?!\w|\.\d)", text,
    )}
    for table, column, operator, value in sorted(conditions - prior_conditions, key=str):
        if operator not in COMPARISONS.values() or not isinstance(value, Decimal) or value in numbers:
            continue
        meta = schema[table]
        if (column.casefold() == "id" or re.search(r"(?:_id|_key|Id|Key)$", column)
                or any(col["name"] == column and col.get("pk") for col in meta.get("columns", []))
                or any(fk["from"] == column for fk in meta.get("foreign_keys", []))):
            return (f"Remove the unrequested identifier filter on {table}.{column} ({operator} {value}). "
                    "Use the requested data conditions without guessing row IDs.")
    return None


def _related_winner(scopes, schema, step, entity, request, requested_limit):
    """Prove selection of an entity using the confirmed extremum of its related facts."""
    links = [link for link in step.get("metric_relationships") or [] if link["entity_table"] == entity]
    if not links or requested_limit not in (None, 1) or re.search(r"\b(?:per|each|every)\b", request, re.I):
        return None, None
    high = re.search(r"\b(?:highest|largest|greatest|maximum)\b", request, re.I)
    low = re.search(r"\b(?:lowest|smallest|minimum)\b", request, re.I)
    if bool(high) == bool(low) or not re.search(r"\b(?:which|who|what|list|find|show|name|give|return)\b", request, re.I):
        return None, None
    function = "MAX" if high else "MIN"
    facts = {link["fact_table"] for link in links}
    measures = {(a["function"], a["table"], a["column"]) for a in step.get("aggregates") or [] if a["table"] in facts}
    if len(measures) != 1:
        return None, None
    metric = next(iter(measures))
    if metric[0] != function:
        return None, None
    _, table, column = metric
    all_ties = bool(re.search(r"\b(?:ties|tied|joint(?:ly)?)\b", request, re.I)) or (requested_limit is None and str(step.get("tie_policy") or "").casefold() == "all_ties")
    root = scopes[-1]
    linked_ids = {(l["entity_table"], l["entity_column"]) for l in links if l["fact_table"] == table}
    linked_ids.update((l["fact_table"], l["fact_column"]) for l in links if l["fact_table"] == table)
    by_expression = {id(s.expression): s for s in scopes}

    def binding(scope, node):
        keys = {item[:3] for item in _sort_bindings(scope, node, schema)}
        return "score" if metric in keys else "value" if (None, table, column) in keys else None

    def groups_by_entity(scope):
        group = scope.expression.args.get("group")
        if group is None:
            return False
        keys = [_clause_item(scope, item, schema, grouping=True) for item in group.expressions]
        owners = {column_owner(scope, item, schema) if isinstance(item, exp.Column) else None for item in keys}
        return bool(owners & linked_ids) and all(owner and (owner[0] == entity or owner in linked_ids) for owner in owners)

    def has_entity_scores(scope):
        return groups_by_entity(scope) or any(
            isinstance(src, Scope) and groups_by_entity(src) for _, src in scope.selected_sources.values()
        )

    def winning_order(scope, order):
        if not order or not order.expressions:
            return False
        first = order.expressions[0]
        if bool(first.args.get("desc")) != bool(high):
            return False
        operand = _clause_item(scope, first.this, schema)
        kind = binding(scope, operand)
        # A raw score orders individual facts. A grouped score must reach the per-entity grain.
        return (kind == "value" and not scope.expression.args.get("group")) or (kind == "score" and has_entity_scores(scope))

    cap = root.expression.args.get("limit")
    count = cap and (cap.args.get("count") or cap.args.get("expression"))
    options = cap and cap.args.get("limit_options")
    ties_preserved = bool(options and options.args.get("with_ties"))
    order = root.expression.args.get("order")
    skip = root.expression.args.get("offset")
    uncropped = not skip or _sql_literal(skip.expression) == 0
    if (uncropped and _sql_literal(count) == 1 and winning_order(root, order)
            and (not all_ties or (ties_preserved and len(order.expressions) == 1))):
        return ("limited", metric), None
    if not uncropped or (all_ties and cap and not ties_preserved):
        return None, f"Select the winning {function}({table}.{column}) without skipping winning entities or cutting off requested ties."

    for field in ("where", "having", "qualify"):
        clause = root.expression.args.get(field)
        for term in _conjuncts(clause.this if clause else None):
            if not isinstance(term, exp.EQ):
                continue
            for candidate, other in ((term.this, term.expression), (term.expression, term.this)):
                # An uncorrelated scalar extremum of the same field constrains the returned rows.
                if isinstance(other, exp.Subquery) and (inner := by_expression.get(id(other.this))):
                    select = inner.expression
                    if len(select.selects) != 1 or any(select.args.get(k) for k in (
                        "where", "group", "having", "qualify", "limit", "offset", "joins",
                    )):
                        continue
                    aggregate = select.selects[0].unalias()
                    if not isinstance(aggregate, (exp.Max, exp.Min)) or aggregate.key.upper() != function:
                        continue
                    if (not isinstance(aggregate.this, exp.Column) or table not in result_tables(inner, schema)
                            or (aggregate.this.table and aggregate.this.table.casefold() not in {
                                name.casefold() for name in inner.selected_sources
                            }) or not binding(inner, aggregate.this)):
                        continue
                    if any(isinstance(src, Scope) and (not groups_by_entity(src) or any(
                        src.expression.args.get(k) for k in ("where", "having", "limit", "offset", "qualify")
                    )) for _, src in inner.selected_sources.values()):
                        continue
                    kind = binding(root, _clause_item(root, candidate, schema, grouping=True))
                    if kind == "value" and (root.expression.args.get("distinct") or groups_by_entity(root)):
                        return ("equality", metric), None
                    if kind == "score" and has_entity_scores(root):
                        return ("equality", metric), None
                if _sql_literal(other) != 1 or not isinstance(candidate, exp.Column):
                    continue
                window_sources = [(src, proj) for src in _column_sources(root, candidate) if isinstance(src, Scope)
                                  for proj in _projected(src, candidate.name)]
                if field == "qualify":
                    window_sources.append((root, _clause_item(root, candidate, schema)))
                for win_scope, window in window_sources:
                    if not isinstance(window, exp.Window) or window.args.get("partition_by"):
                        continue
                    ranking = window.args.get("order")
                    if not isinstance(window.this, (exp.Rank, exp.DenseRank, exp.RowNumber)) or not winning_order(win_scope, ranking):
                        continue
                    if all_ties and (isinstance(window.this, exp.RowNumber) or len(ranking.expressions) != 1):
                        continue
                    if has_entity_scores(win_scope) or root.expression.args.get("distinct") or isinstance(window.this, exp.RowNumber):
                        return ("rank", metric), None
    return None, (f"Select the winning entity using {function}({table}.{column}). Compare the linked measurement "
                  f"to its global {function} and return distinct entities, or rank per-entity scores in the requested direction.")


_FOUR_DIGIT_TOKEN = re.compile(r'(?<![0-9])[0-9]{4}(?![0-9])')
_ISO_DATE_LIKE = re.compile(r'(?P<year>[0-9]{4})-(?:(?P<month>0[1-9]|1[0-2])-?)?%')
_TEXT_MATCH = re.compile(
    r'''\b(?P<prefix>start(?:s|ing)? with|begin(?:s|ning)? with)|'''
    r'''\b(?P<suffix>end(?:s|ing)? (?:with|in))|\b(?P<contains>contain(?:s|ing)?)''', re.I,
)
_MATCH_VALUE = re.compile(r'''\s+(?:"([^"\r\n]+)"|'([^'\r\n]+)'|`([^`\r\n]+)`|([\w(-][\w()/\-]*))''')


def _stated_like_pattern(pattern, text):
    if re.search(rf'''["'`]{re.escape(pattern)}["'`]''', text) or (
        set(pattern) & {'%', '_'} and re.search(rf'(?<![\w%]){re.escape(pattern)}(?![\w%])', text)
    ):
        return True
    for match in _TEXT_MATCH.finditer(text):
        if value := _MATCH_VALUE.match(text, match.end()):
            literal = next(part for part in value.groups() if part is not None)
            if set(literal) & {'%', '_'}:
                continue  # Treat wildcard syntax as explicit only when the user supplies the entire pattern.
            prefix = '' if match['prefix'] else '%'
            suffix = '' if match['suffix'] else '%'
            if pattern == f'{prefix}{literal}{suffix}':
                return True
    return False


def _schema_date_pattern(pattern, owner, schema, text, stated_years):
    match = _ISO_DATE_LIKE.fullmatch(pattern)
    if not match or match['year'] not in stated_years:
        return False
    table, column = owner
    field = next(col for col in schema[table]['columns'] if col['name'] == column)
    declared_date = (field.get('type') or '').upper() in {'DATE', 'DATETIME', 'TIMESTAMP'}
    stated_prefix = column.casefold() in {name.casefold() for name in _DATE_PREFIX.findall(text)}
    if not match['month']:
        return declared_date or stated_prefix
    month = f"{match['year']}-{match['month']}"
    if (declared_date or stated_prefix) and _cohort_month(text) == month:
        return True
    interval = requested_date_interval(text, schema)
    return bool(interval and interval[:2] == owner and interval[2:] == _month_bounds(month))


def _year_pattern_error(root, schema, text, documented, prior_conditions):
    """Check literal year-bearing LIKEs even when they are not mandatory conjuncts."""
    stated_years = set(_FOUR_DIGIT_TOKEN.findall(text))
    for scope in _used_query_scopes(root, set()):
        for node in walk_in_scope(scope.expression):
            if not isinstance(node, (exp.Like, exp.ILike)):
                continue
            literal = _sql_operand(node.expression)
            if not isinstance(literal, exp.Literal) or not literal.is_string or not _FOUR_DIGIT_TOKEN.search(literal.this):
                continue
            pattern = literal.this
            if _stated_like_pattern(pattern, text):
                continue
            column = node.this.unnest()
            owner = column_owner(scope, column, schema) if isinstance(column, exp.Column) else None
            if owner:
                term = node
                while isinstance(term.parent, exp.Paren):
                    term = term.parent
                unchanged = (type(node) is exp.Like and not node.args.get('negate') and literal is node.expression.unnest()
                             and not isinstance(term.parent, (exp.Not, exp.Escape)))
                table, field = owner
                if unchanged and (documented.get((table.casefold(), field.casefold())) == pattern
                                  or (*owner, 'like', pattern) in prior_conditions):
                    continue
                if unchanged and _schema_date_pattern(pattern, owner, schema, text, stated_years):
                    continue
            where = f" on {'.'.join(owner)}" if owner else ''
            return f'The request and database glossary do not establish this year encoding{where}.'
    return None


def _explicit_output_contract_error(root, schema, request):
    """Detection-only: explicit 'return just/only <list>' or 'Columns: <list>' vs root projection.

    Fires only on that explicit exhaustive list from the user request (never
    planner groups/aggregates, never step output_columns). Direct columns
    resolve via column_owner(); expressions use their heading/alias. Ordered
    sequence, multiplicity preserved. Star projections decline (None) --
    unresolved shape, existing checks own it. No rewriting: the caller returns
    the string and the bounded retry_sql path regenerates.
    """
    effective_root = root
    selects = effective_root.expression.selects
    seen_star_scopes = {effective_root}
    while (
        len(selects) == 1
        and selects[0].unalias().is_star
        and len(effective_root.selected_sources) == 1
    ):
        _, inner_src = next(iter(effective_root.selected_sources.values()))
        if (
            not isinstance(inner_src, Scope)
            or inner_src in seen_star_scopes
            or inner_src.set_operation_scopes
            or not inner_src.expression
            or not inner_src.expression.selects
        ):
            break
        seen_star_scopes.add(inner_src)
        effective_root = inner_src
        selects = effective_root.expression.selects
    if any(item.unalias().is_star for item in selects):
        return None
    columns = requested_result_columns(request)
    if not columns or not re.search(r"\breturn (?:just|only)\b", request, re.I):
        col_list = re.search(r"\bcolumns\s*:\s*([^.!?\n;]+)", request, re.I)
        if col_list:
            labels = [x.strip() for x in re.split(r",\s*(?:and\s+)?", col_list[1]) if x.strip()]
            if 2 <= len(labels) <= 8 and all(len(lbl.split()) <= 5 for lbl in labels) and len(selects) != len(labels):
                return (
                    f"Return exactly the {len(labels)} requested columns ({col_list[1].strip()}), in that order. "
                    f"Detected {len(selects)} projected columns; keep extra grouping or ID columns internal."
                )
        return None
    # A requested physical field cannot be supplied by renaming another
    # direct field. Preserve new output names and explicit renaming requests.
    names = {c.casefold() for t in result_tables(effective_root, schema) for c in _direct_columns(schema, t)}
    actual = []
    for index, item in enumerate(effective_root.expression.selects):
        node = item.unalias()
        if node.is_star:
            return None
        if isinstance(node, exp.Column):
            owner = column_owner(effective_root, node, schema)
            alias = item.alias_or_name if isinstance(item, exp.Alias) else ""
            expected = columns[index] if index < len(columns) else None
            if (owner and expected in names and owner[1].casefold() != expected
                    and item.output_name.casefold() == expected
                    and not re.search(rf'\b(?:rename\s+{re.escape(owner[1])}\s+to|'
                                      rf'{re.escape(owner[1])}\s+(?:as|named|called))\s+{re.escape(expected)}\b',
                                      request, re.I)):
                actual.append(owner[1].casefold())
            elif alias and expected is not None and alias.casefold() == expected:
                actual.append(alias.casefold())
            elif owner:
                actual.append(owner[1].casefold())
            else:
                actual.append(item.output_name.casefold())
        else:
            actual.append(item.output_name.casefold())
    if actual != columns:
        return (f"Return just {', '.join(columns)}, in that order, using the stated names for computed columns. "
                f"Detected projected columns: {', '.join(actual) or '(none)'}; adjust the SELECT list to match "
                "exactly -- do not add, remove, or reorder columns.")
    return None


class FilterMismatch(str):
    """Keep the failed binding available to the repair node without parsing prose."""

    def __new__(cls, message, table, column, required, tried):
        result = super().__new__(cls, message)
        result.binding = dict(table=table, column=column, required=required, tried=tried)
        return result


def check_read_requirements(scopes, schema, state, step, entity, entity_names, *, percentage_cohort=None):
    prior = state.get('prior_run') or {}
    if not scopes or (step.get("fast_count") and not prior.get('filter_refinement')):
        return None
    root = scopes[-1]
    if state.get("required_outputs") and state.get("step_index", 0) == len(state.get("plan") or []) - 1:
        from agent.verification.aggregate_grain import missing_outputs

        missing = missing_outputs(root, state["required_outputs"], _derived_expressions)
        if missing:
            return f"Return each requested metric in its own output column. Missing: {', '.join(missing)}."
    if prior.get('filter_refinement'):
        # A filter-only plan can misdescribe an inherited calculation as a plain aggregate.
        # Its shape is proved against the executed SELECT below; its predicates still apply.
        inherited_shape = {'aggregates', 'alternative_definition_aggregates', 'group_by', 'having', 'order_by',
                           'limit', 'offset', 'include_unmatched', 'amount_product', 'rank_amount_product', 'count_label'}
        step = {key: value for key, value in step.items() if key not in inherited_shape}
    if error := _second_distinct_fanout_error(scopes, schema, step):
        return error
    rank_spend = step.get("rank_amount_product")
    if label := step.get('count_label'):
        items = root.expression.selects
        if (len(items) != 2 or not isinstance(field := items[0].unalias(), exp.Column)
                or column_owner(root, field, schema) != tuple(label)):
            return f"Return only {'.'.join(label)} followed by the count. Keep other grouping keys internal."
    if columns := step.get("amount_product"):
        if not _returns_amount_product(root, schema, columns):
            quantity, price = (".".join(pair) for pair in columns)
            return f"Return SUM({quantity} * {price}) for revenue. A quantity or unit price alone is not revenue."
        if rank_spend:
            if error := _product_rank_projection_error(root, scopes, schema, state, step, columns):
                return error
        if rank_spend or step.get("product_display_order"):
            order = root.expression.args.get("order")
            first = order.expressions[0] if order and order.expressions else None
            sort_value = _clause_item(root, first.this, schema) if first is not None else None
            if (sort_value is None or not first.args.get("desc")
                    or not _matches_amount_product(root, sort_value, schema, columns, {root})):
                return ("Order all groups by the computed product sum descending." if not rank_spend
                        else "Rank the customers by the computed total spend in descending order.")
        if step.get("product_display_order"):
            if root.expression.args.get("limit") or root.expression.args.get("offset"):
                return "Return every requested group without a limit or offset."
            if step.get("include_unmatched") and any(
                join.side != "LEFT" for join in root.expression.args.get("joins") or []
            ):
                return "Preserve unmatched groups through every lookup using LEFT JOIN."
            if step.get("include_unmatched") and not any(
                isinstance(value := item.unalias().unnest(), exp.Coalesce)
                and _matches_amount_product(root, value, schema, columns, {root})
                for item in root.expression.selects
            ):
                return "Use COALESCE around the product sum to show zero for unmatched groups."
    by_expression = {id(scope.expression): scope for scope in scopes}
    conditions = _required_conditions(root, schema, by_expression)
    predicates = {(p['table'], p['column'], p['operator'], p['value'] if p['operator'] == 'like' else _value(p['value']))
                  for p in step.get('predicates') or []}
    metrics = {(a["function"], a["table"], a["column"], a.get("distinct")) for a in step.get("aggregates") or []}
    groups = {(key["table"], key["column"]) for key in step.get("group_by") or []}
    ordering = [(key.get("function"), key["table"], key["column"], key.get("distinct"), key["direction"] == "DESC")
                for key in step.get("order_by") or []]
    limit = 1 if rank_spend else step.get("limit")
    offset = step.get("offset")
    request = state.get("user_request") or ""
    if (len(ordering) >= 2 and isinstance(spec_dict := state.get("spec"), dict)
            and len(spec_dict.get("order_by") or []) == 1
            and not prior.get("prior_result_order") and not step.get("prior_result_order")
            and not re.search(r"\b(?:then|tie[- ]?break|alphabetical|ascending\s+\w+)\b", request, re.I)):
        ordering = ordering[:1]
    if f_orders := (step.get("formula_order_by") or []):
        sql_order = root.expression.args.get("order")
        sql_items = sql_order.expressions if sql_order else []
        for idx, fo in enumerate(f_orders):
            item = sql_items[idx] if idx < len(sql_items) else None
            want_desc = str(fo.get("direction") or "DESC").upper() == "DESC"
            alias_cf = str(fo.get("alias") or "").strip().casefold()
            bad_col = bool(
                item is not None
                and isinstance(expr := item.this.unnest(), exp.Column)
                and expr.name.casefold() != alias_cf
            )
            if item is None or bool(item.args.get("desc")) != want_desc or bad_col:
                dir_str = "DESC" if want_desc else "ASC"
                return f"Order by computed metric {fo.get('alias') or fo.get('formula')} {dir_str} as result sort key {idx + 1}."
    requested_filters = set()
    distinct_id = sum_status = only_column = median = calendar_day = None
    difference = comparison = None
    scalar_percentage = False
    if len(state.get("plan") or []) <= 1:
        if re.search(r"\b(?:previous|preceding|predecessor|prior)\b", request, re.I) and _first_row_lag(scopes, schema):
            return ("A scalar query selecting the first row in LAG order cannot identify this row's predecessor. "
                    "Compute LAG on the eligible sequence in a CTE, then compare the current row with its lagged value.")
        if error := _counted_domain_error(root, schema, request, by_expression):
            return error
        if state.get("backend", "sqlite") == "sqlite" and not state.get("federated_dbs"):
            if error := _pair_overlap_error(root, schema, request):
                return error
            if (interval := interval_requirement(request, schema)) and (error := _interval_grain_error(root, schema, interval)):
                return error
            distinct_id = requested_distinct_id(request, schema)
            sum_status = stated_sum_status(request, schema)
            median = requested_median(request, schema)
            difference = requested_sum_difference(request, schema)
            scalar_percentage = requests_scalar_percentage(request)
            if reading := requested_known_average(request, schema):
                applied = {item for scope in _used_query_scopes(root, set())
                           for item in _required_conditions(scope, schema, by_expression)}
                if invented_zero_bounds(' '.join([request, *(state.get('clarifications') or [])]), applied, reading):
                    return f"Include every known {'.'.join(reading)} when comparing with the average. A zero is not missing."
                if key := _compared_average_key(root, request, schema, reading, by_expression):
                    groups.discard(key)
                    metrics = {metric for metric in metrics if metric[:3] != ('AVG', *reading)}
            if error := _explicit_output_contract_error(root, schema, request):
                return error
            columns = requested_result_columns(request)
            if columns and re.search(r"\breturn (?:just|only)\b", request, re.I) and (
                [item.output_name.casefold() for item in root.expression.selects] != columns
            ):
                return f"Return just {', '.join(columns)}, in that order, using the stated names for computed columns."
            if (calendar_day := requested_calendar_day_eligibility(request, schema)) and (
                error := _calendar_day_eligibility_error(root, schema, calendar_day)
            ):
                return error
            if (adjacent := requested_adjacent_dates(request, schema)) and (
                error := _adjacent_dates_error(root, schema, adjacent, by_expression)
            ):
                return error
        # The empty-set fallback does not make the population filters optional.
        filter_request = re.sub(r"\bor (?:zero|0) (?:if|when)\b[^.!?;]*", "", request, flags=re.I) if scalar_percentage else request
        requested_filters, requested_metrics = _explicit_requirements(filter_request, schema, entity)
        absent_outcomes = stated_absent_outcomes(filter_request, schema, entity)
        predicates -= {(table, column, "!=", value) for table, column, _, value in absent_outcomes}
        requested_filters |= absent_outcomes
        predicates |= requested_filters
        metrics |= requested_metrics
        shape_requests = [request, *(state.get("clarifications") or [])]
        only_column = requested_only_column(request, schema)
    else:
        shape_requests = [step.get("description") or ""]
    if (step.get("read_requirements") and len(state.get("plan") or []) == 2
            and state["plan"][0].get("kind") == "select_database"):
        calendar_day = requested_calendar_day_eligibility(request, schema)
        if calendar_day:
            distinct_id = requested_distinct_id(request, schema)
    day_filters = set()
    if calendar_day and distinct_id and _distinct_day_minimum(request) is not None:
        day_filters = {p for p in predicates if p[0] == calendar_day[0]}
        period = requested_date_interval(grounding_text(state), schema, state.get('target_db'))
        if period and period[:2] == calendar_day:
            table, column, start, end = period
            day_filters -= {p for p in day_filters if p[:3] == (table, column, 'like')
                            and p[3] in (start[:7] + '%', start[:7] + '-%') and not _stated_like_pattern(p[3], request)}
            day_filters |= {(table, column, '>=', start), (table, column, '<', end)}
    if distinct_id:
        outputs = state.get("required_outputs") or ()
        metrics = {m for m in metrics if m[0] in outputs} | {("COUNT", *distinct_id, True)}
        if len(root.expression.selects) != (len(outputs) or 1) or root.expression.args.get("group"):
            if outputs:
                return f"Return one scalar row with COUNT(DISTINCT {'.'.join(distinct_id)}) and the other requested metrics."
            return f"Return one scalar count of distinct {'.'.join(distinct_id)}; keep eligible IDs in a subquery."
        if (minimum := _distinct_day_minimum(request)) is not None:
            if calendar_day:
                prefix_only = calendar_day[1].casefold() in {name.casefold() for name in _DATE_PREFIX.findall(request)}
                if _missing_group_threshold(root, schema, ('COUNT', *calendar_day, True), '>=', minimum,
                                            calendar_day=calendar_day, group_key=distinct_id, prefix_only=prefix_only,
                                            day_filters=day_filters):
                    date_field = '.'.join(calendar_day)
                    date_value = f'the first 10 characters of {date_field}' if prefix_only else date_field
                    return (f"Within each {'.'.join(distinct_id)}, require at least {minimum} distinct calendar dates "
                            f"using {date_value} before counting eligible identifiers. Apply these filters in "
                            f"that grouped input: {', '.join(f'{t}.{c} {op} {v!r}' for t, c, op, v in sorted(day_filters, key=str))}.")
            if any(_groups_by_counted_value(count, keys, scope, schema) for scope in _used_query_scopes(root, set())
                   for count, keys, _ in _group_count_minimums(scope, schema)):
                return (f"Group by {'.'.join(distinct_id)} to test the minimum distinct dates. "
                        "Counting distinct dates within groups that already include the date cannot count across days.")
    if scalar_percentage and (error := _check_scalar_percentage(root, request, schema, by_expression, percentage_cohort)):
        return error
    if median:
        items = root.expression.selects
        partition = None
        if label := step.get("median_label"):
            if (len(items) != 2 or not isinstance(label_column := items[0].unalias(), exp.Column)
                    or column_owner(root, label_column, schema) != tuple(label)):
                return f"Return only {'.'.join(label)} and the median, in that order."
            items = items[1:]
            link = step["required_joins"][0]
            partition = {(link["fact_table"], link["fact_column"]), (link["entity_table"], link["entity_column"])}
        if not any(_outputs_median(root, item.unalias(), schema, median, {root}, partition) for item in items):
            grouping = f"Partition the windows by {link['fact_table']}.{link['fact_column']}. " if partition else ""
            return (f"Return the median of {'.'.join(median)}. {grouping}Filter out NULL values, then compute ROW_NUMBER "
                    "sorted by the reading and COUNT(*) over the same partition, with no ordering on COUNT. In an outer query, "
                    "keep positions BETWEEN (n + 1) / 2 AND (n + 2) / 2 using integer division and average those readings.")
    if median and invented_zero_bounds(" ".join([request, *(state.get("clarifications") or [])]), conditions, median):
        return f"Ignore NULL {'.'.join(median)} with IS NOT NULL. Keep known values on both sides of zero."
    ranked_average = None
    if only_column:
        table, column, descending = only_column
        if not _projects_only_column(root, schema, (table, column)):
            return f"Return only {table}.{column}. Keep eligibility counts and other fields out of the SELECT list."
        if descending is not None:
            ordering = [(None, table, column, None, descending)]
    elif len(state.get("plan") or []) <= 1 and (average := requested_ranking_average(request, schema)):
        metrics.add(("AVG", *average, False))
        ranked_average = average
    if sum_status:
        amount, status, value = sum_status
        predicates.add((*status, "=", value))
        metrics.add(("SUM", *amount, False))
        comparison = stated_group_sum_difference(request, schema, sum_status)
        if comparison and (error := _group_sum_difference_error(root, schema, comparison)):
            return error
        if any(condition[:2] == amount and condition not in requested_filters for condition in conditions):
            return f"Sum the signed values of {'.'.join(amount)}, including credits. Remove the extra amount filter."
        output = re.search(r"\b(?:return|show|list)\s+(?:only\s+)?(?:the\s+)?(?:\w+\s+)?(\w+)\s+and\s+\w+"
                           r"(?=[.!?;]|\s+(?:sorted|ordered)\b|$)", request, re.I)
        if entity and output:
            labels = {(entity, col) for col in _direct_columns(schema, entity) if col.casefold() == output[1].casefold()}
            if labels and (len(root.expression.selects) != 2 or not labels <= _projected_columns(root, schema)):
                return "Return only the requested label and computed difference. Keep grouping keys and operands internal."
    negative_total = requested_positive_sum(request, requested_filters)
    if negative_total:
        zero = zero_on_empty_sum(request)
        if not any((result := _signed_total(root, item.unalias(), schema, negative_total, {root}))
                   and result[0] == -1 and (result[1] or not zero) for item in root.expression.selects):
            fallback = " and return zero when nothing matches" if zero else ""
            return f"Return the positive total of {'.'.join(negative_total)}{fallback}, using SUM(ABS(amount)) or the negated sum."
    width = re.search(rf"\b(?:return|show|include) only (?:(?:those|these|the)\s+)?({COUNT_TOKEN}) columns\b", request, re.I)
    if width:
        token = width[1].casefold()
        projected_count = int(token) if token.isdecimal() else COUNT_WORDS[token]
        items = root.expression.selects
        if len(items) != projected_count or any(item.is_star for item in items):
            return f"Return exactly the {projected_count} requested columns. Keep eligibility counts and IDs internal."
    explicit_groups, wants_subset, user_limit = False, False, None
    for text in shape_requests:
        requested_groups, requested_order, requested_limit, shared_metrics = _request_shape(text, schema, entity, entity_names)
        groups = requested_groups or groups
        explicit_groups |= bool(requested_groups)
        wants_subset |= requested_limit is not None or bool(re.search(
            r"\b(?:samples?|sampling|examples?|preview|few|page|next|skip\w*|offset|limit(?:ed)?|top|bottom|"
            r"highest|lowest|largest|smallest|best|worst|at most|up to)\b", _DISPLAY_SORT.sub(" ", text), re.I,
        ))
        if requested_order:
            # Preserve explicit step order when prose omits the aggregate or names `<col> count` over COUNT(*).
            merged_order = []
            for i, key in enumerate(requested_order):
                if i < len(ordering):
                    existing = ordering[i]
                    if key[0] is None and existing[0] is not None and (key[1:3] == existing[1:3] or key[1] == existing[1]):
                        merged_order.append((*existing[:4], key[4] if key[4] is not None else existing[4]))
                        continue
                    if key[0] == existing[0] == "COUNT" and key[1] == existing[1] and existing[2] == "*":
                        merged_order.append((*existing[:4], key[4] if key[4] is not None else existing[4]))
                        continue
                    if key[4] is None and key[:3] == existing[:3]:
                        merged_order.append((*key[:4], existing[4]))
                        continue
                merged_order.append(key)
            ordering = merged_order + ordering[len(requested_order):]
        if requested_limit is not None:
            user_limit = limit = requested_limit
        skips = re.search(rf"\b(?:offset|skip(?:ping)?)(?:\s+the)?(?:\s+first)?\s+({COUNT_TOKEN})", text, re.I)
        if skips:
            size = skips[1].lower()
            offset = int(size) if size.isdecimal() else COUNT_WORDS[size]
        elif requested_limit is not None and not re.search(r"\b(?:page|next|offset|skip\w*)\b", text, re.I):
            offset = 0
        metrics |= shared_metrics
    if distinct_id or scalar_percentage:
        groups, ordering, limit, offset = set(), [], None, None
    if prior_ranking := step.get("prior_result_order"):
        if error := _check_prior_result_order(root, schema, state, prior_ranking):
            return error
        ordering = []  # The requested keys bind to the preceding result, including its computed columns.
    if user_limit is None and any(re.search(r"\bexactly\s+(?:one|1)\s+(?:rows?|results?|records?|winners?|answers?)\b", text, re.I)
                               and not TIED_RESULTS.search(text) for text in shape_requests):
        user_limit = limit = 1
    if (ranked_average and re.search(r"\bwhich\b[^.!?;]*\b(?:has|had)\s+(?:the\s+)?(?:highest|lowest)\s+(?:average|avg)\b",
                                     request, re.I) and not any(TIED_RESULTS.search(text) for text in shape_requests)):
        descending = bool(re.search(r"\bhighest\s+(?:average|avg)\b", request, re.I))
        metric_key = ("AVG", *ranked_average)
        ordering = [(*metric_key, False, descending), *(key for key in ordering if key[1:3] != ranked_average)]
        if not (str(step.get("tie_policy") or "").casefold() == "all_ties" and user_limit is None):
            limit = user_limit = 1
    if scalar_percentage:
        metrics = set()
    difference_filters = set()
    if difference:
        table, left, right, clipped = difference
        zero = bool(_ZERO_FOR_NO_MATCH.search(request) or _ZERO_FOR_EMPTY_ENTITY.search(request))
        difference_filters = next((filters for item in root.expression.selects if (filters := _sum_difference_filters(
            root, item.unalias(), schema, difference, by_expression, {root}, needs_zero=zero,
        )) is not None), None)
        if difference_filters is None:
            fallback = " Use COALESCE to return zero for no matches." if zero else ""
            delta = f"{table}.{left} - {table}.{right}"
            formula = f"MAX(0, {delta})" if clipped else delta
            return f"Return SUM({formula}), applying the calculation on each eligible row.{fallback}"
        applied = conditions | difference_filters | _optional_match_filters(root, {table}, schema, by_expression)
        if extra := invented_operand_zero_bounds(" ".join(shape_requests), applied, difference):
            _, column, *_ = min(extra, key=str)
            return f"Use {table}.{column} IS NOT NULL for known values. Apply the zero floor to the row difference."
        metrics = {metric for metric in metrics if metric[:2] != ("SUM", table) or metric[2] not in (left, right)
                   or separate_sum_requested(request, metric[2])}
    if limit is not None and offset is None and not any(
        re.search(r"\b(?:page|next|offset|skip\w*)\b", text, re.I) for text in shape_requests
    ):
        offset = 0
    complete_groups = explicit_groups and not wants_subset
    if complete_groups:
        limit, offset = None, None
    tied_wording = any(TIED_RESULTS.search(text) for text in shape_requests)
    plan_all_ties = str(step.get("tie_policy") or "").casefold() == "all_ties" and user_limit is None
    if tied_wording or plan_all_ties:
        if _cuts_ties(root, schema, by_expression):
            return "Return every tied result. Compare against the cutoff score or use a tie-preserving rank."
        limit, offset = None, None
        if tied_wording and not any(re.search(r"\b(?:sort(?:ed)?|order(?:ed)?|chronological(?:ly)?|alphabetical(?:ly)?)\b", text, re.I)
                   for text in shape_requests):
            ordering = []  # Ranking criteria do not imply a display order for equal winners.
    winner, winner_error = _related_winner(scopes, schema, step, entity, request, user_limit)
    if winner_error:
        return winner_error
    if winner:
        # All winners have the same measured value. Inferred sorting/capping is unnecessary.
        metric = winner[1]
        # A dynamic MAX/MIN proves the score. The model's guess at the end of the scale is not a user filter.
        defined = {(p['table'], p['column'], p['operator'], _value(p['value']))
                   for choice in step.get('applied_definitions') or [] for p in choice.get('predicates') or []}
        filter_text = ' '.join([request, *(text for text in state.get('clarifications') or [] if not text.strip().isdigit())])
        stated_numbers = {Decimal(token) for token in re.findall(rf'(?<!\w){NUMBER}(?!\w|\.\d)', filter_text)}
        stated_numbers.update(value for word, value in COUNT_WORDS.items() if re.search(rf'\b{word}\b', filter_text, re.I))
        guesses = {p for p in (conditions | predicates) - requested_filters - defined if p[:2] == metric[1:]
                   and p[2] == '=' and isinstance(p[3], Decimal) and p[3] not in stated_numbers}
        if guesses & conditions:
            return f"Compute the winning {metric[0]}({'.'.join(metric[1:])}) from the data without a guessed score filter."
        predicates -= guesses
        if winner[0] != "limited" and user_limit is None and limit == 1:
            limit = None
        if ordering and ordering[0][:3] in {metric, (None, *metric[1:])} and _check_order(root, schema, ordering):
            if winner[0] == "limited":
                first = root.expression.args["order"].expressions[0]
                ordering = [(None, *metric[1:], None, bool(first.args.get("desc"))), *ordering[1:]] if (
                    (None, *metric[1:], False) in _sort_bindings(root, _clause_item(root, first.this, schema), schema)
                ) else [(*metric, None, bool(first.args.get("desc"))), *ordering[1:]]
            else:
                ordering = ordering[1:]
        if not explicit_groups and (root.expression.args.get("distinct") or (
            winner[0] == "limited" and not root.expression.args.get("group")
        )) and all(
            table == entity or (table, column) in {
                (link["fact_table"], link["fact_column"]) for link in step["metric_relationships"]
            } for table, column in groups
        ):
            groups = set()
    wants_unmatched = any(requests_include_unmatched(text) for text in shape_requests)
    absent_filters = {}
    absence_links = {link['fact_table']: link for link in step.get('absence_relationships') or []}
    if (not wants_unmatched and len(state.get('plan') or []) <= 1 and state.get('backend', 'sqlite') == 'sqlite'
            and not state.get('federated_dbs')
            and (slot := requested_slot_overlap(request, schema, only_column[0] if only_column else entity))):
        link, slot_filters = slot
        absence_links[link['fact_table']] = link
        predicates |= slot_filters
        requested_filters |= slot_filters
    if entity and not wants_unmatched:
        for fact in {table for table, *_ in predicates} - {entity, *absence_links}:
            if fact in schema and (link := _requested_absence_link(request, schema, entity, fact)):
                absence_links[fact] = link
    for fact, link in absence_links.items():
        filters = _absent_match_filters(root, schema, by_expression, link)
        if filters is None:
            record = link['entity_table']
            if record != entity:
                return (f"Find {entity} with at least one eligible row in {record}. Inside that row's eligibility, "
                        f"require no qualifying {fact} using {fact}.{link['fact_column']} = {record}.{link['entity_column']}.")
            return (f"Find {record} with no qualifying {fact}, using NOT EXISTS or a LEFT anti-join on the "
                    "related keys with the qualifying filters inside the match.")
        absent_filters[fact] = filters
    optional_filters = difference_filters
    if coverage := requested_coverage_count(request, schema):
        filters = _global_coverage_filters(root, coverage, schema, by_expression)
        if filters is None:
            return ("Count each entity once. Use NOT EXISTS over the required dimension rows, excluding rows for which "
                    "a qualifying fact exists. Match both declared keys and apply the requested fact and dimension filters.")
        optional_filters |= filters
    elif re.search(r"\b(?:for|on|in) (?:every|all)\b", request, re.I):
        optional_filters |= _coverage_filters(root, schema, by_expression)
    if entity and (step.get("include_unmatched") or wants_unmatched):
        facts = {item["table"] for item in step.get("aggregates") or [] if item["table"] != entity}
        if step.get("product_display_order"):
            facts.update(t for t, _ in step["amount_product"] if t != entity)
        if difference and difference[0] != entity:
            facts.add(difference[0])
        facts |= {link["fact_table"] for link in step.get("metric_relationships") or []
                  if link["fact_table"] != entity}
        facts |= {key["table"] for key in step.get("order_by") or []
                  if key.get("function") and key["table"] != entity}
        facts -= absent_filters.keys()
        if facts and not _preserves_unmatched(root, scopes, schema, entity, facts):
            return (f"Preserve every {entity} row, including those with no matching "
                    f"{', '.join(sorted(facts))} rows: join {entity} to the related rows with a LEFT JOIN "
                    "(or equivalent) so unmatched entities remain with a zero count; do not filter them out.")
        optional_filters |= _optional_match_filters(root, facts, schema, by_expression)
    if scalar_percentage:
        optional_filters |= _optional_match_filters(root, {table for table, *_ in predicates} - {entity}, schema, by_expression)
        optional_filters |= _scalar_source_filters(root, schema, by_expression)
        if percentage_cohort:
            optional_filters |= percentage_cohort.base_filters | percentage_cohort.member_filters
    if month := _requested_month(request, schema):
        groups = {key for key in groups if key != month and key[1] in _direct_columns(schema, key[0])}
        if not _projects_grouped_month(root, month, schema, groups):
            return f"Return the calendar year and month from {'.'.join(month)} and group by that year-month value."
        groups = set()  # The computed grouping and its other keys were checked together.
    elif year_err := _raw_calendar_year_group_error(root, request, schema, state):
        return year_err
    elif re.search(r"\b(?:calendar\s+year|(?:which|what|per|by|each)\s+(?:calendar\s+)?year)\b", request or "", re.I) and groups:
        # When SQL properly extracts a 4-digit year from a raw date column (e.g. SUBSTR(dt, 1, 4)),
        # accept it for a calendar-year spec whose group_by listed the raw date column.
        _year_group_cols = set()
        _grp_clause = root.expression.args.get("group")
        if _grp_clause:
            for _gk in _grp_clause.expressions:
                _ge = _clause_item(root, _gk, schema, grouping=True)
                if _ge is not None and _is_year_extraction(_ge):
                    for _cn in _ge.find_all(exp.Column):
                        if _ow := column_owner(root, _cn, schema):
                            _year_group_cols.add(_ow)
        if _year_group_cols and groups <= _year_group_cols:
            groups = set()
    links = step.get("metric_relationships") or []
    entity_key = set()
    if not explicit_groups and (field := filtered_row_field(request, schema, only_column)):
        owner = field[0]
        identity = _entity_identity(schema, owner, links)
        scope = root
        while scope:
            # V3 Phase-A carrier: an explicit result_distinct='distinct' step
            # overrides this duplicate-preserving default for that scope walk.
            if (scope.expression.args.get('distinct') and step.get("result_distinct") != "distinct"
                    and (not identity or not identity <= _projected_columns(scope, schema))):
                return f'Return {owner} rows individually, including equal {field[1]} values.'
            if scope.expression.args.get('limit') or scope.expression.args.get('offset'):
                return f'Return all qualifying {owner} rows.'
            if not (inner := _projection_source(scope)):
                break
            scope = inner
        if (len(scope.selected_sources) == 1 and not scope.expression.args.get('joins') and not scope.expression.args.get('group')
                and isinstance(source := next(iter(scope.selected_sources.values()))[1], exp.Table) and relation_name(source, schema) == owner):
            groups = set()
        elif identity:
            groups, entity_key = {field, *identity}, identity
        else:
            return f'Return each qualifying {owner} row without grouping or multiplying it.'
    elif partition := _tied_partition_column(request, schema):
        groups = requested_tied_groups(request, schema, partition) or groups
        if error := _tied_distinct_count_error(root, request, schema, partition, groups):
            return error
    elif groups and entity and not explicit_groups:
        from agent.verification.contributions import effective_entity_identity

        identity = effective_entity_identity(schema, entity, links, step, _entity_identity(schema, entity, links))
        if only_column and only_column[0] == entity:
            groups &= {only_column[:2], *identity}
        if sum_status:
            operand = re.search(r"\bminus\s+(?:the\s+)?[`\"]?(\w+)\b", request, re.I)
            if operand and any(table == entity and col.casefold() == operand[1].casefold() for table, col in groups):
                groups = {key for key in groups if key[0] != entity or key[1].casefold() != operand[1].casefold()} | identity
        mapping = _linked_keys(groups, schema, entity, links)
        groups = {mapping.get(key, key) for key in groups}
        if identity and all(table == entity for table, _ in groups) and (
            identity <= groups or _has_per_entity_grain(request, schema, entity, entity_names)
        ):
            entity_key = identity
            if entity_key and (labels := _stated_entity_labels(request, schema, entity)):
                groups &= labels | entity_key
        elif not identity or not all(table == entity for table, _ in groups):
            group_tables = {table for table, _ in groups if table in schema}
            if len(group_tables) == 1:
                g_tbl = next(iter(group_tables))
                g_identity = effective_entity_identity(schema, g_tbl, links, step, _entity_identity(schema, g_tbl, links))
                if g_identity and (
                    g_identity <= groups or _has_per_entity_grain(request, schema, g_tbl, set(table_name_forms(g_tbl)))
                ):
                    entity_key = g_identity
                    if entity_key and (labels := _stated_entity_labels(request, schema, g_tbl)):
                        groups &= labels | entity_key
    labels = _stated_entity_labels(request, schema, entity) if entity_key and len(entity_key) == 1 else set()
    explicit_multi_label = bool(
        groups
        and metrics
        and len(labels) >= 2
        and re.search(r"\b(?:for\s+(?:every|each)\b[^.?!]*\b(?:show|return|display|list|give)\b|\bcolumns\s*:)", request, re.I)
    )
    if entity_key and len(entity_key) == 1 and (winner or rank_spend or explicit_multi_label):
        if labels:
            extra = (_projected_columns(root, schema) & entity_key) - labels
            if extra and not any(re.search(rf"\b{re.escape(col)}\b", request, re.I) for _, col in extra):
                names = ", ".join(f"{t}.{c}" for t, c in sorted(labels))
                keys = ", ".join(f"{t}.{c}" for t, c in sorted(extra))
                return f"Return only {names} and the requested measure. Keep {keys} internal unless requested."
    latest_proved = False
    explicit_partition_order = _partition_pick_order(request, schema)
    partition_order = explicit_partition_order if entity_key else []
    if explicit_partition_order and (entity_key or explicit_groups or re.search(
        r"\b(?:for (?:each|every)|per|within each)\b", request, re.I,
    )) and len({entry[1] for entry in explicit_partition_order}) == 1:
        latest_child = explicit_partition_order[0][1]
        latest_filters = {item for item in requested_filters | predicates | conditions if item[0] == latest_child}
        latest_error, latest_proved = _check_latest_selection(
            scopes, schema, request, explicit_partition_order, latest_filters, links, entity_key,
        )
        if latest_error:
            return latest_error
    if rank_spend and step.get('amount_product'):
        # The amount-product block above already proved the first key is the product
        # sum descending; a plain step ordering entry cannot also be first.
        ordering = []
    # V3 Phase-A carrier: explicit result mode is enforced at the root scope
    # only. Absent/None (all pre-carrier steps) changes nothing.
    if step.get("result_distinct") == "distinct" and not root.expression.args.get("distinct"):
        grp = root.expression.args.get("group")
        group_covers_select = False
        if grp and not any(grp.args.get(k) for k in ("cube", "rollup", "grouping_sets", "totals")):
            grp_keys = {g.unnest().sql(dialect="sqlite").casefold() for g in grp.expressions}
            grp_cols = {
                column_owner(root, g.unnest(), schema)
                for g in grp.expressions
                if isinstance(g.unnest(), exp.Column)
            }
            grp_cols.discard(None)
            sels = [s.unalias().unnest() for s in root.expression.selects]
            if sels and all(
                (not isinstance(s, exp.AggFunc) and not any(True for _ in s.find_all(exp.AggFunc)))
                and (
                    s.sql(dialect="sqlite").casefold() in grp_keys
                    or (isinstance(s, exp.Column) and column_owner(root, s, schema) in grp_cols)
                )
                for s in sels
            ):
                group_covers_select = True
        if not group_covers_select and not _set_op_guarantees_distinct(root):
            return "Return each requested value once with SELECT DISTINCT in the final result."
    if step.get("result_distinct") == "all" and root.expression.args.get("distinct"):
        return "Preserve duplicate rows: remove DISTINCT from the final result."
    grain_links = [*links, *(step.get('required_joins') or [])]
    complete_key = _declared_complete_key(
        step, schema, entity, grain_links, groups, [request, *(shape_requests or [])],
    )
    declared_groups = {(t.casefold(), c.casefold()) for t, c in _linked_keys(groups, schema, entity, grain_links)} | {
        (t.casefold(), c.casefold()) for t, c in groups
    } if entity else {(t.casefold(), c.casefold()) for t, c in groups}
    if complete_key and {(t.casefold(), c.casefold()) for t, c in complete_key} - declared_groups:
        if error := _wrong_grain_having_error(root, schema, entity, grain_links, complete_key):
            return error
        # The declared complete key is the expected grain for the result-shape
        # check too: a correct-grain draft must pass _check_groups against it
        # (entity key grouped internally, labels projected, still passes).
        # Only complete an already-declared grouping: steps with no declared
        # groups (per-row ranked shapes) keep their existing grain handling.
        if groups:
            groups = set(complete_key)
            if entity:
                from agent.verification.contributions import effective_entity_identity

                raw_id = _entity_identity(schema, entity, grain_links)
                entity_key = effective_entity_identity(schema, entity, grain_links, step, raw_id) or entity_key
    derived_groups = {
        (item["table"], item["column"])
        for item in (step.get("bucket_groups") or [])
        if isinstance(item, dict) and item.get("table") and item.get("column")
    }
    if groups and any(_requests_derived_group(txt) for txt in shape_requests):
        derived_groups |= set(groups)
    calendar_derived = set()
    if groups and any(_requests_calendar_group(txt) for txt in [*shape_requests, request]):
        for tbl, col in groups:
            col_meta = next((c for c in schema.get(tbl, {}).get("columns", []) if c["name"].casefold() == col.casefold()), None)
            ctype = str((col_meta or {}).get("type") or "").upper()
            if not any(tok in ctype for tok in ("INT", "NUM", "DEC", "REAL", "FLOAT", "DOUBLE")):
                calendar_derived.add((tbl, col))
    if groups and root.expression.args.get("joins") and re.search(r"\bpercent(?:age)?\b", request, re.I):
        from agent.verification.aggregate_grain import grouped_source_with_total, returns_group_percentage

        detail = grouped_source_with_total(root)
        if detail and not returns_group_percentage(root, detail, _percentage_ratio):
            return "Return each group's metric multiplied by 100.0 and divided by the sum of that same metric over all groups."
    if error := _check_result_shape(root, schema, groups, ordering, limit, offset, complete_groups, links, entity_key,
                                    partition_order, latest_proved, derived_groups=frozenset(derived_groups),
                                    calendar_derived=frozenset(calendar_derived)):
        return error
    from agent.verification.expressions import conditional_metric_scope_errors, period_bucket_error

    if bucket_err := period_bucket_error(
        root,
        schema,
        request,
        step,
        group_items_fn=_group_items,
        column_owner_fn=column_owner,
        derived_expressions_fn=_derived_expressions,
    ):
        return bucket_err
    if cond_err := conditional_metric_scope_errors(root):
        return cond_err
    # Typed requirement steps must filter the actual metric inputs, even when an
    # unrelated CTE or event seed also contains the requested value.
    requirements = step.get('read_requirements') or []
    peak = concurrent_peak_requirement(request, schema) if requirements else None
    scoped_sums = {}
    ranked_sum = ((requirements or step.get('having')) and any(m[0] == 'SUM' for m in metrics)
                  and (step.get('having') or any(isinstance(w.this, (exp.Rank, exp.DenseRank))
                                                  for w in root.expression.find_all(exp.Window))))
    if peak or ranked_sum:
        returned = list(_returned_aggregates(root, schema, by_expression))
        if peak:
            fact = peak['columns'][0]['table']
            required = {p for p in predicates if p[0] == fact}
            for req in requirements:
                required |= {p for p in _explicit_requirements(req.get('rule', ''), schema, fact)[0]
                             if p[0] == fact and p[2] == '='}
            counts = [(s, node) for s, node, maximum in returned if maximum and isinstance(node, exp.Count)]
            if required and (not counts or not all(
                    _peak_filter_proof(s, node, schema, by_expression, peak['columns'], required)
                    for s, node in counts)):
                return (f"Apply {sorted(required, key=str)} inside the active {fact} join or correlated EXISTS "
                        "feeding the distinct count. Bind the same resource and instant at both boundaries.")
            conditions |= required
        for metric in metrics:
            if not ranked_sum or metric[0] != 'SUM':
                continue
            sources = [(s, node) for s, node, _ in returned if isinstance(node, exp.Sum)
                       and any(binding[:3] == metric[:3] for binding in _aggregate_bindings(s, node, schema))]
            if not sources:
                # A SUM nested in a projected difference (SUM(x) - capacity)
                # is not yielded by _returned_aggregates; scan root selects.
                for item in root.expression.selects:
                    for node in item.walk(bfs=False):
                        if isinstance(node, exp.Sum) and any(
                                binding[:3] == metric[:3]
                                for binding in _aggregate_bindings(root, node, schema)):
                            sources.append((root, node))
                            break
            for s, node in sources:
                key = _local_column(s, node.this.unnest(), schema)
                for pred in predicates:
                    aliases = [alias for alias, (_, src) in s.selected_sources.items()
                               if pred[0] in _branch_tables(src, schema)]
                    if pred[0] == metric[1] and key:
                        aliases = [key[0]]
                    has_left_on_filter = False
                    if len(aliases) == 1 and key and key[0] == aliases[0]:
                        for join in s.expression.args.get("joins") or []:
                            if (join.side or "").upper() == "LEFT" and hasattr(join.this, "alias_or_name") and join.this.alias_or_name == aliases[0]:
                                for on_t in _conjuncts(join.args.get("on")):
                                    on_cols = list(on_t.find_all(exp.Column))
                                    if on_cols and all((lk := _local_column(s, c, schema)) and lk[0] == aliases[0] for c in on_cols):
                                        if pred in _conditions(on_t, s, schema, {}, frozenset()):
                                            has_left_on_filter = True
                                            break
                    if len(aliases) != 1 or (pred not in _input_filters(s, schema, aliases[0]) and not has_left_on_filter):
                        return f"Apply {pred} on the input of SUM({metric[1]}.{metric[2]}) before grouping and ranking."
                scoped_sums.setdefault(metric[1], {}).setdefault(s, set()).add(key[0] if key else None)
            if not sources:
                return f"Project SUM({metric[1]}.{metric[2]}) from the filtered grouping before ranking."
    if day_filters:
        conditions |= day_filters
        predicates -= {p for p in predicates if p[:3] == (*calendar_day, 'like') and p not in day_filters}
    lookup_links = [*links, *(step.get('required_joins') or [])]
    for item in step.get("having") or []:
        if comparison and is_flat_group_sum_zero(item, comparison[0], grounding_text(state)):
            continue  # The full comparison was proved above, including for older persisted plans.
        aggregate, ref = item["aggregate"], item["column"]
        distinct = aggregate == "COUNT_DISTINCT"
        metric = ("COUNT" if distinct else aggregate, ref["table"], ref["column"], distinct)
        if error := _missing_group_threshold(root, schema, metric, item["operator"], item["threshold"], links=lookup_links,
                                             calendar_day=calendar_day, group_key=distinct_id, day_filters=day_filters,
                                             metric_scopes=scoped_sums.get(ref["table"])):
            return error
    if len(state.get("plan") or []) <= 1 and (error := _missing_count_minimum(root, grounding_text(state), schema, lookup_links)):
        return error
    prior_statements = prior.get("validated_sql") or []
    prior_conditions = set()
    prior_scopes = []
    if ((prior.get("reuse_filters") or step.get("prior_result_order")) and prior.get("database") == state.get("target_db")
            and len(prior_statements) == 1):
        dialect = "duckdb" if state.get("federated_dbs") else state.get("backend", "sqlite")
        try:
            prior_scopes = traverse_scope(parse_one(prior_statements[0], read=dialect))
            if prior_scopes:
                prior_conditions = _required_conditions(
                    prior_scopes[-1], schema, {id(scope.expression): scope for scope in prior_scopes},
                )
        except SqlglotError:
            # Older CLI checkpoints may have incomplete SQL in their message tags.
            pass
    if prior.get('filter_refinement'):
        if not prior_scopes:
            return 'The previous read on this source is unavailable. Ask the full question again.'
        period = requested_date_interval(grounding_text(state), schema, state.get('target_db'))
        if period is None and (month := explicit_calendar_month(grounding_text(state))):
            # An April-style fragment must not pick a field from the draft SQL:
            # without a schema-typed, user-named, or freshly evidenced field,
            # no one-sided (or draft-chosen) range is admissible.
            return (f"Cannot establish a calendar field for {month[0]} to {month[1]} "
                    f"from the schema, the request, or fresh database evidence. "
                    f"Name the date field in the full question.")
        if error := _check_filter_refinement(root, prior_scopes[-1], schema, step, period):
            return error
    if state.get('backend', 'sqlite') == 'sqlite' and not state.get('federated_dbs'):
        text = grounding_text(state)
        target = state.get('target_db')
        documented = catalog_year_patterns(text, load_glossary_entries(target)) if target and _FOUR_DIGIT_TOKEN.search(text) else {}
        if len(state.get('plan') or []) <= 1 and not documented and (period := requested_date_interval(text, schema, target)):
            table, column, start, end = period
            bounds = {(table, column, '>=', start), (table, column, '<', end)}
            # Only impose a global range for a single population. Cohort and anti-join ranges
            # are validated inside their respective branches by the predicate checks below.
            if result_tables(root, schema) == {table} and not root.subquery_scopes and not scalar_percentage:
                prefix = start[:4] if end[:4] != start[:4] and start[5:] == end[5:] == '01-01' else start[:7]
                # Exact half-open bounds already proved in this predicate
                # scope make a planner-synthesized LIKE for the same
                # field/period redundant; dismiss only that form. LIKE-only
                # SQL is not newly admitted as exact bounds, and an
                # explicitly stated LIKE/literal is retained.
                if bounds <= conditions:
                    predicates -= {p for p in ((table, column, 'like', prefix + '%'),
                                                (table, column, 'like', prefix + '-%'))
                                   if p not in requested_filters and not _stated_like_pattern(p[3], text)}
                if (table, column, 'like', prefix + '-%') in conditions:
                    conditions |= bounds
                predicates |= bounds
                last_day = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
                if any((table, column, op, cutoff) in conditions for op in ('<', '<=')
                       for cutoff in (last_day, last_day + ' 23:59:59')):
                    return f'Include the entire final day. Use {table}.{column} >= {start!r} and < {end!r}.'
        if len(state.get('plan') or []) <= 1 and documented:
            for table, meta in schema.items():
                for col in meta.get('columns') or []:
                    if pattern := documented.get((table.casefold(), col['name'].casefold())):
                        predicates.add((table, col['name'], 'like', pattern))
        inherited = prior_conditions if target and prior.get('read_result') else set()
        if error := _year_pattern_error(root, schema, text, documented, inherited):
            return error
    predicates |= prior_conditions
    verified_ids = {(*step["prior_subset_key"], "=", Decimal(key)) for key in step.get("prior_subset_ids", [])}
    if state.get("references_prior") or step.get("result_ref") or state.get("subrequests"):
        role_sources = list((prior.get("result_bindings") or {}).get("roles", {}).values())
        for stage in state.get("stage_bindings") or []:
            role_sources.extend(((stage.get("bindings") or {}).get("roles") or {}).values())
        for role_info in role_sources:
            _rt_cf = str(role_info.get("table") or "").casefold()
            r_table = next((t for t in schema if t.casefold() == _rt_cf), role_info.get("table"))
            if r_table not in schema:
                continue
            r_cols = {c.casefold(): c for c in _direct_columns(schema, r_table)}
            r_id_cols = {
                c["name"] for c in schema[r_table].get("columns", [])
                if c.get("pk") or _is_id_or_key_col(c["name"])
            }
            for col_name, vals in (role_info.get("values") or {}).items():
                matched_col = None
                if col_name.casefold() in r_cols and r_cols[col_name.casefold()] in r_id_cols:
                    matched_col = r_cols[col_name.casefold()]
                elif len(r_id_cols) == 1 and _is_id_or_key_col(col_name):
                    matched_col = next(iter(r_id_cols))
                if not matched_col:
                    continue
                for v in vals or []:
                    if isinstance(v, (int, Decimal)) and not isinstance(v, bool):
                        num_val = Decimal(str(v))
                        verified_ids.add((r_table, matched_col, "=", num_val))
                        for tbl_name, tbl_meta in schema.items():
                            for fk in tbl_meta.get("foreign_keys") or []:
                                if str(fk.get("table") or "").casefold() == r_table.casefold() and str(fk.get("to") or "").casefold() == matched_col.casefold():
                                    verified_ids.add((tbl_name, fk["from"], "=", num_val))
                        for fk in schema[r_table].get("foreign_keys") or []:
                            if str(fk.get("from") or "").casefold() == matched_col.casefold() and fk.get("table") in schema:
                                verified_ids.add((fk["table"], fk["to"], "=", num_val))
    if error := _invented_id_filter(conditions, schema, [request, *(state.get("clarifications") or [])],
                                    prior_conditions | verified_ids):
        return error
    relationship_pairs = {
        (link["entity_table"].casefold(), link["entity_column"].casefold(),
         link["fact_table"].casefold(), link["fact_column"].casefold())
        # Required joins are verified join paths too (evidence.py merges both
        # lists): a planner encoding the join itself as a predicate
        # (orders.product_id = 'products.id') must not be read as a literal filter.
        for link in [*(step.get('metric_relationships') or []), *(step.get('required_joins') or []),
                     *absence_links.values()]
    }
    relationship_pairs |= {(fact, fact_col, entity, entity_col)
                           for entity, entity_col, fact, fact_col in relationship_pairs}
    # Declared FK pairs among the tables this draft actually scopes are
    # verified joins too: a planner may encode both endpoints as predicates
    # while required_joins lists only the metric path (cand16 03/R2:
    # orders.customer_id = 'customers.id' absent from required_joins).
    _scoped = {name.casefold() for name in result_tables(root, schema)}
    for _child_table, _meta in schema.items():
        if _child_table.casefold() not in _scoped:
            continue
        for _fk in _meta.get("foreign_keys") or []:
            _parent_table = str(_fk.get("table") or "")
            _pair = (_child_table.casefold(), str(_fk.get("from") or "").casefold(),
                     _parent_table.casefold(), str(_fk.get("to") or "").casefold())
            if _pair[1] and _pair[3] and _parent_table.casefold() in _scoped:
                relationship_pairs.add(_pair)
                relationship_pairs.add((_pair[2], _pair[3], _pair[0], _pair[1]))
    requests_ratio = any(re.search(r"\b(?:percent(?:age)?|proportion|share|ratio)\b|%\s+of\b", txt, re.I) for txt in shape_requests)

    def _disjunctive_col_values(target_table: str, target_col: str) -> set[str]:
        def _col_match(expr_node):
            cur = expr_node.unnest() if expr_node is not None else None
            while isinstance(cur, (exp.Lower, exp.Upper)):
                cur = cur.this.unnest() if cur.this is not None else None
            if not isinstance(cur, exp.Column):
                return False
            for sc in _used_query_scopes(root, set()):
                owner = column_owner(sc, cur, schema)
                if owner and (owner[0].casefold(), owner[1].casefold()) == (target_table.casefold(), target_col.casefold()):
                    return True
            return False

        def _or_literals(branch) -> set[str] | None:
            b = branch.unnest() if branch is not None else None
            if isinstance(b, (exp.EQ, exp.Like, exp.ILike)) and not b.args.get("negate"):
                lit = _sql_literal(b.expression)
                if lit is not None and _col_match(b.this):
                    return {str(lit).casefold()}
            if isinstance(b, exp.In) and not b.args.get("query") and _col_match(b.this):
                vals = {_sql_literal(it) for it in b.expressions or ()}
                if None not in vals:
                    return {str(v).casefold() for v in vals}
            return None

        found_vals: set[str] = set()
        for sc in _used_query_scopes(root, set()):
            sources = [sc.expression.args.get("where")]
            for j in sc.expression.args.get("joins") or []:
                if not j.side:
                    sources.append(j.args.get("on"))
            for src_clause in sources:
                raw_expr = getattr(src_clause, "this", src_clause)
                for conj in _conjuncts(raw_expr):
                    c = conj.unnest()
                    if isinstance(c, exp.In) and not c.args.get("query") and _col_match(c.this):
                        vals = {_sql_literal(it) for it in c.expressions or ()}
                        if vals and None not in vals:
                            found_vals |= {str(v).casefold() for v in vals}
                    elif isinstance(c, exp.Or):
                        arm_vals = [_or_literals(arm) for arm in c.flatten()]
                        if arm_vals and all(av is not None for av in arm_vals):
                            for av in arm_vals:
                                found_vals |= av
        return found_vals

    multi_col_counts: dict[tuple[str, str], int] = {}
    for p_tbl, p_col, p_op, _ in predicates:
        if (p_tbl, p_col, p_op, _) not in requested_filters and p_op in {"=", "like"}:
            multi_col_counts[(p_tbl, p_col)] = multi_col_counts.get((p_tbl, p_col), 0) + 1

    for table, column, op, value in sorted(predicates, key=str):
        predicate = (table, column, op, value)
        if predicate not in requested_filters and _self_join_comparison(root, schema, predicate):
            continue
        # A planner may encode the entity-to-fact join itself as a predicate whose
        # value names the other endpoint ("ratings.movieId"), not a literal to
        # filter by. The join is verified through the metric relationship instead.
        if predicate not in requested_filters and op == "=" and isinstance(value, str) and "." in value:
            other_table, _, other_column = value.partition(".")
            if (table.casefold(), column.casefold(), other_table.casefold(), other_column.casefold()) in relationship_pairs:
                continue
        is_non_null_sentinel = (
            op == "not_null"
            or (op == "!=" and isinstance(value, str)
                and (value.strip().casefold() == "null" or (value == "" and _is_numeric_col(schema, table, column))))
        )
        aliases = _observed_aliases(value, table, column, state) if op == "=" and isinstance(value, str) else set()
        available = absent_filters.get(table, conditions | optional_filters)
        candidates = {(table, column, op, expected) for expected in {value, *aliases}}
        if op in {"=", "!=", "<", "<=", ">", ">="} and isinstance(value, str) and _is_numeric_col(schema, table, column):
            try:
                candidates.add((table, column, op, Decimal(value.strip())))
            except InvalidOperation:
                pass
        if is_non_null_sentinel:
            candidates.add((table, column, "not_null", ""))
        if op == "like" and isinstance(value, str) and "%" not in value and "_" not in value:
            candidates |= {(table, column, "=", _value(expected)) for expected in {value, *aliases}}
        if not step.get("include_unmatched") and table not in absent_filters:
            # A declared FK filter (either child FK or parent PK) satisfies its joined counterpart
            # when SQL joins/filters through the FK edge without left-outer null extension.
            unmatched_left = {
                join.this.alias_or_name for scope in scopes for join in (scope.expression.args.get("joins") or [])
                if join.side == "LEFT"
            }
            for eq_tbl, eq_meta in schema.items():
                if eq_tbl == table or eq_tbl in unmatched_left:
                    continue
                for fk in eq_meta.get("foreign_keys") or []:
                    if str(fk.get("table") or "").casefold() == table.casefold() and str(fk.get("to") or "").casefold() == column.casefold():
                        candidates |= {(eq_tbl, fk["from"], c_op, c_val) for _, _, c_op, c_val in list(candidates)}
            tbl_meta = schema.get(table) or {}
            for fk in tbl_meta.get("foreign_keys") or []:
                parent_tbl = fk.get("table")
                parent_col = fk.get("to")
                if (parent_tbl and parent_col and parent_tbl != table and parent_tbl not in unmatched_left
                        and str(fk.get("from") or "").casefold() == column.casefold()
                        and (table.casefold(), column.casefold(), str(parent_tbl).casefold(), str(parent_col).casefold()) in relationship_pairs):
                    candidates |= {(parent_tbl, parent_col, c_op, c_val) for _, _, c_op, c_val in list(candidates)}
        if candidates & available:
            continue
        if table != entity and table not in absent_filters and any(
            _projection_aggregates(root, schema, predicate=predicate, by_expression=by_expression)
            for predicate in candidates
        ):
            continue
        if requests_ratio and table not in absent_filters and _conditional_ratio_predicate_ok(
            root, schema, candidates, by_expression
        ):
            continue
        if (len(metrics) >= 2 or len(step.get("aggregates") or []) >= 2) and table not in absent_filters and _conditional_metric_predicate_ok(
            root, schema, candidates, by_expression
        ):
            continue
        if (
            predicate not in requested_filters
            and table not in absent_filters
            and op in {"=", "like"}
            and multi_col_counts.get((table, column), 0) >= 2
        ):
            dis_vals = _disjunctive_col_values(table, column)
            if dis_vals and any(str(exp_v).casefold() in dis_vals for _, _, _, exp_v in candidates):
                continue
        if is_non_null_sentinel:
            return f"SQL must apply the required filter `{table}.{column} IS NOT NULL` to the result."
        spec_exact = next(
            (
                str(f.get("value"))
                for f in (step.get("filters") or [])
                if isinstance(f, dict)
                and str((f.get("column") or {}).get("table") or "").casefold() == table.casefold()
                and str((f.get("column") or {}).get("column") or "").casefold() == column.casefold()
                and str(f.get("operator") or "") == op
                and isinstance(f.get("value"), str)
                and str(f.get("value")).casefold() == (value.casefold() if isinstance(value, str) else "")
            ),
            None,
        )
        display_val = spec_exact if spec_exact is not None else value
        literal = repr(display_val) if isinstance(display_val, str) else str(display_val)
        message = f"SQL must apply the required filter on {table}.{column} ({op} {literal}) to the result."
        if op == "=" and isinstance(value, str):
            tried = sorted({v for t, c, operator, v in available
                            if (t, c, operator) == (table, column, "=") and isinstance(v, str) and v != value})
            if tried:
                return FilterMismatch(message + f" SQL compared against {tried[0][:80]!r}.",
                                      table, column, display_val, tried[0][:80])
        return message
    if metrics:
        actual = _projection_aggregates(root, schema)
        if negative_total:
            actual.add(("SUM", *negative_total, False))
        if winner:
            actual.add((*winner[1], False))
        allow_ratio_metric = requests_ratio and not re.search(
            r"\b(?:and|plus|with|as well as)\s+(?:the\s+)?(?:total|count|number|sum)\b", request, re.I
        )
        having_counts = {
            ((item.get("column") or {}).get("table"), (item.get("column") or {}).get("column"))
            for item in step.get("having") or []
            if isinstance(item, dict) and item.get("aggregate") in {"COUNT", "COUNT_DISTINCT"}
            and item.get("operator") in {">", ">=", "<", "<=", "="} and isinstance(item.get("column"), dict)
        }
        order_counts = {(o[1], o[2]) for o in ordering if o[0] == "COUNT"}
        has_other_metric = any(m[0] != "COUNT" for m in metrics)
        user_asked_count = bool(re.search(r"\b(?:count|counts|how many|number of|\w+_count)\b", request, re.I))
        for function, table, column, distinct in sorted(metrics, key=str):
            fk_match = False
            if function == "COUNT" and not step.get("include_unmatched"):
                all_links = [*links, *(step.get("required_joins") or [])]
                used_tbls = result_tables(root, schema)
                for lnk in all_links:
                    if (
                        isinstance(lnk, dict)
                        and lnk.get("entity_table") == table
                        and lnk.get("entity_column") == column
                        and (lnk.get("source") == "declared_fk" or lnk.get("coverage") in {"declared", "complete"})
                        and lnk.get("entity_table") not in used_tbls
                        and lnk.get("fact_table") in used_tbls
                    ):
                        f_tbl, f_col = lnk["fact_table"], lnk["fact_column"]
                        if any((function, f_tbl, f_col, mode) in actual for mode in (False, True) if distinct is None or distinct == mode):
                            fk_match = True
                            break
            if fk_match:
                continue
            if not any((function, table, column, mode) in actual for mode in (False, True) if distinct is None or distinct == mode):
                if allow_ratio_metric and function in {"COUNT", "SUM"} and _has_conditional_ratio_projection(
                    root, schema, table, by_expression
                ):
                    continue
                if function == "SUM" and column != "*" and _has_conditional_sum_projection(
                    root, schema, table, column, by_expression
                ):
                    continue
                if (
                    function == "COUNT"
                    and distinct in (None, False)
                    and column != "*"
                    and ("COUNT", table, "*", False) in actual
                    and (table == entity or len(result_tables(root, schema)) == 1)
                    and (table, column) in _entity_identity(schema, table, [*links, *(step.get("required_joins") or []), *(step.get("absence_relationships") or [])])
                ):
                    continue
                if (
                    function == "COUNT"
                    and distinct is True
                    and column != "*"
                    and not re.search(r"\bdistinct\b", request, re.I)
                    and (
                        ("COUNT", table, column, False) in actual
                        or (("COUNT", table, "*", False) in actual and _column_not_null(schema, (table, column)))
                    )
                    and _count_unique_per_group(root, schema, table, column, [*links, *(step.get("required_joins") or []), *(step.get("absence_relationships") or [])])
                ):
                    continue
                if (function == "COUNT" and not user_asked_count
                        and not requests_fact_count(request, table) and (table, column) not in order_counts
                        and (has_other_metric or not groups or table != entity)
                        and ((table, column) in having_counts or any(ht == table for ht, _ in having_counts))):
                    continue
                agg_desc = f"COUNT(DISTINCT {table}.{column})" if (function == "COUNT" and distinct) else f"{function} of {table}.{column}"
                return f"SQL must return the requested {agg_desc}."
        for alternative in step.get("alternative_definition_aggregates") or []:
            target = (alternative["function"], alternative["table"], alternative["column"])
            if any(candidate[:3] == target and (alternative.get("distinct") is None or alternative["distinct"] == candidate[3])
                   for candidate in actual):
                return f"SQL includes the competing {target[0]} of {target[1]}.{target[2]}. Return the selected business definition."
    # A directly named category before an entity can contradict a single text equality on that entity.
    # General field meanings, coded flags, and multiple possible category fields still need the planner.
    if entity and len(state.get("plan") or []) <= 1 and entity_names:
        names = "|".join(re.escape(name) for name in sorted(entity_names, key=len, reverse=True))
        qualifiers = {match.lower() for match in re.findall(rf"\b([\w-]+)\s+(?:{names})\b", request, re.I)}
        qualifiers -= QUALIFIER_SKIP
        string_equalities = {(column, value) for table, column, op, value in conditions if table == entity and op == "=" and isinstance(value, str)}
        if len(qualifiers) == len(string_equalities) == 1:
            qualifier = next(iter(qualifiers))
            column, value = next(iter(string_equalities))
            stated_phrase = re.search(rf"(?<!\w){re.escape(value)}\s+(?:{names}|{re.escape(column)})\b", request, re.I)
            if ((entity, column, "=", value) not in requested_filters and not stated_phrase and qualifier != value
                    and value not in _observed_aliases(qualifier, entity, column, state)):
                _all_filters = [
                    *(step.get("filters") or []),
                    *((state.get("spec") or {}).get("filters") or []),
                    *((state.get("read_contract") or {}).get("filters") or []),
                ]
                spec_exact = next(
                    (
                        str(f.get("value"))
                        for f in _all_filters
                        if isinstance(f, dict)
                        and str((f.get("column") or {}).get("table") or "").casefold() == entity.casefold()
                        and str((f.get("column") or {}).get("column") or "").casefold() == column.casefold()
                        and str(f.get("operator") or "") == "="
                        and isinstance(f.get("value"), str)
                    ),
                    None,
                )
                if spec_exact is not None and spec_exact.casefold() == value:
                    # Check exact SQL literal casing (SQLite/DuckDB string equality is case-sensitive by default).
                    raw_lits = set()
                    case_folded_eq = False
                    for scope in scopes:
                        for cmp_node in scope.expression.find_all(exp.EQ):
                            lhs_raw = cmp_node.this.unnest()
                            rhs_raw = cmp_node.expression.unnest()
                            lhs = _sql_operand(lhs_raw)
                            rhs = _sql_operand(rhs_raw)
                            if (isinstance(lhs, exp.Column) and column_owner(scope, lhs, schema) == (entity, column)
                                    and isinstance(rhs, exp.Literal) and rhs.is_string):
                                raw_lits.add(str(rhs.this))
                                if isinstance(lhs_raw, (exp.Lower, exp.Upper)) and isinstance(rhs_raw, (exp.Lower, exp.Upper)):
                                    case_folded_eq = True
                            elif (isinstance(rhs, exp.Column) and column_owner(scope, rhs, schema) == (entity, column)
                                  and isinstance(lhs, exp.Literal) and lhs.is_string):
                                raw_lits.add(str(lhs.this))
                                if isinstance(lhs_raw, (exp.Lower, exp.Upper)) and isinstance(rhs_raw, (exp.Lower, exp.Upper)):
                                    case_folded_eq = True
                    if spec_exact in raw_lits or (case_folded_eq and any(lit.casefold() == value for lit in raw_lits)):
                        return None
                    tried_raw = next((lit for lit in sorted(raw_lits) if lit.casefold() == value), value)
                    return FilterMismatch(
                        f"SQL filters {entity}.{column} to {tried_raw!r}, but the stored value uses exact spelling "
                        f"{spec_exact!r} (string comparisons are case-sensitive).",
                        entity, column, spec_exact, tried_raw,
                    )
                req_target = spec_exact or qualifier
                return FilterMismatch(
                    f"SQL filters {entity}.{column} to {value!r}, but the request says {qualifier!r}. "
                    "Use the requested category or verify its stored value.",
                    entity, column, req_target, value,
                )
    return None
