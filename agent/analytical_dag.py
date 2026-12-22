"""Typed Analytical Dependency DAG compiler enforcing grain/anti-fanout invariants by construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import sqlglot

from agent.intent_ir import IntentIR


class PlanError(ValueError):
    """Raised at DAG construction time when an analytical plan violates grain, role, or grounding invariants."""


@dataclass(frozen=True)
class TableMeta:
    name: str
    columns: dict[str, str]  # column_name -> role: identifier|key|metric|dimension|time|text|flag|other
    pk: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForeignKeyProof:
    child: str
    child_col: str
    parent: str
    parent_col: str
    source: Literal["declared_fk", "verified_unique"] = "declared_fk"


@dataclass
class DagSchema:
    tables: dict[str, TableMeta]
    fks: list[ForeignKeyProof] = field(default_factory=list)
    observed: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    def role(self, table: str, column: str) -> str:
        t = self.tables.get(table)
        if t is None or column not in t.columns:
            raise PlanError(f"Unknown column {table}.{column}")
        return t.columns[column]

    def fk(self, child: str, parent: str) -> ForeignKeyProof | None:
        for edge in self.fks:
            if edge.child.casefold() == child.casefold() and edge.parent.casefold() == parent.casefold():
                return edge
        return None

    def edges(self, child: str, parent: str) -> list[ForeignKeyProof]:
        return [
            edge for edge in self.fks
            if edge.child.casefold() == child.casefold() and edge.parent.casefold() == parent.casefold()
        ]


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _lit(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


@dataclass(frozen=True)
class Scan:
    schema: DagSchema
    table: str

    def __post_init__(self) -> None:
        if self.table not in self.schema.tables:
            raise PlanError(f"Unknown table {self.table!r}")

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return tuple((self.table, c) for c in self.schema.tables[self.table].pk)

    @property
    def cols(self) -> set[tuple[str, str]]:
        return {(self.table, c) for c in self.schema.tables[self.table].columns}


@dataclass(frozen=True)
class DeduplicateByKey:
    """Project distinct key pairs from a multi-role association before joining to preserve contribution grain."""
    schema: DagSchema
    table: str
    key_cols: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.table not in self.schema.tables:
            raise PlanError(f"Unknown table {self.table!r}")
        if not self.key_cols or any(c not in self.schema.tables[self.table].columns for c in self.key_cols):
            raise PlanError(f"Invalid deduplication key {self.key_cols!r} on {self.table}")

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return tuple((self.table, c) for c in self.key_cols)

    @property
    def cols(self) -> set[tuple[str, str]]:
        return {(self.table, c) for c in self.key_cols}


@dataclass(frozen=True)
class Filter:
    src: Any
    table: str
    column: str
    op: Literal["=", "!=", ">", ">=", "<", "<=", "IN", "NOT IN", "IS NULL", "IS NOT NULL"]
    value: Any = None

    def __post_init__(self) -> None:
        s: DagSchema = self.src.schema
        role = s.role(self.table, self.column)
        if self.op not in {"IS NULL", "IS NOT NULL"}:
            vals = list(self.value) if isinstance(self.value, (list, tuple)) else [self.value]
            for v in vals:
                if role == "metric" and not isinstance(v, (int, float)):
                    raise PlanError(f"Non-numeric literal {v!r} for metric column {self.table}.{self.column}")
                if isinstance(v, str) and v in s.tables[self.table].columns:
                    seen = s.observed.get((self.table, self.column))
                    if role == "metric" or (seen is not None and v not in seen):
                        raise PlanError(f"Literal {v!r} matches column name on {self.table}.{self.column}")
                if role in {"dimension", "text"} and isinstance(v, str):
                    seen = s.observed.get((self.table, self.column))
                    if seen is not None and v not in seen and v.casefold() not in {x.casefold() for x in seen}:
                        raise PlanError(f"Unobserved value {v!r} for {self.table}.{self.column}")

    @property
    def schema(self) -> DagSchema:
        return self.src.schema

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return self.src.grain

    @property
    def cols(self) -> set[tuple[str, str]]:
        return self.src.cols


@dataclass(frozen=True)
class SemiOrAntiJoin:
    left: Any
    right: Scan | Filter
    kind: Literal["SEMI", "ANTI"]
    left_table: str
    left_col: str
    right_table: str
    right_col: str

    def __post_init__(self) -> None:
        self.left.schema.role(self.left_table, self.left_col)
        self.right.schema.role(self.right_table, self.right_col)

    @property
    def schema(self) -> DagSchema:
        return self.left.schema

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return self.left.grain

    @property
    def cols(self) -> set[tuple[str, str]]:
        return self.left.cols


@dataclass(frozen=True)
class KeyPreservingJoin:
    """Join child -> parent along a verified many-to-one FK only; prevents fan-out by construction."""
    left: Any
    child: str
    parent: str
    join_kind: Literal["INNER", "LEFT"] = "INNER"

    def __post_init__(self) -> None:
        if self.left.schema.fk(self.child, self.parent) is None:
            raise PlanError(
                f"Fan-out blocked: no verified many-to-one FK {self.child}->{self.parent}; pre-aggregate first."
            )
        if self.left.grain and not set(self.left.grain) <= self.left.cols:
            raise PlanError("Left input grain columns are not reachable from source.")

    @property
    def schema(self) -> DagSchema:
        return self.left.schema

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return self.left.grain

    @property
    def cols(self) -> set[tuple[str, str]]:
        return self.left.cols | {(self.parent, c) for c in self.schema.tables[self.parent].columns}


@dataclass(frozen=True)
class DagMeasure:
    alias: str
    agg: Literal["count", "count_distinct", "sum", "avg", "min", "max"]
    table: str | None = None
    column: str | None = None
    projected: bool = True


@dataclass(frozen=True)
class AggregateToGrain:
    src: Any
    by: tuple[tuple[str, str], ...]
    measures: tuple[DagMeasure, ...]
    having: tuple[tuple[str, str, int | float], ...] = ()  # (measure_alias_or_expr, op, threshold)

    def __post_init__(self) -> None:
        s: DagSchema = self.src.schema
        for m in self.measures:
            if m.agg in {"sum", "avg"}:
                if not m.table or not m.column:
                    raise PlanError(f"{m.agg} requires a concrete column")
                role = s.role(m.table, m.column)
                if role != "metric":
                    raise PlanError(f"{m.agg}({m.table}.{m.column}) over {role!r} column is forbidden (R3)")
        if not set(self.by) <= self.src.cols:
            raise PlanError(f"Group-by keys {self.by} not reachable from source columns")

    @property
    def schema(self) -> DagSchema:
        return self.src.schema

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return self.by

    @property
    def cols(self) -> set[tuple[str, str]]:
        return set(self.by) | {("_agg", m.alias) for m in self.measures}


@dataclass(frozen=True)
class RankCutoff:
    src: AggregateToGrain
    by_measure: str
    direction: Literal["asc", "desc"] = "desc"
    k: int = 10
    ties: Literal["all_ties", "exact_limit", "deterministic_one"] = "exact_limit"
    secondary_order: tuple[tuple[str, Literal["ASC", "DESC"]], ...] = ()
    hidden_order_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        group_columns = {c for _, c in self.src.by}
        valid = {m.alias for m in self.src.measures} | group_columns
        if self.by_measure not in valid:
            raise PlanError(f"RankCutoff sort key {self.by_measure!r} not in aggregated columns {sorted(valid)}")
        if self.k < 1:
            raise PlanError("RankCutoff k must be >= 1")
        if any(column not in valid or direction not in {"ASC", "DESC"} for column, direction in self.secondary_order):
            raise PlanError("Secondary rank keys must refer to known grouped columns and sort directions.")
        if not set(self.hidden_order_keys) <= group_columns:
            raise PlanError("Hidden rank keys must refer to grouped columns.")

    @property
    def schema(self) -> DagSchema:
        return self.src.schema

    @property
    def grain(self) -> tuple[tuple[str, str], ...]:
        return self.src.grain

    @property
    def cols(self) -> set[tuple[str, str]]:
        return self.src.cols - {key for key in self.src.by if key[1] in self.hidden_order_keys}


def _render_from_where(node: Any) -> tuple[str, list[str]]:
    if isinstance(node, Scan):
        return _q(node.table), []
    if isinstance(node, DeduplicateByKey):
        cols = ", ".join(_q(c) for c in node.key_cols)
        return f"(SELECT DISTINCT {cols} FROM {_q(node.table)}) AS {_q(node.table)}", []
    if isinstance(node, Filter):
        frm, where = _render_from_where(node.src)
        col = f"{_q(node.table)}.{_q(node.column)}"
        if node.op in {"IS NULL", "IS NOT NULL"}:
            cond = f"{col} {node.op}"
        elif node.op in {"IN", "NOT IN"}:
            items = ", ".join(_lit(v) for v in (node.value or ()))
            cond = f"{col} {node.op} ({items})"
        else:
            cond = f"{col} {node.op} {_lit(node.value)}"
        return frm, [*where, cond]
    if isinstance(node, SemiOrAntiJoin):
        frm, where = _render_from_where(node.left)
        r_frm, r_where = _render_from_where(node.right)
        op = "EXISTS" if node.kind == "SEMI" else "NOT EXISTS"
        corr = f"{_q(node.right_table)}.{_q(node.right_col)} = {_q(node.left_table)}.{_q(node.left_col)}"
        sub_where = " AND ".join([corr, *r_where])
        return frm, [*where, f"{op} (SELECT 1 FROM {r_frm} WHERE {sub_where})"]
    if isinstance(node, KeyPreservingJoin):
        frm, where = _render_from_where(node.left)
        fk = node.schema.fk(node.child, node.parent)
        assert fk is not None
        join_sql = (
            f"{frm} {node.join_kind} JOIN {_q(node.parent)} "
            f"ON {_q(fk.child)}.{_q(fk.child_col)} = {_q(fk.parent)}.{_q(fk.parent_col)}"
        )
        return join_sql, where
    raise PlanError(f"Unsupported relational input node: {type(node).__name__}")


def _agg_sql(m: DagMeasure) -> str:
    arg = "*" if m.agg == "count" and not m.column else f"{_q(m.table or '')}.{_q(m.column or '')}"
    templates = {
        "count": "COUNT({})",
        "count_distinct": "COUNT(DISTINCT {})",
        "sum": "SUM({})",
        "avg": "AVG({})",
        "min": "MIN({})",
        "max": "MAX({})",
    }
    return templates[m.agg].format(arg)


@dataclass(frozen=True)
class RankedExpansion:
    """Rank winners at primary entity grain in a CTE before LEFT-joining multi-row association labels."""

    top_k: RankCutoff
    top_alias: str
    expansion_joins: tuple[tuple[str, str, str, str, str], ...]  # (alias, table, left_alias, left_col, right_col)
    select_cols: tuple[tuple[str, str, str], ...]  # (alias, column, output_alias)

    @property
    def schema(self) -> DagSchema:
        return self.top_k.schema


def compile_dag_sql(
    node: AggregateToGrain | RankCutoff | RankedExpansion,
    *,
    dialect: Literal["sqlite", "duckdb"] = "sqlite",
) -> str:
    """Compile a validated DAG into canonical alias-ordered SQL compatible with both SQLite and DuckDB."""
    if isinstance(node, RankedExpansion):
        cte_sql = compile_dag_sql(node.top_k, dialect=dialect)
        joins = [
            f"LEFT JOIN {_q(tbl)} AS {_q(al)} ON {_q(l_al)}.{_q(l_col)} = {_q(al)}.{_q(r_col)}"
            for al, tbl, l_al, l_col, r_col in node.expansion_joins
        ]
        sel = ", ".join(f"{_q(al)}.{_q(col)} AS {_q(out)}" for al, col, out in node.select_cols)
        order_col = f"{_q(node.top_alias)}.{_q(node.top_k.by_measure)}"
        direction = "DESC" if node.top_k.direction == "desc" else "ASC"
        raw = (
            f"WITH {_q(node.top_alias)} AS ({cte_sql}) "
            f"SELECT {sel} FROM {_q(node.top_alias)} {' '.join(joins)} "
            f"ORDER BY {order_col} {direction}"
        )
        return sqlglot.transpile(raw, read="sqlite", write=dialect)[0]

    if isinstance(node, RankCutoff):
        agg_sql = compile_dag_sql(node.src, dialect=dialect)
        direction = "DESC" if node.direction == "desc" else "ASC"
        secondary = node.secondary_order or tuple((column, "ASC") for _, column in node.src.by)
        tie_breakers = ", ".join(f"{_q(column)} {direction}" for column, direction in secondary)
        order_expr = f"{_q(node.by_measure)} {direction} NULLS LAST"
        projection = "*"
        if node.hidden_order_keys:
            columns = [c for _, c in node.src.by if c not in node.hidden_order_keys]
            columns.extend(m.alias for m in node.src.measures if m.projected)
            projection = ", ".join(map(_q, columns))
        if node.ties == "all_ties":
            raw = (
                f"SELECT {projection} FROM ("
                f"SELECT a.*, RANK() OVER (ORDER BY {order_expr}) AS _rk FROM ({agg_sql}) AS a"
                f") AS ranked WHERE _rk <= {int(node.k)} ORDER BY _rk ASC"
                + (f", {tie_breakers}" if tie_breakers else "")
            )
        elif node.ties == "deterministic_one" and tie_breakers:
            raw = f"SELECT {projection} FROM ({agg_sql}) AS a ORDER BY {order_expr}, {tie_breakers} LIMIT {int(node.k)}"
        else:
            raw = f"SELECT {projection} FROM ({agg_sql}) AS a ORDER BY {order_expr} LIMIT {int(node.k)}"
        return sqlglot.transpile(raw, read="sqlite", write=dialect)[0]

    if isinstance(node, AggregateToGrain):
        frm, where = _render_from_where(node.src)
        sel = [f"{_q(t)}.{_q(c)} AS {_q(c)}" for t, c in node.by]
        alias_to_expr: dict[str, str] = {}
        for m in node.measures:
            expr = _agg_sql(m)
            alias_to_expr[m.alias] = expr
            if m.projected:
                sel.append(f"{expr} AS {_q(m.alias)}")
        where_clause = f" WHERE {' AND '.join(where)}" if where else ""
        group_clause = f" GROUP BY {', '.join(f'{_q(t)}.{_q(c)}' for t, c in node.by)}" if node.by else ""
        having_parts = []
        for target, op, threshold in node.having:
            lhs = alias_to_expr.get(target, target)
            having_parts.append(f"{lhs} {op} {_lit(threshold)}")
        having_clause = f" HAVING {' AND '.join(having_parts)}" if having_parts else ""
        raw = f"SELECT {', '.join(sel)} FROM {frm}{where_clause}{group_clause}{having_clause}"
        return sqlglot.transpile(raw, read="sqlite", write=dialect)[0]

    raise PlanError("DAG root must be AggregateToGrain or RankCutoff")


def compile_grouped_rank(ir: IntentIR, schema: DagSchema, *,
                         secondary_order: tuple[tuple[str, Literal["ASC", "DESC"]], ...] = (),
                         hidden_order_keys: tuple[str, ...] = ()) -> str:
    """Rank one fact's aggregates per entity; sibling filters use EXISTS, never a join."""
    if (ir.act != "read" or ir.inclusion_policy != "matched_only" or ir.time_window
            or not ir.rank or not ir.rank.limit or not ir.grain_columns or not ir.measures):
        raise PlanError("Unsupported grouped ranking.")
    metrics = (*ir.measures, *(item.metric for item in ir.having))
    if any(not m.column or m.agg in {"NONE", "RATIO", "MEDIAN", "STDDEV"} or m.formula_ast for m in metrics):
        raise PlanError("Expected direct aggregates on a single fact.")
    facts = {m.column.table for m in metrics}
    if len(facts) != 1:
        raise PlanError("Independent facts must be aggregated separately.")
    fact, = facts
    entity = ir.entity_table
    node = Scan(schema, fact)
    if fact != entity:
        node = KeyPreservingJoin(node, fact, entity)
    related_filters = {}
    for flt in ir.filters:
        col = flt.column
        if flt.negated or flt.op not in {"=", "!=", ">", ">=", "<", "<="} or len(flt.values) != 1:
            raise PlanError("Unsupported predicate in grouped ranking.")
        value = flt.values[0].value
        if (col.table, col.column) in node.cols:
            node = Filter(node, col.table, col.column, flt.op, value)
        else:
            branch = related_filters.get(col.table) or Scan(schema, col.table)
            related_filters[col.table] = Filter(branch, col.table, col.column, flt.op, value)
    for table, branch in related_filters.items():
        link = schema.fk(table, entity)
        if link is None:
            raise PlanError("No verified relationship for grouped eligibility filter.")
        node = SemiOrAntiJoin(node, branch, "SEMI", entity, link.parent_col, table, link.child_col)

    by = tuple((c.table, c.column) for c in ir.grain_columns)
    aliases = [*(c for _, c in by), *(m.alias for m in metrics)]
    if len(set(map(str.casefold, aliases))) != len(aliases):
        raise PlanError("Column labels in a grouped ranking must be distinct.")
    for m in metrics:
        col = m.column
        if not (m.agg == "COUNT" and col.column == "*") and (col.table, col.column) not in node.cols:
            raise PlanError("Aggregate column is outside the fact input.")
    measures = tuple(DagMeasure(m.alias, m.agg.lower(), m.column.table,
                                None if m.column.column == "*" else m.column.column, m.projected) for m in metrics)
    having = tuple((item.metric.alias, item.op, item.threshold) for item in ir.having)
    grouped = AggregateToGrain(node, by, measures, having)
    return compile_dag_sql(RankCutoff(grouped, ir.rank.by_alias, ir.rank.direction.lower(), ir.rank.limit, ir.rank.ties,
                                      secondary_order=secondary_order, hidden_order_keys=hidden_order_keys))
