"""Zero-LLM query-shape detectors for conversational schema, relationship, sample, and distinct-value lookups."""

from __future__ import annotations

import re
from typing import Any

from agent.evidence import resolve_table_name

_DISQUALIFY_FILTERS_RE = re.compile(
    r"\b(?:where|having|group\s+by|order\s+by|sort\w*|rank\w*|average|avg|sum|total|count|min|max|"
    r"filter\w*|whose|excluding|without|at\s+least|at\s+most|greater|more\s+than|less\s+than|"
    r"between|after|before|since|during|top\s+\d+|highest|lowest|largest|smallest|only)\b",
    re.I,
)

_DISQUALIFY_TOP_N_RE = re.compile(
    r"\b(?:where|having|group\s+by|average|avg|sum|total|count|distinct|unique|"
    r"filter\w*|whose|excluding|without|at\s+least|at\s+most|greater|more\s+than|"
    r"less\s+than|between|after|before|since|during|each|per|joined|with\s+their|"
    r"only|in\s+\d{4})\b|[=<>!]",
    re.I,
)

_SIMPLE_TOP_N_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:give|show|list|find|return|fetch|display|get)\s+(?:me\s+)?)?"
    r"(?:the\s+)?(?P<kind>top|bottom|highest|lowest|largest|smallest)\s+"
    r"(?P<limit>\d+)\s+(?:rows?\s+(?:of|from|in)\s+|entries\s+(?:of|from|in)\s+)?"
    r"(?:the\s+)?(?:table\s+)?[`\"']?(?P<table>[A-Za-z_]\w*)[`\"']?(?:\s+table)?"
    r"\s+(?:ordered\s+|sorted\s+)?by\s+(?:the\s+)?(?:column\s+)?[`\"']?(?P<col>[A-Za-z_]\w*)[`\"']?"
    r"(?:\s+(?P<dir>asc|ascending|desc|descending))?\s*[.?!]*\s*$",
    re.I,
)

_COL_EXPLAIN_RE = re.compile(
    r"^\s*(?:please\s+)?(?:explain|describe|tell\s+(?:me\s+)?about|what\s+(?:is|does))\s+"
    r"(?:(?:the\s+)?column\s+[`\"']?(?P<col>[A-Za-z_]\w*)[`\"']?"
    r"(?:\s+(?:mean\s+)?(?:in|of|from|on)\s+(?:the\s+)?(?:table\s+)?[`\"']?(?P<table>[A-Za-z_]\w*)[`\"']?(?:\s+table)?)?"
    r"|[`\"']?(?P<qtable>[A-Za-z_]\w*)\.(?P<qcol>[A-Za-z_]\w*)[`\"']?)\s*[.?!]*\s*$",
    re.I,
)

_REL_EXPLAIN_RE = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"how\s+(?:are|do)\s+(?:the\s+)?(?:tables?\s+)?[`\"']?(?P<a>[A-Za-z_]\w*)[`\"']?\s+and\s+"
    r"(?:the\s+)?[`\"']?(?P<b>[A-Za-z_]\w*)[`\"']?\s+(?:connect\w*|relat\w*|link\w*|join\w*)(?:\s+to\s+each\s+other)?"
    r"|how\s+(?:does|do)\s+(?:the\s+)?[`\"']?(?P<a2>[A-Za-z_]\w*)[`\"']?\s+"
    r"(?:connect|relate|link|join)\s+(?:to|with)\s+(?:the\s+)?[`\"']?(?P<b2>[A-Za-z_]\w*)[`\"']?"
    r"|(?:explain|describe|what\s+is)\s+(?:the\s+)?(?:fk|foreign\s+key\s+)?relationship\s+between\s+"
    r"(?:the\s+)?[`\"']?(?P<a3>[A-Za-z_]\w*)[`\"']?\s+and\s+(?:the\s+)?[`\"']?(?P<b3>[A-Za-z_]\w*)[`\"']?"
    r")\s*[.?!]*\s*$",
    re.I,
)

_SAMPLE_ROWS_RE = re.compile(
    r"^\s*(?:please\s+)?(?:give(?:\s+me)?|show(?:\s+me)?|return|display|fetch|preview|list|sample)\s+"
    r"(?:(?:the\s+)?(?:first|top)\s+)?(?:(?P<limit>\d+)\s+)?(?:sample|example|preview)?\s*rows?\s+"
    r"(?:of|from|in)\s+(?:the\s+)?(?:table\s+)?[`\"']?(?P<table>[A-Za-z_]\w*)[`\"']?(?:\s+table)?\s*[.?!]*\s*$"
    r"|^\s*(?:please\s+)?preview\s+(?:the\s+)?(?:table\s+)?[`\"']?(?P<ptable>[A-Za-z_]\w*)[`\"']?(?:\s+table)?\s*[.?!]*\s*$",
    re.I,
)

_DISTINCT_VALUES_RE = re.compile(
    r"^\s*(?:please\s+)?(?:what(?:\s+are(?:\s+the)?)?|show(?:\s+me)?|list|give(?:\s+me)?|find)\s+"
    r"(?:all\s+)?(?:the\s+)?(?:distinct|unique|different|possible)?\s*values\s+"
    r"(?:(?:are\s+|exist\s+)?in|of|for)\s+(?:the\s+)?(?:column\s+)?[`\"']?(?P<col>[A-Za-z_]\w*)[`\"']?"
    r"(?:\s+(?:column\s+)?(?:in|of|from)\s+(?:the\s+)?(?:table\s+)?[`\"']?(?P<table>[A-Za-z_]\w*)[`\"']?(?:\s+table)?)?\s*[.?!]*\s*$",
    re.I,
)


_SCHEMA_OVERVIEW_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:what(?:\s+is|\s+are|'s)?|which|show(?:\s+me)?|display|list|describe|explain|give(?:\s+me)?)\s+)?"
    r"(?:an?\s+|the\s+|this\s+|our\s+|my\s+)?"
    r"(?:database\s+)?(?:schema|structure|layout|erd|diagram|"
    r"(?:primary|foreign)\s+keys?|keys?|relationships?|tables?)"
    r"(?:(?:\s+and\s+|,\s*(?:and\s+)?)(?:schema|structure|layout|columns?|tables?|keys?|primary\s+keys?|foreign\s+keys?|relationships?|indexes?|constraints?))*"
    r"(?:\s+(?:are|exist))?"
    r"(?:\s+(?:of|for|in)\s+(?:the\s+|this\s+|that\s+|my\s+|our\s+)?(?:[`\"']?[A-Za-z_]\w*[`\"']?(?:\s+(?:database|db|dataset|schema))?|(?:database|db|dataset|schema)))?"
    r"\s*[.?!]*\s*$",
    re.I,
)


def looks_like_schema_or_rel_meta(request: str) -> bool:
    """Fast intent-stage check (before live schema load) for column/table/relationship/schema-and-keys explanations."""
    txt = (request or "").strip()
    if not txt:
        return False
    return bool(_COL_EXPLAIN_RE.match(txt) or _REL_EXPLAIN_RE.match(txt) or _SCHEMA_OVERVIEW_RE.match(txt))


def looks_like_sample_or_values_intent(request: str) -> bool:
    """Fast intent-stage check for unfiltered sample-rows or distinct-values asks."""
    txt = (request or "").strip()
    if not txt or _DISQUALIFY_FILTERS_RE.search(txt):
        return False
    return bool(_SAMPLE_ROWS_RE.match(txt) or _DISTINCT_VALUES_RE.match(txt))


def looks_like_simple_top_n_intent(request: str) -> bool:
    """Fast intent-stage check for unfiltered single-table top/bottom N rankings by one column."""
    txt = (request or "").strip()
    if not txt or _DISQUALIFY_TOP_N_RE.search(txt):
        return False
    return bool(_SIMPLE_TOP_N_RE.match(txt))


def _resolve_col_in_schema(schema: dict[str, Any], table_hint: str | None, col_hint: str) -> tuple[str, dict[str, Any]] | None:
    if not schema or not col_hint:
        return None
    col_cf = col_hint.casefold()
    if table_hint:
        tbl = resolve_table_name(table_hint, schema)
        if not tbl or schema[tbl].get("kind") == "index":
            return None
        for col in schema[tbl].get("columns") or []:
            if str(col.get("name") or "").casefold() == col_cf:
                return tbl, col
        return None
    hits: list[tuple[str, dict[str, Any]]] = []
    for tbl, meta in schema.items():
        if not isinstance(meta, dict) or meta.get("kind") == "index":
            continue
        for col in meta.get("columns") or []:
            if str(col.get("name") or "").casefold() == col_cf:
                hits.append((tbl, col))
    return hits[0] if len(hits) == 1 else None


def parse_column_explain_question(request: str, schema: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Resolve explicit column explanation asks into `(table_name, column_meta)`."""
    m = _COL_EXPLAIN_RE.match((request or "").strip())
    if not m:
        return None
    if m.group("qtable") and m.group("qcol"):
        return _resolve_col_in_schema(schema, m.group("qtable"), m.group("qcol"))
    return _resolve_col_in_schema(schema, m.group("table"), m.group("col") or "")


def parse_relationship_question(request: str, schema: dict[str, Any]) -> tuple[str, str] | None:
    """Resolve explicit two-table relationship questions into `(table_a, table_b)`."""
    m = _REL_EXPLAIN_RE.match((request or "").strip())
    if not m or not schema:
        return None
    raw_a = m.group("a") or m.group("a2") or m.group("a3") or ""
    raw_b = m.group("b") or m.group("b2") or m.group("b3") or ""
    ta = resolve_table_name(raw_a, schema)
    tb = resolve_table_name(raw_b, schema)
    if ta and tb and ta != tb:
        return ta, tb
    return None


def parse_sample_rows_question(request: str, schema: dict[str, Any]) -> tuple[str, int] | None:
    """Detect unambiguous unfiltered sample-row asks for a single schema table."""
    txt = (request or "").strip()
    if not txt or not schema or _DISQUALIFY_FILTERS_RE.search(txt):
        return None
    m = _SAMPLE_ROWS_RE.match(txt)
    if not m:
        return None
    tbl_raw = m.group("table") or m.group("ptable") or ""
    tbl = resolve_table_name(tbl_raw, schema)
    if not tbl or schema[tbl].get("kind") == "index":
        return None
    lim = int(m.group("limit") or 5)
    return tbl, max(1, min(lim, 100))


def parse_distinct_values_question(request: str, schema: dict[str, Any]) -> tuple[str, str] | None:
    """Detect unambiguous single-table column distinct-value questions."""
    txt = (request or "").strip()
    if not txt or not schema or _DISQUALIFY_FILTERS_RE.search(txt):
        return None
    m = _DISTINCT_VALUES_RE.match(txt)
    if not m:
        return None
    resolved = _resolve_col_in_schema(schema, m.group("table"), m.group("col") or "")
    if not resolved:
        return None
    tbl, col_meta = resolved
    return tbl, str(col_meta["name"])


def parse_simple_top_n_question(request: str, schema: dict[str, Any]) -> tuple[str, str, str, int] | None:
    """Detect unambiguous unfiltered single-table top/bottom N by column asks -> (table, column, DESC|ASC, limit)."""
    txt = (request or "").strip()
    if not txt or not schema or _DISQUALIFY_TOP_N_RE.search(txt):
        return None
    m = _SIMPLE_TOP_N_RE.match(txt)
    if not m:
        return None
    limit = int(m.group("limit") or 0)
    if limit < 1 or limit > 100:
        return None
    resolved = _resolve_col_in_schema(schema, m.group("table"), m.group("col") or "")
    if not resolved:
        return None
    tbl, col_meta = resolved
    dir_raw = (m.group("dir") or "").lower()
    if dir_raw.startswith("asc"):
        direction = "ASC"
    elif dir_raw.startswith("desc"):
        direction = "DESC"
    else:
        kind = (m.group("kind") or "").lower()
        direction = "ASC" if kind in {"bottom", "lowest", "smallest"} else "DESC"
    return tbl, str(col_meta["name"]), direction, limit


def explain_column_from_schema(
    target_db: str,
    table: str,
    col_meta: dict[str, Any],
    schema: dict[str, Any],
    samples: list[Any] | None = None,
) -> str:
    """Render a grounded, concise conversational explanation for one inspected schema column."""
    cname = str(col_meta.get("name") or "")
    ctype = str(col_meta.get("type") or "TEXT")
    flags = []
    if col_meta.get("pk") or col_meta.get("primary_key"):
        flags.append("primary key")
    if col_meta.get("notnull") or col_meta.get("not_null"):
        flags.append("non-null")
    fks = [
        f"`{fk['table']}.{fk.get('to') or 'pk'}`"
        for fk in (schema.get(table, {}).get("foreign_keys") or [])
        if str(fk.get("from") or "").casefold() == cname.casefold()
    ]
    ref_by = [
        f"`{t}.{fk['from']}`"
        for t, meta in schema.items()
        if isinstance(meta, dict) and meta.get("kind") != "index"
        for fk in (meta.get("foreign_keys") or [])
        if str(fk.get("table") or "").casefold() == table.casefold()
        and str(fk.get("to") or "").casefold() == cname.casefold()
    ]
    detail_bits = [f"type `{ctype}`"]
    if flags:
        detail_bits.append(", ".join(flags))
    msg = f"In `{target_db}`, `{table}.{cname}` has {' ('.join([detail_bits[0], ', '.join(detail_bits[1:])]) + ')' if len(detail_bits) > 1 else detail_bits[0]}."
    if fks:
        msg += f" It references {', '.join(fks)}."
    if ref_by:
        msg += f" Referenced by {', '.join(ref_by[:6])}."
    if samples:
        shown = ", ".join(repr(v) for v in samples[:8])
        msg += f" Observed distinct sample values: {shown}."
    return msg


def explain_relationship_from_schema(
    target_db: str,
    table_a: str,
    table_b: str,
    schema: dict[str, Any],
) -> str:
    """Render a grounded explanation of foreign-key / join paths connecting two schema tables."""
    from db.relationships import declared_metric_paths

    paths = declared_metric_paths(schema, table_a, table_b) or declared_metric_paths(schema, table_b, table_a)
    if not paths:
        # Fallback undirected BFS over declared foreign keys (supports hub/junction tables)
        adj: dict[str, list[tuple[str, str]]] = {}
        for t, meta in schema.items():
            if not isinstance(meta, dict) or meta.get("kind") == "index":
                continue
            for fk in meta.get("foreign_keys") or []:
                parent = resolve_table_name(fk.get("table"), schema)
                if not parent:
                    continue
                edge = f"`{t}.{fk['from']}` -> `{parent}.{fk.get('to') or 'pk'}`"
                adj.setdefault(t, []).append((parent, edge))
                adj.setdefault(parent, []).append((t, edge))
        queue: list[tuple[str, list[str]]] = [(table_a, [])]
        seen = {table_a}
        found: list[str] | None = None
        while queue:
            cur, steps = queue.pop(0)
            if cur == table_b:
                found = steps
                break
            for nxt, edge in adj.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, [*steps, edge]))
        if found:
            return f"In `{target_db}`, `{table_a}` and `{table_b}` connect via: " + " ; ".join(found) + "."
        # Check matching column names when schema lacks explicit FK declarations
        cols_a = {c["name"].casefold(): c["name"] for c in (schema.get(table_a, {}).get("columns") or [])}
        cols_b = {c["name"].casefold(): c["name"] for c in (schema.get(table_b, {}).get("columns") or [])}
        shared = sorted(cols_a.keys() & cols_b.keys())
        if shared:
            cols_txt = ", ".join(f"`{cols_a[k]}`" for k in shared[:5])
            return (
                f"In `{target_db}`, `{table_a}` and `{table_b}` have no declared foreign key in the catalog, "
                f"but share column name(s): {cols_txt}."
            )
        return f"In `{target_db}`, `{table_a}` and `{table_b}` have no declared foreign-key path between them."

    formatted_paths = []
    for path in paths[:2]:
        hops = [
            f"`{lnk['fact_table']}.{lnk['fact_column']}` -> `{lnk['entity_table']}.{lnk['entity_column']}`"
            for lnk in path
        ]
        formatted_paths.append(" and ".join(hops))
    return f"In `{target_db}`, `{table_a}` connects to `{table_b}` via foreign key: " + " ; ".join(formatted_paths) + "."
