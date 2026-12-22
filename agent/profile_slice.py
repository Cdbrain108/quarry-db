"""Deterministic schema slicing (>12 tables) and evidence provenance/taint tagging."""

from __future__ import annotations

from difflib import get_close_matches
from collections import defaultdict
from typing import Any

from agent.grounding import words

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "where",
    "when", "how", "many", "much", "show", "list", "give", "find", "all", "are",
    "have", "has", "into", "between", "across", "about", "using", "table", "tables",
    "database", "databases", "data", "rows", "records", "please", "tell", "compare",
    "top", "best", "most", "least", "highest", "lowest", "total", "average", "count",
})


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in words(text):
        if tok in _STOPWORDS:
            continue
        if len(tok) < 2 and tok.isascii() and not tok.isdigit():
            continue
        out.add(tok)
        if tok.isascii():
            if tok.endswith("ies") and len(tok) > 4:
                out.add(tok[:-3] + "y")
            elif tok.endswith("s") and len(tok) > 3:
                out.add(tok[:-1])
    return out


def slice_schema(
    schema: dict[str, Any],
    request: str,
    *,
    value_hits: list[dict] | None = None,
    glossary: list[dict] | None = None,
    max_tables: int = 12,
) -> dict[str, Any]:
    """Prune large schemas (>max_tables) to request-relevant tables + 1-hop FK neighbors."""
    if not schema:
        return {}
    tables = {t: m for t, m in schema.items() if m.get("kind") != "index"}
    if len(tables) <= max_tables:
        return schema

    q_toks = _tokens(request)
    scores: dict[str, float] = {t: 0.0 for t in tables}

    # 1. Exact value_hits strongly anchor the matched table.
    for hit in value_hits or []:
        t = hit.get("table")
        if t in scores:
            scores[t] += 5.0

    # 2. Glossary entries matching request terms boost referenced tables.
    req_cf = (request or "").casefold()
    for entry in glossary or []:
        term = str(entry.get("term") or entry.get("name") or "").strip().casefold()
        aliases = [term, *(entry.get('aliases') or [])]
        if any(alias and str(alias).casefold() in req_cf for alias in aliases):
            if entry.get('table') in tables:
                scores[entry['table']] += 4.0
            blob = f"{entry.get('formula', '')} {entry.get('notes', '')}".casefold()
            for t in tables:
                if t.casefold() in blob:
                    scores[t] += 4.0

    # 3. Lexical overlap on table & column names.
    for t, meta in tables.items():
        t_toks = _tokens(t)
        scores[t] += 3.0 * len(q_toks & t_toks)
        if not q_toks & t_toks and any(get_close_matches(tok, t_toks, n=1, cutoff=0.8) for tok in q_toks if len(tok) >= 4):
            scores[t] += 1.0
        for col in meta.get("columns") or []:
            c_toks = _tokens(col.get("name") or "")
            scores[t] += 1.0 * len(q_toks & c_toks)

    # Build undirected 1-hop FK adjacency map.
    neighbors: dict[str, set[str]] = defaultdict(set)
    cf_map = {t.casefold(): t for t in tables}
    for t, meta in tables.items():
        for fk in meta.get("foreign_keys") or []:
            target = cf_map.get(str(fk.get("table") or "").casefold())
            if target and target != t:
                neighbors[t].add(target)
                neighbors[target].add(t)

    # Pick top seed tables with positive scores (or fallback to first max_tables if zero overlap).
    ranked = sorted(tables.keys(), key=lambda t: (-scores[t], t.casefold()))
    seeds = [t for t in ranked if scores[t] > 0][: max(4, max_tables // 2)]
    if not seeds:
        return {}
    else:
        keep = set(seeds)
        # Expand 1-hop FK neighbors in score order until max_tables.
        hop_candidates = sorted(
            {nb for s in seeds for nb in neighbors.get(s, ()) if nb not in keep},
            key=lambda t: (-scores[t], t.casefold()),
        )
        for nb in hop_candidates:
            if len(keep) >= max_tables:
                break
            keep.add(nb)

    return {t: m for t, m in schema.items() if t in keep}


def tag_evidence_provenance(
    *,
    database: str | None,
    schema: dict[str, Any],
    value_hits: list[dict],
    glossary: list[dict],
    confirmed_definitions: list[dict],
    approved_examples: list[dict],
) -> dict[str, Any]:
    """Attach explicit provenance and taint labels so DB values/memory can never act as instructions."""
    return {
        "database": database,
        "schema": {
            "origin": "schema",
            "tainted": False,
            "data": schema,
        },
        "value_hits": {
            "origin": "database_value",
            "tainted": True,
            "data": value_hits,
        },
        "glossary": {
            "origin": "semantic_catalog",
            "tainted": False,
            "data": glossary,
        },
        "confirmed_definitions": {
            "origin": "user",
            "tainted": False,
            "data": confirmed_definitions,
        },
        "approved_examples": {
            "origin": "approved_memory",
            "tainted": True,
            "data": approved_examples,
        },
    }
