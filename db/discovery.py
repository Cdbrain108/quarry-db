import re
from collections import defaultdict

from db import manager
from db.inspector import cached_schema_and_counts

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "where",
    "when", "how", "many", "much", "show", "list", "give", "find", "all", "are",
    "have", "has", "into", "between", "across", "about", "using", "table", "tables",
    "database", "databases", "data", "rows", "records", "please", "tell", "compare",
}

COMMON_JOIN_KEYS = {"email", "phone", "mobile", "username", "user_id", "customer_id", "employee_id", "order_id", "product_id", "dept_id", "department_id", "account_id", "code", "sku"}


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    expanded = set()
    for tok in tokens:
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        expanded.add(tok)
        if tok.endswith("ies") and len(tok) > 4:
            expanded.add(tok[:-3] + "y")
        elif tok.endswith("s") and len(tok) > 3:
            expanded.add(tok[:-1])
    return expanded


def build_sqlite_catalog() -> dict[str, dict]:
    """Return {db_name: {'schema': ..., 'counts': ...}} for every workspace SQLite DB using mtime/size cache."""
    catalog = {}
    for db_name in manager.list_databases():
        try:
            path = manager.database_path(db_name)
            schema, counts = cached_schema_and_counts(path)
            catalog[db_name] = {"schema": schema, "counts": counts}
        except Exception:
            continue
    return catalog


def infer_cross_db_links(catalog: dict[str, dict]) -> list[dict]:
    """Find likely join keys sharing names/IDs across distinct workspace databases."""
    col_locations: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for db_name, entry in catalog.items():
        for tbl_name, meta in entry["schema"].items():
            if meta.get("kind") == "index":
                continue
            for col in meta.get("columns", []):
                cname = col["name"].lower()
                if cname in COMMON_JOIN_KEYS or cname.endswith("_id") or cname.endswith("_code") or cname.endswith("_key"):
                    col_locations[cname].append((db_name, tbl_name))

    links = []
    seen = set()
    for col_name, locs in col_locations.items():
        dbs_present = {db for db, _ in locs}
        if len(dbs_present) < 2:
            continue
        for i, (db_a, tbl_a) in enumerate(locs):
            for db_b, tbl_b in locs[i + 1:]:
                if db_a == db_b:
                    continue
                pair = tuple(sorted([(db_a, tbl_a), (db_b, tbl_b)])) + (col_name,)
                if pair in seen:
                    continue
                seen.add(pair)
                links.append({
                    "left": f"{db_a}.{tbl_a}.{col_name}",
                    "right": f"{db_b}.{tbl_b}.{col_name}",
                    "attribute": col_name,
                })
    return links[:40]


def discover_context(
    question: str,
    catalog: dict[str, dict],
    selected_context: dict[str, list[str]] | None = None,
    active_db: str | None = None,
) -> dict:
    """Resolve target databases/tables either from explicit user checks or autonomous schema discovery."""
    valid_ctx = {
        db: [t for t in tables if t in catalog.get(db, {}).get("schema", {})]
        for db, tables in (selected_context or {}).items()
        if db in catalog
    }
    if valid_ctx:
        dbs = list(valid_ctx.keys())
        return {
            "mode": "federated" if len(dbs) > 1 else "single",
            "databases": dbs,
            "tables_by_db": valid_ctx,
            "links": infer_cross_db_links({d: catalog[d] for d in dbs}) if len(dbs) > 1 else [],
            "auto_discovered": False,
        }

    # Autonomous Discovery Mode (nothing manually selected)
    q_tokens = _tokenize(question)
    scored: list[tuple[int, str, str]] = []
    for db_name, entry in catalog.items():
        db_tokens = _tokenize(db_name.replace("_", " "))
        for tbl_name, meta in entry["schema"].items():
            if meta.get("kind") == "index":
                continue
            tbl_tokens = _tokenize(tbl_name.replace("_", " "))
            col_tokens = set()
            for col in meta.get("columns", []):
                col_tokens |= _tokenize(col["name"].replace("_", " "))
            score = (
                4 * len(q_tokens & tbl_tokens)
                + 3 * len(q_tokens & db_tokens)
                + 2 * len(q_tokens & col_tokens)
            )
            if score > 0:
                scored.append((score, db_name, tbl_name))

    scored.sort(reverse=True)
    if not scored:
        fallback = [active_db] if active_db and active_db in catalog else list(catalog.keys())[:1]
        return {
            "mode": "single",
            "databases": fallback,
            "tables_by_db": {d: [] for d in fallback},
            "links": [],
            "auto_discovered": True,
        }

    chosen: dict[str, list[str]] = defaultdict(list)
    top_score = scored[0][0]
    for score, db_name, tbl_name in scored[:8]:
        # Include strong cross-DB candidates or same-DB matches
        if score >= max(2, top_score // 2):
            if tbl_name not in chosen[db_name]:
                chosen[db_name].append(tbl_name)

    # If the user already has an active_db and every matched token/table exists inside active_db
    # (no unique tables needed from other DBs), prefer single-DB speed on active_db.
    if active_db and active_db in chosen and len(chosen) > 1:
        active_tables_lower = {t.lower() for t in chosen[active_db]}
        other_unique = [
            (db, tbl)
            for db, tbls in chosen.items()
            if db != active_db
            for tbl in tbls
            if tbl.lower() not in active_tables_lower
        ]
        if not other_unique:
            chosen = defaultdict(list, {active_db: chosen[active_db]})

    dbs = list(chosen.keys())
    # If question strongly mentions attributes across multiple DBs or active_db isn't set, keep multi-DB
    if len(dbs) == 1:
        return {
            "mode": "single",
            "databases": dbs,
            "tables_by_db": dict(chosen),
            "links": [],
            "auto_discovered": True,
        }
    return {
        "mode": "federated",
        "databases": dbs,
        "tables_by_db": dict(chosen),
        "links": infer_cross_db_links({d: catalog[d] for d in dbs}),
        "auto_discovered": True,
    }
