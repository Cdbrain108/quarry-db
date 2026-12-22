import json
import re
from collections import defaultdict

import config
from db import manager
from db.inspector import cached_schema_and_counts

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "where",
    "when", "how", "many", "much", "show", "list", "give", "find", "all", "are",
    "have", "has", "into", "between", "across", "about", "using", "table", "tables",
    "database", "databases", "db", "dbs", "schema", "layout", "structure", "data", "rows", "records", "please", "tell", "compare",
}

COMMON_JOIN_KEYS = {"email", "phone", "mobile", "username", "user_id", "customer_id", "employee_id", "order_id", "product_id", "dept_id", "department_id", "account_id", "code", "sku"}


def _tokenize(text: str) -> set[str]:
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    tokens = set(re.findall(r"[a-z0-9]+", split_camel.lower()))
    tokens |= set(re.findall(r"[a-z0-9]+", (text or "").lower()))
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


def load_trusted_joins() -> list[dict]:
    """Load optional explicitly configured cross-database joins from workspace/trusted_joins.json."""
    path = config.WORKSPACE_DIR / "trusted_joins.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def load_trusted_metrics() -> list[dict]:
    """Load optional curated business metric definitions from workspace/trusted_metrics.json."""
    path = config.WORKSPACE_DIR / "trusted_metrics.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def load_glossary_entries(database: str | None = None) -> list[dict]:
    """Return unambiguous glossary/formula notes for the target database from trusted_metrics.json."""
    items = load_trusted_metrics()
    if not items:
        return []
    db_cf = (database or "").casefold()
    by_term: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        if not isinstance(item, dict):
            continue
        item_db = (item.get("database") or "").casefold()
        if item_db and item_db != db_cf:
            continue
        term = (item.get("term") or item.get("name") or "").strip().casefold()
        if term:
            by_term[term].append(item)
    glossary = []
    for entries in by_term.values():
        # Skip intentionally ambiguous multi-option metric definitions (e.g. dispatch shipment volume).
        if len(entries) != 1:
            continue
        entry = entries[0]
        if any(entry.get(k) for k in ('formula', 'notes', 'amount_product', 'membership')):
            glossary.append({
                "term": entry.get("term") or entry.get("name"),
                "database": entry.get("database") or "",
                "aliases": entry.get("aliases") or [],
                "formula": entry.get("formula") or "",
                "amount_product": entry.get("amount_product") or [],
                "notes": entry.get("notes") or entry.get("label") or "",
                **({'membership': entry['membership']} if isinstance(entry.get('membership'), dict) else {}),
            })
    return glossary


def catalog_year_patterns(request: str, glossary: list[dict]) -> dict[tuple[str, str], str]:
    """Bind a positive, single-year catalog term to its documented LIKE template."""
    years = set(re.findall(r'\b[0-9]{4}\b', request))
    if len(years) != 1 or re.search(r'\b(?:not|never|except|before|after|since|between|or)\b', request, re.I):
        return {}
    year, = years
    patterns = defaultdict(set)
    for entry in glossary:
        formula = re.fullmatch(r"(\w+)\.(\w+)\s+LIKE\s+'((?:[^'\r\n]|'')+)'", entry.get('formula') or '', re.I)
        terms = [entry.get('term'), *(entry.get('aliases') or [])]
        if formula and formula[3].count('YYYY') == 1 and any(
            term and re.search(rf'\b{re.escape(term)}\s+(?:(?:of|in|is)\s+)?{year}\b', request, re.I) for term in terms
        ):
            patterns[formula[1].casefold(), formula[2].casefold()].add(formula[3].replace('YYYY', year).replace("''", "'"))
    return {key: next(iter(values)) for key, values in patterns.items() if len(values) == 1}


def match_glossary_amount_product(
    request: str,
    database: str | None,
    schema: dict | None,
) -> tuple[dict | None, tuple[tuple[str, str], tuple[str, str]] | None]:
    """Match an unambiguous row-product metric (e.g. revenue = quantity * price) from trusted_metrics.json."""
    if not request or not schema:
        return None, None
    lowered = request.casefold()
    matches = []
    for entry in load_glossary_entries(database):
        pair = entry.get("amount_product") or []
        if len(pair) != 2 or any(len(item) != 2 for item in pair):
            continue
        terms = [entry.get("term") or "", *(entry.get("aliases") or [])]
        if not any(t and re.search(rf"\b{re.escape(str(t).strip().casefold())}\b", lowered) for t in terms):
            continue
        resolved: list[tuple[str, str]] = []
        for raw_t, raw_c in pair:
            tbl = next((t for t in schema if t.casefold() == str(raw_t).casefold() and schema[t].get("kind") != "index"), None)
            if not tbl:
                break
            col = next((c["name"] for c in schema[tbl].get("columns", []) if c["name"].casefold() == str(raw_c).casefold()), None)
            if not col:
                break
            resolved.append((tbl, col))
        if len(resolved) == 2:
            matches.append((entry, (resolved[0], resolved[1])))
    return matches[0] if len(matches) == 1 else (None, None)


def declared_foreign_keys(schema: dict) -> list[dict]:
    """Return declared SQLite foreign keys with cardinality hints."""
    fks = []
    for tbl_name, meta in (schema or {}).items():
        if meta.get("kind") == "index":
            continue
        for fk in meta.get("foreign_keys", []):
            fks.append({
                "from": f"{tbl_name}.{fk['from']}",
                "to": f"{fk['table']}.{fk.get('to') or 'pk'}",
                "cardinality": "many_to_one",
                "source": "declared_fk",
            })
    return fks


def infer_cross_db_links(catalog: dict[str, dict]) -> list[dict]:
    """Return trusted cross-DB joins first, followed by cardinality-annotated name hints."""
    links = []
    seen = set()
    for entry in load_trusted_joins():
        left = str(entry.get("left") or "")
        right = str(entry.get("right") or "")
        if not left or not right:
            continue
        db_a = left.split(".", 1)[0]
        db_b = right.split(".", 1)[0]
        if db_a in catalog and db_b in catalog and db_a != db_b:
            links.append({
                "left": left,
                "right": right,
                "attribute": entry.get("attribute") or left.split(".")[-1],
                "cardinality": entry.get("cardinality") or "trusted",
                "source": "trusted",
            })
            seen.add((left.lower(), right.lower()))

    col_locations: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    for db_name, entry in catalog.items():
        for tbl_name, meta in entry["schema"].items():
            if meta.get("kind") == "index":
                continue
            for col in meta.get("columns", []):
                cname = col["name"].lower()
                if cname in COMMON_JOIN_KEYS or cname.endswith("_id") or cname.endswith("_code") or cname.endswith("_key"):
                    col_locations[cname].append((db_name, tbl_name, bool(col.get("pk"))))

    for col_name, locs in col_locations.items():
        dbs_present = {db for db, _, _ in locs}
        if len(dbs_present) < 2:
            continue
        for i, (db_a, tbl_a, pk_a) in enumerate(locs):
            for db_b, tbl_b, pk_b in locs[i + 1:]:
                if db_a == db_b:
                    continue
                left = f"{db_a}.{tbl_a}.{col_name}"
                right = f"{db_b}.{tbl_b}.{col_name}"
                if (left.lower(), right.lower()) in seen or (right.lower(), left.lower()) in seen:
                    continue
                seen.add((left.lower(), right.lower()))
                if pk_a and pk_b:
                    cardinality = "one_to_one"
                elif pk_a or pk_b:
                    cardinality = "one_to_many"
                else:
                    cardinality = "many_to_many_hint"
                links.append({
                    "left": left,
                    "right": right,
                    "attribute": col_name,
                    "cardinality": cardinality,
                    "source": "heuristic_name_match",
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
    db_all_tokens: dict[str, set[str]] = {}
    for db_name, entry in catalog.items():
        db_tokens = _tokenize(db_name.replace("_", " "))
        agg_tokens = set(db_tokens)
        for tbl_name, meta in entry["schema"].items():
            if meta.get("kind") == "index":
                continue
            tbl_tokens = _tokenize(tbl_name.replace("_", " "))
            col_tokens = set()
            for col in meta.get("columns", []):
                col_tokens |= _tokenize(col["name"].replace("_", " "))
            agg_tokens |= tbl_tokens | col_tokens
            score = (
                4 * len(q_tokens & tbl_tokens)
                + 3 * len(q_tokens & db_tokens)
                + 2 * len(q_tokens & col_tokens)
            )
            if score > 0:
                scored.append((score, db_name, tbl_name))
        db_all_tokens[db_name] = agg_tokens

    db_coverage = {db: len(q_tokens & toks) for db, toks in db_all_tokens.items()}
    scored.sort(key=lambda item: (item[0], db_coverage.get(item[1], 0)), reverse=True)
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
    for score, db_name, tbl_name in scored[:12]:
        # Include strong cross-DB candidates or same-DB matches
        if score >= max(2, top_score // 2):
            if tbl_name not in chosen[db_name]:
                chosen[db_name].append(tbl_name)

    # Also keep databases that strictly cover the most distinct question tokens across all their tables/columns
    # (prevents a DB with one table matching a generic noun from beating a DB matching an extra column like timestamp).
    max_cov = max((db_coverage.get(db, 0) for db in catalog), default=0)
    if max_cov >= 2:
        for db_name, cov in db_coverage.items():
            if cov == max_cov and db_name not in chosen:
                matching_tbls = [tbl for _, d, tbl in scored if d == db_name][:4]
                if matching_tbls:
                    chosen[db_name].extend(matching_tbls)

    # Expand declared foreign-key targets transitively (e.g. orders -> customer -> nation -> region)
    # so lookup tables referenced by chosen tables are available in scoped/federated schemas.
    for db_name, tbls in list(chosen.items()):
        db_schema = catalog.get(db_name, {}).get("schema", {})
        queue = list(tbls)
        while queue:
            tbl_name = queue.pop(0)
            for fk in (db_schema.get(tbl_name) or {}).get("foreign_keys", []):
                ref_tbl = fk.get("table")
                if ref_tbl and ref_tbl in db_schema and ref_tbl not in chosen[db_name]:
                    chosen[db_name].append(ref_tbl)
                    queue.append(ref_tbl)

    # If one database covers strictly more distinct question tokens across its schema than any other,
    # prefer it (and stick to active_db on coverage ties) unless the user explicitly asks to combine DBs.
    explicit_cross = bool(re.search(r"\b(?:across|combin\w*|federat\w*|both\s+databases?|join\s+with)\b", question.lower()))
    if len(chosen) > 1 and not explicit_cross:
        ranked_dbs = sorted(
            chosen.keys(),
            key=lambda d: (db_coverage.get(d, 0), 1 if d == active_db else 0),
            reverse=True,
        )
        best_db = ranked_dbs[0]
        best_cov = db_coverage.get(best_db, 0)
        second_cov = db_coverage.get(ranked_dbs[1], 0)
        if best_cov > second_cov or (active_db and active_db == best_db and best_cov == second_cov):
            return {
                "mode": "single",
                "databases": [best_db],
                "tables_by_db": {best_db: chosen[best_db]},
                "links": [],
                "auto_discovered": True,
            }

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

    dbs = sorted(
        chosen.keys(),
        key=lambda d: (db_coverage.get(d, 0), 1 if d == active_db else 0),
        reverse=True,
    )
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
