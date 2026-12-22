"""Resolve one entity-to-fact equality for a cross-table metric in the selected schema."""

import re
import sqlite3
from collections import defaultdict, deque
from contextlib import closing
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from db.inspector import quote, readonly
from db.class_profile import _stamp


_SMALL_TABLE_ROWS = 512
_PROBE_TIMEOUT_SEC = 2.0
_CACHE_MAX_ENTRIES = 512
_CACHE_LOCK = Lock()
_RELATIONSHIP_CACHE: OrderedDict[tuple, dict | None] = OrderedDict()


def clear_relationship_cache(path: Path | None = None) -> None:
    """Evict both positive and negative proofs for a committed source change."""
    with _CACHE_LOCK:
        if path is None:
            _RELATIONSHIP_CACHE.clear()
        else:
            resolved = str(path.resolve())
            for key in list(_RELATIONSHIP_CACHE):
                if key[0] == resolved:
                    del _RELATIONSHIP_CACHE[key]


def _cache_key(db_path: Path, schema: dict, entity_table: str, fact_table: str) -> tuple | None:
    try:
        resolved = str(Path(db_path).resolve())
        main, wal = _stamp(Path(db_path))
    except OSError:
        return None
    sig_payload = {
        t: {
            "columns": [(c.get("name"), c.get("type"), c.get("pk")) for c in (schema.get(t, {}).get("columns") or [])],
            "fks": schema.get(t, {}).get("foreign_keys") or [],
        }
        for t in (entity_table, fact_table)
    }
    schema_sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return (resolved, tuple(main), tuple(wal) if wal is not None else None, schema_sig,
            entity_table.casefold(), fact_table.casefold())


def _cache_get(key: tuple | None) -> tuple[bool, dict | None]:
    if key is None:
        return False, None
    with _CACHE_LOCK:
        if key not in _RELATIONSHIP_CACHE:
            return False, None
        _RELATIONSHIP_CACHE.move_to_end(key)
        val = _RELATIONSHIP_CACHE[key]
        return True, (dict(val) if val is not None else None)


def _cache_put(key: tuple | None, value: dict | None) -> None:
    if key is None:
        return
    with _CACHE_LOCK:
        _RELATIONSHIP_CACHE[key] = dict(value) if value is not None else None
        _RELATIONSHIP_CACHE.move_to_end(key)
        while len(_RELATIONSHIP_CACHE) > _CACHE_MAX_ENTRIES:
            _RELATIONSHIP_CACHE.popitem(last=False)


def _normalized(name):
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _declared_pairs(schema, entity, fact):
    if not schema or entity not in schema or fact not in schema:
        return []
    pairs = []
    for source, target in ((fact, entity), (entity, fact)):
        source_cols = {col["name"].casefold(): col["name"] for col in schema[source]["columns"]}
        target_cols = {col["name"].casefold(): col["name"] for col in schema[target]["columns"]}
        primary = [col["name"] for col in schema[target]["columns"] if col.get("pk")]
        for fk in schema[source].get("foreign_keys", []):
            if fk["table"].casefold() != target.casefold():
                continue
            left = source_cols.get(fk["from"].casefold())
            right = target_cols.get((fk.get("to") or "").casefold())
            if not fk.get("to") and len(primary) == 1:
                right = primary[0]
            pairs.append((right, left) if source == fact else (left, right))
    return pairs


def _parent_links(schema, fact_table):
    """Yield complete child-to-parent joins backed by a declared foreign key."""
    if not schema or fact_table not in schema:
        return
    names = {table.casefold(): table for table, meta in schema.items() if meta.get("kind") == "table"}
    constraints = defaultdict(list)
    for fk in schema[fact_table].get("foreign_keys", []):
        if parent := names.get(fk["table"].casefold()):
            constraints[parent, fk.get("id")].append(fk)
    children = {column["name"].casefold(): column["name"] for column in schema[fact_table]["columns"]}
    for (parent, _), foreign_key in constraints.items():
        foreign_key = sorted(foreign_key, key=lambda fk: fk.get('seq', 0))
        columns = {column["name"].casefold(): column["name"] for column in schema[parent]["columns"]}
        primary = [c["name"] for c in sorted(schema[parent]["columns"], key=lambda c: c.get("pk", 0)) if c.get("pk")]
        implicit = primary if len(primary) == len(foreign_key) else [None] * len(foreign_key)
        pairs = [(children.get(fk["from"].casefold()), columns.get(fk["to"].casefold()) if fk.get("to") else key)
                 for fk, key in zip(foreign_key, implicit)]
        if any(child is None or key is None for child, key in pairs):
            continue
        yield parent, [{"entity_table": parent, "entity_column": key, "fact_table": fact_table,
                        "fact_column": child, "source": "declared_fk", "coverage": "declared"}
                       for child, key in pairs]


def declared_metric_paths(schema, fact, entity):
    """Find distinct many-to-one paths from a fact to a dimension, including longer alternatives."""
    if not schema or fact not in schema or entity not in schema:
        return []
    queue = deque([(fact, (fact,), [])])
    edges = {}
    paths = []
    for _ in range(256):
        if not queue:
            return paths
        table, visited, links = queue.popleft()
        if table == entity:
            paths.append(links)
            continue
        if table not in edges:
            edges[table] = list(_parent_links(schema, table))
        for parent, join in edges[table]:
            if parent not in visited:
                queue.append((parent, (*visited, parent), [*links, *join]))
    return None  # Too many paths to establish an unambiguous result.


def declared_count_bridge(schema, entity, counted, named_tables):
    """A distinct dimension count may relate two dimensions through the same event row."""
    bridges = {}
    for table, meta in schema.items():
        if table in {entity, counted} or not meta.get('foreign_keys'):
            continue
        paths = defaultdict(list)
        for parent, link in _parent_links(schema, table):
            paths[parent].append(link)
        if len(paths[entity]) == len(paths[counted]) == 1:
            bridges[table] = [*paths[entity][0], *paths[counted][0]]
    candidates = set(bridges) & named_tables or set(bridges)
    return bridges[candidates.pop()] if len(candidates) == 1 else None


def _id_affinity(column):
    kind = (column.get("type") or "").upper()
    if "INT" in kind:
        return "integer"
    if any(part in kind for part in ("CHAR", "CLOB", "TEXT")):
        return "text"
    return None


def _entity_id_names(entity):
    stem = _normalized(entity)
    stems = {stem, stem.removesuffix("s")}
    if stem.endswith("ies"):
        stems.add(stem[:-3] + "y")
    return {name + "id" for name in stems}


def _named_key_pair(schema, entity, fact):
    if not schema or entity not in schema or fact not in schema:
        return None
    entity_ids = _entity_id_names(entity)
    candidates = [c for c in schema[fact]["columns"] if _normalized(c["name"]) in entity_ids]
    if len(candidates) != 1:
        return None
    child = candidates[0]
    if any(fk["from"].casefold() == child["name"].casefold() for fk in schema[fact].get("foreign_keys", [])):
        return None
    key = _normalized(child["name"])
    if any(t not in (entity, fact) and meta.get("kind") == "table" and key in _entity_id_names(t)
           and any(_normalized(col["name"]) in (key, "id") for col in meta["columns"])
           for t, meta in schema.items()):
        return None
    parents = [c for c in schema[entity]["columns"] if _normalized(c["name"]) == key]
    if not parents:
        parents = [c for c in schema[entity]["columns"] if c["name"].casefold() == "id"]
    if len(parents) == 1 and _id_affinity(child) and _id_affinity(child) == _id_affinity(parents[0]):
        return parents[0]["name"], child["name"]
    return None


def _search_plan(conn, table, column, *, index=None):
    indexed = f" INDEXED BY {quote(index)}" if index is not None else ""
    sql = f"SELECT {quote(column)} FROM {quote(table)}{indexed} WHERE {quote(column)} >= ? ORDER BY {quote(column)} LIMIT 1"
    return conn.execute("EXPLAIN QUERY PLAN " + sql, (0,)).fetchone()[3]


def _unique_index(conn, table, column):
    if "USING INTEGER PRIMARY KEY" in _search_plan(conn, table, column):
        return True
    for _, index, unique, _, partial in conn.execute(f"PRAGMA index_list({quote(table)})"):
        if not unique or partial:
            continue
        keys = [row[2] for row in conn.execute(f"PRAGMA index_xinfo({quote(index)})") if row[5]]
        # A UNIQUE index with different collation may permit duplicates under the column's equality.
        if keys == [column] and _search_plan(conn, table, column, index=index).startswith("SEARCH "):
            return True
    return False


def _check_keys(conn, entity, fact, entity_col, fact_col):
    parent, pk, child, fk = map(quote, (entity, entity_col, fact, fact_col))
    if not _unique_index(conn, entity, entity_col):
        size, nonnull, distinct = conn.execute(
            f"SELECT COUNT(*), COUNT(k), COUNT(DISTINCT k) FROM "
            f"(SELECT {pk} AS k FROM {parent} LIMIT ?)", (_SMALL_TABLE_ROWS + 1,),
        ).fetchone()
        if size > _SMALL_TABLE_ROWS or nonnull != distinct:
            return None
    initial = conn.execute(f"SELECT {fk} FROM {child} LIMIT ?", (_SMALL_TABLE_ROWS + 1,)).fetchall()
    coverage = "complete"
    keys = {k for (k,) in initial if k is not None}
    if len(initial) > _SMALL_TABLE_ROWS:
        # Seek across the indexed integer ID range, including both extremes. Reading the
        # first page alone can cover a single person or movie on a sorted ratings import.
        if not _search_plan(conn, fact, fact_col).startswith("SEARCH "):
            return None
        ends = [
            conn.execute(f"SELECT {fk} FROM {child} WHERE {fk} IS NOT NULL ORDER BY {fk} {direction} LIMIT 1").fetchone()
            for direction in ("ASC", "DESC")
        ]
        if any(row is None or not isinstance(row[0], int) for row in ends):
            return None
        low, high = (row[0] for row in ends)
        seek = f"SELECT {fk} FROM {child} WHERE {fk} >= ? ORDER BY {fk} LIMIT 1"
        for i in range(17):
            row = conn.execute(seek, (low + (high - low) * i // 16,)).fetchone()
            if row is not None:
                keys.add(row[0])
        coverage = "sampled"
    if not keys:
        return None
    values = ", ".join("(?)" for _ in keys)
    matched, parents = conn.execute(
        f"WITH observed(k) AS (VALUES {values}) "
        f"SELECT COUNT(p.{pk}), COUNT(DISTINCT p.{pk}) "
        f"FROM observed LEFT JOIN {parent} AS p ON p.{pk} = observed.k "
        f"AND p.{pk} COLLATE BINARY = observed.k", tuple(keys),
    ).fetchone()
    if matched == len(keys) and parents >= (2 if coverage == "sampled" else 1):
        return coverage
    return None


def resolve_metric_relationship(schema, entity_table, fact_table, *, db_path: Path | None = None,
                                cancel_event=None, deadline_mono=None) -> dict | None:
    """Resolve one supported join; raise on a timed-out probe rather than assuming no link."""
    if (cancel_event is not None and cancel_event.is_set()) or (deadline_mono is not None and monotonic() >= deadline_mono):
        return None
    if entity_table == fact_table or any(t not in schema or schema[t].get("kind") == "index" for t in (entity_table, fact_table)):
        return None
    declared = _declared_pairs(schema, entity_table, fact_table)
    if declared:
        if len(declared) != 1 or not all(declared[0]):
            return None
        pair, source, coverage = declared[0], "declared_fk", "declared"
    else:
        if db_path is None or any(schema[t].get("kind") != "table" for t in (entity_table, fact_table)):
            return None
        ckey = _cache_key(db_path, schema, entity_table, fact_table)
        hit, cached_val = _cache_get(ckey)
        if hit:
            return cached_val
        pair = _named_key_pair(schema, entity_table, fact_table)
        if pair is None:
            _cache_put(ckey, None)
            return None
        coverage = None
        for attempt in range(2):
            deadline = monotonic() + _PROBE_TIMEOUT_SEC
            if deadline_mono is not None:
                deadline = min(deadline, deadline_mono)
            try:
                with closing(readonly(db_path, lock_timeout=0.05, cancel_event=cancel_event, deadline_mono=deadline)) as conn:
                    conn.execute("BEGIN")
                    coverage = _check_keys(conn, entity_table, fact_table, *pair)
            except InterruptedError:
                raise
            except TimeoutError:
                if attempt == 0 and (cancel_event is None or not cancel_event.is_set()) and (
                    deadline_mono is None or deadline_mono - monotonic() >= 0.4
                ):
                    sleep(0.05)
                    continue
                raise
            except (sqlite3.Error, OSError) as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Cancelled while checking the metric relationship.") from exc
                if monotonic() >= deadline or getattr(exc, "sqlite_errorcode", None) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                    if attempt == 0 and (deadline_mono is None or deadline_mono - monotonic() >= 0.4):
                        sleep(0.05)
                        continue
                    raise TimeoutError(f"Timed out verifying the join from {fact_table} to {entity_table}.") from exc
                # I/O failure is not evidence that a relationship does not exist.
                return None
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Cancelled while checking the metric relationship.")
            if monotonic() >= deadline:
                if attempt == 0 and (deadline_mono is None or deadline_mono - monotonic() >= 0.4):
                    sleep(0.05)
                    continue
                raise TimeoutError(f"Timed out verifying the join from {fact_table} to {entity_table}.")
            break
        if ckey != _cache_key(db_path, schema, entity_table, fact_table):
            return None  # The probe and its cache key described different source versions.
        if not coverage:
            _cache_put(ckey, None)
            return None
        source = "verified_key"
        result = {"entity_table": entity_table, "entity_column": pair[0], "fact_table": fact_table,
                  "fact_column": pair[1], "source": source, "coverage": coverage}
        _cache_put(ckey, result)
        return dict(result)
    return {"entity_table": entity_table, "entity_column": pair[0], "fact_table": fact_table, "fact_column": pair[1],
            "source": source, "coverage": coverage}


def _child_to_parent_links(
    schema: dict,
    child: str,
    parent: str,
    *,
    db_path: Path | None = None,
    cancel_event=None,
    deadline_mono=None,
) -> tuple[str, list[dict]]:
    paths = declared_metric_paths(schema, child, parent)
    if paths is None or len(paths) > 1:
        return "ambiguous", []
    if len(paths) == 1:
        return "ok", list(paths[0])
    try:
        link = resolve_metric_relationship(
            schema, parent, child,
            db_path=db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
    except (TimeoutError, InterruptedError):
        return "timeout", []
    if not link:
        return "missing", []
    # A declared FK in the reverse direction (parent -> child) or a composite PK column on `parent`
    # does not prove child -> parent M:1 unless `parent`'s join column is its sole PK (true 1:1).
    parent_pks = {c["name"].casefold() for c in (schema.get(parent) or {}).get("columns", []) if c.get("pk")}
    col_cf = str(link.get("entity_column") or "").casefold()
    if link.get("source") == "declared_fk" and parent_pks != {col_cf}:
        return "missing", []
    if len(parent_pks) > 1 and col_cf in parent_pks:
        return "missing", []
    return "ok", [link]


def resolve_contribution_plan(
    schema: dict,
    entity_table: str,
    fact_table: str,
    *,
    db_path: Path | None = None,
    cancel_event=None,
    deadline_mono=None,
) -> dict:
    """Resolve direct M:1 or 2-hop M:N association-bridge contribution proof between entity and fact."""
    empty = {
        "outcome": "missing",
        "kind": "none",
        "entity_table": entity_table,
        "fact_table": fact_table,
        "bridge_table": None,
        "needs_dedup": False,
        "links": [],
        "source": None,
        "coverage": None,
    }
    if not schema or not entity_table or not fact_table or entity_table == fact_table:
        return empty
    if any(t not in schema or schema[t].get("kind") == "index" for t in (entity_table, fact_table)):
        return empty

    # 1. Direct or multi-hop child -> parent paths
    paths = declared_metric_paths(schema, fact_table, entity_table)
    if paths is None:
        return {**empty, "outcome": "ambiguous"}
    if len(paths) == 1:
        return {
            **empty,
            "outcome": "ok",
            "kind": "direct_many_to_one",
            "links": list(paths[0]),
            "source": "declared_fk",
            "coverage": "declared",
        }
    if len(paths) > 1:
        return {**empty, "outcome": "ambiguous"}

    # 2. Direct single-hop verified/named key relationship
    try:
        direct = resolve_metric_relationship(
            schema, entity_table, fact_table,
            db_path=db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
    except (TimeoutError, InterruptedError):
        return {**empty, "outcome": "timeout"}
    if direct:
        return {
            **empty,
            "outcome": "ok",
            "kind": "direct_many_to_one",
            "links": [direct],
            "source": direct.get("source"),
            "coverage": direct.get("coverage"),
        }

    # 2b. Verified 2-hop child -> parent -> entity M:1 chain even when FKs are undeclared.
    two_hop_chains: list[list[dict]] = []
    timeout_hit = False
    for mid, mid_meta in sorted(schema.items()):
        if mid in {entity_table, fact_table} or mid_meta.get("kind") != "table":
            continue
        f_status, f_links = _child_to_parent_links(
            schema, fact_table, mid,
            db_path=db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
        if f_status == "timeout":
            timeout_hit = True
            break
        if f_status == "ambiguous":
            return {**empty, "outcome": "ambiguous"}
        if f_status != "ok":
            continue
        e_status, e_links = _child_to_parent_links(
            schema, mid, entity_table,
            db_path=db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
        if e_status == "timeout":
            timeout_hit = True
            break
        if e_status == "ambiguous":
            return {**empty, "outcome": "ambiguous"}
        if e_status != "ok":
            continue
        two_hop_chains.append([*f_links, *e_links])
    if timeout_hit:
        return {**empty, "outcome": "timeout"}
    if len(two_hop_chains) > 1:
        return {**empty, "outcome": "ambiguous"}
    if len(two_hop_chains) == 1:
        chain = two_hop_chains[0]
        sources = {lnk.get("source") for lnk in chain}
        coverages = [lnk.get("coverage") for lnk in chain if lnk.get("coverage")]
        return {
            **empty,
            "outcome": "ok",
            "kind": "direct_many_to_one",
            "links": chain,
            "source": "declared_fk" if sources == {"declared_fk"} else "verified_key",
            "coverage": "declared" if coverages and set(coverages) == {"declared"} else (coverages[0] if coverages else None),
        }

    # 3. Association bridge: entity <- bridge -> target (direct target or fact -> target)
    candidates: list[dict] = []
    for bridge, meta in sorted(schema.items()):
        if bridge in {entity_table, fact_table} or meta.get("kind") != "table" or not meta.get("foreign_keys"):
            continue
        ent_paths = declared_metric_paths(schema, bridge, entity_table)
        if not ent_paths or len(ent_paths) != 1:
            continue
        e_links = list(ent_paths[0])
        if any(link["fact_table"] == fact_table or link["entity_table"] == fact_table for link in e_links):
            continue

        # (a) bridge -> fact_table directly (e.g. directors <- movies_directors -> movies)
        fact_paths = declared_metric_paths(schema, bridge, fact_table)
        if fact_paths and len(fact_paths) == 1:
            f_links = list(fact_paths[0])
            if not any(link["entity_table"] == entity_table for link in f_links):
                bridge_pks = {c["name"].casefold() for c in meta.get("columns", []) if c.get("pk")}
                bridge_fk_cols = {
                    link["fact_column"].casefold()
                    for link in (*e_links, *f_links)
                    if link["fact_table"] == bridge
                }
                needs_dedup = not (bool(bridge_pks) and bridge_pks <= bridge_fk_cols)
                candidates.append({
                    **empty,
                    "outcome": "ok",
                    "kind": "association_bridge",
                    "bridge_table": bridge,
                    "needs_dedup": needs_dedup,
                    "links": [*e_links, *f_links],
                    "entity_links": e_links,
                    "fact_links": f_links,
                    "source": "declared_fk",
                    "coverage": "declared",
                })
                continue

        # (b) bridge -> hub <- fact_table (e.g. directors <- movies_directors -> movies <- movies_genres)
        hub_matches: list[dict] = []
        for hub, hub_meta in sorted(schema.items()):
            if hub in {entity_table, fact_table, bridge} or hub_meta.get("kind") != "table":
                continue
            b_to_hub = declared_metric_paths(schema, bridge, hub)
            f_to_hub = declared_metric_paths(schema, fact_table, hub)
            if not (b_to_hub and len(b_to_hub) == 1 and f_to_hub and len(f_to_hub) == 1):
                continue
            b_links = list(b_to_hub[0])
            f_links = list(f_to_hub[0])
            bridge_pks = {c["name"].casefold() for c in meta.get("columns", []) if c.get("pk")}
            bridge_fk_cols = {
                link["fact_column"].casefold()
                for link in (*e_links, *b_links)
                if link["fact_table"] == bridge
            }
            needs_dedup = not (bool(bridge_pks) and bridge_pks <= bridge_fk_cols)
            hub_matches.append({
                **empty,
                "outcome": "ok",
                "kind": "association_bridge",
                "bridge_table": bridge,
                "hub_table": hub,
                "needs_dedup": needs_dedup,
                "links": [*e_links, *b_links, *f_links],
                "entity_links": e_links,
                "fact_links": [*b_links, *f_links],
                "source": "declared_fk",
                "coverage": "declared",
            })
        if len(hub_matches) == 1:
            candidates.append(hub_matches[0])
        elif len(hub_matches) > 1:
            return {**empty, "outcome": "ambiguous"}

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        return {**empty, "outcome": "ambiguous"}

    # 4. Shared parent hub: entity -> hub <- fact across sibling children (with or without FKs)
    hub_candidates: list[dict] = []
    for hub, hub_meta in sorted(schema.items()):
        if hub in {entity_table, fact_table} or hub_meta.get("kind") != "table":
            continue
        e_status, e_links = _child_to_parent_links(
            schema, entity_table, hub,
            db_path=db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
        if e_status == "timeout":
            return {**empty, "outcome": "timeout"}
        if e_status != "ok" or any(
            lnk["fact_table"] == fact_table or lnk["entity_table"] == fact_table for lnk in e_links
        ):
            continue
        f_status, f_links = _child_to_parent_links(
            schema, fact_table, hub,
            db_path=db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
        if f_status == "timeout":
            return {**empty, "outcome": "timeout"}
        if f_status == "ambiguous":
            return {**empty, "outcome": "ambiguous"}
        if f_status != "ok" or any(
            lnk["entity_table"] == entity_table or lnk["fact_table"] == entity_table for lnk in f_links
        ):
            continue
        sources = {lnk.get("source") for lnk in (*e_links, *f_links)}
        coverages = [lnk.get("coverage") for lnk in (*e_links, *f_links) if lnk.get("coverage")]
        hub_candidates.append({
            **empty,
            "outcome": "ok",
            "kind": "shared_hub",
            "bridge_table": None,
            "hub_table": hub,
            "needs_dedup": True,
            "links": [*e_links, *f_links],
            "entity_links": e_links,
            "fact_links": f_links,
            "source": "declared_fk" if sources == {"declared_fk"} else "verified_key",
            "coverage": "declared" if coverages and set(coverages) == {"declared"} else (coverages[0] if coverages else None),
        })
    if len(hub_candidates) == 1:
        return hub_candidates[0]
    if len(hub_candidates) > 1:
        return {**empty, "outcome": "ambiguous"}
    return empty
