"""Prepare SQLite value samples offline (manual or automatic) and match question words to observed values."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import tempfile
from time import monotonic

from agent.grounding import contains_value, normalized_text
from db.inspector import quote, readonly, schema_from_connection
from db.manager import database_path

ROW_LIMIT = 96
COLUMN_LIMIT = 24
CACHE_BYTES = 1_000_000
_DATE_NAME = re.compile(r"(?:^|_)(?:date|time|timestamp|at|on|year|month|day)$", re.I)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?")
_ID_NAME = re.compile(r"(?:^id$|_id$|_key$|_code$)", re.I)
_FLAG_NAME = re.compile(r"^(?:is_|has_|can_|active$|enabled$|verified$)", re.I)


def _stamp(path):
    def signature(file):
        stat = file.stat()
        return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    try:
        wal = signature(Path(str(path) + "-wal"))
    except FileNotFoundError:
        wal = None
    return [signature(path), wal]


def _destination(path):
    return path.parent / ".profiles" / (path.stem + ".json")


def infer_column_role(col_meta: dict, sample_vals: list) -> str:
    """Deterministically infer a semantic column role without an LLM call."""
    name = col_meta["name"]
    col_type = (col_meta.get("type") or "").upper()
    if col_meta.get("pk") or _ID_NAME.search(name):
        return "identifier"
    if _FLAG_NAME.search(name) or "BOOL" in col_type:
        return "flag"
    if _DATE_NAME.search(name) or any(t in col_type for t in ("DATE", "TIME")):
        return "time"
    non_null = [v for v in sample_vals if v is not None]
    if non_null and all(isinstance(v, str) and _ISO_DATE.match(v) for v in non_null[:10]):
        return "time"
    if any(t in col_type for t in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE")):
        return "metric"
    unique_str = {str(v) for v in non_null if isinstance(v, str)}
    if 0 < len(unique_str) <= 2 and {u.lower() for u in unique_str} <= {"0", "1", "true", "false", "yes", "no", "y", "n"}:
        return "flag"
    if unique_str and max(len(u) for u in unique_str) > 80:
        return "text"
    if unique_str:
        return "dimension"
    return "other"


def write_cache_file(cache_path: Path, payload: dict) -> None:
    """Atomically write bounded profile JSON cache file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False).encode()
    if len(data) > CACHE_BYTES:
        raise ValueError("Selected samples exceed the profile size budget.")
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_bytes(data)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_cache_file(cache_path: Path) -> dict | None:
    """Safely read bounded profile JSON cache file, returning None if absent/invalid."""
    try:
        with cache_path.open("rb") as handle:
            raw = handle.read(CACHE_BYTES + 1)
        if len(raw) > CACHE_BYTES:
            return None
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _write_cache(path: Path, payload: dict) -> None:
    write_cache_file(_destination(path), payload)


def needs_profile_sampling(schema: dict | None) -> list[tuple[str, dict]]:
    """Return candidate (table, col_meta) pairs requiring value sampling."""
    candidates: list[tuple[str, dict]] = []
    for table, entry in (schema or {}).items():
        if entry.get("kind") != "table":
            continue
        for col in entry.get("columns", []):
            if not (col.get("pk") and _ID_NAME.search(col["name"])):
                candidates.append((table, col))
                if len(candidates) >= COLUMN_LIMIT:
                    return candidates
    return candidates


def profile_columns_from_fetcher(schema: dict, fetch_fn, *, max_seconds: float = 2.0) -> tuple[dict, list[dict]]:
    """Engine-agnostic column role inference and bounded categorical/date sampling."""
    deadline = monotonic() + max_seconds
    samples: list[dict] = []
    column_roles: dict[str, str] = {}
    picked = 0
    for table, entry in (schema or {}).items():
        if entry.get("kind") != "table" or monotonic() >= deadline or picked >= COLUMN_LIMIT:
            continue
        for col in entry.get("columns", []):
            if monotonic() >= deadline or picked >= COLUMN_LIMIT:
                break
            if col.get("pk") and _ID_NAME.search(col["name"]):
                column_roles[f"{table}.{col['name']}"] = "identifier"
                continue
            rows = list(fetch_fn(table, col["name"], ROW_LIMIT))
            role = infer_column_role(col, rows)
            column_roles[f"{table}.{col['name']}"] = role
            if role in {"dimension", "flag", "time"}:
                values = sorted({
                    v for v in rows
                    if isinstance(v, str) and 0 < len(v) <= 80 and all(ch.isprintable() for ch in v)
                })
                if values:
                    samples.append({"table": table, "column": col["name"], "role": role, "values": values[:30]})
                    picked += 1
    return column_roles, samples


def match_samples_to_question(samples: list[dict], schema: dict, question: str) -> list[dict]:
    """Match sampled stored values against question text with strict non-exhaustive provenance."""
    normalized = normalized_text(question)
    hits: list[dict] = []
    for sample in samples or []:
        table, column = sample.get("table", ""), sample.get("column", "")
        if column not in {c["name"] for c in (schema or {}).get(table, {}).get("columns", [])}:
            continue
        for value in sample.get("values") or []:
            if contains_value(normalized, str(value)):
                hits.append({"origin": "observed_value", "table": table, "column": column,
                             "stored_value": value, "exhaustive": False})
                if len(hits) == 12:
                    return hits
    return hits


def prepare(path, pairs):
    """Read at most ROW_LIMIT source rows per selected column. Never infer a complete domain."""
    pairs = list(dict.fromkeys(pairs))
    if len(pairs) > COLUMN_LIMIT:
        raise ValueError(f"Select at most {COLUMN_LIMIT} columns.")
    with closing(readonly(path)) as conn:
        conn.execute("BEGIN")
        stamp = _stamp(path)
        schema = schema_from_connection(conn)
        samples = []
        for table, column in pairs:
            entry = schema.get(table, {})
            if entry.get("kind") != "table" or column not in {c["name"] for c in entry["columns"]}:
                raise ValueError(f"Unknown physical table/column: {table}.{column}")
            rows = conn.execute(f"SELECT {quote(column)} FROM {quote(table)} LIMIT ?", (ROW_LIMIT,))
            values = sorted({v for v, in rows if isinstance(v, str) and 0 < len(v) <= 80
                             and all(ch.isprintable() for ch in v)})
            samples.append({"table": table, "column": column, "values": values})
        if stamp != _stamp(path):
            raise ValueError("Source changed during profiling. Repeat on a stable snapshot.")
    _write_cache(path, {"version": 1, "source": stamp, "samples": samples})
    return schema


def auto_prepare(path: Path, *, max_seconds: float = 2.0) -> dict:
    """Automatically profile up to COLUMN_LIMIT columns on any unfamiliar SQLite DB within max_seconds."""
    path = Path(path)
    with closing(readonly(path)) as conn:
        conn.execute("BEGIN")
        stamp = _stamp(path)
        schema = schema_from_connection(conn)
        column_roles, samples = profile_columns_from_fetcher(
            schema,
            lambda table, col_name, lim: [
                r[0] for r in conn.execute(f"SELECT {quote(col_name)} FROM {quote(table)} LIMIT ?", (lim,)).fetchall()
            ],
            max_seconds=max_seconds,
        )
        if stamp != _stamp(path):
            raise ValueError("Source changed during auto-profiling.")
    _write_cache(path, {"version": 1, "source": stamp, "auto": True, "roles": column_roles, "samples": samples})
    return {"schema": schema, "roles": column_roles, "samples": samples}


def probe_distinct_like(
    path: Path, table: str, column: str, term: str, *, limit: int = 10, deadline_mono: float | None = None
) -> list[str]:
    """Bounded read-only probe for high-cardinality columns beyond the initial 96-row sample."""
    if not term or not term.strip():
        return []
    with closing(readonly(Path(path), deadline_mono=deadline_mono)) as conn:
        schema = schema_from_connection(conn)
        entry = schema.get(table, {})
        if entry.get("kind") != "table" or column not in {c["name"] for c in entry.get("columns", [])}:
            return []
        pattern = f"%{term.strip().lower()}%"
        rows = conn.execute(
            f"SELECT DISTINCT {quote(column)} FROM {quote(table)} "
            f"WHERE LOWER(CAST({quote(column)} AS TEXT)) LIKE ? LIMIT ?",
            (pattern, limit),
        ).fetchall()
        return [str(r[0]) for r in rows if r[0] is not None]


def fresh_samples(path):
    """A missing, stale or unreadable cache contributes no evidence to a turn."""
    try:
        data = read_cache_file(_destination(path))
        if not data or data.get("version") != 1 or data.get("source") != _stamp(path):
            return []
        samples = data.get('samples')
        return [s for s in samples if isinstance(s, dict)] if isinstance(samples, list) else []
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return []


def value_hits(path, schema, question):
    return match_samples_to_question(fresh_samples(path), schema, question)


def describe(schema):
    for table, entry in schema.items():
        if entry.get("kind") not in {"table", "view"}:
            continue
        cols = [f"{c['name']} {c['type']}" + (" [PK]" if c.get("pk") else "") for c in entry["columns"]]
        print(f"{table} ({', '.join(cols)})")
        for fk in entry.get("foreign_keys", []):
            print(f"  {fk['from']} -> {fk['table']}.{fk['to'] or '(primary key)'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", help="SQLite database name in the configured Quarry workspace")
    parser.add_argument("--sample", action="append", nargs=2, metavar=("TABLE", "COLUMN"),
                        help="Replace the profile with samples from exactly these columns")
    parser.add_argument("--auto", action="store_true",
                        help="Automatically profile up to 24 categorical/date columns within 2 seconds")
    parser.add_argument("--question", help="Show which sampled values occur in this question")
    args = parser.parse_args()
    path = database_path(args.database)
    if args.sample:
        schema = prepare(path, [tuple(pair) for pair in args.sample])
    elif args.auto:
        schema = auto_prepare(path)["schema"]
    else:
        with closing(readonly(path)) as conn:
            schema = schema_from_connection(conn)
    describe(schema)
    if args.question:
        print(json.dumps(value_hits(path, schema, args.question), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
