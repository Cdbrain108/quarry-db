"""Native DuckDB analytical cache for large read-only SQLite databases."""

import hashlib
import json
import logging
import os
import re
import sqlite3
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import ContextVar

_OLAP_TYPE_CTX: ContextVar[tuple[dict[tuple[str, str], str], set[tuple[str, str]]] | None] = ContextVar('_OLAP_TYPE_CTX', default=None)
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from uuid import uuid4

import duckdb
import sqlglot
from sqlglot import exp

import config
from db.inspector import quote, readonly, schema_from_connection
from db.operation_lock import try_lock

_LOG = logging.getLogger(__name__)
_MIRROR_FORMAT = 3
_LOCKS_GUARD = threading.Lock()
_BUILDING: dict[str, tuple] = {}
_BUILD_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="olap-build")
_SCANNER_SETTINGS = {
    'autoinstall_known_extensions': False,
    'autoload_known_extensions': False,
    'allow_unsigned_extensions': False,
}


@dataclass(frozen=True)
class MirrorSnapshot:
    path: Path
    metadata: dict


def _escape_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _infer_sqlite_types(sconn: sqlite3.Connection, tables: list[tuple[str, dict]]) -> tuple[dict[tuple[str, str], str], set[tuple[str, str]]]:
    """Prove storage classes off-turn. A declared SQLite affinity is not a storage type."""
    inferred: dict[tuple[str, str], str] = {}
    mixed_columns: set[tuple[str, str]] = set()
    for table_name, meta in tables:
        names = [c['name'] for c in meta['columns']]
        checks = ', '.join(f'GROUP_CONCAT(DISTINCT typeof({quote(name)}))' for name in names)
        row = sconn.execute(f'SELECT {checks} FROM {quote(table_name)}').fetchone()
        for name, observed in zip(names, row):
            classes = set(observed.split(',')) - {'null'} if observed else set()
            if len(classes) > 1 or 'blob' in classes:
                mixed_columns.add((table_name.lower(), name.lower()))
            inferred[table_name, name] = {'integer': 'BIGINT', 'real': 'DOUBLE', 'text': 'VARCHAR'}.get(
                next(iter(classes)) if len(classes) == 1 else None, 'NULL',
            )
    return inferred, mixed_columns


def _manifest_path(sqlite_path: Path) -> Path:
    cache_dir = config.WORKSPACE_DIR / ".olap_cache"
    source_key = hashlib.sha256(os.fsencode(sqlite_path.resolve())).hexdigest()[:16]
    return cache_dir / f'{sqlite_path.stem}.{source_key}.v{_MIRROR_FORMAT}.meta.json'


def _generation_prefix(manifest: Path) -> str:
    return manifest.name.removesuffix('.meta.json') + '.'


def _sqlite_version_signature(sqlite_path: Path) -> dict | None:
    """Capture WAL-aware version metadata (main file + WAL size/mtime + change counter)."""
    try:
        st = sqlite_path.stat()
        with sqlite_path.open("rb") as fh:
            header = fh.read(28)
        counter = struct.unpack(">I", header[24:28])[0] if len(header) == 28 and header.startswith(b"SQLite format 3\x00") else None
        wal_path = Path(f"{sqlite_path}-wal")
        if wal_path.is_file():
            wst = wal_path.stat()
            wal_size = wst.st_size
            wal_mtime_ns = wst.st_mtime_ns if wal_size else None
        else:
            wal_size = 0
            wal_mtime_ns = None
        return {
            "device": st.st_dev,
            "file_id": st.st_ino,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "change_counter": counter,
            "wal_size": wal_size,
            "wal_mtime_ns": wal_mtime_ns,
        }
    except OSError:
        return None


def _read_meta(meta_path: Path) -> dict | None:
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return metadata if isinstance(metadata, dict) else None
    except (OSError, ValueError):
        return None


def fresh_mirror(sqlite_path: Path) -> MirrorSnapshot | None:
    manifest = _manifest_path(sqlite_path)
    meta = _read_meta(manifest)
    if not meta or meta.get('format') != _MIRROR_FORMAT or meta.get('source') != str(sqlite_path.resolve()):
        return None
    generation = meta.get('generation')
    if not isinstance(generation, str) or len(generation) != 32 or any(c not in '0123456789abcdef' for c in generation):
        return None
    path = manifest.with_name(f'{_generation_prefix(manifest)}{generation}.duckdb')
    source_version = _sqlite_version_signature(sqlite_path)
    if source_version is not None and meta.get('source_version') == source_version and path.is_file():
        return MirrorSnapshot(path, meta)
    return None


def invalidate_duckdb_cache(sqlite_path: Path) -> None:
    """Unpublish the snapshot without waiting on a builder or disturbing an open reader."""
    _manifest_path(sqlite_path).unlink(missing_ok=True)


def _prune_generations(manifest: Path, keep: Path) -> None:
    prefix = _generation_prefix(manifest)
    for path in manifest.parent.iterdir():
        if path != keep and path.name.startswith(prefix) and path.suffix == '.duckdb':
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # Windows keeps an open DuckDB file until its reader exits. Retry at the next publication.
                continue


def _is_selective_sqlite_lookup(sconn: sqlite3.Connection, sql: str, tree: exp.Expression) -> bool:
    has_join = tree.find(exp.Join) is not None
    has_group = tree.find(exp.Group, exp.Having, exp.Window, exp.AggFunc) is not None
    has_where = tree.find(exp.Where) is not None
    if has_join or has_group or not has_where:
        return False
    if len(list(tree.find_all(exp.Select))) != 1 or not isinstance(tree, exp.Select):
        return False
    try:
        plan_rows = sconn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
    except sqlite3.Error:
        return False
    if len(plan_rows) != 1:
        return False
    detail = str(plan_rows[0][-1]).upper()
    if not detail.startswith('SEARCH ') or '=?' not in detail:
        return False
    if 'USING INTEGER PRIMARY KEY' in detail:
        return True
    limit = tree.args.get('limit')
    # A bounded equality index seek can stop without sorting or filtering a range.
    where = tree.args['where'].this
    return (isinstance(where, exp.EQ) and not tree.args.get('offset') and not tree.args.get('distinct')
            and limit is not None and limit.expression.is_int and 0 <= int(limit.expression.this) <= 20)


def _literal_suffix(node):
    """A literal numeric/punctuation suffix has no case-folding or escape ambiguity."""
    literal = node.expression
    if not isinstance(node.this, exp.Column) or not isinstance(literal, exp.Literal) or not literal.is_string:
        return None
    parent = node.parent
    while isinstance(parent, (exp.And, exp.Or, exp.Not, exp.Paren)):
        parent = parent.parent
    if isinstance(parent, exp.Where) and re.fullmatch(r'%[-0-9 .():/]+', literal.this):
        return literal.this[1:]
    return None


def _safe_casefolded_like(node) -> bool:
    """Explicit LOWER/UPPER wrapping on LHS with matching-case literal and no backslash is SQLite/DuckDB parity-safe."""
    if not isinstance(node, exp.Like) or node.args.get("escape"):
        return False
    literal = node.expression
    if not isinstance(literal, exp.Literal) or not literal.is_string:
        return False
    pat = literal.this
    if "\\" in pat:
        return False
    lhs = node.this.unnest() if node.this is not None else None
    if isinstance(lhs, exp.Lower):
        return not any("A" <= ch <= "Z" for ch in pat)
    if isinstance(lhs, exp.Upper):
        return not any("a" <= ch <= "z" for ch in pat)
    return False


_INT_SQL_TYPES = ("INT", "BIGINT", "SMALLINT", "TINYINT", "MEDIUMINT", "INTEGER")
_FLOAT_SQL_TYPES = ("REAL", "FLOA", "DOUB")


def _sqlite_schema_types(sconn, table_names: set[str]) -> tuple[set[str], dict[tuple[str, str], str]]:
    """Return (existing_tables_lower, {(table_lower, col_lower): 'int'|'float'|'other'})."""
    existing = {
        r[0].lower()
        for r in sconn.execute("SELECT name FROM sqlite_schema WHERE type IN ('table', 'view')").fetchall()
    }
    col_types: dict[tuple[str, str], str] = {}
    for tbl in table_names:
        t_low = tbl.lower()
        if t_low not in existing:
            continue
        for _, cname, ctype, *_ in sconn.execute(f"PRAGMA table_info({quote(tbl)})").fetchall():
            up = str(ctype or "").upper()
            if any(tok in up for tok in _FLOAT_SQL_TYPES):
                aff = "float"
            elif any(tok in up for tok in _INT_SQL_TYPES):
                aff = "int"
            else:
                aff = "other"
            col_types[(t_low, str(cname).lower())] = aff
    return existing, col_types


def _select_alias_tables(select: exp.Select) -> dict[str, str]:
    sources: dict[str, str] = {}
    from_ = select.args.get("from_")
    if from_ and isinstance(from_.this, exp.Table) and from_.this.name:
        sources[from_.this.alias_or_name.lower()] = from_.this.name.lower()
    for join in select.args.get("joins") or []:
        if isinstance(join.this, exp.Table) and join.this.name:
            sources[join.this.alias_or_name.lower()] = join.this.name.lower()
    return sources


def _collect_cte_affinities(tree, col_types: dict[tuple[str, str], str], mixed_cols: set[tuple[str, str]]) -> dict[str, dict[str, str]]:
    cte_aff: dict[str, dict[str, str]] = {}
    with_ = tree.args.get("with_") if isinstance(tree, exp.Expression) else None
    if not with_:
        return cte_aff
    for cte in with_.expressions or []:
        name = (cte.alias_or_name or "").lower()
        inner = cte.this
        if not name or not isinstance(inner, exp.Select):
            continue
        inner_sources = _select_alias_tables(inner)
        cols: dict[str, str] = {}
        for proj in inner.selects:
            alias = (proj.alias_or_name or "").lower()
            if alias:
                cols[alias] = _expr_affinity(proj.unalias(), inner_sources, cte_aff, col_types, mixed_cols)
        cte_aff[name] = cols
    return cte_aff


def _expr_affinity(
    node: exp.Expression | None,
    alias_tables: dict[str, str],
    cte_affinities: dict[str, dict[str, str]],
    col_types: dict[tuple[str, str], str],
    mixed_cols: set[tuple[str, str]],
) -> str:
    """Infer SQLite numeric affinity ('int', 'float', or 'unknown') for division parity."""
    if node is None:
        return "unknown"
    node = node.unnest()
    if isinstance(node, exp.Literal):
        if node.is_string:
            return "unknown"
        text = str(node.this or "")
        return "float" if ("." in text or "e" in text.lower()) else "int"
    if isinstance(node, (exp.Neg, exp.Nullif, exp.Abs)):
        return _expr_affinity(node.this, alias_tables, cte_affinities, col_types, mixed_cols)
    if isinstance(node, (exp.Cast, exp.TryCast)):
        up = str(node.to or "").upper()
        if any(tok in up for tok in _FLOAT_SQL_TYPES):
            return "float"
        if any(tok in up for tok in _INT_SQL_TYPES):
            return "int"
        return "unknown"
    if isinstance(node, (exp.Avg, exp.Stddev, exp.Variance)):
        return "float"
    if isinstance(node, exp.Count):
        return "int"
    if isinstance(node, (exp.Sum, exp.Max, exp.Min)):
        return _expr_affinity(node.this, alias_tables, cte_affinities, col_types, mixed_cols)
    if isinstance(node, (exp.Greatest, exp.Least)):
        args = [node.this, *(node.expressions or [])]
        affs = {_expr_affinity(a, alias_tables, cte_affinities, col_types, mixed_cols) for a in args if a is not None}
        if not affs or "unknown" in affs:
            return "unknown"
        return "float" if "float" in affs else "int"
    if isinstance(node, exp.Case):
        vals = [b.args.get("true") for b in (node.args.get("ifs") or []) if b.args.get("true") is not None]
        default = node.args.get("default")
        if default is not None and not isinstance(default, exp.Null):
            vals.append(default)
        non_null = [v for v in vals if not isinstance(v.unnest(), exp.Null)]
        if not non_null:
            return "unknown"
        affs = {_expr_affinity(v, alias_tables, cte_affinities, col_types, mixed_cols) for v in non_null}
        if "unknown" in affs:
            return "unknown"
        return "float" if "float" in affs else "int"
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        la = _expr_affinity(node.this, alias_tables, cte_affinities, col_types, mixed_cols)
        ra = _expr_affinity(node.expression, alias_tables, cte_affinities, col_types, mixed_cols)
        if "float" in (la, ra):
            return "float"
        if la == "int" and ra == "int":
            return "int"
        return "unknown"
    if isinstance(node, (exp.Mod, exp.IntDiv)):
        la = _expr_affinity(node.this, alias_tables, cte_affinities, col_types, mixed_cols)
        ra = _expr_affinity(node.expression, alias_tables, cte_affinities, col_types, mixed_cols)
        return "int" if (la == "int" and ra == "int") else "unknown"
    if isinstance(node, exp.Coalesce):
        args = [node.this, *(node.expressions or [])]
        affs = {_expr_affinity(a, alias_tables, cte_affinities, col_types, mixed_cols) for a in args if a is not None and not isinstance(a.unnest(), exp.Null)}
        if not affs or "unknown" in affs:
            return "unknown"
        return "float" if "float" in affs else "int"
    if isinstance(node, exp.Round):
        return "float" if node.args.get("decimals") is not None or _expr_affinity(node.this, alias_tables, cte_affinities, col_types, mixed_cols) == "float" else "unknown"
    if isinstance(node, exp.Column):
        col_low = node.name.lower()
        candidates = (
            [alias_tables[node.table.lower()]]
            if node.table and node.table.lower() in alias_tables
            else ([] if node.table else list(dict.fromkeys(alias_tables.values())))
        )
        matched_affs = set()
        for src in candidates:
            if src in cte_affinities and col_low in cte_affinities[src]:
                matched_affs.add(cte_affinities[src][col_low])
            elif (src, col_low) in mixed_cols:
                return "unknown"
            elif (src, col_low) in col_types:
                aff = col_types[(src, col_low)]
                if aff in ("int", "float"):
                    matched_affs.add(aff)
                else:
                    return "unknown"
        return next(iter(matched_affs)) if len(matched_affs) == 1 else "unknown"
    if isinstance(node, exp.Subquery) and isinstance(node.this, exp.Select) and len(node.this.selects) == 1:
        sub_sources = {**alias_tables, **_select_alias_tables(node.this)}
        return _expr_affinity(node.this.selects[0].unalias(), sub_sources, cte_affinities, col_types, mixed_cols)
    return "unknown"


def _division_modes(tree, col_types: dict[tuple[str, str], str], mixed_cols: set[tuple[str, str]]) -> tuple[bool, list[tuple[exp.Div, str]]]:
    """Classify every Div node in tree as 'float' or 'int'; return (all_known, pairs)."""
    cte_aff = _collect_cte_affinities(tree, col_types, mixed_cols)
    modes: list[tuple[exp.Div, str]] = []
    for div_node in tree.find_all(exp.Div):
        parent_sel = div_node.find_ancestor(exp.Select)
        alias_tables = _select_alias_tables(parent_sel) if isinstance(parent_sel, exp.Select) else {}
        la = _expr_affinity(div_node.this, alias_tables, cte_aff, col_types, mixed_cols)
        ra = _expr_affinity(div_node.expression, alias_tables, cte_aff, col_types, mixed_cols)
        if "float" in (la, ra):
            modes.append((div_node, "float"))
        elif la == "int" and ra == "int":
            modes.append((div_node, "int"))
        else:
            return False, modes
    return True, modes


def _duckdb_read_sql(sql, col_types: dict[tuple[str, str], str] | None = None, mixed_cols: set[tuple[str, str]] | None = None):
    if col_types is None and mixed_cols is None:
        ctx = _OLAP_TYPE_CTX.get()
        if ctx is not None:
            col_types, mixed_cols = ctx
    tree = sqlglot.parse_one(sql, read='sqlite')
    for node in list(tree.find_all(exp.Like)):
        if (suffix := _literal_suffix(node)) is not None:
            # SQLite LIKE stops at the first NUL. DuckDB strings can contain NULs too.
            prefix = exp.Anonymous(this='split_part', expressions=[node.this.copy(), exp.Anonymous(
                this='chr', expressions=[exp.Literal.number(0)]), exp.Literal.number(1)])
            test = exp.Anonymous(this='ends_with', expressions=[prefix, exp.Literal.string(suffix)])
            node.replace(exp.Not(this=test) if node.args.get('negate') else test)
        elif _safe_casefolded_like(node):
            prefix = exp.Anonymous(this='split_part', expressions=[node.this.copy(), exp.Anonymous(
                this='chr', expressions=[exp.Literal.number(0)]), exp.Literal.number(1)])
            pat = node.expression.this
            if pat.startswith("%") and pat.endswith("%") and len(pat) > 2 and "%" not in pat[1:-1] and "_" not in pat[1:-1]:
                test = exp.GT(
                    this=exp.Anonymous(this='strpos', expressions=[prefix, exp.Literal.string(pat[1:-1])]),
                    expression=exp.Literal.number(0),
                )
                node.replace(exp.Not(this=test) if node.args.get('negate') else test)
            else:
                node.set("this", prefix)
    for fn in list(tree.find_all(exp.Anonymous)):
        if fn.name.lower() == "total" and len(fn.expressions or []) == 1:
            inner = fn.expressions[0].copy()
            fn.replace(exp.Coalesce(
                this=exp.Sum(this=exp.Cast(this=inner, to=exp.DataType.build("DOUBLE"))),
                expressions=[exp.Literal.number("0.0")],
            ))
    cte_aff = _collect_cte_affinities(tree, col_types or {}, mixed_cols or set())
    for div_node in reversed(list(tree.find_all(exp.Div))):
        parent_sel = div_node.find_ancestor(exp.Select)
        alias_tables = _select_alias_tables(parent_sel) if isinstance(parent_sel, exp.Select) else {}
        la = _expr_affinity(div_node.this, alias_tables, cte_aff, col_types or {}, mixed_cols or set())
        ra = _expr_affinity(div_node.expression, alias_tables, cte_aff, col_types or {}, mixed_cols or set())
        if "float" in (la, ra):
            denom = div_node.expression
            if not isinstance(denom.unnest(), exp.Nullif):
                div_node.set("expression", exp.Nullif(this=denom.copy(), expression=exp.Literal.number("0.0")))
        elif la == "int" and ra == "int":
            div_node.replace(exp.IntDiv(
                this=exp.Cast(this=div_node.this.copy(), to=exp.DataType.build("BIGINT")),
                expression=exp.Nullif(
                    this=exp.Cast(this=div_node.expression.copy(), to=exp.DataType.build("BIGINT")),
                    expression=exp.Literal.number(0),
                ),
            ))
    return tree.sql(dialect='duckdb')


def _evaluate_olap_eligibility(sqlite_path: Path, statements: list[str], meta: dict | None = None) -> tuple[bool, str]:
    """Decide whether to route read statements to DuckDB OLAP or fall back to SQLite."""
    views = {v.lower() for v in (meta or {}).get("views", [])}
    mixed_cols = {(t.lower(), c.lower()) for t, c in (meta or {}).get("mixed_columns", [])}
    try:
        with closing(readonly(sqlite_path)) as sconn:
            if sconn.execute("SELECT 1 FROM sqlite_schema WHERE sql LIKE '%COLLATE%' LIMIT 1").fetchone():
                return False, "schema_nocase"
            if not views:
                views = {r[0].lower() for r in sconn.execute("SELECT name FROM sqlite_schema WHERE type = 'view'").fetchall()}
            trees = []
            all_tables: set[str] = set()
            for sql in statements:
                try:
                    tree = sqlglot.parse_one(sql, read="sqlite")
                except sqlglot.errors.ParseError:
                    return False, "parse_error"
                trees.append((sql, tree))
                all_tables.update(t.name for t in tree.find_all(exp.Table) if t.name)
            _, col_types = _sqlite_schema_types(sconn, all_tables)

            for sql, tree in trees:
                if (tree.find(exp.Collate, exp.Glob, exp.Typeof) or
                        any(_literal_suffix(node) is None and not _safe_casefolded_like(node)
                            for node in tree.find_all(exp.Like))):
                    return False, "sqlite_collation_or_glob"
                for fn in tree.find_all(exp.Anonymous):
                    if fn.name.lower() in {"unicode", "match", "regexp", "json_each", "json_tree", "strftime", "julianday", "typeof", "printf"}:
                        return False, f"sqlite_fn_{fn.name.lower()}"
                div_ok, _ = _division_modes(tree, col_types, mixed_cols)
                if not div_ok:
                    return False, "olap_division_unknown_affinity"
                referenced_tables = {t.name.lower() for t in tree.find_all(exp.Table) if t.name}
                if referenced_tables & views:
                    return False, "sqlite_view"
                if referenced_tables & {t for t, _ in mixed_cols}:
                    return False, 'mixed_storage_classes'
                if _is_selective_sqlite_lookup(sconn, sql, tree):
                    return False, "selective_sqlite_lookup"
    except sqlite3.Error:
        return False, "sqlite_inspect_error"
    return True, "olap_eligible"


def _should_use_olap(sqlite_path: Path, statements: list[str], meta: dict | None = None) -> bool:
    ok, _ = _evaluate_olap_eligibility(sqlite_path, statements, meta)
    return ok


def _adaptive_duckdb_limits() -> tuple[int, str]:
    """Return safe (threads, memory_limit) tuned for the host's CPU and RAM."""
    threads = max(1, min(4, os.cpu_count() or 2))
    total_mb = 0
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_mb = int((pages * page_size) // (1024 * 1024))
        elif os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = int(stat.ullTotalPhys // (1024 * 1024))
    except Exception:
        total_mb = 0
    if total_mb <= 0:
        return threads, "512MB"
    # Keep <=45% of physical RAM on small hosts (e.g. ~430MB on 1GB e2-micro), up to 2GB on >=8GB hosts.
    ceiling_mb = 2048 if total_mb >= 8192 else 1024
    cap_mb = max(320, min(ceiling_mb, int(total_mb * 0.45)))
    return threads, f"{cap_mb}MB"


def _apply_duckdb_pragmas(conn, cache_dir: Path) -> None:
    threads, memory_limit = _adaptive_duckdb_limits()
    tmp_dir = cache_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    conn.execute(f"SET threads TO {threads}")
    conn.execute(f"SET memory_limit = '{memory_limit}'")
    conn.execute(f"SET temp_directory = '{_escape_path(tmp_dir)}'")


def open_mirror_reader(sqlite_path: Path, mirror: MirrorSnapshot):
    conn = duckdb.connect(str(mirror.path), read_only=True, config=_SCANNER_SETTINGS)
    try:
        # The connection pins this immutable generation. Reject changes before that pin was acquired.
        if _sqlite_version_signature(sqlite_path) != mirror.metadata['source_version']:
            raise OSError('The SQLite source changed while opening its analytical cache.')
        _apply_duckdb_pragmas(conn, mirror.path.parent)
        conn.execute('SET enable_external_access = false')
        return conn
    except BaseException:
        conn.close()
        raise


@contextmanager
def duckdb_interrupt_guard(
    conn,
    *,
    timeout_sec: float | None = None,
    deadline_mono: float | None = None,
    cancel_event: threading.Event | None = None,
):
    """Attach immediate cancel_event watcher + deadline timer to interrupt DuckDB cleanly."""
    if timeout_sec is not None and deadline_mono is not None:
        eff_deadline = min(monotonic() + timeout_sec, deadline_mono)
    elif timeout_sec is not None:
        eff_deadline = monotonic() + timeout_sec
    else:
        eff_deadline = deadline_mono

    done = threading.Event()
    conn_lock = threading.Lock()
    state = {"closed": False, "reason": None}

    def safe_interrupt(reason: str) -> None:
        with conn_lock:
            if state["closed"]:
                return
            if state["reason"] is None:
                state["reason"] = reason
            try:
                conn.interrupt()
            except Exception:
                pass

    if cancel_event is not None and cancel_event.is_set():
        safe_interrupt("cancelled")
        raise duckdb.InterruptException("cancelled")
    if eff_deadline is not None and monotonic() >= eff_deadline:
        safe_interrupt("timeout")
        raise duckdb.InterruptException("timeout")

    timer = None
    watcher = None
    if cancel_event is not None:
        def _watch() -> None:
            while not done.is_set():
                if cancel_event.is_set():
                    safe_interrupt("cancelled")
                    return
                if eff_deadline is not None:
                    rem = eff_deadline - monotonic()
                    if rem <= 0:
                        safe_interrupt("timeout")
                        return
                    wait_for = min(0.005, rem)
                else:
                    wait_for = 0.005
                if cancel_event.wait(timeout=wait_for):
                    safe_interrupt("cancelled")
                    return

        watcher = threading.Thread(target=_watch, name="duckdb-cancel-watch", daemon=True)
        watcher.start()
    elif eff_deadline is not None:
        rem = max(0.001, eff_deadline - monotonic())
        timer = threading.Timer(rem, lambda: safe_interrupt("timeout"))
        timer.daemon = True
        timer.start()

    try:
        yield state
        if (cancel_event is not None and cancel_event.is_set()) or (eff_deadline is not None and monotonic() >= eff_deadline):
            raise duckdb.InterruptException('read interrupted')
    finally:
        done.set()
        with conn_lock:
            state["closed"] = True
        if timer is not None:
            timer.cancel()
            timer.join(timeout=0.05)
        if watcher is not None:
            watcher.join(timeout=0.05)


def _attach_scanner(conn, sqlite_path: Path) -> bool:
    try:
        conn.execute('LOAD sqlite')
    except duckdb.Error:
        _LOG.info('olap_scanner_unavailable db=%s; using the local SQLite reader', sqlite_path.stem)
        return False
    conn.execute(f"ATTACH '{_escape_path(sqlite_path)}' AS quarry_source (TYPE sqlite, READ_ONLY)")
    return True


def _copy_native_table(conn, table: str, columns: dict[str, str]) -> bool:
    attached = f'quarry_source.main.{table}'
    declared = {row[0]: row[1] for row in conn.execute(f'DESCRIBE SELECT * FROM {attached}').fetchall()}
    if any(kind != 'NULL' and declared.get(name) != kind for name, kind in columns.items()):
        return False
    projection = ', '.join(quote(name) if kind != 'NULL' else f'CAST(NULL AS VARCHAR) AS {quote(name)}'
                           for name, kind in columns.items())
    conn.execute(f'CREATE TABLE {table} AS SELECT {projection} FROM {attached}')
    return True


def _copy_sqlite_table(conn, source: sqlite3.Connection, name: str, columns: dict[str, str]) -> None:
    # The native scanner uses affinities. Read the original Python values for any mismatched table.
    import pandas as pd

    dtypes = {'BIGINT': 'Int64', 'DOUBLE': 'Float64', 'VARCHAR': 'string', 'NULL': 'string'}
    fields = ', '.join(f'{quote(col)} {"VARCHAR" if kind == "NULL" else kind}' for col, kind in columns.items())
    conn.execute(f'CREATE TABLE {quote(name)} ({fields})')
    projection = ', '.join(quote(col) if kind != 'NULL' else 'NULL' for col, kind in columns.items())
    cursor = source.execute(f'SELECT {projection} FROM {quote(name)}')
    while rows := cursor.fetchmany(65_536):
        batch = pd.DataFrame({col: pd.array(values, dtype=dtypes[kind])
                              for (col, kind), values in zip(columns.items(), zip(*rows))})
        conn.append(name, batch)


def ensure_duckdb_cache(sqlite_path: Path) -> Path | None:
    """Build off-turn and atomically publish an immutable, source-versioned mirror."""
    signature = _sqlite_version_signature(sqlite_path)
    if signature is None or signature['size'] < config.OLAP_CACHE_MIN_BYTES:
        return None
    if existing := fresh_mirror(sqlite_path):
        return existing.path

    manifest = _manifest_path(sqlite_path)
    build_lock = try_lock(manifest.with_suffix('.build.sqlite'))
    if build_lock is None:
        return None  # Another process is already building this source.
    with closing(build_lock):
        if existing := fresh_mirror(sqlite_path):
            return existing.path
        generation = uuid4().hex
        cache_path = manifest.with_name(f'{_generation_prefix(manifest)}{generation}.duckdb')
        tmp_path = cache_path.with_name(f'.{cache_path.name}.tmp')
        tmp_manifest = manifest.with_name(f'.{manifest.name}.{generation}.tmp')
        published = False
        try:
            with closing(readonly(sqlite_path, deadline_mono=monotonic() + 3600)) as source:
                source.execute('BEGIN')
                schema = schema_from_connection(source)
                tables = [(name, meta) for name, meta in schema.items() if meta['kind'] == 'table']
                if not tables:
                    return None
                inferred, mixed = _infer_sqlite_types(source, tables)
                with closing(duckdb.connect(str(tmp_path), config=_SCANNER_SETTINGS)) as conn:
                    _apply_duckdb_pragmas(conn, manifest.parent)
                    scanner = _attach_scanner(conn, sqlite_path)
                    for name, meta in tables:
                        columns = {c['name']: inferred[name, c['name']] for c in meta['columns']}
                        if not scanner or not _copy_native_table(conn, quote(name), columns):
                            _copy_sqlite_table(conn, source, name, columns)

            if _sqlite_version_signature(sqlite_path) != signature:
                return None
            tmp_manifest.write_text(json.dumps({
                'format': _MIRROR_FORMAT,
                'source': str(sqlite_path.resolve()),
                'source_version': signature,
                'generation': generation,
                'views': [name.lower() for name, meta in schema.items() if meta['kind'] == 'view'],
                'mixed_columns': sorted(mixed),
            }), encoding='utf-8')
            os.replace(tmp_path, cache_path)
            os.replace(tmp_manifest, manifest)
            published = True
        except (duckdb.Error, sqlite3.Error, OSError, ValueError, RuntimeError) as exc:
            _LAST_BUILD_ERRORS[sqlite_path.stem] = f'{type(exc).__name__}: {str(exc).splitlines()[0][:200]}'
            _LOG.warning('olap_cache_build_failed db=%s error=%s', sqlite_path.stem, _LAST_BUILD_ERRORS[sqlite_path.stem])
            return None
        finally:
            for pending in (tmp_path, Path(f'{tmp_path}.wal'), tmp_manifest):
                pending.unlink(missing_ok=True)
            if not published:
                cache_path.unlink(missing_ok=True)

        _prune_generations(manifest, cache_path)
        _LAST_BUILD_ERRORS.pop(sqlite_path.stem, None)
        return cache_path


def schedule_olap_refresh(sqlite_path: Path) -> bool:
    """Trigger a deduplicated background DuckDB snapshot build for an eligible database."""
    sig = _sqlite_version_signature(sqlite_path)
    if sig is None or sig["size"] < config.OLAP_CACHE_MIN_BYTES or fresh_mirror(sqlite_path) is not None:
        return False
    version_key = tuple(sig.values())
    key = str(sqlite_path.resolve())
    with _LOCKS_GUARD:
        if _BUILDING.get(key) == version_key:
            return False
        _BUILDING[key] = version_key

    def _run():
        try:
            ensure_duckdb_cache(sqlite_path)
        finally:
            with _LOCKS_GUARD:
                if _BUILDING.get(key) == version_key:
                    _BUILDING.pop(key, None)

    _BUILD_EXECUTOR.submit(_run)
    return True


_LAST_BUILD_ERRORS: dict[str, str] = {}
SQLITE_FALLBACK_FLOOR_SEC = 3.0
SQLITE_FALLBACK_MAX_MB = 250.0
SQLITE_FALLBACK_TIGHT_MB = 100.0
SQLITE_FALLBACK_TIGHT_SEC = 12.0


def get_olap_health() -> dict:
    """Expose OLAP cache build status and last errors for /api/health."""
    return {
        "ready": not _LAST_BUILD_ERRORS,
        "last_build_errors": dict(_LAST_BUILD_ERRORS),
    }


def _normalize_duckdb_aggregate_ordering(sqlite_sql: str) -> str | None:
    """Rewrite ORDER BY <projected aggregate expr> to ORDER BY <select alias> across selects for stricter DuckDB binding."""
    try:
        tree = sqlglot.parse_one(sqlite_sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    changed = False
    for select in tree.find_all(exp.Select):
        order = select.args.get("order")
        if not order:
            continue
        aliases: dict[str, str] = {}
        for expr in select.expressions:
            if isinstance(expr, exp.Alias) and expr.alias:
                aliases[expr.this.sql(dialect="sqlite").casefold()] = expr.alias
        if not aliases:
            continue
        for ordered in order.expressions:
            key = ordered.this.sql(dialect="sqlite").casefold()
            if key in aliases:
                ordered.set("this", exp.column(aliases[key]))
                changed = True
    return tree.sql(dialect="sqlite") if changed else None


def _preflight_bind_duckdb(conn, sqlite_sql: str) -> tuple[str | None, str | None]:
    """Transpile SQLite SQL to DuckDB and validate binding with EXPLAIN (repairing aggregate ordering once)."""
    candidates = [sqlite_sql]
    repaired = _normalize_duckdb_aggregate_ordering(sqlite_sql)
    if repaired and repaired != sqlite_sql:
        candidates.append(repaired)
    last_err = None
    for candidate in candidates:
        try:
            duck_sql = _duckdb_read_sql(candidate)
            conn.execute(f"EXPLAIN {duck_sql}").fetchall()
            return duck_sql, None
        except duckdb.InterruptException:
            raise
        except Exception as exc:
            first_line = str(exc).splitlines()[0][:200] if str(exc) else ""
            last_err = f"{type(exc).__name__}: {first_line}"
    return None, last_err


def _conjunctive_eqs(node: exp.Expression | None) -> list[exp.EQ]:
    if node is None:
        return []
    node = node.unnest()
    if isinstance(node, exp.And):
        return _conjunctive_eqs(node.this) + _conjunctive_eqs(node.expression)
    return [node] if isinstance(node, exp.EQ) else []


def _unaggregated_base_columns(node: exp.Expression | None) -> list[exp.Column]:
    if node is None or isinstance(node, (exp.AggFunc, exp.Window, exp.Subquery, exp.Select)):
        return []
    if isinstance(node, exp.Column) and not node.is_star:
        return [node]
    out: list[exp.Column] = []
    for child in node.iter_expressions():
        out.extend(_unaggregated_base_columns(child))
    return out


def _grouped_dimension_sql(source, sql):
    """Add displayed/sorted columns functionally fixed by unique keys across joins and CTEs."""
    from db.relationships import _unique_index

    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
    except sqlglot.errors.SqlglotError:
        return None
    existing_tables = {
        r[0].lower(): r[0]
        for r in source.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall()
    }
    table_info_cache: dict[str, dict[str, tuple[str, str]]] = {}
    unique_cache: dict[tuple[str, str], bool] = {}

    def col_info(tbl_exact: str) -> dict[str, tuple[str, str]]:
        key = tbl_exact.lower()
        if key not in table_info_cache:
            rows = source.execute(f"PRAGMA table_info({quote(tbl_exact)})").fetchall()
            table_info_cache[key] = {str(r[1]).casefold(): (str(r[1]), str(r[2] or "").upper()) for r in rows}
        return table_info_cache[key]

    def is_unique(tbl_exact: str, exact_col: str) -> bool:
        k = (tbl_exact.lower(), exact_col.casefold())
        if k not in unique_cache:
            unique_cache[k] = _unique_index(source, tbl_exact, exact_col)
        return unique_cache[k]

    changed = False
    for select in tree.find_all(exp.Select):
        group = select.args.get('group')
        if (not group or any(group.args.get(k) for k in ('rollup', 'cube', 'grouping_sets', 'totals'))
                or group.args.get('all')):
            continue
        aliases: dict[str, str] = {}
        from_ = select.args.get('from_')
        if from_ and isinstance(from_.this, exp.Table) and from_.this.name:
            if (low := from_.this.name.lower()) in existing_tables:
                aliases[from_.this.alias_or_name.casefold()] = existing_tables[low]
        joins = select.args.get('joins') or []
        for join in joins:
            if isinstance(join.this, exp.Table) and join.this.name:
                if (low := join.this.name.lower()) in existing_tables:
                    aliases[join.this.alias_or_name.casefold()] = existing_tables[low]
        if not aliases:
            continue

        def resolve_col(col: exp.Column) -> tuple[str, str, str] | None:
            cname = col.name.casefold()
            if col.table:
                al = col.table.casefold()
                tbl = aliases.get(al)
                if not tbl or cname not in col_info(tbl):
                    return None
                return al, col_info(tbl)[cname][0], col_info(tbl)[cname][1]
            matches = [(al, tbl) for al, tbl in aliases.items() if cname in col_info(tbl)]
            if len(matches) != 1:
                return None
            al, tbl = matches[0]
            return al, col_info(tbl)[cname][0], col_info(tbl)[cname][1]

        select_aliases: dict[str, exp.Expression] = {
            p.alias.casefold(): p.unalias()
            for p in select.selects
            if isinstance(p, exp.Alias) and p.alias
        }
        grouped_pairs: set[tuple[str, str]] = set()
        fixed_cols: dict[str, set[str]] = {al: set() for al in aliases}

        def record_group_node(node: exp.Expression) -> None:
            node = node.unnest()
            if isinstance(node, exp.Literal) and node.is_int:
                idx = int(node.this) - 1
                if 0 <= idx < len(select.selects):
                    record_group_node(select.selects[idx].unalias())
                return
            if isinstance(node, exp.Column):
                if not node.table and node.name.casefold() in select_aliases:
                    inner = select_aliases[node.name.casefold()]
                    if inner != node:
                        record_group_node(inner)
                        return
                if res := resolve_col(node):
                    al, exact_c, _ = res
                    grouped_pairs.add((al, exact_c.casefold()))
                    fixed_cols[al].add(exact_c.casefold())

        for g_expr in group.expressions:
            record_group_node(g_expr)

        fixed_aliases: set[str] = set()
        progress = True
        while progress:
            progress = False
            for al, cols_cf in fixed_cols.items():
                tbl = aliases[al]
                if al not in fixed_aliases and any(
                    is_unique(tbl, col_info(tbl)[c][0]) and 'INT' in col_info(tbl)[c][1]
                    for c in cols_cf
                ):
                    fixed_aliases.add(al)
                    progress = True
            for join in joins:
                if join.side or join.kind not in {'', 'INNER'}:
                    continue
                for eq in _conjunctive_eqs(join.args.get('on')):
                    if isinstance(eq.this.unnest(), exp.Column) and isinstance(eq.expression.unnest(), exp.Column):
                        r1 = resolve_col(eq.this.unnest())
                        r2 = resolve_col(eq.expression.unnest())
                        if not r1 or not r2 or 'INT' not in r1[2] or 'INT' not in r2[2]:
                            continue
                        (a1, c1, _), (a2, c2, _) = r1, r2
                        if (c1.casefold() in fixed_cols[a1] or a1 in fixed_aliases) and c2.casefold() not in fixed_cols[a2]:
                            fixed_cols[a2].add(c2.casefold())
                            progress = True
                        if (c2.casefold() in fixed_cols[a2] or a2 in fixed_aliases) and c1.casefold() not in fixed_cols[a1]:
                            fixed_cols[a1].add(c1.casefold())
                            progress = True

        if not fixed_aliases:
            continue

        added: list[exp.Column] = []
        unfixable = False
        seen_added: set[tuple[str, str]] = set(grouped_pairs)
        cand_cols: list[exp.Column] = []
        for p in select.selects:
            cand_cols.extend(_unaggregated_base_columns(p.unalias()))
        for clause_name in ('having', 'order'):
            if clause := select.args.get(clause_name):
                for col in _unaggregated_base_columns(clause):
                    if not col.table and col.name.casefold() in select_aliases:
                        continue
                    cand_cols.append(col)
        for col in cand_cols:
            res = resolve_col(col)
            if not res:
                continue
            al, exact_c, _ = res
            pair = (al, exact_c.casefold())
            if pair in seen_added:
                continue
            if al not in fixed_aliases:
                unfixable = True
                break
            seen_added.add(pair)
            added.append(exp.column(exact_c, table=col.table) if col.table else col.copy())
        if added and not unfixable:
            group.set('expressions', [*group.expressions, *added])
            changed = True
    return tree.sql(dialect='sqlite') if changed else None


def can_fallback_to_sqlite(sqlite_path: Path, deadline_mono: float | None) -> tuple[bool, str]:
    """Guard against blind multi-GB SQLite full scans when DuckDB binding fails."""
    try:
        wal = Path(f'{sqlite_path}-wal')
        size_mb = (sqlite_path.stat().st_size + (wal.stat().st_size if wal.exists() else 0)) / (1024 * 1024)
    except OSError:
        return False, "stat_unavailable"
    remaining = (deadline_mono - monotonic()) if deadline_mono is not None else 30.0
    if size_mb >= SQLITE_FALLBACK_MAX_MB:
        return False, f"db_too_large_for_blind_fallback({size_mb:.1f}MB)"
    if size_mb >= SQLITE_FALLBACK_TIGHT_MB and remaining < SQLITE_FALLBACK_TIGHT_SEC:
        return False, f"budget_too_tight({size_mb:.1f}MB,remaining={remaining:.1f}s)"
    if remaining < SQLITE_FALLBACK_FLOOR_SEC:
        return False, f"below_sqlite_floor(remaining={remaining:.1f}s)"
    return True, "fallback_within_budget"


@dataclass(frozen=True)
class SQLiteAdmission:
    reason: str


def run_olap_readonly(
    sqlite_path: Path,
    statements: list[str],
    *,
    max_rows: int | None = None,
    display_cell_fn=None,
    timeout_sec: float | None = None,
    allow_cold_build: bool = False,
    cancel_event: threading.Event | None = None,
    deadline_mono: float | None = None,
):
    """Run verified read-only SQL against a fresh native DuckDB cache when eligible."""
    from db.sandbox import SandboxResult, build_result_set, effective_deadline

    deadline_mono = effective_deadline(timeout_sec if timeout_sec is not None else config.READ_QUERY_TIMEOUT_SEC, deadline_mono)

    def source(reason):
        if cancel_event is not None and cancel_event.is_set():
            return SandboxResult(False, 'Query was cancelled.')
        if monotonic() >= deadline_mono:
            return SandboxResult(False, 'SQL exceeded the read time limit.')
        allowed, detail = can_fallback_to_sqlite(sqlite_path, deadline_mono)
        if allowed:
            return SQLiteAdmission(reason)
        # Inspect every statement, not just the first in a multi-statement preview.
        with closing(readonly(sqlite_path, lock_timeout=0.1, deadline_mono=deadline_mono, cancel_event=cancel_event)) as db:
            if statements and all(_is_selective_sqlite_lookup(db, sql, sqlglot.parse_one(sql, read='sqlite')) for sql in statements):
                return SQLiteAdmission('indexed_lookup')
        return SandboxResult(False, f'{reason}: SQLite fallback was blocked ({detail}).', route_reason=reason)

    st = sqlite_path.stat()
    if st.st_size < config.OLAP_CACHE_MIN_BYTES and st.st_size < SQLITE_FALLBACK_MAX_MB * 1024**2 and not Path(f'{sqlite_path}-wal').is_file():
        return SQLiteAdmission('sqlite_native')

    mirror = fresh_mirror(sqlite_path)
    eligible, reason = _evaluate_olap_eligibility(sqlite_path, statements, mirror.metadata if mirror else None)
    if not eligible:
        _LOG.info("olap_route db=%s engine=sqlite reason=%s", sqlite_path.stem, reason)
        return source(reason)

    if mirror is None:
        if allow_cold_build:
            ensure_duckdb_cache(sqlite_path)
            mirror = fresh_mirror(sqlite_path)
            if mirror is None:
                _LOG.info("olap_route db=%s engine=sqlite reason=build_aborted", sqlite_path.stem)
                return source('build_aborted')
            eligible, reason = _evaluate_olap_eligibility(sqlite_path, statements, mirror.metadata)
            if not eligible:
                _LOG.info("olap_route db=%s engine=sqlite reason=%s", sqlite_path.stem, reason)
                return source(reason)
        else:
            schedule_olap_refresh(sqlite_path)
            _LOG.info("olap_route db=%s engine=sqlite reason=snapshot_warming", sqlite_path.stem)
            return source('snapshot_warming')

    mixed_cols = {(t.lower(), c.lower()) for t, c in (mirror.metadata or {}).get("mixed_columns", [])}
    col_types: dict[tuple[str, str], str] = {}
    with closing(readonly(sqlite_path, lock_timeout=0.1, deadline_mono=deadline_mono, cancel_event=cancel_event)) as sconn:
        ref_tables: set[str] = set()
        for s in statements:
            try:
                ref_tables.update(t.name for t in sqlglot.parse_one(s, read="sqlite").find_all(exp.Table) if t.name)
            except sqlglot.errors.ParseError:
                pass
        if ref_tables:
            _, col_types = _sqlite_schema_types(sconn, ref_tables)

    limit = config.MAX_RESULT_ROWS if max_rows is None else max_rows
    deadline_sec = config.READ_QUERY_TIMEOUT_SEC if timeout_sec is None else timeout_sec
    if display_cell_fn is None:
        from db.sandbox import display_cell as display_cell_fn

    if cancel_event is not None and cancel_event.is_set():
        return SandboxResult(False, "Query was cancelled.")

    t0 = monotonic()
    conn = None
    guard_state = {"reason": None}
    ctx_token = _OLAP_TYPE_CTX.set((col_types, mixed_cols))
    try:
        conn = open_mirror_reader(sqlite_path, mirror)
        with duckdb_interrupt_guard(
            conn,
            timeout_sec=deadline_sec,
            deadline_mono=deadline_mono,
            cancel_event=cancel_event,
        ) as guard_state:
            use_preflight = config.get_setting("QUARRY_OLAP_PREFLIGHT", "1") != "0"
            bound_pairs: list[tuple[str, str]] = []
            for sql in statements:
                if use_preflight:
                    duck_sql, bind_err = _preflight_bind_duckdb(conn, sql)
                    if bind_err and 'GROUP BY clause' in bind_err:
                        with closing(readonly(sqlite_path, lock_timeout=0.1, deadline_mono=deadline_mono, cancel_event=cancel_event)) as src:
                            repaired = _grouped_dimension_sql(src, sql)
                        if repaired:
                            duck_sql, bind_err = _preflight_bind_duckdb(conn, repaired)
                    if bind_err is not None or duck_sql is None:
                        sql_hash = hashlib.sha256(sql.encode("utf-8")).hexdigest()[:12]
                        _LOG.warning(
                            "olap_bind_failed db=%s sql_hash=%s detail=%s",
                            sqlite_path.stem,
                            sql_hash,
                            bind_err,
                        )
                        return source('olap_bind_failed')
                else:
                    duck_sql = _duckdb_read_sql(sql)
                bound_pairs.append((sql, duck_sql))

            result = SandboxResult(risk="read", read_engine='duckdb')
            for sql, duck_sql in bound_pairs:
                if monotonic() >= deadline_mono or (cancel_event and cancel_event.is_set()):
                    raise duckdb.InterruptException('read interrupted')
                result.actual_engine_sql.append(duck_sql)
                cur = conn.execute(duck_sql)
                if cur.description:
                    cols = [desc[0] for desc in cur.description]
                    fetched = cur.fetchmany(limit + 1)
                    truncated = len(fetched) > limit
                    rows = [[display_cell_fn(v) for v in row] for row in fetched[:limit]]
                    result.all_previews.append({"columns": cols, "rows": rows, "truncated": truncated})
                    result.result_sets.append(
                        build_result_set(len(result.result_sets), sql, cols, rows, truncated, read_engine=result.read_engine)
                    )
                    result.columns = cols
                    result.rows = rows
                    result.truncated = truncated
                    noun = "row" if len(rows) == 1 else "rows"
                    suffix = f" (showing first {limit})" if truncated else ""
                    result.effects.append(f"SELECT (DuckDB OLAP): {len(rows)} {noun}{suffix}")
        elapsed_ms = round((monotonic() - t0) * 1000, 1)
        _LOG.info(
            "olap_route db=%s engine=duckdb version=%s elapsed_ms=%s",
            sqlite_path.stem,
            mirror.metadata['generation'],
            elapsed_ms,
        )
        return result
    except duckdb.InterruptException:
        if guard_state.get("reason") == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
            _LOG.warning("olap_route db=%s engine=duckdb reason=cancelled", sqlite_path.stem)
            return SandboxResult(False, "Query was cancelled.")
        _LOG.warning("olap_route db=%s engine=duckdb reason=timeout", sqlite_path.stem)
        return SandboxResult(False, "SQL exceeded the read time limit. Simplify the query or narrow its scope.",
                             route_reason='olap_timeout')
    except Exception as exc:
        detail = str(exc).splitlines()[0][:200] if str(exc) else ""
        exc_name = type(exc).__name__
        _LOG.warning(
            "olap_route db=%s engine=sqlite reason=duckdb_fallback_%s detail=%s",
            sqlite_path.stem,
            exc_name,
            detail,
        )
        if isinstance(exc, (duckdb.ConversionException, duckdb.BinderException, duckdb.InvalidInputException)):
            res = source(f'duckdb_err_{exc_name}')
            if isinstance(res, SandboxResult) and detail:
                return SandboxResult(False, f"DuckDB {exc_name}: {detail}", route_reason=res.route_reason)
            return res
        return source('olap_engine_error')
    finally:
        _OLAP_TYPE_CTX.reset(ctx_token)
        if conn is not None:
            conn.close()
