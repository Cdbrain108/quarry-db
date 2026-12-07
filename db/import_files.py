import csv
import io
import json
import math
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import date, time, timedelta
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import duckdb
from defusedxml.common import DefusedXmlException
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

import config
from db.demo import NAME as SAMPLE_DATABASE
from db.inspector import get_schema, quote, row_count
from db.manager import database_path, workspace_lock


MAX_FILES = 12
MAX_BYTES = 250 * 1024 * 1024
MAX_ROWS = 2_000_000
MAX_COLUMNS = 150
MAX_TABLES = 60
BATCH_SIZE = 10_000
SQLITE_MAGIC = b"SQLite format 3\x00"
TABULAR_FORMATS = {".csv", ".tsv", ".xlsx", ".json", ".parquet"}
SQLITE_FORMATS = {".db", ".sqlite", ".sqlite3"}
FORMATS = TABULAR_FORMATS | SQLITE_FORMATS


def import_name(value):
    name = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "data"
    if not name[0].isalpha() or name.startswith("sqlite_"):
        name = f"data_{name}"
    return name[:40].rstrip("_")


def unique_name(name, taken):
    candidate = name
    number = 2
    while taken(candidate):
        suffix = f"_{number}"
        candidate = name[:40 - len(suffix)] + suffix
        number += 1
    return candidate


def _stream_to_disk(file_obj, dest: Path, remaining_bytes: int) -> int:
    total = 0
    with dest.open("wb") as out:
        while True:
            chunk = file_obj.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > remaining_bytes:
                raise ValueError(f"The combined upload limit is {MAX_BYTES // (1024 * 1024)} MiB.")
            out.write(chunk)
    return total


def _delimited_rows(path: Path, delimiter: str):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter, strict=True)
        headers = next((row for row in reader if row), [])
        yield headers, (row for row in reader if row)


def json_records(contents):
    records = json.loads(contents.decode("utf-8-sig"))
    if not isinstance(records, list) or not records or not all(isinstance(row, dict) for row in records):
        raise ValueError("JSON must contain a non-empty array of objects.")
    if len(records) > MAX_ROWS:
        raise ValueError(f"Import up to {MAX_ROWS:,} rows at a time.")
    headers = list(dict.fromkeys(key for record in records for key in record))
    yield headers, ([record.get(key) for key in headers] for record in records)


def sheet_rows(contents):
    with ZipFile(io.BytesIO(contents)) as archive:
        entries = archive.infolist()
        if len(entries) > 1_000 or sum(entry.file_size for entry in entries) > 120 * 1024 * 1024:
            raise ValueError("The expanded workbook is too large. Split it into smaller files.")
    workbook = load_workbook(io.BytesIO(contents), read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in workbook.worksheets:
            if (sheet.max_column or 0) > MAX_COLUMNS or (sheet.max_row or 0) > MAX_ROWS + 1:
                raise ValueError(f"Sheet {sheet.title} exceeds the row or column limit.")
            sheet.reset_dimensions()
            rows = sheet.values
            headers = next((row for row in rows if any(value is not None for value in row)), ())
            headers = tuple(headers)
            while headers and headers[-1] is None:
                headers = headers[:-1]
            if headers:
                yield sheet.title, headers, (row for row in rows if any(value is not None for value in row))
    finally:
        workbook.close()


def cell_type(value):
    if value is None or value == "":
        return None
    text = str(value)
    if (isinstance(value, int) or re.fullmatch(r"-?(?:0|[1-9][0-9]{0,18})", text)) and -(2**63) <= int(value) < 2**63:
        return "INTEGER"
    if isinstance(value, float) or re.fullmatch(r"-?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][+-]?[0-9]+)?", text):
        if math.isfinite(float(value)):
            return "REAL"
    return "TEXT"


def cell_value(value, kind):
    if value is None or value == "":
        return None
    if kind == "INTEGER":
        return int(value)
    if kind == "REAL":
        return float(value)
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        raise ValueError("JSON cells must be strings, numbers, booleans or null. Flatten nested values first.")
    if isinstance(value, (str, int, float, timedelta)):
        return str(value)
    raise ValueError("The file contains an unsupported cell value.")


def _resolve_columns(headers):
    if not 1 <= len(headers) <= MAX_COLUMNS:
        raise ValueError(f"Each table needs a header row and 1–{MAX_COLUMNS} columns.")
    columns = {}
    for index, header in enumerate(headers, 1):
        column = unique_name(import_name(f"column_{index}" if header in (None, "") else header), columns.__contains__)
        columns[column] = None
    return columns


def _stream_delimited_table(conn, name: str, file_path: Path, delimiter: str, remaining: int):
    # Pass 1: validate and infer types without storing all rows in memory
    with _delimited_rows_ctx(file_path, delimiter) as (headers, rows_iter):
        columns = _resolve_columns(headers)
        col_names = list(columns.keys())
        col_count = len(col_names)
        row_total = 0
        for raw_row in rows_iter:
            if row_total >= remaining:
                raise ValueError(f"Import up to {MAX_ROWS:,} rows at a time.")
            if any(value is not None for value in raw_row[col_count:]):
                raise ValueError("A row has more fields than the header. Add the missing column headers.")
            row_total += 1
            padded = tuple(raw_row[:col_count]) + (None,) * (col_count - len(raw_row))
            for col, value in zip(col_names, padded):
                if columns[col] == "TEXT":
                    continue
                kind = cell_type(value)
                if kind == "TEXT" or kind == "REAL" or columns[col] is None:
                    columns[col] = kind if kind is not None else columns[col]

    definitions = ", ".join(f"{quote(column)} {kind or 'TEXT'}" for column, kind in columns.items())
    conn.execute(f"CREATE TABLE {quote(name)} ({definitions})")
    parameters = ", ".join("?" for _ in columns)
    insert_sql = f"INSERT INTO {quote(name)} VALUES ({parameters})"
    kinds = list(columns.values())

    # Pass 2: insert in bounded chunks
    with _delimited_rows_ctx(file_path, delimiter) as (_, rows_iter):
        batch = []
        for raw_row in rows_iter:
            padded = tuple(raw_row[:col_count]) + (None,) * (col_count - len(raw_row))
            batch.append(tuple(cell_value(v, k) for v, k in zip(padded, kinds)))
            if len(batch) >= BATCH_SIZE:
                conn.executemany(insert_sql, batch)
                batch.clear()
        if batch:
            conn.executemany(insert_sql, batch)
    return {"name": name, "rows": row_total, "columns": col_count}


class _delimited_rows_ctx:
    def __init__(self, path: Path, delimiter: str):
        self.path = path
        self.delimiter = delimiter
        self.handle = None

    def __enter__(self):
        self.handle = self.path.open("r", encoding="utf-8-sig", newline="")
        reader = csv.reader(self.handle, delimiter=self.delimiter, strict=True)
        headers = next((row for row in reader if row), [])
        return headers, (row for row in reader if row)

    def __exit__(self, *args):
        if self.handle:
            self.handle.close()


def write_table(conn, name, headers, raw_rows, remaining):
    columns = _resolve_columns(headers)
    rows = []
    for raw_row in raw_rows:
        if len(rows) >= remaining:
            raise ValueError(f"Import up to {MAX_ROWS:,} rows at a time.")
        if any(value is not None for value in raw_row[len(columns):]):
            raise ValueError("A row has more fields than the header. Add the missing column headers.")
        row = tuple(raw_row[:len(columns)]) + (None,) * (len(columns) - len(raw_row))
        rows.append(row)
        for column, value in zip(columns, row):
            if columns[column] == "TEXT":
                continue
            kind = cell_type(value)
            if kind == "TEXT" or kind == "REAL" or columns[column] is None:
                columns[column] = kind if kind is not None else columns[column]
    definitions = ", ".join(f"{quote(column)} {kind or 'TEXT'}" for column, kind in columns.items())
    conn.execute(f"CREATE TABLE {quote(name)} ({definitions})")
    parameters = ", ".join("?" for _ in columns)
    conn.executemany(
        f"INSERT INTO {quote(name)} VALUES ({parameters})",
        (tuple(cell_value(value, kind) for value, kind in zip(row, columns.values())) for row in rows),
    )
    return {"name": name, "rows": len(rows), "columns": len(columns)}


def _import_parquet_into_sqlite(conn, name: str, parquet_path: Path, remaining: int):
    dconn = duckdb.connect(":memory:")
    try:
        safe_path = str(parquet_path).replace("'", "''")
        count_row = dconn.execute(f"SELECT COUNT(*) FROM read_parquet('{safe_path}')").fetchone()
        total = int(count_row[0]) if count_row else 0
        if total > remaining:
            raise ValueError(f"Import up to {MAX_ROWS:,} rows at a time.")
        rel = dconn.execute(f"SELECT * FROM read_parquet('{safe_path}')")
        headers = [col[0] for col in rel.description]
        columns = _resolve_columns(headers)
        col_names = list(columns.keys())
        col_types = []
        for col in rel.description:
            tname = str(col[1]).upper()
            if "INT" in tname:
                col_types.append("INTEGER")
            elif any(k in tname for k in ("FLOAT", "DOUBLE", "DECIMAL", "REAL", "NUMERIC")):
                col_types.append("REAL")
            else:
                col_types.append("TEXT")
        definitions = ", ".join(f"{quote(c)} {t}" for c, t in zip(col_names, col_types))
        conn.execute(f"CREATE TABLE {quote(name)} ({definitions})")
        placeholders = ", ".join("?" for _ in col_names)
        insert_sql = f"INSERT INTO {quote(name)} VALUES ({placeholders})"
        while True:
            chunk = rel.fetchmany(BATCH_SIZE)
            if not chunk:
                break
            conn.executemany(
                insert_sql,
                (tuple(cell_value(v, k) for v, k in zip(row, col_types)) for row in chunk),
            )
        return {"name": name, "rows": total, "columns": len(col_names)}
    finally:
        dconn.close()


def _import_sqlite_database(temp_path: Path, stem: str):
    with temp_path.open("rb") as f:
        header = f.read(16)
    if header != SQLITE_MAGIC:
        raise ValueError("The uploaded file is not a valid SQLite database.")
    try:
        with closing(sqlite3.connect(temp_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as check_conn:
            qc = check_conn.execute("PRAGMA quick_check(1)").fetchone()
            if not qc or qc[0] != "ok":
                raise ValueError("The SQLite database failed integrity check.")
        schema = get_schema(temp_path)
    except (sqlite3.Error, OSError) as exc:
        raise ValueError(f"Could not inspect SQLite database: {exc}") from None

    tables = []
    for rel_name, meta in schema.items():
        if meta["kind"] == "index":
            continue
        cnt = 0
        try:
            cnt = row_count(temp_path, rel_name)
        except sqlite3.Error:
            cnt = 0
        tables.append({"name": rel_name, "rows": cnt, "columns": len(meta["columns"])})
    if not tables:
        raise ValueError("The uploaded SQLite database contains no tables or views.")

    base = import_name(stem)
    with workspace_lock:
        name = unique_name(base, lambda candidate: candidate == SAMPLE_DATABASE or database_path(candidate).exists())
        shutil.move(str(temp_path), str(database_path(name)))
    return name, tables


def import_dataset(files):
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"Select one to {MAX_FILES} files.")
    config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    remaining = MAX_ROWS
    remaining_bytes = MAX_BYTES

    with TemporaryDirectory(prefix=".import-", dir=config.WORKSPACE_DIR) as directory:
        temp_dir = Path(directory)
        # Handle direct .db / .sqlite / .sqlite3 database uploads cleanly
        if len(files) == 1:
            filename, file = files[0]
            path = PurePosixPath(filename.replace("\\", "/"))
            ext = path.suffix.lower()
            if ext in SQLITE_FORMATS:
                staged_upload = temp_dir / f"uploaded{ext}"
                _stream_to_disk(file, staged_upload, remaining_bytes)
                return _import_sqlite_database(staged_upload, path.stem)

        staged = temp_dir / "dataset.db"
        with closing(sqlite3.connect(staged)) as conn:
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA temp_store = MEMORY")
            with conn:
                for idx, (filename, file) in enumerate(files):
                    path = PurePosixPath(filename.replace("\\", "/"))
                    extension = path.suffix.lower()
                    if extension not in TABULAR_FORMATS:
                        if extension in SQLITE_FORMATS:
                            raise ValueError("Upload one SQLite (.db/.sqlite) database file at a time.")
                        raise ValueError("Upload CSV, TSV, Excel (.xlsx), JSON, Parquet, or SQLite (.db) files.")
                    raw_file = temp_dir / f"upload_{idx}{extension}"
                    written = _stream_to_disk(file, raw_file, remaining_bytes)
                    remaining_bytes -= written
                    found = False
                    try:
                        if extension in {".csv", ".tsv"}:
                            if len(tables) == MAX_TABLES:
                                raise ValueError(f"Import up to {MAX_TABLES} tables at a time.")
                            name = unique_name(import_name(path.stem), tables.__contains__)
                            tables[name] = _stream_delimited_table(
                                conn, name, raw_file, "\t" if extension == ".tsv" else ",", remaining
                            )
                            remaining -= tables[name]["rows"]
                            found = True
                        elif extension == ".parquet":
                            if len(tables) == MAX_TABLES:
                                raise ValueError(f"Import up to {MAX_TABLES} tables at a time.")
                            name = unique_name(import_name(path.stem), tables.__contains__)
                            tables[name] = _import_parquet_into_sqlite(conn, name, raw_file, remaining)
                            remaining -= tables[name]["rows"]
                            found = True
                        else:
                            contents = raw_file.read_bytes()
                            iter_tables = (
                                sheet_rows(contents)
                                if extension == ".xlsx"
                                else ((path.stem, h, r) for h, r in json_records(contents))
                            )
                            for label, headers, rows in iter_tables:
                                if len(tables) == MAX_TABLES:
                                    raise ValueError(f"Import up to {MAX_TABLES} tables at a time.")
                                name = unique_name(import_name(label), tables.__contains__)
                                tables[name] = write_table(conn, name, headers, rows, remaining)
                                remaining -= tables[name]["rows"]
                                found = True
                    except UnicodeError:
                        raise ValueError(f"{path.name} must use UTF-8 encoding.") from None
                    except (BadZipFile, InvalidFileException, DefusedXmlException, KeyError, IndexError, SyntaxError, RecursionError):
                        raise ValueError(f"{path.name} could not be read as a workbook or JSON file.") from None
                    except (csv.Error, ValueError, duckdb.Error) as exc:
                        raise ValueError(f"{path.name}: {exc}") from None
                    if not found:
                        raise ValueError(f"{path.name} has no tables with headers.")
        base = import_name(PurePosixPath(files[0][0].replace("\\", "/")).stem)
        with workspace_lock:
            name = unique_name(base, lambda candidate: candidate == SAMPLE_DATABASE or database_path(candidate).exists())
            staged.rename(database_path(name))
    return name, list(tables.values())
