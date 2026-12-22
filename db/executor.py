import hashlib
import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from time import monotonic

import config
from db.manager import clean_identifier, database_path, require_writes, trash_database, versioned_path, workspace_lock
from db.operation_lock import try_lock
from db.relationships import clear_relationship_cache
from db.sandbox import (INDEXED_DELETE_TOKEN, ReviewLease, SandboxResult, _indexed_delete_check, apply_statements,
                        drop_sandbox, fingerprint, make_sandbox, transaction)
from safety.sql_guard import RISK_ORDER, max_risk


@dataclass
class ExecResult(SandboxResult):
    active_db: str | None = None
    backup_path: str | None = None


def has_multiple_database_drops(plan: list[dict]) -> bool:
    return sum(step["kind"] == "drop_database" for step in plan) > 1


def check_plan_access(plan: list[dict], risk: str = 'read') -> None:
    if risk != 'read' or any(s['kind'] in {'create_database', 'drop_database'} or s.get('write_actions') for s in plan):
        require_writes()


def validate_plan(target_db: str, plan: list[dict]) -> None:
    if not 1 <= len(plan) <= config.MAX_STEPS:
        raise ValueError(f"The plan must have between 1 and {config.MAX_STEPS} steps.")
    if has_multiple_database_drops(plan):
        raise ValueError("You can move one database to trash per request.")
    for index, step in enumerate(plan):
        kind = step["kind"]
        if kind == "sql":
            continue
        if kind not in {"create_database", "drop_database", "select_database"}:
            raise ValueError("The plan contains an unsupported database action.")
        if index or not step.get("target_db") or clean_identifier(step["target_db"]) != target_db:
            raise ValueError("A database action must be the first step and use the resolved database.")
        if kind == "drop_database" and len(plan) != 1:
            raise ValueError("Moving a database to trash must be a standalone request.")


def prune_backups() -> None:
    try:
        files = sorted(config.BACKUP_DIR.glob("*.db"), key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
        for path in files[config.MAX_BACKUPS:]:
            path.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("Backup retention cleanup failed", exc_info=True)


def save_snapshot(snapshot: Path, db_path: Path) -> Path:
    path = versioned_path(config.BACKUP_DIR, db_path.stem)
    snapshot.replace(path)
    return path


def backup(db_path: Path) -> Path:
    with workspace_lock:
        snapshot = make_sandbox(db_path)
        try:
            target = save_snapshot(snapshot, db_path)
            prune_backups()
            return target
        finally:
            drop_sandbox(snapshot)


def restore_backup(backup_path: Path, db_path: Path) -> None:
    with workspace_lock:
        require_writes()
        if (db_path != database_path(db_path.stem) or backup_path.is_symlink()
                or backup_path.resolve().parent != config.BACKUP_DIR.resolve()
                or not backup_path.is_file() or not re.fullmatch(
                    rf"{re.escape(db_path.stem)}_\d{{8}}T\d{{12}}_[a-f0-9]{{8}}\.db", backup_path.name)):
            raise ValueError("Choose a managed backup for this database.")
        if not db_path.is_file():
            raise ValueError("Restore requires an existing database.")
        # The SQLite backup API replaces the destination inside its own transaction.
        deadline = monotonic() + config.REAL_EXEC_TIMEOUT_SEC

        def enforce_timeout(*_):
            if monotonic() >= deadline:
                raise TimeoutError("Timed out while restoring the backup.")

        with closing(sqlite3.connect(backup_path.as_uri() + "?mode=ro", uri=True, timeout=2)) as src:
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=rw", uri=True, timeout=2)) as dst:
                src.backup(dst, pages=128, progress=enforce_timeout, sleep=0.05)
        clear_relationship_cache(db_path)
        from db.olap_cache import invalidate_duckdb_cache
        invalidate_duckdb_cache(db_path)


def merge_result(result: ExecResult, step: SandboxResult) -> None:
    result.effects.extend(step.effects)
    result.warnings.extend(step.warnings)
    result.inserted += step.inserted
    for name, badge in step.changed_tables.items():
        if result.changed_tables.get(name) != "new":
            result.changed_tables[name] = badge
    result.actual_engine_sql.extend(step.actual_engine_sql)
    result.all_previews.extend(step.all_previews)
    base_idx = len(result.result_sets)
    for offset, rs in enumerate(step.result_sets):
        entry = dict(rs)
        entry["name"] = f"result_{base_idx + offset + 1}"
        result.result_sets.append(entry)
    if step.columns:
        result.columns, result.rows, result.truncated = step.columns, step.rows, step.truncated


def verify_snapshot(snapshot: Path, expected: str | None, **budget) -> None:
    if expected is not None and fingerprint(snapshot, **budget) != expected:
        raise ValueError("The database changed after verification. Run the request again to review a fresh preview.")


def _prior_result(record, binding):
    if record[0] != binding:
        raise ValueError('This operation was already bound to a different review.')
    return ExecResult(**json.loads(record[1]))


def _committed_result(conn, operation_id, binding):
    if not conn.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (config.RECEIPT_TABLE,)).fetchone():
        return None
    row = conn.execute(f'SELECT binding, result FROM {config.RECEIPT_TABLE} WHERE operation_id=?', (operation_id,)).fetchone()
    return _prior_result(row, binding) if row else None


def _save_receipt(conn, operation_id, binding, result):
    table = config.RECEIPT_TABLE
    conn.execute(f'CREATE TABLE IF NOT EXISTS {table} (operation_id TEXT PRIMARY KEY, binding TEXT NOT NULL, result TEXT NOT NULL) WITHOUT ROWID')
    if conn.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? COLLATE NOCASE", (table,)).fetchone():
        raise ValueError('The managed receipt table was modified. No changes were applied.')
    conn.execute(f'INSERT INTO {table} VALUES (?, ?, ?)', (operation_id, binding, json.dumps(asdict(result))))


def _file_identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino]


def _journal_file_action(path, phase, binding, result, identity=None):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump([phase, binding, json.dumps(asdict(result)), identity], stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def run_plan(target_db: str, plan_steps: list[dict], sql_batches: list[list[str]], risk: str, *,
             source_fingerprint: str | None = None, expected_effects: list[str] | None = None,
             approved: bool = False, cancel_event: Event | None = None,
              deadline_mono: float | None = None, operation_id: str | None = None,
              review_lease: ReviewLease | None = None) -> ExecResult:
    result = ExecResult(active_db=target_db, risk=risk)
    stage = snapshot = lease = journal = trash = binding = None
    with workspace_lock:
        try:
            validate_plan(target_db, plan_steps)
            if risk not in RISK_ORDER or len(sql_batches) != sum(step["kind"] == "sql" for step in plan_steps):
                raise ValueError("The SQL batches do not match the verified plan.")
            if risk in config.CONFIRM_ON and not approved:
                raise ValueError("This plan requires approval.")
            path = database_path(target_db)
            action = plan_steps[0]["kind"]
            creating = action == "create_database"
            if operation_id is not None:
                if not approved or not re.fullmatch('[a-f0-9]{64}', operation_id):
                    raise ValueError('A valid reviewed operation is required.')
                binding = hashlib.sha256(json.dumps([target_db, plan_steps, sql_batches, risk, source_fingerprint,
                                                     expected_effects], sort_keys=True).encode()).hexdigest()
                directory = config.WORKSPACE_DIR / '.operations'
                lease = try_lock(directory / f'{target_db}.lock')
                if lease is None:
                    raise ValueError('Another operation is applying to this database. Review again after it finishes.')
                if action in ('create_database', 'drop_database'):
                    journal = directory / f'{operation_id}.json'
                    trash = config.TRASH_DIR / f'{target_db}_{operation_id}.db'
                    if journal.is_file():
                        phase, *record = json.loads(journal.read_text(encoding='utf-8'))
                        prior = _prior_result(record, binding)
                        if phase == 'published':
                            return prior
                        if (phase == 'prepared' and action == 'drop_database' and trash.is_file()
                                and record[2:] == [_file_identity(trash)]):
                            _journal_file_action(journal, 'published', binding, prior)
                            return prior
                if path.is_file() and action != 'drop_database':
                    # A committed receipt is authoritative even after the active-time budget expires.
                    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=.1)) as reader:
                        if prior := _committed_result(reader, operation_id, binding):
                            if journal:
                                _journal_file_action(journal, 'published', binding, prior)
                            return prior
                if journal and journal.is_file():
                    raise ValueError('The file action was interrupted before publication could be verified. Review the current database again.')
            # A committed receipt can be delivered in read mode. A fresh effect cannot.
            check_plan_access(plan_steps, risk)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError('SQL execution was cancelled.')
            if deadline_mono is not None and monotonic() >= deadline_mono:
                raise TimeoutError('SQL exceeded the execution time limit.')
            if review_lease:
                review_lease.check()
            if creating == path.exists():
                raise ValueError("The target database changed after verification. Run the request again.")
            if action == "drop_database":
                if not approved:
                    raise ValueError("Moving a database to trash requires approval.")
                identity = _file_identity(path)
                snapshot = make_sandbox(path, cancel_event=cancel_event, deadline_mono=deadline_mono)
                verify_snapshot(snapshot, source_fingerprint, cancel_event=cancel_event, deadline_mono=deadline_mono)
                result.backup_path = str(save_snapshot(snapshot, path))
                result.active_db = None
                result.effects.append(f"Moved {target_db} to workspace trash.")
                if journal:
                    _journal_file_action(journal, 'prepared', binding, result, identity)
                if review_lease:
                    review_lease.check()
                trash_database(target_db, destination=trash, expected_identity=identity)
                if journal:
                    _journal_file_action(journal, 'published', binding, result)
                from db.olap_cache import invalidate_duckdb_cache
                invalidate_duckdb_cache(path)
            else:
                if creating:
                    stage = make_sandbox(None)
                writable = creating or risk != "read"
                exec_timeout = config.REAL_EXEC_TIMEOUT_SEC
                if not creating and writable:
                    try:
                        if path.exists() and path.stat().st_size >= config.OLAP_CACHE_MIN_BYTES:
                            exec_timeout = max(exec_timeout, 120.0)
                    except OSError:
                        pass
                with transaction(
                    stage or path,
                    exec_timeout,
                    writable=writable,
                    cancel_event=cancel_event,
                    deadline_mono=deadline_mono,
                ) as conn:
                    if operation_id and not creating and (prior := _committed_result(conn, operation_id, binding)):
                        return prior
                    indexed_delete = bool(source_fingerprint and source_fingerprint.startswith(INDEXED_DELETE_TOKEN))
                    if indexed_delete:
                        if not approved or risk != "destructive" or len(plan_steps) != 1 or len(sql_batches) != 1:
                            raise ValueError("This delete requires a fresh approval.")
                        current = _indexed_delete_check(conn, path, sql_batches[0])
                        if current is None or current[1] != source_fingerprint:
                            raise ValueError("The database changed after verification. Review the delete again.")
                    if not creating and writable:
                        # BEGIN IMMEDIATE holds other writers out while the online backup reads the pre-write state.
                        snapshot = make_sandbox(path, cancel_event=cancel_event, deadline_mono=deadline_mono)
                        if not indexed_delete:
                            verify_snapshot(snapshot, source_fingerprint, cancel_event=cancel_event, deadline_mono=deadline_mono)
                        result.backup_path = str(save_snapshot(snapshot, path))
                    actual_risk = "write" if creating else "read"
                    for batch in sql_batches:
                        step = apply_statements(conn, batch, insert_budget=config.MAX_SAMPLE_ROWS - result.inserted,
                                                indexed_delete=indexed_delete)
                        actual_risk = max_risk(actual_risk, step.risk)
                        if RISK_ORDER.index(actual_risk) > RISK_ORDER.index(risk):
                            raise ValueError("The actual risk exceeded the verified plan. Run the request again.")
                        merge_result(result, step)
                    if writable and expected_effects is not None:
                        writes = [effect for effect in result.effects if not effect.startswith("SELECT:")]
                        expected = [effect for effect in expected_effects if not effect.startswith("SELECT:")]
                        if writes != expected:
                            raise ValueError("The write impact differed from the verified preview. Changes were rolled back.")
                    if creating:
                        result.effects.insert(0, f'Created database {target_db}.')
                    elif action == 'select_database':
                        result.effects.insert(0, f'Selected database {target_db}.')
                    if writable:
                        require_writes()  # Roll back if write access was withdrawn during execution.
                    if operation_id and writable:
                        if review_lease:
                            review_lease.check()
                        _save_receipt(conn, operation_id, binding, result)
                if creating:
                    if journal:
                        _journal_file_action(journal, 'prepared', binding, result)
                    if review_lease:
                        review_lease.check()
                    require_writes()
                    os.link(stage, path)  # Never overwrite a concurrent creation.
                    if journal:
                        _journal_file_action(journal, 'published', binding, result)
                if writable:
                    clear_relationship_cache(path)
                    from db.olap_cache import invalidate_duckdb_cache
                    invalidate_duckdb_cache(path)
            result.risk = risk
            return result
        except (OSError, sqlite3.Error, ValueError, TimeoutError, InterruptedError) as exc:
            if cancel_event is not None and cancel_event.is_set():
                return ExecResult(False, "SQL execution was cancelled.")
            timed_out = isinstance(exc, TimeoutError) or getattr(exc, 'sqlite_errorcode', None) == sqlite3.SQLITE_INTERRUPT
            error = 'SQL exceeded the execution time limit.' if timed_out else str(exc)
            return ExecResult(False, error)
        finally:
            if lease is not None:
                lease.close()
            for scratch in (stage, snapshot):
                if scratch is not None:
                    drop_sandbox(scratch)
            if result.backup_path:
                prune_backups()
