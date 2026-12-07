import logging
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import config
from db.manager import clean_identifier, database_path, trash_database, versioned_path, workspace_lock
from db.sandbox import SandboxResult, apply_statements, drop_sandbox, fingerprint, make_sandbox, transaction
from safety.sql_guard import RISK_ORDER, max_risk


@dataclass
class ExecResult(SandboxResult):
    active_db: str | None = None
    backup_path: str | None = None


def has_multiple_database_drops(plan: list[dict]) -> bool:
    return sum(step["kind"] == "drop_database" for step in plan) > 1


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
        files = sorted(config.BACKUP_DIR.glob("*.db"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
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


def merge_result(result: ExecResult, step: SandboxResult) -> None:
    result.effects.extend(step.effects)
    result.warnings.extend(step.warnings)
    result.inserted += step.inserted
    for name, badge in step.changed_tables.items():
        if result.changed_tables.get(name) != "new":
            result.changed_tables[name] = badge
    if step.columns:
        result.columns, result.rows, result.truncated = step.columns, step.rows, step.truncated


def verify_snapshot(snapshot: Path, expected: str | None) -> None:
    if expected is not None and fingerprint(snapshot) != expected:
        raise ValueError("The database changed after verification. Run the request again to review a fresh preview.")


def run_plan(target_db: str, plan_steps: list[dict], sql_batches: list[list[str]], risk: str, *,
             source_fingerprint: str | None = None, expected_effects: list[str] | None = None,
             approved: bool = False) -> ExecResult:
    result = ExecResult(active_db=target_db)
    stage = snapshot = None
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
            if creating == path.exists():
                raise ValueError("The target database changed after verification. Run the request again.")
            if action == "drop_database":
                if not approved:
                    raise ValueError("Moving a database to trash requires approval.")
                snapshot = make_sandbox(path)
                verify_snapshot(snapshot, source_fingerprint)
                result.backup_path = str(save_snapshot(snapshot, path))
                trash_database(target_db)
                result.active_db = None
                result.effects.append(f"Moved {target_db} to workspace trash.")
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
                with transaction(stage or path, exec_timeout, writable=writable) as conn:
                    if not creating and writable:
                        # BEGIN IMMEDIATE holds other writers out while the online backup reads the pre-write state.
                        snapshot = make_sandbox(path)
                        verify_snapshot(snapshot, source_fingerprint)
                        result.backup_path = str(save_snapshot(snapshot, path))
                    actual_risk = "write" if creating else "read"
                    for batch in sql_batches:
                        step = apply_statements(conn, batch, insert_budget=config.MAX_SAMPLE_ROWS - result.inserted)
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
                    os.link(stage, path)  # Publish the committed database without overwriting a concurrent creation.
                    result.effects.insert(0, f"Created database {target_db}.")
                elif action == "select_database":
                    result.effects.insert(0, f"Selected database {target_db}.")
            result.risk = risk
            return result
        except (OSError, sqlite3.Error, ValueError) as exc:
            error = "SQL exceeded the execution time limit." if "interrupted" in str(exc) else str(exc)
            return ExecResult(False, error)
        finally:
            for scratch in (stage, snapshot):
                if scratch is not None:
                    drop_sandbox(scratch)
            if result.backup_path:
                prune_backups()
