import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4

import config


workspace_lock = RLock()


class ReadOnlyWorkspace(ValueError):
    """The current SQLite service cannot modify workspace databases."""


def writes_enabled() -> bool:
    return config.get_setting('DB_MODE', 'read').lower() == 'readwrite'


def require_writes() -> None:
    if not writes_enabled():
        raise ReadOnlyWorkspace('This SQLite workspace is read-only. Database changes require DB_MODE=readwrite.')


def clean_identifier(text: str) -> str:
    name = re.sub(r"\s+", "_", text.strip().lower(), flags=re.ASCII)
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name) or name.startswith("sqlite_"):
        raise ValueError("Use 1–40 ASCII letters, numbers or underscores, starting with a letter. SQLite names are reserved.")
    return name


def database_path(name: str) -> Path:
    root = config.WORKSPACE_DIR.resolve()
    path = root / f"{clean_identifier(name)}.db"
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("The database must be a regular workspace file.")
    return path


def list_databases() -> list[str]:
    return sorted(path.stem for path in config.WORKSPACE_DIR.glob("*.db")
                  if path.is_file() and not path.is_symlink()
                  and re.fullmatch(r"[a-z][a-z0-9_]{0,39}", path.stem)
                  and not path.stem.startswith("sqlite_"))


def database_exists(name: str) -> bool:
    return database_path(name).is_file()


def create_database(name: str) -> Path:
    with workspace_lock:
        require_writes()
        path = database_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        try:
            with closing(sqlite3.connect(path, isolation_level=None)) as conn:
                conn.execute("PRAGMA user_version = 0")
        except (OSError, sqlite3.Error):
            path.unlink(missing_ok=True)
            raise
        from db.relationships import clear_relationship_cache
        clear_relationship_cache(path)
        return path


def versioned_path(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return directory / f"{name}_{timestamp}_{uuid4().hex[:8]}.db"


def trash_database(name: str, *, destination: Path | None = None, expected_identity=None) -> Path:
    with workspace_lock:
        require_writes()
        source = database_path(name)
        with closing(sqlite3.connect(source.as_uri() + "?mode=rw", uri=True, timeout=2,
                                     isolation_level=None)) as conn:
            busy, *_ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if busy:
                raise ValueError("Close other connections before moving this database to trash.")
        if any(Path(f"{source}{suffix}").exists() for suffix in ("-wal", "-shm", "-journal")):
            raise ValueError("Close other connections before moving this database to trash.")
        if destination is None:
            destination = versioned_path(config.TRASH_DIR, source.stem)
        elif destination.parent != config.TRASH_DIR or destination.exists():
            raise ValueError('The trash destination is no longer available.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        stat = source.stat()
        if expected_identity is not None and [stat.st_dev, stat.st_ino] != expected_identity:
            raise ValueError('The reviewed database was replaced. Request a fresh preview.')
        target = source.rename(destination)
        from db.relationships import clear_relationship_cache
        clear_relationship_cache(source)
        return target
