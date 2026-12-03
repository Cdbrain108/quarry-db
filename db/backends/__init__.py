from db.backends.base import DatabaseBackend
from db.backends.sqlite_backend import SQLiteBackend


def get_backend(name: str = "sqlite") -> DatabaseBackend:
    if name == "sqlite":
        return SQLiteBackend()
    if name == "postgres":
        from db.backends.postgres_backend import PostgresBackend

        return PostgresBackend()
    raise ValueError("Choose SQLite or Supabase as the data source.")
