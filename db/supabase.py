"""Check a Supabase/PostgreSQL connection before agent integration."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

import psycopg
from dotenv import load_dotenv
from psycopg import sql as pg_sql
from psycopg.rows import dict_row

from config import get_setting

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

RESERVED_SCHEMAS = {"pg_catalog", "information_schema", "pg_toast"}
TLS_REQUIRED_MODES = {"require", "verify-ca", "verify-full"}


class SupabaseConnectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConnectionReport:
    url: str
    mode: str
    schema: str
    database: str = ""
    user: str = ""
    server_version: str = ""
    ssl: bool = False
    table_count: int = 0
    read_access: bool = False
    write_access: bool = False
    missing_read_grants: tuple[str, ...] = ()
    missing_table_grants: tuple[str, ...] = ()
    warning: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.url)


def get_url() -> str:
    from db.pg_tunnel import active_tunnel

    tunnel = active_tunnel()
    if tunnel is not None:
        return tunnel.url
    return get_setting("DATABASE_URL")


def get_schema(schema: str | None = None) -> str:
    from db.pg_tunnel import active_tunnel

    if schema is None:
        tunnel = active_tunnel()
        if tunnel is not None:
            return tunnel.schema
    value = (schema or get_setting("DB_SCHEMA", "public")).strip()
    if not value or not value.isascii() or len(value) > 63:
        raise SupabaseConnectionError("DB_SCHEMA must be 1-63 ASCII characters.")
    if value.lower() in RESERVED_SCHEMAS:
        raise SupabaseConnectionError(f"Do not use the reserved schema `{value}` for Quarry DB.")
    for character in value:
        if not (character.isalnum() or character in "_$"):
            raise SupabaseConnectionError("DB_SCHEMA contains invalid characters.")
    return value


def get_mode(mode: str | None = None) -> str:
    from db.pg_tunnel import active_tunnel

    if active_tunnel() is not None:
        if mode is not None and mode.strip().lower() != "read":
            raise SupabaseConnectionError("Connected PostgreSQL tunnels are read-only.")
        return "read"
    value = (mode or get_setting("DB_MODE", "read")).strip().lower()
    if value not in {"read", "readwrite"}:
        raise SupabaseConnectionError("DB_MODE must be `read` or `readwrite`.")
    if value != 'read' and (get_setting('QUARRY_DEPLOYMENT') != 'local'
                            or get_setting('QUARRY_AUTH_MODE', 'local') != 'local'):
        raise SupabaseConnectionError('PostgreSQL is read-only unless QUARRY_DEPLOYMENT and QUARRY_AUTH_MODE are local (DB_MODE=read).')
    return value


def mask_password(url: str) -> str:
    try:
        parts = urlsplit(url)
        if not parts.hostname or not parts.username:
            return "***invalid URL***"
        user = (parts.username or "").split(":", 1)[0]
        port = f":{parts.port}" if parts.port else ""
        sslmode = parse_qs(parts.query).get("sslmode", [""])[0]
        query = f"?sslmode={sslmode}" if sslmode in TLS_REQUIRED_MODES else ""
        return f"{user}:***@{parts.hostname}{port}{parts.path}{query}"
    except (ValueError, TypeError):
        return "***invalid URL***"


def validate_url(url: str) -> None:
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise SupabaseConnectionError("DATABASE_URL is not a valid PostgreSQL URL.") from exc
    if parts.scheme not in {"postgres", "postgresql"} or not parts.hostname:
        raise SupabaseConnectionError(
            "DATABASE_URL must start with postgresql:// or postgres:// and include a host."
        )
    if not parts.username:
        raise SupabaseConnectionError("DATABASE_URL must include a database user.")


def safe_error(exc: Exception) -> str:
    if isinstance(exc, SupabaseConnectionError):
        return str(exc)
    messages = {
        "55P03": "The PostgreSQL lock timeout expired. Try again when the table is available.",
        "57014": "The PostgreSQL statement timed out. Narrow the query and try again.",
        "40001": "The PostgreSQL data changed during execution. Run the request again for a fresh preview.",
        "42501": "The PostgreSQL database role lacks permission for this operation.",
        "42703": "The query referenced a column that does not exist. Check the live schema.",
        "42P01": "The query referenced a table that does not exist. Check the live schema.",
    }
    if isinstance(exc, psycopg.Error) and exc.sqlstate in messages:
        return messages[exc.sqlstate]
    if isinstance(exc, psycopg.OperationalError):
        return "Could not reach PostgreSQL. Check DATABASE_URL, password, network access, and SSL settings."
    if isinstance(exc, psycopg.Error):
        return f"PostgreSQL reported {type(exc).__name__}. Check the statement and database privileges."
    return "Could not open the PostgreSQL connection."


@contextmanager
def connect(
    readonly: bool = False,
    schema: str | None = None,
    *,
    statement_timeout_ms: int | None = None,
) -> Iterator[psycopg.Connection]:
    """Open a short-lived connection with search_path restricted to one schema."""
    from db.pg_tunnel import active_tunnel

    if active_tunnel() is not None:
        readonly = True
    if not readonly and get_mode() != 'readwrite':
        raise SupabaseConnectionError('This PostgreSQL connection is read-only.')
    url = get_url()
    if not url:
        raise SupabaseConnectionError("Connect a PostgreSQL tunnel or set DATABASE_URL in .env.")
    validate_url(url)
    target_schema = get_schema(schema)
    timeout_ms = 5000 if statement_timeout_ms is None else max(1, int(statement_timeout_ms))
    conn = psycopg.connect(
        url,
        autocommit=False,
        row_factory=dict_row,
        prepare_threshold=None,  # Safe with Supabase transaction poolers.
        connect_timeout=10,
        application_name="quarry-db",
    )
    try:
        with conn.cursor() as cur:
            # These app-owned settings can share one round trip. Agent SQL still uses the single-statement protocol.
            cur.execute(pg_sql.SQL(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, {}; "
                "SET LOCAL search_path = {}; "
                "SET LOCAL statement_timeout = {}; SET LOCAL lock_timeout = '2s'"
            ).format(
                pg_sql.SQL("READ ONLY" if readonly else "READ WRITE"),
                pg_sql.Identifier(target_schema),
                pg_sql.Literal(f"{timeout_ms}ms"),
            ))
        yield conn
    finally:
        conn.close()


def check_connection(mode: str | None = None, schema: str | None = None, *,
                     connection: psycopg.Connection | None = None) -> ConnectionReport:
    url = get_url()
    try:
        target_mode = get_mode(mode)
        target_schema = get_schema(schema)
        if not url:
            raise SupabaseConnectionError("Set DATABASE_URL in .env.")
        validate_url(url)
        session = (nullcontext(connection) if connection is not None else
                   connect(readonly=target_mode == "read", schema=target_schema))
        with session as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH target AS (
                        SELECT oid FROM pg_catalog.pg_namespace WHERE nspname = %s
                    ),
                    relations AS (
                        SELECT table_name::text, table_type, format('%%I.%%I', table_schema, table_name) AS name
                        FROM information_schema.tables WHERE table_schema = %s
                    )
                    SELECT current_user AS db_user, current_database() AS db_name,
                           current_setting('server_version') AS server_version,
                           COALESCE((SELECT ssl FROM pg_catalog.pg_stat_ssl WHERE pid = pg_backend_pid()),
                                    false) AS ssl_mode,
                           EXISTS (SELECT FROM target) AS schema_exists,
                           COALESCE((SELECT has_schema_privilege(oid, 'USAGE') FROM target), false) AS has_usage,
                           COALESCE((SELECT has_schema_privilege(oid, 'CREATE') FROM target), false) AS has_create,
                           (SELECT count(*) FROM relations) AS table_count,
                           ARRAY(SELECT table_name FROM relations WHERE table_type = 'BASE TABLE'
                                 AND NOT has_table_privilege(name, 'SELECT') ORDER BY table_name) AS missing_read,
                           ARRAY(SELECT table_name FROM relations WHERE %s AND table_type = 'BASE TABLE'
                                 AND EXISTS (
                                     SELECT FROM unnest(ARRAY['INSERT', 'UPDATE', 'DELETE']) AS privilege
                                     WHERE NOT has_table_privilege(name, privilege)
                                 ) ORDER BY table_name) AS missing_write
                    """,
                    (target_schema, target_schema, target_mode == "readwrite"),
                )
                details = cur.fetchone()
                # The pooler can terminate TLS before forwarding the session to PostgreSQL.
                client_ssl = conn.info.get_parameters().get("sslmode") in TLS_REQUIRED_MODES
                schema_exists = details["schema_exists"]
                has_usage = details["has_usage"]
                has_create = details["has_create"]
                table_count = details["table_count"]
                missing_select = tuple(details["missing_read"])
                missing_grants = tuple(details["missing_write"])
                read_access = has_usage and schema_exists and not missing_select
                write_access = False
                warning = None
                if not schema_exists:
                    warning = f"Schema `{target_schema}` does not exist. Create it before using Quarry DB."
                elif not has_usage:
                    warning = f"The database user has no USAGE privilege on schema `{target_schema}`."
                elif table_count == 0:
                    warning = f"Schema `{target_schema}` exists but has no tables yet."
                elif missing_select:
                    warning = "The user lacks SELECT on: " + ", ".join(missing_select[:8])
                if target_mode == "readwrite":
                    write_access = has_usage and has_create and not missing_grants
                    if has_usage and not has_create:
                        warning = (warning + " " if warning else "") + (
                            "The user cannot create tables or indexes in this schema."
                        )
                    elif missing_grants:
                        warning = (warning + " " if warning else "") + (
                            "The user lacks INSERT/UPDATE/DELETE on: " + ", ".join(missing_grants[:8])
                        )
                if connection is None:
                    conn.rollback()
        return ConnectionReport(
            url=mask_password(url),
            mode=target_mode,
            schema=target_schema,
            database=details["db_name"],
            user=details["db_user"],
            server_version=details["server_version"],
            ssl=client_ssl or bool(details["ssl_mode"]),
            table_count=table_count,
            read_access=read_access,
            write_access=write_access,
            missing_read_grants=missing_select,
            missing_table_grants=missing_grants,
            warning=warning,
        )
    except (SupabaseConnectionError, psycopg.Error, OSError) as exc:
        return ConnectionReport(
            url=mask_password(url) if url else "",
            mode=mode or get_setting("DB_MODE", "read"),
            schema=schema or get_setting("DB_SCHEMA", "public"),
            error=safe_error(exc),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the Supabase/PostgreSQL connection used by Quarry DB.")
    parser.add_argument("--mode", choices=["read", "readwrite"], help="Override DB_MODE for this check.")
    parser.add_argument("--schema", help="Override DB_SCHEMA for this check.")
    args = parser.parse_args(argv)
    report = check_connection(mode=args.mode, schema=args.schema)
    print("Supabase connection check")
    print(f"  URL: {report.url or '(not configured)'}")
    print(f"  Mode: {report.mode}")
    print(f"  Schema: {report.schema}")
    if report.ok:
        print(f"  Connected as: {report.user}")
        print(f"  Database: {report.database}")
        print(f"  PostgreSQL: {report.server_version}")
        print(f"  SSL: {'yes' if report.ssl else 'no'}")
        print(f"  Tables: {report.table_count}")
        print(f"  Read access: {'yes' if report.read_access else 'no'}")
        print(f"  Write access: {'yes' if report.write_access else 'no'}")
        if report.warning:
            print(f"  Warning: {report.warning}")
        return 0
    print(f"  Error: {report.error}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
