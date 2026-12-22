import pytest

from db.supabase import (
    ConnectionReport,
    SupabaseConnectionError,
    check_connection,
    get_mode,
    get_schema,
    mask_password,
    validate_url,
)


def test_password_is_masked_and_url_is_validated():
    url = "postgresql://db_agent_reader.project:secret123@host.pooler.supabase.com:5432/postgres?sslmode=require"
    masked = mask_password(url)
    assert "secret123" not in masked
    assert "db_agent_reader.project:***@host.pooler.supabase.com" in masked
    assert masked.endswith(":5432/postgres?sslmode=require")
    validate_url(url)

    validate_url("postgresql://user@host")  # Password can be supplied by the environment.
    for bad in ["", "https://example.com", "postgresql:///postgres", "postgresql://:password@host"]:
        with pytest.raises(SupabaseConnectionError):
            validate_url(bad)


def test_schema_and_mode_are_validated(monkeypatch):
    monkeypatch.delenv("DB_SCHEMA", raising=False)
    monkeypatch.delenv("DB_MODE", raising=False)
    monkeypatch.setenv("QUARRY_DEPLOYMENT", "local")
    assert get_schema() == "public" and get_schema("agent_data") == "agent_data"
    assert get_mode() == "read" and get_mode("readwrite") == "readwrite"
    for bad_schema in ["public;drop", "pg_catalog", "a" * 64]:
        with pytest.raises(SupabaseConnectionError):
            get_schema(bad_schema)
    with pytest.raises(SupabaseConnectionError):
        get_mode("readwrite-only")


def test_missing_url_reports_clear_error(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    report = check_connection()
    assert not report.ok and "Set DATABASE_URL" in report.error


def test_connection_report_defaults():
    report = ConnectionReport(url="", mode="read", schema="public")
    assert not report.ok and report.error is None
    assert report.read_access is False and report.write_access is False
