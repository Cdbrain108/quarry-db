"""Tests for per-session PostgreSQL / Supabase tunnels and Google-only chat enforcement."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import config
from db import pg_tunnel, supabase
from web.api import create_app


def _clear_all_tunnels():
    with pg_tunnel._LOCK:
        pg_tunnel._TUNNELS.clear()


@pytest.fixture(autouse=True)
def _clean_tunnels():
    _clear_all_tunnels()
    yield
    _clear_all_tunnels()


@pytest.mark.parametrize(
    "bad_url",
    [
        "postgresql://user:secret@localhost:5432/postgres?sslmode=require",
        "postgresql://user:secret@127.0.0.1:5432/postgres?sslmode=require",
        "postgresql://user:secret@[::1]:5432/postgres?sslmode=require",
        "postgresql://user:secret@169.254.169.254:5432/postgres?sslmode=require",
        "postgresql://user:secret@10.0.0.5:5432/postgres?sslmode=require",
        "postgresql://user:secret@192.168.1.20:5432/postgres?sslmode=require",
    ],
)
def test_tunnel_blocks_ssrf_in_non_local_deployment(bad_url):
    with pytest.raises(pg_tunnel.TunnelError):
        pg_tunnel.validate_tunnel_url(bad_url, allow_local=False)


def test_tunnel_requires_tls_in_non_local_deployment(monkeypatch):
    monkeypatch.setattr(
        pg_tunnel.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(2, 1, 6, "", ("93.184.216.34", 5432))],
    )
    with pytest.raises(pg_tunnel.TunnelError, match="TLS"):
        pg_tunnel.validate_tunnel_url(
            "postgresql://reader:secret@db.example.com:5432/postgres",
            allow_local=False,
        )
    with pytest.raises(pg_tunnel.TunnelError, match="TLS"):
        pg_tunnel.validate_tunnel_url(
            "postgresql://reader:secret@db.example.com:5432/postgres?sslmode=disable",
            allow_local=False,
        )
    clean, masked = pg_tunnel.validate_tunnel_url(
        "postgresql://reader:SuperSecretPw@db.example.com:6543/postgres?sslmode=require",
        allow_local=False,
    )
    assert "SuperSecretPw" in clean
    assert "SuperSecretPw" not in masked
    assert "sslmode=require" in masked


def test_tunnel_blocks_dns_resolving_to_private_ip(monkeypatch):
    monkeypatch.setattr(
        pg_tunnel.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(2, 1, 6, "", ("10.20.30.40", 5432))],
    )
    with pytest.raises(pg_tunnel.TunnelError, match="private|loopback|link-local"):
        pg_tunnel.validate_tunnel_url(
            "postgresql://reader:pw@sneaky.example.com:5432/postgres?sslmode=require",
            allow_local=False,
        )


def test_tunnel_never_leaks_credentials_and_enforces_owner_isolation(monkeypatch, scripted_model):
    secret = "UltraSecretPass_9911!"
    fake_url = f"postgresql://tenant_u:{secret}@db.example.com:5432/analytics?sslmode=require"
    monkeypatch.setattr(
        pg_tunnel.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(2, 1, 6, "", ("93.184.216.34", 5432))],
    )

    def _fake_check(mode="read", schema=None, connection=None):
        assert mode == "read"
        active = pg_tunnel.active_tunnel()
        assert active is not None and active.url == fake_url
        return supabase.ConnectionReport(
            url=supabase.mask_password(fake_url),
            mode="read",
            schema=schema or "public",
            database="analytics",
            user="tenant_u",
            server_version="16.2",
            ssl=True,
            table_count=3,
            read_access=True,
        )

    monkeypatch.setattr(supabase, "check_connection", _fake_check)
    monkeypatch.setenv("QUARRY_DEPLOYMENT", "local")
    monkeypatch.setenv("QUARRY_AUTH_MODE", "local")

    with TestClient(create_app(scripted_model([])), base_url="http://localhost") as client:
        alice_h = {"X-Workspace-Owner": "firebase:alice"}
        bob_h = {"X-Workspace-Owner": "firebase:bob"}
        alice_sess = client.post("/api/session", headers=alice_h).json()
        bob_sess = client.post("/api/session", headers=bob_h).json()
        alice_h["X-Workspace-Session"] = alice_sess["id"]
        bob_h["X-Workspace-Session"] = bob_sess["id"]

        tested = client.post(
            "/api/session/postgres/test",
            headers=alice_h,
            json={"url": fake_url, "schema": "public", "label": "My Supabase"},
        )
        assert tested.status_code == 200, tested.text
        assert secret not in tested.text
        assert tested.json()["mode"] == "read"
        assert tested.json()["table_count"] == 3

        connected = client.post(
            "/api/session/postgres/connect",
            headers=alice_h,
            json={"url": fake_url, "schema": "public", "label": "My Supabase"},
        )
        assert connected.status_code == 200, connected.text
        body = connected.json()
        assert secret not in connected.text
        assert body["backend"] == "postgres"
        assert body["active_db"] == "pg:public"
        assert body["pg_tunnel"]["connected"] is True
        assert body["pg_tunnel"]["mode"] == "read"
        assert secret not in repr(pg_tunnel.get_tunnel("firebase:alice", alice_sess["id"]))

        # Verify persisted session SQLite file never contains raw secret or URL
        store_path = config.WORKSPACE_DIR / ".sessions.sqlite"
        if store_path.exists():
            with sqlite3.connect(store_path) as conn:
                rows = conn.execute("SELECT payload_json FROM workspace_sessions").fetchall()
            for (raw_json,) in rows:
                assert secret not in raw_json
                assert "tenant_u:" not in raw_json

        # Bob cannot see or use Alice's tunnel
        bob_view = client.get("/api/session", headers=bob_h).json()
        assert bob_view["backend"] == "sqlite"
        assert bob_view["pg_tunnel"] is None
        assert pg_tunnel.get_tunnel("firebase:bob", bob_sess["id"]) is None
        assert client.delete("/api/session/postgres", headers={**bob_h, "X-Workspace-Session": alice_sess["id"]}).status_code == 403

        # Tunnel enforces read-only even if caller requests readwrite
        entry = pg_tunnel.get_tunnel("firebase:alice", alice_sess["id"])
        with pg_tunnel.use_tunnel(entry):
            assert supabase.get_mode() == "read"
            with pytest.raises(supabase.SupabaseConnectionError):
                supabase.get_mode("readwrite")

        # Sign-out clear-owner clears Alice's tunnel without touching other owners
        cleared = client.post("/api/session/postgres/clear-owner", headers={"X-Workspace-Owner": "firebase:alice"})
        assert cleared.status_code == 200 and cleared.json()["cleared"] == 1
        assert pg_tunnel.get_tunnel("firebase:alice", alice_sess["id"]) is None


def test_google_only_provider_check_in_shared_mode(monkeypatch, scripted_model):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from web import identity

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv("QUARRY_FIREBASE_PROJECT_ID", "fixture-proj")
    monkeypatch.setenv("DB_MODE", "read")
    monkeypatch.setenv("QUARRY_AUTH_MODE", "shared")
    monkeypatch.setenv("QUARRY_GOOGLE_ONLY_CHATS", "1")
    monkeypatch.setattr(identity, "KEYS", SimpleNamespace(get_signing_key=lambda _kid: SimpleNamespace(key=key.public_key())))

    def _hdr(provider: str, sub: str) -> dict:
        import time as _t
        now = int(_t.time())
        claims = {
            "iss": "https://securetoken.google.com/fixture-proj",
            "aud": "fixture-proj",
            "iat": now,
            "auth_time": now,
            "exp": now + 300,
            "sub": sub,
            "firebase": {"sign_in_provider": provider},
        }
        tok = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})
        return {"Authorization": f"Bearer {tok}"}

    with TestClient(create_app(scripted_model([])), base_url="http://localhost") as client:
        # Password provider rejected for chat saving
        resp_pw = client.post("/api/session", headers=_hdr("password", "user-pw"))
        assert resp_pw.status_code == 403
        # Google provider accepted
        resp_g = client.post("/api/session", headers=_hdr("google.com", "user-google"))
        assert resp_g.status_code == 201


def test_live_embedded_pgserver_tunnel_round_trip(monkeypatch, scripted_model):
    pg_dir = Path(r"D:\DATA_SCIENCE2.0\pg_local_data")
    if not pg_dir.exists():
        pytest.skip("Embedded pgserver cluster not present")
    pgserver = pytest.importorskip("pgserver")

    monkeypatch.setenv("QUARRY_DEPLOYMENT", "local")
    monkeypatch.setenv("QUARRY_AUTH_MODE", "local")

    with pgserver.get_server(str(pg_dir), cleanup_mode="stop") as server:
        uri = server.get_uri()

        with TestClient(create_app(scripted_model([])), base_url="http://localhost") as client:
            headers = {"X-Workspace-Owner": "firebase:pg-live-tester"}
            sess = client.post("/api/session", headers=headers).json()
            headers["X-Workspace-Session"] = sess["id"]

            tested = client.post(
                "/api/session/postgres/test",
                headers=headers,
                json={"url": uri, "schema": "agent_data", "label": "Local PG16"},
            )
            assert tested.status_code == 200, tested.text
            assert tested.json()["ok"] is True
            assert tested.json()["table_count"] >= 5

            connected = client.post(
                "/api/session/postgres/connect",
                headers=headers,
                json={"url": uri, "schema": "agent_data", "label": "Local PG16"},
            )
            assert connected.status_code == 200, connected.text
            assert connected.json()["active_db"] == "pg:agent_data"

            cat = client.get("/api/explorer/catalog", headers=headers)
            assert cat.status_code == 200, cat.text
            tables = {r["name"] for db in cat.json()["databases"] for r in db["relations"]}
            assert {"airlines", "flights", "telemetry_pings"}.issubset(tables)

            rows = client.get("/api/explorer/rows", headers=headers, params={"database": "pg:agent_data", "table": "airlines"})
            assert rows.status_code == 200 and len(rows.json()["rows"]) > 0

            disconnected = client.delete("/api/session/postgres", headers=headers)
            assert disconnected.status_code == 200
            assert disconnected.json()["backend"] == "sqlite"
            assert disconnected.json()["pg_tunnel"] is None
