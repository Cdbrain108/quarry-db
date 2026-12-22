"""Tests for vectorized DuckDB CSV/Parquet import pipeline and live progress job endpoints."""

from __future__ import annotations

import io
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import duckdb
from fastapi.testclient import TestClient

from db.import_files import import_dataset
from web.api import create_app


def test_duckdb_csv_and_parquet_import_emits_live_progress_and_exact_rows(tmp_path: Path):
    # 1. Build realistic CSV + Parquet fixtures (5,000 rows each)
    csv_buf = io.BytesIO()
    lines = ["order_id,customer,amount,paid"]
    for i in range(1, 5001):
        lines.append(f"{i},cust_{i % 50},{(i * 1.5):.2f},{'true' if i % 2 == 0 else 'false'}")
    csv_buf.write(("\n".join(lines) + "\n").encode("utf-8"))
    csv_buf.seek(0)

    pq_path = tmp_path / "events.parquet"
    dc = duckdb.connect(":memory:")
    dc.execute(
        f"COPY (SELECT i AS event_id, 'seg_' || (i % 10) AS segment, i * 2.25 AS score FROM range(1, 5001) t(i)) "
        f"TO '{str(pq_path).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET)"
    )
    dc.close()

    events: list[dict] = []
    with patch("config.WORKSPACE_DIR", tmp_path / "ws"):
        db_name, tables = import_dataset(
            [("orders.csv", csv_buf), ("events.parquet", pq_path.open("rb"))],
            on_progress=events.append,
        )
        db_path = tmp_path / "ws" / f"{db_name}.db"
        assert db_path.is_file()
        by_name = {t["name"]: t for t in tables}
        assert by_name["orders"]["rows"] == 5000 and by_name["orders"]["engine"] == "duckdb_csv"
        assert by_name["events"]["rows"] == 5000 and by_name["events"]["engine"] == "duckdb_parquet"

        conn = sqlite3.connect(db_path)
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 5000
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 5000
        assert round(conn.execute("SELECT SUM(amount) FROM orders").fetchone()[0], 2) == round(sum(i * 1.5 for i in range(1, 5001)), 2)
        conn.close()

    stages = {e["stage"] for e in events}
    assert {"inspecting", "converting", "loading"} <= stages
    assert any((e.get("rows_per_sec") or 0) > 0 for e in events)


def test_async_import_job_endpoints_progress_owner_scope_and_workspace_load(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("QUARRY_PERSIST_SESSIONS", "0")
    monkeypatch.setenv("QUARRY_READ_TRACE", "off")
    csv_bytes = b"id,name,val\n1,alpha,10\n2,beta,20\n3,gamma,30\n"

    with patch("config.WORKSPACE_DIR", tmp_path / "ws"):
        app = create_app()
        with TestClient(app, base_url="http://127.0.0.1") as client:
            sess = client.post("/api/sessions", json={}, headers={"X-Workspace-Owner": "alice"}).json()
            sid = sess["id"]
            hdr = {"X-Workspace-Session": sid, "X-Workspace-Owner": "alice"}

            started = client.post(
                "/api/imports/start",
                headers=hdr,
                files=[("files", ("metrics.csv", csv_bytes, "text/csv"))],
            )
            assert started.status_code == 202, started.text
            job_id = started.json()["job_id"]

            # Poll until ready
            snap = None
            for _ in range(50):
                r = client.get(f"/api/imports/jobs/{job_id}", headers=hdr)
                assert r.status_code == 200
                snap = r.json()
                if snap["status"] in {"done", "error"}:
                    break
                time.sleep(0.05)

            assert snap is not None and snap["status"] == "done", snap
            assert snap["stage"] == "ready"
            assert snap["progress_pct"] == 100
            assert snap["rows_done"] == 3
            assert snap["result"]["session"]["active_db"] == snap["database"]

            # Different owner cannot peek at Alice's import job!
            bob_hdr = {"X-Workspace-Session": sid, "X-Workspace-Owner": "bob"}
            assert client.get(f"/api/imports/jobs/{job_id}", headers=bob_hdr).status_code in (403, 404)
