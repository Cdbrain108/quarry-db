"""Unseen/random-schema tests for Mission 2 conversational output, metadata fast paths, and formatting."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import config
from agent.evidence import validate_narration
from agent.meta_fastpath import (
    explain_column_from_schema,
    explain_relationship_from_schema,
    parse_column_explain_question,
    parse_distinct_values_question,
    parse_relationship_question,
    parse_sample_rows_question,
)
from agent.nodes.inspect_env import inspect_env
from agent.nodes.intent import intent_check
from agent.nodes.planner import planner
from agent.nodes.respond import respond
from agent.routing import after_inspect, _uses_deterministic_fast_path
from agent.state import new_turn_state
from db.sandbox import display_cell


def _make_dual_workspace(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(config, "WORKSPACE_DIR", ws)
    p1 = ws / "alpha_fleet.db"
    con1 = sqlite3.connect(p1)
    con1.executescript(
        """
        CREATE TABLE depots (depot_id INTEGER PRIMARY KEY, city TEXT NOT NULL);
        CREATE TABLE trips (trip_id INTEGER PRIMARY KEY, depot_id INTEGER REFERENCES depots(depot_id),
                            carrier TEXT NOT NULL, cargo_tons REAL);
        CREATE TABLE manifests (manifest_id INTEGER PRIMARY KEY, trip_id INTEGER REFERENCES trips(trip_id),
                                manifest_code TEXT);
        INSERT INTO depots VALUES (1, 'Bhopal'), (2, 'Pune');
        INSERT INTO trips VALUES (10, 1, 'NorthStar', 14.5), (11, 2, 'BlueLine', 22.0);
        INSERT INTO manifests VALUES (100, 10, 'M-100');
        """
    )
    con1.close()
    p2 = ws / "beta_events.db"
    con2 = sqlite3.connect(p2)
    con2.executescript(
        """
        CREATE TABLE trips (id INTEGER PRIMARY KEY, event_label TEXT);
        INSERT INTO trips VALUES (1, 'Expo');
        """
    )
    con2.close()
    return p1, p2


def test_meta_explain_column_and_relationship_zero_llm(tmp_path, monkeypatch) -> None:
    _make_dual_workspace(tmp_path, monkeypatch)
    st = new_turn_state("explain column carrier of trips", "alpha_fleet")
    st["messages"] = []
    i_out = intent_check(st, llm=None)
    assert i_out["intent"] == "data_question"
    assert i_out["db_action"] == "explain_schema"
    e_out = inspect_env({**st, **i_out})
    assert after_inspect({**st, **i_out, **e_out}) == "respond"
    r_out = respond({**st, **i_out, **e_out}, llm=None)
    assert "alpha_fleet" in r_out["final_message"]
    assert "trips.carrier" in r_out["final_message"]
    assert "NorthStar" in r_out["final_message"]
    assert r_out["model_calls"] == 0

    st_rel = new_turn_state("how are depots and manifests connected?", "alpha_fleet")
    st_rel["messages"] = []
    ri = intent_check(st_rel, llm=None)
    re_out = inspect_env({**st_rel, **ri})
    rr = respond({**st_rel, **ri, **re_out}, llm=None)
    assert "trips" in rr["final_message"]
    assert rr["model_calls"] == 0


def test_meta_sample_rows_and_distinct_values_deterministic_plan(tmp_path, monkeypatch) -> None:
    _make_dual_workspace(tmp_path, monkeypatch)
    schema = inspect_env({**new_turn_state("ping", "alpha_fleet"), "intent": "data_question", "db_action": None})["schema"]
    assert parse_sample_rows_question("give me 5 sample rows from trips", schema) == ("trips", 5)
    assert parse_distinct_values_question("what values are in carrier of trips?", schema) == ("trips", "carrier")

    st = new_turn_state("give me 5 sample rows from trips", "alpha_fleet")
    st["schema"] = schema
    st["live_schema"] = schema
    st["intent"] = "data_question"
    st["target_db"] = "alpha_fleet"
    assert _uses_deterministic_fast_path(st) is True
    p_out = planner(st, llm=None)
    assert p_out["plan"][0]["verified_read_sql"] == 'SELECT * FROM "trips" LIMIT 5'
    assert p_out.get("model_calls", 0) == 0


def test_display_cell_decodes_utf8_bytes_and_preserves_binary_hex() -> None:
    assert display_cell(b"4119907") == "4119907"
    assert display_cell(bytearray(b"Bhopal-Hub")) == "Bhopal-Hub"
    assert display_cell(b"\x89PNG\r\n\xff\x00").startswith("0x89504e47")


def test_active_db_not_autofederated_when_columns_match_active(tmp_path, monkeypatch) -> None:
    _make_dual_workspace(tmp_path, monkeypatch)
    st = new_turn_state("top 5 trips by cargo_tons", "alpha_fleet", auto_discover=True)
    st["intent"] = "data_question"
    st["db_action"] = None
    out = inspect_env(st)
    assert out["target_db"] == "alpha_fleet"
    assert not out.get("federated_dbs")


def test_natural_read_summary_strictly_matches_grid() -> None:
    st = new_turn_state("top 2 trips by cargo_tons", "alpha_fleet")
    st["intent"] = "data_question"
    st["risk"] = "read"
    st["target_db"] = "alpha_fleet"
    st["plan"] = [{"id": 1, "kind": "sql"}]
    st["step_sql"] = ["SELECT carrier, cargo_tons FROM trips ORDER BY cargo_tons DESC LIMIT 2"]
    results = {
        "columns": ["carrier", "cargo_tons"],
        "rows": [["BlueLine", 22.0], ["NorthStar", 14.5]],
        "truncated": False,
        "effects": ["SELECT: 2 rows"],
        "result_sets": [
            {
                "name": "result_1",
                "columns": ["carrier", "cargo_tons"],
                "rows": [["BlueLine", 22.0], ["NorthStar", 14.5]],
                "truncated": False,
                "row_count": 2,
                "execution_status": "ok",
            }
        ],
    }
    st["results"] = results
    out = respond(st, llm=None)
    assert "Found **2** rows in `alpha_fleet`" in out["final_message"]
    assert "BlueLine" in out["final_message"]
    ok, err = validate_narration(out["final_message"], out["results"], None)
    assert ok, err
    assert out["results"]["result_sets"][0]["rows"] == [["BlueLine", 22.0], ["NorthStar", 14.5]]
