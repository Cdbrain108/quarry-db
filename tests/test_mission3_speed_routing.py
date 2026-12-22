"""Unseen/random-schema tests for Mission 3 latency, fast top-N paths, stage caps, and route health."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver

import config
from agent import key_pool, llm as llm_mod
from agent.graph import build_graph, thread_config
from agent.meta_fastpath import looks_like_simple_top_n_intent, parse_simple_top_n_question
from agent.nodes.dual_interpret import clear_interpretation_cache, dual_interpret
from agent.nodes.intent import intent_check
from agent.schemas import IntentResult
from agent.spec_schemas import Interpretation, TaskSpec
from agent.state import new_turn_state


def _make_logistics_db(tmp_path: Path, monkeypatch) -> dict:
    ws = tmp_path / "ws_m3"
    ws.mkdir()
    monkeypatch.setattr(config, "WORKSPACE_DIR", ws)
    p = ws / "freight_yard.db"
    con = sqlite3.connect(p)
    con.executescript(
        """
        CREATE TABLE docks (dock_id INTEGER PRIMARY KEY, zone TEXT NOT NULL);
        CREATE TABLE pallets (
            pallet_id INTEGER PRIMARY KEY,
            dock_id INTEGER REFERENCES docks(dock_id),
            sku TEXT NOT NULL,
            gross_kg REAL
        );
        INSERT INTO docks VALUES (1, 'North'), (2, 'South');
        INSERT INTO pallets VALUES
            (10, 1, 'SKU-A', 120.5),
            (11, 1, 'SKU-B', NULL),
            (12, 2, 'SKU-C', 45.0),
            (13, 2, 'SKU-D', 310.0);
        """
    )
    con.close()
    from db.inspector import get_schema

    return get_schema(p)


def test_simple_top_n_fast_path_end_to_end_zero_llm(tmp_path, monkeypatch) -> None:
    schema = _make_logistics_db(tmp_path, monkeypatch)
    assert parse_simple_top_n_question("top 2 pallets by gross_kg", schema) == ("pallets", "gross_kg", "DESC", 2)
    assert parse_simple_top_n_question("lowest 2 pallets by gross_kg", schema) == ("pallets", "gross_kg", "ASC", 2)
    # Filtered or aggregated questions must NOT trigger unfiltered top-N shortcut
    assert parse_simple_top_n_question("top 2 pallets by gross_kg where gross_kg > 50", schema) is None
    assert parse_simple_top_n_question("top 2 docks by total gross_kg", schema) is None
    assert looks_like_simple_top_n_intent("top 5 orders by o_totalprice where o_totalprice > 10") is False

    class _NoCallLLM:
        def with_structured_output(self, *_a, **_kw):
            raise AssertionError("LLM must not be called on deterministic top-N fast path")

    g = build_graph(InMemorySaver(), _NoCallLLM())
    out_top = g.invoke(new_turn_state("top 2 pallets by gross_kg", "freight_yard"), thread_config("m3-top"))
    assert out_top["execution_status"] == "done"
    assert out_top["decision_verdict"] == "fast_path_execute"
    assert out_top["model_calls"] == 0
    assert [r[2] for r in out_top["results"]["rows"]] == ["SKU-D", "SKU-A"]

    out_low = g.invoke(new_turn_state("lowest 2 pallets by gross_kg", "freight_yard"), thread_config("m3-low"))
    assert out_low["execution_status"] == "done"
    assert out_low["model_calls"] == 0
    # NULL gross_kg row is sorted NULLS LAST so actual minimum rows appear first
    assert [r[2] for r in out_low["results"]["rows"]] == ["SKU-C", "SKU-A"]


def test_intent_preserves_out_of_scope_with_active_db(tmp_path, monkeypatch) -> None:
    _make_logistics_db(tmp_path, monkeypatch)
    seen = []

    class _NotDbModel:
        def with_structured_output(self, schema, **_kw):
            class _R:
                def invoke(self, _msgs):
                    seen.append(schema.__name__)
                    return IntentResult(intent="not_db")
            return _R()

    st = new_turn_state("What is the capital of France?", "freight_yard")
    st["messages"] = []
    out = intent_check(st, _NotDbModel())
    assert seen == ["IntentResult"]
    assert out["intent"] == "not_db"


def test_qwen_hidden_reasoning_stage_timeout_and_parse_error_demotion(monkeypatch) -> None:
    key_pool.clear_cooldowns()
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "LLM_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "gemini")
    monkeypatch.setenv("GROQ_API_KEY", "groq-k1")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-k1")
    monkeypatch.setenv("QUARRY_CIRCUIT_ROUTER", "1")
    monkeypatch.setattr(llm_mod, "_default_timeout", lambda: 10.0)

    captured_options = []
    seen_routes = []

    def fake_chat_openai(**opts):
        captured_options.append(opts)
        return opts

    monkeypatch.setattr(llm_mod, "ChatOpenAI", fake_chat_openai)
    client_opts = llm_mod.get_llm("groq", api_key="groq-k1")
    assert client_opts.get("extra_body") == {"reasoning_format": "hidden"}

    def fake_get_llm(route, **opts):
        seen_routes.append((route, opts.get("timeout")))
        m = Mock()
        if route == "groq":
            m.with_structured_output.return_value.invoke.side_effect = OutputParserException("bad json <think>")
        else:
            m.with_structured_output.return_value.invoke.return_value = IntentResult(intent="data_question")
        return m

    monkeypatch.setattr(llm_mod, "get_llm", fake_get_llm)
    telemetry = {}
    # Call 1 (max_attempts=1 like dual_interpret): 1st parse_error fails fast and falls back, not open yet
    res1 = llm_mod.invoke_structured(None, IntentResult, "Classify", {}, 0, max_attempts=1, telemetry=telemetry)
    assert res1[0] is None and key_pool.route_circuit_state("groq") == "closed"

    # Call 2 on groq: 2nd consecutive parse_error trips groq circuit to open
    res2 = llm_mod.invoke_structured(None, IntentResult, "Classify", {}, 0, max_attempts=1, telemetry=telemetry)
    assert res2[0] is None and key_pool.route_circuit_state("groq") == "open"

    # Call 3 immediately skips groq and goes straight to gemini
    seen_routes.clear()
    res3 = llm_mod.invoke_structured(None, IntentResult, "Classify", {}, 0, max_attempts=1, telemetry=telemetry)
    assert res3[0] == IntentResult(intent="data_question") and res3[3] == "gemini"
    assert [r for r, _ in seen_routes] == ["gemini"]
    key_pool.clear_cooldowns()


def test_dual_interpret_cache_hit_and_fingerprint_invalidation(tmp_path, monkeypatch) -> None:
    clear_interpretation_cache()
    _make_logistics_db(tmp_path, monkeypatch)
    calls_made = []

    def fake_invoke(_llm, schema, _prompt, ctx, calls, preferred, **_kw):
        calls_made.append((ctx["reader_role"], preferred))
        return Interpretation(reader=ctx["reader_role"], spec=TaskSpec(restated_request="List pallets", entity="pallets")), calls + 1, None, preferred

    monkeypatch.setattr("agent.nodes.dual_interpret.invoke_structured", fake_invoke)
    st = new_turn_state("List all pallets ordered by sku", "freight_yard")
    st["db_fingerprint"] = "fp_v1"
    out1 = dual_interpret(st, llm=None)
    assert out1["model_calls"] == 2 and len(calls_made) == 2

    # Same db_fingerprint + same question -> cache hit with 0 new model calls
    out2 = dual_interpret(st, llm=None)
    assert out2["model_calls"] == 0
    assert out2["telemetry"].get("interpretation_cache") == "hit"
    assert len(calls_made) == 2

    # Schema/DB change changes db_fingerprint -> invalidates cache
    st_new = {**st, "db_fingerprint": "fp_v2"}
    out3 = dual_interpret(st_new, llm=None)
    assert out3["model_calls"] == 2 and len(calls_made) == 4
    clear_interpretation_cache()
