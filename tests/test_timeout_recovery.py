"""No network. The initial readers share a start instant and join at the slower finish."""
import json
from threading import Barrier, Event, Lock, current_thread, main_thread, local
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import APITimeoutError

import config
from agent import llm, routing, telemetry
from agent.nodes.dual_interpret import dual_interpret
from agent.nodes.generate_sql import generate_sql
from agent.nodes.planner import planner
from agent.schemas import PlanResult, SqlResult
from agent.spec_schemas import Interpretation, TaskSpec
from agent.state import new_turn_state


@pytest.fixture
def sim(monkeypatch):
    t = SimpleNamespace(end=0., sends=[], delays={}, routes=["groq", "gemini", "mistral", "openrouter"])
    thread = local()
    initial_pair, lock = Barrier(2), Lock()

    def now():
        return t.end if current_thread() is main_thread() else getattr(thread, "end", 0.)

    def model(route, **kwargs):
        mock = Mock()
        def structured(schema, **opts):
            return SimpleNamespace(invoke=lambda messages: (route, schema, json.loads(messages[-1][1])))
        mock.with_structured_output.side_effect = structured
        return mock

    def bounded(run, slots, name, event, deadline, *, on_start):
        on_start()
        route, schema, body = run()
        start = now()
        role = body.get("reader_role")
        t.sends.append((route, role, start, deadline))
        delay = t.delays.get(route, 99.)
        thread.end = min(deadline, start + abs(delay))
        if role and current_thread() is not main_thread():
            initial_pair.wait(timeout=5)
        with lock:
            t.end = max(t.end, thread.end)
        if delay < 0:
            raise APITimeoutError(request=httpx.Request("POST", "https://mock.invalid"))
        if start + delay >= deadline:
            raise TimeoutError
        if schema is Interpretation:
            return Interpretation(reader=role, spec=TaskSpec(restated_request=role, entity="events"))
        return schema()

    for mod in (llm, telemetry, "agent.nodes.dual_interpret"):
        if isinstance(mod, str):
            monkeypatch.setattr(mod + ".monotonic", now)
        else:
            monkeypatch.setattr(mod, "monotonic", now)
    monkeypatch.setattr(llm, "get_llm", model)
    monkeypatch.setattr(llm, "bounded_io", bounded)
    monkeypatch.setattr(llm, "_default_timeout", lambda: 8.)
    monkeypatch.setattr(llm, "reasoning_routes", lambda effort: [])
    monkeypatch.setattr(llm, "_configured_routes", lambda: t.routes)
    monkeypatch.setattr(llm, "pool_for_route", lambda r, key: [llm.Credential("fake-" + r)])
    monkeypatch.setattr(llm, "order_routes", lambda routes: routes)
    monkeypatch.setenv("QUARRY_CIRCUIT_ROUTER", "0")
    for route in t.routes:
        monkeypatch.setenv(llm.key_name_for_route(route), "fake")
    return t


def state(seconds=25):
    return new_turn_state("List event details", None, turn_deadline_sec=seconds)


@pytest.mark.parametrize("slow,role", [("groq", "A"), ("gemini", "B")])
def test_retry_missing_lens(sim, slow, role):
    sim.delays = {"groq": .3, "gemini": .3, slow: 99., "mistral": 1.}
    result = dual_interpret(state(), None)
    assert result["interp_a"]["restated_request"] == "A"
    assert result["interp_b"]["restated_request"] == "B"
    assert sim.sends[-1] == ("mistral", role, 4., 6.)
    assert sim.end == 5 and result["model_calls"] == 3
    assert result["telemetry"]["counters"]["model_retries"] == 1


@pytest.mark.parametrize("seconds,expected", [(25, 3), (13, 2), (12, 2), (8, 0)])
def test_stalled_readers_share_one_window(sim, seconds, expected):
    result = dual_interpret(state(seconds), None)
    assert len(sim.sends) == result["model_calls"] == expected
    assert sim.end <= max(0, min(6, seconds - .25 - 8))
    assert all(end - start <= 4 for _, _, start, end in sim.sends)
    assert not result["interp_a"] and not result["interp_b"]


def test_retry_route_cools_before_send(sim, monkeypatch):
    def select(preferred, *, exclude=()):
        if exclude:
            monkeypatch.setattr(llm, "all_cooling_down", lambda route, pool: route == "mistral")
            return "mistral", None
        return "groq", "gemini"
    monkeypatch.setattr("agent.nodes.dual_interpret.reader_routes", select)
    result = dual_interpret(state(), None)
    assert len(sim.sends) == result["model_calls"] == 2
    assert result["telemetry"]["counters"]["model_retries"] == 0


def test_fast_pair(sim):
    sim.delays = {"groq": .25, "gemini": .5}
    result = dual_interpret(state(), None)
    assert result["interp_a"] and result["interp_b"]
    assert sim.end == .5 and result["model_calls"] == 2


@pytest.mark.parametrize("node,route,floor", [(planner, routing.after_planner, 7.25),
                                             (generate_sql, routing.after_generate_sql, 5.25)])
def test_storm_real_node(sim, node, route, floor):
    data = dict(state(), intent="data_question")
    if node == generate_sql:
        data["plan"] = [dict(id=1, kind="sql", description="List event details")]
    result = node(data, None)
    assert result["decision_verdict"] == "abstain" and result["execution_status"] == "cannot_answer"
    assert result["stop_reason"] == "budget_deadline" and route({**data, **result}) == "respond"
    counters = result["telemetry"]["counters"]
    assert counters["data_statements"] == 0
    assert counters["actual_model_requests"] == len(sim.sends) == result["model_calls"]
    assert sim.end == (16 if node == planner else 19.75)
    assert sim.end <= 25 - floor


def invoke(schema, seconds=25., **opts):
    t = telemetry.init_telemetry(seconds)
    return llm.invoke_structured(None, schema, "Test", {}, 0, telemetry=t,
                                 deadline_mono=telemetry.deadline_mono_of(t), **opts)


@pytest.mark.parametrize("schema", [PlanResult, SqlResult])
def test_second_route_recovers(sim, schema):
    sim.delays["gemini"] = 1.
    value, calls, error, provider = invoke(schema)
    assert isinstance(value, schema) and calls == 2 and error is None and provider == "gemini"
    assert sim.end == 9.


@pytest.mark.parametrize("pooled", [True, False])
def test_sdk_timeout_stops_before_next_send(sim, monkeypatch, pooled):
    if pooled:
        monkeypatch.setattr(llm, "pool_for_route", lambda r, key: [llm.Credential("a"), llm.Credential("b")])
    sim.delays["groq"] = -3.
    assert invoke(SqlResult, 10)[1:3] == (1, llm.MODEL_RESERVE)
    assert sim.end == 3. and len(sim.sends) == 1


def test_reasoning_timeout_stops_before_standard(sim, monkeypatch):
    monkeypatch.setattr(llm, "reasoning_routes", lambda effort: [llm.ReasoningRoute("groq", "mock", effort)])
    assert invoke(PlanResult, 12., reasoning_effort="low")[1:3] == (1, llm.MODEL_RESERVE)
    assert len(sim.sends) == 1 and sim.end == 4.75


def test_one_send_and_earlier_repair_deadline(sim):
    t = telemetry.init_telemetry(25)
    assert llm.invoke_structured(None, SqlResult, "Repair", {}, 0, telemetry=t,
                                 deadline_mono=2., max_attempts=1)[1] == 1
    assert sim.end == 2 and len(sim.sends) == 1


def test_global_cap(sim, monkeypatch):
    monkeypatch.setattr(config, "MAX_MODEL_CALLS", 1)
    assert invoke(SqlResult)[1:3] == (1, llm.MODEL_LIMIT_ERROR)
    assert len(sim.sends) == 1


def test_only_one_route_ready(sim, monkeypatch):
    monkeypatch.setattr(llm, "all_cooling_down", lambda route, pool: route != "groq")
    result = generate_sql(dict(state(), intent="data_question",
                               plan=[dict(id=1, kind="sql", description="List event details")]), None)
    assert result["model_calls"] == 1 and sim.end == 8
    assert result["stop_reason"] == "model_error" and result["decision_verdict"] == "abstain"


def test_reader_then_planner_storm(sim):
    data = dict(state(), intent="data_question")
    data.update(dual_interpret(data, None))
    assert sim.end == 6 and data["model_calls"] == 3
    result = planner(data, None)
    assert result["model_calls"] == 5 and sim.end == 17.75
    assert result["decision_verdict"] == "abstain"
    assert result["telemetry"]["counters"]["data_statements"] == 0


def test_real_worker_wait_stops_at_reserve():
    started, release = Event(), Event()
    def stall(messages):
        started.set()
        release.wait(3)
    client = Mock()
    client.with_structured_output.return_value.invoke.side_effect = stall
    t = telemetry.init_telemetry(5.65)
    try:
        result = llm.invoke_structured(client, SqlResult, "test", {}, 0, telemetry=t,
                                       deadline_mono=telemetry.deadline_mono_of(t))
        assert started.is_set() and result[1:3] == (1, llm.MODEL_RESERVE)
        assert telemetry.remaining_deadline_sec(t) > 4.5
        assert t["model_attempts"][0]["outcome"] == "wall_clock_timeout"
    finally:
        release.set()


@pytest.mark.parametrize("schema", [PlanResult, SqlResult])
def test_fast_first_route(sim, schema):
    sim.delays["groq"] = .2
    value, calls, error, provider = invoke(schema)
    assert isinstance(value, schema) and (calls, error, provider) == (1, None, "groq")
    assert sim.end == .2 and sim.sends == [("groq", None, 0., 8.)]


def test_no_dispatch_when_floor_consumes_turn(sim):
    assert invoke(SqlResult, 5.25)[1:3] == (0, llm.MODEL_RESERVE)
    assert not sim.sends


def test_replan_attempt_limit(sim):
    assert invoke(PlanResult, max_attempts=1)[1] == 1
    assert len(sim.sends) == 1 and sim.end == 8
