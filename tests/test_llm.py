import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event
from time import monotonic
from unittest.mock import Mock

import httpx
import pytest
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from openai import APIStatusError, APITimeoutError

import config
from agent.graph import build_graph, thread_config
from agent.key_pool import record_route_outcome, route_circuit_state
from agent.llm import MODEL_LIMIT_ERROR, ModelError, get_llm, invoke_structured, model_routes
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from tests.conftest import v2_interp


@pytest.mark.parametrize(("provider", "key_name", "endpoint"), [
    ("gemini", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    ("groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    ("mistral", "MISTRAL_API_KEY", "https://api.mistral.ai/v1"),
])
def test_provider_uses_its_own_key_and_endpoint(monkeypatch, provider, key_name, endpoint):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "LLM_MODEL", config.DEFAULT_LLM_MODELS[provider])
    monkeypatch.setenv("LLM_BASE_URL", "https://old-gateway.example")
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-test-key")
    monkeypatch.setattr("agent.llm.ChatOpenAI", lambda **options: options)
    monkeypatch.delenv(key_name, raising=False)

    with pytest.raises(ModelError, match=key_name):
        get_llm()

    monkeypatch.setenv(key_name, "provider-test-key")
    model = get_llm()
    assert model["api_key"] == "provider-test-key"
    assert model["base_url"] == endpoint
    assert model["model"] == config.DEFAULT_LLM_MODELS[provider]


def test_fallback_uses_its_provider_endpoint_when_primary_has_a_custom_gateway(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "agentrouter")
    monkeypatch.setenv("LLM_BASE_URL", "https://primary.example/v1")
    monkeypatch.setattr("agent.llm.ChatOpenAI", lambda **options: options)
    client = get_llm("openai", api_key="test-only", model_name="test-model")
    assert client["base_url"] == "https://api.openai.com/v1"


def test_model_auth_error_names_the_configured_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "agentrouter")
    monkeypatch.delenv("LLM_FALLBACK_PROVIDERS", raising=False)
    model = Mock()
    request = httpx.Request("POST", "https://provider.example")
    model.with_structured_output.return_value.invoke.side_effect = APIStatusError(
        "rejected client", response=httpx.Response(401, request=request), body=None,
    )
    monkeypatch.setattr("agent.llm.get_llm", lambda route: model)

    result, calls, error, _ = invoke_structured(None, IntentResult, "Classify the request.", {}, 0)

    assert result is None and calls == 1
    assert "HTTP 401" in error and "AGENTROUTER_API_KEY" in error and "Show tables" in error


def test_model_route_sticks_for_a_turn_and_shares_call_limit(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-primary")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq,mistral")
    monkeypatch.setattr(config, "MAX_MODEL_CALLS", 3)
    gemini, groq = Mock(), Mock()
    reply = IntentResult(intent="data_question")
    request = httpx.Request("POST", "https://provider.example")
    gemini.with_structured_output.return_value.invoke.side_effect = APIStatusError(
        "rate limit", response=httpx.Response(429, request=request), body=None,
    )
    groq.with_structured_output.return_value.invoke.return_value = reply
    clients = Mock(side_effect={"gemini": gemini, "groq": groq}.__getitem__)
    monkeypatch.setattr("agent.llm.get_llm", clients)

    args = (None, IntentResult, "Classify the request.", {})
    assert invoke_structured(*args, calls=0) == (reply, 2, None, "groq")
    assert invoke_structured(*args, calls=2, preferred="groq") == (reply, 3, None, "groq")
    assert invoke_structured(*args, calls=3, preferred="groq") == (None, 3, MODEL_LIMIT_ERROR, "groq")
    assert invoke_structured(*args, calls=0) == (reply, 1, None, "groq")  # The primary key is still cooling down.
    assert [call.args[0] for call in clients.call_args_list] == ["gemini", "groq", "groq", "groq"]


@pytest.mark.parametrize("best_effort", [False, True])
def test_provider_timeout_moves_on_without_retrying_same_route(monkeypatch, best_effort):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq")
    primary, fallback = Mock(), Mock()
    primary.with_structured_output.return_value.invoke.side_effect = APITimeoutError(
        request=httpx.Request("POST", "https://provider.example"),
    )
    reply = IntentResult(intent="data_question")
    fallback.with_structured_output.return_value.invoke.return_value = reply
    clients = Mock(side_effect=lambda route, **kwargs: {"gemini": primary, "groq": fallback}[route])
    monkeypatch.setattr("agent.llm.get_llm", clients)

    result, calls, error, route = invoke_structured(
        None, IntentResult, "Classify the request.", {}, 0, best_effort=best_effort,
    )

    assert primary.with_structured_output.return_value.invoke.call_count == 1
    if best_effort:
        clients.assert_called_once_with("gemini", timeout=8.0)
        assert calls == 1 and result is None and "timed out" in error
    else:
        assert (result, calls, error, route) == (reply, 2, None, "groq")


def test_mistral_alternate_follows_primary_on_same_endpoint(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-custom")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq,mistral,groq")
    monkeypatch.setenv("MISTRAL_API_KEY", "primary-test-key")
    monkeypatch.setenv("MISTRAL_ALTERNATE_API_KEY", "alternate-test-key")
    monkeypatch.setattr("agent.llm.ChatOpenAI", lambda **options: options)

    assert model_routes(None) == ["gemini", "groq", "mistral", "mistral-alternate"]
    assert model_routes("mistral") == ["mistral", "mistral-alternate", "gemini", "groq"]
    primary, alternate = get_llm("mistral"), get_llm("mistral-alternate")
    assert primary["base_url"] == alternate["base_url"] == "https://api.mistral.ai/v1"
    assert primary["model"] == alternate["model"] == config.DEFAULT_LLM_MODELS["mistral"]
    assert (primary["api_key"], alternate["api_key"]) == ("primary-test-key", "alternate-test-key")


def test_dispatch_skips_open_route_and_admits_one_half_open_probe(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq")
    monkeypatch.setenv("QUARRY_CIRCUIT_ROUTER", "1")
    reply = IntentResult(intent="data_question")
    primary, fallback = Mock(), Mock()
    started, finish = Event(), Event()

    def probe(messages):
        started.set()
        assert finish.wait(timeout=5)
        return reply

    primary.with_structured_output.return_value.invoke.side_effect = probe
    fallback.with_structured_output.return_value.invoke.return_value = reply
    monkeypatch.setattr("agent.llm.get_llm", {"gemini": primary, "groq": fallback}.__getitem__)

    def invoke():
        return invoke_structured(None, IntentResult, "Classify.", {}, 0, max_attempts=1)

    record_route_outcome("gemini", ok=False, kind="timeout")
    assert invoke() == (reply, 1, None, "groq")
    primary.with_structured_output.return_value.invoke.assert_not_called()

    # Exercise the transport admission with both turns selecting the probing route first.
    monkeypatch.setattr("agent.llm.model_routes", lambda _: ["gemini", "groq"])
    record_route_outcome("gemini", ok=True)
    record_route_outcome("gemini", ok=False, kind="timeout", now=monotonic() - 20)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(invoke)
        try:
            assert started.wait(timeout=3)
            assert invoke() == (reply, 1, None, "groq")
        finally:
            finish.set()
        assert first.result() == (reply, 1, None, "gemini")
    primary.with_structured_output.return_value.invoke.assert_called_once()
    assert route_circuit_state("gemini") == "closed"


def test_key_pool_parses_samvaad_file_and_rotates_past_rate_limit(tmp_path, monkeypatch):
    from agent.key_pool import clear_cooldowns, parse_api_keys_file

    clear_cooldowns()
    keys_file = tmp_path / "API_KEYS.txt"
    keys_file.write_text(
        "# comment\n"
        "Groq = gsk_key_one\n"
        "Groq = gsk_key_two\n"
        "Gemini = gem_key_one\n"
        "cloud_flare = https://worker.example.dev\n",
        encoding="utf-8",
    )
    parsed = parse_api_keys_file(keys_file)
    assert parsed["groq"] == ["gsk_key_one", "gsk_key_two"]
    assert parsed["gemini"] == ["gem_key_one"]
    assert parsed["cloudflare"] == ["https://worker.example.dev/v1"]

    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "LLM_MODEL", config.DEFAULT_LLM_MODELS["groq"])
    monkeypatch.setenv("API_KEYS_FILE", str(keys_file))
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "gemini,cloudflare")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)

    used_keys = []
    request = httpx.Request("POST", "https://api.groq.com/openai/v1")
    reply = IntentResult(intent="data_question")

    def fake_get_llm(route, *, timeout=None, api_key=None, base_url=None):
        used_keys.append((route, api_key, base_url))
        client = Mock()
        if api_key == "gsk_key_one":
            client.with_structured_output.return_value.invoke.side_effect = APIStatusError(
                "rate limit", response=httpx.Response(429, request=request), body=None,
            )
        else:
            client.with_structured_output.return_value.invoke.return_value = reply
        return client

    monkeypatch.setattr("agent.llm.get_llm", fake_get_llm)

    result, calls, error, route = invoke_structured(None, IntentResult, "Classify.", {}, 0)
    assert (result, calls, error, route) == (reply, 2, None, "groq")
    assert [k for _, k, _ in used_keys] == ["gsk_key_one", "gsk_key_two"]

    # Next call should skip the cooling-down first key and go straight to gsk_key_two.
    used_keys.clear()
    result2, calls2, error2, route2 = invoke_structured(None, IntentResult, "Classify.", {}, 0)
    assert (result2, calls2, error2, route2) == (reply, 1, None, "groq")
    assert [k for _, k, _ in used_keys] == ["gsk_key_two"]
    clear_cooldowns()


def test_route_diagnostics_reports_pools_without_keys(monkeypatch, tmp_path):
    from agent.llm import route_diagnostics

    monkeypatch.setattr(config, "LLM_PROVIDER", "inception")
    monkeypatch.setattr(config, "LLM_MODEL", "mercury-3")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq")
    monkeypatch.setenv("INCEPTION_API_KEY", "inc_secret_key")
    monkeypatch.setenv("INCEPTION_API_KEYS", "inc_second_key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)
    monkeypatch.setenv("API_KEYS_FILE", str(tmp_path / "missing.txt"))

    info = route_diagnostics()

    assert info["provider"] == "inception" and info["model"] == "mercury-3"
    assert info["routes"][0] == {"route": "inception", "credentials": 2, "ready": True}
    assert info["routes"][1] == {"route": "groq", "credentials": 0, "ready": False}
    assert "inc_secret_key" not in str(info)


def test_credential_limits_leave_other_eligible_credentials_available(monkeypatch):
    monkeypatch.setattr(config, 'LLM_PROVIDER', 'groq')
    monkeypatch.setenv('GROQ_API_KEY', 'first')
    monkeypatch.setenv('GROQ_API_KEYS', 'second,third')
    monkeypatch.setenv('LLM_FALLBACK_PROVIDERS', '')
    sent = []
    reply = IntentResult(intent='data_question')

    def client(route, **options):
        key = options['api_key']
        def invoke(_):
            sent.append(key)
            if key != 'third':
                raise APIStatusError('quota', response=httpx.Response(429, request=httpx.Request('POST', 'https://example.test')), body=None)
            return reply
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = invoke
        return model

    monkeypatch.setattr('agent.llm.get_llm', client)
    args = (None, IntentResult, 'Classify.', {})
    deadline = monotonic() + 4
    assert invoke_structured(*args, 0, max_attempts=2, deadline_mono=deadline)[:2] == (None, 2)
    assert invoke_structured(*args, 2, max_attempts=1, deadline_mono=deadline) == (reply, 3, None, 'groq')
    assert sent == ['first', 'second', 'third']


def test_cooling_preferred_credential_does_not_hide_an_earlier_healthy_provider(monkeypatch):
    monkeypatch.setattr(config, 'LLM_PROVIDER', 'groq')
    monkeypatch.setenv('LLM_FALLBACK_PROVIDERS', 'gemini')
    monkeypatch.setenv('GROQ_API_KEY', 'primary')
    monkeypatch.setenv('GEMINI_API_KEY', 'backup')
    reply = IntentResult(intent='data_question')
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = reply
    monkeypatch.setattr('agent.llm.get_llm', lambda route: model)
    # Authentication cooldown of a sole preferred credential must not hide a configured fallback.
    from agent.key_pool import Credential, mark_cooldown
    mark_cooldown('gemini', Credential('backup'), 45)
    result = invoke_structured(None, IntentResult, 'Classify.', {}, 0, preferred='gemini', max_attempts=1)
    assert result == (reply, 1, None, 'groq')


def test_retry_after_applies_to_the_same_credential_across_reasoning_profiles(monkeypatch):
    from agent.llm import route_diagnostics

    monkeypatch.setattr(config, 'LLM_PROVIDER', 'groq')
    monkeypatch.setenv('GROQ_API_KEY', 'test-key')
    monkeypatch.setenv('LLM_REASONING_PROVIDER', 'groq')
    monkeypatch.setenv('LLM_FALLBACK_PROVIDERS', '')
    clock = [100.0]
    monkeypatch.setattr('agent.key_pool.monotonic', lambda: clock[0])
    model = Mock()
    runner = model.with_structured_output.return_value
    response = httpx.Response(429, headers={'Retry-After': '90'}, request=httpx.Request('POST', 'https://example.test'))
    runner.invoke.side_effect = [APIStatusError('quota', response=response, body=None), PlanResult()]
    monkeypatch.setattr('agent.llm.get_llm', lambda *a, **kw: model)
    args = (None, PlanResult, 'Plan.', {})
    assert invoke_structured(*args, calls=0, reasoning_effort='low', max_attempts=1)[1] == 1
    clock[0] += 80
    info = route_diagnostics()
    assert not info['routes'][0]['ready'] and not info['reasoning_routes'][0]['ready']
    assert invoke_structured(*args, calls=1, reasoning_effort='medium')[1] == 1
    assert runner.invoke.call_count == 1
    clock[0] += 11
    assert invoke_structured(*args, calls=1) == (PlanResult(), 2, None, 'groq')


def test_slow_route_is_demoted_in_favor_of_faster_fallback(monkeypatch):
    from agent.key_pool import clear_cooldowns, record_latency

    clear_cooldowns()
    monkeypatch.setattr(config, "LLM_PROVIDER", "inception")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq,gemini")
    monkeypatch.setenv("INCEPTION_API_KEY", "inc_key")
    monkeypatch.setenv("GROQ_API_KEY", "groq_key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_key")

    # Simulate inception having a latency spike (6s > 4.5s threshold).
    record_latency("inception", 6000.0, threshold_ms=4500.0)
    assert model_routes(None) == ["groq", "gemini", "inception"]
    # Even if inception was previously preferred, a slow preferred route yields to fast fallbacks.
    assert model_routes("inception") == ["groq", "gemini", "inception"]
    clear_cooldowns()


def test_reasoning_failure_falls_back_and_preserves_fast_route_affinity(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "inception")
    monkeypatch.setattr(config, "LLM_MODEL", "mercury-3")
    monkeypatch.setenv("LLM_REASONING_PROVIDER", "inception")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq")
    monkeypatch.setenv("INCEPTION_API_KEY", "planning-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "backup-test-key")
    selected = []
    plan = PlanResult(steps=[Step(id=1, kind="sql", description="A read step")])

    def get_client(route, **options):
        selected.append((route, options.get("reasoning_effort")))
        model = Mock()
        if route == "inception" and options.get("reasoning_effort"):
            model.with_structured_output.return_value.invoke.side_effect = APITimeoutError(
                request=httpx.Request("POST", "https://example.test"),
            )
        else:
            model.with_structured_output.return_value.invoke.return_value = plan
        return model

    monkeypatch.setattr("agent.llm.get_llm", get_client)
    args = (None, PlanResult, "Plan a read.", {})
    telemetry = {}
    assert invoke_structured(*args, calls=0, telemetry=telemetry, reasoning_effort="low") == (plan, 2, None, "inception")
    assert [(attempt["provider"], attempt["reasoning_effort"], attempt["outcome"])
            for attempt in telemetry["model_attempts"]] == [
        ("inception", "low", "APITimeoutError"), ("inception", None, "ok"),
    ]
    assert model_routes(None) == ["inception", "groq"]
    assert invoke_structured(*args, calls=2, preferred="inception", reasoning_effort="low") == (plan, 3, None, "inception")
    assert selected == [("inception", "low"), ("inception", None), ("groq", "low")]
    assert invoke_structured(*args, calls=3, preferred="inception", reasoning_effort="low",
                             deadline_mono=monotonic() + 1) == (plan, 4, None, "inception")
    assert selected[-1] == ("inception", None)


def test_reasoning_effort_and_shortened_timeout_reach_the_provider_request(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "")
    monkeypatch.setenv("LLM_REASONING_PROVIDER", "groq")
    monkeypatch.setenv("LLM_REASONING_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_REASONING_TIMEOUT_SEC", "5")
    monkeypatch.setenv("LLM_STRUCTURED_METHOD", "json_mode")
    monkeypatch.setenv("GROQ_API_KEY", "transport-test-key")
    requests = []

    def serve(request):
        requests.append((json.loads(request.content), request.extensions["timeout"]["read"]))
        return httpx.Response(200, json={
            "id": "synthetic-completion",
            "object": "chat.completion",
            "created": 0,
            "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": '{"steps":[]}',
            }}],
        })

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        def get_client(route, *, timeout, api_key, base_url, model_name, reasoning_effort):
            return ChatOpenAI(
                model=model_name, api_key=api_key, base_url="https://example.test/v1",
                reasoning_effort=reasoning_effort, timeout=timeout, http_client=client, use_responses_api=False,
            )

        monkeypatch.setattr("agent.llm.get_llm", get_client)
        result, calls, error, _ = invoke_structured(
            None, PlanResult, "Plan.", {}, 0, reasoning_effort="medium", deadline_mono=monotonic() + 4,
        )
    assert result == PlanResult() and calls == 1 and error is None
    body, timeout = requests[0]
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "medium" and body["response_format"] == {"type": "json_object"}
    assert 0 < timeout <= 2


def test_planning_multistep_sql_and_repair_use_reasoning_while_raw_count_skips_models(school, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "inception")
    monkeypatch.setattr(config, "LLM_MODEL", "mercury-3")
    monkeypatch.setenv("LLM_REASONING_PROVIDER", "inception")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "")
    monkeypatch.setenv("INCEPTION_API_KEY", "graph-test-key")
    responses = deque([
        IntentResult(intent="data_question"),
        *v2_interp("Give student names and the largest roll number."),
        PlanResult(steps=[
            Step(id=1, kind="sql", description="List the names", target_entity="students"),
            Step(id=2, kind="sql", description="Show the largest roll number", target_entity="students"),
        ]),
        SqlResult(statements=["SELECT name FROM students ORDER BY id"]),
        SqlResult(statements=["SELECT MAX(missing_column) FROM students"]),
        SqlResult(statements=["SELECT MAX(roll_number) FROM students"]),
    ])

    def get_client(route, **options):
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = lambda messages: responses.popleft()
        return model

    monkeypatch.setattr("agent.llm.get_llm", get_client)
    graph = build_graph(InMemorySaver())
    state = graph.invoke(new_turn_state("Give student names and the largest roll number.", "school"), thread_config("multi"))
    assert [rs["rows"] for rs in state["results"]["result_sets"]] == [[["Ana"], ["Ben"], ["Cleo"]], [[250]]]
    attempts = state["telemetry"]["model_attempts"]
    v2_attempts = [("Interpretation", None), ("Interpretation", None)] if config.NEW_FLOW else []
    assert [(attempt["stage"], attempt["reasoning_effort"]) for attempt in attempts] == [
        ("IntentResult", None), *v2_attempts, ("PlanResult", "low"), ("SqlResult", "low"), ("SqlResult", "low"), ("SqlResult", "medium"),
    ]
    count = graph.invoke(new_turn_state("How many students are there?", "school"), thread_config("raw"))
    assert count["results"]["rows"] == [[3]]
    assert count["telemetry"]["model_attempts"] == []


def test_a_single_file_only_credential_reaches_the_client(tmp_path, monkeypatch):
    key_file = tmp_path / "API_KEYS.txt"
    key_file.write_text("Groq = file-only-test-key\n", encoding="utf8")
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("API_KEYS_FILE", str(key_file))
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = IntentResult(intent="data_question")
    client = Mock(return_value=model)
    monkeypatch.setattr("agent.llm.get_llm", client)
    output, calls, error, _ = invoke_structured(None, IntentResult, "Classify.", {}, 0)
    assert output.intent == "data_question" and calls == 1 and error is None
    client.assert_called_once_with("groq", api_key="file-only-test-key", base_url=None, timeout=None)


def test_provider_cannot_hold_the_turn_past_its_wall_clock_deadline():
    release = Event()
    started = Event()

    def slow_response(request):
        started.set()
        release.wait(2)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": '{"steps":[]}'}}]})

    with httpx.Client(transport=httpx.MockTransport(slow_response)) as client:
        model = ChatOpenAI(model="test", api_key="test", base_url="https://example.test/v1", http_client=client,
                           max_retries=0, use_responses_api=False)
        telemetry = {}
        before = monotonic()
        try:
            output, calls, error, _ = invoke_structured(model, PlanResult, "Plan.", {}, 0, telemetry=telemetry,
                                                       deadline_mono=before + 0.4)
            assert started.is_set()
            assert monotonic() - before < 1.5
            assert output is None and calls == 1 and "time budget" in error
            assert telemetry["model_attempts"][0]["outcome"] == "wall_clock_timeout"
        finally:
            release.set()


def test_stalled_route_yields_to_fallback_before_turn_deadline(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "gemini")
    monkeypatch.setenv("GROQ_API_KEY", "primary-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "backup-test-key")
    monkeypatch.setattr("agent.llm._default_timeout", lambda: .25)
    release = Event()
    primary, backup = Mock(), Mock()
    primary.with_structured_output.return_value.invoke.side_effect = lambda _: release.wait(5)
    backup.with_structured_output.return_value.invoke.return_value = PlanResult()
    monkeypatch.setattr("agent.llm.get_llm", lambda route: primary if route == "groq" else backup)
    telemetry = {}
    try:
        answer = invoke_structured(None, PlanResult, "Plan.", {}, 0, telemetry=telemetry, deadline_mono=monotonic() + 3)
        assert answer == (PlanResult(), 2, None, "gemini")
        assert [(a["provider"], a["outcome"]) for a in telemetry["model_attempts"]] == [
            ("groq", "wall_clock_timeout"), ("gemini", "ok"),
        ]
        assert telemetry["counters"] == {"actual_model_requests": 2, "model_retries": 1}
    finally:
        release.set()


def test_cancelled_provider_keeps_its_slot_until_transport_exits(monkeypatch):
    slots = BoundedSemaphore(1)
    monkeypatch.setattr("agent.llm._PROVIDER_SLOTS", slots)
    cancel, release = Event(), Event()
    model = Mock()

    def stall(messages):
        cancel.set()
        release.wait(5)
        return PlanResult()

    runner = model.with_structured_output.return_value
    runner.invoke.side_effect = stall
    telemetry = {"cancel_event": cancel}
    started = monotonic()
    try:
        answer = invoke_structured(model, PlanResult, "Plan.", {}, 0, telemetry=telemetry, deadline_mono=started + 4)
        assert answer[1:3] == (1, "Turn cancelled by user.") and monotonic() - started < 1
        assert telemetry["model_attempts"][0]["outcome"] == "cancelled"
        second = {}
        answer = invoke_structured(model, PlanResult, "Plan.", {}, 0, telemetry=second, deadline_mono=monotonic() + .15)
        assert answer[1] == 0 and "time budget" in answer[2]
        assert runner.invoke.call_count == 1 and not second.get("model_attempts")
    finally:
        release.set()
    assert slots.acquire(timeout=1)
    slots.release()
def test_dual_readers_spread_configured_routes_and_keep_successful_route(monkeypatch):
    from agent.nodes.dual_interpret import dual_interpret
    from agent.spec_schemas import Interpretation, TaskSpec
    from agent.state import new_turn_state

    monkeypatch.setattr('config.LLM_PROVIDER', 'groq')
    monkeypatch.setenv('LLM_FALLBACK_PROVIDERS', 'gemini')
    for key in ('GROQ_API_KEY', 'GEMINI_API_KEY'):
        monkeypatch.setenv(key, 'dummy-test')
    preferences = {}

    def invoke(model, schema, prompt, context, calls, preferred, **kwargs):
        preferences[context['reader_role']] = preferred
        if context['reader_role'] == 'A':
            return None, calls + 1, 'timeout', preferred
        result = Interpretation(reader='B', spec=TaskSpec(restated_request='Count events', entity='events'))
        return result, calls + 1, None, preferred

    monkeypatch.setattr('agent.nodes.dual_interpret.invoke_structured', invoke)
    out = dual_interpret(new_turn_state('Count events', None), None)
    assert preferences == {'A': 'groq', 'B': 'gemini'}
    assert out['model_route'] == 'gemini' and out['model_calls'] == 2


def test_two_failed_readers_can_use_one_untried_route_within_the_same_deadline(monkeypatch):
    from agent.nodes.dual_interpret import dual_interpret
    from agent.spec_schemas import Interpretation, TaskSpec
    from agent.state import new_turn_state

    monkeypatch.setattr('config.LLM_PROVIDER', 'groq')
    monkeypatch.setenv('LLM_FALLBACK_PROVIDERS', 'gemini,mistral')
    for provider in ('groq', 'gemini', 'mistral'):
        monkeypatch.setenv(f'{provider.upper()}_API_KEY', 'dummy-test')
    attempts = []

    def invoke(model, schema, prompt, context, calls, preferred, **kwargs):
        attempts.append((preferred, kwargs['deadline_mono']))
        if preferred != 'mistral':
            return None, calls + 1, 'Unavailable', preferred
        spec = TaskSpec(restated_request='Count tagged parcels', entity='parcels')
        return Interpretation(reader=context['reader_role'], spec=spec), calls + 1, None, preferred

    monkeypatch.setattr('agent.nodes.dual_interpret.invoke_structured', invoke)
    state = new_turn_state('Count tagged parcels', None)
    result = dual_interpret(state, None)
    assert {route for route, _ in attempts} == {'groq', 'gemini', 'mistral'}
    assert len({deadline for _, deadline in attempts}) == 1
    assert result['model_calls'] == 3 and result['model_route'] == 'mistral'
    assert [r['entity'] for r in (result['interp_a'], result['interp_b']) if r] == ['parcels']
    attempts.clear()
    monkeypatch.setattr('config.MAX_MODEL_CALLS', 2)
    capped = dual_interpret(state, None)
    assert capped['status'] == 'failed' and len(attempts) == 2


def test_auto_reasoning_fails_over_across_keys_and_providers_and_413_switches_fast(monkeypatch):
    from agent.key_pool import clear_cooldowns

    clear_cooldowns()
    monkeypatch.setattr(config, "LLM_PROVIDER", "inception")
    monkeypatch.setattr(config, "LLM_MODEL", "mercury-3")
    monkeypatch.delenv("LLM_REASONING_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_REASONING_MODEL", raising=False)
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq,gemini")
    monkeypatch.setenv("INCEPTION_API_KEY", "inc_k1")
    monkeypatch.setenv("INCEPTION_API_KEYS", "inc_k2")
    monkeypatch.setenv("GROQ_API_KEY", "groq_k1")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_k1")

    seen = []
    plan = PlanResult(steps=[Step(id=1, kind="sql", description="Read data")])
    req = httpx.Request("POST", "https://example.test/v1")

    def fake_get_llm(route, *, timeout=None, api_key=None, base_url=None, model_name=None, reasoning_effort=None):
        seen.append((route, api_key, model_name, reasoning_effort))
        model = Mock()
        if route == "inception":
            # Key 1 hits 429, key 2 hits 413 -> switches immediately to groq reasoning!
            code = 429 if api_key == "inc_k1" else 413
            model.with_structured_output.return_value.invoke.side_effect = APIStatusError(
                f"err {code}", response=httpx.Response(code, request=req), body=None,
            )
        elif route == "groq" and model_name == "openai/gpt-oss-120b":
            # Groq hits 413 on large payload -> switches immediately to gemini!
            model.with_structured_output.return_value.invoke.side_effect = APIStatusError(
                "payload too large", response=httpx.Response(413, request=req), body=None,
            )
        else:
            model.with_structured_output.return_value.invoke.return_value = plan
        return model

    monkeypatch.setattr("agent.llm.get_llm", fake_get_llm)
    result, calls, error, _ = invoke_structured(None, PlanResult, "Plan.", {}, 0, reasoning_effort="low")
    assert result == plan and error is None
    assert calls == 4  # inc_k1(429) -> inc_k2(413) -> groq(413) -> gemini(ok)
    assert [r for r, *_ in seen] == ["inception", "inception", "groq", "gemini"]
    clear_cooldowns()
