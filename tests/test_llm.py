from unittest.mock import Mock

import httpx
import pytest
from openai import APIStatusError

import config
from agent.llm import MODEL_LIMIT_ERROR, ModelError, get_llm, invoke_structured, model_routes
from agent.schemas import IntentResult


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
    assert invoke_structured(*args, calls=0) == (reply, 2, None, "groq")
    assert [call.args[0] for call in clients.call_args_list] == ["gemini", "groq", "groq", "gemini", "groq"]


def test_mistral_alternate_follows_primary_on_same_endpoint(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-custom")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq,mistral,groq")
    monkeypatch.setenv("MISTRAL_API_KEY", "primary-test-key")
    monkeypatch.setenv("MISTRAL_ALTERNATE_API_KEY", "alternate-test-key")
    monkeypatch.setattr("agent.llm.ChatOpenAI", lambda **options: options)

    assert model_routes(None) == ["gemini", "groq", "mistral", "mistral-alternate"]
    assert model_routes("mistral") == ["mistral", "mistral-alternate"]
    primary, alternate = get_llm("mistral"), get_llm("mistral-alternate")
    assert primary["base_url"] == alternate["base_url"] == "https://api.mistral.ai/v1"
    assert primary["model"] == alternate["model"] == config.DEFAULT_LLM_MODELS["mistral"]
    assert (primary["api_key"], alternate["api_key"]) == ("primary-test-key", "alternate-test-key")
