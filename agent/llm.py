import json
import logging
from time import sleep

from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError
from pydantic import ValidationError

import config

PROVIDERS = {
    "agentrouter": ("AGENTROUTER_API_KEY", "https://agentrouter.org/v1"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "mistral": ("MISTRAL_API_KEY", "https://api.mistral.ai/v1"),
    "openai": ("OPENAI_API_KEY", None),
    "openai-compatible": ("OPENAI_API_KEY", None),
}
FALLBACK_PROVIDERS = {"gemini", "groq", "mistral", "openai", "agentrouter"}
MODEL_LIMIT_ERROR = "The model call limit was reached. Try a smaller request."
MODEL_AUTH_ERROR = "Model authentication failed"


class ModelError(Exception):
    pass


def key_name_for_route(route: str) -> str:
    return "MISTRAL_ALTERNATE_API_KEY" if route == "mistral-alternate" else PROVIDERS[route][0]


def get_llm(route: str | None = None):
    route = route or config.LLM_PROVIDER
    provider = "mistral" if route == "mistral-alternate" else route
    if provider not in PROVIDERS:
        raise ModelError(f"Set LLM_PROVIDER to one of: {', '.join(PROVIDERS)}.")
    key_name = key_name_for_route(route)
    _, url = PROVIDERS[provider]
    api_key = config.get_setting(key_name)
    if not api_key:
        raise ModelError(f"Set `{key_name}` in `.env` and restart the app. "
                         "You can still browse databases or run the SQLite sample report.")
    if provider in {"agentrouter", "openai", "openai-compatible"}:
        url = config.get_setting("LLM_BASE_URL") or url
    if provider == "openai-compatible" and not url:
        raise ModelError("Set LLM_BASE_URL to your provider's API endpoint.")
    model = config.LLM_MODEL if provider == config.LLM_PROVIDER else config.DEFAULT_LLM_MODELS[provider]
    if not model:
        raise ModelError("Set LLM_MODEL to a model supported by your provider.")
    method = config.get_setting("LLM_STRUCTURED_METHOD", "json_mode")
    if method not in {"json_mode", "json_schema", "function_calling"}:
        raise ModelError("Set LLM_STRUCTURED_METHOD to json_mode, json_schema, or function_calling.")
    return ChatOpenAI(
        model=model, api_key=api_key, base_url=url, timeout=45, max_retries=0,
        use_responses_api=provider not in FALLBACK_PROVIDERS
        and config.get_setting("LLM_USE_RESPONSES", "false").lower() == "true",
    )


def model_routes(preferred: str | None) -> list[str]:
    fallbacks = [name.strip().lower() for name in config.get_setting("LLM_FALLBACK_PROVIDERS").split(",") if name.strip()]
    if set(fallbacks) - FALLBACK_PROVIDERS:
        raise ModelError("Use gemini, groq, or mistral in LLM_FALLBACK_PROVIDERS.")
    routes = list(dict.fromkeys([config.LLM_PROVIDER, *fallbacks]))
    alternate = config.get_setting("MISTRAL_ALTERNATE_API_KEY")
    if "mistral" in routes and alternate and alternate != config.get_setting("MISTRAL_API_KEY"):
        routes.insert(routes.index("mistral") + 1, "mistral-alternate")
    return routes[routes.index(preferred):] if preferred in routes else routes


def invoke_structured(llm, schema, instructions: str, context: dict, calls: int, preferred: str | None = None):
    if calls >= config.MAX_MODEL_CALLS:
        return None, calls, MODEL_LIMIT_ERROR, preferred
    system = instructions + "\nReturn one JSON object matching this schema:\n" + json.dumps(schema.model_json_schema())
    body = json.dumps(context, ensure_ascii=False, default=str)
    if llm is not None:
        output, calls, error = invoke_on_route(llm, schema, system, body, calls, has_fallback=False)
        return output, calls, error, preferred
    try:
        routes = model_routes(preferred)
    except ModelError as exc:
        return None, calls, str(exc), preferred
    errors = []
    for index, route in enumerate(routes):
        try:
            model = get_llm(route)
        except (ModelError, ValueError) as exc:
            errors.append(str(exc))
            continue
        output, calls, error = invoke_on_route(model, schema, system, body, calls, has_fallback=index < len(routes) - 1)
        if error is None:
            return output, calls, None, route
        if calls >= config.MAX_MODEL_CALLS:
            return None, calls, MODEL_LIMIT_ERROR, preferred
        if error.startswith(MODEL_AUTH_ERROR):
            key_name = key_name_for_route(route)
            error += (f" Check `{key_name}` and `LLM_PROVIDER` in `.env`, then restart the app. "
                      "You can still use Show tables or browse the database in the explorer.")
        errors.append(error)
    if len(errors) == 1:
        return None, calls, errors[0], preferred
    details = " ".join(f"{route} — {error}" for route, error in zip(routes, errors))
    return None, calls, "No configured model route succeeded. " + details, preferred


def invoke_on_route(model, schema, system: str, body: str, calls: int, *, has_fallback: bool):
    format_retry = False
    api_retries = 0
    try:
        runner = model.with_structured_output(schema, method=config.get_setting("LLM_STRUCTURED_METHOD", "json_mode"))
    except (ModelError, ValueError) as exc:
        return None, calls, str(exc)
    while calls < config.MAX_MODEL_CALLS:
        calls += 1
        reminder = "\nReturn valid JSON only, with the exact requested fields." if format_retry else ""
        try:
            output = runner.invoke([("system", system + reminder), ("human", body)])
            return schema.model_validate(output), calls, None
        except (OutputParserException, ValidationError, TypeError):
            if format_retry:
                return None, calls, "The model returned invalid structured output twice. Try rephrasing the request."
            format_retry = True
        except (APIConnectionError, APIStatusError) as exc:
            code = getattr(exc, "status_code", None)
            if code in {401, 403} or getattr(exc, "code", None) == "API_KEY_INVALID":
                detail = f"HTTP {code}" if code else "invalid API key"
                return None, calls, f"{MODEL_AUTH_ERROR} ({detail})."
            if code == 402:
                return None, calls, "The model provider returned HTTP 402 (Payment Required). Check the API account's plan or billing."
            if code == 404:
                return None, calls, "The model isn't available at this endpoint. Check LLM_MODEL and LLM_BASE_URL."
            if code is not None and code < 500 and code not in {408, 429}:
                return None, calls, f"The model gateway rejected the request (HTTP {code}). Check the model and structured-output settings."
            max_retries = 1 if (has_fallback and code != 429) else (0 if has_fallback else 2)
            if api_retries >= max_retries:
                if code == 429:
                    return None, calls, "The model provider reported a rate or usage limit. Check the API key's quota or try again later."
                return None, calls, "The model service did not respond. Try again in a moment."
            api_retries += 1
            sleep(0.35 * api_retries)
        except Exception as exc:
            logging.getLogger(__name__).warning("Model invocation failed: %s", type(exc).__name__)
            return None, calls, "The model could not process this request. Check the gateway settings or try again."
    return None, calls, MODEL_LIMIT_ERROR
