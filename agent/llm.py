import json
import logging
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from math import isfinite
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep, time

from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import ValidationError

import config
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, TimeoutError as FuturesTimeout, wait as futures_wait
from agent.key_pool import (
    STAGE_TIMEOUT_CAP,
    Credential,
    admit_route,
    all_cooling_down,
    defer_route,
    finish_route_attempt,
    is_slow_route,
    mark_cooldown,
    order_routes,
    plan_stage_attempts,
    pool_for_route,
    record_latency,
    record_payload_too_large,
    record_route_outcome,
    route_available,
    route_circuit_state,
    route_ewma_ms,
    route_fits_payload,
    route_opened_until,
    select_credentials,
)
from agent.telemetry import add_counter, bounded_io, deadline_mono_of, get_cancel_event, is_cancelled

PROVIDERS = {
    "agentrouter": ("AGENTROUTER_API_KEY", "https://agentrouter.org/v1"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "inception": ("INCEPTION_API_KEY", "https://api.inceptionlabs.ai/v1"),
    "mistral": ("MISTRAL_API_KEY", "https://api.mistral.ai/v1"),
    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "nvidia": ("NVIDIA_API_KEY", "https://integrate.api.nvidia.com/v1"),
    "cloudflare": ("CLOUDFLARE_URL", None),
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
    "openai-compatible": ("OPENAI_API_KEY", None),
}
FALLBACK_PROVIDERS = {
    "gemini", "groq", "inception", "mistral", "openrouter", "nvidia", "cloudflare", "openai", "agentrouter",
}
MODEL_LIMIT_ERROR = "The model call limit was reached. Try a smaller request."
MODEL_AUTH_ERROR = "Model authentication failed"
MODEL_TIMEOUT = "The model provider timed out. Try again in a moment."
MODEL_ROUTES_TIMED_OUT = "The available model routes timed out. Please try again."
MODEL_RESERVE = "Not enough time remains to safely complete and publish the query."
MODEL_CANCELLED = "Turn cancelled by user."
MODEL_INVALID_STRUCTURED_OUTPUT = "The model returned invalid structured output."
MODEL_ROUTE_UNAVAILABLE = "The model route is cooling down."
RESULT_NARRATION_TIMEOUT_SEC = 8.0
DEFAULT_LLM_TIMEOUT_SEC = 8.0
DEFAULT_REASONING_TIMEOUT_SEC = 6.0
DEFAULT_SLOW_ROUTE_MS = 4500.0
_LOG = logging.getLogger(__name__)
_REAL_CHAT_OPENAI = ChatOpenAI
_PROVIDER_SLOTS = BoundedSemaphore(8)
_DEFAULT_PROVIDER_SLOTS = _PROVIDER_SLOTS
_PER_PROVIDER_SLOTS: dict[str, BoundedSemaphore] = {}
_PER_PROVIDER_SLOTS_LOCK = Lock()


def _slots_for_provider(provider: str | None) -> BoundedSemaphore:
    """Isolate blocked/hung HTTP threads per provider so one slow API never starves healthy routes."""
    if _PROVIDER_SLOTS is not _DEFAULT_PROVIDER_SLOTS or not provider:
        return _PROVIDER_SLOTS
    with _PER_PROVIDER_SLOTS_LOCK:
        sem = _PER_PROVIDER_SLOTS.get(provider)
        if sem is None:
            sem = BoundedSemaphore(6)
            _PER_PROVIDER_SLOTS[provider] = sem
        return sem
_CLIENT_CACHE: dict[tuple, ChatOpenAI] = {}
_STARTED_AT = time()


class ModelError(Exception):
    pass


class RouteUnavailable(Exception):
    pass


def model_failure(error: str) -> dict:
    if error in (MODEL_RESERVE, MODEL_ROUTES_TIMED_OUT):
        reason = "budget_deadline" if error == MODEL_RESERVE else "model_error"
        return {"status": "failed", "decision_verdict": "abstain", "stop_reason": reason,
                "execution_status": "cannot_answer", "cannot_do_reason": error, "last_error": error}
    if error == MODEL_CANCELLED:
        reason = "cancelled"
    elif error == MODEL_LIMIT_ERROR:
        reason = "budget_model_calls"
    elif "time budget" in error.lower() or "deadline" in error.lower():
        reason = "budget_deadline"
    else:
        reason = "model_error"
    return {"status": "failed", "stop_reason": reason, "last_error": error,
            "execution_status": "cancelled" if reason == "cancelled" else "execution_failed"}


@dataclass(frozen=True)
class ReasoningRoute:
    route: str
    model: str
    effort: str

    @property
    def latency_key(self) -> str:
        return f"reasoning:{self.route}:{self.model}:{self.effort}"


def key_name_for_route(route: str) -> str:
    return "MISTRAL_ALTERNATE_API_KEY" if route == "mistral-alternate" else PROVIDERS[route][0]


def _default_timeout() -> float:
    raw = config.get_setting("LLM_TIMEOUT_SEC")
    if raw:
        try:
            return max(2.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_LLM_TIMEOUT_SEC


def _model_name(route: str) -> str:
    provider = "mistral" if route == "mistral-alternate" else route
    return config.LLM_MODEL if provider == config.LLM_PROVIDER else config.DEFAULT_LLM_MODELS.get(provider, "")


def get_llm(route: str | None = None, *, timeout: float | None = None,
            api_key: str | None = None, base_url: str | None = None,
            model_name: str | None = None, reasoning_effort: str | None = None):
    route = route or config.LLM_PROVIDER
    provider = "mistral" if route == "mistral-alternate" else route
    if provider not in PROVIDERS:
        raise ModelError(f"Set LLM_PROVIDER to one of: {', '.join(PROVIDERS)}.")
    key_name = key_name_for_route(route)
    _, url = PROVIDERS[provider]
    if base_url:
        url = base_url
    if provider == "cloudflare":
        url = url or config.get_setting("CLOUDFLARE_URL") or config.get_setting("LLM_BASE_URL")
        if not url:
            raise ModelError("Set `CLOUDFLARE_URL` or `API_KEYS_FILE` in `.env` and restart the app.")
        api_key = api_key or "cf-free"
    else:
        api_key = api_key or config.get_setting(key_name)
        if not api_key:
            raise ModelError(f"Set `{key_name}` in `.env` and restart the app. "
                             "You can still browse databases or run the SQLite sample report.")
    if provider == config.LLM_PROVIDER and provider in {"agentrouter", "openai", "openai-compatible"}:
        url = config.get_setting("LLM_BASE_URL") or url
    if provider == "openai-compatible" and not url:
        raise ModelError("Set LLM_BASE_URL to your provider's API endpoint.")
    model = model_name or _model_name(route)
    if not model:
        raise ModelError("Set LLM_MODEL to a model supported by your provider.")
    method = config.get_setting("LLM_STRUCTURED_METHOD", "json_mode")
    if method not in {"json_mode", "json_schema", "function_calling"}:
        raise ModelError("Set LLM_STRUCTURED_METHOD to json_mode, json_schema, or function_calling.")
    effective_timeout = _default_timeout() if timeout is None else timeout
    use_responses = (
        provider in {"openai", "openai-compatible"}
        and config.get_setting("LLM_USE_RESPONSES", "false").lower() == "true"
    )
    options = {
        "model": model, "api_key": api_key, "base_url": url, "timeout": effective_timeout, "max_retries": 0,
        "use_responses_api": use_responses,
    }
    effort = reasoning_effort
    if effort is None and provider == "inception" and model == "mercury-3":
        effort = "instant"
    if provider == "groq" and model.startswith("qwen/"):
        options["extra_body"] = {"reasoning_format": "hidden"}
    if effort is not None and provider in {"inception", "groq", "gemini", "openai"}:
        options["reasoning_effort"] = effort
    if ChatOpenAI is _REAL_CHAT_OPENAI:
        cache_key = (route, model, url, api_key, effective_timeout, use_responses, effort)
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached
        client = ChatOpenAI(**options)
        _CLIENT_CACHE[cache_key] = client
        return client
    return ChatOpenAI(**options)


def _slow_threshold_ms() -> float:
    raw = config.get_setting("LLM_SLOW_MS")
    if raw:
        try:
            return max(500.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_SLOW_ROUTE_MS


def _configured_routes() -> list[str]:
    fallbacks = [name.strip().lower() for name in config.get_setting("LLM_FALLBACK_PROVIDERS").split(",") if name.strip()]
    if set(fallbacks) - FALLBACK_PROVIDERS:
        raise ModelError(f"Use supported providers in LLM_FALLBACK_PROVIDERS: {', '.join(sorted(FALLBACK_PROVIDERS))}.")
    if config.LLM_PROVIDER not in PROVIDERS:
        raise ModelError(f"Set LLM_PROVIDER to one of: {', '.join(PROVIDERS)}.")
    routes = list(dict.fromkeys([config.LLM_PROVIDER, *fallbacks]))
    alternate = config.get_setting("MISTRAL_ALTERNATE_API_KEY")
    if "mistral" in routes and alternate and alternate != config.get_setting("MISTRAL_API_KEY"):
        routes.insert(routes.index("mistral") + 1, "mistral-alternate")
    return routes


def model_routes(preferred: str | None) -> list[str]:
    routes = _configured_routes()
    start = routes.index(preferred) if preferred in routes else 0
    return order_routes(routes[start:] + routes[:start])


def reader_routes(preferred: str | None, *, exclude=()) -> tuple[str | None, str | None]:
    """Start the parallel readers on distinct available providers when possible."""
    try:
        routes = model_routes(preferred)
    except ModelError:
        return (None, None) if exclude else (preferred, preferred)  # invoke_structured reports the configuration error.
    use_circuit = config.get_setting('QUARRY_CIRCUIT_ROUTER', '1') != '0'
    used = {r.removesuffix('-alternate') for r in exclude if r}
    ready = [r for r in routes if r.removesuffix('-alternate') not in used and (not use_circuit or route_available(r))
             and (pool := pool_for_route(r, key_name_for_route(r))) and not all_cooling_down(r, pool)]
    if not ready:
        return (None, None) if exclude else (preferred, preferred)
    primary = ready[0]
    secondary = next((r for r in ready if r.removesuffix('-alternate') != primary.removesuffix('-alternate')), primary)
    return primary, secondary


def reasoning_routes(effort: str) -> list[ReasoningRoute]:
    provider = config.get_setting("LLM_REASONING_PROVIDER").lower()
    if provider == "off":
        return []
    model = config.get_setting("LLM_REASONING_MODEL")
    if model and not provider:
        provider = config.LLM_PROVIDER
    defaults = config.DEFAULT_REASONING_MODELS
    configured = _configured_routes()
    if provider:
        if provider not in PROVIDERS:
            raise ModelError("Set LLM_REASONING_PROVIDER to a supported provider or off.")
        model = model or defaults.get(provider, "")
        if not model:
            raise ModelError("Set LLM_REASONING_MODEL for the selected reasoning provider.")
    routes = {route: defaults[route] for route in configured if route in defaults}
    if provider:
        routes = {provider: model, **{route: name for route, name in routes.items() if route != provider}}
    else:
        ordered = order_routes(list(routes.keys()))
        routes = {route: routes[route] for route in ordered}
    return [ReasoningRoute(route, name, effort) for route, name in routes.items()]


def _reasoning_timeout() -> float:
    try:
        timeout = float(config.get_setting("LLM_REASONING_TIMEOUT_SEC", str(DEFAULT_REASONING_TIMEOUT_SEC)))
        if isfinite(timeout) and timeout > 0:
            return timeout
    except ValueError:
        pass
    return DEFAULT_REASONING_TIMEOUT_SEC


def route_diagnostics() -> dict:
    """Summarize configured routes and credential counts without exposing key material."""
    routes: list[str] = []
    error = None
    try:
        routes = model_routes(None)
    except ModelError as exc:
        error = str(exc)
    entries = []
    for route in routes:
        try:
            pool = pool_for_route(route, key_name_for_route(route))
        except (ModelError, ValueError):
            pool = []
        ready = bool(pool) and not all_cooling_down(route, pool) and (
            config.get_setting('QUARRY_CIRCUIT_ROUTER', '1') == '0' or route_available(route))
        entries.append({"route": route, "credentials": len(pool), "ready": ready})
    reasoning = []
    reasoning_error = None
    try:
        for profile in reasoning_routes("low"):
            pool = pool_for_route(profile.route, key_name_for_route(profile.route))
            key = profile.latency_key
            ready = bool(pool) and not all_cooling_down(profile.route, pool) and not is_slow_route(key) and (
                config.get_setting('QUARRY_CIRCUIT_ROUTER', '1') == '0' or route_available(key))
            reasoning.append({"route": profile.route, "model": profile.model, "ready": ready})
    except ModelError as exc:
        reasoning_error = str(exc)
    try:
        env_changed = (config.ROOT / ".env").stat().st_mtime > _STARTED_AT
    except OSError:
        env_changed = False
    return {
        "provider": config.LLM_PROVIDER,
        "model": config.LLM_MODEL,
        "fallbacks": config.get_setting("LLM_FALLBACK_PROVIDERS"),
        "routes": entries,
        "reasoning_routes": reasoning,
        "reasoning_error": reasoning_error,
        "error": error,
        "env_changed_since_start": env_changed,
    }


def _credential_backoff(exc, status: int | None) -> float:
    """Honor the provider's Retry-After on this credential, including across reasoning efforts."""
    default = 45.0 if status in {413, 429} else 600.0
    response = getattr(exc, 'response', None)
    header = response.headers.get('Retry-After', '').strip() if response is not None else ''
    if not header:
        return default
    try:
        seconds = float(header) if header.isdecimal() else parsedate_to_datetime(header).timestamp() - time()
        return max(seconds, default)
    except (ValueError, TypeError, OverflowError):
        return default


def _try_reasoning(schema, system, body, calls, effort, *, deadline_mono, telemetry, attempt_state, attempts_budget):
    configured_timeout = _reasoning_timeout()
    timeout = configured_timeout
    if deadline_mono is not None:
        remaining = deadline_mono - monotonic()
        if remaining < 2.0:
            return None, calls, None
        # Leave time for SQL execution or for a standard-route fallback.
        timeout = min(timeout, remaining / 2)
    explicit_pin = bool(config.get_setting("LLM_REASONING_PROVIDER") or config.get_setting("LLM_REASONING_MODEL"))
    try:
        profiles = reasoning_routes(effort)
    except ModelError as exc:
        _LOG.warning("Reasoning route ignored: %s", exc)
        return None, calls, None
    last_error = None
    tried_profiles = 0
    had_slow_or_parse_fail = False
    use_circuit = config.get_setting("QUARRY_CIRCUIT_ROUTER", "1") != "0"
    for index, profile in enumerate(profiles):
        if calls >= config.MAX_MODEL_CALLS:
            return None, calls, MODEL_LIMIT_ERROR
        if deadline_mono is not None and monotonic() >= deadline_mono:
            return None, calls, last_error
        if attempts_budget is not None and attempt_state["count"] >= attempts_budget[0]:
            break
        if tried_profiles >= 2 and not explicit_pin and deadline_mono is not None and had_slow_or_parse_fail:
            break
        pool = pool_for_route(profile.route, key_name_for_route(profile.route))
        if is_slow_route(profile.latency_key):
            continue
        if use_circuit and not explicit_pin and (not route_available(profile.latency_key) or route_circuit_state(profile.route) == "open"):
            continue
        has_next_profile = (index < len(profiles) - 1) and not explicit_pin
        candidates = select_credentials(profile.route, pool)[:min(len(pool), 2 if has_next_profile else 4)]
        if not candidates:
            continue
        if index >= 2 and not explicit_pin and deadline_mono is not None and (deadline_mono - monotonic()) < 9.0:
            break
        profile_timeout = timeout if index == 0 or explicit_pin else (min(timeout, 3.5) if index == 1 else min(timeout, 2.2))
        tried_profiles += 1
        for cred_index, credential in enumerate(candidates):
            if calls >= config.MAX_MODEL_CALLS:
                return None, calls, MODEL_LIMIT_ERROR
            if deadline_mono is not None and monotonic() >= deadline_mono:
                return None, calls, last_error
            if attempts_budget is not None and attempt_state["count"] >= attempts_budget[0]:
                break
            try:
                model = get_llm(
                    profile.route, timeout=configured_timeout, api_key=credential.api_key, base_url=credential.base_url,
                    model_name=profile.model, reasoning_effort=profile.effort,
                )
            except (ModelError, ValueError) as exc:
                _LOG.warning("Could not prepare reasoning provider %s: %s", profile.route, type(exc).__name__)
                defer_route(profile.latency_key, 60.0)
                break
            has_more = has_next_profile or (cred_index < len(candidates) - 1)
            output, calls, error = invoke_on_route(
                model, schema, system, body, calls, has_fallback=has_more,
                attempt_once=bool(attempts_budget is not None and attempts_budget[0] <= 1),
                provider=profile.route, no_sleep=True, model_name=profile.model, reasoning_effort=profile.effort,
                latency_key=profile.latency_key, request_timeout=profile_timeout, credential=credential,
                deadline_mono=deadline_mono, telemetry=telemetry, attempt_state=attempt_state,
                attempts_budget=attempts_budget,
            )
            if output is not None:
                return output, calls, None
            last_error = error
            if error in (MODEL_CANCELLED, MODEL_RESERVE):
                return None, calls, error
            if error == MODEL_ROUTE_UNAVAILABLE:
                if all_cooling_down(profile.route, [credential]):
                    continue
                break
            if explicit_pin:
                if error and not all_cooling_down(profile.route, [credential]):
                    defer_route(profile.latency_key, 60.0)
                return None, calls, error
            # Endpoint-wide errors (timeout, HTTP 400/404/413, invalid JSON) switch provider immediately.
            if error and any(tok in error for tok in ("timed out", "did not respond", "HTTP 400", "HTTP 413", "not available at this endpoint", "invalid structured output")):
                if "timed out" in error or "invalid structured output" in error or "did not respond" in error:
                    had_slow_or_parse_fail = True
                defer_route(profile.latency_key, 60.0)
                break
        if explicit_pin:
            break
    return None, calls, last_error


_STAGE_BY_SCHEMA = {
    "IntentResult": "intent",
    "ClarificationClassification": "clarify_classify",
    "Interpretation": "interpret",
    "PlanResult": "plan",
    "SqlResult": "sql",
    "ReadReview": "review",
    "ResultReview": "review_result",
    "ReadExplanation": "narrate",
    "ResponseResult": "respond",
}


def invoke_structured(llm, schema, instructions: str, context: dict, calls: int, preferred: str | None = None,
                      *, best_effort: bool = False, max_attempts: int | None = None,
                      deadline_mono: float | None = None, telemetry: dict | None = None,
                      reasoning_effort: str | None = None, reader_retry: bool = False):
    if is_cancelled(telemetry):
        return None, calls, MODEL_CANCELLED, preferred
    if calls >= config.MAX_MODEL_CALLS:
        return None, calls, MODEL_LIMIT_ERROR, preferred
    if deadline_mono is not None and monotonic() >= deadline_mono:
        return None, calls, "The turn time budget was exceeded before contacting the model.", preferred
    if max_attempts is not None and max_attempts <= 0:
        return None, calls, "Model attempt budget exhausted.", preferred
    attempt_once = best_effort or (max_attempts == 1)
    attempts_budget = [max_attempts] if max_attempts is not None else None
    attempt_state = {"count": 0, "reader_retry": reader_retry}
    if schema.__name__ in {"PlanResult", "SqlResult"} and deadline_mono is not None and telemetry:
        turn = deadline_mono_of(telemetry)
        if turn is not None:
            # B1 static_check downstream floor, net of the clock's finalize hold.
            held = min(0.25, float(telemetry.get("deadline_sec") or 0) * 0.05)
            downstream = 0.5 + 2 + 2 + 0.75 - held
            cutoff = turn - downstream - (2 if schema.__name__ == "PlanResult" else 0)
            if cutoff < deadline_mono:  # B1 repair already has its own earlier deadline.
                attempt_state["cutoff"] = cutoff
    system = instructions + "\nReturn one JSON object matching this schema:\n" + json.dumps(schema.model_json_schema(), separators=(",", ":"))
    body = json.dumps(context, ensure_ascii=False, separators=(",", ":"), default=str)
    if llm is not None:
        output, calls, error = invoke_on_route(
            llm, schema, system, body, calls, has_fallback=False, attempt_once=attempt_once,
            deadline_mono=deadline_mono, telemetry=telemetry, attempt_state=attempt_state,
            attempts_budget=attempts_budget,
        )
        return output, calls, error, preferred
    try:
        routes = model_routes(preferred)
        if reader_retry:  # Never rotate back to either initial reader if the fresh route cools.
            routes = [route for route in routes if route == preferred]
    except ModelError as exc:
        return None, calls, str(exc), preferred
    errors = []
    if reasoning_effort and not best_effort:
        output, calls, error = _try_reasoning(
            schema, system, body, calls, reasoning_effort, deadline_mono=deadline_mono,
            telemetry=telemetry, attempt_state=attempt_state, attempts_budget=attempts_budget,
        )
        if output is not None:
            # Standard-route affinity belongs to intent, routine SQL, and narration.
            return output, calls, None, preferred
        if error:
            if error in (MODEL_CANCELLED, MODEL_RESERVE):
                return None, calls, error, preferred
            if attempt_once and attempt_state["count"]:
                return None, calls, error, preferred
            if calls >= config.MAX_MODEL_CALLS:
                return None, calls, MODEL_LIMIT_ERROR, preferred
            errors.append(("Reasoning", error))
    # A preferred provider sets priority, not eligibility. Never send before a cooldown expires.
    route_pools = [(route, pool_for_route(route, key_name_for_route(route))) for route in routes]
    active_routes = [
        (route, pool) for route, pool in route_pools
        if not pool or not all_cooling_down(route, pool)
    ]
    if not active_routes and not errors:
        return None, calls, MODEL_ROUTE_UNAVAILABLE, preferred

    use_circuit = config.get_setting("QUARRY_CIRCUIT_ROUTER", "1") != "0"
    stage = _STAGE_BY_SCHEMA.get(schema.__name__, "sql")
    est_tokens = max(1, (len(system) + len(body)) // 3)
    if active_routes and not best_effort:
        fitting_routes = [(r, p) for r, p in active_routes if route_fits_payload(r, est_tokens)]
        if fitting_routes:
            active_routes = fitting_routes
    if use_circuit and active_routes and not best_effort:
        non_open = [(r, p) for r, p in active_routes if route_circuit_state(r) != "open"]
        if not non_open and not errors:
            if attempt_once or len(active_routes) <= 1:
                return None, calls, MODEL_ROUTE_UNAVAILABLE, preferred
            # If every eligible route's circuit tripped simultaneously, probe the earliest-expiring routes instead of dead-ending.
            active_routes = sorted(active_routes, key=lambda item: route_opened_until(item[0]))[:2]
        elif non_open:
            closed = [(r, p) for r, p in non_open if route_circuit_state(r) == "closed"]
            half_open = [(r, p) for r, p in non_open if route_circuit_state(r) == "half_open"]
            if half_open:
                # Preserve caller/configured priority when a half-open probe is admitted first.
                active_routes = non_open
            elif preferred and any(r == preferred and not is_slow_route(r) for r, _ in closed):
                pref_pair = [item for item in closed if item[0] == preferred]
                rest_closed = sorted((item for item in closed if item[0] != preferred), key=lambda item: route_ewma_ms(item[0]))
                active_routes = [*pref_pair, *rest_closed]
            elif not preferred and closed:
                rem_sec = max(0.05, (deadline_mono - monotonic()) if deadline_mono is not None else 25.0)
                planned = plan_stage_attempts(
                    [r for r, _ in closed],
                    stage,
                    remaining_sec=rem_sec,
                    reserve_sec=0.0,
                )
                if planned:
                    pool_map = dict(closed)
                    front = [r for r, _ in planned if r in pool_map]
                    tail = [r for r, _ in closed if r not in front]
                    active_routes = [(r, pool_map[r]) for r in [*front, *tail]]
                else:
                    active_routes = sorted(closed, key=lambda item: route_ewma_ms(item[0]))
            else:
                active_routes = sorted(closed, key=lambda item: route_ewma_ms(item[0]))
        else:
            active_routes = non_open

    base_timeout = RESULT_NARRATION_TIMEOUT_SEC if best_effort else _default_timeout()
    stage_cap = STAGE_TIMEOUT_CAP.get(stage)

    def _run_one_route(route, pool, *, has_next_route: bool, r_calls: int, r_state: dict, r_budget: list[int] | None):
        route_timeout = base_timeout
        if not best_effort and use_circuit and stage_cap is not None:
            route_timeout = min(route_timeout, stage_cap)
        use_pool = len(pool) > 1 or (pool and (route == "cloudflare" or not config.get_setting(key_name_for_route(route))))
        if not use_pool:
            try:
                model = get_llm(route, timeout=RESULT_NARRATION_TIMEOUT_SEC) if best_effort else get_llm(route)
            except (ModelError, ValueError) as exc:
                return None, r_calls, str(exc), False
            output, r_calls, err = invoke_on_route(
                model, schema, system, body, r_calls, has_fallback=has_next_route,
                attempt_once=attempt_once, provider=route,
                deadline_mono=deadline_mono, telemetry=telemetry, attempt_state=r_state,
                attempts_budget=r_budget, model_name=_model_name(route), request_timeout=route_timeout,
                credential=pool[0] if pool else None,
            )
            if err and "HTTP 413" in err:
                record_payload_too_large(route, est_tokens)
            return output, r_calls, err, (err == MODEL_ROUTE_UNAVAILABLE)

        # Multi-key / multi-endpoint rotation: zero-sleep failover across healthy credentials.
        candidates = select_credentials(route, pool)[:min(len(pool), 2 if has_next_route else 5)]
        route_error = None
        for cred_index, cred in enumerate(candidates):
            if r_calls >= config.MAX_MODEL_CALLS:
                return None, r_calls, MODEL_LIMIT_ERROR, False
            if deadline_mono is not None and monotonic() >= deadline_mono:
                return None, r_calls, "The turn time budget was exceeded before contacting the model.", False
            if r_budget is not None and r_state["count"] >= r_budget[0]:
                break
            try:
                model = get_llm(
                    route,
                    timeout=RESULT_NARRATION_TIMEOUT_SEC if best_effort else None,
                    api_key=cred.api_key,
                    base_url=cred.base_url,
                )
            except (ModelError, ValueError) as exc:
                route_error = str(exc)
                continue
            has_more = (has_next_route or cred_index < len(candidates) - 1) and not attempt_once
            output, r_calls, err = invoke_on_route(
                model, schema, system, body, r_calls, has_fallback=has_more,
                attempt_once=attempt_once, provider=route, no_sleep=True,
                deadline_mono=deadline_mono, telemetry=telemetry, attempt_state=r_state,
                attempts_budget=r_budget, model_name=_model_name(route), request_timeout=route_timeout, credential=cred,
            )
            if err is None:
                return output, r_calls, None, False
            if err == MODEL_ROUTE_UNAVAILABLE:
                route_error = route_error or err
                if all_cooling_down(route, [cred]):
                    continue
                break
            if err in (MODEL_CANCELLED, MODEL_RESERVE):
                return None, r_calls, err, False
            if 'timed out' in err or 'did not respond' in err:
                mark_cooldown(route, cred, 5.0)
            elif 'not available at this endpoint' in err:
                mark_cooldown(route, cred, 600.0)
            elif 'HTTP 413' in err:
                record_payload_too_large(route, est_tokens)
            if attempt_once:
                return None, r_calls, err, False
            if r_calls >= config.MAX_MODEL_CALLS:
                return None, r_calls, MODEL_LIMIT_ERROR, False
            route_error = err
            if (
                ("timed out" in err and has_next_route and route != "cloudflare")
                or "HTTP 400" in err
                or "HTTP 413" in err
                or "not available at this endpoint" in err
                or (has_next_route and "invalid structured output" in err)
            ):
                break
        return None, r_calls, route_error, False

    # Staggered hedging on critical stages: launch route #2 ONLY if route #1 is still running past hedge_delay.
    _hedge_stages = {"intent", "plan", "sql", "generate_sql", "interpret", "dual_interpret"}
    _rem_hedge = (deadline_mono - monotonic()) if deadline_mono is not None else 25.0
    _can_hedge = (
        use_circuit
        and config.get_setting("QUARRY_HEDGE_ENABLED", "1") != "0"
        and stage in _hedge_stages
        and not attempt_once
        and not best_effort
        and not reader_retry
        and len(active_routes) >= 2
        and _rem_hedge >= 4.5
        and calls + 2 <= config.MAX_MODEL_CALLS
        and (attempts_budget is None or attempt_state["count"] + 2 <= attempts_budget[0])
    )
    start_idx = 0
    if _can_hedge:
        (r0, p0), (r1, p1) = active_routes[0], active_routes[1]
        hedge_delay = min(1.8, max(0.9, route_ewma_ms(r0) / 1000.0 * 1.1))
        if _rem_hedge - hedge_delay >= 2.0:
            ws0 = {"count": 0, "reader_retry": reader_retry, **({"cutoff": attempt_state["cutoff"]} if "cutoff" in attempt_state else {})}
            ws1 = {"count": 0, "reader_retry": reader_retry, **({"cutoff": attempt_state["cutoff"]} if "cutoff" in attempt_state else {})}
            wb0 = [attempts_budget[0] - attempt_state["count"]] if attempts_budget is not None else None
            wb1 = [max(1, (attempts_budget[0] - attempt_state["count"]) - 1)] if attempts_budget is not None else None
            ex = ThreadPoolExecutor(max_workers=2)
            fut0 = ex.submit(_run_one_route, r0, p0, has_next_route=True, r_calls=0, r_state=ws0, r_budget=wb0)
            fut1 = None
            try:
                res0 = fut0.result(timeout=hedge_delay)
                out0, u0, err0, skip0 = res0
                calls += u0
                attempt_state["count"] += ws0["count"]
                if ws0.get("timed_out"):
                    attempt_state["timed_out"] = True
                if err0 is None:
                    ex.shutdown(wait=False)
                    return out0, calls, None, (r0 if not is_slow_route(r0) else preferred or r0)
                if err0 in (MODEL_CANCELLED, MODEL_RESERVE):
                    ex.shutdown(wait=False)
                    return None, calls, err0, preferred
                if calls >= config.MAX_MODEL_CALLS:
                    ex.shutdown(wait=False)
                    return None, calls, MODEL_LIMIT_ERROR, preferred
                if err0:
                    if err0.startswith(MODEL_AUTH_ERROR):
                        key_name = key_name_for_route(r0)
                        err0 += (f" Check `{key_name}` and `LLM_PROVIDER` in `.env`, then restart the app. "
                                 "You can still use Show tables or browse the database in the explorer.")
                    errors.append((r0, err0))
                start_idx = 1
                ex.shutdown(wait=False)
            except FuturesTimeout:
                # Primary is slower than hedge_delay: race route #2 in parallel.
                fut1 = ex.submit(
                    _run_one_route, r1, p1,
                    has_next_route=(len(active_routes) > 2), r_calls=0, r_state=ws1, r_budget=wb1,
                )
                pending = {fut0: (r0, ws0), fut1: (r1, ws1)}
                winner = None
                while pending:
                    done, _ = futures_wait(pending.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        r_name, ws_i = pending.pop(fut)
                        try:
                            out_i, u_i, err_i, _ = fut.result()
                        except Exception as exc:
                            out_i, u_i, err_i = None, 0, str(exc)
                        calls += u_i
                        attempt_state["count"] += ws_i["count"]
                        if ws_i.get("timed_out"):
                            attempt_state["timed_out"] = True
                        if err_i is None and out_i is not None and winner is None:
                            winner = (out_i, r_name)
                            break
                        if err_i in (MODEL_CANCELLED, MODEL_RESERVE) and winner is None:
                            ex.shutdown(wait=False, cancel_futures=True)
                            return None, calls, err_i, preferred
                        if err_i:
                            if err_i.startswith(MODEL_AUTH_ERROR):
                                key_name = key_name_for_route(r_name)
                                err_i += (f" Check `{key_name}` and `LLM_PROVIDER` in `.env`, then restart the app. "
                                          "You can still use Show tables or browse the database in the explorer.")
                            errors.append((r_name, err_i))
                    if winner is not None:
                        break
                ex.shutdown(wait=False, cancel_futures=True)
                if winner is not None:
                    win_out, win_route = winner
                    return win_out, calls, None, (win_route if not is_slow_route(win_route) else preferred or win_route)
                if calls >= config.MAX_MODEL_CALLS:
                    return None, calls, MODEL_LIMIT_ERROR, preferred
                start_idx = 2

    for index in range(start_idx, len(active_routes)):
        route, pool = active_routes[index]
        if deadline_mono is not None and monotonic() >= deadline_mono:
            return None, calls, "The turn time budget was exceeded before contacting the model.", preferred
        if attempts_budget is not None and attempt_state["count"] >= attempts_budget[0]:
            break
        has_next_route = (index < len(active_routes) - 1) and not attempt_once
        output, calls, error, skipped = _run_one_route(
            route, pool, has_next_route=has_next_route,
            r_calls=calls, r_state=attempt_state, r_budget=attempts_budget,
        )
        if error is None:
            return output, calls, None, (route if not is_slow_route(route) else preferred or route)
        if skipped:
            errors.append((route, error))
            continue
        if attempt_once or error in (MODEL_CANCELLED, MODEL_RESERVE):
            return None, calls, error, preferred
        if calls >= config.MAX_MODEL_CALLS:
            return None, calls, MODEL_LIMIT_ERROR, preferred
        if error:
            if error.startswith(MODEL_AUTH_ERROR):
                key_name = key_name_for_route(route)
                error += (f" Check `{key_name}` and `LLM_PROVIDER` in `.env`, then restart the app. "
                          "You can still use Show tables or browse the database in the explorer.")
            errors.append((route, error))
        if attempts_budget is not None and attempt_state["count"] >= attempts_budget[0]:
            break
    if not errors:
        return None, calls, "No configured model route succeeded.", preferred
    if (attempt_state.get("timed_out") and errors
            and all(err in (MODEL_TIMEOUT, MODEL_ROUTE_UNAVAILABLE) for _, err in errors)):
        return None, calls, MODEL_ROUTES_TIMED_OUT, preferred
    if len(errors) == 1:
        return None, calls, errors[0][1], preferred
    details = " ".join(f"{route} — {error}" for route, error in errors)
    return None, calls, "No configured model route succeeded. " + details, preferred


def invoke_on_route(model, schema, system: str, body: str, calls: int, *, has_fallback: bool,
                    attempt_once: bool = False, provider: str | None = None, no_sleep: bool = False,
                    deadline_mono: float | None = None, telemetry: dict | None = None,
                    attempt_state: dict | None = None, attempts_budget: list[int] | None = None,
                    model_name: str | None = None, reasoning_effort: str | None = None,
                    latency_key: str | None = None, request_timeout: float | None = None, credential: Credential | None = None):
    if schema.__name__ == "Interpretation":
        # Keep the caller's shorter timeout, including injected clients.
        configured = getattr(model, "request_timeout", None)
        limit = configured if isinstance(configured, (int, float)) else _default_timeout()
        request_timeout = min(4.0, request_timeout or limit)
    cutoff = (attempt_state or {}).get("cutoff")
    if cutoff is not None:
        deadline_mono = cutoff

    def timeout_error():
        if cutoff is not None:
            attempt_state["timed_out"] = True
            if is_cancelled(telemetry):
                return MODEL_CANCELLED
            if calls >= config.MAX_MODEL_CALLS:
                return MODEL_LIMIT_ERROR
            if cutoff - monotonic() <= 2.0:
                return MODEL_RESERVE
        return MODEL_TIMEOUT if sent else "The model workers are busy. Try again in a moment."

    format_retry = False
    api_retries = 0
    try:
        runner = model.with_structured_output(schema, method=config.get_setting("LLM_STRUCTURED_METHOD", "json_mode"))
    except (ModelError, ValueError) as exc:
        return None, calls, str(exc)
    health_key = latency_key or provider
    use_circuit = health_key and config.get_setting("QUARRY_CIRCUIT_ROUTER", "1") != "0"
    while calls < config.MAX_MODEL_CALLS:
        if is_cancelled(telemetry):
            return None, calls, MODEL_CANCELLED
        if cutoff is not None and cutoff - monotonic() <= (2.0 if attempt_state.get("timed_out") else 0):
            return None, calls, MODEL_RESERVE
        if deadline_mono is not None and monotonic() >= deadline_mono:
            return None, calls, "The turn time budget was exceeded before contacting the model."
        if attempts_budget is not None and attempt_state is not None and attempt_state["count"] >= attempts_budget[0]:
            return None, calls, "Model attempt budget exhausted."
        if use_circuit and not route_available(health_key):
            return None, calls, MODEL_ROUTE_UNAVAILABLE
        sent = False
        admission = None
        health_failure = None
        credential_failure = False
        status_code = None

        def mark_started():
            nonlocal calls, sent, admission
            if credential and provider and all_cooling_down(provider, [credential]):
                raise RouteUnavailable  # Another request may have received Retry-After while this one was queued.
            if use_circuit:
                admission = admit_route(health_key)
                if admission is None:
                    raise RouteUnavailable
            sent = True
            calls += 1
            is_retry = attempt_state["count"] > 0 if attempt_state is not None else format_retry or api_retries > 0
            if attempt_state is not None:
                attempt_state["count"] += 1
            if telemetry is not None:
                add_counter(telemetry, "actual_model_requests")
                if is_retry or (attempt_state and attempt_state.get("reader_retry")):
                    add_counter(telemetry, "model_retries")
                if reasoning_effort:
                    add_counter(telemetry, "reasoning_model_requests")

        def invoke(_=None):
            try:
                return runner.invoke(messages, **kwargs)
            finally:
                if admission is not None:
                    finish_route_attempt(admission, transport=True)

        reminder = "\nReturn valid JSON only, with the exact requested fields." if format_retry else ""
        started = monotonic()
        outcome = "ok"
        backoff = 0.0
        try:
            kwargs = {}
            if isinstance(model, _REAL_CHAT_OPENAI):
                timeout = request_timeout if request_timeout is not None else model.request_timeout
                if deadline_mono is not None:
                    remaining = max(.001, deadline_mono - started)
                    timeout = min(timeout, remaining) if isinstance(timeout, (float, int)) else remaining
                if timeout is not None:
                    kwargs["timeout"] = timeout
            messages = [("system", system + reminder), ("human", body)]
            attempt_deadline = deadline_mono
            timeout = kwargs.get("timeout", request_timeout)
            if isinstance(timeout, (float, int)) and isfinite(timeout) and timeout > 0:
                attempt_deadline = min(started + timeout, deadline_mono or float("inf"))
            cancel_event = get_cancel_event(telemetry)
            if attempt_deadline is None and cancel_event is None:
                mark_started()
                response = invoke()
            else:
                # HTTP timeouts bound individual reads. A streaming response can keep them alive indefinitely.
                _slots = _slots_for_provider(provider)
                if _slots is not _PROVIDER_SLOTS and has_fallback:
                    if not _slots.acquire(timeout=0.15):
                        raise RouteUnavailable
                    _slots.release()
                response = bounded_io(invoke, _slots,
                                      "model request", cancel_event, attempt_deadline, on_start=mark_started)
            output = schema.model_validate(response)
            if health_key:
                elapsed_now = (monotonic() - started) * 1000
                record_latency(health_key, elapsed_now, threshold_ms=_slow_threshold_ms())
            return output, calls, None
        except RouteUnavailable:
            outcome = "route_unavailable"
            return None, calls, MODEL_ROUTE_UNAVAILABLE
        except (OutputParserException, ValidationError, TypeError) as exc:
            outcome = type(exc).__name__
            if attempt_once or (has_fallback and deadline_mono is not None and (deadline_mono - monotonic()) < 14.0 and schema.__name__ != "SqlResult"):
                health_failure = "parse_error"
                return None, calls, MODEL_INVALID_STRUCTURED_OUTPUT
            if format_retry:
                health_failure = "parse_error"
                if health_key:
                    defer_route(health_key, 45.0)
                return None, calls, "The model returned invalid structured output twice. Try rephrasing the request."
            format_retry = True
        except InterruptedError:
            outcome = "cancelled"
            return None, calls, MODEL_CANCELLED
        except TimeoutError:
            outcome = "wall_clock_timeout"
            health_failure = "timeout"
            if sent and health_key:
                elapsed_now = (monotonic() - started) * 1000
                record_latency(health_key, elapsed_now, threshold_ms=_slow_threshold_ms())
            if cutoff is None and deadline_mono is not None and monotonic() >= deadline_mono:
                return None, calls, "The turn time budget was exceeded while waiting for the model."
            return None, calls, timeout_error()
        except (APIConnectionError, APIStatusError) as exc:
            outcome = type(exc).__name__
            code = getattr(exc, "status_code", None)
            status_code = code
            invalid_key = getattr(exc, 'code', None) == 'API_KEY_INVALID'
            if credential and provider and (code in {401, 402, 403, 413, 429} or invalid_key):
                credential_failure = True
                mark_cooldown(provider, credential, _credential_backoff(exc, code))
            if isinstance(exc, APITimeoutError) or code in {408, 504}:
                health_failure = "timeout"
                if health_key:
                    elapsed_now = (monotonic() - started) * 1000
                    record_latency(health_key, elapsed_now, threshold_ms=_slow_threshold_ms())
                return None, calls, timeout_error()
            if code in {401, 403} or invalid_key:
                detail = f"HTTP {code}" if code else "invalid API key"
                return None, calls, f"{MODEL_AUTH_ERROR} ({detail})."
            if code == 402:
                return None, calls, "The model provider returned HTTP 402 (Payment Required). Check the API account's plan or billing."
            if code == 404:
                health_failure = "4xx"
                if health_key:
                    defer_route(health_key, 120.0)
                return None, calls, "The model isn't available at this endpoint. Check LLM_MODEL and LLM_BASE_URL."
            if code == 413:
                health_failure = "rate_limit"
                if health_key:
                    defer_route(health_key, 45.0)
                return None, calls, "The model gateway rejected the request (HTTP 413). Switching to another model route."
            if code is not None and code < 500 and code not in {408, 429}:
                health_failure = "4xx"
                if health_key:
                    defer_route(health_key, 120.0)
                return None, calls, f"The model gateway rejected the request (HTTP {code}). Check the model and structured-output settings."
            max_retries = 1 if has_fallback else 2
            if attempt_once or no_sleep or credential_failure or (has_fallback and code == 429):
                max_retries = 0
            if api_retries >= max_retries:
                if code == 429:
                    health_failure = None if credential_failure else "429"
                    return None, calls, "The model provider reported a rate or usage limit. Check the API key's quota or try again later."
                if code is not None and code >= 500:
                    health_failure = "5xx"
                return None, calls, "The model service did not respond. Try again in a moment."
            api_retries += 1
            backoff = 0.35 * api_retries
        except Exception as exc:
            outcome = type(exc).__name__
            _LOG.warning("Model invocation failed: %s", outcome)
            return None, calls, "The model could not process this request. Check the gateway settings or try again."
        finally:
            elapsed_ms = (monotonic() - started) * 1000.0
            if admission is not None:
                if outcome == "ok" or health_failure or (admission.opened_until and outcome != "cancelled"):
                    record_route_outcome(health_key, ok=outcome == "ok" or credential_failure, elapsed_ms=elapsed_ms,
                                         kind=health_failure or outcome, admission=admission)
                finish_route_attempt(admission)
            if telemetry is not None:
                timings = telemetry.setdefault("timings_ms", {})
                timings["provider_wait_ms"] = round(float(timings.get("provider_wait_ms", 0.0)) + elapsed_ms, 3)
                if sent:
                    telemetry.setdefault("model_attempts", []).append({
                        "stage": schema.__name__, "provider": provider or "injected", "model": model_name,
                        "reasoning_effort": reasoning_effort, "outcome": outcome, "elapsed_ms": round(elapsed_ms, 2),
                        **({'http_status': status_code} if status_code is not None else {}),
                    })
            if sent:
                _LOG.info("model_attempt stage=%s provider=%s model=%s effort=%s outcome=%s elapsed_ms=%.1f",
                          schema.__name__, provider or "injected", model_name, reasoning_effort, outcome, elapsed_ms)
        if backoff:
            if deadline_mono is not None and monotonic() + backoff >= deadline_mono:
                return None, calls, "The turn time budget was exceeded while retrying the model."
            if cancel_event is None:
                sleep(backoff)
            elif cancel_event.wait(backoff):
                return None, calls, MODEL_CANCELLED
    return None, calls, MODEL_LIMIT_ERROR
