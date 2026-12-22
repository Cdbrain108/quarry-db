"""Multi-provider API key pool, Samvaad API_KEYS.txt loader, and cooldown tracker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import monotonic

import config

_KEY_FILE_PROVIDERS = {
    "groq": "groq",
    "gemini": "gemini",
    "inceptionlabs": "inception",
    "inception": "inception",
    "openrouter": "openrouter",
    "cloud_flare": "cloudflare",
    "cloudflare": "cloudflare",
    "mistral": "mistral",
    "nvidia": "nvidia",
}

_LOCK = Lock()
_CURSORS: dict[str, int] = {}
_COOLDOWNS: dict[tuple[str, str], float] = {}
_SLOW_UNTIL: dict[str, float] = {}
_LATENCY_EMA_MS: dict[str, float] = {}
_ROUTE_TOO_LARGE: dict[str, tuple[int, float]] = {}
_FILE_CACHE: tuple[str, int, dict[str, list[str]]] | None = None


@dataclass(frozen=True)
class Credential:
    api_key: str
    base_url: str | None = None

    @property
    def token_id(self) -> str:
        return self.base_url or self.api_key


def _normalize_cloudflare_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
    if not cleaned.endswith("/v1"):
        cleaned += "/v1"
    return cleaned


def parse_api_keys_file(path: str | Path) -> dict[str, list[str]]:
    """Parse Samvaad-style `Provider = key_or_url` files into provider -> values."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    try:
        mtime_ns = file_path.stat().st_mtime_ns
    except OSError:
        return {}

    global _FILE_CACHE
    with _LOCK:
        if _FILE_CACHE and _FILE_CACHE[0] == str(file_path) and _FILE_CACHE[1] == mtime_ns:
            return _FILE_CACHE[2]

    parsed: dict[str, list[str]] = {}
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        provider_raw, value_raw = (part.strip() for part in line.split("=", 1))
        provider = _KEY_FILE_PROVIDERS.get(provider_raw.lower())
        if not provider or not value_raw:
            continue
        if provider == "cloudflare":
            value_raw = _normalize_cloudflare_url(value_raw)
        bucket = parsed.setdefault(provider, [])
        if value_raw not in bucket:
            bucket.append(value_raw)

    with _LOCK:
        _FILE_CACHE = (str(file_path), mtime_ns, parsed)
    return parsed


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def pool_for_route(route: str, single_key_name: str) -> list[Credential]:
    """Return all configured credentials for a route (env single key, *_API_KEYS, and API_KEYS_FILE)."""
    provider = "mistral" if route == "mistral-alternate" else route
    items: list[Credential] = []
    seen: set[str] = set()

    def add(api_key: str, base_url: str | None = None) -> None:
        ident = base_url or api_key
        if ident and ident not in seen:
            seen.add(ident)
            items.append(Credential(api_key=api_key, base_url=base_url))

    if provider == "cloudflare":
        for url in _split_csv(config.get_setting("CLOUDFLARE_URLS")):
            add("cf-free", _normalize_cloudflare_url(url))
        single_url = config.get_setting("CLOUDFLARE_URL")
        if single_url:
            add("cf-free", _normalize_cloudflare_url(single_url))
    else:
        single = config.get_setting(single_key_name)
        if single:
            add(single)
        if route != "mistral-alternate":
            for key in _split_csv(config.get_setting(f"{provider.upper()}_API_KEYS")):
                add(key)

    keys_file = config.get_setting("API_KEYS_FILE")
    if keys_file and route != "mistral-alternate":
        file_entries = parse_api_keys_file(keys_file).get(provider, [])
        for entry in file_entries:
            if provider == "cloudflare":
                add("cf-free", entry)
            else:
                add(entry)
    return items


def mark_cooldown(route: str, cred: Credential, seconds: float) -> None:
    if seconds <= 0:
        return
    with _LOCK:
        key = (route, cred.token_id)
        _COOLDOWNS[key] = max(_COOLDOWNS.get(key, 0.0), monotonic() + seconds)


def clear_cooldowns() -> None:
    with _LOCK:
        _COOLDOWNS.clear()
        _CURSORS.clear()
        _SLOW_UNTIL.clear()
        _LATENCY_EMA_MS.clear()
        _ROUTE_TOO_LARGE.clear()
        _CIRCUITS.clear()


def record_latency(route: str, elapsed_ms: float, *, threshold_ms: float = 4500.0, cooldown_sec: float = 20.0) -> None:
    with _LOCK:
        prev = _LATENCY_EMA_MS.get(route)
        ema = elapsed_ms if prev is None else (0.5 * elapsed_ms + 0.5 * prev)
        _LATENCY_EMA_MS[route] = ema
        if elapsed_ms > threshold_ms or ema > threshold_ms:
            _SLOW_UNTIL[route] = monotonic() + cooldown_sec
        else:
            _SLOW_UNTIL.pop(route, None)


def is_slow_route(route: str) -> bool:
    with _LOCK:
        return _SLOW_UNTIL.get(route, 0.0) > monotonic()


def defer_route(route: str, seconds: float) -> None:
    with _LOCK:
        _SLOW_UNTIL[route] = max(_SLOW_UNTIL.get(route, 0.0), monotonic() + seconds)


def order_routes(routes: list[str]) -> list[str]:
    """Keep fast healthy routes ahead of slow or open-circuit routes."""
    now = monotonic()
    with _LOCK:
        fast: list[str] = []
        slow: list[str] = []
        open_routes: list[str] = []
        for r in routes:
            circuit = _CIRCUITS.get(r)
            is_open = circuit is not None and not circuit.probing and circuit.state(now) == "open"
            if is_open:
                open_routes.append(r)
            elif _SLOW_UNTIL.get(r, 0.0) > now:
                slow.append(r)
            else:
                fast.append(r)
        slow.sort(key=lambda r: _LATENCY_EMA_MS.get(r, 0.0))
        open_routes.sort(key=lambda r: _CIRCUITS[r].opened_until)
    return fast + slow + open_routes


def select_credentials(route: str, credentials: list[Credential]) -> list[Credential]:
    """Return only eligible credentials, in round-robin order."""
    if not credentials:
        return []
    now = monotonic()
    with _LOCK:
        cursor = _CURSORS.get(route, 0) % len(credentials)
        _CURSORS[route] = (cursor + 1) % len(credentials)
        rotated = credentials[cursor:] + credentials[:cursor]
        return [c for c in rotated if _COOLDOWNS.get((route, c.token_id), 0.0) <= now]


def all_cooling_down(route: str, credentials: list[Credential]) -> bool:
    if not credentials:
        return False
    now = monotonic()
    with _LOCK:
        return all(_COOLDOWNS.get((route, c.token_id), 0.0) > now for c in credentials)


# --- V2.6.1 Stage-aware health circuit breaker (closed / open / half_open) ---
STAGE_TIMEOUT_CAP: dict[str, float] = {
    "intent": 5.0,
    "clarify_classify": 4.5,
    "interpret": 6.0,
    "dual_interpret": 6.0,
    "plan": 7.0,
    "sql": 7.0,
    "generate_sql": 7.0,
    "duckdb_repair": 4.5,
    "review": 4.5,
    "review_result": 4.5,
    "narrate": 4.0,
    "respond": 4.0,
}

STAGE_SHARE: dict[str, float] = {
    "intent": 0.12,
    "clarify_classify": 0.10,
    "interpret": 0.24,
    "dual_interpret": 0.24,
    "plan": 0.16,
    "sql": 0.26,
    "generate_sql": 0.26,
    "duckdb_repair": 0.14,
    "review": 0.12,
    "review_result": 0.12,
    "narrate": 0.10,
    "respond": 0.10,
}


@dataclass
class RouteCircuit:
    ewma_ms: float = 1500.0
    consecutive_failures: int = 0
    opened_until: float = 0.0
    probing: bool = False

    def state(self, now: float | None = None) -> str:
        ts = monotonic() if now is None else now
        if self.opened_until <= 0.0:
            return "closed"
        if ts < self.opened_until:
            return "open"
        return "half_open"


_CIRCUITS: dict[str, RouteCircuit] = {}


@dataclass
class RouteAdmission:
    circuit: RouteCircuit
    opened_until: float
    transport_finished: bool = False
    outcome_recorded: bool = False


def route_available(route_key: str) -> bool:
    with _LOCK:
        circuit = _CIRCUITS.get(route_key)
        return circuit is None or (not circuit.probing and circuit.state() != "open")


def admit_route(route_key: str) -> RouteAdmission | None:
    """Claim the sole half-open probe at the point where a request will be sent."""
    with _LOCK:
        circuit = _CIRCUITS.setdefault(route_key, RouteCircuit())
        state = circuit.state()
        if circuit.probing or state == "open":
            return None
        circuit.probing = state == "half_open"
        return RouteAdmission(circuit, circuit.opened_until)


def finish_route_attempt(admission: RouteAdmission, *, transport: bool = False) -> None:
    if not admission.opened_until:
        return
    with _LOCK:
        if transport:
            admission.transport_finished = True
        else:
            admission.outcome_recorded = True
        # A wall-clock timeout can precede the end of the underlying HTTP request.
        if admission.transport_finished and admission.outcome_recorded:
            admission.circuit.probing = False


def record_route_outcome(
    route_key: str,
    *,
    ok: bool,
    elapsed_ms: float = 0.0,
    kind: str = "",
    now: float | None = None,
    admission: RouteAdmission | None = None,
) -> RouteCircuit:
    """Update EWMA latency and closed/open/half_open circuit state for a (route or route:model) key."""
    ts = monotonic() if now is None else now
    with _LOCK:
        circuit = _CIRCUITS.setdefault(route_key, RouteCircuit())
        if admission is not None and (admission.circuit is not circuit or admission.opened_until != circuit.opened_until):
            return circuit  # An earlier, concurrent request cannot override a route that has since opened.
        if ok:
            if elapsed_ms > 0:
                circuit.ewma_ms = 0.7 * circuit.ewma_ms + 0.3 * elapsed_ms
            circuit.consecutive_failures = 0
            circuit.opened_until = 0.0
            return circuit
        circuit.consecutive_failures += 1
        trip_threshold = {"timeout": 1, "rate_limit": 2, "429": 2, "auth": 1, "5xx": 2, "parse_error": 2, "4xx": 2}.get(kind, 2)
        if circuit.opened_until or circuit.consecutive_failures >= trip_threshold:
            if kind == "timeout":
                backoff = 10.0 * (2 ** min(1, circuit.consecutive_failures - 1))
            else:
                backoff = 15.0 * (2 ** min(2, circuit.consecutive_failures - 1))
            circuit.opened_until = ts + backoff
            _SLOW_UNTIL[route_key] = max(_SLOW_UNTIL.get(route_key, 0.0), circuit.opened_until)
        return circuit


def route_opened_until(route_key: str) -> float:
    with _LOCK:
        circuit = _CIRCUITS.get(route_key)
        return circuit.opened_until if circuit is not None else 0.0


def route_ewma_ms(route_key: str) -> float:
    with _LOCK:
        circuit = _CIRCUITS.get(route_key)
        return circuit.ewma_ms if circuit is not None else 1500.0


def record_payload_too_large(
    route_key: str,
    est_tokens: int,
    *,
    ttl_sec: float = 120.0,
    now: float | None = None,
) -> None:
    """Remember that `route_key` rejected a prompt of `est_tokens` with HTTP 413."""
    ts = monotonic() if now is None else now
    toks = max(1, int(est_tokens))
    with _LOCK:
        prev = _ROUTE_TOO_LARGE.get(route_key)
        if prev is not None and prev[1] > ts:
            toks = min(toks, prev[0])
        _ROUTE_TOO_LARGE[route_key] = (toks, ts + ttl_sec)


def route_fits_payload(route_key: str, est_tokens: int, *, now: float | None = None) -> bool:
    """Return False when `route_key` recently rejected an equal-or-smaller prompt with HTTP 413."""
    ts = monotonic() if now is None else now
    with _LOCK:
        rec = _ROUTE_TOO_LARGE.get(route_key)
        if rec is None:
            return True
        if rec[1] <= ts:
            _ROUTE_TOO_LARGE.pop(route_key, None)
            return True
        return int(est_tokens) < rec[0]


def route_circuit_state(route_key: str, *, now: float | None = None) -> str:
    with _LOCK:
        circuit = _CIRCUITS.get(route_key)
        return "closed" if circuit is None else circuit.state(now)


def plan_stage_attempts(
    routes: list[str],
    stage: str,
    *,
    remaining_sec: float,
    reserve_sec: float = 3.0,
    now: float | None = None,
) -> list[tuple[str, float]]:
    """Return [(route, timeout_sec)] whose timeouts sum <= stage budget, skipping open circuits."""
    ts = monotonic() if now is None else now
    usable = max(0.0, remaining_sec - reserve_sec)
    share = STAGE_SHARE.get(stage, 0.20)
    cap = STAGE_TIMEOUT_CAP.get(stage, 6.0)
    stage_budget = min(usable, max(1.5, share * remaining_sec * 2.2))

    live: list[tuple[float, str]] = []
    half_open: list[str] = []
    with _LOCK:
        for r in routes:
            c = _CIRCUITS.setdefault(r, RouteCircuit())
            st = c.state(ts)
            if st == "closed":
                live.append((c.ewma_ms, r))
            elif st == "half_open" and not c.probing:
                half_open.append(r)

    live.sort(key=lambda item: item[0])
    ordered = [r for _, r in live] + half_open[:1]
    plan: list[tuple[str, float]] = []
    spent = 0.0
    for r in ordered:
        with _LOCK:
            ewma_ms = _CIRCUITS[r].ewma_ms
        timeout = min(cap, max(1.5, 3.0 * ewma_ms / 1000.0))
        timeout = min(timeout, stage_budget - spent)
        if timeout < 1.2:
            break
        plan.append((r, round(timeout, 2)))
        spent += timeout
    return plan
