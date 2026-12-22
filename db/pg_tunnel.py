"""Per-session in-memory PostgreSQL / Supabase tunnel registry with SSRF and TLS guards.

User-supplied connection strings are NEVER persisted to SQLite, session views,
checkpoints, decision traces, or logs. Each tunnel entry lives strictly in
process memory keyed by ``(owner_id, session_id)`` and defaults to read-only.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import ipaddress
import re
import socket
import threading
from time import time
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

import config


TLS_REQUIRED_MODES = {"require", "verify-ca", "verify-full"}
MAX_TUNNELS = 256
_LABEL_SAFE_RE = re.compile(r"[^\w.\-/: ]+")
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}


class TunnelError(ValueError):
    """Safe, user-facing error raised for invalid or unreachable tunnel connections."""


@dataclass(frozen=True)
class TunnelEntry:
    url: str = field(repr=False)
    schema: str = "public"
    label: str = ""
    target: str = "pg:public"
    masked_url: str = ""
    mode: str = "read"
    owner_id: str | None = None
    session_id: str = ""
    database: str = ""
    user: str = ""
    server_version: str = ""
    ssl: bool = False
    table_count: int = 0
    warning: str | None = None
    connected_at: float = field(default_factory=time)

    def public_meta(self) -> dict:
        """Return safe display metadata without raw connection URL or credentials."""
        return {
            "connected": True,
            "label": self.label,
            "target": self.target,
            "schema": self.schema,
            "database": self.database,
            "user": self.user,
            "masked_url": self.masked_url,
            "server_version": self.server_version,
            "ssl": self.ssl,
            "table_count": self.table_count,
            "mode": "read",
            "warning": self.warning,
            "connected_at": self.connected_at,
        }


_LOCK = threading.Lock()
_TUNNELS: OrderedDict[tuple[str, str], TunnelEntry] = OrderedDict()
_ACTIVE_TUNNEL: ContextVar[TunnelEntry | None] = ContextVar("quarry_active_pg_tunnel", default=None)


def active_tunnel() -> TunnelEntry | None:
    return _ACTIVE_TUNNEL.get()


@contextmanager
def use_tunnel(entry: TunnelEntry | None) -> Iterator[None]:
    """Bind a user-supplied tunnel strictly within the current thread/task context."""
    token = _ACTIVE_TUNNEL.set(entry)
    try:
        yield
    finally:
        _ACTIVE_TUNNEL.reset(token)


def allow_local_tunnels() -> bool:
    return config.get_setting("QUARRY_DEPLOYMENT", "local").strip().lower() == "local"


def _registry_key(owner_id: str | None, session_id: str) -> tuple[str, str]:
    return (owner_id or "", session_id or "")


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or ip_obj.is_reserved
    )


def _check_ssrf_host(host: str, port: int) -> None:
    low = host.strip().lower().rstrip(".")
    if not low or low in _BLOCKED_HOSTNAMES or low.endswith(".localhost"):
        raise TunnelError("Loopback and localhost database hosts are blocked in this deployment.")
    try:
        literal = ipaddress.ip_address(low)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_forbidden_ip(literal):
            raise TunnelError("Private, loopback, or link-local database IP addresses are blocked in this deployment.")
        return
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise TunnelError("Could not resolve the PostgreSQL host name.") from exc
    if not infos:
        raise TunnelError("Could not resolve the PostgreSQL host name.")
    for info in infos:
        addr = info[4][0]
        try:
            resolved = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if _is_forbidden_ip(resolved):
            raise TunnelError("Database host resolves to a private, loopback, or link-local IP address.")


def sanitize_label(label: str | None, host: str | None, schema: str) -> str:
    raw = _LABEL_SAFE_RE.sub("", (label or "").strip())
    raw = " ".join(raw.split())[:48]
    if raw:
        return raw
    short_host = (host or "postgres").strip()
    if len(short_host) > 32:
        short_host = short_host[:29] + "..."
    return f"{short_host}/{schema}"


def validate_tunnel_url(url: str, *, allow_local: bool | None = None) -> tuple[str, str]:
    """Validate scheme, credentials, TLS requirement, and SSRF policy; return (clean_url, masked_url)."""
    from db import supabase

    clean = (url or "").strip()
    if not clean:
        raise TunnelError("Paste a PostgreSQL or Supabase connection URI.")
    if any(ch in clean for ch in ("\r", "\n", "\x00")):
        raise TunnelError("Connection URI contains invalid control characters.")
    if len(clean) > 2048:
        raise TunnelError("Connection URI is too long.")
    try:
        parts = urlsplit(clean)
        port = parts.port or 5432
    except ValueError as exc:
        raise TunnelError("Connection URI is not a valid PostgreSQL URL.") from exc
    if parts.scheme not in {"postgres", "postgresql"} or not parts.hostname:
        raise TunnelError("Connection URI must start with postgresql:// or postgres:// and include a host.")
    if not parts.username:
        raise TunnelError("Connection URI must include a database username.")

    local_ok = allow_local_tunnels() if allow_local is None else bool(allow_local)
    if not local_ok:
        sslmodes = [m.strip().lower() for m in parse_qs(parts.query).get("sslmode", []) if m.strip()]
        if not sslmodes or sslmodes[-1] not in TLS_REQUIRED_MODES:
            raise TunnelError(
                "Encrypted TLS is required. Add ?sslmode=require to your PostgreSQL connection URI."
            )
        _check_ssrf_host(parts.hostname, port)

    return clean, supabase.mask_password(clean)


def validate_tunnel_schema(schema: str | None) -> str:
    from db import supabase

    try:
        return supabase.get_schema((schema or "public").strip() or "public")
    except supabase.SupabaseConnectionError as exc:
        raise TunnelError(str(exc)) from None


def build_target_name(schema: str) -> str:
    return f"pg:{schema}"


def test_tunnel_connection(
    url: str,
    schema: str = "public",
    *,
    label: str | None = None,
    allow_local: bool | None = None,
) -> dict:
    """Validate and probe a user-supplied PostgreSQL URI read-only without storing it."""
    from db import supabase

    clean_url, masked = validate_tunnel_url(url, allow_local=allow_local)
    clean_schema = validate_tunnel_schema(schema)
    parts = urlsplit(clean_url)
    clean_label = sanitize_label(label, parts.hostname, clean_schema)
    target = build_target_name(clean_schema)

    probe = TunnelEntry(
        url=clean_url,
        schema=clean_schema,
        label=clean_label,
        target=target,
        masked_url=masked,
        mode="read",
    )
    with use_tunnel(probe):
        report = supabase.check_connection(mode="read", schema=clean_schema)
    if not report.ok:
        raise TunnelError(report.error or "Could not connect to PostgreSQL.")
    return {
        "ok": True,
        "label": clean_label,
        "target": target,
        "schema": clean_schema,
        "database": report.database,
        "user": report.user,
        "masked_url": masked,
        "server_version": report.server_version,
        "ssl": report.ssl,
        "table_count": report.table_count,
        "read_access": report.read_access,
        "warning": report.warning,
        "mode": "read",
    }


def connect_tunnel(
    owner_id: str | None,
    session_id: str,
    url: str,
    schema: str = "public",
    *,
    label: str | None = None,
    allow_local: bool | None = None,
) -> TunnelEntry:
    """Validate, verify live read access, and store an ephemeral in-memory tunnel entry."""
    clean_url, _masked = validate_tunnel_url(url, allow_local=allow_local)
    checked = test_tunnel_connection(clean_url, schema, label=label, allow_local=allow_local)
    entry = TunnelEntry(
        url=clean_url,
        schema=checked["schema"],
        label=checked["label"],
        target=checked["target"],
        masked_url=checked["masked_url"],
        mode="read",
        owner_id=owner_id,
        session_id=session_id,
        database=checked["database"],
        user=checked["user"],
        server_version=checked["server_version"],
        ssl=bool(checked["ssl"]),
        table_count=int(checked["table_count"] or 0),
        warning=checked["warning"],
        connected_at=time(),
    )
    key = _registry_key(owner_id, session_id)
    with _LOCK:
        _TUNNELS[key] = entry
        _TUNNELS.move_to_end(key)
        while len(_TUNNELS) > MAX_TUNNELS:
            _TUNNELS.popitem(last=False)
    return entry


def get_tunnel(owner_id: str | None, session_id: str) -> TunnelEntry | None:
    if not session_id:
        return None
    key = _registry_key(owner_id, session_id)
    with _LOCK:
        entry = _TUNNELS.get(key)
        if entry is not None:
            _TUNNELS.move_to_end(key)
        return entry


def clear_tunnel(owner_id: str | None, session_id: str) -> bool:
    if not session_id:
        return False
    key = _registry_key(owner_id, session_id)
    with _LOCK:
        return _TUNNELS.pop(key, None) is not None


def clear_owner_tunnels(owner_id: str | None) -> int:
    if not owner_id:
        return 0
    prefix = owner_id
    with _LOCK:
        keys = [k for k in _TUNNELS if k[0] == prefix]
        for k in keys:
            _TUNNELS.pop(k, None)
        return len(keys)
