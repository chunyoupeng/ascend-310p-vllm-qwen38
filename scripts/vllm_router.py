#!/usr/bin/env python3
import asyncio
import collections
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import aiohttp
from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("vllm-router")

LISTEN_HOST = os.environ.get("ROUTER_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("ROUTER_PORT", "8080"))
MAX_ACTIVE_PER_NODE = int(os.environ.get("ROUTER_MAX_ACTIVE_PER_NODE", "12"))
SESSION_TTL_SECONDS = int(os.environ.get("ROUTER_SESSION_TTL", "7200"))
MAX_SESSIONS = int(os.environ.get("ROUTER_MAX_SESSIONS", "20000"))
HEALTH_CHECK_INTERVAL = float(os.environ.get("ROUTER_HEALTH_INTERVAL", "3.0"))
SHARED_PREFIX_MIN_BYTES = int(os.environ.get("ROUTER_SHARED_PREFIX_MIN_BYTES", "0"))
LONG_REQUEST_BYTES = int(os.environ.get("ROUTER_LONG_REQUEST_BYTES", "0"))
POLL_BACKEND_METRICS = os.environ.get("ROUTER_POLL_METRICS", "1") != "0"

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}

SESSION_HEADERS = (
    "x-session-id",
    "x-conversation-id",
    "session-id",
    "conversation-id",
    "x-cache-key",
)

ALLOWED_PROXY_PATHS = {
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/messages",
    "/v1/pooling",
    "/v1/classify",
    "/v1/score",
    "/v1/rerank",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v2/rerank",
    "/tokenize",
    "/detokenize",
    "/metrics",
    "/version",
    "/ping",
    "/load",
    "/pooling",
    "/classify",
    "/score",
    "/rerank",
}

ALLOWED_PROXY_PREFIXES = (
    "/v1/models/",
    "/v1/responses/",
    "/v1/chat/completions/",
)

_WAITING_METRIC_RE = re.compile(
    r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?)",
    re.MULTILINE,
)
_MODEL_FIELD_RE = re.compile(rb'"model"\s*:\s*"([^"\\]{1,200})"')


def _model_aliases(model_id: str) -> Set[str]:
    clean = model_id.strip()
    if not clean:
        return set()
    aliases = {clean}
    if "/" in clean:
        aliases.add(clean.rsplit("/", 1)[-1])
    return aliases


@dataclass
class Backend:
    name: str
    url: str
    load_bias: int = 0
    max_active: Optional[int] = None
    dynamic_bias: bool = False
    healthy: bool = True
    active_requests: int = 0
    active_long: int = 0
    waiting_requests: int = 0
    total_requests: int = 0
    failed_requests: int = 0
    last_error: str = ""
    last_check_ts: float = field(default_factory=time.time)
    models: Set[str] = field(default_factory=set)
    model_entries: List[dict] = field(default_factory=list)

    def serves_model(self, model_name: Optional[str]) -> bool:
        if not model_name or not self.models:
            return False
        wanted = _model_aliases(model_name)
        for m in self.models:
            if wanted & _model_aliases(m):
                return True
        return False

    @property
    def effective_max_active(self) -> int:
        if self.max_active is not None:
            return min(self.max_active, MAX_ACTIVE_PER_NODE)
        return MAX_ACTIVE_PER_NODE

    @property
    def effective_load_bias(self) -> int:
        if (
            self.dynamic_bias
            and self.active_requests == 0
            and self.active_long == 0
            and self.waiting_requests == 0
        ):
            return 0
        return self.load_bias

    @property
    def is_full(self) -> bool:
        return self.active_requests >= self.effective_max_active

    @property
    def load(self) -> int:
        # A long prompt or backend queue reserves this backend.
        cap_penalty = MAX_ACTIVE_PER_NODE if self.is_full else 0
        return (
            self.active_requests
            + self.effective_load_bias
            + self.active_long * (MAX_ACTIVE_PER_NODE - 1)
            + self.waiting_requests * MAX_ACTIVE_PER_NODE
            + cap_penalty
        )


LJSAN1_LOAD_BIAS = int(os.environ.get("ROUTER_LJSAN1_LOAD_BIAS", "1"))
LJSAN1_MAX_ACTIVE = int(os.environ.get("ROUTER_LJSAN1_MAX_ACTIVE", "4"))
LJSAN1_URL = os.environ.get("ROUTER_LJSAN1_URL", "http://192.168.1.13:8000").rstrip("/")
LJSAN2_URL = os.environ.get("ROUTER_LJSAN2_URL", "http://192.168.1.14:8004").rstrip("/")
LJSAN3_URL = os.environ.get("ROUTER_LJSAN3_URL", "http://192.168.1.15:8000").rstrip("/")
LJSAN4_URL = os.environ.get("ROUTER_LJSAN4_URL", "http://192.168.1.16:8000").rstrip("/")

ALL_BACKENDS: List[Backend] = [
    Backend("ljsan2", LJSAN2_URL, load_bias=0),
    Backend("ljsan3", LJSAN3_URL, load_bias=0),
    Backend("ljsan4", LJSAN4_URL, load_bias=0),
    Backend(
        "ljsan1",
        LJSAN1_URL,
        load_bias=LJSAN1_LOAD_BIAS,
        max_active=LJSAN1_MAX_ACTIVE,
        dynamic_bias=True,
    ),
]


def build_backends(spec: Optional[str] = None, catalog: Optional[List[Backend]] = None) -> List[Backend]:
    base_list = catalog if catalog is not None else ALL_BACKENDS
    by_name = {b.name: b for b in base_list}
    raw = os.environ.get("ROUTER_BACKENDS", "ljsan1,ljsan2,ljsan3,ljsan4") if spec is None else spec
    enabled_overrides: Dict[str, Optional[str]] = {}
    custom: List[Backend] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        if "=" in token:
            name, url = token.split("=", 1)
            name, url = name.strip(), url.strip().rstrip("/")
            if not name or not url:
                continue
            enabled_overrides[name] = url
            if name not in by_name:
                custom.append(Backend(name, url))
        else:
            enabled_overrides[token] = None

    selected: List[Backend] = []
    for b in base_list:
        if b.name in enabled_overrides:
            override_url = enabled_overrides[b.name]
            if override_url:
                b.url = override_url
            selected.append(b)
    selected.extend(custom)
    return selected or list(base_list)


BACKENDS: List[Backend] = build_backends()
BACKEND_BY_NAME: Dict[str, Backend] = {b.name: b for b in BACKENDS}


class SessionStore:
    def __init__(self, max_size: int = MAX_SESSIONS, ttl: int = SESSION_TTL_SECONDS):
        self.max_size = max_size
        self.ttl = ttl
        self._store: "collections.OrderedDict[str, Tuple[str, float]]" = collections.OrderedDict()

    def peek(self, key: str) -> Optional[str]:
        now = time.time()
        item = self._store.get(key)
        if item is None:
            return None
        backend_name, ts = item
        if now - ts > self.ttl:
            del self._store[key]
            return None
        return backend_name

    def get(self, key: str) -> Optional[str]:
        now = time.time()
        item = self._store.get(key)
        if item is None:
            return None
        backend_name, ts = item
        if now - ts > self.ttl:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        self._store[key] = (backend_name, now)
        return backend_name

    def put(self, key: str, backend_name: str) -> None:
        now = time.time()
        self._store[key] = (backend_name, now)
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


class PrefixStore:
    """Track the set of backends that have warmed each shared system/tools prefix."""

    def __init__(self, max_size: int = MAX_SESSIONS, ttl: int = SESSION_TTL_SECONDS):
        self.max_size = max_size
        self.ttl = ttl
        self._store: "collections.OrderedDict[str, Dict[str, float]]" = collections.OrderedDict()
        self._rr: Dict[str, int] = {}

    def get(self, key: str) -> Set[str]:
        now = time.time()
        backends = self._store.get(key)
        if not backends:
            return set()
        expired = [name for name, ts in backends.items() if now - ts > self.ttl]
        for name in expired:
            del backends[name]
        if not backends:
            del self._store[key]
            self._rr.pop(key, None)
            return set()
        self._store.move_to_end(key)
        return set(backends.keys())

    def next_rr(self, key: str) -> int:
        idx = self._rr.get(key, 0)
        self._rr[key] = idx + 1
        return idx

    def put(self, key: str, backend_name: str) -> None:
        now = time.time()
        backends = self._store.get(key)
        if backends is None:
            backends = {}
            self._store[key] = backends
        backends[backend_name] = now
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            old_key, _ = self._store.popitem(last=False)
            self._rr.pop(old_key, None)

    def __len__(self) -> int:
        return len(self._store)


SESSION_STORE = SessionStore()
PREFIX_STORE = PrefixStore()
RR_COUNTER = 0


def _normalize_content(content) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(content)


def extract_routing_keys(headers: web.BaseRequest.headers, body_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
    header_key = None
    for h in SESSION_HEADERS:
        val = headers.get(h, "").strip()
        if val:
            header_key = f"hdr:{hashlib.sha256(val.encode('utf-8', 'ignore')).hexdigest()[:20]}"
            break

    if header_key and SESSION_STORE.peek(header_key) is not None:
        return header_key, None

    check_prefix = 0 < SHARED_PREFIX_MIN_BYTES <= len(body_bytes)
    if not body_bytes or (header_key and not check_prefix):
        return header_key, None
    try:
        data = json.loads(body_bytes)
    except (ValueError, RecursionError):
        return header_key, None
    if not isinstance(data, dict):
        return header_key, None

    session = header_key or _session_key(data)
    if not session or not check_prefix:
        return session, None
    # Never use a customer's first question as the shared handbook/tool prefix.
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return session, None
    system = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "developer"):
            break
        if not isinstance(msg.get("content"), str):
            return session, None
        system.append((msg["role"], msg["content"]))
    tools = data.get("tools")
    if not system and not tools:
        return session, None
    prefix = json.dumps([system, tools], ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace")
    if len(prefix) < SHARED_PREFIX_MIN_BYTES:
        return session, None
    scope = json.dumps([data.get("model"), data.get("cache_salt"), data.get("chat_template_kwargs")])
    digest = hashlib.sha256(scope.encode())
    digest.update(prefix)
    return session, digest.hexdigest()


def _session_key(data: dict) -> Optional[str]:
    for field_name in ("session_id", "conversation_id", "prompt_cache_key", "user"):
        val = data.get(field_name)
        if isinstance(val, str) and val.strip():
            return f"fld:{ hashlib.sha256(val.strip().encode('utf-8', 'ignore')).hexdigest()[:20] }"

    for nested in ("metadata", "extra_body"):
        sub = data.get(nested)
        if isinstance(sub, dict):
            for field_name in ("session_id", "conversation_id", "prompt_cache_key"):
                val = sub.get(field_name)
                if isinstance(val, str) and val.strip():
                    return f"meta:{ hashlib.sha256(val.strip().encode('utf-8', 'ignore')).hexdigest()[:20] }"

    messages = data.get("messages")
    if isinstance(messages, list) and messages:
        # Hash messages up to and including the first user message so all turns
        # of the same multi-turn conversation share the exact same key, while
        # different conversations sharing the same system prompt get distinct keys.
        prefix_parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", ""))
            content = _normalize_content(msg.get("content", ""))
            prefix_parts.append(f"{role}:{content}")
            if role == "user":
                break
        if prefix_parts:
            joined = "\n||\n".join(prefix_parts)
            return f"pfx:{ hashlib.sha256(joined.encode('utf-8', 'ignore')).hexdigest()[:20] }"

    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        head = prompt[:512]
        return f"pmt:{ hashlib.sha256(head.encode('utf-8', 'ignore')).hexdigest()[:20] }"

    return None


def hrw_score(key: str, backend_name: str) -> int:
    digest = hashlib.sha256(f"{key}@{backend_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _resolve_warmed_set(prefix_key: Optional[str]) -> Set[str]:
    if not prefix_key:
        return set()
    raw = PREFIX_STORE.get(prefix_key)
    if not raw:
        return set()
    if isinstance(raw, str):
        return {raw}
    return set(raw)


def extract_request_model(body_bytes: bytes) -> Optional[str]:
    if not body_bytes:
        return None
    # Fast path for small JSON bodies or top-level model field near start/end.
    if len(body_bytes) <= 65536:
        try:
            data = json.loads(body_bytes)
            if isinstance(data, dict) and isinstance(data.get("model"), str):
                val = data["model"].strip()
                if val:
                    return val
        except (ValueError, RecursionError):
            pass
    for chunk in (body_bytes[:4096], body_bytes[-4096:]):
        m = _MODEL_FIELD_RE.search(chunk)
        if m:
            try:
                val = m.group(1).decode("utf-8", "ignore").strip()
                if val:
                    return val
            except Exception:
                pass
    try:
        data = json.loads(body_bytes)
        if isinstance(data, dict) and isinstance(data.get("model"), str):
            val = data["model"].strip()
            if val:
                return val
    except (ValueError, RecursionError):
        pass
    return None


def _backends_for_model(req_model: Optional[str]) -> List[Backend]:
    if not req_model:
        return list(BACKENDS)
    matched = [b for b in BACKENDS if b.serves_model(req_model)]
    return matched if matched else list(BACKENDS)


def _is_heterogeneous_cluster() -> bool:
    model_sets = {frozenset(b.models) for b in BACKENDS if b.models}
    return len(model_sets) > 1


def select_backend(
    routing_key: Optional[str],
    exclude: set,
    prefix_key: Optional[str] = None,
    req_model: Optional[str] = None,
) -> Tuple[Backend, str]:
    global RR_COUNTER
    pool = _backends_for_model(req_model)
    pool_names = {b.name for b in pool}
    candidates = [b for b in pool if b.healthy and b.name not in exclude]
    if not candidates:
        candidates = [b for b in pool if b.name not in exclude] or list(pool)

    effective_key = f"{req_model}|{routing_key}" if (routing_key and req_model and _is_heterogeneous_cluster()) else routing_key

    if effective_key:
        overflowed = False
        cached_name = SESSION_STORE.get(effective_key)
        if cached_name and cached_name in pool_names and cached_name not in exclude:
            cached_backend = BACKEND_BY_NAME.get(cached_name)
            if cached_backend and cached_backend.healthy:
                has_idle_peer = any(
                    b.healthy
                    and b.name != cached_backend.name
                    and b.active_requests == 0
                    and b.waiting_requests == 0
                    and not b.is_full
                    for b in candidates
                )
                congested = (
                    cached_backend.active_long > 0
                    or cached_backend.waiting_requests > 0
                    or cached_backend.is_full
                )
                if congested and has_idle_peer:
                    overflowed = True
                elif not cached_backend.is_full:
                    return cached_backend, "hit"
                else:
                    min_load = min(b.load for b in candidates)
                    if cached_backend.load <= min_load:
                        return cached_backend, "hit"
                    overflowed = True

        warmed = _resolve_warmed_set(prefix_key) & pool_names
        warmed_candidates = [b for b in candidates if b.name in warmed]
        all_warmed_busy = bool(warmed_candidates) and all(
            b.active_requests >= 1 or b.waiting_requests > 0 or b.is_full
            for b in warmed_candidates
        )
        has_idle_cold = any(
            b.name not in warmed and b.active_requests == 0 and b.waiting_requests == 0 and not b.is_full
            for b in candidates
        )
        expand_idle = all_warmed_busy and has_idle_cold

        n = len(pool)
        order = {pool[(RR_COUNTER + i) % n].name: i for i in range(n)}
        RR_COUNTER = (RR_COUNTER + 1) % n
        if expand_idle:
            chosen = min(
                candidates,
                key=lambda b: (
                    not (b.name not in warmed and b.active_requests == 0 and b.waiting_requests == 0 and not b.is_full),
                    b.is_full,
                    b.load,
                    order[b.name],
                ),
            )
        else:
            warmed_ring = [b for b in pool if b.name in warmed]
            if prefix_key and len(warmed_ring) > 1 and hasattr(PREFIX_STORE, "next_rr"):
                w_idx = PREFIX_STORE.next_rr(prefix_key) % len(warmed_ring)
                w_order = {warmed_ring[(w_idx + i) % len(warmed_ring)].name: i for i in range(len(warmed_ring))}
            else:
                w_order = order
            chosen = min(
                candidates,
                key=lambda b: (
                    b.is_full,
                    b.load,
                    b.name not in warmed,
                    w_order.get(b.name, order[b.name]),
                ),
            )
        SESSION_STORE.put(effective_key, chosen.name)
        if overflowed:
            return chosen, "hit" if (cached_name and chosen.name == cached_name) else "overflow"
        return chosen, "prefix" if chosen.name in warmed else "new"

    # No routing key: pick least-loaded backend with round-robin tie-breaking
    n = len(pool)
    RR_COUNTER = (RR_COUNTER + 1) % n
    order = {pool[(RR_COUNTER + i) % n].name: i for i in range(n)}
    chosen = min(candidates, key=lambda b: (b.is_full, b.load, order[b.name]))
    return chosen, "least-conn"


async def refresh_backend_models(session: aiohttp.ClientSession, b: Backend) -> None:
    try:
        async with session.get(f"{b.url}/v1/models") as resp:
            if resp.status != 200:
                return
            payload = await resp.json()
            entries = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(entries, list):
                names = {
                    str(item["id"]).strip()
                    for item in entries
                    if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
                }
                if names:
                    if names != b.models:
                        logger.info("Backend %s (%s) serves models: %s", b.name, b.url, sorted(names))
                    b.models = names
                    b.model_entries = [item for item in entries if isinstance(item, dict) and item.get("id")]
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


async def health_check_loop(app: web.Application) -> None:
    timeout = aiohttp.ClientTimeout(total=2.0, connect=1.5)
    tick = 0
    async with aiohttp.ClientSession(timeout=timeout) as session:
        while True:
            for b in BACKENDS:
                try:
                    was_healthy = b.healthy
                    async with session.get(f"{b.url}/health") as resp:
                        ok = resp.status == 200
                        if ok and not was_healthy:
                            logger.info("Backend %s (%s) recovered -> HEALTHY", b.name, b.url)
                        elif not ok and was_healthy:
                            logger.warning("Backend %s (%s) returned HTTP %d -> UNHEALTHY", b.name, b.url, resp.status)
                        b.healthy = ok
                        b.last_check_ts = time.time()
                        if ok:
                            b.last_error = ""
                    if ok and (not b.models or not was_healthy or tick % 10 == 0):
                        await refresh_backend_models(session, b)
                    if ok and b.active_requests > 0 and POLL_BACKEND_METRICS:
                        try:
                            async with session.get(f"{b.url}/metrics") as mresp:
                                if mresp.status == 200:
                                    text = await mresp.text()
                                    m = _WAITING_METRIC_RE.search(text)
                                    b.waiting_requests = int(float(m.group(1))) if m else 0
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            b.waiting_requests = 0
                    else:
                        b.waiting_requests = 0
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    if b.healthy:
                        logger.warning("Backend %s (%s) health check failed: %s -> UNHEALTHY", b.name, b.url, e)
                    b.healthy = False
                    b.waiting_requests = 0
                    b.last_error = str(e)
                    b.last_check_ts = time.time()
            tick += 1
            await asyncio.sleep(HEALTH_CHECK_INTERVAL)


async def handle_router_status(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "healthy_nodes": sum(1 for b in BACKENDS if b.healthy),
            "total_nodes": len(BACKENDS),
            "total_active_requests": sum(b.active_requests for b in BACKENDS),
            "sticky_sessions": len(SESSION_STORE),
            "warmed_prefixes": len(PREFIX_STORE),
            "max_active_per_node": MAX_ACTIVE_PER_NODE,
            "backends": [
                {
                    "name": b.name,
                    "url": b.url,
                    "healthy": b.healthy,
                    "models": sorted(b.models),
                    "active_requests": b.active_requests,
                    "active_long": b.active_long,
                    "waiting_requests": b.waiting_requests,
                    "load_bias": b.load_bias,
                    "effective_load_bias": b.effective_load_bias,
                    "max_active": b.effective_max_active,
                    "total_requests": b.total_requests,
                    "failed_requests": b.failed_requests,
                    "last_error": b.last_error,
                }
                for b in BACKENDS
            ],
        }
    )


async def handle_health(request: web.Request) -> web.Response:
    if any(b.healthy for b in BACKENDS):
        return web.Response(status=200, text="")
    return web.Response(status=503, text="All backends unhealthy")


async def handle_v1_health(request: web.Request) -> web.Response:
    if any(b.healthy for b in BACKENDS):
        if request.method == "HEAD":
            return web.Response(status=200, content_type="application/json")
        return web.json_response({"status": "ok"}, status=200)
    if request.method == "HEAD":
        return web.Response(status=503, content_type="application/json")
    return web.json_response({"status": "unavailable", "error": "All backends unhealthy"}, status=503)


async def handle_head_models(request: web.Request) -> web.Response:
    if any(b.healthy for b in BACKENDS):
        return web.Response(status=200, content_type="application/json")
    return web.Response(status=503, content_type="application/json")


def is_allowed_proxy_path(path: str) -> bool:
    if not path or not path.startswith("/") or "\\" in path:
        return False
    segments = [seg for seg in path.split("/") if seg]
    if not segments or any(seg.startswith(".") for seg in segments):
        return False
    normalized = path.rstrip("/") or "/"
    if normalized in ALLOWED_PROXY_PATHS:
        return True
    return any(path.startswith(prefix) and len(path) > len(prefix) for prefix in ALLOWED_PROXY_PREFIXES)


async def handle_get_models(request: web.Request) -> Optional[web.Response]:
    seen: Set[str] = set()
    merged: List[dict] = []
    for b in BACKENDS:
        if not b.healthy or not b.model_entries:
            continue
        for item in b.model_entries:
            mid = item.get("id")
            if isinstance(mid, str) and mid not in seen:
                seen.add(mid)
                merged.append(item)
    if not merged:
        return None
    return web.json_response(
        {"object": "list", "data": merged},
        headers={"X-Routed-Backend": "router-aggregated"},
    )


async def handle_proxy(request: web.Request) -> web.StreamResponse:
    path = request.path
    method = request.method.upper()
    if path == "/health" and method in ("GET", "HEAD"):
        return await handle_health(request)
    if path == "/v1/health":
        if method in ("GET", "HEAD"):
            return await handle_v1_health(request)
        return web.json_response({"error": {"message": "Not found", "type": "not_found_error"}}, status=404)
    if path == "/v1/models" and method == "HEAD":
        return await handle_head_models(request)
    if path == "/v1/models" and method == "GET":
        agg = await handle_get_models(request)
        if agg is not None:
            return agg
    if not is_allowed_proxy_path(path):
        return web.json_response(
            {"error": {"message": f"Not found: {path}", "type": "not_found_error"}},
            status=404,
        )

    body_bytes = await request.read()
    req_model = extract_request_model(body_bytes) if _is_heterogeneous_cluster() else None
    routing_key, prefix_key = extract_routing_keys(request.headers, body_bytes)
    long_request = (0 < LONG_REQUEST_BYTES <= len(body_bytes)
                    and request.path in ("/v1/chat/completions", "/v1/completions", "/v1/responses"))

    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP_HEADERS
    }

    client_session: aiohttp.ClientSession = request.app["client_session"]
    pool_size = len(_backends_for_model(req_model))
    tried = set()
    last_exc: Optional[Exception] = None

    for attempt in range(pool_size):
        backend, affinity = select_backend(routing_key, tried, prefix_key, req_model=req_model)
        tried.add(backend.name)
        target_url = f"{backend.url}{request.rel_url}"

        backend.active_requests += 1
        backend.active_long += int(long_request)
        backend.total_requests += 1
        start_ts = time.time()
        stream_resp = None
        try:
            async with client_session.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                data=body_bytes if body_bytes else None,
                allow_redirects=False,
            ) as upstream_resp:
                resp_headers = {
                    k: v
                    for k, v in upstream_resp.headers.items()
                    if k.lower() not in HOP_BY_HOP_HEADERS
                }
                resp_headers["X-Routed-Backend"] = backend.name
                resp_headers["X-Cache-Affinity"] = affinity
                if routing_key:
                    resp_headers["X-Routing-Key"] = routing_key

                stream_resp = web.StreamResponse(
                    status=upstream_resp.status,
                    reason=upstream_resp.reason,
                    headers=resp_headers,
                )
                await stream_resp.prepare(request)

                # SSE clients may close at [DONE] before write_eof. Remember the
                # backend once it starts producing data, not on headers alone.
                remember_prefix = prefix_key if upstream_resp.status == 200 else None
                async for chunk in upstream_resp.content.iter_any():
                    if chunk:
                        if remember_prefix:
                            PREFIX_STORE.put(remember_prefix, backend.name)
                            remember_prefix = None
                        await stream_resp.write(chunk)

                await stream_resp.write_eof()
                elapsed = time.time() - start_ts
                logger.info(
                    "%s %s -> %s (%s, key=%s) HTTP %d in %.2fs [active=%d]",
                    request.method,
                    request.path,
                    backend.name,
                    affinity,
                    routing_key or "-",
                    upstream_resp.status,
                    elapsed,
                    backend.active_requests - 1,
                )
                return stream_resp

        except (aiohttp.ClientConnectorError, aiohttp.ServerDisconnectedError, asyncio.TimeoutError) as e:
            backend.failed_requests += 1
            backend.last_error = str(e)
            last_exc = e
            logger.warning(
                "Upstream connect/read error on %s (%s) attempt %d: %s",
                backend.name,
                target_url,
                attempt + 1,
                e,
            )
            if stream_resp is not None and stream_resp.prepared:
                return stream_resp
            continue
        except (ConnectionResetError, aiohttp.ClientPayloadError) as e:
            # Client disconnected mid-stream or upstream reset mid-stream
            logger.info("Stream closed on %s (%s): %s", backend.name, request.path, e)
            return web.Response(status=499, text="Client closed request")
        finally:
            backend.active_requests = max(0, backend.active_requests - 1)
            backend.active_long -= int(long_request)

    logger.error("All backends failed for %s %s: %s", request.method, request.path, last_exc)
    return web.json_response(
        {"error": {"message": f"All vLLM backends unreachable: {last_exc}", "type": "router_error"}},
        status=502,
    )


async def on_startup(app: web.Application) -> None:
    connector = aiohttp.TCPConnector(limit=512, limit_per_host=128, keepalive_timeout=60)
    timeout = aiohttp.ClientTimeout(total=3600, connect=5.0, sock_connect=5.0, sock_read=1800.0)
    app["client_session"] = aiohttp.ClientSession(connector=connector, timeout=timeout)
    app["health_task"] = asyncio.create_task(health_check_loop(app))


async def on_cleanup(app: web.Application) -> None:
    app["health_task"].cancel()
    try:
        await app["health_task"]
    except asyncio.CancelledError:
        pass
    await app["client_session"].close()


def create_app() -> web.Application:
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/router/status", handle_router_status)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/health", handle_v1_health)
    videos_dir = "/home/water-float/data/videos"
    try:
        os.makedirs(videos_dir, exist_ok=True)
    except OSError:
        pass
    if os.path.isdir(videos_dir):
        app.router.add_static("/water/videos", videos_dir, show_index=False)
    app.router.add_route("*", "/{tail:.*}", handle_proxy)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host=LISTEN_HOST, port=LISTEN_PORT, access_log=None)
