"""Axiom caching MCP proxy.

Axiom sits between MCP clients (agents) and one or more upstream MCP servers. It
forwards `tools/list` unchanged (namespacing names only when there is more than one
upstream) and intercepts `tools/call`:

1. Resolve the tool's policy. Not cacheable -> forward to the upstream (and, if the
   policy lists `invalidates` tags, tombstone them after a successful call).
2. Split arguments into state args (exact) and semantic args (free text).
3. Canonicalize + SHA-256 the state args; look up (upstream, tool, arg_hash) in the index.
4. Among live records with that hash: no semantic args -> hit; otherwise embed the
   semantic text and require cosine similarity >= threshold.
5. Miss -> single-flight keyed on tool + arg hash + normalized semantic text (+ caller for
   `caller` scope). One upstream call runs; concurrent identical callers await it; the
   leader writes the result.
6. The upstream result is returned unchanged. Error results and exceptions are never
   cached; exceptions propagate to every waiter.

Any failure in the cache path is logged and the call is forwarded as if there were no cache.
Embedding and SQLite work runs in worker threads so the event loop never blocks.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import string
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import mcp_types as types
from mcp import Client, StdioServerParameters
from mcp.server import Server, ServerRequestContext
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.client.streamable_http import streamable_http_client

from axiom import __version__
from axiom.cache import AxiomCache
from axiom.compatibility import NORMALIZE_ALL, canonical_json, canonicalize_args, compute_arg_hash
from axiom.compatibility import normalize_semantic_text
from axiom.embeddings import EmbeddingEngine
from axiom.models import EventType
from axiom.proxy_config import ProxyConfig, UpstreamConfig
from axiom.singleflight import SingleFlightGroup
from axiom.storage import InMemoryStorage, SQLiteStorage, StorageInterface
from axiom.telemetry import TelemetryLogger

logger = logging.getLogger("axiom.proxy")

NAMESPACE_SEP = "__"
RESERVED_META_PREFIX = "io.modelcontextprotocol/"
HIT_META_KEY = "axiom/cache"
ADMIN_TOOL_NAMES = ("axiom_stats", "axiom_invalidate")


# ----------------------------------------------------------------------------------------
# Policy
# ----------------------------------------------------------------------------------------


@dataclass
class ResolvedPolicy:
    cacheable: bool
    ttl_seconds: int
    tags: List[str] = field(default_factory=list)
    semantic_args: List[str] = field(default_factory=list)
    normalize_args: List[str] = field(default_factory=list)
    invalidates: List[str] = field(default_factory=list)
    scope: str = "shared"
    source: str = "default"  # "config", "read_only_hint" or "default"


def resolve_policy(up: UpstreamConfig, tool: types.Tool, default_ttl: int) -> ResolvedPolicy:
    p = up.tools.get(tool.name)
    read_only = bool(tool.annotations is not None and tool.annotations.read_only_hint is True)
    if p is not None and p.cache is not None:
        cacheable, source = bool(p.cache), "config"
    elif up.cache_read_only and read_only:
        cacheable, source = True, "read_only_hint"
    else:
        cacheable, source = False, "default"
    ttl = (p.ttl_seconds if p and p.ttl_seconds else None) or up.default_ttl_seconds or default_ttl
    return ResolvedPolicy(
        cacheable=cacheable,
        ttl_seconds=int(ttl),
        tags=list(p.tags) if p else [],
        semantic_args=list(p.semantic_args) if p else [],
        normalize_args=list(p.normalize_args) if p else [],
        invalidates=list(p.invalidates) if p else [],
        scope=(p.scope if p and p.scope else up.scope),
        source=source,
    )


def render_tags(templates: List[str], args: Dict[str, Any]) -> List[str]:
    """Fill `{arg}` placeholders from the call arguments. Unresolvable templates are dropped.

    Tag values are always fully normalized, whatever the tool's `normalize_args`: a tag that
    matches too broadly only invalidates more than needed, while a tag that fails to match
    because of formatting would leave a stale entry in the cache."""
    canon = canonicalize_args(args, NORMALIZE_ALL)
    values = {k: (v if isinstance(v, str) else canonical_json(v)) for k, v in canon.items()}
    out: List[str] = []
    for tpl in templates:
        try:
            fields = [f for _, f, _, _ in string.Formatter().parse(tpl) if f]
            missing = [f for f in fields if f not in values]
            if missing:
                logger.warning("tag template %r: missing args %s; tag dropped", tpl, missing)
                continue
            out.append(tpl.format_map(values))
        except (ValueError, KeyError, IndexError) as exc:
            logger.warning("tag template %r could not be rendered (%s); tag dropped", tpl, exc)
    return out


def _strip_reserved_meta(result: types.CallToolResult) -> types.CallToolResult:
    if result.meta:
        kept = {k: v for k, v in result.meta.items() if not k.startswith(RESERVED_META_PREFIX)}
        result = result.model_copy(update={"meta": kept or None})
    return result


def _text_result(text: str, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=is_error)


# ----------------------------------------------------------------------------------------
# Upstreams
# ----------------------------------------------------------------------------------------


class Upstream:
    def __init__(self, name: str, cfg: UpstreamConfig):
        self.name = name
        self.cfg = cfg
        self.client: Optional[Client] = None
        self.tools: List[types.Tool] = []
        self.connected = False

    async def connect(self, stack: AsyncExitStack) -> None:
        if self.cfg.command:
            target: Any = StdioServerParameters(
                command=self.cfg.command, args=self.cfg.args, env=self.cfg.env or None, cwd=self.cfg.cwd
            )
        else:
            http_client = create_mcp_http_client(headers=self.cfg.headers or None)
            await stack.enter_async_context(http_client)
            target = streamable_http_client(self.cfg.url, http_client=http_client)  # type: ignore[arg-type]
        # The SDK's own client-side response cache is disabled: tools/list must be live.
        self.client = await stack.enter_async_context(Client(target, cache=None))
        self.connected = True
        logger.info("connected to upstream %r (protocol %s)", self.name, self.client.protocol_version)

    async def list_all_tools(self) -> List[types.Tool]:
        assert self.client is not None
        tools: List[types.Tool] = []
        cursor: Optional[str] = None
        for _ in range(100):
            page = await self.client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        self.tools = tools
        self.connected = True
        return tools

    async def check(self, timeout: float = 3.0) -> bool:
        """Probe the upstream with a live tools/list and record whether it answered."""
        try:
            await asyncio.wait_for(self.list_all_tools(), timeout)
        except Exception:
            self.connected = False
        return self.connected


@dataclass
class Route:
    exposed_name: str
    upstream: Upstream
    tool: types.Tool
    policy: ResolvedPolicy


# ----------------------------------------------------------------------------------------
# Proxy
# ----------------------------------------------------------------------------------------


def build_storage(cfg: ProxyConfig) -> StorageInterface:
    if cfg.axiom.storage == "sqlite":
        return SQLiteStorage(cfg.axiom.sqlite_path)
    return InMemoryStorage()


class AxiomProxy:
    def __init__(
        self,
        config: ProxyConfig,
        cache: Optional[AxiomCache] = None,
        telemetry: Optional[TelemetryLogger] = None,
    ):
        self.config = config
        self.telemetry = telemetry or TelemetryLogger()
        s = config.axiom
        self.cache = cache or AxiomCache(
            storage=build_storage(config),
            embedding_engine=EmbeddingEngine(),
            telemetry=self.telemetry,
            similarity_threshold=s.similarity_threshold,
            max_records=s.max_records,
            sweep_interval_seconds=s.sweep_interval_seconds,
            tombstone_grace_seconds=s.tombstone_grace_seconds,
        )
        self.flights = SingleFlightGroup(telemetry=self.telemetry)
        self.upstreams: Dict[str, Upstream] = {n: Upstream(n, c) for n, c in config.mcp_servers.items()}
        self.routes: Dict[str, Route] = {}
        self._stack: Optional[AsyncExitStack] = None
        self._sweeper: Optional[asyncio.Task] = None
        self._candidates_logged = False
        # Bumped on every invalidation. A read that was in flight across an invalidation must
        # not be written to the cache afterwards: its result may predate the mutation.
        self._invalidation_epoch = 0
        self.started_at = time.time()

    # -- lifecycle -------------------------------------------------------------------------

    async def __aenter__(self) -> "AxiomProxy":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def start(self) -> None:
        stack = AsyncExitStack()
        await stack.__aenter__()
        self._stack = stack
        try:
            # Load the embedding model up front (off the event loop): logs the backend once,
            # and fails here when AXIOM_REQUIRE_MODEL=1 and the model is unavailable.
            backend = await asyncio.to_thread(lambda: self.cache.embeddings.backend)
            logger.info("embedding backend: %s (%s)", backend, self.cache.embeddings.model_name)
            for up in self.upstreams.values():
                await up.connect(stack)
            await self.refresh_tools()
        except BaseException:
            await self.aclose()
            raise
        self._sweeper = asyncio.ensure_future(self._sweep_loop())

    async def aclose(self) -> None:
        if self._sweeper is not None:
            self._sweeper.cancel()
            try:
                await self._sweeper
            except BaseException:
                pass
            self._sweeper = None
        if self._stack is not None:
            stack, self._stack = self._stack, None
            await stack.__aexit__(None, None, None)
        try:
            self.cache.storage.close()
        except Exception:  # pragma: no cover
            logger.exception("closing storage failed")

    async def _sweep_loop(self) -> None:
        interval = max(1.0, float(self.config.axiom.sweep_interval_seconds))
        while True:
            await asyncio.sleep(interval)
            try:
                removed = await asyncio.to_thread(self.cache.maybe_sweep, True)
                if removed:
                    logger.debug("sweep removed %d records", removed)
            except Exception:
                logger.exception("cache sweep failed")

    # -- tools/list ------------------------------------------------------------------------

    @property
    def namespaced(self) -> bool:
        return len(self.upstreams) > 1

    async def refresh_tools(self) -> List[types.Tool]:
        """Fetch tool lists from every upstream (live) and rebuild the routing table.
        An upstream whose listing fails keeps its last known tools."""

        async def fetch(up: Upstream) -> List[types.Tool]:
            try:
                return await up.list_all_tools()
            except Exception:
                logger.exception("tools/list failed on upstream %r; using last known list", up.name)
                up.connected = False
                return up.tools

        lists = await asyncio.gather(*(fetch(u) for u in self.upstreams.values()))
        routes: Dict[str, Route] = {}
        default_ttl = self.config.axiom.default_ttl_seconds
        for up, tools in zip(self.upstreams.values(), lists):
            for tool in tools:
                exposed = f"{up.name}{NAMESPACE_SEP}{tool.name}" if self.namespaced else tool.name
                if exposed in routes:
                    logger.warning("duplicate tool name %r; keeping the first", exposed)
                    continue
                routes[exposed] = Route(exposed, up, tool, resolve_policy(up.cfg, tool, default_ttl))
        self.routes = routes
        if not self._candidates_logged:
            self._candidates_logged = True
            self._log_policies()
        return [self._exposed_tool(r) for r in routes.values()] + self._admin_tools()

    def _log_policies(self) -> None:
        for up in self.upstreams.values():
            names = {t.name for t in up.tools}
            for configured in up.cfg.tools:
                if configured not in names:
                    logger.warning("policy for unknown tool %r on upstream %r", configured, up.name)
            cached = [r.exposed_name for r in self.routes.values() if r.upstream is up and r.policy.cacheable]
            logger.info("upstream %r: cached tools %s", up.name, cached or "none")
            if not up.cfg.cache_read_only:
                candidates = [
                    t.name
                    for t in up.tools
                    if t.annotations is not None
                    and t.annotations.read_only_hint is True
                    and (up.cfg.tools.get(t.name) is None or up.cfg.tools[t.name].cache is None)
                ]
                if candidates:
                    logger.info(
                        "upstream %r: tools with readOnlyHint but no cache policy (not cached; add a policy "
                        "or set cache_read_only to enable): %s",
                        up.name,
                        candidates,
                    )

    def _exposed_tool(self, r: Route) -> types.Tool:
        if r.exposed_name == r.tool.name:
            return r.tool
        return r.tool.model_copy(update={"name": r.exposed_name})

    def _admin_tools(self) -> List[types.Tool]:
        if not self.config.axiom.admin_tools:
            return []
        if any(n in self.routes for n in ADMIN_TOOL_NAMES):
            logger.warning("an upstream tool collides with an Axiom admin tool name; admin tools disabled")
            return []
        return [
            types.Tool(
                name="axiom_stats",
                description="Axiom cache statistics (hits, misses, coalesced calls, records, embedding backend).",
                input_schema={"type": "object", "properties": {}},
                annotations=types.ToolAnnotations(read_only_hint=True),
            ),
            types.Tool(
                name="axiom_invalidate",
                description="Tombstone every cached entry carrying any of the given tags.",
                input_schema={
                    "type": "object",
                    "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
                    "required": ["tags"],
                },
                annotations=types.ToolAnnotations(read_only_hint=False, destructive_hint=True),
            ),
        ]

    # -- tools/call ------------------------------------------------------------------------

    async def call_tool(
        self, name: str, arguments: Optional[Dict[str, Any]], caller: str = "anonymous"
    ) -> types.CallToolResult:
        args = dict(arguments or {})
        route = self.routes.get(name)
        if route is None:
            if self.config.axiom.admin_tools and name in ADMIN_TOOL_NAMES:
                return await self._admin_call(name, args)
            await self.refresh_tools()  # the upstream may have added tools since the last listing
            route = self.routes.get(name)
            if route is None:
                return _text_result(f"Unknown tool: {name}", is_error=True)

        if not route.policy.cacheable:
            result = await self._forward(route, args, caller)
            await self._apply_invalidations(route, args, result)
            return result

        try:
            key = self._cache_key(route, args, caller)
        except Exception:
            logger.exception("building cache key for %r failed; forwarding uncached", name)
            self._cache_error(route, caller, "key")
            return await self._forward(route, args, caller)

        domain, arg_hash, semantic_text, canonical_state = key
        try:
            hit = await asyncio.to_thread(
                self.cache.lookup_key, domain, route.tool.name, arg_hash, semantic_text, caller, False
            )
        except Exception:
            logger.exception("cache lookup for %r failed; forwarding uncached", name)
            self._cache_error(route, caller, "lookup")
            return await self._forward(route, args, caller)

        if hit.hit:
            try:
                return self._result_from_hit(hit)
            except Exception:
                logger.exception("cached payload for %r unusable; forwarding", name)
                self._cache_error(route, caller, "decode")
                return await self._forward(route, args, caller)

        flight_key = hashlib.sha256(
            canonical_json([domain, route.tool.name, arg_hash, normalize_semantic_text(semantic_text or "")]).encode()
        ).hexdigest()

        async def leader() -> types.CallToolResult:
            # Close the race where another leader finished between our lookup and now.
            try:
                again = await asyncio.to_thread(
                    self.cache.lookup_key, domain, route.tool.name, arg_hash, semantic_text, caller, False, None, False
                )
                if again.hit:
                    return self._result_from_hit(again)
            except Exception:
                logger.exception("cache re-check failed; continuing to upstream")
            epoch = self._invalidation_epoch
            result = await self._forward(route, args, caller)
            await self._apply_invalidations(route, args, result)
            if epoch != self._invalidation_epoch:
                logger.info("%s: cache invalidated while the call was in flight; result not cached", name)
            elif not result.is_error:
                try:
                    tags = render_tags(route.policy.tags, args)
                    payload = result.model_dump(by_alias=True, mode="json", exclude_none=True)
                    await asyncio.to_thread(
                        self.cache.store,
                        domain,
                        route.tool.name,
                        canonical_state,
                        payload,
                        route.policy.ttl_seconds,
                        arg_hash,
                        semantic_text,
                        tags,
                        {"executing_bot": caller, "tool_used": route.exposed_name, "upstream": domain},
                        caller,
                    )
                except Exception:
                    logger.exception("cache write for %r failed; result returned uncached", name)
                    self._cache_error(route, caller, "write")
            return result

        result, _was_leader = await self.flights.do(flight_key, leader, tool_name=route.exposed_name, bot_id=caller)
        return result

    def _cache_key(self, route: Route, args: Dict[str, Any], caller: str) -> Tuple[str, str, Optional[str], Dict]:
        pol = route.policy
        sem = [a for a in pol.semantic_args]
        state = {k: v for k, v in args.items() if k not in sem}
        semantic_text: Optional[str] = None
        if sem:
            parts = []
            for a in sorted(sem):
                if a in args:
                    v = args[a]
                    parts.append(v if isinstance(v, str) else canonical_json(v))
            semantic_text = "\n".join(parts)
        arg_hash = compute_arg_hash(state, pol.normalize_args)
        if pol.scope == "caller":
            arg_hash = hashlib.sha256(f"{arg_hash}|caller:{caller}".encode()).hexdigest()
        return route.upstream.name, arg_hash, semantic_text, state

    def _result_from_hit(self, hit: Any) -> types.CallToolResult:
        result = types.CallToolResult.model_validate(hit.payload)
        if self.config.axiom.annotate_hits:
            meta = dict(result.meta or {})
            meta[HIT_META_KEY] = {
                "hit": True,
                "match": hit.match,
                "similarity": hit.similarity,
                "age_seconds": hit.age_seconds,
            }
            result = result.model_copy(update={"meta": meta})
        return result

    async def _forward(self, route: Route, args: Dict[str, Any], caller: str) -> types.CallToolResult:
        assert route.upstream.client is not None
        t0 = time.perf_counter()
        ok = False
        try:
            call = route.upstream.client.call_tool(route.tool.name, args)
            timeout = route.upstream.cfg.call_timeout_seconds
            try:
                result = await (asyncio.wait_for(call, timeout) if timeout else call)
            except asyncio.TimeoutError:
                # Without a bound, one hung upstream call would stall every coalesced caller.
                raise TimeoutError(
                    f"upstream {route.upstream.name!r} did not answer {route.tool.name!r} within {timeout}s"
                ) from None
            ok = not result.is_error
            return _strip_reserved_meta(result)
        finally:
            self.telemetry.record_event(
                event_type=EventType.TOOL_EXECUTION,
                bot_id=caller,
                tool_name=route.exposed_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                metadata={"upstream": route.upstream.name, "ok": ok},
            )

    async def _apply_invalidations(self, route: Route, args: Dict[str, Any], result: types.CallToolResult) -> None:
        if result.is_error or not route.policy.invalidates:
            return
        try:
            tags = render_tags(route.policy.invalidates, args)
            if tags:
                self._invalidation_epoch += 1
                n = await asyncio.to_thread(self.cache.invalidate_tags, tags, None)
                logger.info("%s invalidated %d cached entries (tags %s)", route.exposed_name, n, tags)
        except Exception:
            logger.exception("invalidation after %r failed", route.exposed_name)
            self._cache_error(route, None, "invalidate")

    def _cache_error(self, route: Route, caller: Optional[str], stage: str) -> None:
        self.telemetry.record_event(
            event_type=EventType.CACHE_ERROR,
            bot_id=caller,
            tool_name=route.exposed_name,
            reason="cache_error_fail_open",
            metadata={"stage": stage},
        )

    async def _admin_call(self, name: str, args: Dict[str, Any]) -> types.CallToolResult:
        if name == "axiom_stats":
            stats = await asyncio.to_thread(self.stats)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(stats, indent=2))], structured_content=stats
            )
        tags = args.get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            return _text_result("axiom_invalidate requires 'tags': list of strings", is_error=True)
        self._invalidation_epoch += 1
        n = await asyncio.to_thread(self.cache.invalidate_tags, tags, None)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps({"purged_count": n}))],
            structured_content={"purged_count": n},
        )

    # -- introspection ---------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        out = self.cache.stats()
        out["in_flight"] = self.flights.in_flight_count
        out["upstreams"] = {
            n: {"connected": u.connected, "tools": len(u.tools)} for n, u in self.upstreams.items()
        }
        return out

    async def health(self) -> Dict[str, Any]:
        await asyncio.gather(*(u.check() for u in self.upstreams.values()))
        return {
            "status": "ok" if all(u.connected for u in self.upstreams.values()) else "degraded",
            "service": "axiom",
            "version": __version__,
            "upstreams": {n: u.connected for n, u in self.upstreams.items()},
            "embedding_backend": self.cache.embeddings.backend,
            "records": self.cache.storage.count(),
        }

    # -- MCP server facing agents -----------------------------------------------------------

    def build_server(self) -> Server:
        proxy = self

        async def on_list_tools(
            ctx: ServerRequestContext, params: Optional[types.PaginatedRequestParams]
        ) -> types.ListToolsResult:
            tools = await proxy.refresh_tools()
            return types.ListToolsResult(tools=tools)

        async def on_call_tool(ctx: ServerRequestContext, params: types.CallToolRequestParams) -> types.CallToolResult:
            return await proxy.call_tool(params.name, params.arguments, caller=caller_identity(ctx))

        return Server(
            "axiom",
            version=__version__,
            instructions="Axiom caching proxy: tools are served from the upstream MCP servers behind it.",
            on_list_tools=on_list_tools,
            on_call_tool=on_call_tool,
        )


def caller_identity(ctx: ServerRequestContext) -> str:
    """Authenticated identity (named bearer token) when present, else the client's
    self-declared clientInfo.name, else 'anonymous'."""
    req = getattr(ctx, "request", None)
    scope = getattr(req, "scope", None)
    if isinstance(scope, dict):
        ident = (scope.get("state") or {}).get("axiom_identity")
        if ident:
            return f"auth:{ident}"
    try:
        cp = ctx.session.client_params
        if cp is not None and cp.client_info is not None and cp.client_info.name:
            return f"client:{cp.client_info.name}"
    except Exception:  # pragma: no cover - defensive
        pass
    return "anonymous"
