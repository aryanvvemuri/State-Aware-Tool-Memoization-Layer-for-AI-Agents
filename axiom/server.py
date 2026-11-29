"""Axiom proxy entry point: serve the caching MCP proxy over stdio or streamable HTTP.

    python -m axiom.server --config axiom.config.json                    # stdio
    python -m axiom.server --config axiom.config.json --transport http   # http://127.0.0.1:8000/mcp

HTTP mode binds 127.0.0.1 by default. Binding any non-loopback address requires a bearer
token (AXIOM_AUTH_TOKEN, or named tokens in AXIOM_AUTH_TOKENS="alice=tok1,bob=tok2"); when a
token is configured it is required on every HTTP request, including the MCP endpoint and
the read-only /health, /stats and /telemetry endpoints. No CORS headers are sent.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import ipaddress
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

import uvicorn
from mcp.server.stdio import stdio_server
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from axiom.config import AXIOM_HOST, AXIOM_PORT
from axiom.proxy import AxiomProxy
from axiom.proxy_config import ProxyConfig, load_config

logger = logging.getLogger("axiom.server")


# ----------------------------------------------------------------------------------------
# Auth
# ----------------------------------------------------------------------------------------


def is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def load_tokens(env: Optional[Dict[str, str]] = None) -> Dict[str, Optional[str]]:
    """Map token -> identity name (None for the single shared AXIOM_AUTH_TOKEN)."""
    env = env if env is not None else dict(os.environ)
    tokens: Dict[str, Optional[str]] = {}
    single = env.get("AXIOM_AUTH_TOKEN", "").strip()
    if single:
        tokens[single] = None
    for item in env.get("AXIOM_AUTH_TOKENS", "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, tok = item.partition("=")
        if not sep or not name.strip() or not tok.strip():
            raise ValueError("AXIOM_AUTH_TOKENS must look like 'name1=token1,name2=token2'")
        tokens[tok.strip()] = name.strip()
    return tokens


class BearerAuthMiddleware:
    """Pure-ASGI middleware: every HTTP request must carry `Authorization: Bearer <token>`.
    A named token's identity is stored in scope['state']['axiom_identity'] (used for
    `caller`-scoped caching)."""

    def __init__(self, app: Any, tokens: Dict[str, Optional[str]]):
        self.app = app
        self.tokens = tokens

    def _match(self, presented: str) -> tuple:
        for tok, ident in self.tokens.items():
            if hmac.compare_digest(presented.encode(), tok.encode()):
                return True, ident
        return False, None

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        auth = ""
        for k, v in scope.get("headers") or []:
            if k.lower() == b"authorization":
                auth = v.decode("latin-1")
                break
        scheme, _, presented = auth.partition(" ")
        ok, ident = (False, None)
        if scheme.lower() == "bearer" and presented:
            ok, ident = self._match(presented.strip())
        if not ok:
            resp = JSONResponse({"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
            await resp(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        if ident:
            state["axiom_identity"] = ident
        await self.app(scope, receive, send)


# ----------------------------------------------------------------------------------------
# Transports
# ----------------------------------------------------------------------------------------


async def serve_stdio(config: ProxyConfig) -> None:
    async with AxiomProxy(config) as proxy:
        server = proxy.build_server()
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


def build_http_app(proxy: AxiomProxy, host: str, tokens: Dict[str, Optional[str]]) -> Any:
    async def health(_: Request) -> JSONResponse:
        return JSONResponse(await proxy.health())

    async def stats(_: Request) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(proxy.stats))

    async def telemetry(request: Request) -> JSONResponse:
        try:
            limit = max(1, min(1000, int(request.query_params.get("limit", "100"))))
        except ValueError:
            limit = 100
        events = proxy.telemetry.get_events(limit=limit)
        return JSONResponse([e.model_dump(mode="json") for e in events])

    server = proxy.build_server()
    app = server.streamable_http_app(
        host=host,
        custom_starlette_routes=[
            Route("/health", health, methods=["GET"]),
            Route("/stats", stats, methods=["GET"]),
            Route("/telemetry", telemetry, methods=["GET"]),
        ],
    )
    if tokens:
        return BearerAuthMiddleware(app, tokens)
    return app


async def serve_http(config: ProxyConfig, host: str, port: int, log_level: str = "info") -> None:
    tokens = load_tokens()
    if not is_loopback(host) and not tokens:
        raise SystemExit(
            f"refusing to bind non-loopback host {host!r} without AXIOM_AUTH_TOKEN (or AXIOM_AUTH_TOKENS)"
        )
    async with AxiomProxy(config) as proxy:
        app = build_http_app(proxy, host, tokens)
        uv = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level=log_level, lifespan="on"))
        logger.info("Axiom proxy listening on http://%s:%d/mcp (auth %s)", host, port, "on" if tokens else "off")
        await uv.serve()


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Axiom caching MCP proxy")
    parser.add_argument("--config", default=os.getenv("AXIOM_CONFIG"), help="proxy config JSON (or AXIOM_CONFIG)")
    parser.add_argument("--transport", choices=["stdio", "http"], default=os.getenv("AXIOM_TRANSPORT", "stdio"))
    parser.add_argument("--host", default=AXIOM_HOST)
    parser.add_argument("--port", type=int, default=AXIOM_PORT)
    parser.add_argument("--log-level", default=os.getenv("AXIOM_LOG_LEVEL", "info"))
    args = parser.parse_args(argv)

    # Logs go to stderr: stdout is the MCP channel in stdio mode.
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = load_config(args.config)
    if args.transport == "stdio":
        asyncio.run(serve_stdio(config))
    else:
        asyncio.run(serve_http(config, args.host, args.port, args.log_level.lower()))


if __name__ == "__main__":
    main()
