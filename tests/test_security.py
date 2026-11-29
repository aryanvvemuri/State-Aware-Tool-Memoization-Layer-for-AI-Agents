"""HTTP security: loopback default, token enforcement, no mutating unauthenticated routes,
DNS-rebinding protection, no CORS."""

from __future__ import annotations

import json
import subprocess
import uuid

import pytest

from axiom.proxy import AxiomProxy
from axiom.proxy_config import ProxyConfig
from axiom.server import build_http_app, is_loopback, load_tokens
from tests.support.procs import PY, REPO, HttpProxy, base_env, connect, default_tools, free_port, stdio_upstream, write_config

TOKEN = "single-shared-token-xyz"
NO_MODEL = {"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model"}


@pytest.fixture(scope="module")
def open_proxy(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}, "axiom": {"admin_tools": True}}
    p = HttpProxy(cfg, env=NO_MODEL, workdir=str(tmp_path_factory.mktemp("sec-open")), log_level="warning").start()
    yield p
    p.stop()


@pytest.fixture(scope="module")
def token_proxy(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}, "axiom": {"admin_tools": True}}
    p = HttpProxy(cfg, env=dict(NO_MODEL, AXIOM_AUTH_TOKEN=TOKEN), health_token=TOKEN,
                  workdir=str(tmp_path_factory.mktemp("sec-tok")), log_level="warning").start()
    yield p
    p.stop()


def test_default_bind_is_loopback():
    out = subprocess.run(
        [PY, "-c", "import axiom.config as c, axiom.server as s, sys; "
                   "p = s.argparse; print(c.AXIOM_HOST)"],
        cwd=REPO, env=base_env(), capture_output=True, text=True, timeout=60,
    )
    assert out.stdout.strip() == "127.0.0.1"


def test_proxy_started_without_host_listens_on_loopback(tmp_path):
    cfg = {"mcpServers": {"air": stdio_upstream()}}
    path = write_config(cfg, str(tmp_path))
    port = free_port()
    proc = subprocess.Popen(
        [PY, "-m", "axiom.server", "--config", path, "--transport", "http", "--port", str(port), "--log-level", "info"],
        cwd=REPO, env=base_env(**NO_MODEL), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True,
    )
    try:
        for line in proc.stdout:  # type: ignore[union-attr]
            if "listening on" in line:
                assert f"http://127.0.0.1:{port}/mcp" in line
                break
        else:
            pytest.fail("proxy never logged its listen address")
    finally:
        import os, signal
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(10)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::"])
def test_non_loopback_host_without_token_refuses_to_start(host, tmp_path):
    cfg = {"mcpServers": {"air": stdio_upstream()}}
    path = write_config(cfg, str(tmp_path))
    r = subprocess.run(
        [PY, "-m", "axiom.server", "--config", path, "--transport", "http", "--host", host, "--port", "0"],
        cwd=REPO, env=base_env(**NO_MODEL), capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0
    assert "refusing to bind non-loopback host" in r.stderr


def test_loopback_detection_and_token_parsing():
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("[::1]") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0") and not is_loopback("10.0.0.1") and not is_loopback("example.com")
    assert load_tokens({"AXIOM_AUTH_TOKENS": "alice=t1, bob=t2"}) == {"t1": "alice", "t2": "bob"}
    assert load_tokens({"AXIOM_AUTH_TOKEN": "s"}) == {"s": None}
    with pytest.raises(ValueError):
        load_tokens({"AXIOM_AUTH_TOKENS": "alice"})


@pytest.mark.parametrize("path", ["/health", "/stats", "/telemetry"])
def test_read_endpoints_require_token_when_configured(token_proxy, path):
    assert token_proxy.get(path)[0] == 401
    assert token_proxy.get(path, token="wrong")[0] == 401
    assert token_proxy.get(path, token=TOKEN)[0] == 200


def test_mcp_endpoint_requires_token_when_configured(token_proxy):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode()
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    assert token_proxy.get("/mcp", method="POST", headers=headers, data=body)[0] == 401
    assert token_proxy.get("/mcp", method="POST", headers=headers, data=body, token="wrong")[0] == 401


async def test_mcp_client_with_token_works_and_without_is_rejected(token_proxy):
    async with connect(token_proxy.url, token=TOKEN, read_timeout=20) as c:
        r = await c.call_tool("flight_status", {"flight": "UA9", "date": "2026-12-01"})
        assert not r.is_error
    with pytest.raises(BaseException):
        async with connect(token_proxy.url, read_timeout=10) as c:
            await c.list_tools()


async def test_admin_invalidate_is_unreachable_without_token(token_proxy):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "axiom_invalidate", "arguments": {"tags": ["x"]}}}).encode()
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    assert token_proxy.get("/mcp", method="POST", headers=headers, data=body)[0] == 401


def test_http_app_routes_are_exactly_mcp_plus_read_only_gets():
    cfg = ProxyConfig.model_validate({"mcpServers": {"air": stdio_upstream()}})
    from axiom.cache import AxiomCache
    from axiom.embeddings import EmbeddingEngine

    proxy = AxiomProxy(cfg, cache=AxiomCache(embedding_engine=EmbeddingEngine(model_name="/nonexistent")))
    app = build_http_app(proxy, "127.0.0.1", {})
    routes = {getattr(r, "path", None): getattr(r, "methods", None) for r in app.routes}
    assert set(routes) == {"/mcp", "/health", "/stats", "/telemetry"}, routes
    for path in ("/health", "/stats", "/telemetry"):
        assert set(routes[path]) <= {"GET", "HEAD"}, (path, routes[path])
    wrapped = build_http_app(proxy, "127.0.0.1", {"t": None})
    assert type(wrapped).__name__ == "BearerAuthMiddleware"


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
@pytest.mark.parametrize("path", ["/health", "/stats", "/telemetry"])
def test_read_only_endpoints_reject_writes(open_proxy, method, path):
    assert open_proxy.get(path, method=method, data=b"{}")[0] == 405


@pytest.mark.parametrize("path", ["/api/write", "/api/lookup", "/api/invalidate", "/sse", "/messages/"])
def test_legacy_mutating_endpoints_are_gone(open_proxy, path):
    status = open_proxy.get(path, method="POST", data=b"{}", headers={"Content-Type": "application/json"})[0]
    assert status == 404


def test_dns_rebinding_host_header_is_rejected(open_proxy):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode()
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               "Host": "evil.example.com"}
    status = open_proxy.get("/mcp", method="POST", headers=headers, data=body)[0]
    assert status in (400, 403, 421), status


def test_no_cors_headers_are_sent(open_proxy):
    for method in ("GET", "OPTIONS"):
        status, headers, _ = open_proxy.get("/health", method=method,
                                            headers={"Origin": "https://evil.example.com",
                                                     "Access-Control-Request-Method": "POST"})
        assert not any(k.lower().startswith("access-control-allow") for k in headers), headers
