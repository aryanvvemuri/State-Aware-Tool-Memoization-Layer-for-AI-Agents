"""Protocol and transport, end to end: official MCP client -> proxy process -> test upstream.

`ping` exists only in the SDK's legacy (initialize-handshake) mode; the default `auto` mode
negotiates 2026-07-28, where ping was removed. Both modes are exercised.
"""

from __future__ import annotations

import os
import uuid
import warnings

import pytest
from mcp import Client, StdioServerParameters

from tests.support.procs import (
    PY,
    REPO,
    TEST_UPSTREAM,
    HttpProxy,
    base_env,
    cache_meta,
    connect,
    counts,
    default_tools,
    payload,
    stdio_proxy_params,
    stdio_upstream,
    write_config,
)


@pytest.fixture(scope="module")
def cfg():
    return {"mcpServers": {"air": stdio_upstream(**default_tools())}}


@pytest.fixture(scope="module")
def config_path(cfg, tmp_path_factory):
    return write_config(cfg, str(tmp_path_factory.mktemp("proto")))


@pytest.fixture(scope="module")
def http_proxy(cfg, tmp_path_factory):
    p = HttpProxy(cfg, workdir=str(tmp_path_factory.mktemp("proto-http")), log_level="warning").start()
    yield p
    p.stop()


def uid() -> str:
    return uuid.uuid4().hex[:8]


async def _four_operations(c: Client, ping: bool) -> None:
    assert c.protocol_version
    assert c.server_info is None or c.server_info.name == "axiom"
    if ping:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            await c.send_ping()
    tools = (await c.list_tools()).tools
    assert "browser_lookup" in {t.name for t in tools}
    r = await c.call_tool("flight_status", {"flight": f"UA{uid()}", "date": "2026-12-01"})
    assert not r.is_error and payload(r)["status"] == "ON_TIME"


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_stdio_initialize_ping_list_and_call(config_path, mode):
    async with connect(stdio_proxy_params(config_path), "stdio-agent", mode=mode, read_timeout=30) as c:
        await _four_operations(c, ping=(mode == "legacy"))


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_streamable_http_initialize_ping_list_and_call(http_proxy, mode):
    async with connect(http_proxy.url, "http-agent", mode=mode, read_timeout=30) as c:
        await _four_operations(c, ping=(mode == "legacy"))


async def test_list_tools_matches_the_upstream_exactly(http_proxy):
    direct = StdioServerParameters(command=PY, args=[TEST_UPSTREAM], cwd=REPO, env=base_env(AXIOM_MOCK_LATENCY_SEC="0"))
    async with Client(direct) as up, connect(http_proxy.url) as c:
        upstream_tools = {t.name: t for t in (await up.list_tools()).tools}
        proxied = {t.name: t for t in (await c.list_tools()).tools}
    assert set(proxied) == set(upstream_tools)  # admin tools are off in this config
    for name, t in upstream_tools.items():
        p = proxied[name]
        assert p.description == t.description, name
        assert p.input_schema == t.input_schema, name
        assert p.output_schema == t.output_schema, name
        assert p.annotations == t.annotations, name


async def test_upstream_tool_error_comes_back_as_error_result(http_proxy):
    async with connect(http_proxy.url, read_timeout=30) as c:
        r = await c.call_tool("failing_lookup", {"site": "faa.gov", "location": uid()})
        assert r.is_error and "upstream failure" in r.content[0].text
        assert cache_meta(r) is None


async def test_upstream_exception_comes_back_as_error_not_hang(http_proxy):
    from mcp.shared.exceptions import MCPError

    async with connect(http_proxy.url, read_timeout=30) as c:
        with pytest.raises(MCPError, match="upstream exploded"):
            await c.call_tool("raising_lookup", {"key": uid()})


async def test_unknown_tool_returns_clean_error(http_proxy):
    async with connect(http_proxy.url, read_timeout=30) as c:
        r = await c.call_tool("no_such_tool", {})
        assert r.is_error and "Unknown tool" in r.content[0].text
        # The session is still usable afterwards.
        assert "browser_lookup" in {t.name for t in (await c.list_tools()).tools}


async def test_admin_tools_are_hidden_and_refused_when_disabled(http_proxy):
    async with connect(http_proxy.url, read_timeout=30) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert not {"axiom_stats", "axiom_invalidate"} & names
        r = await c.call_tool("axiom_invalidate", {"tags": ["x"]})
        assert r.is_error and "Unknown tool" in r.content[0].text


async def test_stdio_proxy_caches_across_calls_in_one_session(config_path):
    args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
    async with connect(stdio_proxy_params(config_path), read_timeout=30) as c:
        before = (await counts(c)).get("flight_status", 0)
        await c.call_tool("flight_status", args)
        r = await c.call_tool("flight_status", args)
        assert cache_meta(r)["hit"]
        assert (await counts(c)).get("flight_status", 0) == before + 1
