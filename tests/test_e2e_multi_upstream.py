"""Two upstreams behind one proxy: a stdio upstream ("air") and a streamable-HTTP upstream
("geo", `url` + `headers`, bearer-protected). Covers namespacing, routing, header forwarding,
`cache_read_only`, upstream-level default `scope`, and `annotate_hits: false`.

The HTTP upstream's counters are read directly from it (bypassing the proxy), because
`cache_read_only: true` legitimately makes its read-only `get_execution_counts` cacheable.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from mcp import Client

from tests.support.procs import HttpProxy, HttpUpstream, cache_meta, connect, counts, payload, stdio_upstream

UP_TOKEN = "upstream-secret-789"


@pytest.fixture(scope="module")
def geo():
    with HttpUpstream(token=UP_TOKEN) as up:
        yield up


@pytest.fixture(scope="module")
def proxy(geo, tmp_path_factory):
    cfg = {
        "mcpServers": {
            "air": stdio_upstream(flight_status={"cache": True}, echo_lookup={"cache": True}),
            "geo": {
                "url": geo.url,
                "headers": {"Authorization": f"Bearer {UP_TOKEN}"},
                "cache_read_only": True,
                "scope": "caller",
                "tools": {
                    "echo_lookup": {"cache": True},  # inherits upstream scope: caller
                    "flight_status": {"cache": True, "scope": "shared"},
                    "get_execution_counts": {"cache": False},
                },
            },
        },
        "axiom": {"annotate_hits": False},
    }
    p = HttpProxy(cfg, workdir=str(tmp_path_factory.mktemp("multi")), log_level="info").start()
    yield p
    p.stop()


def uid() -> str:
    return uuid.uuid4().hex[:8]


async def geo_counts(geo) -> dict:
    async with connect(geo.url, "direct", token=UP_TOKEN, read_timeout=15) as d:
        return await counts(d)


async def test_tools_are_namespaced_per_upstream(proxy, geo):
    async with connect(proxy.url, read_timeout=15) as c:
        names = {t.name for t in (await c.list_tools()).tools}
    assert "air__flight_status" in names and "geo__flight_status" in names
    assert "flight_status" not in names
    assert all(n.startswith(("air__", "geo__")) for n in names)


async def test_calls_route_to_the_named_upstream(proxy, geo):
    args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
    async with connect(proxy.url, read_timeout=15) as c:
        air_before = (await counts(c, "air__")).get("flight_status", 0)
        geo_before = (await geo_counts(geo)).get("flight_status", 0)
        r = await c.call_tool("air__flight_status", args)
        assert not r.is_error
        assert (await counts(c, "air__")).get("flight_status", 0) == air_before + 1
        assert (await geo_counts(geo)).get("flight_status", 0) == geo_before
        await c.call_tool("geo__flight_status", args)
        assert (await geo_counts(geo)).get("flight_status", 0) == geo_before + 1
        assert (await counts(c, "air__")).get("flight_status", 0) == air_before + 1


async def test_same_args_on_two_upstreams_do_not_share_an_entry(proxy, geo):
    args = {"key": f"k{uid()}"}
    async with connect(proxy.url, read_timeout=15) as c:
        air_before = (await counts(c, "air__")).get("echo_lookup", 0)
        geo_before = (await geo_counts(geo)).get("echo_lookup", 0)
        await c.call_tool("air__echo_lookup", args)
        await c.call_tool("geo__echo_lookup", args)
        assert (await counts(c, "air__")).get("echo_lookup", 0) == air_before + 1
        assert (await geo_counts(geo)).get("echo_lookup", 0) == geo_before + 1


async def test_http_upstream_caching_and_annotation_switch(proxy, geo):
    args = {"flight": f"DL{uid()}", "date": "2026-12-03"}
    async with connect(proxy.url, read_timeout=15) as c:
        before = (await geo_counts(geo)).get("flight_status", 0)
        r1 = await c.call_tool("geo__flight_status", args)
        r2 = await c.call_tool("geo__flight_status", args)
        assert payload(r1) == payload(r2)
        assert cache_meta(r2) is None  # annotate_hits: false -> results returned unchanged
        assert (await geo_counts(geo)).get("flight_status", 0) == before + 1


async def test_cache_read_only_upstream_auto_caches_read_only_tools(proxy, geo):
    args = {"key": uid()}
    async with connect(proxy.url, "alice", read_timeout=15) as c:
        before = (await geo_counts(geo)).get("ro_unpolicied", 0)
        await c.call_tool("geo__ro_unpolicied", args)
        await c.call_tool("geo__ro_unpolicied", args)
        assert (await geo_counts(geo)).get("ro_unpolicied", 0) == before + 1


async def test_cache_read_only_upstream_does_not_cache_tools_without_read_only_hint(proxy, geo):
    args = {"location": f"L{uid()}", "date": "2026-12-01", "status": "OPEN"}
    async with connect(proxy.url, read_timeout=15) as c:
        before = (await geo_counts(geo)).get("update_airspace_notice", 0)
        await c.call_tool("geo__update_airspace_notice", args)
        await c.call_tool("geo__update_airspace_notice", args)
        assert (await geo_counts(geo)).get("update_airspace_notice", 0) == before + 2


async def test_read_only_tool_on_untrusted_upstream_is_not_cached_and_logged_once(proxy):
    args = {"key": uid()}
    async with connect(proxy.url, read_timeout=15) as c:
        for _ in range(3):
            await c.list_tools()
        before = (await counts(c, "air__")).get("ro_unpolicied", 0)
        await c.call_tool("air__ro_unpolicied", args)
        await c.call_tool("air__ro_unpolicied", args)
        assert (await counts(c, "air__")).get("ro_unpolicied", 0) == before + 2
    lines = [ln for ln in proxy.log().splitlines() if "readOnlyHint but no cache policy" in ln]
    assert len(lines) == 1, lines
    assert "'air'" in lines[0] and "ro_unpolicied" in lines[0]


async def test_upstream_level_caller_scope_is_the_default_for_its_tools(proxy, geo):
    args = {"key": f"s{uid()}"}
    async with connect(proxy.url, "alice", read_timeout=15) as a, connect(proxy.url, "bob", read_timeout=15) as b:
        before = (await geo_counts(geo)).get("echo_lookup", 0)
        await a.call_tool("geo__echo_lookup", args)
        await b.call_tool("geo__echo_lookup", args)  # different caller: miss
        await a.call_tool("geo__echo_lookup", args)  # same caller: hit
        assert (await geo_counts(geo)).get("echo_lookup", 0) == before + 2
        await asyncio.gather(*(c.call_tool("geo__echo_lookup", {"key": args["key"] + "x"}) for c in (a, b, a, b)))
        assert (await geo_counts(geo)).get("echo_lookup", 0) == before + 4


async def test_tool_level_shared_scope_overrides_upstream_caller_default(proxy, geo):
    args = {"flight": f"SH{uid()}", "date": "2026-12-04"}
    async with connect(proxy.url, "alice", read_timeout=15) as a, connect(proxy.url, "bob", read_timeout=15) as b:
        before = (await geo_counts(geo)).get("flight_status", 0)
        await a.call_tool("geo__flight_status", args)
        await b.call_tool("geo__flight_status", args)
        assert (await geo_counts(geo)).get("flight_status", 0) == before + 1


async def test_http_upstream_without_its_headers_fails_startup(geo, tmp_path_factory):
    cfg = {"mcpServers": {"geo": {"url": geo.url}}}
    p = HttpProxy(cfg, workdir=str(tmp_path_factory.mktemp("noheaders")), log_level="warning")
    with pytest.raises(RuntimeError, match="exited during startup"):
        p.start(timeout=60)
    p.stop()
