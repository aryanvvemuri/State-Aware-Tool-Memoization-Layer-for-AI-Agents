"""Single-flight coalescing through the running proxy (HTTP, separate client sessions).

Set AXIOM_TEST_REPEAT=N to run every test in this module N times (flake hunting).
Every client call carries a read timeout so a hang fails the test instead of the suite.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import AsyncExitStack

import pytest

from mcp.shared.exceptions import MCPError

from tests.support.procs import LATENCY, HttpProxy, cache_meta, connect, counts, default_tools, payload, stdio_upstream

REPEAT = int(os.getenv("AXIOM_TEST_REPEAT", "1"))
N = 6
CALL_TIMEOUT = 20.0


@pytest.fixture(scope="module")
def proxy(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}, "axiom": {"admin_tools": True}}
    p = HttpProxy(cfg, workdir=str(tmp_path_factory.mktemp("coalesce")), log_level="warning").start()
    yield p
    p.stop()


@pytest.fixture(params=range(REPEAT), ids=lambda i: f"run{i}")
def run(request):
    return request.param


def uid() -> str:
    return uuid.uuid4().hex[:8]


async def sessions(stack: AsyncExitStack, url: str, n: int, prefix: str = "agent"):
    return [await stack.enter_async_context(connect(url, f"{prefix}-{i}", read_timeout=CALL_TIMEOUT)) for i in range(n)]


async def executions(client, tool: str) -> int:
    return (await counts(client)).get(tool, 0)


async def test_concurrent_identical_calls_from_separate_sessions_execute_upstream_once(proxy, run):
    args = {"site": "faa.gov", "location": f"Boca {uid()}", "date": "2026-12-01", "query": "FAA restrictions"}
    async with AsyncExitStack() as stack:
        clients = await sessions(stack, proxy.url, N)
        # Warm the embedding model (first encode on a fresh proxy is slow) with unrelated args,
        # so the timed batch measures coalescing, not model warm-up.
        await clients[0].call_tool("browser_lookup", dict(args, location=f"warm {uid()}"))
        before = await executions(clients[0], "browser_lookup")
        t0 = time.perf_counter()
        results = await asyncio.gather(*(c.call_tool("browser_lookup", args) for c in clients))
        wall = time.perf_counter() - t0
        assert await executions(clients[0], "browser_lookup") == before + 1
        assert all(not r.is_error for r in results)
        assert len({repr(payload(r)) for r in results}) == 1
        # One upstream delay, not N of them (N sequential executions would take N * LATENCY).
        assert LATENCY * 0.9 <= wall < LATENCY * 3, wall


async def test_concurrent_identical_calls_within_one_session_execute_upstream_once(proxy, run):
    args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
    async with connect(proxy.url, "solo", read_timeout=CALL_TIMEOUT) as c:
        before = await executions(c, "flight_status")
        results = await asyncio.gather(*(c.call_tool("flight_status", args) for _ in range(N)))
        assert await executions(c, "flight_status") == before + 1
        assert len({repr(payload(r)) for r in results}) == 1


async def test_concurrent_calls_with_different_state_args_are_not_coalesced(proxy, run):
    k = uid()
    async with AsyncExitStack() as stack:
        clients = await sessions(stack, proxy.url, N)
        before = await executions(clients[0], "flight_status")
        results = await asyncio.gather(
            *(c.call_tool("flight_status", {"flight": f"F{k}{i}", "date": "2026-12-01"}) for i, c in enumerate(clients))
        )
        assert await executions(clients[0], "flight_status") == before + N
        assert [payload(r)["flight"] for r in results] == [f"F{k}{i}".upper() for i in range(N)]


async def test_leader_exception_reaches_every_waiter_and_clears_the_flight(proxy, run):
    """The upstream answers with a JSON-RPC error (an exception in the proxy, not isError)."""
    args = {"key": uid()}
    async with AsyncExitStack() as stack:
        clients = await sessions(stack, proxy.url, N)
        before = await executions(clients[0], "raising_lookup")
        outcomes = await asyncio.gather(*(c.call_tool("raising_lookup", args) for c in clients), return_exceptions=True)
        assert await executions(clients[0], "raising_lookup") == before + 1
        for o in outcomes:
            if isinstance(o, BaseException):
                assert isinstance(o, MCPError) and "upstream exploded" in str(o), repr(o)
            else:
                assert o.is_error, o  # an error result is also acceptable; a success is not
        # The in-flight key was cleared and nothing was cached: the next call executes again.
        again = await asyncio.gather(clients[0].call_tool("raising_lookup", args), return_exceptions=True)
        assert isinstance(again[0], MCPError) or again[0].is_error
        assert await executions(clients[0], "raising_lookup") == before + 2


async def test_leader_error_result_reaches_every_waiter_then_next_batch_executes_again(proxy, run):
    """First coalesced batch fails (isError) for everyone and is not cached; the next batch
    executes once more, succeeds, and that success is what later calls see."""
    args = {"key": uid()}
    async with AsyncExitStack() as stack:
        clients = await sessions(stack, proxy.url, N)
        before = await executions(clients[0], "flaky_lookup")
        first = await asyncio.gather(*(c.call_tool("flaky_lookup", args) for c in clients))
        assert all(r.is_error for r in first), "a waiter did not receive the leader's error result"
        assert await executions(clients[0], "flaky_lookup") == before + 1
        second = await asyncio.gather(*(c.call_tool("flaky_lookup", args) for c in clients))
        assert all(not r.is_error for r in second)
        assert len({repr(payload(r)) for r in second}) == 1
        assert await executions(clients[0], "flaky_lookup") == before + 2
        third = await clients[0].call_tool("flaky_lookup", args)
        assert cache_meta(third)["hit"]
