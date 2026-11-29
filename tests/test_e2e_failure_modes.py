"""Failure modes through the running proxy process.

* fail-open: tests/support/faulty_proxy.py runs the real `axiom.server.main` with storage /
  embedding methods that raise while a fault file says so;
* embedding model unavailable (and AXIOM_REQUIRE_MODEL=1);
* an upstream that cannot start;
* an upstream that dies mid-session (no reconnect is implemented).
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
import uuid

import pytest
from mcp.shared.exceptions import MCPError

from tests.support.procs import (
    FAULTY_PROXY,
    PY,
    REPO,
    HttpProxy,
    base_env,
    cache_meta,
    connect,
    counts,
    default_tools,
    payload,
    stdio_upstream,
    write_config,
)


def uid() -> str:
    return uuid.uuid4().hex[:8]


async def executions(client, tool: str) -> int:
    return (await counts(client)).get(tool, 0)


# ---------------------------------------------------------------------------------------
# Fail-open inside the proxy process
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["memory", "sqlite"])
def faulty(request, tmp_path_factory):
    workdir = str(tmp_path_factory.mktemp(f"faulty-{request.param}"))
    fault_file = os.path.join(workdir, "faults")
    settings = {"admin_tools": True, "storage": request.param, "sqlite_path": os.path.join(workdir, "a.db")}
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}, "axiom": settings}
    p = HttpProxy(cfg, env={"AXIOM_TEST_FAULT_FILE": fault_file}, launcher=[PY, FAULTY_PROXY],
                  workdir=workdir, log_level="warning").start()
    p.fault_file = fault_file
    yield p
    p.stop()


def set_faults(p, *names: str) -> None:
    with open(p.fault_file, "w") as f:
        f.write(",".join(names))


@pytest.mark.parametrize("fault", ["lookup", "store", "embed"])
async def test_cache_fault_still_returns_the_upstream_result(faulty, fault):
    args = {"site": "faa.gov", "location": f"Boca {uid()}", "date": "2026-12-01", "query": "restrictions"}
    async with connect(faulty.url, read_timeout=20) as c:
        try:
            set_faults(faulty, fault)
            before = await executions(c, "browser_lookup")
            r1 = await c.call_tool("browser_lookup", args)
            r2 = await c.call_tool("browser_lookup", args)
            assert not r1.is_error and not r2.is_error
            assert payload(r1)["location"] == args["location"]
            assert cache_meta(r2) is None  # nothing could be served from the broken cache
            assert await executions(c, "browser_lookup") == before + 2
        finally:
            set_faults(faulty)
        # Faults cleared: the cache works again for a new key.
        args2 = dict(args, location=f"Boca {uid()}")
        await c.call_tool("browser_lookup", args2)
        r = await c.call_tool("browser_lookup", args2)
        assert cache_meta(r)["hit"]
        st = (await c.call_tool("axiom_stats", {})).structured_content
        assert st["cache_errors"] >= 1


async def test_invalidation_fault_does_not_fail_the_mutation(faulty):
    args = {"location": f"L{uid()}", "date": "2026-12-01", "status": "CLOSED"}
    async with connect(faulty.url, read_timeout=20) as c:
        try:
            set_faults(faulty, "tombstone")
            r = await c.call_tool("update_airspace_notice", args)
            assert not r.is_error and payload(r)["updated"] is True
        finally:
            set_faults(faulty)


async def test_cache_fault_during_coalesced_batch_still_serves_every_caller(faulty):
    args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
    async with connect(faulty.url, "a", read_timeout=20) as a, connect(faulty.url, "b", read_timeout=20) as b:
        try:
            set_faults(faulty, "store")
            before = await executions(a, "flight_status")
            rs = await asyncio.gather(*(c.call_tool("flight_status", args) for c in (a, b, a, b)))
            assert all(not r.is_error for r in rs)
            assert await executions(a, "flight_status") == before + 1
        finally:
            set_faults(faulty)


# ---------------------------------------------------------------------------------------
# Embedding model unavailable
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def no_model(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}, "axiom": {"admin_tools": True}}
    p = HttpProxy(cfg, env={"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model"},
                  workdir=str(tmp_path_factory.mktemp("nomodel")), log_level="warning").start()
    yield p
    p.stop()


async def test_model_unavailable_logs_one_warning_and_reports_fallback(no_model):
    async with connect(no_model.url, read_timeout=20) as c:
        # Exercise the semantic path a few times; the warning must still appear once.
        for i in range(3):
            await c.call_tool("browser_lookup", {"site": "faa.gov", "location": f"x{i}{uid()}", "date": "2026-12-01", "query": "q"})
        st = (await c.call_tool("axiom_stats", {})).structured_content
    assert st["embedding"]["backend"] == "fallback"
    assert "nonexistent" in (st["embedding"]["load_error"] or "")
    assert no_model.get_json("/health")["embedding_backend"] == "fallback"
    warnings = [ln for ln in no_model.log().splitlines() if "could not be loaded" in ln]
    assert len(warnings) == 1, warnings
    assert "WARNING" in warnings[0]


async def test_model_unavailable_semantic_args_match_exactly(no_model):
    base = {"site": "faa.gov", "location": f"Boca {uid()}", "date": "2026-12-01",
            "query": "Find FAA flight restrictions near Boca Chica"}
    async with connect(no_model.url, read_timeout=20) as c:
        before = await executions(c, "browser_lookup")
        await c.call_tool("browser_lookup", base)
        same = await c.call_tool("browser_lookup", dict(base, query="  find FAA flight   restrictions near BOCA chica "))
        assert cache_meta(same)["hit"] and cache_meta(same)["match"] == "exact_text"
        para = await c.call_tool("browser_lookup", dict(base, query="Are there FAA airspace restrictions around Boca Chica?"))
        assert cache_meta(para) is None
        assert await executions(c, "browser_lookup") == before + 2


def _run_proxy_to_exit(cfg, env, timeout=60):
    path = write_config(cfg)
    return subprocess.run(
        [PY, "-m", "axiom.server", "--config", path, "--transport", "http", "--port", "0", "--log-level", "warning"],
        cwd=REPO, env=base_env(**env), capture_output=True, text=True, timeout=timeout,
    )


def test_require_model_makes_startup_fail_when_model_is_unavailable():
    cfg = {"mcpServers": {"air": stdio_upstream()}}
    r = _run_proxy_to_exit(cfg, {"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model", "AXIOM_REQUIRE_MODEL": "1"})
    assert r.returncode != 0
    assert "AXIOM_REQUIRE_MODEL=1" in r.stderr and "failed to load" in r.stderr


def test_upstream_that_cannot_start_gives_clear_startup_error():
    cfg = {"mcpServers": {"broken": {"command": "/nonexistent/axiom-upstream-binary", "args": []}}}
    t0 = time.time()
    r = _run_proxy_to_exit(cfg, {"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model"})
    assert r.returncode != 0
    assert time.time() - t0 < 60
    assert "/nonexistent/axiom-upstream-binary" in r.stderr or "No such file" in r.stderr, r.stderr[-2000:]


def test_invalid_config_is_rejected_with_a_clear_message():
    cfg = {"mcpServers": {"bad": {"command": "x", "url": "http://127.0.0.1:1/mcp"}}}
    r = _run_proxy_to_exit(cfg, {})
    assert r.returncode != 0 and "exactly one of 'command'" in r.stderr


# ---------------------------------------------------------------------------------------
# Upstream dies mid-session
# ---------------------------------------------------------------------------------------


@pytest.fixture
def fragile(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(flight_status={"cache": True}, echo_lookup={"cache": True})}}
    p = HttpProxy(cfg, env={"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model"},
                  workdir=str(tmp_path_factory.mktemp("fragile")), log_level="warning").start()
    yield p
    p.stop()


async def _bounded(coro, limit: float):
    """Await `coro`; return ('ok', result) / ('error', exc) / ('hang', None) after `limit` s."""
    try:
        return "ok", await asyncio.wait_for(coro, limit)
    except asyncio.TimeoutError:
        return "hang", None
    except Exception as exc:  # noqa: BLE001
        return "error", exc


async def test_calls_after_upstream_death_fail_cleanly_and_cached_entries_still_serve(fragile):
    cached = {"flight": "UA1", "date": "2026-12-01"}
    async with connect(fragile.url, read_timeout=60) as c:
        await c.call_tool("flight_status", cached)
        kind, _ = await _bounded(c.call_tool("crash_upstream", {}), 15)
        assert kind != "hang", "call that killed the upstream never returned"
        kind, res = await _bounded(c.call_tool("echo_lookup", {"key": uid()}), 15)
        assert kind != "hang", "call to a dead upstream hung instead of failing"
        assert kind == "error" or res.is_error, res
        # A hit never touches the upstream, so it still works.
        kind, res = await _bounded(c.call_tool("flight_status", cached), 15)
        assert kind == "ok" and cache_meta(res)["hit"]


async def test_health_reports_degraded_after_upstream_death(fragile):
    async with connect(fragile.url, read_timeout=60) as c:
        await _bounded(c.call_tool("crash_upstream", {}), 15)
        await _bounded(c.call_tool("echo_lookup", {"key": uid()}), 15)
    h = fragile.get_json("/health")
    assert h["status"] != "ok" and h["upstreams"]["air"] is False


async def test_upstream_dying_during_coalesced_call_fails_all_waiters_without_hang(fragile):
    async with connect(fragile.url, "a", read_timeout=60) as a, connect(fragile.url, "b", read_timeout=60) as b:
        outcomes = await asyncio.gather(
            _bounded(a.call_tool("slow_then_crash", {}), 20),
            _bounded(b.call_tool("slow_then_crash", {}), 20),
        )
    kinds = [k for k, _ in outcomes]
    assert "hang" not in kinds, outcomes
    for kind, res in outcomes:
        assert kind == "error" or res.is_error, res


async def test_hung_upstream_call_times_out_for_every_coalesced_caller_and_is_not_cached(tmp_path_factory):
    # The upstream takes 2 s per call; the proxy gives up after 0.3 s.
    up = stdio_upstream(latency=2.0, flight_status={"cache": True})
    up["call_timeout_seconds"] = 0.3
    p = HttpProxy({"mcpServers": {"air": up}}, env={"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model"},
                  workdir=str(tmp_path_factory.mktemp("slow")), log_level="warning").start()
    try:
        args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
        async with connect(p.url, "a", read_timeout=60) as a, connect(p.url, "b", read_timeout=60) as b:
            t0 = time.perf_counter()
            outcomes = await asyncio.gather(
                _bounded(a.call_tool("flight_status", args), 10), _bounded(b.call_tool("flight_status", args), 10)
            )
            assert time.perf_counter() - t0 < 1.5, "callers waited for the slow upstream instead of timing out"
            for kind, res in outcomes:
                assert kind == "error" or (kind == "ok" and res.is_error), (kind, res)
            # Nothing was cached and the in-flight key was cleared: the next call fails the same way.
            kind, res = await _bounded(a.call_tool("flight_status", args), 10)
            assert kind == "error" or (kind == "ok" and res.is_error), (kind, res)
    finally:
        p.stop()
