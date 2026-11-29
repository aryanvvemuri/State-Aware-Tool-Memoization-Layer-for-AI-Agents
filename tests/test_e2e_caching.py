"""End-to-end caching behavior: official MCP client -> proxy process -> test upstream process.

Every "upstream was / was not called" assertion reads the upstream's own execution
counter (`get_execution_counts`, which runs inside the upstream and is not cached).
The whole module runs once per storage backend (in-memory and SQLite).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import uuid

import pytest

from tests.support.procs import HttpProxy, cache_meta, connect, counts, default_tools, payload, stdio_upstream


@pytest.fixture(scope="module", params=["memory", "sqlite"])
def proxy(request, tmp_path_factory):
    workdir = str(tmp_path_factory.mktemp(f"proxy-{request.param}"))
    settings = {"admin_tools": True, "storage": request.param}
    if request.param == "sqlite":
        settings["sqlite_path"] = os.path.join(workdir, "axiom.db")
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}, "axiom": settings}
    p = HttpProxy(cfg, workdir=workdir).start()
    p.storage = request.param
    yield p
    p.stop()


def uid() -> str:
    return uuid.uuid4().hex[:8]


async def executions(client, tool: str) -> int:
    return (await counts(client)).get(tool, 0)


def lookup_args(**over):
    args = {"site": "faa.gov", "location": "Boca Chica", "date": "2026-12-01", "query": "FAA restrictions near Boca Chica"}
    args.update(over)
    return args


# ---------------------------------------------------------------------------------------
# Hits and misses
# ---------------------------------------------------------------------------------------


async def test_identical_call_twice_executes_upstream_once_and_returns_identical_result(proxy):
    async with connect(proxy.url, "agent-a") as c:
        args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
        before = await executions(c, "flight_status")
        r1 = await c.call_tool("flight_status", args)
        r2 = await c.call_tool("flight_status", args)
        assert await executions(c, "flight_status") == before + 1
        assert not r1.is_error and not r2.is_error
        assert payload(r1) == payload(r2)
        assert [x.model_dump() for x in r1.content] == [x.model_dump() for x in r2.content]
        assert cache_meta(r1) is None
        assert cache_meta(r2)["hit"] is True and cache_meta(r2)["match"] == "exact_args"


async def test_state_args_differing_only_in_formatting_share_one_entry(proxy):
    loc = f"Boca Chica {uid()}"
    first = {"site": "https://www.FAA.gov/", "location": loc, "date": "December 1, 2026", "query": "FAA restrictions"}
    variants = [
        {"query": "FAA restrictions", "date": "2026-12-01", "location": loc.upper(), "site": "faa.gov"},
        {"site": "http://faa.gov", "location": f"  {loc.lower()}   ", "date": "12/01/2026", "query": "FAA restrictions"},
        {"date": "Dec 1 2026", "query": "faa   RESTRICTIONS ", "site": "www.faa.gov", "location": loc.replace(" ", "  ")},
    ]
    async with connect(proxy.url) as c:
        before = await executions(c, "browser_lookup")
        r0 = await c.call_tool("browser_lookup", first)
        for v in variants:
            r = await c.call_tool("browser_lookup", v)
            assert cache_meta(r) is not None and cache_meta(r)["hit"], v
            assert payload(r) == payload(r0)
        assert await executions(c, "browser_lookup") == before + 1


async def test_argument_key_order_does_not_change_the_entry(proxy):
    k = uid()
    async with connect(proxy.url) as c:
        before = await executions(c, "flight_status")
        await c.call_tool("flight_status", {"flight": f"DL{k}", "date": "2026-12-02"})
        r = await c.call_tool("flight_status", {"date": "2026-12-02", "flight": f"DL{k}"})
        assert cache_meta(r)["hit"]
        assert await executions(c, "flight_status") == before + 1


@pytest.mark.parametrize(
    "change",
    [{"date": "2026-12-02"}, {"location": "Starbase"}, {"site": "notams.faa.gov"}],
    ids=["date", "location", "site"],
)
async def test_changed_state_arg_misses_even_with_identical_query(proxy, change):
    base = lookup_args(location=f"Boca Chica {uid()}")
    changed = dict(base, **change)
    if "location" in change:
        changed["location"] = f"{change['location']} {uid()}"
    async with connect(proxy.url) as c:
        before = await executions(c, "browser_lookup")
        r1 = await c.call_tool("browser_lookup", base)
        r2 = await c.call_tool("browser_lookup", changed)
        assert cache_meta(r2) is None
        assert await executions(c, "browser_lookup") == before + 2
        for k in change:
            assert payload(r2)[k] == changed[k]
        assert payload(r1) != payload(r2)


async def test_changed_id_arg_misses(proxy):
    async with connect(proxy.url) as c:
        a, b = f"id-{uid()}", f"id-{uid()}"
        before = await executions(c, "echo_lookup")
        await c.call_tool("echo_lookup", {"key": a})
        r = await c.call_tool("echo_lookup", {"key": b})
        assert payload(r)["key"] == b
        assert await executions(c, "echo_lookup") == before + 2


async def _require_model(c):
    st = await c.call_tool("axiom_stats", {})
    emb = st.structured_content["embedding"]
    if emb["backend"] != "model":
        pytest.skip(f"embedding model unavailable in the proxy: {emb.get('load_error')}")


@pytest.mark.model
async def test_paraphrased_query_with_identical_state_args_hits_with_real_model(proxy):
    async with connect(proxy.url) as c:
        await _require_model(c)
        base = lookup_args(location=f"Boca Chica {uid()}", query="Find FAA flight restrictions near Boca Chica for December 1")
        para = dict(base, query="Are there FAA airspace restrictions around Boca Chica for December 1?")
        before = await executions(c, "browser_lookup")
        r1 = await c.call_tool("browser_lookup", base)
        r2 = await c.call_tool("browser_lookup", para)
        meta = cache_meta(r2)
        assert meta is not None and meta["match"] == "semantic" and meta["similarity"] >= 0.75
        assert payload(r2) == payload(r1)
        assert await executions(c, "browser_lookup") == before + 1


@pytest.mark.model
async def test_different_intent_query_with_identical_state_args_misses_with_real_model(proxy):
    async with connect(proxy.url) as c:
        await _require_model(c)
        base = lookup_args(location=f"Boca Chica {uid()}", query="Find FAA flight restrictions near Boca Chica")
        other = dict(base, query="What is the stock price of Tesla today?")
        before = await executions(c, "browser_lookup")
        await c.call_tool("browser_lookup", base)
        r2 = await c.call_tool("browser_lookup", other)
        assert cache_meta(r2) is None
        assert await executions(c, "browser_lookup") == before + 2


async def test_tool_without_cache_policy_is_forwarded_every_time(proxy):
    async with connect(proxy.url) as c:
        k = uid()
        before = await executions(c, "ro_unpolicied")
        for _ in range(3):
            r = await c.call_tool("ro_unpolicied", {"key": k})
            assert cache_meta(r) is None
        assert await executions(c, "ro_unpolicied") == before + 3


async def test_mutating_tool_is_not_cached_under_default_policy(proxy):
    async with connect(proxy.url) as c:
        args = {"location": f"Loc {uid()}", "date": "2026-12-01", "status": "OPEN"}
        before = await executions(c, "update_airspace_notice")
        r1 = await c.call_tool("update_airspace_notice", args)
        r2 = await c.call_tool("update_airspace_notice", args)
        assert payload(r2)["revision"] == payload(r1)["revision"] + 1
        assert await executions(c, "update_airspace_notice") == before + 2


async def test_error_result_is_never_cached_and_later_success_is_served(proxy):
    async with connect(proxy.url) as c:
        k = uid()
        before = await executions(c, "flaky_lookup")
        r1 = await c.call_tool("flaky_lookup", {"key": k})
        assert r1.is_error
        r2 = await c.call_tool("flaky_lookup", {"key": k})
        assert not r2.is_error and payload(r2)["attempt"] == 2
        r3 = await c.call_tool("flaky_lookup", {"key": k})
        assert cache_meta(r3)["hit"] and payload(r3) == payload(r2)
        assert await executions(c, "flaky_lookup") == before + 2


async def test_always_failing_tool_is_executed_every_time(proxy):
    async with connect(proxy.url) as c:
        args = {"site": "faa.gov", "location": f"L{uid()}"}
        before = await executions(c, "failing_lookup")
        for _ in range(3):
            r = await c.call_tool("failing_lookup", args)
            assert r.is_error and "upstream failure" in r.content[0].text
        assert await executions(c, "failing_lookup") == before + 3


async def test_entry_past_its_ttl_is_not_served(proxy):
    async with connect(proxy.url) as c:
        k = uid()
        before = await executions(c, "ttl_lookup")
        await c.call_tool("ttl_lookup", {"key": k})
        r2 = await c.call_tool("ttl_lookup", {"key": k})
        assert cache_meta(r2)["hit"]
        await asyncio.sleep(1.2)  # the policy TTL is 1 s (the smallest the config allows)
        r3 = await c.call_tool("ttl_lookup", {"key": k})
        assert cache_meta(r3) is None
        assert payload(r3)["exec_no"] > payload(r2)["exec_no"]
        assert await executions(c, "ttl_lookup") == before + 2


# ---------------------------------------------------------------------------------------
# Invalidation
# ---------------------------------------------------------------------------------------


async def test_mutating_tool_tombstones_tagged_entries_and_spares_unrelated_ones(proxy):
    loc_a, loc_b = f"Boca Chica {uid()}", f"Starbase {uid()}"
    a = lookup_args(location=loc_a)
    b = lookup_args(location=loc_b)
    async with connect(proxy.url) as c:
        before = await executions(c, "browser_lookup")
        ra = await c.call_tool("browser_lookup", a)
        await c.call_tool("browser_lookup", b)
        assert ra.structured_content["result"]["operator_notice"] is None
        # Invalidate with differently formatted args: tag values are always normalized.
        up = await c.call_tool(
            "update_airspace_notice", {"location": f"  {loc_a.upper()} ", "date": "December 1, 2026", "status": "CLOSED"}
        )
        assert not up.is_error
        ra2 = await c.call_tool("browser_lookup", a)
        rb2 = await c.call_tool("browser_lookup", b)
        assert cache_meta(ra2) is None, "tagged entry was served after invalidation"
        assert cache_meta(rb2) is not None and cache_meta(rb2)["hit"], "unrelated entry was invalidated"
        assert await executions(c, "browser_lookup") == before + 3


async def test_failed_mutation_does_not_invalidate(proxy):
    # update_airspace_notice requires `status`; calling it without one is an upstream error.
    a = lookup_args(location=f"Boca Chica {uid()}")
    async with connect(proxy.url) as c:
        await c.call_tool("browser_lookup", a)
        bad = await c.call_tool("update_airspace_notice", {"location": a["location"], "date": a["date"]})
        assert bad.is_error
        r = await c.call_tool("browser_lookup", a)
        assert cache_meta(r)["hit"]


async def test_read_in_flight_during_mutation_is_not_cached_as_fresh(proxy):
    loc = f"Boca Chica {uid()}"
    args = {"location": loc, "date": "2026-12-01"}
    async with connect(proxy.url, "reader") as reader, connect(proxy.url, "writer") as writer:
        before = await executions(writer, "snapshot_notice")
        read = asyncio.ensure_future(reader.call_tool("snapshot_notice", args))
        # Synchronize on the upstream counter: the read has started executing upstream.
        for _ in range(200):
            if await executions(writer, "snapshot_notice") == before + 1:
                break
            await asyncio.sleep(0.01)
        else:
            pytest.fail("read never reached the upstream")
        up = await writer.call_tool("update_airspace_notice", dict(args, status="CLOSED"))
        assert not up.is_error
        first = await read
        assert payload(first)["operator_notice"] is None  # correct for when it was read
        after = await reader.call_tool("snapshot_notice", args)
        assert payload(after)["operator_notice"] == "CLOSED", "stale pre-mutation result served from cache"


# ---------------------------------------------------------------------------------------
# Normalization correctness (default policy)
# ---------------------------------------------------------------------------------------


async def test_case_sensitive_ids_do_not_collide_under_default_policy(proxy):
    k = uid()
    async with connect(proxy.url) as c:
        await c.call_tool("echo_lookup", {"key": f"AbC{k}"})
        r = await c.call_tool("echo_lookup", {"key": f"abc{k}"})
        assert payload(r)["key"] == f"abc{k}"


async def test_distinct_paths_do_not_collide_under_default_policy(proxy):
    k = uid()
    async with connect(proxy.url) as c:
        await c.call_tool("echo_lookup", {"key": f"/data/{k}/My  Report.txt"})
        r = await c.call_tool("echo_lookup", {"key": f"/data/{k}/my report.txt"})
        assert payload(r)["key"] == f"/data/{k}/my report.txt"


async def test_urls_differing_in_path_case_do_not_collide_under_default_policy(proxy):
    k = uid()
    async with connect(proxy.url) as c:
        await c.call_tool("echo_lookup", {"key": f"https://example.com/{k}/File"})
        r = await c.call_tool("echo_lookup", {"key": f"http://example.com/{k}/file/"})
        assert payload(r)["key"] == f"http://example.com/{k}/file/"


async def test_case_variants_are_separate_entries_and_each_is_served_its_own_result(proxy):
    k = uid()
    async with connect(proxy.url) as c:
        before = await executions(c, "echo_lookup_raw")
        await c.call_tool("echo_lookup_raw", {"key": f"AbC{k}"})
        r = await c.call_tool("echo_lookup_raw", {"key": f"abc{k}"})
        assert payload(r)["key"] == f"abc{k}"
        r3 = await c.call_tool("echo_lookup_raw", {"key": f"AbC{k}"})
        assert cache_meta(r3)["hit"] and payload(r3)["key"] == f"AbC{k}"
        assert await executions(c, "echo_lookup_raw") == before + 2


async def test_large_integer_ids_do_not_collide(proxy):
    # Snowflake-style 61-bit IDs: base and base + 1 are distinct integers that round to the
    # same float64 (spacing at 2**60 is 256), so any int -> float step merges them.
    async with connect(proxy.url) as c:
        base = 2**60 + int(uid(), 16) * 1024
        await c.call_tool("number_lookup", {"n": base})
        r = await c.call_tool("number_lookup", {"n": base + 1})
        assert payload(r)["n"] == base + 1


async def test_month_only_date_does_not_collide_with_a_specific_day(proxy):
    today = dt.date.today()
    flight = f"AA{uid()}"
    month = dt.date(today.year, today.month, 1).strftime("%B %Y")
    specific = today.strftime("%Y-%m-%d")
    async with connect(proxy.url) as c:
        await c.call_tool("flight_status", {"flight": flight, "date": month})
        r = await c.call_tool("flight_status", {"flight": flight, "date": specific})
        assert payload(r)["date"] == specific


async def test_year_less_date_does_not_collide_with_explicit_past_date(proxy):
    year = dt.date.today().year
    flight = f"BA{uid()}"
    async with connect(proxy.url) as c:
        await c.call_tool("flight_status", {"flight": flight, "date": f"{year}-01-05"})
        r = await c.call_tool("flight_status", {"flight": flight, "date": "Jan 5"})
        assert payload(r)["date"] == "Jan 5"


# ---------------------------------------------------------------------------------------
# Hit annotation and admin tools
# ---------------------------------------------------------------------------------------


async def test_hit_annotation_reports_match_and_age_only_on_hits(proxy):
    async with connect(proxy.url) as c:
        k = uid()
        r1 = await c.call_tool("echo_lookup", {"key": k})
        r2 = await c.call_tool("echo_lookup", {"key": k})
        assert cache_meta(r1) is None
        m = cache_meta(r2)
        assert m["hit"] is True and m["match"] == "exact_args" and m["age_seconds"] >= 0


async def test_admin_stats_tool_reports_records_and_backend(proxy):
    async with connect(proxy.url) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {"axiom_stats", "axiom_invalidate"} <= names
        await c.call_tool("echo_lookup", {"key": uid()})
        st = await c.call_tool("axiom_stats", {})
        assert not st.is_error
        sc = st.structured_content
        assert sc["records"] >= 1
        assert sc["embedding"]["backend"] in ("model", "fallback")
        assert sc["upstreams"]["air"]["connected"] is True
        assert sc["upstream_executions"] >= 1


async def test_admin_invalidate_tool_tombstones_by_tag(proxy):
    loc = f"Boca Chica {uid()}"
    a = lookup_args(location=loc)
    async with connect(proxy.url) as c:
        before = await executions(c, "browser_lookup")
        await c.call_tool("browser_lookup", a)
        # Stored tags are rendered from canonical args (lower-case location, ISO date).
        res = await c.call_tool("axiom_invalidate", {"tags": [f"airspace:{loc.lower()}:2026-12-01"]})
        assert not res.is_error and res.structured_content["purged_count"] == 1
        r = await c.call_tool("browser_lookup", a)
        assert cache_meta(r) is None
        assert await executions(c, "browser_lookup") == before + 2


async def test_admin_invalidate_rejects_malformed_arguments(proxy):
    async with connect(proxy.url) as c:
        r = await c.call_tool("axiom_invalidate", {"tags": "not-a-list"})
        assert r.is_error


# ---------------------------------------------------------------------------------------
# SQLite persistence across proxy restarts
# ---------------------------------------------------------------------------------------


async def test_sqlite_entries_survive_a_proxy_restart(tmp_path):
    db = str(tmp_path / "persist.db")
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())},
           "axiom": {"storage": "sqlite", "sqlite_path": db}}
    args = {"flight": f"UA{uid()}", "date": "2026-12-01"}
    env = {"AXIOM_EMBEDDING_MODEL": "/nonexistent/axiom-test-model"}
    with HttpProxy(cfg, env=env, workdir=str(tmp_path / "a"), log_level="warning") as p1:
        async with connect(p1.url) as c:
            r1 = await c.call_tool("flight_status", args)
    with HttpProxy(cfg, env=env, workdir=str(tmp_path / "b"), log_level="warning") as p2:
        async with connect(p2.url) as c:
            r2 = await c.call_tool("flight_status", args)
            assert cache_meta(r2)["hit"] and payload(r2) == payload(r1)
            # Fresh upstream process: it never executed flight_status.
            assert await executions(c, "flight_status") == 0
