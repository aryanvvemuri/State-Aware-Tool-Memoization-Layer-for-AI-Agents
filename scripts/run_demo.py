"""End-to-end demo of the Axiom caching MCP proxy.

Every step goes through the official MCP client (`mcp.Client`) to the proxy process
(`python -m axiom.server`), which forwards to a real upstream MCP server process
(`scripts/mock_upstream_server.py`, injected latency). Upstream execution counts are read
from the upstream itself (its `get_execution_counts` tool, forwarded uncached), so
"served from cache" and "one upstream execution" are checked, not assumed.

  1. Miss, then a paraphrased query with the same state args from another agent hits.
  2. Same kind of wording, different date: miss (new upstream execution).
  3. A mutating tool invalidates the entry; the next call re-executes and sees new data.
  4. N concurrent identical calls from separate client sessions: one upstream execution.
  5. Tool errors are never cached.
  6. The same proxy over stdio: ping, list_tools, call_tool, cache hit.

Exits non-zero if any check fails.

    python scripts/run_demo.py          # 8 s upstream latency
    python scripts/run_demo.py --fast   # 2 s upstream latency
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from _harness import (  # noqa: E402
    agent,
    cache_meta,
    execution_counts,
    http_proxy,
    make_config,
    stdio_proxy_params,
    timed_call,
    write_config,
)

warnings.filterwarnings("ignore", message="ping is removed")

FAILURES: list = []


def banner(title: str) -> None:
    print("\n" + "=" * 76)
    print(f"  {title}")
    print("=" * 76)


def check(cond: bool, label: str) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    if not cond:
        FAILURES.append(label)


def describe(r, ms: float) -> str:
    m = cache_meta(r)
    if m:
        sim = f", similarity {m['similarity']}" if m.get("similarity") is not None else ""
        return f"{ms:,.1f} ms  CACHE HIT ({m['match']}{sim})"
    return f"{ms:,.1f} ms  upstream result (cache miss)" + ("  [isError]" if r.is_error else "")


BASE = {"site": "faa.gov", "location": "Boca Chica"}
Q_A = "Find FAA restrictions around Boca Chica for September 4"
Q_B = "Are there FAA airspace restrictions around Boca Chica for September 4?"
Q_C = "Find FAA restrictions around Boca Chica for September 5"


async def run(latency: float, n_concurrent: int) -> None:
    cfg_path = write_config(make_config(latency))
    log_path = os.path.join(os.path.dirname(cfg_path), "axiom-demo-proxy.log")
    banner("Axiom caching MCP proxy - end-to-end demo")
    print(f"  upstream: scripts/mock_upstream_server.py (real MCP server, injected latency {latency:g} s)")
    print("  proxy:    python -m axiom.server --transport http  (separate process)")
    print("  agents:   official mcp.Client sessions, one per agent")

    async with http_proxy(cfg_path, log_path=log_path) as url:
        async with agent(url, "observer") as obs:
            tools = await obs.list_tools()
            print(f"  tools/list through proxy: {[t.name for t in tools.tools]}")

            # -- 1 ---------------------------------------------------------------------------
            banner("Demo 1 - miss, then a paraphrase from another agent hits")
            async with agent(url, "research-bot") as a:
                r, ms = await timed_call(a, "browser_lookup", {**BASE, "date": "2026-09-04", "query": Q_A})
                print(f"  research-bot: \"{Q_A}\"\n    -> {describe(r, ms)}")
                check(cache_meta(r) is None and not r.is_error, "first call is forwarded to the upstream")
            async with agent(url, "ops-bot") as b:
                r2, ms2 = await timed_call(b, "browser_lookup", {**BASE, "location": "boca chica ", "date": "2026-09-04", "query": Q_B})
                print(f"  ops-bot:      \"{Q_B}\" (location 'boca chica ')\n    -> {describe(r2, ms2)}")
                check(cache_meta(r2) is not None, "paraphrased query with same state args is a cache hit")
                check(r2.structured_content == r.structured_content, "hit returns the upstream result unchanged")
            c1 = await execution_counts(obs)
            check(c1.get("browser_lookup") == 1, f"upstream executed browser_lookup once (count={c1.get('browser_lookup')})")
            if ms2 > 0:
                print(f"  latency: {ms:,.1f} ms uncached vs {ms2:,.1f} ms cached ({ms / ms2:,.0f}x, single sample)")

            # -- 2 ---------------------------------------------------------------------------
            banner("Demo 2 - near-identical wording, different date: must miss")
            async with agent(url, "planner-bot") as c:
                r3, ms3 = await timed_call(c, "browser_lookup", {**BASE, "date": "2026-09-05", "query": Q_C})
                print(f"  planner-bot: \"{Q_C}\" (date 2026-09-05)\n    -> {describe(r3, ms3)}")
                check(cache_meta(r3) is None, "different date is a miss (state args hash differs)")
                check((r3.structured_content or {}).get("result", {}).get("date") == "2026-09-05", "result is for Sept 5, not Sept 4")
            c2 = await execution_counts(obs)
            check(c2.get("browser_lookup") == 2, f"upstream executed again (count={c2.get('browser_lookup')})")

            # -- 3 ---------------------------------------------------------------------------
            banner("Demo 3 - a mutating tool invalidates; next call re-executes")
            async with agent(url, "ops-bot") as b:
                u, ums = await timed_call(b, "update_airspace_notice", {"location": "Boca Chica", "date": "2026-09-04", "status": "TFR lifted"})
                print(f"  ops-bot: update_airspace_notice(Boca Chica, 2026-09-04, 'TFR lifted') -> {describe(u, ums)}")
                r4, ms4 = await timed_call(b, "browser_lookup", {**BASE, "date": "2026-09-04", "query": Q_B})
                print(f"  ops-bot: repeat \"{Q_B}\"\n    -> {describe(r4, ms4)}")
                check(cache_meta(r4) is None, "entry was invalidated: call forwarded to upstream")
                notice = (r4.structured_content or {}).get("result", {}).get("operator_notice")
                check(notice == "TFR lifted", f"fresh result reflects the update (operator_notice={notice!r})")
                r5, ms5 = await timed_call(b, "browser_lookup", {**BASE, "date": "2026-09-04", "query": Q_A})
                print(f"  ops-bot: \"{Q_A}\" again -> {describe(r5, ms5)}")
                check(cache_meta(r5) is not None, "re-populated entry is served from cache")
            c3 = await execution_counts(obs)
            check(c3.get("browser_lookup") == 3, f"exactly one re-execution after invalidation (count={c3.get('browser_lookup')})")

            # -- 4 ---------------------------------------------------------------------------
            banner(f"Demo 4 - {n_concurrent} concurrent identical calls from separate sessions")
            before = (await execution_counts(obs)).get("browser_lookup", 0)
            names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
            async with contextlib.AsyncExitStack() as stack:
                # Open every session first so the calls themselves start together.
                clients = [
                    await stack.enter_async_context(agent(url, f"{names[i % len(names)]}-bot-{i}"))
                    for i in range(n_concurrent)
                ]
                args = {**BASE, "date": "2026-09-18", "query": "Check FAA flight restrictions near Boca Chica on September 18"}
                t0 = time.perf_counter()
                results = await asyncio.gather(*(timed_call(cl, "browser_lookup", args) for cl in clients))
                wall = (time.perf_counter() - t0) * 1000.0
            for i, (r, ms) in enumerate(results):
                print(f"  session {i}: {describe(r, ms)}  (leader or coalesced follower)")
            after = (await execution_counts(obs)).get("browser_lookup", 0)
            print(f"  wall time for all {n_concurrent}: {wall:,.1f} ms; upstream executions: {after - before}")
            check(after - before == 1, f"{n_concurrent} concurrent callers caused exactly 1 upstream execution")
            check(len({str(r.structured_content) for r, _ in results}) == 1, "all callers received the same result")

            # -- 5 ---------------------------------------------------------------------------
            banner("Demo 5 - tool errors are never cached")
            async with agent(url, "research-bot") as a:
                e1, ems1 = await timed_call(a, "failing_lookup", {"site": "faa.gov", "location": "Boca Chica"})
                e2, ems2 = await timed_call(a, "failing_lookup", {"site": "faa.gov", "location": "Boca Chica"})
                print(f"  failing_lookup #1 -> {describe(e1, ems1)}\n  failing_lookup #2 -> {describe(e2, ems2)}")
                check(e1.is_error and e2.is_error, "upstream isError results are returned as errors")
            c5 = await execution_counts(obs)
            check(c5.get("failing_lookup") == 2, f"both calls reached the upstream (count={c5.get('failing_lookup')})")

    # -- 6 -------------------------------------------------------------------------------
    banner("Demo 6 - the same proxy over stdio")
    async with agent(stdio_proxy_params(cfg_path), "stdio-agent", mode="legacy") as s:
        await s.send_ping()
        check(True, "initialize + ping over stdio")
        names = [t.name for t in (await s.list_tools()).tools]
        check("browser_lookup" in names, f"list_tools over stdio shows upstream tools ({len(names)} tools)")
        f1, fms1 = await timed_call(s, "flight_status", {"flight": "DL402", "date": "2026-09-04"})
        f2, fms2 = await timed_call(s, "flight_status", {"flight": "DL402", "date": "September 4, 2026"})
        print(f"  flight_status DL402 2026-09-04 -> {describe(f1, fms1)}\n  flight_status DL402 'September 4, 2026' -> {describe(f2, fms2)}")
        cs = await execution_counts(s)
        check(cache_meta(f2) is not None and cs.get("flight_status") == 1, "second call served from cache over stdio")

    os.unlink(cfg_path)
    banner("Summary")
    if FAILURES:
        print(f"  {len(FAILURES)} check(s) FAILED:")
        for f in FAILURES:
            print(f"   - {f}")
    else:
        print("  all checks passed")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true", help="2 s upstream latency instead of 8 s")
    p.add_argument("--latency", type=float, default=None, help="upstream latency in seconds")
    p.add_argument("--concurrency", type=int, default=5)
    a = p.parse_args()
    latency = a.latency if a.latency is not None else (2.0 if a.fast else 8.0)
    asyncio.run(run(latency, a.concurrency))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
