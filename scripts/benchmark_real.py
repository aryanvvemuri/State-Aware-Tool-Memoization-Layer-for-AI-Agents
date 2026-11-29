"""Benchmark of the Axiom proxy in front of a REAL upstream: the Playwright MCP server.

Every upstream execution here is a real headless-Chrome page load of a public web page;
nothing is mocked and no delay is injected. Needs Node (npx), Chrome and network access,
so it is not part of the pytest suite.

What is cached, and why not `browser_navigate`: Playwright MCP is a stateful browser
session. `browser_navigate` changes the current page and returns a reference to a snapshot
file, so serving it from a cache would leave the browser on a different page than the
caller believes. The benchmark therefore caches a self-contained page read instead: one
`browser_run_code_unsafe` call that opens a new tab, loads the URL, returns the page text
and closes the tab. That call depends on nothing but its arguments.

Writes benchmark_real_report.md in the repo root.

    python scripts/benchmark_real.py
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import os
import platform
import random
import statistics
import sys
import tempfile
import time
import urllib.request
from importlib.metadata import version as pkg_version
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from mcp import StdioServerParameters  # noqa: E402

from _harness import REPO, agent, cache_meta, http_proxy, timed_call, write_config  # noqa: E402

PLAYWRIGHT_MCP = "@playwright/mcp@0.0.86"
TOOL = "browser_run_code_unsafe"
REPORT = os.path.join(REPO, "benchmark_real_report.md")
HITS_PER_URL = 30
WARM_RELOADS = 3
FANOUT = 5
AGENTS = 4
READS_PER_AGENT = 10
SEED = 7

URLS = [
    "https://example.com/",
    "https://www.iana.org/help/example-domains",
    "https://docs.python.org/3/library/asyncio.html",
    "https://docs.python.org/3/library/json.html",
    "https://docs.python.org/3/library/functools.html",
    "https://en.wikipedia.org/wiki/Cache_(computing)",
    "https://en.wikipedia.org/wiki/Memoization",
    "https://en.wikipedia.org/wiki/Web_cache",
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Caching",
    "https://www.rfc-editor.org/rfc/rfc9111.html",
]
FANOUT_URL = "https://docs.python.org/3/library/hashlib.html"

READ_PAGE = """async (page) => {
  const p = await page.context().newPage();
  try {
    await p.goto(%s, { waitUntil: 'load' });
    const text = await p.locator('body').innerText();
    return { url: p.url(), title: await p.title(), chars: text.length, text: text.slice(0, 4000) };
  } finally { await p.close(); }
}"""


def read_args(url: str) -> Dict[str, Any]:
    return {"code": READ_PAGE % json.dumps(url)}


def upstream_cmd(out_dir: str) -> Tuple[str, List[str]]:
    extra = os.getenv("AXIOM_PLAYWRIGHT_EXTRA_ARGS", "").split()  # e.g. "--no-sandbox" on CI runners
    return "npx", ["-y", PLAYWRIGHT_MCP, "--headless", "--isolated", "--output-dir", out_dir, *extra]


def proxy_config(out_dir: str) -> Dict[str, Any]:
    command, args = upstream_cmd(out_dir)
    return {
        "mcpServers": {
            "browser": {
                "command": command,
                "args": args,
                "tools": {TOOL: {"cache": True, "ttl_seconds": 600}},
            }
        },
        "axiom": {"storage": "memory"},
    }


def stats(mcp_url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(mcp_url.rsplit("/", 1)[0] + "/stats", timeout=10) as r:
        return json.load(r)


def ok(result: Any) -> bool:
    return not result.is_error


def text_of(result: Any) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


def med(xs: List[float]) -> float:
    return statistics.median(xs)


def ms(x: float) -> str:
    return f"{x / 1000:.2f} s" if x >= 1000 else f"{x:.1f} ms"


async def direct_baseline(out_dir: str) -> Dict[str, Dict[str, float]]:
    """Client -> Playwright MCP with no proxy: first load of each URL, then warm reloads
    (the browser's own HTTP cache is warm by then)."""
    command, args = upstream_cmd(out_dir)
    rows: Dict[str, Dict[str, float]] = {}
    async with agent(StdioServerParameters(command=command, args=args), "direct") as c:
        for url in URLS:
            r, first = await timed_call(c, TOOL, read_args(url))
            assert ok(r), (url, text_of(r)[:300])
            warm = []
            for _ in range(WARM_RELOADS):
                r, t = await timed_call(c, TOOL, read_args(url))
                assert ok(r), url
                warm.append(t)
            rows[url] = {"first": first, "warm": med(warm)}
            print(f"  direct  {url}: first {ms(first)}, warm reload {ms(med(warm))}")
    return rows


async def through_proxy(url: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    rows: Dict[str, Dict[str, float]] = {}
    async with agent(url, "bench") as c:
        for u in URLS:
            r0, miss = await timed_call(c, TOOL, read_args(u))
            assert ok(r0) and cache_meta(r0) is None, (u, text_of(r0)[:300])
            hits = []
            for _ in range(HITS_PER_URL):
                r, t = await timed_call(c, TOOL, read_args(u))
                assert cache_meta(r) is not None, f"expected a cache hit for {u}"
                assert text_of(r) == text_of(r0), "cached result differs from the upstream result"
                hits.append(t)
            rows[u] = {"miss": miss, "hit": med(hits), "hit_p95": sorted(hits)[int(0.95 * len(hits)) - 1]}
            print(f"  proxy   {u}: miss {ms(miss)}, hit {ms(med(hits))}")
    s = stats(url)
    assert s["upstream_executions"] == len(URLS), s
    return rows, s


async def fanout(url: str) -> Dict[str, Any]:
    before = stats(url)["upstream_executions"]
    async with contextlib.AsyncExitStack() as stack:
        clients = [await stack.enter_async_context(agent(url, f"agent-{i}")) for i in range(FANOUT)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*(timed_call(c, TOOL, read_args(FANOUT_URL)) for c in clients))
        wall = (time.perf_counter() - t0) * 1000.0
    assert all(ok(r) for r, _ in results)
    executions = stats(url)["upstream_executions"] - before
    same = len({text_of(r) for r, _ in results}) == 1
    print(f"  fan-out {FANOUT} sessions: wall {ms(wall)}, upstream executions {executions}")
    return {"wall": wall, "executions": executions, "same": same}


async def workload(url: str) -> Dict[str, Any]:
    """Scripted multi-agent workload: each agent reads READS_PER_AGENT pages drawn from the
    pool with a skew toward a few popular pages (weights 1/rank), agents run concurrently."""
    rng = random.Random(SEED)
    weights = [1.0 / (i + 1) for i in range(len(URLS))]
    plans = [rng.choices(URLS, weights=weights, k=READS_PER_AGENT) for _ in range(AGENTS)]
    before = stats(url)

    async def run(i: int, plan: List[str]) -> Tuple[float, int]:
        total, hits = 0.0, 0
        async with agent(url, f"research-{i}") as c:
            for u in plan:
                r, t = await timed_call(c, TOOL, read_args(u))
                assert ok(r), (u, text_of(r)[:300])
                total += t
                hits += cache_meta(r) is not None
        return total, hits

    t0 = time.perf_counter()
    out = await asyncio.gather(*(run(i, p) for i, p in enumerate(plans)))
    wall = (time.perf_counter() - t0) * 1000.0
    after = stats(url)
    calls = AGENTS * READS_PER_AGENT
    executions = after["upstream_executions"] - before["upstream_executions"]
    coalesced = after["single_flight_collapsed"] - before["single_flight_collapsed"]
    res = {
        "calls": calls,
        "distinct": len({u for p in plans for u in p}),
        "executions": executions,
        "hits": sum(h for _, h in out),
        "coalesced": coalesced,
        "wall": wall,
        "agent_time": sum(t for t, _ in out),
    }
    print(f"  workload: {calls} calls, {executions} upstream executions, {res['hits']} hits, {coalesced} coalesced")
    return res


async def main() -> None:
    out_dir = tempfile.mkdtemp(prefix="axiom-pw-")
    print("Direct to Playwright MCP (no proxy)")
    direct = await direct_baseline(out_dir)

    cfg = write_config(proxy_config(out_dir))
    print("Through Axiom (fresh browser process)")
    async with http_proxy(cfg) as url:
        proxied, _ = await through_proxy(url)
        fan = await fanout(url)
    print("Scripted multi-agent workload (fresh proxy and browser, empty cache)")
    async with http_proxy(cfg) as url:
        work = await workload(url)
    os.unlink(cfg)

    miss_med = med([r["miss"] for r in proxied.values()])
    hit_med = med([r["hit"] for r in proxied.values()])
    direct_first = med([r["first"] for r in direct.values()])
    direct_warm = med([r["warm"] for r in direct.values()])
    avoided = work["calls"] - work["executions"]

    lines = [
        "# Axiom benchmark against a real upstream (Playwright MCP)",
        "",
        f"- **Generated:** {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC",
        f"- **Machine:** {platform.system()} {platform.machine()}, Python {platform.python_version()}, mcp {pkg_version('mcp')}",
        f"- **Upstream:** `{PLAYWRIGHT_MCP}` (headless Chrome, isolated profile), a real third-party MCP server.",
        "  Every upstream execution is a real page load of a public web page over the network. No delay is injected.",
        f"- **Cached call:** one `{TOOL}` call that opens a new tab, loads the URL, returns the page text and closes the tab.",
        "  `browser_navigate` is deliberately not cached: it changes the browser's current page, so a cached",
        "  answer would leave the session on a different page than the caller expects.",
        "- Numbers depend on the network and the sites at the time of the run; rerun to reproduce.",
        "",
        "## Per-page latency",
        "",
        f"First load and median of {WARM_RELOADS} warm reloads without the proxy; first call (miss) and median of "
        f"{HITS_PER_URL} cache hits through the proxy (separate browser process, so its first load is cold too).",
        "",
        "| Page | Direct, first load | Direct, warm reload | Proxy, miss | Proxy, cache hit | Hit vs miss |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for u in URLS:
        d, p = direct[u], proxied[u]
        lines.append(
            f"| {u} | {ms(d['first'])} | {ms(d['warm'])} | {ms(p['miss'])} | {ms(p['hit'])} | {p['miss'] / p['hit']:,.0f}x |"
        )
    lines += [
        f"| **Median of {len(URLS)} pages** | {ms(direct_first)} | {ms(direct_warm)} | {ms(miss_med)} | {ms(hit_med)} | "
        f"**{miss_med / hit_med:,.0f}x** |",
        "",
        f"Against a warm browser reload (the browser's own HTTP cache already populated), a cache hit is "
        f"{direct_warm / hit_med:,.0f}x faster (median {ms(direct_warm)} vs {ms(hit_med)}).",
        "",
        "## Coalesced fan-out",
        "",
        f"{FANOUT} separate client sessions request the same uncached page (`{FANOUT_URL}`) at the same moment.",
        "",
        "| Concurrent sessions | Wall time | Upstream page loads | Same result to all |",
        "| ---: | ---: | ---: | :---: |",
        f"| {FANOUT} | {ms(fan['wall'])} | {fan['executions']} | {'yes' if fan['same'] else 'NO'} |",
        "",
        "## Scripted multi-agent workload",
        "",
        f"{AGENTS} agents run concurrently against a fresh proxy with an empty cache. Each reads {READS_PER_AGENT} pages "
        f"drawn from the {len(URLS)}-page pool with weights 1/rank (seed {SEED}), so a few pages are popular.",
        "**This is a scripted workload, not a recorded agent trace: the hit rate below is a property of that "
        "script's overlap and says nothing about any particular real agent.**",
        "",
        "| Measure | Value |",
        "| :--- | ---: |",
        f"| Page reads requested | {work['calls']} |",
        f"| Distinct pages requested | {work['distinct']} |",
        f"| Upstream page loads | {work['executions']} |",
        f"| Served from cache | {work['hits']} |",
        f"| Coalesced onto an in-flight load | {work['coalesced']} |",
        f"| Page loads avoided | {avoided} of {work['calls']} ({avoided / work['calls'] * 100:.0f}%) |",
        f"| Wall time for all agents | {ms(work['wall'])} |",
        f"| Sum of per-call latency seen by agents | {ms(work['agent_time'])} |",
        "",
    ]
    with open(REPORT, "w") as f:
        f.write("\n".join(lines))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    asyncio.run(main())
