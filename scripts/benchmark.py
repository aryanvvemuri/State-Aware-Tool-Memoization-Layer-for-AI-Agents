"""End-to-end latency benchmark for the Axiom caching MCP proxy.

Every measurement is an official MCP client (`mcp.Client`) call. "Through proxy" means
client -> `python -m axiom.server` (separate process, streamable HTTP unless noted) ->
`scripts/mock_upstream_server.py` (separate process, stdio). The upstream is a LOCAL MOCK
MCP server with an INJECTED delay (`AXIOM_MOCK_LATENCY_SEC`); its latency stands in for a
slow browser/API tool and is not a measurement of any real service.

Writes benchmark_report.md in the repo root.

    python scripts/benchmark.py                 # 8 s injected upstream latency
    python scripts/benchmark.py --latency 2     # faster run
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import os
import platform
import statistics
import sys
import time
import warnings
from importlib.metadata import version as pkg_version
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from mcp import StdioServerParameters  # noqa: E402

from _harness import (  # noqa: E402
    MOCK_UPSTREAM,
    REPO,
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

BASE = {"site": "faa.gov", "location": "Boca Chica"}
Q_WARM = "Find FAA restrictions around Boca Chica for September 4"
Q_REPEAT = "Are there FAA airspace restrictions around Boca Chica for September 4?"
NOVEL_PARAPHRASES = [
    "Are there any FAA flight restrictions near Boca Chica on September 4?",
    "FAA airspace restrictions around Boca Chica for September 4",
    "Look up FAA flight restrictions around Boca Chica for September 4",
    "What FAA restrictions apply around Boca Chica on September 4?",
    "Check FAA restrictions near Boca Chica for September 4",
    "Show FAA airspace limits around Boca Chica for September 4",
    "Find FAA flight restrictions in the Boca Chica area for September 4",
    "Get the FAA restrictions for Boca Chica airspace on September 4",
]


def pct(xs: List[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def fmt_ms(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.1f} ms"


async def bench_direct(latency: float, n: int) -> List[float]:
    """Client -> mock upstream directly (no proxy), for the proxy-overhead comparison."""
    params = StdioServerParameters(
        command=sys.executable, args=[MOCK_UPSTREAM], env={"AXIOM_MOCK_LATENCY_SEC": str(latency)}
    )
    out = []
    async with agent(params, "direct-bench") as c:
        for i in range(n):
            _, ms = await timed_call(c, "browser_lookup", {**BASE, "date": f"2026-10-{i + 1:02d}", "query": Q_WARM})
            out.append(ms)
    return out


async def bench_http(url: str, uncached_n: int, hit_n: int, fanouts: List[int]) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    async with agent(url, "bench-observer") as obs, agent(url, "bench-agent") as c:
        # Uncached (cache miss) latency through the proxy: distinct dates -> distinct keys.
        miss = []
        for i in range(uncached_n):
            r, ms = await timed_call(c, "browser_lookup", {**BASE, "date": f"2026-11-{i + 1:02d}", "query": Q_WARM})
            assert cache_meta(r) is None, "expected a miss"
            miss.append(ms)
        res["miss"] = miss

        # Exact-args tool: warm once, then repeated hits.
        fs = {"flight": "DL402", "date": "2026-09-04"}
        r, ms = await timed_call(c, "flight_status", fs)
        res["exact_warm"] = ms
        hits = []
        for _ in range(hit_n):
            r, ms = await timed_call(c, "flight_status", fs)
            assert cache_meta(r) is not None, "expected an exact-args hit"
            hits.append(ms)
        res["exact_hits"] = hits

        # Semantic tool: warm with one wording, hit with a paraphrase repeatedly.
        sem = {**BASE, "date": "2026-09-04"}
        await timed_call(c, "browser_lookup", {**sem, "query": Q_WARM})
        rep = []
        sims = set()
        for _ in range(hit_n):
            r, ms = await timed_call(c, "browser_lookup", {**sem, "query": Q_REPEAT})
            m = cache_meta(r)
            assert m is not None, "expected a semantic hit"
            sims.add(m["similarity"])
            rep.append(ms)
        res["sem_repeat_hits"] = rep
        res["sem_repeat_similarity"] = sorted(sims)

        # First-seen paraphrases: the proxy has to embed new text on each call.
        novel_hit, novel_miss = [], []
        novel_sims = []
        for q in NOVEL_PARAPHRASES:
            before = (await execution_counts(obs)).get("browser_lookup", 0)
            r, ms = await timed_call(c, "browser_lookup", {**sem, "query": q})
            m = cache_meta(r)
            if m is not None:
                novel_hit.append(ms)
                novel_sims.append(m["similarity"])
            else:
                novel_miss.append(ms)
                # A miss writes a new entry; that is fine, later paraphrases may match either.
            after = (await execution_counts(obs)).get("browser_lookup", 0)
            assert (after - before) == (0 if m is not None else 1)
        res["sem_novel_hits"] = novel_hit
        res["sem_novel_misses"] = len(novel_miss)
        res["sem_novel_sims"] = novel_sims

        # Coalesced fan-out: N separate client sessions, identical new call, fired together.
        res["fanout"] = []
        for i, n in enumerate(fanouts):
            before = (await execution_counts(obs)).get("browser_lookup", 0)
            async with contextlib.AsyncExitStack() as stack:
                clients = [await stack.enter_async_context(agent(url, f"fan-{n}-{k}")) for k in range(n)]
                args = {**BASE, "date": f"2026-12-{i + 1:02d}", "query": Q_WARM}
                t0 = time.perf_counter()
                outs = await asyncio.gather(*(timed_call(cl, "browser_lookup", args) for cl in clients))
                wall = (time.perf_counter() - t0) * 1000.0
            after = (await execution_counts(obs)).get("browser_lookup", 0)
            same = len({str(r.structured_content) for r, _ in outs}) == 1
            res["fanout"].append(
                {"n": n, "wall_ms": wall, "upstream_execs": after - before, "same_result": same,
                 "max_caller_ms": max(ms for _, ms in outs)}
            )
    return res


async def bench_stdio(config_path: str, hit_n: int) -> Tuple[float, List[float]]:
    async with agent(stdio_proxy_params(config_path), "stdio-bench", mode="legacy") as c:
        fs = {"flight": "UA100", "date": "2026-09-04"}
        _, warm = await timed_call(c, "flight_status", fs)
        hits = []
        for _ in range(hit_n):
            r, ms = await timed_call(c, "flight_status", fs)
            assert cache_meta(r) is not None
            hits.append(ms)
    return warm, hits


def write_report(path: str, latency: float, args: argparse.Namespace, direct: List[float], h: Dict[str, Any],
                 stdio_warm: float, stdio_hits: List[float], cmd: str) -> str:
    miss_med = statistics.median(h["miss"])
    direct_med = statistics.median(direct)
    ex_med = statistics.median(h["exact_hits"])
    rep_med = statistics.median(h["sem_repeat_hits"])
    st_med = statistics.median(stdio_hits)
    lines = []
    w = lines.append
    w("# Axiom Proxy Benchmark Report\n")
    w(f"- **Generated:** {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    w(f"- **Command:** `{cmd}`")
    w(f"- **Host:** {platform.system()} {platform.release()} {platform.machine()}, Python {platform.python_version()}, "
      f"mcp {pkg_version('mcp')}")
    w(f"- **Upstream:** `scripts/mock_upstream_server.py`, a **local mock MCP server with an injected delay of "
      f"{latency:g} s per tool execution** (`AXIOM_MOCK_LATENCY_SEC`). It stands in for a slow browser/API tool; "
      "these numbers do not measure any real external service.")
    w("- **Path measured:** official `mcp.Client` -> Axiom proxy process (`python -m axiom.server`, streamable HTTP "
      "on 127.0.0.1 unless noted) -> mock upstream process (stdio). Client-observed wall time per `call_tool`.")
    w("")
    w("## Latency\n")
    w("| Scenario | Samples | Median | p95 | Notes |")
    w("| :--- | ---: | ---: | ---: | :--- |")
    w(f"| Direct to upstream (no proxy, stdio) | {len(direct)} | {fmt_ms(direct_med)} | {fmt_ms(pct(direct, .95))} | baseline |")
    w(f"| Through proxy, cache miss | {len(h['miss'])} | {fmt_ms(miss_med)} | {fmt_ms(pct(h['miss'], .95))} | "
      f"proxy overhead vs direct: {miss_med - direct_med:+.1f} ms (median) |")
    w(f"| Through proxy, cache hit, exact-args tool (`flight_status`) | {len(h['exact_hits'])} | {fmt_ms(ex_med)} | "
      f"{fmt_ms(pct(h['exact_hits'], .95))} | hash index only, no embedding |")
    w(f"| Through proxy, cache hit, paraphrased `query` (repeated text) | {len(h['sem_repeat_hits'])} | {fmt_ms(rep_med)} | "
      f"{fmt_ms(pct(h['sem_repeat_hits'], .95))} | similarity {h['sem_repeat_similarity']}; query embedding served from the proxy's LRU after the first call |")
    if h["sem_novel_hits"]:
        nv = h["sem_novel_hits"]
        w(f"| Through proxy, cache hit, first-seen paraphrase | {len(nv)} | {fmt_ms(statistics.median(nv))} | "
          f"{fmt_ms(pct(nv, .95))} | new text embedded on each call; {len(nv)}/{len(NOVEL_PARAPHRASES)} paraphrases hit "
          f"(similarities {min(h['sem_novel_sims']):.3f}-{max(h['sem_novel_sims']):.3f}), {h['sem_novel_misses']} missed (below threshold, forwarded) |")
    else:
        w(f"| Through proxy, first-seen paraphrase | 0 | - | - | none of {len(NOVEL_PARAPHRASES)} paraphrases hit |")
    w(f"| Through proxy over **stdio**, cache hit, exact-args tool | {len(stdio_hits)} | {fmt_ms(st_med)} | "
      f"{fmt_ms(pct(stdio_hits, .95))} | first (miss) call {fmt_ms(stdio_warm)} |")
    w("")
    w("Speed-up of a cache hit over an uncached call through the proxy (ratio of medians):\n")
    w(f"- exact-args hit: {fmt_ms(miss_med)} / {fmt_ms(ex_med)} = **{miss_med / ex_med:,.0f}x**")
    w(f"- paraphrased-query hit: {fmt_ms(miss_med)} / {fmt_ms(rep_med)} = **{miss_med / rep_med:,.0f}x**")
    w("")
    w("## Coalesced fan-out (single-flight)\n")
    w("N separate client sessions are opened first, then all send the identical `browser_lookup` call (a key not "
      "yet cached) at the same moment.\n")
    w("| Concurrent sessions | Wall time (all N) | Slowest caller | Upstream executions | Executions avoided | Same result to all |")
    w("| ---: | ---: | ---: | ---: | ---: | :---: |")
    for f in h["fanout"]:
        w(f"| {f['n']} | {fmt_ms(f['wall_ms'])} | {fmt_ms(f['max_caller_ms'])} | {f['upstream_execs']} | "
          f"{f['n'] - f['upstream_execs']} | {'yes' if f['same_result'] else 'NO'} |")
    w("")
    w("Without coalescing each of the N callers would trigger its own upstream execution (N x "
      f"{latency:g} s of upstream work); with it the upstream runs once and every caller waits for that one execution.")
    w("")
    text = "\n".join(lines) + "\n"
    with open(path, "w") as fh:
        fh.write(text)
    return text


async def main_async(args: argparse.Namespace) -> None:
    latency = args.latency
    cfg_path = write_config(make_config(latency))
    log_path = os.path.join(os.path.dirname(cfg_path), "axiom-bench-proxy.log")
    print(f"[bench] upstream injected latency {latency:g}s; direct baseline...", flush=True)
    direct = await bench_direct(latency, args.uncached)
    print("[bench] through proxy (HTTP)...", flush=True)
    async with http_proxy(cfg_path, log_path=log_path) as url:
        h = await bench_http(url, args.uncached, args.hits, args.fanout)
    print("[bench] through proxy (stdio)...", flush=True)
    stdio_warm, stdio_hits = await bench_stdio(cfg_path, args.hits)
    os.unlink(cfg_path)
    cmd = "python scripts/benchmark.py " + " ".join(sys.argv[1:])
    report = write_report(os.path.join(REPO, "benchmark_report.md"), latency, args, direct, h, stdio_warm, stdio_hits, cmd.strip())
    print(report)
    bad = [f for f in h["fanout"] if f["upstream_execs"] != 1 or not f["same_result"]]
    if bad:
        print(f"[bench] FAIL: fan-out did not coalesce to one execution: {bad}")
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--latency", type=float, default=8.0, help="injected upstream latency, seconds (default 8)")
    p.add_argument("--uncached", type=int, default=3, help="uncached samples (each costs one upstream latency)")
    p.add_argument("--hits", type=int, default=50, help="cache-hit samples per scenario")
    p.add_argument("--fanout", type=int, nargs="+", default=[5, 10])
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
