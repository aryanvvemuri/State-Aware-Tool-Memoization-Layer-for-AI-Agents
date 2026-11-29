# Axiom benchmark against a real upstream (Playwright MCP)

- **Generated:** 2026-11-29 13:36:33 UTC
- **Machine:** Darwin arm64, Python 3.10.2, mcp 2.3.0
- **Upstream:** `@playwright/mcp@0.0.86` (headless Chrome, isolated profile), a real third-party MCP server.
  Every upstream execution is a real page load of a public web page over the network. No delay is injected.
- **Cached call:** one `browser_run_code_unsafe` call that opens a new tab, loads the URL, returns the page text and closes the tab.
  `browser_navigate` is deliberately not cached: it changes the browser's current page, so a cached
  answer would leave the session on a different page than the caller expects.
- Numbers depend on the network and the sites at the time of the run; rerun to reproduce.

## Per-page latency

First load and median of 3 warm reloads without the proxy; first call (miss) and median of 30 cache hits through the proxy (separate browser process, so its first load is cold too).

| Page | Direct, first load | Direct, warm reload | Proxy, miss | Proxy, cache hit | Hit vs miss |
| :--- | ---: | ---: | ---: | ---: | ---: |
| https://example.com/ | 1.01 s | 570.4 ms | 1.17 s | 2.7 ms | 433x |
| https://www.iana.org/help/example-domains | 765.3 ms | 605.6 ms | 761.8 ms | 2.9 ms | 265x |
| https://docs.python.org/3/library/asyncio.html | 669.8 ms | 620.1 ms | 695.1 ms | 2.6 ms | 266x |
| https://docs.python.org/3/library/json.html | 647.1 ms | 618.9 ms | 649.7 ms | 2.7 ms | 244x |
| https://docs.python.org/3/library/functools.html | 635.4 ms | 616.8 ms | 664.4 ms | 2.7 ms | 250x |
| https://en.wikipedia.org/wiki/Cache_(computing) | 789.0 ms | 635.0 ms | 724.2 ms | 2.6 ms | 281x |
| https://en.wikipedia.org/wiki/Memoization | 650.7 ms | 646.7 ms | 636.3 ms | 2.7 ms | 233x |
| https://en.wikipedia.org/wiki/Web_cache | 639.7 ms | 639.3 ms | 625.8 ms | 3.0 ms | 212x |
| https://developer.mozilla.org/en-US/docs/Web/HTTP/Caching | 722.9 ms | 630.0 ms | 720.9 ms | 2.6 ms | 274x |
| https://www.rfc-editor.org/rfc/rfc9111.html | 1.05 s | 718.6 ms | 900.0 ms | 2.8 ms | 321x |
| **Median of 10 pages** | 696.4 ms | 625.1 ms | 708.0 ms | 2.7 ms | **264x** |

Against a warm browser reload (the browser's own HTTP cache already populated), a cache hit is 233x faster (median 625.1 ms vs 2.7 ms).

## Coalesced fan-out

5 separate client sessions request the same uncached page (`https://docs.python.org/3/library/hashlib.html`) at the same moment.

| Concurrent sessions | Wall time | Upstream page loads | Same result to all |
| ---: | ---: | ---: | :---: |
| 5 | 647.4 ms | 1 | yes |

## Scripted multi-agent workload

4 agents run concurrently against a fresh proxy with an empty cache. Each reads 10 pages drawn from the 10-page pool with weights 1/rank (seed 7), so a few pages are popular.
**This is a scripted workload, not a recorded agent trace: the hit rate below is a property of that script's overlap and says nothing about any particular real agent.**

| Measure | Value |
| :--- | ---: |
| Page reads requested | 40 |
| Distinct pages requested | 8 |
| Upstream page loads | 8 |
| Served from cache | 27 |
| Coalesced onto an in-flight load | 5 |
| Page loads avoided | 32 of 40 (80%) |
| Wall time for all agents | 3.38 s |
| Sum of per-call latency seen by agents | 10.02 s |
