# Axiom: State-Aware Tool Memoization Layer for AI Agents

[![CI](https://github.com/aryanvvemuri/State-Aware-Tool-Memoization-Layer-for-AI-Agents/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanvvemuri/State-Aware-Tool-Memoization-Layer-for-AI-Agents/actions/workflows/ci.yml)

Axiom is a **caching MCP proxy**. It sits between MCP clients (agents) and one or more upstream
MCP servers, forwards their tools unchanged, and intercepts `tools/call` to:

- **serve repeated calls from cache**, keyed by a canonical hash of the exact arguments and
  optionally widened by SentenceTransformers similarity on free-text arguments;
- **coalesce concurrent identical calls** from any number of agents into one upstream execution;
- **invalidate by tag** when a mutating tool succeeds;
- **fail open**: any cache error forwards the call as if Axiom were not there.

Agents need no prompt changes or special tools: point the MCP client at Axiom instead of the
upstream server.

```text
agents ── stdio / HTTP ──▶ Axiom ──▶ upstream MCP servers
                            tools/list → forwarded
                            tools/call → not cacheable → forward
                                         cacheable → arg hash + cosine ≥ 0.75
                                           hit  → cached result
                                           miss → single-flight → upstream → store
```

## Why hash + semantic, not semantic alone

Embedding similarity cannot tell "September 4" from "September 5" or `ch_12345` from `ch_99999`.
Axiom only consults similarity among records whose argument hash is already identical, so a
paraphrased query can match but a different date or ID never can.

## Results

Numbers are copied from the report files, which the scripts in this repo generate.

**Calibration** (`calibration_report.md`; 20 equivalent, 20 near-miss and 20 unrelated hand-written pairs, `all-MiniLM-L6-v2`):

| Metric at threshold 0.75 | Value |
| :--- | ---: |
| TPR on equivalent paraphrases | 90.0% |
| FPR on unrelated pairs | 0.0% |
| Near-miss false positives, naive semantic-only matching | 12/20 (60.0%) |
| Near-miss false positives, hybrid (arg hash + semantic) | 0/20 (0.0%) |

18 of the 20 near-miss pairs differ in a hashed argument; the other 2 have no structured
arguments and fell below the threshold on similarity alone (0.705 and 0.742).

**Mock upstream** (`benchmark_report.md`, macOS arm64). The upstream is a local mock MCP server
with an injected 8 s delay standing in for a slow tool; it does not measure a real service.

| Scenario | Samples | Median | p95 |
| :--- | ---: | ---: | ---: |
| Direct to upstream, no proxy | 3 | 8.01 s | 8.03 s |
| Through proxy, cache miss | 3 | 8.01 s | 8.14 s |
| Through proxy (HTTP), cache hit, exact-args tool | 50 | 2.2 ms | 3.4 ms |
| Through proxy (HTTP), cache hit, paraphrased query (embedding cached) | 50 | 2.2 ms | 3.1 ms |
| Through proxy (HTTP), cache hit, first-seen paraphrase (embedding computed) | 8 | 7.5 ms | 9.8 ms |
| Through proxy (stdio), cache hit, exact-args tool | 50 | 0.8 ms | 1.0 ms |

| Coalesced fan-out (separate client sessions, identical uncached call) | Wall time | Upstream executions |
| :--- | ---: | ---: |
| 5 concurrent sessions | 8.03 s | 1 |
| 10 concurrent sessions | 8.04 s | 1 |

A cache hit cuts the call from 8.01 s to 2.2 ms (~3,600x); coalescing keeps N simultaneous
identical calls to one upstream execution.

**Real upstream** (`benchmark_real_report.md`, macOS arm64). The same proxy in front of the
Playwright MCP server: every upstream execution is a real headless-Chrome page load, with no
injected delay.

| Real page reads through Playwright MCP | Result |
| :--- | ---: |
| Uncached page read through proxy, median of 10 pages | 708.0 ms |
| Cache hit, median of 10 pages (30 hits each) | 2.7 ms |
| Speed-up of a hit over a miss (ratio of medians) | 264x |
| 5 concurrent sessions, same uncached page: upstream page loads | 1 |
| Scripted 4-agent workload, 40 page reads: page loads avoided | 32 of 40 (80%) |

The speed-up is smaller than the mock's because a real page load takes about 0.7 s, not 8 s;
hit latency is the same. The 80% reflects the scripted workload's overlap, not a recorded agent
trace. The benchmark caches a self-contained read (open tab, load, return text, close) rather
than `browser_navigate`, which changes browser state and is not safe to cache.

## Quick start

```bash
git clone https://github.com/aryanvvemuri/State-Aware-Tool-Memoization-Layer-for-AI-Agents.git
cd State-Aware-Tool-Memoization-Layer-for-AI-Agents
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest tests/
python scripts/run_demo.py --fast      # end-to-end demo through a real MCP client
python scripts/calibrate_threshold.py  # writes calibration_report.md
python scripts/benchmark.py            # writes benchmark_report.md
python scripts/benchmark_real.py       # writes benchmark_real_report.md (needs Node, Chrome, network)
```

Run the proxy, then point your MCP client at it instead of the upstream:

```bash
python -m axiom.server --config axiom.config.example.json                   # stdio
python -m axiom.server --config axiom.config.example.json --transport http  # http://127.0.0.1:8000/mcp
```

## Configuration

The config file is the usual `mcpServers` block plus a per-tool cache policy. Full example in
`axiom.config.example.json`; all fields are documented in `axiom/proxy_config.py`.

```json
{
  "mcpServers": {
    "airspace": {
      "command": "python",
      "args": ["scripts/mock_upstream_server.py"],
      "tools": {
        "browser_lookup": {
          "cache": true, "ttl_seconds": 600,
          "semantic_args": ["query"],
          "normalize_args": ["site", "location", "date"],
          "tags": ["airspace:{location}:{date}"]
        },
        "update_airspace_notice": {"invalidates": ["airspace:{location}:{date}"]}
      }
    }
  },
  "axiom": {"similarity_threshold": 0.75, "storage": "memory"}
}
```

Upstreams use `command`/`args`/`env` (stdio) or `url`/`headers` (streamable HTTP). With several
upstreams, tools are exposed as `<server>__<tool>`.

| Tool policy field | Meaning |
| :--- | :--- |
| `cache` | `true` to cache. **Caching is off by default.** |
| `ttl_seconds` | How long an entry stays fresh |
| `semantic_args` | Free-text arguments matched by embedding similarity; all others must match exactly |
| `normalize_args` | Arguments compared ignoring case, whitespace, URL form and date format (`["*"]` for all). Otherwise compared verbatim |
| `tags` | Invalidation tags for stored entries; `{arg}` is filled from the call |
| `invalidates` | Tags cleared after this (mutating) tool succeeds |
| `scope` | `shared` (default): all callers share entries. `caller`: entries are per caller |

- **Read-only hints.** An upstream marked `"cache_read_only": true` has its `readOnlyHint` tools
  cached automatically. Otherwise those tools are only logged as candidates.
- **Caller identity** is the named token from `AXIOM_AUTH_TOKENS` if set, else the client's
  self-declared `clientInfo.name`. Without named tokens, `caller` scope is not a security boundary.
- **Stale writes.** A read still in flight when an invalidation runs is returned but not cached.
- **Timeouts.** `call_timeout_seconds` (default 300) fails a hung upstream call for every
  coalesced caller.
- **Storage.** `memory` or `sqlite`, with TTL expiry and an LRU cap (`max_records`).
- **Embedding model.** If `all-MiniLM-L6-v2` cannot load, Axiom warns, reports
  `embedding_backend: "fallback"` and matches semantic arguments exactly. Set
  `AXIOM_REQUIRE_MODEL=1` to refuse to start instead.

## Security

- HTTP mode binds `127.0.0.1` by default and sends no CORS headers.
- Binding a non-loopback address requires `AXIOM_AUTH_TOKEN` or
  `AXIOM_AUTH_TOKENS="alice=tok1,bob=tok2"`; every HTTP request then needs
  `Authorization: Bearer <token>`.
- No HTTP endpoint writes to or invalidates the cache; `/health`, `/stats` and `/telemetry` are
  read-only.

## Limitations

- An upstream that dies is not reconnected; `/health` reports it and calls fail until restart.
- Resources, prompts and `tools/list_changed` notifications are not proxied.
- Coalescing is per process, and only for calls whose normalized free-text is identical.
- Cache only calls whose result depends on nothing but their arguments.
