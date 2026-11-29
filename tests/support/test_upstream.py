"""Test upstream MCP server: the real `scripts/mock_upstream_server.py` plus a few tools
the test suite needs to provoke specific behaviors.

It imports the mock module, so every mock tool (browser_lookup, flight_status,
update_airspace_notice, failing_lookup, get_execution_counts, ...) is served unchanged and
shares the same execution counter. Added tools:

  echo_lookup(key)          cached-by-config exact-args lookup; echoes `key` verbatim.
  echo_lookup_raw(key)      same body, default (exact) policy in the tests.
  scoped_lookup(key)        same body, configured with scope=caller in the tests.
  ttl_lookup(key)           same body, configured with a 1 s TTL in the tests.
  number_lookup(n)          echoes an integer argument verbatim.
  flaky_lookup(key)         isError on the first call for each key, success afterwards.
  raising_lookup(key)       raises MCPError: the upstream answers with a JSON-RPC error,
                            not an isError result.
  snapshot_notice(location, date)
                            reads the operator notice BEFORE its injected delay (models an
                            upstream that observes state at request start), then sleeps.
  ro_unpolicied(key)        readOnlyHint=True, never given a policy by the tests.
  crash_upstream()          terminates this upstream process immediately.
  slow_then_crash()         sleeps half the injected delay, then terminates the process
                            while the call is still outstanding.

Transports: stdio by default; `--http PORT` serves streamable HTTP on 127.0.0.1:PORT/mcp.
If AXIOM_TEST_UPSTREAM_TOKEN is set (HTTP only), every request must carry
`Authorization: Bearer <token>`, so tests can prove the proxy sends configured headers.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections import Counter
from typing import Any, Dict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import mock_upstream_server as mock  # noqa: E402
from mcp.shared.exceptions import MCPError  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

server = mock.server
LATENCY = mock.LATENCY_SEC
_flaky_seen: Counter = Counter()


async def _echo(tool: str, key: str) -> Dict[str, Any]:
    mock._count(tool)
    await asyncio.sleep(LATENCY)
    return {"tool": tool, "key": key, "exec_no": mock._counts[tool]}


@server.tool(description="Exact-args lookup that echoes its key verbatim.")
async def echo_lookup(key: str) -> Dict[str, Any]:
    return await _echo("echo_lookup", key)


@server.tool(description="Exact-args lookup that echoes its key verbatim.")
async def echo_lookup_raw(key: str) -> Dict[str, Any]:
    return await _echo("echo_lookup_raw", key)


@server.tool(description="Lookup configured with caller scope in the tests.")
async def scoped_lookup(key: str) -> Dict[str, Any]:
    return await _echo("scoped_lookup", key)


@server.tool(description="Lookup configured with a 1 second TTL in the tests.")
async def ttl_lookup(key: str) -> Dict[str, Any]:
    return await _echo("ttl_lookup", key)


@server.tool(description="Echoes an integer argument verbatim.")
async def number_lookup(n: int) -> Dict[str, Any]:
    mock._count("number_lookup")
    await asyncio.sleep(LATENCY)
    return {"n": n}


@server.tool(description="Fails (isError) on the first call for each key, then succeeds.")
async def flaky_lookup(key: str) -> Dict[str, Any]:
    mock._count("flaky_lookup")
    _flaky_seen[key] += 1
    await asyncio.sleep(LATENCY)
    if _flaky_seen[key] == 1:
        raise ToolError(f"transient failure for {key}")
    return {"key": key, "attempt": _flaky_seen[key]}


@server.tool(description="Raises a protocol-level error (JSON-RPC error response).")
async def raising_lookup(key: str) -> Dict[str, Any]:
    mock._count("raising_lookup")
    await asyncio.sleep(LATENCY)
    raise MCPError(code=-32050, message=f"upstream exploded for {key}")


@server.tool(description="Reads the notice at request start, then sleeps (stale-read model).")
async def snapshot_notice(location: str, date: str) -> Dict[str, Any]:
    mock._count("snapshot_notice")
    notice = mock._notices.get(mock._notice_key(location, date))
    await asyncio.sleep(LATENCY)
    return {"location": location, "date": date, "operator_notice": notice}


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
    description="Read-only-annotated tool that the tests never give a cache policy.",
)
async def ro_unpolicied(key: str) -> Dict[str, Any]:
    return await _echo("ro_unpolicied", key)


@server.tool(description="Terminate this upstream process immediately.")
async def crash_upstream() -> str:
    os._exit(3)


@server.tool(description="Sleep half the injected delay, then terminate while the call is outstanding.")
async def slow_then_crash() -> str:
    mock._count("slow_then_crash")
    await asyncio.sleep(LATENCY / 2)
    os._exit(4)


def _serve_http(port: int) -> None:
    import uvicorn
    from starlette.responses import JSONResponse

    app = server.streamable_http_app()
    token = os.getenv("AXIOM_TEST_UPSTREAM_TOKEN")

    async def guarded(scope, receive, send):  # type: ignore[no-untyped-def]
        if token and scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            if headers.get(b"authorization", b"").decode() != f"Bearer {token}":
                await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
        await app(scope, receive, send)

    uvicorn.run(guarded, host="127.0.0.1", port=port, log_level="warning", lifespan="on")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--http":
        _serve_http(int(sys.argv[2]))
    else:
        server.run("stdio")
