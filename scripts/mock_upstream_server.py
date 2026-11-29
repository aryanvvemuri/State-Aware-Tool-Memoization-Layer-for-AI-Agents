"""Mock upstream MCP server used by Axiom's demo, benchmark and tests.

This is a real MCP server built on the official `mcp` SDK, speaking stdio. Axiom
connects to it as an upstream exactly as it would to any third-party server.

Tools:
  browser_lookup          slow, read-only lookup (site, location, date, query).
                          Latency = AXIOM_MOCK_LATENCY_SEC (default 8.0 s).
                          Deterministic payload, plus the current notice for
                          (location, date) so invalidation is observable.
  flight_status           slow, read-only, exact args only (flight, date).
  update_airspace_notice  mutating tool: changes the notice that browser_lookup reports.
  failing_lookup          always fails (tool error, isError=true).
  get_execution_counts    how many times each tool body actually ran in this process.
  reset_execution_counts  zero the counters.

If AXIOM_MOCK_COUNTER_FILE is set, the counters are also written to that file
(JSON) after every execution.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from typing import Any, Dict

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

LATENCY_SEC = float(os.getenv("AXIOM_MOCK_LATENCY_SEC", "8.0"))
COUNTER_FILE = os.getenv("AXIOM_MOCK_COUNTER_FILE")

server = MCPServer("axiom-mock-upstream", version="1.0.0")

_counts: Counter = Counter()
_notices: Dict[str, str] = {}
_revision = 0


def _count(tool: str) -> None:
    _counts[tool] += 1
    if COUNTER_FILE:
        with open(COUNTER_FILE, "w") as f:
            json.dump(dict(_counts), f)


def _notice_key(location: str, date: str) -> str:
    return f"{location.strip().lower()}|{date.strip()}"


def _build_payload(site: str, location: str, date: str) -> Dict[str, Any]:
    loc = location.lower()
    restricted = any(k in loc for k in ("boca", "starbase", "brownsville"))
    compact_date = date.replace("-", "")
    base: Dict[str, Any] = {
        "site": site,
        "location": location,
        "date": date,
        "airspace_status": "RESTRICTED" if restricted else "NORMAL",
        "tfr_active": restricted,
        "notam_id": f"NOTAM-FAA-{compact_date}-{'TX-0042' if restricted else 'GEN-001'}",
        "hazard_radius_nm": 12.5 if restricted else 0.0,
    }
    notice = _notices.get(_notice_key(location, date))
    base["operator_notice"] = notice
    base["notice_revision"] = _revision
    return base


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    description="Slow browser-style lookup of airspace restrictions (mock, injected latency).",
)
async def browser_lookup(site: str, location: str, date: str, query: str) -> Dict[str, Any]:
    _count("browser_lookup")
    await asyncio.sleep(LATENCY_SEC)
    return _build_payload(site, location, date)


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    description="Slow flight status API lookup (mock, injected latency). All args are exact.",
)
async def flight_status(flight: str, date: str) -> Dict[str, Any]:
    _count("flight_status")
    await asyncio.sleep(LATENCY_SEC)
    return {"flight": flight.upper(), "date": date, "status": "ON_TIME", "gate": "B" + str(len(flight))}


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True),
    description="Publish an operator notice for a location/date (mutating).",
)
async def update_airspace_notice(location: str, date: str, status: str) -> Dict[str, Any]:
    global _revision
    _count("update_airspace_notice")
    _revision += 1
    _notices[_notice_key(location, date)] = status
    return {"updated": True, "location": location, "date": date, "status": status, "revision": _revision}


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
    description="A lookup that always fails with a tool error.",
)
async def failing_lookup(site: str, location: str) -> str:
    _count("failing_lookup")
    raise ToolError(f"upstream failure while fetching {site} for {location}")


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
    description="Number of times each tool body has executed in this upstream process.",
)
async def get_execution_counts() -> Dict[str, int]:
    return dict(_counts)


@server.tool(description="Reset the execution counters.")
async def reset_execution_counts() -> Dict[str, bool]:
    _counts.clear()
    return {"reset": True}


if __name__ == "__main__":
    server.run("stdio")
