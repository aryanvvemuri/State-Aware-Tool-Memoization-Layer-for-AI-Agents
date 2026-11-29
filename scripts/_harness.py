"""Shared helpers for the demo and benchmark: start the real proxy process in front of the
real mock upstream MCP server, and talk to it with the official MCP client.

Nothing here calls Axiom in-process: the proxy runs as `python -m axiom.server` in a
subprocess, the upstream runs as `scripts/mock_upstream_server.py` in a subprocess
spawned by the proxy, and every call goes through `mcp.Client`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import sys
import tempfile
import time
import urllib.request
from typing import Any, AsyncIterator, Dict, Optional

from mcp import Client, StdioServerParameters
from mcp.types import Implementation

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MOCK_UPSTREAM = os.path.join(REPO, "scripts", "mock_upstream_server.py")


def make_config(latency_sec: float, upstream_name: str = "airspace", **axiom_settings: Any) -> Dict[str, Any]:
    return {
        "mcpServers": {
            upstream_name: {
                "command": sys.executable,
                "args": [MOCK_UPSTREAM],
                "env": {"AXIOM_MOCK_LATENCY_SEC": str(latency_sec)},
                "tools": {
                    "browser_lookup": {
                        "cache": True,
                        "ttl_seconds": 600,
                        "semantic_args": ["query"],
                        "normalize_args": ["site", "location", "date"],
                        "tags": ["airspace:{location}:{date}"],
                    },
                    "flight_status": {"cache": True, "ttl_seconds": 600, "normalize_args": ["date"]},
                    "failing_lookup": {"cache": True},
                    "update_airspace_notice": {"invalidates": ["airspace:{location}:{date}"]},
                },
            }
        },
        "axiom": {"similarity_threshold": 0.75, "storage": "memory", **axiom_settings},
    }


def write_config(cfg: Dict[str, Any]) -> str:
    fd, path = tempfile.mkstemp(prefix="axiom-config-", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _proxy_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


@contextlib.asynccontextmanager
async def http_proxy(config_path: str, log_path: Optional[str] = None, startup_timeout: float = 120.0) -> AsyncIterator[str]:
    """Run `python -m axiom.server --transport http` as a subprocess; yield its MCP URL."""
    port = free_port()
    log = open(log_path or os.devnull, "w")
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "axiom.server", "--config", config_path, "--transport", "http",
        "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning",
        cwd=REPO, env=_proxy_env(), stdout=log, stderr=log,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + startup_timeout
        while True:
            if proc.returncode is not None:
                raise RuntimeError(f"proxy exited during startup (code {proc.returncode}); see {log_path}")
            try:
                body = await asyncio.to_thread(lambda: urllib.request.urlopen(base + "/health", timeout=2).read())
                if json.loads(body).get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() > deadline:
                raise RuntimeError("proxy did not become healthy in time")
            await asyncio.sleep(0.25)
        yield base + "/mcp"
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 15)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        log.close()


def stdio_proxy_params(config_path: str) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "axiom.server", "--config", config_path, "--transport", "stdio", "--log-level", "warning"],
        cwd=REPO,
        env={"PYTHONPATH": REPO, **{k: v for k, v in os.environ.items() if k.startswith(("HF_", "AXIOM_"))}},
    )


def agent(target: Any, name: str, mode: str = "auto") -> Client:
    """An official MCP client session identifying itself as `name`."""
    return Client(target, mode=mode, client_info=Implementation(name=name, version="1.0"))


async def execution_counts(client: Client) -> Dict[str, int]:
    r = await client.call_tool("get_execution_counts", {})
    sc = r.structured_content or {}
    return dict(sc.get("result", sc))


def cache_meta(result: Any) -> Optional[Dict[str, Any]]:
    return (result.meta or {}).get("axiom/cache")


async def timed_call(client: Client, tool: str, args: Dict[str, Any]):
    t0 = time.perf_counter()
    r = await client.call_tool(tool, args)
    return r, (time.perf_counter() - t0) * 1000.0
