"""Process fixtures for end-to-end tests: the real proxy (`python -m axiom.server`) and the
test upstream, as subprocesses, plus official-`mcp.Client` connection helpers.

Every process is started in its own session (process group) and the whole group is
terminated on exit, so the proxy's stdio upstream children never outlive a test.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Dict, List, Optional

try:
    BaseExceptionGroup  # type: ignore[used-before-def]
except NameError:  # Python 3.10
    from exceptiongroup import BaseExceptionGroup  # type: ignore[no-redef]

from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import Implementation

PY = sys.executable
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEST_UPSTREAM = os.path.join(REPO, "tests", "support", "test_upstream.py")
FAULTY_PROXY = os.path.join(REPO, "tests", "support", "faulty_proxy.py")
LATENCY = 0.3


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def base_env(**extra: str) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AXIOM_")}
    env["PYTHONPATH"] = REPO
    env.update(extra)
    return env


def stdio_upstream(latency: float = LATENCY, **tools: Any) -> Dict[str, Any]:
    return {
        "command": PY,
        "args": [TEST_UPSTREAM],
        "env": {"AXIOM_MOCK_LATENCY_SEC": str(latency)},
        "tools": tools,
    }


def default_tools() -> Dict[str, Any]:
    """Policies used by most end-to-end tests."""
    return {
        "browser_lookup": {
            "cache": True,
            "ttl_seconds": 600,
            "semantic_args": ["query"],
            "normalize_args": ["site", "location", "date"],
            "tags": ["airspace:{location}:{date}"],
        },
        "flight_status": {"cache": True, "ttl_seconds": 600, "normalize_args": ["date"]},
        "failing_lookup": {"cache": True},
        "flaky_lookup": {"cache": True},
        "raising_lookup": {"cache": True},
        "echo_lookup": {"cache": True},
        "echo_lookup_raw": {"cache": True},
        "number_lookup": {"cache": True},
        "scoped_lookup": {"cache": True, "scope": "caller"},
        "ttl_lookup": {"cache": True, "ttl_seconds": 1},
        "snapshot_notice": {"cache": True, "tags": ["notice:{location}:{date}"]},
        "update_airspace_notice": {
            "invalidates": ["airspace:{location}:{date}", "notice:{location}:{date}"]
        },
    }


def write_config(cfg: Dict[str, Any], directory: Optional[str] = None) -> str:
    fd, path = tempfile.mkstemp(prefix="axiom-test-config-", suffix=".json", dir=directory)
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
    return path


def _kill_group(proc: subprocess.Popen, grace: float = 10.0) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            pass
    # Whatever is left in the group (the proxy's upstream children included) gets SIGKILL.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:  # pragma: no cover
        pass


class HttpProxy:
    """`python -m axiom.server --transport http` on an ephemeral loopback port."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        env: Optional[Dict[str, str]] = None,
        launcher: Optional[List[str]] = None,
        log_level: str = "info",
        host: str = "127.0.0.1",
        health_token: Optional[str] = None,
        workdir: Optional[str] = None,
    ):
        self.cfg = cfg
        self.workdir = workdir or tempfile.mkdtemp(prefix="axiom-test-")
        os.makedirs(self.workdir, exist_ok=True)
        self.config_path = write_config(cfg, self.workdir)
        self.log_path = os.path.join(self.workdir, "proxy.log")
        self.port = free_port()
        self.host = host
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.base = f"http://127.0.0.1:{self.port}"
        self.env = base_env(**(env or {}))
        self.launcher = launcher or [PY, "-m", "axiom.server"]
        self.log_level = log_level
        self.health_token = health_token
        self.proc: Optional[subprocess.Popen] = None

    def start(self, timeout: float = 90.0) -> "HttpProxy":
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            self.launcher
            + ["--config", self.config_path, "--transport", "http", "--host", self.host,
               "--port", str(self.port), "--log-level", self.log_level],
            cwd=REPO, env=self.env, stdout=self._log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + timeout
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"proxy exited during startup (code {self.proc.returncode}):\n{self.log()}")
            try:
                self.get_json("/health", token=self.health_token, timeout=1)
                return self
            except Exception:
                pass
            if time.time() > deadline:
                self.stop()
                raise RuntimeError(f"proxy did not become healthy within {timeout}s:\n{self.log()}")
            time.sleep(0.1)

    def get(self, path: str, token: Optional[str] = None, timeout: float = 5, method: str = "GET",
            headers: Optional[Dict[str, str]] = None, data: Optional[bytes] = None):
        h = dict(headers or {})
        if token:
            h["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(self.base + path, headers=h, method=method, data=data)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def get_json(self, path: str, token: Optional[str] = None, timeout: float = 5) -> Any:
        status, _, body = self.get(path, token=token, timeout=timeout)
        if status != 200:
            raise RuntimeError(f"{path}: HTTP {status}")
        return json.loads(body)

    def log(self) -> str:
        try:
            with open(self.log_path) as f:
                return f.read()
        except FileNotFoundError:
            return ""

    def stop(self) -> None:
        if self.proc is not None:
            _kill_group(self.proc)
            self.proc = None
        if getattr(self, "_log", None):
            self._log.close()

    def __enter__(self) -> "HttpProxy":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


class HttpUpstream:
    """The test upstream served over streamable HTTP (optionally requiring a bearer token)."""

    def __init__(self, latency: float = LATENCY, token: Optional[str] = None):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.token = token
        env = {"AXIOM_MOCK_LATENCY_SEC": str(latency)}
        if token:
            env["AXIOM_TEST_UPSTREAM_TOKEN"] = token
        self.env = base_env(**env)
        self.proc: Optional[subprocess.Popen] = None

    def start(self, timeout: float = 30.0) -> "HttpUpstream":
        self.proc = subprocess.Popen(
            [PY, TEST_UPSTREAM, "--http", str(self.port)], cwd=REPO, env=self.env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("test upstream exited during startup")
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    return self
            time.sleep(0.05)
        self.stop()
        raise RuntimeError("test upstream did not start")

    def stop(self) -> None:
        if self.proc is not None:
            _kill_group(self.proc)
            self.proc = None

    def __enter__(self) -> "HttpUpstream":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def stdio_proxy_params(config_path: str, env: Optional[Dict[str, str]] = None,
                       log_level: str = "warning") -> StdioServerParameters:
    return StdioServerParameters(
        command=PY,
        args=["-m", "axiom.server", "--config", config_path, "--transport", "stdio", "--log-level", log_level],
        cwd=REPO,
        env=base_env(**(env or {})),
    )


@contextlib.asynccontextmanager
async def connect(target: Any, name: str = "agent", mode: str = "auto", token: Optional[str] = None,
                  read_timeout: Optional[float] = None) -> AsyncIterator[Client]:
    """An official MCP client session identifying itself as `name` (clientInfo.name)."""
    try:
        async with _connect(target, name, mode, token, read_timeout) as c:
            yield c
    except BaseException as exc:  # anyio wraps test failures in nested groups; surface the leaf
        leaf = _single_leaf(exc)
        if leaf is not exc:
            raise leaf from None
        raise


def _single_leaf(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


@contextlib.asynccontextmanager
async def _connect(target: Any, name: str, mode: str, token: Optional[str],
                   read_timeout: Optional[float]) -> AsyncIterator[Client]:
    info = Implementation(name=name, version="1.0")
    if token is not None:
        async with create_mcp_http_client(headers={"Authorization": f"Bearer {token}"}) as http:
            transport = streamable_http_client(target, http_client=http)
            async with Client(transport, mode=mode, client_info=info, read_timeout_seconds=read_timeout) as c:
                yield c
    else:
        async with Client(target, mode=mode, client_info=info, read_timeout_seconds=read_timeout) as c:
            yield c


async def counts(client: Client, prefix: str = "") -> Dict[str, int]:
    """The upstream's own execution counter (get_execution_counts runs in the upstream)."""
    r = await client.call_tool(f"{prefix}get_execution_counts", {})
    assert not r.is_error, r
    sc = r.structured_content or {}
    return dict(sc.get("result", sc))


def cache_meta(result: Any) -> Optional[Dict[str, Any]]:
    return (result.meta or {}).get("axiom/cache")


def payload(result: Any) -> Any:
    """The tool's structured result without Axiom's hit annotation."""
    sc = result.structured_content or {}
    return sc.get("result", sc)
