"""Cache scope (`shared` vs `caller`) and caller identity, end to end over HTTP.

Identity is `client:<clientInfo.name>` without auth, `auth:<name>` with named tokens.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from tests.support.procs import HttpProxy, cache_meta, connect, counts, default_tools, payload, stdio_upstream

TOKENS = {"alice": "tok-alice-123", "bob": "tok-bob-456"}


@pytest.fixture(scope="module")
def proxy(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}}
    p = HttpProxy(cfg, workdir=str(tmp_path_factory.mktemp("scope")), log_level="warning").start()
    yield p
    p.stop()


@pytest.fixture(scope="module")
def token_proxy(tmp_path_factory):
    cfg = {"mcpServers": {"air": stdio_upstream(**default_tools())}}
    env = {"AXIOM_AUTH_TOKENS": ",".join(f"{n}={t}" for n, t in TOKENS.items())}
    p = HttpProxy(cfg, env=env, workdir=str(tmp_path_factory.mktemp("scope-tok")), log_level="warning",
                  health_token=TOKENS["alice"]).start()
    yield p
    p.stop()


def uid() -> str:
    return uuid.uuid4().hex[:8]


async def executions(client, tool: str) -> int:
    return (await counts(client)).get(tool, 0)


async def test_shared_scope_entry_is_reused_by_a_different_caller(proxy):
    k = uid()
    async with connect(proxy.url, "alice") as a, connect(proxy.url, "bob") as b:
        before = await executions(a, "echo_lookup")
        ra = await a.call_tool("echo_lookup", {"key": k})
        rb = await b.call_tool("echo_lookup", {"key": k})
        assert cache_meta(rb)["hit"] and payload(rb) == payload(ra)
        assert await executions(a, "echo_lookup") == before + 1


async def test_shared_scope_coalesces_across_callers(proxy):
    k = uid()
    async with connect(proxy.url, "alice") as a, connect(proxy.url, "bob") as b:
        before = await executions(a, "echo_lookup")
        await asyncio.gather(*(c.call_tool("echo_lookup", {"key": k}) for c in (a, b, a, b)))
        assert await executions(a, "echo_lookup") == before + 1


async def test_caller_scope_does_not_share_entries_across_callers(proxy):
    k = uid()
    async with connect(proxy.url, "alice") as a, connect(proxy.url, "bob") as b:
        before = await executions(a, "scoped_lookup")
        ra = await a.call_tool("scoped_lookup", {"key": k})
        rb = await b.call_tool("scoped_lookup", {"key": k})
        assert cache_meta(rb) is None
        assert payload(rb)["exec_no"] != payload(ra)["exec_no"]
        assert await executions(a, "scoped_lookup") == before + 2
        # ...but each caller hits its own entry.
        ra2 = await a.call_tool("scoped_lookup", {"key": k})
        rb2 = await b.call_tool("scoped_lookup", {"key": k})
        assert cache_meta(ra2)["hit"] and payload(ra2) == payload(ra)
        assert cache_meta(rb2)["hit"] and payload(rb2) == payload(rb)
        assert await executions(a, "scoped_lookup") == before + 2


async def test_caller_scope_coalesces_per_caller_but_not_across_callers(proxy):
    k = uid()
    async with connect(proxy.url, "alice") as a1, connect(proxy.url, "alice") as a2, \
            connect(proxy.url, "bob") as b1, connect(proxy.url, "bob") as b2:
        before = await executions(a1, "scoped_lookup")
        rs = await asyncio.gather(*(c.call_tool("scoped_lookup", {"key": k}) for c in (a1, b1, a2, b2, a1, b1)))
        assert await executions(a1, "scoped_lookup") == before + 2  # one per caller identity
        assert all(not r.is_error for r in rs)
        alice = {repr(payload(r)) for r in (rs[0], rs[2], rs[4])}
        bob = {repr(payload(r)) for r in (rs[1], rs[3], rs[5])}
        assert len(alice) == 1 and len(bob) == 1


async def test_named_token_identity_overrides_client_info_name(token_proxy):
    """Same token + different clientInfo names share; different tokens + same name do not."""
    k = uid()
    url = token_proxy.url
    async with connect(url, "spoof-1", token=TOKENS["alice"]) as a1, \
            connect(url, "spoof-2", token=TOKENS["alice"]) as a2, \
            connect(url, "spoof-1", token=TOKENS["bob"]) as b1:
        before = await executions(a1, "scoped_lookup")
        r1 = await a1.call_tool("scoped_lookup", {"key": k})
        r2 = await a2.call_tool("scoped_lookup", {"key": k})
        assert cache_meta(r2)["hit"] and payload(r2) == payload(r1), "identity followed clientInfo, not the token"
        r3 = await b1.call_tool("scoped_lookup", {"key": k})
        assert cache_meta(r3) is None, "bob was served alice's caller-scoped entry"
        assert await executions(a1, "scoped_lookup") == before + 2


async def test_named_token_caller_scope_coalescing_follows_token(token_proxy):
    k = uid()
    url = token_proxy.url
    async with connect(url, "x", token=TOKENS["alice"]) as a1, connect(url, "y", token=TOKENS["alice"]) as a2, \
            connect(url, "x", token=TOKENS["bob"]) as b1:
        before = await executions(a1, "scoped_lookup")
        await asyncio.gather(*(c.call_tool("scoped_lookup", {"key": k}) for c in (a1, a2, b1, a1)))
        assert await executions(a1, "scoped_lookup") == before + 2


async def test_wrong_token_is_rejected(token_proxy):
    with pytest.raises(BaseException):
        async with connect(token_proxy.url, "mallory", token="not-a-token", read_timeout=10) as c:
            await c.list_tools()
    status, _, _ = token_proxy.get("/health", token="not-a-token")
    assert status == 401
    status, _, _ = token_proxy.get("/health")
    assert status == 401
    status, _, _ = token_proxy.get("/health", token=TOKENS["bob"])
    assert status == 200
