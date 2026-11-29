"""Configuration for the Axiom MCP proxy.

The config file is JSON shaped like the familiar `mcpServers` block, with an optional
per-upstream `tools` policy map and an optional top-level `axiom` settings block:

{
  "mcpServers": {
    "flights": {
      "command": "python", "args": ["scripts/mock_upstream_server.py"], "env": {},
      "cache_read_only": false,
      "scope": "shared",
      "tools": {
        "browser_lookup": {"cache": true, "ttl_seconds": 600,
                           "semantic_args": ["query"],
                           "normalize_args": ["site", "location", "date"],
                           "tags": ["airspace:{location}:{date}"]},
        "update_airspace_notice": {"invalidates": ["airspace:{location}:{date}"]}
      }
    },
    "remote": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
  },
  "axiom": {"similarity_threshold": 0.75, "storage": "memory", "admin_tools": false}
}

Caching is opt-in: a tool is cached only if its policy says `"cache": true`, or if the
upstream sets `"cache_read_only": true` and the tool's annotations carry
`readOnlyHint: true` (and its policy does not say `"cache": false`).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from axiom.config import (
    DEFAULT_MAX_RECORDS,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_SWEEP_INTERVAL_SECONDS,
    DEFAULT_TOMBSTONE_GRACE_SECONDS,
)

Scope = Literal["shared", "caller"]


class ToolPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache: Optional[bool] = None
    """True: cache this tool. False: never cache it. None: decided by cache_read_only + readOnlyHint."""
    ttl_seconds: Optional[int] = None
    tags: List[str] = Field(default_factory=list)
    """Invalidation tags for cached entries. `{arg}` placeholders are filled from the
    canonicalized call arguments."""
    semantic_args: List[str] = Field(default_factory=list)
    """Free-text args matched by embedding similarity. Every other arg is matched exactly."""
    normalize_args: List[str] = Field(default_factory=list)
    """State args compared after lossy normalization (case, whitespace, URL scheme/www/
    trailing slash, complete dates); `["*"]` means all of them. Every other state arg is
    compared exactly, so case-sensitive IDs, paths and URLs never share an entry."""
    invalidates: List[str] = Field(default_factory=list)
    """Tags tombstoned after this tool returns successfully (for mutating tools)."""
    scope: Optional[Scope] = None
    """'shared' (default): cache entries and in-flight calls are shared by all callers.
    'caller': the caller identity is part of the cache key and the single-flight key."""


class UpstreamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: Optional[str] = None
    args: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    cwd: Optional[str] = None
    url: Optional[str] = None
    headers: Dict[str, str] = Field(default_factory=dict)
    cache_read_only: bool = False
    """Trust this upstream's readOnlyHint annotations enough to cache those tools automatically."""
    scope: Scope = "shared"
    """Default cache scope for this upstream's tools."""
    default_ttl_seconds: Optional[int] = None
    call_timeout_seconds: Optional[float] = 300.0
    """Fail an upstream tool call that has not answered after this long (None: wait forever)."""
    tools: Dict[str, ToolPolicy] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_transport(self) -> "UpstreamConfig":
        if bool(self.command) == bool(self.url):
            raise ValueError("each upstream needs exactly one of 'command' (stdio) or 'url' (streamable HTTP)")
        return self


class AxiomSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    storage: Literal["memory", "sqlite"] = "memory"
    sqlite_path: str = "axiom.db"
    max_records: int = DEFAULT_MAX_RECORDS
    sweep_interval_seconds: float = DEFAULT_SWEEP_INTERVAL_SECONDS
    tombstone_grace_seconds: float = DEFAULT_TOMBSTONE_GRACE_SECONDS
    default_ttl_seconds: int = 3600
    admin_tools: bool = False
    """Expose `axiom_stats` and `axiom_invalidate` as MCP tools."""
    annotate_hits: bool = True
    """Add `_meta["axiom/cache"]` (hit, similarity, age) to results served from cache."""


class ProxyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    mcp_servers: Dict[str, UpstreamConfig] = Field(alias="mcpServers")
    axiom: AxiomSettings = Field(default_factory=AxiomSettings)

    @model_validator(mode="after")
    def _names(self) -> "ProxyConfig":
        if not self.mcp_servers:
            raise ValueError("config must declare at least one upstream under 'mcpServers'")
        for name in self.mcp_servers:
            if "__" in name:
                raise ValueError(f"upstream name {name!r} must not contain '__' (used for namespacing)")
        return self


def load_config(path: Optional[str] = None) -> ProxyConfig:
    path = path or os.getenv("AXIOM_CONFIG")
    if not path:
        raise ValueError("no config file given: pass --config or set AXIOM_CONFIG")
    with open(path) as f:
        data: Any = json.load(f)
    return ProxyConfig.model_validate(data)
