"""Process-level defaults for Axiom (overridable by environment variables)."""

import os
from typing import Dict

# Huggingface cache directory inside workspace (for offline/sandboxed operation)
_local_hf = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".hf_cache"))
if os.path.exists(_local_hf) and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = _local_hf


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


# Similarity threshold, calibrated by scripts/calibrate_threshold.py for all-MiniLM-L6-v2.
DEFAULT_SIMILARITY_THRESHOLD: float = float(os.getenv("AXIOM_SIMILARITY_THRESHOLD", "0.75"))

# Embedding model name
DEFAULT_EMBEDDING_MODEL: str = os.getenv("AXIOM_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Fail at startup instead of degrading to exact text matching when the model is missing.
REQUIRE_MODEL: bool = _env_bool("AXIOM_REQUIRE_MODEL", False)

# Bound on the in-process embedding LRU cache (entries).
EMBEDDING_CACHE_SIZE: int = int(os.getenv("AXIOM_EMBEDDING_CACHE_SIZE", "4096"))

# Eviction
DEFAULT_MAX_RECORDS: int = int(os.getenv("AXIOM_MAX_RECORDS", "10000"))
DEFAULT_SWEEP_INTERVAL_SECONDS: float = float(os.getenv("AXIOM_SWEEP_INTERVAL_SECONDS", "30"))
DEFAULT_TOMBSTONE_GRACE_SECONDS: float = float(os.getenv("AXIOM_TOMBSTONE_GRACE_SECONDS", "300"))

# Default TTL in seconds per domain or tool name, used when no explicit TTL is given.
DEFAULT_TTL_POLICIES: Dict[str, int] = {
    # Domains
    "faa": 600,            # FAA status: 10 minutes
    "weather": 300,        # Weather: 5 minutes
    "docs": 86400,         # Static documentation: 24 hours
    "finance": 60,         # Real-time stock/crypto: 1 minute
}

DEFAULT_TTL_SECONDS: int = int(os.getenv("AXIOM_DEFAULT_TTL_SECONDS", "3600"))

# HTTP server settings. Loopback by default; a non-loopback bind requires AXIOM_AUTH_TOKEN.
AXIOM_HOST: str = os.getenv("AXIOM_HOST", "127.0.0.1")
AXIOM_PORT: int = int(os.getenv("AXIOM_PORT", "8000"))


def get_ttl_for_request(domain: str, tool_name: str, requested_ttl: int = 0) -> int:
    """Returns the effective TTL considering domain, tool, or requested override."""
    if requested_ttl and requested_ttl > 0:
        return requested_ttl
    if domain in DEFAULT_TTL_POLICIES:
        return DEFAULT_TTL_POLICIES[domain]
    if tool_name in DEFAULT_TTL_POLICIES:
        return DEFAULT_TTL_POLICIES[tool_name]
    return DEFAULT_TTL_SECONDS
