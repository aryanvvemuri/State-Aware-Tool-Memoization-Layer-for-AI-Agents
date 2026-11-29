"""Argument canonicalization, hashing and compatibility checking for Axiom.

State (exact) arguments are hashed (SHA-256 of their canonical JSON); two calls can only
share a cache entry if their hashes are equal. By default values are compared exactly:
only key order and the int/float spelling of whole numbers are ignored. Lossy
normalization - case, whitespace, URL scheme/www/trailing slash, complete dates - is
opt-in per argument (`normalize_keys`), because folding two genuinely different values
into one key makes a cache return the wrong result. `check_argument_compatibility` is the
pairwise, always-normalizing form used by the legacy request API.
"""

from __future__ import annotations
import hashlib
import json
import re
from datetime import datetime
from typing import Any, Dict, Iterable, Optional, Set, Tuple

try:
    from dateutil import parser as date_parser
except ImportError:
    date_parser = None


def _normalize_string(val: str, key_hint: Optional[str] = None) -> str:
    """Normalize string case, whitespace, and obvious protocol/path formatting."""
    s = val.strip().lower()
    s = re.sub(r"\s+", " ", s)

    # URL / domain normalization
    if key_hint in {"site", "url", "domain"} or s.startswith("http://") or s.startswith("https://"):
        s = re.sub(r"^https?://", "", s)
        s = re.sub(r"^www\.", "", s)
        s = s.rstrip("/")

    # Date normalization if dateutil is available
    if key_hint in {"date", "day"} and date_parser is not None:
        # Only a complete date (year, month and day all written) is rewritten. dateutil
        # fills missing parts from a default, so parse against two defaults that differ in
        # every part: if the results disagree, something was missing and the text is kept.
        try:
            d1 = date_parser.parse(s, fuzzy=False, default=datetime(2000, 1, 1))
            d2 = date_parser.parse(s, fuzzy=False, default=datetime(2001, 2, 2))
            if d1.date() == d2.date():
                return d1.strftime("%Y-%m-%d")
        except Exception:
            pass

    return s


def _values_are_compatible(
    v1: Any,
    v2: Any,
    key_hint: Optional[str] = None,
    flexible_keys: Optional[Set[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """Compare two individual values for compatibility."""
    if flexible_keys and key_hint in flexible_keys:
        return True, None

    # Handle None
    if v1 is None and v2 is None:
        return True, None
    if v1 is None or v2 is None:
        return False, f"Value mismatch for '{key_hint}': one is None ({v1} vs {v2})"

    # Handle booleans
    if isinstance(v1, bool) or isinstance(v2, bool):
        if v1 is v2 or v1 == v2:
            return True, None
        return False, f"Boolean mismatch for '{key_hint}': {v1} != {v2}"

    # Handle numeric
    if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
        if abs(float(v1) - float(v2)) < 1e-6:
            return True, None
        return False, f"Numeric mismatch for '{key_hint}': {v1} != {v2}"

    # Handle strings
    if isinstance(v1, str) and isinstance(v2, str):
        n1 = _normalize_string(v1, key_hint)
        n2 = _normalize_string(v2, key_hint)
        if n1 == n2:
            return True, None
        return False, f"String mismatch for '{key_hint}': '{v1}' != '{v2}'"

    # Handle lists
    if isinstance(v1, list) and isinstance(v2, list):
        if len(v1) != len(v2):
            return False, f"List length mismatch for '{key_hint}': {len(v1)} != {len(v2)}"
        for i, (item1, item2) in enumerate(zip(v1, v2)):
            comp, reason = _values_are_compatible(item1, item2, f"{key_hint}[{i}]", flexible_keys)
            if not comp:
                return False, reason
        return True, None

    # Handle dicts recursively
    if isinstance(v1, dict) and isinstance(v2, dict):
        return check_argument_compatibility(v1, v2, flexible_keys=flexible_keys)

    # Fallback equality
    if v1 == v2:
        return True, None
    return False, f"Type or value mismatch for '{key_hint}': {v1} ({type(v1)}) != {v2} ({type(v2)})"


def check_argument_compatibility(
    candidate_args: Dict[str, Any],
    query_args: Dict[str, Any],
    flexible_keys: Optional[Set[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Recursively checks if candidate_args are compatible with query_args.
    
    Returns:
        (is_compatible, mismatch_reason)
    """
    if flexible_keys is None:
        flexible_keys = set()

    # Compare keys
    c_keys = set(candidate_args.keys())
    q_keys = set(query_args.keys())

    # All query keys must be represented in candidate args
    # (A candidate can have extra optional defaults if needed, but required query args must match)
    for k in q_keys:
        if k not in c_keys:
            return False, f"Missing key in candidate: '{k}'"

    for k in c_keys:
        if k not in q_keys:
            return False, f"Extra key in candidate not requested: '{k}'"

    for k in q_keys:
        v_cand = candidate_args[k]
        v_query = query_args[k]
        compatible, reason = _values_are_compatible(v_cand, v_query, key_hint=k, flexible_keys=flexible_keys)
        if not compatible:
            return False, reason

    return True, None


NORMALIZE_ALL = ("*",)
"""Pass as `normalize_keys` to normalize every argument (legacy request API)."""


def _canonical_number(value: float) -> Any:
    # 1.0 and 1 are the same JSON number to most clients; anything else stays exact.
    if value.is_integer() and abs(value) < 2**53:
        return int(value)
    return value


def canonicalize_value(value: Any, key_hint: Optional[str] = None) -> Any:
    """Lossy canonical form of a value: strings are trimmed, lower-cased, whitespace-collapsed,
    URL- and date-normalized (same rules as `check_argument_compatibility`)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        # Exact: converting through float would merge distinct large integers (e.g. 2**60 and 2**60 + 1).
        return value
    if isinstance(value, float):
        return _canonical_number(value)
    if isinstance(value, str):
        return _normalize_string(value, key_hint)
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(v, key_hint) for v in value]
    if isinstance(value, dict):
        return {str(k): canonicalize_value(v, str(k)) for k, v in value.items()}
    return str(value)


def exact_value(value: Any) -> Any:
    """Canonical form that preserves every distinction: strings verbatim, numbers exact."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _canonical_number(value)
    if isinstance(value, (list, tuple)):
        return [exact_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): exact_value(v) for k, v in value.items()}
    return str(value)


def canonicalize_args(args: Dict[str, Any], normalize_keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Canonicalize top-level arguments. Arguments named in `normalize_keys` (or all of them
    when it contains "*") get lossy normalization; every other argument is kept exact."""
    norm = set(normalize_keys or ())
    everything = "*" in norm
    return {
        str(k): (canonicalize_value(v, str(k)) if everything or str(k) in norm else exact_value(v))
        for k, v in (args or {}).items()
    }


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_arg_hash(args: Dict[str, Any], normalize_keys: Optional[Iterable[str]] = None) -> str:
    """SHA-256 hex digest of the canonical JSON of the (state) arguments."""
    return hashlib.sha256(canonical_json(canonicalize_args(args, normalize_keys)).encode("utf-8")).hexdigest()


def normalize_semantic_text(text: str) -> str:
    """Light normalization of free-text (semantic) arguments: trim, lower-case, collapse whitespace."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())
