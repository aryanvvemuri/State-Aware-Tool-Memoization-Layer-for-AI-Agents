"""Core hybrid cache engine for Axiom.

A cache key is (domain, tool_name, arg_hash), where arg_hash is the SHA-256 of the
canonicalized *state* arguments. Lookup goes through the storage index for that key -
never a scan - and then, among live (not expired, not tombstoned) records:

* if the tool has no semantic arguments, the most recent live record is a hit;
* otherwise the semantic text is embedded and the best record with cosine similarity
  >= threshold is a hit. If the embedding model is unavailable, semantic text must
  match exactly after normalization (the threshold is only calibrated for the model).

So semantic similarity can only ever *widen* a match among calls whose state arguments
are already identical; it can never make a call with a different date, ID or location hit.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

from axiom.compatibility import NORMALIZE_ALL, compute_arg_hash, normalize_semantic_text
from axiom.config import (
    DEFAULT_MAX_RECORDS,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_SWEEP_INTERVAL_SECONDS,
    DEFAULT_TOMBSTONE_GRACE_SECONDS,
    get_ttl_for_request,
)
from axiom.embeddings import BACKEND_MODEL, EmbeddingEngine
from axiom.models import (
    CacheInvalidateRequest,
    CacheInvalidateResponse,
    CacheLookupRequest,
    CacheLookupResponse,
    CacheRecord,
    CacheWriteRequest,
    CacheWriteResponse,
    EventType,
    MissReason,
)
from axiom.storage import InMemoryStorage, StorageInterface
from axiom.telemetry import TelemetryLogger, global_telemetry

logger = logging.getLogger(__name__)

FAIL_OPEN_REASON = "cache_error_fail_open"


class AxiomCache:
    """Hybrid (hash + semantic) tool-result cache with TTL, tags and eviction."""

    def __init__(
        self,
        storage: Optional[StorageInterface] = None,
        embedding_engine: Optional[EmbeddingEngine] = None,
        telemetry: Optional[TelemetryLogger] = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_records: int = DEFAULT_MAX_RECORDS,
        sweep_interval_seconds: float = DEFAULT_SWEEP_INTERVAL_SECONDS,
        tombstone_grace_seconds: float = DEFAULT_TOMBSTONE_GRACE_SECONDS,
    ):
        self.storage = storage or InMemoryStorage()
        self.embeddings = embedding_engine or EmbeddingEngine()
        self.telemetry = telemetry or global_telemetry
        self.similarity_threshold = similarity_threshold
        self.max_records = max_records
        self.sweep_interval_seconds = sweep_interval_seconds
        self.tombstone_grace_seconds = tombstone_grace_seconds
        self._last_sweep = time.time()
        self._sweep_lock = threading.Lock()

    # ------------------------------------------------------------------------------------
    # Key-based API (used by the proxy)
    # ------------------------------------------------------------------------------------

    def lookup_key(
        self,
        domain: str,
        tool_name: str,
        arg_hash: str,
        semantic_text: Optional[str] = None,
        bot_id: Optional[str] = None,
        fail_open: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        record_telemetry: bool = True,
    ) -> CacheLookupResponse:
        """Look up a cached result. `semantic_text=None` means the tool has no semantic args.

        With fail_open=True (default) any internal error is logged and reported as a miss
        with reason 'cache_error_fail_open'; with fail_open=False it is raised.
        """
        t0 = time.perf_counter()
        try:
            res = self._lookup_impl(domain, tool_name, arg_hash, semantic_text)
        except Exception as exc:
            if not fail_open:
                raise
            logger.error("Axiom cache lookup error (failing open): %s", exc, exc_info=True)
            self.telemetry.record_event(
                event_type=EventType.CACHE_ERROR,
                bot_id=bot_id,
                tool_name=tool_name,
                reason=FAIL_OPEN_REASON,
                metadata={"stage": "lookup", "error": str(exc)},
            )
            return CacheLookupResponse(hit=False, best_similarity_seen=0.0, reason=FAIL_OPEN_REASON)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not record_telemetry:
            return res
        meta = dict(metadata or {})
        if res.hit:
            meta.update({"source_bot": res.source_bot, "age_seconds": res.age_seconds, "match": res.match})
            self.telemetry.record_event(
                event_type=EventType.CACHE_HIT,
                bot_id=bot_id,
                tool_name=tool_name,
                latency_ms=latency_ms,
                similarity=res.similarity,
                record_id=res.record_id,
                metadata=meta,
            )
        else:
            meta["best_similarity_seen"] = res.best_similarity_seen
            self.telemetry.record_event(
                event_type=EventType.CACHE_MISS,
                bot_id=bot_id,
                tool_name=tool_name,
                latency_ms=latency_ms,
                similarity=res.best_similarity_seen,
                reason=res.reason,
                metadata=meta,
            )
        return res

    def _lookup_impl(
        self, domain: str, tool_name: str, arg_hash: str, semantic_text: Optional[str]
    ) -> CacheLookupResponse:
        records = self.storage.get_by_hash(domain, tool_name, arg_hash)
        if not records:
            reason = (
                MissReason.ARGUMENT_MISMATCH.value
                if self.storage.has_tool_records(domain, tool_name)
                else MissReason.NO_MATCH.value
            )
            return CacheLookupResponse(hit=False, best_similarity_seen=0.0, reason=reason)

        live = [r for r in records if not r.is_tombstoned and not r.is_expired]
        if not live:
            reason = (
                MissReason.INVALIDATED.value
                if any(r.is_tombstoned for r in records)
                else MissReason.EXPIRED.value
            )
            return CacheLookupResponse(hit=False, best_similarity_seen=0.0, reason=reason)

        best: Optional[CacheRecord] = None
        best_sim: Optional[float] = None
        match: str

        if semantic_text is None:
            match = "exact_args"
            best = max(live, key=lambda r: r.created_at)
        else:
            norm = normalize_semantic_text(semantic_text)
            if self.embeddings.backend == BACKEND_MODEL:
                match = "semantic"
                qv = self.embeddings.embed(norm)
                best_seen = -1.0
                for rec in live:
                    if rec.embedding is None:
                        rec.embedding = self.embeddings.embed(normalize_semantic_text(rec.semantic_key))
                    sim = self.embeddings.cosine_similarity(qv, rec.embedding)
                    best_seen = max(best_seen, sim)
                    if sim >= self.similarity_threshold and (best_sim is None or sim > best_sim):
                        best, best_sim = rec, sim
                if best is None:
                    return CacheLookupResponse(
                        hit=False,
                        best_similarity_seen=round(best_seen, 4),
                        reason=MissReason.SEMANTIC_BELOW_THRESHOLD.value,
                    )
            else:
                match = "exact_text"
                same = [r for r in live if normalize_semantic_text(r.semantic_key) == norm]
                if not same:
                    return CacheLookupResponse(
                        hit=False, best_similarity_seen=None, reason=MissReason.SEMANTIC_BELOW_THRESHOLD.value
                    )
                best = max(same, key=lambda r: r.created_at)
                best_sim = 1.0

        assert best is not None
        self.storage.touch(best.record_id)
        return CacheLookupResponse(
            hit=True,
            payload=best.result_payload,
            similarity=round(best_sim, 4) if best_sim is not None else None,
            age_seconds=round(best.age_seconds, 1),
            source_bot=best.provenance.get("executing_bot", "unknown"),
            record_id=best.record_id,
            match=match,
        )

    def store(
        self,
        domain: str,
        tool_name: str,
        canonical_args: Dict[str, Any],
        payload: Any,
        ttl_seconds: int,
        arg_hash: Optional[str] = None,
        semantic_text: Optional[str] = None,
        tags: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None,
        bot_id: Optional[str] = None,
    ) -> str:
        """Write a result. Raises on failure (callers decide whether to fail open)."""
        t0 = time.perf_counter()
        embedding = None
        semantic_key = ""
        if semantic_text is not None:
            semantic_key = normalize_semantic_text(semantic_text)
            embedding = self.embeddings.embed(semantic_key)  # None when model unavailable
        now = time.time()
        record = CacheRecord(
            tool_name=tool_name,
            domain=domain,
            canonical_args=canonical_args,
            arg_hash=arg_hash or compute_arg_hash(canonical_args, NORMALIZE_ALL),
            semantic_key=semantic_key,
            result_payload=payload,
            created_at=now,
            last_accessed_at=now,
            ttl_seconds=int(ttl_seconds),
            invalidation_tags=list(tags or []),
            provenance=provenance or {"executing_bot": bot_id or "unknown", "tool_used": tool_name},
            embedding=embedding,
        )
        record_id = self.storage.save_record(record)
        self.maybe_sweep()
        self.telemetry.record_event(
            event_type=EventType.CACHE_WRITE,
            bot_id=bot_id,
            tool_name=tool_name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            record_id=record_id,
            metadata={"ttl_seconds": int(ttl_seconds), "tags": list(tags or [])},
        )
        return record_id

    def invalidate_tags(self, tags: List[str], domain: Optional[str] = None) -> int:
        t0 = time.perf_counter()
        purged = self.storage.tombstone_by_tags(tags=tags, domain=domain)
        self.telemetry.record_event(
            event_type=EventType.INVALIDATION,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"tags": tags, "domain": domain, "purged_count": purged},
        )
        return purged

    # ------------------------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------------------------

    def maybe_sweep(self, force: bool = False) -> int:
        """Drop expired records and old tombstones (throttled), then enforce max_records (LRU)."""
        removed = 0
        now = time.time()
        if force or (now - self._last_sweep) >= self.sweep_interval_seconds:
            with self._sweep_lock:
                self._last_sweep = now
                removed += self.storage.sweep(now=now, tombstone_grace_seconds=self.tombstone_grace_seconds)
        if self.max_records is not None and self.max_records >= 0:
            removed += self.storage.enforce_max_records(self.max_records)
        return removed

    def stats(self) -> Dict[str, Any]:
        out = dict(self.telemetry.get_aggregate_stats())
        out.update(
            {
                "records": self.storage.count(),
                "max_records": self.max_records,
                "similarity_threshold": self.similarity_threshold,
                "embedding": self.embeddings.info(),
            }
        )
        return out

    # ------------------------------------------------------------------------------------
    # Request/response API (kept for the dashboard and direct library use)
    # ------------------------------------------------------------------------------------

    def lookup(self, req: CacheLookupRequest) -> CacheLookupResponse:
        """Lookup where `canonical_args` are the state args and `query` is the semantic text."""
        try:
            arg_hash = compute_arg_hash(req.canonical_args, NORMALIZE_ALL)
        except Exception as exc:
            logger.error("Axiom cache lookup error (failing open): %s", exc, exc_info=True)
            return CacheLookupResponse(hit=False, best_similarity_seen=0.0, reason=FAIL_OPEN_REASON)
        return self.lookup_key(
            domain=req.domain,
            tool_name=req.tool_name,
            arg_hash=arg_hash,
            semantic_text=req.query,
            bot_id=req.bot_id,
            metadata={"query": req.query, "canonical_args": req.canonical_args},
        )

    def write(self, req: CacheWriteRequest) -> CacheWriteResponse:
        """Write a tool execution observation to Axiom."""
        ttl = get_ttl_for_request(domain=req.domain, tool_name=req.tool_name, requested_ttl=req.ttl_seconds)
        record_id = self.store(
            domain=req.domain,
            tool_name=req.tool_name,
            canonical_args=req.canonical_args,
            arg_hash=compute_arg_hash(req.canonical_args, NORMALIZE_ALL),
            semantic_text=req.query,
            payload=req.payload,
            ttl_seconds=ttl,
            tags=req.tags,
            provenance=req.provenance or {"executing_bot": req.source_bot, "tool_used": req.tool_name},
            bot_id=req.source_bot,
        )
        return CacheWriteResponse(record_id=record_id)

    def invalidate(self, req: CacheInvalidateRequest) -> CacheInvalidateResponse:
        """Tombstone records matching any of the given tags."""
        return CacheInvalidateResponse(purged_count=self.invalidate_tags(req.tags, req.domain))
