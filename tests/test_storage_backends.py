"""Storage, eviction and embedding-cache behavior, identical for both backends (unit)."""

from __future__ import annotations

import sqlite3
import time

import pytest

from axiom.cache import AxiomCache
from axiom.embeddings import BACKEND_FALLBACK, EmbeddingEngine, EmbeddingModelUnavailable
from axiom.models import CacheRecord
from axiom.storage import InMemoryStorage, SQLiteStorage


@pytest.fixture(params=["memory", "sqlite"])
def storage(request, tmp_path):
    s = InMemoryStorage() if request.param == "memory" else SQLiteStorage(str(tmp_path / "s.db"))
    yield s
    s.close()


def rec(i: int, **kw) -> CacheRecord:
    d = dict(tool_name="t", domain="d", canonical_args={"i": i}, semantic_key="", result_payload={"i": i})
    d.update(kw)
    return CacheRecord(**d)


def no_model_engine() -> EmbeddingEngine:
    return EmbeddingEngine(model_name="/nonexistent/model", require_model=False)


def test_lookup_by_hash_returns_only_matching_records(storage):
    a, b = rec(1), rec(2)
    storage.save_record(a)
    storage.save_record(b)
    got = storage.get_by_hash("d", "t", a.arg_hash)
    assert [r.record_id for r in got] == [a.record_id]
    assert storage.get_by_hash("d", "other", a.arg_hash) == []


def test_sweep_removes_expired_and_tombstoned_records(storage):
    now = time.time()
    expired = rec(1, created_at=now - 100, ttl_seconds=10)
    live = rec(2, ttl_seconds=600, invalidation_tags=["keep"])
    doomed = rec(3, ttl_seconds=600, invalidation_tags=["Drop"])
    for r in (expired, live, doomed):
        storage.save_record(r)
    assert storage.tombstone_by_tags([" drop "]) == 1
    assert storage.sweep(now=time.time() + 1, tombstone_grace_seconds=0) == 2
    assert [r.record_id for r in storage.get_all_records()] == [live.record_id]


def test_tombstones_survive_sweep_during_grace_period(storage):
    r = rec(1, invalidation_tags=["x"])
    storage.save_record(r)
    storage.tombstone_by_tags(["x"])
    assert storage.sweep(tombstone_grace_seconds=300) == 0
    assert storage.get_record(r.record_id).is_tombstoned


def test_max_records_evicts_least_recently_used_first(storage):
    base = time.time()
    recs = [rec(i, created_at=base, last_accessed_at=base + i) for i in range(5)]
    for r in recs:
        storage.save_record(r)
    storage.touch(recs[0].record_id, now=base + 100)  # oldest becomes most recently used
    assert storage.enforce_max_records(3) == 2
    left = {r.record_id for r in storage.get_all_records()}
    assert left == {recs[0].record_id, recs[3].record_id, recs[4].record_id}


def test_cache_enforces_max_records_on_write(storage):
    cache = AxiomCache(storage=storage, embedding_engine=no_model_engine(), max_records=3)
    for i in range(10):
        cache.store("d", "t", {"i": i}, {"i": i}, 600)
    assert storage.count() == 3


def test_cache_tombstoned_and_expired_records_are_not_served(storage):
    cache = AxiomCache(storage=storage, embedding_engine=no_model_engine())
    from axiom.compatibility import compute_arg_hash

    h = compute_arg_hash({"i": 1})
    cache.store("d", "t", {"i": 1}, {"v": 1}, 600, h, None, ["tag"])
    assert cache.lookup_key("d", "t", h).hit
    cache.invalidate_tags(["tag"])
    assert not cache.lookup_key("d", "t", h).hit
    h2 = compute_arg_hash({"i": 2})
    cache.store("d", "t", {"i": 2}, {"v": 2}, 1, h2)
    for r in storage.get_by_hash("d", "t", h2):
        r.created_at -= 5
        storage.save_record(r)
    assert cache.lookup_key("d", "t", h2).reason == "expired"


def test_sqlite_uses_one_connection_and_close_releases_it(tmp_path, monkeypatch):
    calls = []
    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: calls.append(a) or real(*a, **k))
    s = SQLiteStorage(str(tmp_path / "one.db"))
    for i in range(20):
        s.save_record(rec(i))
        s.get_by_hash("d", "t", "x")
        s.count()
    assert len(calls) == 1
    conn = s._conn
    s.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")
    with pytest.raises(RuntimeError):
        s.count()


def test_sqlite_data_survives_reopening_the_file(tmp_path):
    path = str(tmp_path / "persist.db")
    s = SQLiteStorage(path)
    r = rec(1, invalidation_tags=["a"], embedding=[0.1, 0.2])
    s.save_record(r)
    s.close()
    s2 = SQLiteStorage(path)
    got = s2.get_record(r.record_id)
    assert got is not None and got.result_payload == {"i": 1} and got.embedding == [0.1, 0.2]
    assert got.arg_hash == r.arg_hash
    s2.close()


class _FakeModel:
    def encode(self, text, **kw):
        import numpy as np

        v = np.zeros(8)
        v[hash(text) % 8] = 1.0
        return v


def test_embedding_cache_is_bounded_lru():
    e = EmbeddingEngine(cache_size=3)
    e._model, e._load_attempted = _FakeModel(), True
    for i in range(10):
        e.embed(f"text {i}")
    assert len(e._cache) == 3
    assert list(e._cache) == ["text 7", "text 8", "text 9"]
    e.embed("text 7")
    e.embed("text 10")
    assert "text 7" in e._cache and "text 8" not in e._cache


def test_unavailable_model_reports_fallback_and_logs_once(caplog):
    e = no_model_engine()
    with caplog.at_level("WARNING"):
        assert e.backend == BACKEND_FALLBACK
        assert e.embed("x") is None
        assert e.backend == BACKEND_FALLBACK
    warnings = [r for r in caplog.records if "could not be loaded" in r.getMessage()]
    assert len(warnings) == 1
    assert e.info()["backend"] == "fallback" and e.load_error


def test_require_model_raises_when_unavailable():
    e = EmbeddingEngine(model_name="/nonexistent/model", require_model=True)
    with pytest.raises(EmbeddingModelUnavailable):
        e.load()
    with pytest.raises(EmbeddingModelUnavailable):
        _ = e.backend


def test_fallback_semantic_matching_is_exact_after_normalization(storage):
    cache = AxiomCache(storage=storage, embedding_engine=no_model_engine())
    cache.store("d", "t", {}, {"v": 1}, 600, "h", "Find FAA restrictions")
    assert cache.lookup_key("d", "t", "h", "  find faa   RESTRICTIONS").hit
    assert not cache.lookup_key("d", "t", "h", "Are there FAA restrictions?").hit
