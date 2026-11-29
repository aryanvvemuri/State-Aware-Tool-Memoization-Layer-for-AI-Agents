"""Storage backends for Axiom memoized tool executions.

Both backends index records on (domain, tool_name, arg_hash) so a lookup never scans
unrelated records, support tag-based tombstoning, and support eviction: expired records
and tombstones past a grace period are dropped by `sweep()`, and `enforce_max_records()`
evicts least-recently-used records above a cap.

Methods are synchronous and thread-safe; the proxy calls them via `asyncio.to_thread`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Set, Tuple

from axiom.models import CacheRecord


def _norm_tags(tags: List[str]) -> Set[str]:
    return {t.strip().lower() for t in tags if t and t.strip()}


class StorageInterface:
    """Interface for Axiom storage engines."""

    def save_record(self, record: CacheRecord) -> str:
        raise NotImplementedError

    def get_record(self, record_id: str) -> Optional[CacheRecord]:
        raise NotImplementedError

    def get_by_hash(self, domain: str, tool_name: str, arg_hash: str) -> List[CacheRecord]:
        """All records (including expired / tombstoned, for diagnostics) with this key."""
        raise NotImplementedError

    def has_tool_records(self, domain: str, tool_name: str) -> bool:
        raise NotImplementedError

    def get_candidates(self, domain: str, tool_name: str) -> List[CacheRecord]:
        raise NotImplementedError

    def touch(self, record_id: str, now: Optional[float] = None) -> None:
        """Mark a record as recently used (LRU)."""
        raise NotImplementedError

    def tombstone_by_tags(self, tags: List[str], domain: Optional[str] = None) -> int:
        raise NotImplementedError

    def sweep(self, now: Optional[float] = None, tombstone_grace_seconds: float = 0.0) -> int:
        """Delete expired records and tombstones older than the grace period. Returns count deleted."""
        raise NotImplementedError

    def enforce_max_records(self, max_records: int) -> int:
        """Evict least-recently-used records until at most `max_records` remain."""
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def get_all_records(self) -> List[CacheRecord]:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class InMemoryStorage(StorageInterface):
    """Thread-safe in-memory storage with hash index and O(1) LRU ordering."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # Insertion/access ordered: least recently used first.
        self._records: "OrderedDict[str, CacheRecord]" = OrderedDict()
        self._by_key: Dict[Tuple[str, str, str], Set[str]] = {}
        self._by_tool: Dict[Tuple[str, str], Set[str]] = {}

    def _index_add(self, rec: CacheRecord) -> None:
        self._by_key.setdefault((rec.domain, rec.tool_name, rec.arg_hash), set()).add(rec.record_id)
        self._by_tool.setdefault((rec.domain, rec.tool_name), set()).add(rec.record_id)

    def _index_remove(self, rec: CacheRecord) -> None:
        k = (rec.domain, rec.tool_name, rec.arg_hash)
        ids = self._by_key.get(k)
        if ids is not None:
            ids.discard(rec.record_id)
            if not ids:
                del self._by_key[k]
        t = (rec.domain, rec.tool_name)
        ids = self._by_tool.get(t)
        if ids is not None:
            ids.discard(rec.record_id)
            if not ids:
                del self._by_tool[t]

    def _delete(self, record_id: str) -> None:
        rec = self._records.pop(record_id, None)
        if rec is not None:
            self._index_remove(rec)

    def save_record(self, record: CacheRecord) -> str:
        with self._lock:
            if record.record_id in self._records:
                self._delete(record.record_id)
            self._records[record.record_id] = record
            self._index_add(record)
            return record.record_id

    def get_record(self, record_id: str) -> Optional[CacheRecord]:
        with self._lock:
            return self._records.get(record_id)

    def get_by_hash(self, domain: str, tool_name: str, arg_hash: str) -> List[CacheRecord]:
        with self._lock:
            ids = self._by_key.get((domain, tool_name, arg_hash), ())
            return [self._records[i] for i in ids]

    def has_tool_records(self, domain: str, tool_name: str) -> bool:
        with self._lock:
            return bool(self._by_tool.get((domain, tool_name)))

    def get_candidates(self, domain: str, tool_name: str) -> List[CacheRecord]:
        with self._lock:
            ids = self._by_tool.get((domain, tool_name), ())
            return [self._records[i] for i in ids]

    def touch(self, record_id: str, now: Optional[float] = None) -> None:
        with self._lock:
            rec = self._records.get(record_id)
            if rec is not None:
                rec.last_accessed_at = now if now is not None else time.time()
                self._records.move_to_end(record_id)

    def tombstone_by_tags(self, tags: List[str], domain: Optional[str] = None) -> int:
        search = _norm_tags(tags)
        if not search:
            return 0
        now = time.time()
        purged = 0
        with self._lock:
            for rec in self._records.values():
                if domain and rec.domain != domain:
                    continue
                if rec.is_tombstoned:
                    continue
                if search.intersection(_norm_tags(rec.invalidation_tags)):
                    rec.is_tombstoned = True
                    rec.tombstoned_at = now
                    purged += 1
        return purged

    def sweep(self, now: Optional[float] = None, tombstone_grace_seconds: float = 0.0) -> int:
        now = now if now is not None else time.time()
        with self._lock:
            doomed = [
                r.record_id
                for r in self._records.values()
                if (now - r.created_at) > r.ttl_seconds
                or (r.is_tombstoned and (now - (r.tombstoned_at or now)) >= tombstone_grace_seconds)
            ]
            for rid in doomed:
                self._delete(rid)
            return len(doomed)

    def enforce_max_records(self, max_records: int) -> int:
        evicted = 0
        with self._lock:
            while max_records >= 0 and len(self._records) > max_records:
                rid = next(iter(self._records))
                self._delete(rid)
                evicted += 1
        return evicted

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def get_all_records(self) -> List[CacheRecord]:
        with self._lock:
            return list(self._records.values())

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._by_key.clear()
            self._by_tool.clear()


_COLUMNS = (
    "record_id, tool_name, domain, arg_hash, canonical_args_json, semantic_key, result_payload_json, "
    "created_at, last_accessed_at, ttl_seconds, invalidation_tags_json, provenance_json, is_tombstoned, "
    "tombstoned_at, embedding_json"
)


class SQLiteStorage(StorageInterface):
    """Durable SQLite storage: one persistent connection (WAL mode), indexed on arg_hash."""

    def __init__(self, db_path: str = "axiom.db"):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(
            db_path, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_db()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStorage is closed")
        return self._conn

    def _init_db(self) -> None:
        with self._lock:
            c = self.conn
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    canonical_args_json TEXT NOT NULL,
                    semantic_key TEXT NOT NULL,
                    result_payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    ttl_seconds INTEGER NOT NULL,
                    invalidation_tags_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    is_tombstoned INTEGER NOT NULL DEFAULT 0,
                    embedding_json TEXT
                )
                """
            )
            # Migrate databases created before arg_hash / LRU / tombstone timestamps existed.
            existing = {r["name"] for r in c.execute("PRAGMA table_info(records)")}
            for col, ddl in (
                ("arg_hash", "TEXT NOT NULL DEFAULT ''"),
                ("last_accessed_at", "REAL NOT NULL DEFAULT 0"),
                ("tombstoned_at", "REAL"),
            ):
                if col not in existing:
                    c.execute(f"ALTER TABLE records ADD COLUMN {col} {ddl}")
            c.execute("CREATE INDEX IF NOT EXISTS idx_domain_tool ON records(domain, tool_name)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_key ON records(domain, tool_name, arg_hash)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_lru ON records(last_accessed_at)")

    def _row_to_record(self, row: sqlite3.Row) -> CacheRecord:
        return CacheRecord(
            record_id=row["record_id"],
            tool_name=row["tool_name"],
            domain=row["domain"],
            arg_hash=row["arg_hash"],
            canonical_args=json.loads(row["canonical_args_json"]),
            semantic_key=row["semantic_key"],
            result_payload=json.loads(row["result_payload_json"]),
            created_at=row["created_at"],
            last_accessed_at=row["last_accessed_at"],
            ttl_seconds=row["ttl_seconds"],
            invalidation_tags=json.loads(row["invalidation_tags_json"]),
            provenance=json.loads(row["provenance_json"]),
            is_tombstoned=bool(row["is_tombstoned"]),
            tombstoned_at=row["tombstoned_at"],
            embedding=json.loads(row["embedding_json"]) if row["embedding_json"] else None,
        )

    def save_record(self, record: CacheRecord) -> str:
        with self._lock:
            self.conn.execute(
                f"INSERT OR REPLACE INTO records ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.record_id,
                    record.tool_name,
                    record.domain,
                    record.arg_hash,
                    json.dumps(record.canonical_args),
                    record.semantic_key,
                    json.dumps(record.result_payload),
                    record.created_at,
                    record.last_accessed_at,
                    record.ttl_seconds,
                    json.dumps(record.invalidation_tags),
                    json.dumps(record.provenance),
                    1 if record.is_tombstoned else 0,
                    record.tombstoned_at,
                    json.dumps(record.embedding) if record.embedding else None,
                ),
            )
            return record.record_id

    def get_record(self, record_id: str) -> Optional[CacheRecord]:
        with self._lock:
            row = self.conn.execute("SELECT * FROM records WHERE record_id = ?", (record_id,)).fetchone()
            return self._row_to_record(row) if row else None

    def get_by_hash(self, domain: str, tool_name: str, arg_hash: str) -> List[CacheRecord]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM records WHERE domain = ? AND tool_name = ? AND arg_hash = ?",
                (domain, tool_name, arg_hash),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def has_tool_records(self, domain: str, tool_name: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM records WHERE domain = ? AND tool_name = ? LIMIT 1", (domain, tool_name)
            ).fetchone()
            return row is not None

    def get_candidates(self, domain: str, tool_name: str) -> List[CacheRecord]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM records WHERE domain = ? AND tool_name = ?", (domain, tool_name)
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def touch(self, record_id: str, now: Optional[float] = None) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE records SET last_accessed_at = ? WHERE record_id = ?",
                (now if now is not None else time.time(), record_id),
            )

    def tombstone_by_tags(self, tags: List[str], domain: Optional[str] = None) -> int:
        search = _norm_tags(tags)
        if not search:
            return 0
        with self._lock:
            query = "SELECT record_id, invalidation_tags_json FROM records WHERE is_tombstoned = 0"
            params: List[str] = []
            if domain:
                query += " AND domain = ?"
                params.append(domain)
            ids = [
                r["record_id"]
                for r in self.conn.execute(query, params).fetchall()
                if search.intersection(_norm_tags(json.loads(r["invalidation_tags_json"])))
            ]
            if ids:
                now = time.time()
                with self.conn:
                    self.conn.executemany(
                        "UPDATE records SET is_tombstoned = 1, tombstoned_at = ? WHERE record_id = ?",
                        [(now, rid) for rid in ids],
                    )
            return len(ids)

    def sweep(self, now: Optional[float] = None, tombstone_grace_seconds: float = 0.0) -> int:
        now = now if now is not None else time.time()
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM records WHERE (? - created_at) > ttl_seconds "
                "OR (is_tombstoned = 1 AND (? - COALESCE(tombstoned_at, ?)) >= ?)",
                (now, now, now, tombstone_grace_seconds),
            )
            return cur.rowcount

    def enforce_max_records(self, max_records: int) -> int:
        with self._lock:
            n = self.count()
            excess = n - max_records
            if max_records < 0 or excess <= 0:
                return 0
            cur = self.conn.execute(
                "DELETE FROM records WHERE record_id IN "
                "(SELECT record_id FROM records ORDER BY last_accessed_at ASC LIMIT ?)",
                (excess,),
            )
            return cur.rowcount

    def count(self) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM records").fetchone()[0])

    def get_all_records(self) -> List[CacheRecord]:
        with self._lock:
            return [self._row_to_record(r) for r in self.conn.execute("SELECT * FROM records").fetchall()]

    def clear(self) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM records")

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
