"""Run the real Axiom proxy (`axiom.server.main`) with cache faults injected at runtime.

Faults are read from the file named by AXIOM_TEST_FAULT_FILE on every call, so a test can
switch them on and off while the proxy process keeps running. The file holds a
comma-separated subset of:

  lookup   storage index reads raise (get_by_hash)
  store    storage writes raise (save_record)
  embed    the embedding engine raises
  tombstone  tag invalidation raises

Nothing else is changed: transports, upstream sessions, policy, single-flight and the
proxy's own fail-open handling are the production code.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from axiom import embeddings, storage  # noqa: E402

FAULT_FILE = os.environ["AXIOM_TEST_FAULT_FILE"]


def _active(name: str) -> bool:
    try:
        with open(FAULT_FILE) as f:
            return name in {p.strip() for p in f.read().split(",")}
    except FileNotFoundError:
        return False


def _wrap(cls, method: str, fault: str) -> None:
    orig = getattr(cls, method)

    def wrapper(self, *a, **kw):  # type: ignore[no-untyped-def]
        if _active(fault):
            raise RuntimeError(f"injected {fault} fault in {cls.__name__}.{method}")
        return orig(self, *a, **kw)

    setattr(cls, method, wrapper)


for _cls in (storage.InMemoryStorage, storage.SQLiteStorage):
    _wrap(_cls, "get_by_hash", "lookup")
    _wrap(_cls, "save_record", "store")
    _wrap(_cls, "tombstone_by_tags", "tombstone")
_wrap(embeddings.EmbeddingEngine, "embed", "embed")

from axiom.server import main  # noqa: E402

if __name__ == "__main__":
    main()
