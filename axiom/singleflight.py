"""Single-flight request coalescing for Axiom.

Concurrent callers asking for the same key share one execution. The work runs in its
own task, so a caller that is cancelled (e.g. a client disconnecting) only stops
waiting; it does not cancel the shared execution for the other callers. An exception
from the work propagates to every caller, and the in-flight key is always cleared when
the work finishes, so the next call starts a fresh execution.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from axiom.models import EventType
from axiom.telemetry import TelemetryLogger, global_telemetry

logger = logging.getLogger(__name__)


def compute_flight_key(tool_name: str, canonical_args: Dict[str, Any]) -> str:
    """Generate a deterministic hash key for a tool and canonical arguments."""
    sorted_args = json.dumps(canonical_args, sort_keys=True, default=str)
    h = hashlib.sha256(f"{tool_name}:{sorted_args}".encode("utf-8")).hexdigest()[:16]
    return f"{tool_name}:{h}"


class SingleFlightGroup:
    """Collapses concurrent executions with the same key into one (per event loop)."""

    def __init__(self, telemetry: Optional[TelemetryLogger] = None):
        self._in_flight: Dict[str, "asyncio.Task[Any]"] = {}
        self.telemetry = telemetry or global_telemetry

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)

    async def do(
        self,
        key: str,
        worker_fn: Callable[[], Awaitable[Any]],
        tool_name: Optional[str] = None,
        bot_id: Optional[str] = None,
    ) -> Tuple[Any, bool]:
        """Run `worker_fn` once per key among concurrent callers.

        Returns (result, was_leader). Followers record a SINGLE_FLIGHT_WAIT event.
        """
        t0 = time.perf_counter()
        task = self._in_flight.get(key)
        is_leader = task is None
        if is_leader:
            task = asyncio.ensure_future(worker_fn())
            self._in_flight[key] = task

            def _done(t: "asyncio.Task[Any]", _key: str = key) -> None:
                if self._in_flight.get(_key) is t:
                    del self._in_flight[_key]
                if not t.cancelled():
                    t.exception()  # mark retrieved; callers re-raise it themselves

            task.add_done_callback(_done)

        result = await asyncio.shield(task)

        if not is_leader:
            self.telemetry.record_event(
                event_type=EventType.SINGLE_FLIGHT_WAIT,
                bot_id=bot_id,
                tool_name=tool_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                metadata={"flight_key": key, "coalesced": True},
            )
        return result, is_leader

    async def execute(
        self,
        tool_name: str,
        canonical_args: Dict[str, Any],
        worker_fn: Callable[[], Awaitable[Any]],
        bot_id: str = "agent",
    ) -> Tuple[Any, bool]:
        """Backwards-compatible wrapper keyed on (tool_name, canonical_args)."""
        return await self.do(
            compute_flight_key(tool_name, canonical_args), worker_fn, tool_name=tool_name, bot_id=bot_id
        )
