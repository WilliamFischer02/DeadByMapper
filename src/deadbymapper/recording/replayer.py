"""Deterministic replay of a recorded session into a (synchronous) bus."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

from ..core.bus import EventBus
from ..core.clock import ManualClock
from ..core.events import Event, MatchStateChanged, PoseEstimate, from_record
from .events_file import open_events

log = logging.getLogger(__name__)


def read_events(
    session_dir: Path,
    *,
    skip_types: tuple[type, ...] = (PoseEstimate, MatchStateChanged),
    skipped: dict[str, int] | None = None,
) -> Iterator[Event]:
    """Yield recorded events. Derived outputs (PoseEstimate and MatchStateChanged by default) are
    skipped so the pipeline under test regenerates them (the state machine runs in every mode).
    A record this build cannot read - an unknown event type (KeyError) or an unknown enum value
    (ValueError), both written by a newer app or recorder - is skipped and counted in ``skipped``
    (``unknown_type`` / ``unknown_value``); the rest of the session is replayed."""
    counts = skipped if skipped is not None else {}
    with open_events(session_dir) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                e = from_record(rec)
            except KeyError:
                counts["unknown_type"] = counts.get("unknown_type", 0) + 1
                continue
            except ValueError:
                counts["unknown_value"] = counts.get("unknown_value", 0) + 1
                continue
            if not isinstance(e, skip_types):
                yield e
    if counts:
        log.info("%s: skipped records this build cannot read: %s", session_dir.name, counts)


def replay(session_dir: Path, bus: EventBus, clock: ManualClock, *, realtime: bool = False, speed: float = 1.0) -> int:
    n = 0
    t0_wall = time.perf_counter()
    t0_evt: int | None = None
    for e in read_events(session_dir):
        if t0_evt is None:
            t0_evt = e.ts_ns
        if realtime:
            target = (e.ts_ns - t0_evt) / 1e9 / speed
            delay = target - (time.perf_counter() - t0_wall)
            if delay > 0:
                time.sleep(delay)
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
        n += 1
    return n
