"""Records every bus event to ``<session>/events.jsonl`` (+ meta.json, optional frames video).

Session layout (docs/DATA_COLLECTION.md):
    recordings/2026-11-08_013000/
        meta.json        app version, record schema, settings snapshot, notes
        events.jsonl     one JSON object per event, in publish order
        frames.mp4       optional downscaled capture (perception fps), frame i <-> frames.idx line i
        frames.idx       ts_ns per video frame
Player hotkey marks (F9 generator, F10 exit gate, F8 note) are ``UserMark`` events inside
events.jsonl - they are the ground-truth labels. Summarise a session: ``tools/recording_info.py``.
Only gated input is ever recorded (input/privacy.py). Recordings may contain screen captures of YOUR
games: they stay local and are git-ignored.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__, buildinfo
from ..config.paths import recordings_dir
from ..core.bus import EventBus
from ..core.events import (
    RECORD_SCHEMA_VERSION,
    Event,
    MotionObserved,
    ScreenObserved,
    TerrorRadiusObserved,
    Tick,
    to_record,
)

# Clock ticks and per-frame observations: 60+ lines a second that say nothing new while the player sits
# in a menu (a game left in the main menu overnight wrote 170 MB of them). While the owner says the
# session is idle, one line per type every few seconds is kept as a trail; input, state changes, marks
# and health reports are never thinned.
THINNED_WHILE_IDLE: tuple[type, ...] = (Tick, ScreenObserved, TerrorRadiusObserved, MotionObserved)
IDLE_EVENT_GAP_NS = 5_000_000_000


class SessionRecorder:
    def __init__(
        self, root: Path | None = None, *, name: str | None = None, notes: str = "", meta: dict[str, Any] | None = None
    ) -> None:
        stamp = name or time.strftime("%Y-%m-%d_%H%M%S")
        self.dir = (root or recordings_dir()) / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = (self.dir / "events.jsonl").open("w", encoding="utf-8")
        self._lock = threading.Lock()
        self.count = 0
        self.thinned = 0
        # Set by the owner (learn mode: "the recorder is idling in a menu"); None = record everything.
        self.idle: Callable[[], bool] | None = None
        self._idle_last: dict[type, int] = {}
        (self.dir / "meta.json").write_text(
            json.dumps(
                {
                    "app_version": __version__,
                    "app_build": buildinfo.commit(),
                    "record_schema": RECORD_SCHEMA_VERSION,
                    "started_unix": time.time(),
                    "notes": notes,
                    **(meta or {}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._unsub = None

    def attach(self, bus: EventBus) -> None:
        self._unsub = bus.subscribe(None, self.write)

    def update_meta(self, changes: dict[str, Any]) -> None:
        """Merge ``changes`` into meta.json (e.g. learn mode switched on mid-session)."""
        path = self.dir / "meta.json"
        meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        meta.update(changes)
        path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def write(self, e: Event) -> None:
        idle = self.idle
        if idle is not None and isinstance(e, THINNED_WHILE_IDLE) and idle():
            last = self._idle_last.get(type(e))
            if last is not None and 0 <= e.ts_ns - last < IDLE_EVENT_GAP_NS:
                self.thinned += 1
                return
            self._idle_last[type(e)] = e.ts_ns
        line = json.dumps(to_record(e), separators=(",", ":"))
        with self._lock:
            self._f.write(line + "\n")
            self.count += 1

    def close(self) -> None:
        if self._unsub:
            self._unsub()
        with self._lock:
            self._f.close()
