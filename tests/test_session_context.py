"""The first events of a learn session are written while the bus thread may be clearing the trial's map."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from deadbymapper.core.events import MapIdentified, MapSource, MatchState, Role
from deadbymapper.learn_capture import LearnCapture


class _MapClearedWhileRead:
    """An app whose map is cleared (bus thread) right after it was read once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc = self._win = self._gs_evt = None
        self.clock = SimpleNamespace(now_ns=lambda: 5)
        self.state_machine = SimpleNamespace(state=MatchState.IN_MATCH, role=Role.SURVIVOR, manual=False)
        self._reads = 0

    @property
    def _map_evt(self) -> MapIdentified | None:
        self._reads += 1
        if self._reads > 1:
            return None
        return MapIdentified(ts_ns=1, map_id="azarovs_resting_place", confidence=1.0, source=MapSource.OCR_INTRO)


def test_a_map_cleared_while_the_context_is_written_does_not_stop_the_session():
    written: list[object] = []
    app = _MapClearedWhileRead()
    LearnCapture.write_session_context(
        SimpleNamespace(app=app),  # type: ignore[arg-type]
        SimpleNamespace(write=written.append),  # type: ignore[arg-type]
    )
    assert [type(e).__name__ for e in written] == ["MatchStateChanged", "MapIdentified"]
    assert all(e.ts_ns == 5 for e in written)  # type: ignore[attr-defined]
