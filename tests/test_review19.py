"""Two rules no test held before review 19: no trail is drawn through an area, and the app stores sound
only while the open stream is the game's own."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import deadbymapper.app as app_mod
from deadbymapper.app import App
from deadbymapper.capture.base import FrameMailbox
from deadbymapper.config.settings import Settings
from deadbymapper.core.events import PoseEstimate, PoseStatus
from deadbymapper.core.lifecycle import Service
from deadbymapper.ui.views.live import trail_view


def _pose(display: str) -> PoseEstimate:
    return PoseEstimate(
        ts_ns=1, status=PoseStatus.SEARCHING, x=20.0, y=30.0, psi_deg=0.0, rel_xy=(0.0, 0.0), display=display
    )


ROUTE = [(float(i), float(i)) for i in range(40)]
LOCALIZERS = {
    "route_points": SimpleNamespace(route_points=lambda: ROUTE, rel_path=[]),
    "breadcrumb": SimpleNamespace(route_points=list, rel_path=[(i, float(i), float(i)) for i in range(40)]),
}


@pytest.mark.parametrize("source", sorted(LOCALIZERS))
def test_no_trail_is_drawn_through_an_area(source):
    localizer = LOCALIZERS[source]
    assert len(trail_view(_pose("dot"), localizer)) > 10  # the same pose with a dot does have one
    for display in ("area", "none"):
        assert trail_view(_pose(display), localizer) == []


class _Capture(Service):
    name = "capture.fake"

    def __init__(self, bus, clock) -> None:
        super().__init__(bus, clock)
        self.mailbox = FrameMailbox()


def test_the_app_stores_sound_only_while_the_stream_is_the_games_own(monkeypatch):
    sound = SimpleNamespace(game_only=False)

    def build(self: App) -> None:
        self.capture = _Capture(self.bus, self.clock)
        self.services.add(self.capture)
        self.audio = sound

    monkeypatch.setattr(app_mod.App, "_build_live", build)
    app = App("live", Settings(), learn=True)
    app.start()
    try:
        assert app.media is not None
        assert app.media.audio_allowed() is False  # Windows fell back to every app's sound
        sound.game_only = True
        assert app.media.audio_allowed() is True
        sound.game_only = False  # and back, in the middle of a session
        assert app.media.audio_allowed() is False
        del sound.game_only  # a source that cannot say what it is
        assert app.media.audio_allowed() is False
    finally:
        app.stop()
