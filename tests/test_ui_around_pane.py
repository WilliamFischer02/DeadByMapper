"""The pane's "around you" view, offscreen (docs/UI_DESIGN.md "Around you"): a sharp dot from the first second, the
trial's own finds in the route frame, the published map as an inset, a carry starts a new segment, a held LOCK hands
the pane to the map - with zero QML warnings. GUI tests wait for a RESULT, never for a number of pumps."""

from __future__ import annotations

import os
import threading
import time

import pytest

from deadbymapper.core.events import (
    CheckpointObserved,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
    Role,
    UserMapOverride,
    UserMark,
)

S = 1_000_000_000
THOMPSON = "coldwind_farm.thompson_house"  # outline only
ARENA = "test_realm.test_arena"
PANE = "DeadByMapper - Minimap"


@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


@pytest.fixture
def live(monkeypatch):
    import deadbymapper.app as app_mod
    from deadbymapper.config.settings import Settings

    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)  # no Win32 sensors in CI
    settings = Settings()
    settings.ui.map_view = "2d"
    assert settings.ui.pane_center == "you"  # the default
    app = app_mod.App("live", settings)
    app.start()
    yield app
    app.stop()


def _load(bridge):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.theme import theme

    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    assert engine.rootObjects(), warnings
    return engine, warnings


def _publish(app, *events) -> None:
    done = threading.Event()
    last = events[-1]
    unsubscribe = app.bus.subscribe(None, lambda e: done.set() if e is last else None)
    try:
        for e in events:
            app.bus.publish(e)
        assert done.wait(15.0), "the bus dispatcher did not get through the published events"
    finally:
        unsubscribe()


def _wait(qapp, bridge, cond, timeout: float = 8.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        bridge.refresh()
        if cond():
            return True
        time.sleep(0.01)
    return False


def _rel(t: float, x: float, y: float = 0.0, heading: float = 0.0) -> PoseEstimate:
    return PoseEstimate(
        ts_ns=int(t * S),
        status=PoseStatus.NO_FIX,
        x=x,
        y=y,
        heading_deg=heading,
        heading_sigma_deg=5.0,
        relative=True,
        display="none",
    )


def _walk(t0: float, x0: float, x1: float) -> list[PoseEstimate]:
    n = int(abs(x1 - x0) / 0.5)
    return [_rel(t0 + 0.1 * i, x0 + (x1 - x0) * i / n) for i in range(1, n + 1)]


@pytest.mark.gui
def test_around_you_from_the_first_second_a_carry_and_a_lock(qt, live, monkeypatch):
    from PySide6.QtCore import QObject

    import deadbymapper.ui.around as ar
    from deadbymapper.ui.bridge import AppBridge

    monkeypatch.setattr(ar, "TO_MAP_S", 0.3)
    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    now = lambda: app.clock.now_ns() / S  # noqa: E731
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns(), map_id=THOMPSON),
    )
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    find = lambda name: pane.findChild(QObject, name)  # noqa: E731
    # the first second: no pose at all yet - the dot is already there, the map is an inset saying so
    assert _wait(qt, bridge, lambda: bridge.aroundOn and bridge.map.get("id") == THOMPSON)
    view, dot, canvas, caption = find("aroundView"), find("aroundPlayer"), find("mapCanvas"), find("paneInsetCaption")
    assert _wait(qt, bridge, lambda: view.property("opacity") == 1.0)
    assert dot.property("visible") is True
    assert _wait(qt, bridge, lambda: canvas.property("width") < 0.5 * view.property("width"))  # the inset
    assert caption.property("text") == "no position yet"
    assert find("paneStatus").property("text") == "AROUND YOU"
    assert bridge.aroundAt["placed"] is False and bridge.aroundAt["heading"] == 0.0  # up = the start look

    # a generator worked on, then 40 m walked: it is a pointer with a coarse distance in the hint
    t = now()
    _publish(app, _rel(t, 0.0), CheckpointObserved(ts_ns=int((t + 0.05) * S), kind="generator", source="label"))
    _publish(app, *_walk(t + 0.1, 0.0, 41.0))
    assert _wait(qt, bridge, lambda: len(bridge.around.get("finds", [])) == 1 and bridge.aroundAt.get("arrows"))
    assert bridge.aroundAt["placed"] is True and bridge.aroundAt["heading"] == 0.0
    (arrow,) = bridge.aroundAt["arrows"]
    assert arrow["first"] and arrow["label"] == "40 m" and arrow["bearing"] == 270.0
    assert "Generator ~40 m" in find("paneHint").property("text")
    assert bridge.noted["generator"] == 0  # drawn: not in the tally

    # an F9 in "around you" is answered "on your route"
    _publish(app, UserMark(ts_ns=app.clock.now_ns(), kind="generator"))
    assert _wait(qt, bridge, lambda: bridge.hud.get("markWhere") == "route")

    # the killer carries the player: a new segment - nothing earlier is drawn, it is counted "before the carry"
    _publish(app, PlayerStatusObserved(ts_ns=app.clock.now_ns(), status=PlayerStatus.CARRIED))
    assert _wait(qt, bridge, lambda: bridge.around.get("seg") == 1 and bridge.around.get("finds") == [])
    assert _wait(
        qt, bridge, lambda: bridge.noted.get("generator") == 2 and bridge.noted.get("word") == "before the carry"
    )
    assert bridge.aroundAt["arrows"] == []

    # a LOCKED dot held: the map view takes over (TO_MAP_S shortened for the test)
    t = now()
    locked = [
        PoseEstimate(
            ts_ns=int((t + 0.1 * i) * S),
            status=PoseStatus.LOCKED,
            x=40.0,
            y=50.0,
            heading_deg=0.0,
            heading_sigma_deg=5.0,
            sigma_m=2.0,
            psi_deg=0.0,
            rel_xy=(41.0, 0.0),
            display="dot",
            confidence=0.9,
        )
        for i in range(3)
    ]
    _publish(app, *locked)
    assert _wait(qt, bridge, lambda: not bridge.aroundOn, timeout=5.0)
    assert _wait(qt, bridge, lambda: abs(canvas.property("width") - view.property("width")) < 1)
    assert _wait(qt, bridge, lambda: view.property("visible") is False)
    assert warnings == []
    del engine


@pytest.mark.gui
def test_around_you_in_3d_stands_models_and_the_player_may_keep_the_map(qt, live):
    from PySide6.QtCore import QObject

    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    bridge.setMapView("3d")
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns(), map_id=ARENA),
    )
    t = app.clock.now_ns() / S
    _publish(app, _rel(t, 0.0), CheckpointObserved(ts_ns=int((t + 0.05) * S), kind="generator", source="label"))
    _publish(app, *_walk(t + 0.1, 0.0, 8.0))
    assert _wait(qt, bridge, lambda: bridge.aroundOn and len(bridge.around.get("finds", [])) == 1)
    assert bridge.around["view3d"] is True and bridge.around["finds"][0]["faces"]
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    view = pane.findChild(QObject, "aroundView")
    assert _wait(qt, bridge, lambda: view.property("visible") is True and view.property("opacity") == 1.0)
    # the player prefers the map: no "around you", the map fills the view again
    bridge.setPaneCenter("map")
    assert app.settings.ui.pane_center == "map"
    assert _wait(qt, bridge, lambda: not bridge.aroundOn and bridge.around.get("finds") == [])
    bridge.setPaneCenter("you")
    assert _wait(qt, bridge, lambda: bridge.aroundOn)
    assert warnings == []
    del engine


def _bridge_only(qt, live):
    from deadbymapper.ui.bridge import AppBridge

    return AppBridge(live)


def _trial_with_a_carry_then_death(app, bridge, qt):
    now = lambda: app.clock.now_ns() / S  # noqa: E731
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.LOADING),
        MatchStateChanged(ts_ns=app.clock.now_ns() + 1, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns() + 2, map_id=THOMPSON),
    )
    t = now()
    _publish(app, _rel(t, 0.0), CheckpointObserved(ts_ns=int((t + 0.05) * S), kind="generator", source="label"))
    _publish(app, *_walk(t + 0.1, 0.0, 10.0))
    _publish(app, PlayerStatusObserved(ts_ns=app.clock.now_ns(), status=PlayerStatus.CARRIED))
    assert _wait(qt, bridge, lambda: bridge.aroundOn and bridge.noted.get("word") == "before the carry")
    _publish(app, PlayerStatusObserved(ts_ns=app.clock.now_ns(), status=PlayerStatus.DEAD))


@pytest.mark.gui
def test_after_the_own_end_and_while_spectating_the_view_is_off_and_the_tally_says_noted(qt, live):
    # review 16 (HIGH + MEDIUM): the own death turns the view off; SPECTATE (POST_MATCH -> IN_MATCH) never turns it
    # back on, and the spectated player's generator is not drawn as the player's own
    app = live
    bridge = _bridge_only(qt, live)
    _trial_with_a_carry_then_death(app, bridge, qt)
    assert _wait(qt, bridge, lambda: not bridge.aroundOn and bridge.noted.get("word") != "before the carry")
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.POST_MATCH),
        MatchStateChanged(ts_ns=app.clock.now_ns() + 1, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
    )
    t = app.clock.now_ns() / S
    _publish(app, _rel(t, 30.0), CheckpointObserved(ts_ns=int((t + 0.05) * S), kind="generator", source="label"))
    for _ in range(10):
        qt.processEvents()
        bridge.refresh()
    snap = app.snapshot().match
    assert snap.own_trial is False and len(snap.discovered) == 1
    assert bridge.aroundOn is False


@pytest.mark.gui
def test_the_trail_pieces_are_cached_and_the_view_keeps_its_content_through_the_fade_out(qt, live, monkeypatch):
    import deadbymapper.ui.around as ar
    import deadbymapper.ui.bridge as bmod

    app = live
    bridge = _bridge_only(qt, live)
    calls = []
    real = ar.trail_chunks
    monkeypatch.setattr(ar, "trail_chunks", lambda *a: calls.append(1) or real(*a))
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns() + 1, map_id=THOMPSON),
    )
    t = app.clock.now_ns() / S
    _publish(app, *_walk(t, 0.0, 30.0))
    assert _wait(qt, bridge, lambda: bridge.aroundOn and bridge.aroundAt.get("walked", 0) >= 29)
    calls.clear()
    for _ in range(12):  # standing still: four rebuild ticks, no new piece of trail
        bridge.refresh()
    assert len(calls) == 0
    # the own end: the view goes off at once, its content stays through the fade-out, then empties
    _publish(app, PlayerStatusObserved(ts_ns=app.clock.now_ns(), status=PlayerStatus.ESCAPED))
    assert _wait(qt, bridge, lambda: not bridge.aroundOn)
    assert bridge.aroundAt != {}
    monkeypatch.setattr(bmod, "AROUND_FADE_S", 0.0)
    bridge.refresh()
    assert bridge.aroundAt == {}


@pytest.mark.gui
def test_a_rough_turn_rate_is_one_quiet_line_in_the_hint(qt, live):
    from PySide6.QtCore import QObject

    app = live
    bridge = _bridge_only(qt, live)
    engine, warnings = _load(bridge)
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns() + 1, map_id=THOMPSON),
    )
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    assert _wait(qt, bridge, lambda: bridge.aroundOn and bridge.calibration.get("source"))
    hint = pane.findChild(QObject, "paneHint")
    if bridge.calibration.get("rough"):
        assert _wait(qt, bridge, lambda: "Turn rate" in hint.property("text"))
    else:
        assert "Turn rate" not in hint.property("text")
    assert warnings == []
    del engine


@pytest.mark.gui
def test_after_the_end_the_pane_draws_the_own_route_or_drops_the_route_sentence(qt, live):
    from PySide6.QtCore import QObject

    app = live
    bridge = _bridge_only(qt, live)
    engine, warnings = _load(bridge)
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    find = lambda name: pane.findChild(QObject, name)  # noqa: E731
    # no route at all: the outcome without "this was your route"
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns() + 1, map_id=THOMPSON),
        PlayerStatusObserved(ts_ns=app.clock.now_ns() + 2, status=PlayerStatus.ESCAPED),
    )
    assert _wait(qt, bridge, lambda: find("paneStatus").property("text") == "ESCAPED")
    assert bridge.aroundReview == {} and "route" not in find("paneHint").property("text")
    # a trial with a route, a carry and an escape: the whole route in the route frame, start and end, no tally
    _trial_with_a_carry_then_death(app, bridge, qt)
    assert _wait(qt, bridge, lambda: len(bridge.aroundReview.get("segs", [])) >= 1)
    view = find("aroundView")
    assert _wait(qt, bridge, lambda: view.property("review") is True and view.property("opacity") == 1.0)
    assert find("aroundStart").property("visible") is True and find("aroundEnd").property("visible") is True
    assert find("aroundPlayer").property("visible") is False
    assert "this was your route" in find("paneHint").property("text")
    assert find("paneNoted").property("visible") is False
    assert warnings == []
    del engine


@pytest.mark.gui
def test_a_relink_brings_the_old_trail_back_faded_in(qt, live):
    from PySide6.QtCore import QObject

    app = live
    bridge = _bridge_only(qt, live)
    engine, warnings = _load(bridge)
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    now = lambda: app.clock.now_ns() / S  # noqa: E731
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns() + 1, map_id=THOMPSON),
    )
    t = now()
    _publish(app, *_walk(t, 0.0, 20.0))
    _publish(app, PlayerStatusObserved(ts_ns=app.clock.now_ns(), status=PlayerStatus.CARRIED))
    t = now()
    _publish(app, *_walk(t, 20.0, 30.0))
    assert _wait(qt, bridge, lambda: bridge.aroundOn and bridge.around.get("seg") == 1)
    assert bridge.aroundLinked == []
    assert app.model.relink(0, 1, 0.0, (5.0, 0.0), 3.0) == "linked"
    assert _wait(qt, bridge, lambda: len(bridge.aroundLinked) == 1)
    rep = pane.findChild(QObject, "aroundLinked")
    assert _wait(qt, bridge, lambda: rep.property("count") == 1)
    assert warnings == []
    del engine
