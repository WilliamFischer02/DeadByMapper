"""Nothing animates while nothing changes (docs/UI_DESIGN.md "Frame budget"): offscreen, the idle dashboard and pane
render (almost) no frames once the start has settled, and in a trial the pane repaints at most as often as its content
changes (30 Hz). The perf lane measured the dashboard at 109 fps with the game closed (the Game-link pip pulsed for
ever) and the pane at 112 fps in a demo trial (the status pip, the heartbeat tween, the tweens on every pose)."""

from __future__ import annotations

import os
import threading
import time

import pytest

from deadbymapper.core.events import (
    MatchState,
    MatchStateChanged,
    PoseEstimate,
    PoseStatus,
    Role,
    TerrorRadiusObserved,
    UserMapOverride,
)

pytestmark = pytest.mark.gui

S = 1_000_000_000
THOMPSON = "coldwind_farm.thompson_house"
SETTLE_S = 8.0  # the start's pulses (3 x 1.8 s at most) end within this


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
        assert done.wait(5.0)
    finally:
        unsubscribe()


def _counters(qt) -> dict[str, list[int]]:
    from PySide6.QtQuick import QQuickWindow

    frames: dict[str, list[int]] = {}
    for w in qt.topLevelWindows():
        if isinstance(w, QQuickWindow):
            n = frames.setdefault(w.title() or "?", [0])
            w.frameSwapped.connect(lambda n=n: n.__setitem__(0, n[0] + 1))
    return frames


def _running_forever(qt) -> list[str]:
    from PySide6.QtCore import QObject

    out = []
    for w in qt.topLevelWindows():
        for o in w.findChildren(QObject):
            if "Animation" in o.metaObject().className() and o.property("running") and o.property("loops") == -1:
                out.append(f"{w.title()}: {o.metaObject().className()} under {o.parent().metaObject().className()}")
    return out


def _spin(qt, seconds: float, each=None) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qt.processEvents()
        if each is not None:
            each()
        time.sleep(0.005)


def test_the_idle_dashboard_and_pane_render_almost_nothing(qt, live):
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)  # its own 30 Hz timer drives it: nothing here calls refresh
    engine, warnings = _load(bridge)
    _spin(qt, SETTLE_S)
    assert _running_forever(qt) == []
    frames = _counters(qt)
    _spin(qt, 2.0)
    counted = {k: v[0] for k, v in frames.items()}
    assert all(n < 10 for n in counted.values()), counted
    assert warnings == []
    del engine


def test_in_a_trial_the_pane_repaints_at_most_as_often_as_its_content_changes(qt, live):
    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    _publish(
        app,
        MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.LOADING),
        MatchStateChanged(ts_ns=app.clock.now_ns() + 1, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=app.clock.now_ns() + 2, map_id=THOMPSON),
    )
    step = {"i": 0, "next": 0.0, "beat": 0.0}

    def walk() -> None:  # a pose every 1/60 s: walking and turning, faster than the pane may repaint
        now = time.monotonic()
        if now >= step["beat"]:  # the heartbeat is heard all along (it beats at 10 Hz in the bridge's refresh)
            step["beat"] = now + 1.0
            app.bus.publish(TerrorRadiusObserved(ts_ns=app.clock.now_ns(), tier=2, bpm=110.0))
        if now < step["next"]:
            return
        step["next"] = now + 1 / 60
        i = step["i"] = step["i"] + 1
        app.bus.publish(
            PoseEstimate(
                ts_ns=app.clock.now_ns(),
                status=PoseStatus.NO_FIX,
                x=0.08 * i,
                y=0.02 * i,
                heading_deg=(2.0 * i) % 360.0,
                heading_sigma_deg=5.0,
                relative=True,
                display="none",
            )
        )

    _spin(qt, SETTLE_S, walk)
    assert bridge.aroundOn and bridge.terror.get("active")
    # offscreen only: the software scene graph does not clip Shapes, so the view is a LAYER there (AroundView
    # softClip), and a layer costs a second frame per change. The real pane (RHI) has no layer: count without it.
    from PySide6.QtCore import QObject
    from PySide6.QtQml import QQmlProperty

    pane = [w for w in qt.topLevelWindows() if w.title() == "DeadByMapper - Minimap"][-1]
    QQmlProperty(pane.findChild(QObject, "aroundView"), "layer.enabled").write(False)
    _spin(qt, 0.3, walk)
    frames = _counters(qt)
    ticks, beats = [0], [0]
    bridge._timer.timeout.connect(lambda: ticks.__setitem__(0, ticks[0] + 1))
    bridge.heartBeatChanged.connect(lambda: beats.__setitem__(0, beats[0] + 1))
    _spin(qt, 2.0, walk)
    counted = {k: v[0] for k, v in frames.items()}
    pane = counted.pop("DeadByMapper - Minimap", 0)
    assert pane > 10  # it does follow the player
    # One frame per refresh of the bridge, one more per heartbeat beat (its pulse) - and none of its own in between.
    # Counted against the bridge's own ticks, not against the clock: how often a 33 ms timer fires is the platform's
    # business (this loop on Windows: about 43 ticks and 57 frames in 2 s; Linux CI: 63 and 84, which a fixed "70"
    # called a failure although the pane did exactly the same per tick).
    # Measured excess over ticks + beats: 2 frames here on Windows, 3 in WSL, 7 on GitHub's Linux machine (88 against
    # 62 + 19) - a few one-off changes (the HUD line, the end of a pulse). The faults this test is for doubled or
    # quadrupled the count (112 frames a second), so a tenth and a handful on top loses nothing.
    assert pane <= 1.1 * (ticks[0] + beats[0]) + 8, (pane, ticks[0], beats[0])
    assert ticks[0] <= 70, ticks[0]  # the bridge refreshes at 30 Hz at most
    assert all(n < 20 for n in counted.values()), counted  # the dashboard behind it: next to nothing
    assert warnings == []
    del engine
