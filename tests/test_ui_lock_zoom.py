"""Zoom on lock (docs/UI_DESIGN.md "Zoom on lock"): the pane zooms in a little ONLY while a LOCKED dot is
shown, after the lock has held a moment (no pumping), centred on the player without space beyond the map's
border, and back out when the lock is lost. Never for an area, an estimate, a two-floor map, or with the
switch off."""

from __future__ import annotations

import os
import time

import pytest

pytestmark = pytest.mark.gui

PANE = "DeadByMapper - Minimap"
ARENA = "test_realm.test_arena"


@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


@pytest.fixture
def rig(qt, monkeypatch, tmp_path):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickItem

    import deadbymapper.app as app_mod
    from deadbymapper.config.paths import qml_dir
    from deadbymapper.config.settings import Settings
    from deadbymapper.core.events import MatchState, MatchStateChanged, Role, UserMapOverride
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    monkeypatch.setenv("DBM_USER_DIR", str(tmp_path))
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    settings = Settings()
    settings.learn.auto_digest = False
    settings.ui.pane_mode = "on"
    settings.ui.map_view = "2d"  # the 2-D geometry (3-D: tests/test_ui_map3d.py)
    settings.ui.pane_center = "map"  # the map view without a dot ("around you": tests/test_ui_around_pane.py)
    app = app_mod.App("live", settings)
    app.start()
    bridge = AppBridge(app)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    assert engine.rootObjects(), warnings
    now = app.clock.now_ns
    _publish(
        app,
        UserMapOverride(ts_ns=now(), map_id=ARENA),
        MatchStateChanged(ts_ns=now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
    )
    assert _wait(qt, bridge, lambda: bridge.map.get("id") == ARENA and bridge.mode == "match", 10.0)
    pane = next(w for w in qt.topLevelWindows() if w.title() == PANE)
    canvas = pane.findChild(QQuickItem, "mapCanvas")
    try:
        yield qt, app, bridge, canvas, warnings
    finally:
        for w in list(qt.topLevelWindows()):
            w.hide()
        del engine
        app.stop()


def _publish(app, *events) -> None:
    import threading

    done = threading.Event()
    last = events[-1]
    unsubscribe = app.bus.subscribe(None, lambda e: done.set() if e is last else None)
    try:
        for e in events:
            app.bus.publish(e)
        assert done.wait(15.0)
    finally:
        unsubscribe()
    time.sleep(0.02)


def _pump(qapp, bridge, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        bridge.refresh()
        time.sleep(0.02)


def _wait(qapp, bridge, cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        _pump(qapp, bridge, 0.03)
        if cond():
            return True
    return False


def _pose(app, status, display="", x=20.0, y=20.0):
    from deadbymapper.core.events import PoseEstimate, PoseStatus

    _publish(
        app,
        PoseEstimate(
            ts_ns=app.clock.now_ns(),
            status=getattr(PoseStatus, status),
            x=x,
            y=y,
            heading_deg=90.0,
            heading_sigma_deg=10.0,
            sigma_m=1.5,
            relative=False,
            display=display,
        ),
    )


def _zoom(canvas) -> float:
    return float(canvas.property("zoom"))


def _no_dead_space(canvas) -> bool:
    """The map's drawn extent covers the canvas wherever the map is larger than the view."""
    s, ox, oy = (float(canvas.property(k)) for k in ("s", "ox", "oy"))
    w, h, pad = canvas.width(), canvas.height(), float(canvas.property("pad"))
    mw, mh = float(canvas.property("mapW")) * s, float(canvas.property("mapH")) * s
    okx = ox <= pad + 1 and ox + mw >= w - pad - 1 if mw > w - 2 * pad else True
    oky = oy <= pad + 1 and oy + mh >= h - pad - 1 if mh > h - 2 * pad else True
    return okx and oky


def test_a_held_lock_zooms_in_centred_and_clamped_then_out_when_lost(rig):
    qapp, app, bridge, canvas, warnings = rig
    _pose(app, "LOCKED", "dot", x=8.0, y=8.0)  # near the corner: the view must clamp at the border
    _pump(qapp, bridge, 1.0)
    assert _zoom(canvas) == pytest.approx(1.0)  # not before the lock has held (no pumping)
    assert _wait(qapp, bridge, lambda: _zoom(canvas) >= float(canvas.property("zoomK")) - 1e-3, 6.0)
    assert 1.5 <= float(canvas.property("zoomK")) <= 1.8
    assert _no_dead_space(canvas)
    # centred as far as the border allows: a player in the middle of the map sits in the middle
    _pose(app, "LOCKED", "dot", x=48.0, y=48.0)
    _pump(qapp, bridge, 1.2)
    px = float(canvas.property("ox")) + 48.0 * float(canvas.property("s"))
    assert abs(px - canvas.width() / 2) < 0.25 * canvas.width() and _no_dead_space(canvas)
    # a short wobble of the status does not zoom out ...
    _pose(app, "CONVERGING", "dot", x=48.0, y=48.0)
    _pump(qapp, bridge, 0.5)
    _pose(app, "LOCKED", "dot", x=48.0, y=48.0)
    _pump(qapp, bridge, 1.5)
    assert _zoom(canvas) == pytest.approx(float(canvas.property("zoomK")), abs=1e-3)
    # ... a lost lock does, after its delay
    _pose(app, "CONVERGING", "dot", x=48.0, y=48.0)
    assert _wait(qapp, bridge, lambda: _zoom(canvas) == pytest.approx(1.0, abs=1e-3), 5.0)
    assert warnings == []


def test_an_area_an_estimate_or_the_switch_off_never_zoom(rig):
    qapp, app, bridge, canvas, warnings = rig
    _pose(app, "LOCKED", "area")  # the governor refused the dot
    _pump(qapp, bridge, 3.0)
    assert _zoom(canvas) == pytest.approx(1.0)
    _pose(app, "SEARCHING", "dot")  # an estimate
    _pump(qapp, bridge, 3.0)
    assert _zoom(canvas) == pytest.approx(1.0)
    bridge.setLockZoom(False)
    _pose(app, "LOCKED", "dot")
    _pump(qapp, bridge, 3.0)
    assert _zoom(canvas) == pytest.approx(1.0) and bridge.lockZoom is False
    # switched back on: it zooms; the dot replaced by an area: out at once
    bridge.setLockZoom(True)
    _pose(app, "LOCKED", "dot")
    assert _wait(qapp, bridge, lambda: _zoom(canvas) > 1.2, 6.0)
    _pose(app, "LOCKED", "area")
    assert _wait(qapp, bridge, lambda: _zoom(canvas) == pytest.approx(1.0, abs=1e-3), 1.5)
    assert warnings == []


def test_powered_exit_gates_zoom_back_out(rig):
    """The endgame needs the whole map: the gates are at its edges and the hint sends the player there."""
    from deadbymapper.core.events import TrialCue, TrialCueObserved

    qapp, app, bridge, canvas, warnings = rig
    _pose(app, "LOCKED", "dot", x=48.0, y=48.0)
    assert _wait(qapp, bridge, lambda: _zoom(canvas) > 1.2, 6.0)
    _publish(app, TrialCueObserved(ts_ns=app.clock.now_ns(), cue=TrialCue.EXIT_GATES_POWERED, source="hud"))
    assert _wait(qapp, bridge, lambda: _zoom(canvas) == pytest.approx(1.0, abs=1e-3), 2.0)
    assert warnings == []


def test_a_two_floor_map_never_zooms():
    """MapCanvas refuses it from the map view alone (the governor never grants a dot there anyway)."""
    from deadbymapper.ui.bridge import map_view
    from deadbymapper.world.map_registry import MapRegistry

    reg = MapRegistry.load()
    two = [m for m in reg.available() if m.is_multi_floor]
    if not two:
        pytest.skip("no two-floor map in the data")
    assert map_view(two[0])["multiFloor"] is True
    one = next(m for m in reg.available() if not m.is_multi_floor and m.status != "stub")
    assert map_view(one)["multiFloor"] is False


def test_the_footage_budget_offers_50_gb():
    """The owner's ask (m14): the Learning page's FOOTAGE KEPT switch includes 50 GB."""
    from deadbymapper.ui.bridge import FOOTAGE_GB

    assert 50.0 in FOOTAGE_GB and list(FOOTAGE_GB) == sorted(FOOTAGE_GB)


def test_zoomed_the_next_generator_outside_the_view_gets_an_edge_hint_and_the_camera_stays(rig):
    """docs/UI_DESIGN.md "Zoom on lock": the ringed next generator out of the zoomed view is pointed at from the
    edge; the camera does not move for it; in view, or not zoomed, there is no hint."""
    from PySide6.QtQuick import QQuickItem

    qapp, app, bridge, canvas, warnings = rig
    hint = canvas.findChild(QQuickItem, "nextGenHint")
    assert hint is not None
    assert _wait(qapp, bridge, lambda: any(g.get("rank") == 1 for g in bridge.gens), 5.0)
    nxt = next(g for g in bridge.gens if g.get("rank") == 1)
    # the player in the corner farthest from it
    fx = 8.0 if nxt["x"] > 48 else 88.0
    fy = 8.0 if nxt["y"] > 48 else 88.0
    _pose(app, "LOCKED", "dot", x=fx, y=fy)
    _pump(qapp, bridge, 0.5)
    assert not hint.isVisible()  # not zoomed yet: the whole map is in view
    assert _wait(qapp, bridge, lambda: _zoom(canvas) >= float(canvas.property("zoomK")) - 1e-3, 6.0)
    _pump(qapp, bridge, 0.5)
    cam = (float(canvas.property("camX")), float(canvas.property("camY")))
    assert hint.isVisible()
    # it sits on the edge of the view, on the generator's side of the player
    hx, hy = hint.x() + hint.width() / 2, hint.y() + hint.height() / 2
    w, h = canvas.width(), canvas.height()
    assert min(hx, hy, w - hx, h - hy) < hint.width()
    gx = float(canvas.property("ox")) + nxt["x"] * float(canvas.property("s"))
    assert (hx - float(canvas.property("ppx"))) * (gx - float(canvas.property("ppx"))) > 0
    _pump(qapp, bridge, 1.0)
    assert (float(canvas.property("camX")), float(canvas.property("camY"))) == pytest.approx(cam)
    # walking up to it: in view, no hint
    _pose(app, "LOCKED", "dot", x=float(nxt["x"]), y=float(nxt["y"]))
    assert _wait(qapp, bridge, lambda: not hint.isVisible(), 3.0)
    assert warnings == []


def test_in_3d_the_lock_zoom_and_the_edge_hint_use_the_tilted_ground(rig):
    """docs/UI_DESIGN.md "3-D map": zoom on lock works in 3-D with the same mapping (y through sy); the dot stays in
    the zoomed view, and the edge hint shows exactly when the next generator's ground point is out of the view
    (the tilted ground shows more of the map, so on the arena it often stays in view) - on its side when it shows."""
    from PySide6.QtQuick import QQuickItem

    qapp, app, bridge, canvas, warnings = rig
    bridge.setMapView("3d")
    hint = canvas.findChild(QQuickItem, "nextGenHint")
    assert _wait(qapp, bridge, lambda: any(g.get("rank") == 1 for g in bridge.gens), 5.0)
    nxt = next(g for g in bridge.gens if g.get("rank") == 1)
    _pose(app, "LOCKED", "dot", x=8.0, y=8.0)
    assert _wait(qapp, bridge, lambda: bool(canvas.property("view3d")), 5.0)
    assert float(canvas.property("sy")) < float(canvas.property("s"))
    assert _wait(qapp, bridge, lambda: _zoom(canvas) >= float(canvas.property("zoomK")) - 1e-3, 6.0)
    for fx, fy in ((8.0, 8.0), (88.0, 8.0), (88.0, 88.0), (8.0, 88.0)):
        _pose(app, "LOCKED", "dot", x=fx, y=fy)
        _pump(qapp, bridge, 1.0)  # the dead-zone camera re-aims (350 ms)
        ox, oy = float(canvas.property("ox")), float(canvas.property("oy"))
        s, sy = float(canvas.property("s")), float(canvas.property("sy"))
        px, py = float(canvas.property("ppx")), float(canvas.property("ppy"))
        assert (px, py) == pytest.approx((ox + fx * s, oy + fy * sy), abs=0.6)
        assert 0 <= px <= canvas.width() and 0 <= py <= canvas.height()  # the dot stays in the zoomed view
        gx, gy = ox + nxt["x"] * s, oy + nxt["y"] * sy
        m = 12 + 4  # GenMarker size + margin at k = 1 (MapCanvas inView)
        outside = not (gx - m >= 0 and gy - m >= 0 and gx + m <= canvas.width() and gy + m <= canvas.height())
        assert hint.isVisible() == outside, (fx, fy, gx, gy)
        if outside:
            hx, hy = hint.x() + hint.width() / 2, hint.y() + hint.height() / 2
            assert (hx - px) * (gx - px) >= 0 and (hy - py) * (gy - py) >= 0
    assert warnings == []
