"""The 3-D map switched on (docs/UI_DESIGN.md "3-D map", ui/map3d/live.py): what it draws, what it never draws, and
that it rebuilds only on change. The depth lane's contract (ObservedMap) is pinned here too."""

from __future__ import annotations

import os
import time

import pytest

from deadbymapper.core.events import PoseEstimate, PoseStatus
from deadbymapper.ui.bridge import map3d_dot, map3d_finds, map3d_spots
from deadbymapper.ui.map3d import live
from deadbymapper.ui.theme import theme

ARENA = "test_realm.test_arena"
THOMPSON = "coldwind_farm.thompson_house"
MIDWICH = "silent_hill.midwich_elementary_school"


def _pose(status=PoseStatus.LOCKED, display="dot", relative=False):
    return PoseEstimate(
        ts_ns=1,
        status=status,
        x=30.0,
        y=40.0,
        heading_deg=0.0,
        psi_deg=0.0,
        rel_xy=(20.0, -20.0),
        display=display,
        relative=relative,
    )


# ------------------------------------------------------------------------------------------ pure
def test_the_map_layer_has_the_outer_wall_and_reference_ghosts_only_when_asked(registry):
    m = registry.get(THOMPSON)
    th = theme()
    with_ref = live.base_layer(m, th, reference=True)
    without = live.base_layer(m, th, reference=False)
    assert len(with_ref) > len(without) > 0
    # reference buildings are ghosts: dashed edge, translucent fill (never an opaque fill)
    dashed = [f for f in with_ref if f["dash"]]
    assert dashed and all(
        f["fill"] == "transparent" or (f["fill"].startswith("#") and int(f["fill"][1:3], 16) < 0x80) for f in dashed
    )
    # the outer wall stands up: some face has points above the ground plan (v smaller than the plan's y)
    assert any(not f["dash"] and not f["line"] for f in without)


def test_a_two_floor_map_with_the_floor_unknown_prefers_no_floor(registry):
    m = registry.get(MIDWICH)
    faces = live.base_layer(m, theme(), level=None)
    assert faces and all(f["dash"] for f in faces)  # every floor a ghost / reference: nothing drawn as solid
    assert live.floors_of(m) == [f.name for f in m.floors] and len(live.floors_of(m)) == 2
    assert live.floors_of(registry.get(ARENA)) == []


def test_only_learned_and_perceived_spots_get_models_and_confidence_shows(registry):
    m = registry.get(ARENA)
    th = theme()
    assert live.object_layer(m, th, [live.Spot("g01", "generator", 10, 10, "reference")], []) == []
    sure = live.object_layer(m, th, [live.Spot("a", "generator", 40, 40, "learned", 1.0)], [])
    unsure = live.object_layer(m, th, [live.Spot("a", "generator", 40, 40, "learned", 0.1)], [])
    seen = live.object_layer(m, th, [live.Spot("a", "generator", 40, 40, "perceived", 0.0, "spawned")], [])
    alpha = lambda faces: int(faces[0]["fill"][1:3], 16)  # noqa: E731
    assert len(sure) == len(unsure) == len(seen) > 0
    assert alpha(unsure) < alpha(sure) == alpha(seen)


def test_an_approximate_find_is_reference_and_a_spot_is_not_doubled(registry):
    m = registry.get(ARENA)
    th = theme()
    exact = live.object_layer(m, th, [], [live.Find("p", "pallet", 30, 30)])
    approx = live.object_layer(m, th, [], [live.Find("p", "pallet", 30, 30, approx=True)])
    assert exact and not any(f["dash"] for f in exact)
    assert approx and all(f["dash"] for f in approx)
    gen = [live.Spot("a", "generator", 40, 40, "perceived", 1.0, "completed")]
    assert len(live.object_layer(m, th, gen, [live.Find("f", "generator", 41, 40)])) == len(
        live.object_layer(m, th, gen, [])
    )
    assert live.object_layer(m, th, [], [live.Find("c", "chest", 30, 30)]) == []  # no model: the 2-D badge only


def test_the_3d_map_builds_on_a_dot_only():
    assert map3d_dot(_pose()) is True
    assert map3d_dot(_pose(display="")) is True  # ungoverned LOCKED
    assert map3d_dot(_pose(display="area")) is False
    assert map3d_dot(_pose(display="none")) is False
    assert map3d_dot(_pose(PoseStatus.SEARCHING, display="")) is False  # an estimate is not a place to build on
    assert map3d_dot(_pose(relative=True)) is False
    assert map3d_dot(None) is False


def test_spots_and_finds_from_the_bridge_lists():
    gens = [
        {"id": "g01", "x": 1, "y": 2, "state": "candidate", "sigma": 2.5},
        {"id": "learned_g0", "x": 3, "y": 4, "state": "candidate", "sigma": 4.0},
        {"id": "g02", "x": 5, "y": 6, "state": "completed", "sigma": 2.5},
        {"id": "learned_g1", "x": 7, "y": 8, "state": "not_spawned", "sigma": 2.0},
    ]
    gates = [
        {"id": "e1", "x": 0, "y": 50, "state": "found", "facing": 90.0},
        {"id": "e2", "x": 9, "y": 9, "state": "candidate"},
    ]
    spots = map3d_spots(gens, gates)
    assert [(s.id, s.source) for s in spots] == [("learned_g0", "learned"), ("g02", "perceived"), ("e1", "perceived")]
    assert spots[0].conf == pytest.approx(0.5)
    finds = map3d_finds([{"kind": "pallet", "x": 1.0, "y": 2.0, "approx": True}, {"kind": "vault", "x": None, "y": 1}])
    assert len(finds) == 1 and finds[0].approx


def test_observed_walls_contract_fade_with_confidence_and_frame():
    th = theme()
    obs = live.ObservedMap(
        seq=3,
        walls=(live.ObservedWall(((0.0, 0.0), (4.0, 0.0)), 0.9), live.ObservedWall(((0.0, 2.0), (4.0, 2.0)), 0.2)),
    )
    faces = live.wall_layer(obs, th)
    assert faces
    sure = [f for f in faces if not f["dash"] and not f["line"]]
    unsure = [f for f in faces if f["dash"] and not f["line"]]
    assert sure and unsure and int(unsure[0]["fill"][1:3], 16) < int(sure[0]["fill"][1:3], 16)
    moved = live.wall_layer(obs, th, lambda x, y: (x + 100.0, y))
    assert min(f["p"][0] for f in moved) >= 99.0  # drawn in the frame it was handed
    assert live.wall_layer(None, th) == []


def test_cells_from_grid_merges_thresholds_and_caps():
    grid = [[0.0] * 8 for _ in range(8)]
    grid[1][0] = 2.0
    grid[1][1] = 3.0  # same 1 m block (cells 0.5 m): the strongest decides
    grid[6][6] = 1.5
    cells, size = live.cells_from_grid(grid, 10.0, 20.0, 0.5, threshold=1.0, merge_m=1.0)
    assert size == 1.0 and len(cells) == 2
    assert cells[0][:2] == (10.5, 20.5) and cells[0][2] > cells[1][2]
    capped, _ = live.cells_from_grid(grid, 0, 0, 0.5, max_cells=1)
    assert len(capped) == 1


# ------------------------------------------------------------------------------------------ GUI
@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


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


def _wait(qapp, bridge, cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        bridge.refresh()
        time.sleep(0.02)
        if cond():
            return True
    return False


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

    monkeypatch.setenv("DBM_USER_DIR", str(tmp_path))
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    settings = Settings()
    settings.learn.auto_digest = False
    settings.ui.pane_mode = "on"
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
    pane = next(w for w in qt.topLevelWindows() if w.title() == "DeadByMapper - Minimap")
    canvas = pane.findChild(QQuickItem, "mapCanvas")
    try:
        yield qt, app, bridge, canvas, warnings
    finally:
        for w in list(qt.topLevelWindows()):
            w.hide()
        del engine
        app.stop()


def _move(app, display="dot", status=PoseStatus.LOCKED, x=30.0, y=40.0):
    _publish(
        app,
        PoseEstimate(
            ts_ns=app.clock.now_ns(),
            status=status,
            x=x,
            y=y,
            heading_deg=0.0,
            sigma_m=1.5,
            psi_deg=0.0,
            rel_xy=(x - 10.0, y - 60.0),
            display=display,
            regions=((x, y, 10.0, 0.6),) if display == "area" else (),
        ),
    )


@pytest.mark.gui
def test_the_pane_in_3d_draws_the_layers_and_rebuilds_only_on_change(rig):
    from PySide6.QtQuick import QQuickItem

    qapp, app, bridge, canvas, warnings = rig
    assert bridge.map3d["on"] is False  # 2-D: nothing is built
    bridge.setMapView("3d")
    assert app.settings.ui.map_view == "3d"
    _move(app)
    assert _wait(qapp, bridge, lambda: bridge.map3d.get("on") and bridge.map3d.get("id") == ARENA, 5.0)
    assert canvas.property("view3d") is True
    base = canvas.findChild(QQuickItem, "m3dBase")
    assert base.isVisible() and len(bridge.map3d["base"]) > 10
    # nothing changes -> no rebuild, no signal
    seen = []
    bridge.map3dChanged.connect(lambda: seen.append(1))
    for _ in range(12):
        bridge.refresh()
        qapp.processEvents()
    assert seen == []
    # the fit keeps room for heights, and no zoom in 3-D
    assert float(canvas.property("e3y")) > 0 and canvas.property("lockZoom") is False
    bridge.setMapView("2d")
    assert _wait(qapp, bridge, lambda: not bridge.map3d.get("on"), 2.0)
    assert canvas.property("view3d") is False
    assert warnings == []


@pytest.mark.gui
def test_observed_walls_go_on_the_map_with_a_dot_and_into_the_inset_without(rig):
    qapp, app, bridge, canvas, warnings = rig
    bridge.setMapView("3d")
    bridge.set_observed(live.ObservedMap(seq=1, walls=(live.ObservedWall(((20.0, -20.0), (24.0, -20.0)), 0.8),)))
    _move(app, "dot")
    assert _wait(qapp, bridge, lambda: bridge.map3d.get("wallsAt") == "map", 5.0)
    assert bridge.map3d["walls"] and not bridge.map3d["inset"]
    # the route frame is the map shifted by (-10, -60): the wall lands at x 30..34 on the map
    xs = [v for f in bridge.map3d["walls"] for v in f["p"][0::2]]
    assert min(xs) >= 29.5 and max(xs) <= 36.0
    _move(app, "area")  # an area is not a place: the walls leave the map for the inset
    assert _wait(qapp, bridge, lambda: bridge.map3d.get("wallsAt") == "inset", 5.0)
    assert not bridge.map3d["walls"] and bridge.map3d["inset"]
    assert _wait(qapp, bridge, lambda: bridge.map3dAt.get("x") is not None, 2.0)
    _move(app, "dot", PoseStatus.SEARCHING)  # an estimate: not on the map either
    assert _wait(qapp, bridge, lambda: bridge.map3d.get("wallsAt") == "inset", 2.0)
    assert warnings == []
