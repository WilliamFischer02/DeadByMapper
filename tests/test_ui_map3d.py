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
    settings.ui.map_view = "2d"  # each test switches to 3-D itself
    settings.ui.pane_center = "map"  # the map view under an estimate ("around you": tests/test_ui_around_pane.py)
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
    # the fit keeps room for heights; the ground is squashed (the tilt), and the lock zoom works in 3-D too
    assert float(canvas.property("e3y")) > 0 and canvas.property("lockZoom") is True
    assert float(canvas.property("sy")) == pytest.approx(float(canvas.property("s")) * live.SQUASH, rel=1e-6)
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


# ------------------------------------------------------------------------------------------ the tilted view
def test_a_ground_point_is_the_2d_point_and_heights_go_straight_up():
    assert live.ground(12.5, 40.0) == (12.5, 40.0)
    u, v = live.ground(12.5, 40.0, 3.0)
    assert u == 12.5 and v == pytest.approx(40.0 - 3.0 * live.ZK)
    assert live.unground(u, v, 3.0) == pytest.approx((12.5, 40.0))
    # the formula of docs/UI_DESIGN.md: py = oy + (y sin t - z Z_EXAG cos t) s, i.e. v * sy with sy = s sin t
    import math

    t = math.radians(live.TILT_DEG)
    assert v * live.SQUASH == pytest.approx(40.0 * math.sin(t) - 3.0 * live.Z_EXAG * math.cos(t))


def test_the_main_buildings_corner_stands_on_its_2d_corner(registry):
    m = registry.get(ARENA)
    main = next(s for s in m.structures if s.type in ("main_building", "building"))
    faces = live.base_layer(m, theme(), reference=True)
    pts = {(round(f["p"][i], 2), round(f["p"][i + 1], 2)) for f in faces for i in range(0, len(f["p"]), 2)}
    for x, y in main.polygon_m:
        assert (round(x, 2), round(y, 2)) in pts  # the wall's foot = the 2-D corner (z = 0)
    # the outer wall: tall at the far (north) side, low where it faces the viewer
    north = [f for f in faces if not f["line"] and max(f["p"][1::2]) <= 0.01 and min(f["p"][1::2]) < 0]
    assert north and min(min(f["p"][1::2]) for f in north) == pytest.approx(-live.OUTER_WALL_H * live.ZK, abs=0.01)


def test_the_maps_page_turn_keeps_the_model_in_its_box(registry):
    m = registry.get(ARENA)
    assert live.Turn.of(m, 0.0) is None and live.Turn.of(m, 360.0) is None
    turn = live.Turn.of(m, 30.0)
    faces = live.base_layer(m, theme(), turn=turn)
    us = [c for f in faces for c in f["p"][0::2]]
    vs = [c for f in faces for c in f["p"][1::2]]
    assert min(us) >= -0.01 and max(us) <= turn.w + 0.01
    assert max(vs) <= turn.h + 0.01 and min(vs) >= -live.z_reserve(m) * live.ZK - 0.01
    assert turn.w > float(m.width_m)  # the turned square is wider than the map


def test_two_floors_are_plates_and_the_floor_not_shown_is_faint(registry):
    m = registry.get(MIDWICH)
    th = theme()
    ground = live.base_layer(m, th, level=0)
    alpha = lambda f: int(f["fill"][1:3], 16) if f["fill"] != "transparent" else 0  # noqa: E731
    # the upper plate floats: faces at height (v above its y) with plumb lines down to the ground
    high = [f for f in ground if not f["line"] and f["fill"] != "transparent" and alpha(f) < 0x40]
    assert high, "the upper floor is drawn faint while the ground floor is shown"
    assert any(f["line"] and f["dash"] for f in ground)
    upper = live.base_layer(m, th, level=1)
    assert max(alpha(f) for f in upper) > max(alpha(f) for f in high)


@pytest.mark.gui
def test_the_dot_and_a_generator_land_on_the_same_metres_in_2d_and_3d(rig):
    from PySide6.QtQuick import QQuickItem

    qapp, app, bridge, canvas, warnings = rig
    bridge.setLockZoom(False)

    def items(pred):
        out, todo = [], [canvas]
        while todo:
            it = todo.pop()
            todo.extend(it.childItems())
            if pred(it):
                out.append(it)
        return out

    def undo(px, py):
        ox, oy = float(canvas.property("ox")), float(canvas.property("oy"))
        return (px - ox) / float(canvas.property("s")), (py - oy) / float(canvas.property("sy"))

    seen = {}
    for view in ("2d", "3d"):
        bridge.setMapView(view)
        _move(app, x=30.0, y=40.0)
        assert _wait(qapp, bridge, lambda v=view: bool(canvas.property("view3d")) == (v == "3d"), 5.0)
        _wait(qapp, bridge, lambda: False, 0.3)
        dot = canvas.findChild(QQuickItem, "playerMarker")
        gen = bridge.gens[0]
        marker = next(
            it
            for it in items(lambda it: it.property("genState") is not None and it.property("lift") is not None)
            if abs(undo(it.x() + it.width() / 2, 0)[0] - gen["x"]) < 0.6
        )
        assert float(marker.property("lift")) == 0.0  # an authored spot: no model, the badge is on the ground
        seen[view] = (
            undo(dot.x(), dot.y()),
            undo(marker.x() + marker.width() / 2, marker.y() + marker.height() / 2),
        )
        if view == "3d":
            base = canvas.findChild(QQuickItem, "m3dBase")
            for k in ("s", "sy", "ox", "oy"):  # the faces are drawn with the very same ground mapping
                assert float(base.property(k)) == pytest.approx(float(canvas.property(k)))
    for view in ("2d", "3d"):
        (dx, dy), (gx, gy) = seen[view]
        assert (dx, dy) == pytest.approx((30.0, 40.0), abs=0.6)
        assert (gx, gy) == pytest.approx((bridge.gens[0]["x"], bridge.gens[0]["y"]), abs=0.8)
    assert warnings == []


@pytest.mark.gui
def test_a_region_covers_the_same_metres_in_2d_and_3d(rig):
    qapp, app, bridge, canvas, warnings = rig
    metres = {}
    for view in ("2d", "3d"):
        bridge.setMapView(view)
        _move(app, "area", PoseStatus.SEARCHING, x=40.0, y=50.0)
        assert _wait(qapp, bridge, lambda v=view: bool(canvas.property("view3d")) == (v == "3d"), 5.0)
        _wait(qapp, bridge, lambda: False, 0.3)
        todo, regions = [canvas], []
        while todo:
            it = todo.pop()
            todo.extend(it.childItems())
            if it.property("ry") is not None and it.property("strength") is not None and it.isVisible():
                regions.append(it)
        assert regions
        r = regions[0]
        s, sy = float(canvas.property("s")), float(canvas.property("sy"))
        across, high = float(r.property("r")) / s, float(r.property("ry")) / sy
        assert across == pytest.approx(high, rel=1e-6)  # an ellipse in 3-D, the same metres both ways
        metres[view] = across
    assert metres["2d"] == pytest.approx(metres["3d"], rel=1e-6) and metres["3d"] == pytest.approx(10.0, rel=0.02)
    assert warnings == []
