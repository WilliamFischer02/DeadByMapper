"""Map detail (callouts, zones, tile lattice + reference squares) and the governed position display
(none / area / dot, cross-fade on a switch) - lane m10/map-detail-ui.

Pure parts first (the map snapshot is built from numbers), then the pane offscreen. GUI tests wait for a
RESULT, never for a fixed number of pumps."""

from __future__ import annotations

import os
import threading
import time

import pytest

ARENA = "test_realm.test_arena"
PANE = "DeadByMapper - Minimap"


# --------------------------------------------------------------------------- pure: the map snapshot
def test_clip_to_polygon_keeps_only_the_inside_of_a_concave_outline():
    from deadbymapper.ui.bridge import clip_to_polygon

    # an L: the top-right quarter is missing
    ell = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (0.0, 20.0)]
    assert clip_to_polygon((-5.0, 5.0), (25.0, 5.0), ell) == [((0.0, 5.0), (10.0, 5.0))]
    assert clip_to_polygon((15.0, 0.0), (15.0, 20.0), ell) == [((15.0, 10.0), (15.0, 20.0))]
    assert clip_to_polygon((30.0, 0.0), (30.0, 20.0), ell) == []
    # a U: one horizontal line crosses the outline four times -> two pieces
    u = [(0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (15.0, 10.0), (15.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    assert clip_to_polygon((0.0, 5.0), (20.0, 5.0), u) == [((0.0, 5.0), (5.0, 5.0)), ((15.0, 5.0), (20.0, 5.0))]


def test_zone_dividers_sit_between_the_zone_labels_and_inside_the_outline():
    from deadbymapper.ui.bridge import zone_dividers

    zones = [{"t": str(d), "x": 16.0 + 32 * ((d - 1) % 3), "y": 16.0 + 32 * (2 - (d - 1) // 3)} for d in range(1, 10)]
    lines = zone_dividers(zones, 96.0, 96.0, [])
    xs = sorted(seg["x1"] for seg in lines if seg["x1"] == seg["x2"])
    ys = sorted(seg["y1"] for seg in lines if seg["y1"] == seg["y2"])
    assert xs == [32.0, 64.0] and ys == [32.0, 64.0]
    # no labels for a column: the thirds of the map box; an outline cuts the lines
    lines = zone_dividers([{"t": "5", "x": 50.0, "y": 50.0}], 90.0, 90.0, [(0.0, 0.0), (90.0, 0.0), (0.0, 90.0)])
    verticals = [seg for seg in lines if seg["x1"] == seg["x2"]]
    assert sorted(seg["x1"] for seg in verticals) == [30.0, 60.0]
    assert all(seg["y2"] <= 90.0 - seg["x1"] + 1e-6 for seg in verticals)  # clipped to the triangle


def test_tile_view_outlines_each_group_of_reference_cells_once():
    from deadbymapper.ui.bridge import tile_view
    from deadbymapper.world.map_model import TileGrid

    grid = TileGrid(cell_m=8.0, origin_m=(4.0, 0.0), rows=["mm..", "mm.M", "..MM", "S..."])
    v = tile_view(grid)
    assert (v["cell"], v["x0"], v["y0"]) == (8.0, 4.0, 0.0)
    refs = {r["k"]: r for r in v["refs"]}
    assert set(refs) == {"m", "M", "S"}
    # a 2 x 2 maze block is ONE dashed square: four merged sides, no inner lines, and no letter
    maze = refs["m"]
    assert maze["letter"] == "" and len(maze["segs"]) == 4
    assert {(s["x1"], s["y1"], s["x2"], s["y2"]) for s in maze["segs"]} == {
        (4.0, 0.0, 20.0, 0.0),
        (4.0, 16.0, 20.0, 16.0),
        (4.0, 0.0, 4.0, 16.0),
        (20.0, 0.0, 20.0, 16.0),
    }
    # an L of three cells: six sides, the letter on one of its own cells
    main = refs["M"]
    assert main["letter"] == "M" and len(main["segs"]) == 6
    cells = {(4.0 + (c + 0.5) * 8, (r + 0.5) * 8) for r, c in ((1, 3), (2, 2), (2, 3))}
    assert (main["x"], main["y"]) in cells
    assert refs["S"]["letter"] == "S" and len(refs["S"]["segs"]) == 4
    assert tile_view(None) == {}


def test_map_view_carries_the_detail_layer_and_every_real_map_builds():
    from deadbymapper.ui.bridge import EMPTY_MAP_VIEW, map_view
    from deadbymapper.world.map_registry import MapRegistry

    reg = MapRegistry.load()
    v = map_view(reg.get(ARENA))
    assert [c["t"] for c in v["clock"]] == [str(n) for n in range(1, 13)]
    assert sorted(z["t"] for z in v["zones"]) == [str(n) for n in range(1, 10)]
    assert {w["t"] for w in v["words"]} == {"TOP MID", "MID", "BOT MID"}
    assert len(v["zoneLines"]) == 4 and v["calloutsVerified"] is False
    assert v["tiles"]["cell"] == 8.0 and len(v["tiles"]["refs"]) == 5  # four maze squares + one landmark
    labels = {s["name"]: s["label"] for s in v["structures"]}
    assert labels["Arena Hall"] == "M" and labels["Shack"] == "S"
    assert set(map_view(None)) == set(EMPTY_MAP_VIEW) == set(v)
    for mp in reg.all():  # numbers only, nothing that QML cannot take
        view = map_view(mp)
        assert set(view) == set(EMPTY_MAP_VIEW)


def test_map_callout_setting_is_normalised():
    from deadbymapper.ui.bridge import norm_map_callouts

    assert [norm_map_callouts(v) for v in ("clock", "zones", "off", "", None, "Zones")] == [
        "clock",
        "zones",
        "off",
        "clock",
        "clock",
        "clock",
    ]


# --------------------------------------------------------------------------- the pane, offscreen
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
    settings.ui.pane_center = "map"  # the map view's states without a dot ("around you": tests/test_ui_around_pane.py)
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
    """Publish and wait until the dispatcher has handled the last one (a fixed sleep loses the race)."""
    done = threading.Event()
    last = events[-1]
    unsubscribe = app.bus.subscribe(None, lambda e: done.set() if e is last else None)
    try:
        for e in events:
            app.bus.publish(e)
        assert done.wait(15.0), "the bus dispatcher did not get through the published events"
    finally:
        unsubscribe()


def _wait(qapp, bridge, cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        bridge.refresh()
        if cond():
            return True
        time.sleep(0.01)
    return False


def _pane_items(qapp):
    from PySide6.QtCore import QObject

    pane = [w for w in qapp.topLevelWindows() if w.title() == PANE][-1]
    find = lambda name: pane.findChild(QObject, name)  # noqa: E731
    return pane, find


def _start_trial(app):
    from deadbymapper.core.events import MatchState, MatchStateChanged, Role, UserMapOverride

    now = app.clock.now_ns
    _publish(
        app,
        MatchStateChanged(ts_ns=now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=now(), map_id=ARENA),
    )


def _pose(app, display: str, x: float, y: float, **kw):
    from deadbymapper.core.events import PoseEstimate, PoseStatus

    status = kw.pop("status", PoseStatus.SEARCHING)
    return PoseEstimate(
        ts_ns=app.clock.now_ns(),
        status=status,
        x=x,
        y=y,
        heading_deg=kw.pop("heading", 45.0),
        heading_sigma_deg=10.0,
        sigma_m=kw.pop("sigma", 6.0),
        confidence=0.5,
        psi_deg=0.0,
        rel_xy=(0.0, 0.0),
        display=display,
        **kw,
    )


@pytest.mark.gui
def test_map_detail_switches_apply_live_and_persist(qt, live):
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    _start_trial(live)
    _pane, find = _pane_items(qt)
    canvas = find("mapCanvas")
    assert _wait(qt, bridge, lambda: bridge.map.get("id") == ARENA and canvas.property("hasMap"))
    # defaults: clock numbers, tiles on - the reference squares and their legend are on screen
    assert bridge.mapCallouts == "clock" and bridge.mapTiles is True
    assert canvas.property("callouts") == "clock" and canvas.property("refShown") is True
    assert find("paneRefLegend").property("visible") is True
    bridge.setMapCallouts("zones")
    bridge.setMapTiles(False)
    assert _wait(qt, bridge, lambda: canvas.property("callouts") == "zones" and not canvas.property("showTiles"))
    # tiles off: no reference material at all on the live pane, no legend (the pane as before)
    assert canvas.property("refShown") is False and find("tileRefs").property("visible") is False
    assert find("paneRefLegend").property("visible") is False
    bridge.setMapCallouts("nonsense")
    assert bridge.mapCallouts == "clock"
    bridge.flush()
    saved = load_settings().ui
    assert (saved.map_callouts, saved.map_tiles) == ("clock", False)
    assert warnings == []
    del engine


@pytest.mark.gui
def test_area_display_draws_regions_and_nothing_that_looks_locked(qt, live):
    from deadbymapper.core.events import PoseStatus
    from deadbymapper.ui.qa_scenes import bridge_class

    bridge = bridge_class()(live)
    engine, warnings = _load(bridge)
    _start_trial(live)
    _pane, find = _pane_items(qt)
    canvas, marker, regions = find("mapCanvas"), find("playerMarker"), find("regions")
    status, hint = find("paneStatus"), find("paneHint")
    # even a LOCKED status: the governor says "area", so the pane must not draw or say a lock
    _publish(
        live,
        _pose(
            live,
            "area",
            30.0,
            60.0,
            status=PoseStatus.LOCKED,
            regions=((30.0, 60.0, 8.0, 0.5), (70.0, 20.0, 12.0, 0.25)),
            reason="two places look alike",
        ),
    )
    assert _wait(qt, bridge, lambda: regions.property("count") == 2)
    assert canvas.property("showArea") is True and marker.property("visible") is False
    assert status.property("text") == "ESTIMATE"
    assert hint.property("text") == "Two places look alike"
    # "none": nothing at all, and the reason
    _publish(live, _pose(live, "none", 30.0, 60.0, reason="waiting for a generator"))
    assert _wait(qt, bridge, lambda: regions.property("count") == 0)
    assert marker.property("visible") is False and status.property("text") == "NO FIX YET"
    assert hint.property("text") == "Waiting for a generator"
    # "dot": the dot again (an estimate: not LOCKED)
    _publish(live, _pose(live, "dot", 40.0, 50.0, switch_seq=1))
    assert _wait(qt, bridge, lambda: marker.property("visible") is True)
    assert status.property("text") == "ESTIMATE"
    assert warnings == []
    del engine


@pytest.mark.gui
def test_a_switch_cross_fades_and_never_slides_the_dot_across_the_map(qt, live):
    from deadbymapper.ui.qa_scenes import bridge_class

    bridge = bridge_class()(live)
    engine, warnings = _load(bridge)
    _start_trial(live)
    _pane, find = _pane_items(qt)
    canvas, marker = find("mapCanvas"), find("playerMarker")
    _publish(live, _pose(live, "dot", 20.0, 70.0, switch_seq=3))
    assert _wait(qt, bridge, lambda: canvas.property("seenSeq") == 3 and marker.property("visible"))
    assert _wait(qt, bridge, lambda: canvas.property("fade") == 1.0)
    s, ox = canvas.property("s"), canvas.property("ox")
    assert abs(marker.property("x") - (ox + 20.0 * s)) < 0.5
    # the shown placement switches to the other side of the map
    _publish(live, _pose(live, "dot", 80.0, 20.0, switch_seq=4))
    assert _wait(qt, bridge, lambda: canvas.property("seenSeq") == 4)
    # at once at the new spot (no 40 ms glide that would streak across), fading in; the old one fading out
    assert abs(marker.property("x") - (ox + 80.0 * s)) < 0.5
    assert canvas.property("fade") < 1.0 and canvas.property("ghost").toVariant()["disp"] == "dot"
    assert canvas.property("glide") is True  # the glide is back on for ordinary steps
    assert _wait(qt, bridge, lambda: canvas.property("fade") == 1.0, timeout=3.0)
    # an ordinary step (same placement) glides as before
    _publish(live, _pose(live, "dot", 81.0, 20.0, switch_seq=4))
    assert _wait(qt, bridge, lambda: canvas.property("shownMX") == 81.0)
    assert canvas.property("fade") == 1.0
    # a governed trail is cut where it jumps: no line across the map between two placements
    from PySide6.QtCore import Q_ARG, Q_RETURN_ARG, QMetaObject

    pts = [{"x": 10.0 + i * 0.5, "y": 50.0} for i in range(5)] + [{"x": 80.0 + i * 0.5, "y": 20.0} for i in range(5)]
    paths = QMetaObject.invokeMethod(canvas, "trailPaths", Q_RETURN_ARG("QVariant"), Q_ARG("QVariant", pts))
    paths = paths.toVariant() if hasattr(paths, "toVariant") else paths
    assert [len(p) for p in paths] == [5, 5]
    assert warnings == []
    del engine


@pytest.mark.gui
def test_an_ungoverned_pose_draws_exactly_as_before(qt, live):
    """No display key (old records, paths without a governor): the status decides; no regions, no fade."""
    from deadbymapper.core.events import PoseStatus
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)  # the plain bridge: no display keys, maybe no `regions` property at all
    engine, warnings = _load(bridge)
    _start_trial(live)
    _pane, find = _pane_items(qt)
    canvas, marker, status = find("mapCanvas"), find("playerMarker"), find("paneStatus")
    _publish(live, _pose(live, "", 50.0, 40.0, status=PoseStatus.LOCKED, sigma=1.5))
    assert _wait(qt, bridge, lambda: marker.property("visible") is True)
    assert canvas.property("governed") is False and canvas.property("fade") == 1.0
    assert find("regions").property("count") == 0
    assert status.property("text") == "LOCKED"
    assert warnings == []
    del engine


def test_a_layout_structure_the_tile_grid_already_draws_is_not_drawn_twice():
    from deadbymapper.ui.bridge import map_view
    from deadbymapper.world.map_model import MapData, Structure, TileGrid

    sq = [(8.0, 8.0), (24.0, 8.0), (24.0, 24.0), (8.0, 24.0)]
    base = dict(id="r.m", name="M", realm="R", status="partial", width_m=32.0, height_m=32.0,
                bounds_polygon_m=[(0.0, 0.0), (32.0, 0.0), (32.0, 32.0), (0.0, 32.0)])  # fmt: skip
    structs = [
        Structure(id="layout_main_building", type="main_building", polygon_m=sq, fixed=False),
        Structure(id="layout_killer_shack", type="killer_shack", polygon_m=sq, fixed=False),
        Structure(id="authored_main", type="main_building", polygon_m=sq, fixed=True, solid=True),
    ]
    grid = TileGrid(rows=["####", "#MM#", "#MM#", "####"], source="test")
    with_grid = map_view(MapData(**base, structures=structs, tile_grid=grid))
    # the grid shows M, not S: the diagram's main building goes, its shack and the authored one stay
    assert [s["type"] for s in with_grid["structures"]] == ["killer_shack", "main_building"]
    assert with_grid["structures"][1]["fixed"] is True
    assert len(map_view(MapData(**base, structures=structs))["structures"]) == 3
