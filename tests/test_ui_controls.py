"""M7 round 2 (ui-controls-2): minimap on/off/auto, overlay vs window mode, the honest calibration
page, discovered objects on the pane, the Routes page through ``learning.placement`` (fake backend,
and a missing one), and zero QML warnings on every page. Offscreen."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

PANE = "DeadByMapper - Minimap"
DASH = "DeadByMapper"


# ---------------------------------------------------------------------------------------- pure
def test_pane_visible_follows_mode_and_the_players_choice():
    from deadbymapper.ui.bridge import pane_visible

    for mode in ("idle", "loading", "match", "review"):
        assert pane_visible("on", mode) is True
        assert pane_visible("off", mode) is False
        assert pane_visible("auto", mode) is (mode != "idle")
    assert pane_visible("auto", "match", dismissed=True) is False
    assert pane_visible("on", "match", dismissed=True) is True  # an explicit "on" is not dismissed


def test_unknown_pane_settings_fall_back_to_defaults():
    from deadbymapper.ui.bridge import norm_pane_mode, norm_pane_window

    assert norm_pane_mode("sometimes") == "auto" and norm_pane_mode("off") == "off"
    assert norm_pane_window("fullscreen") == "overlay" and norm_pane_window("window") == "window"


@pytest.mark.parametrize(
    ("text", "unit", "dpc"),
    [
        ("7200", "turn", 0.05),
        ("7,200", "turn", 0.05),
        (" 7 200 ", "turn", 0.05),
        ("0.05", "deg", 0.05),
        ("0,05", "deg", 0.05),
        ("0.05°", "deg", 0.05),
        (7200.0, "turn", 0.05),
    ],
)
def test_parse_turn_rate_accepts_what_people_type(text, unit, dpc):
    from deadbymapper.ui.bridge import parse_turn_rate

    assert parse_turn_rate(text, unit) == pytest.approx(dpc)


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("", "turn"),
        ("abc", "turn"),
        ("0", "turn"),
        ("-5", "deg"),
        ("nan", "deg"),
        ("inf", "turn"),
        ("5", "deg"),
        ("100", "turn"),
        ("1e9", "turn"),
        ("0.05", "km"),
    ],
)
def test_parse_turn_rate_rejects_typos(text, unit):
    from deadbymapper.ui.bridge import parse_turn_rate

    assert parse_turn_rate(text, unit) is None


def test_calibration_view_is_words_and_a_level_never_a_sigma():
    from deadbymapper.app import CalibrationView
    from deadbymapper.ui.bridge import calibration_view_dict

    ph = calibration_view_dict(CalibrationView())
    assert ph["source"] == "placeholder" and ph["word"] == "Rough guess" and ph["rough"] is True
    assert 0 < ph["level"] < 0.2
    rough = calibration_view_dict(CalibrationView("learned", 0.0512, 7031.25, 0.14, False, 2, "50", "87"))
    assert rough["word"] == "Getting there" and rough["rough"] is True and rough["trials"] == 2
    assert rough["countsPerTurn"] == 7031 and rough["sensitivity"] == "50" and rough["fov"] == "87"
    solid = calibration_view_dict(CalibrationView("learned", 0.05, 7200.0, 0.02, True, 9))
    assert solid["word"] == "Solid" and solid["rough"] is False and solid["level"] >= 0.8
    typed = calibration_view_dict(CalibrationView("settings", 0.05, 7200.0, None, True))
    assert typed["word"] == "Your number" and typed["level"] < 0 and typed["rough"] is False
    assert "rel_sigma" not in typed and "relSigma" not in typed  # never shown raw
    assert all(type(v) in (bool, int, float, str) for v in rough.values())
    # review 8: a seed / carried value is a real number but not measured for THESE settings on this PC -
    # amber, its own word, never "solid", and its origin line reaches the page
    seed = calibration_view_dict(CalibrationView("seed", 0.1058, 3403.0, 0.097, detail="shipped starting value"))
    carried = calibration_view_dict(CalibrationView("carried", 0.1056, 3409.0, 0.02, trials=11, detail="FOV 95 -> 87"))
    assert seed["word"] == "Starting value" and seed["rough"] is True and 0.08 <= seed["level"] <= 0.6
    assert carried["word"] == "Carried over" and carried["rough"] is True and carried["level"] <= 0.6
    assert seed["detail"] == "shipped starting value" and carried["detail"] == "FOV 95 -> 87"
    assert ph["detail"] == "" and "relSigma" not in seed


def _pose(**kw):
    from deadbymapper.core.events import PoseStatus

    base = dict(status=PoseStatus.LOCKED, relative=False, x=50.0, y=40.0, psi_deg=90.0, rel_xy=(0.0, 0.0))
    base.update(kw)
    return SimpleNamespace(**base)


def test_route_to_map_uses_the_pose_transform_and_refuses_without_one():
    from deadbymapper.core.events import PoseStatus
    from deadbymapper.ui.bridge import route_to_map

    # psi 90 (clockwise, y down): a route point 10 m "east" of the player lands 10 m "south" of them
    x, y = route_to_map(10.0, 0.0, _pose())
    assert (x, y) == pytest.approx((50.0, 50.0))
    assert route_to_map(1.0, 1.0, _pose(psi_deg=None)) is None
    assert route_to_map(1.0, 1.0, _pose(status=PoseStatus.NO_FIX)) is None
    assert route_to_map(1.0, 1.0, _pose(relative=True)) is None
    assert route_to_map(1.0, 1.0, None) is None


def test_discovered_view_frames():
    from deadbymapper.core.events import PoseStatus
    from deadbymapper.ui.bridge import discovered_view
    from deadbymapper.world.match_model import DiscoveredView

    items = (
        DiscoveredView("generator", 10.0, 0.0, "completed", 2, 1, 2),
        DiscoveredView("exit_gate", 0.0, -5.0, "seen", 1, 3, 3),
        DiscoveredView("ladder", 1.0, 1.0, "seen", 1, 4, 4),  # not a kind the pane draws
    )
    mapped = discovered_view(items, _pose())
    assert mapped["frame"] == "map" and [d["kind"] for d in mapped["items"]] == ["generator", "exit_gate"]
    assert (mapped["items"][0]["x"], mapped["items"][0]["y"]) == pytest.approx((50.0, 50.0))
    assert mapped["items"][0]["state"] == "completed"
    crumbs = discovered_view(items, _pose(relative=True, status=PoseStatus.NO_MAP))
    assert crumbs["frame"] == "route" and crumbs["items"][1]["y"] == -5.0  # route frame, as is
    assert discovered_view(items, _pose(status=PoseStatus.NO_FIX, psi_deg=None))["frame"] == "none"
    assert discovered_view((), _pose()) == {"frame": "none", "items": []}


def test_a_find_next_to_a_map_spot_is_drawn_on_that_spot():
    from deadbymapper.ui.bridge import discovered_view
    from deadbymapper.world.match_model import DiscoveredView

    gens = [
        SimpleNamespace(x=53.0, y=51.0, state="completed"),
        SimpleNamespace(x=50.5, y=50.5, state="not_spawned"),  # not there: never snapped to
    ]
    gates = [SimpleNamespace(x=95.2, y=30.0, state="found", facing_deg=90.0)]
    items = (
        DiscoveredView("generator", 10.0, 0.0, "touched", 1, 1, 1),  # maps to (50, 50)
        DiscoveredView("exit_gate", -20.0, -46.0, "seen", 1, 2, 2),  # maps to (96, 20): 10 m off, no snap
        DiscoveredView("exit_gate", -10.0, -44.0, "seen", 1, 3, 3),  # maps to (94, 30): on the east gate
    )
    v = discovered_view(items, _pose(), gens, gates)["items"]
    assert (v[0]["x"], v[0]["y"]) == (53.0, 51.0)  # one marker, on the generator's spot
    assert (v[1]["x"], v[1]["y"], v[1]["facing"]) == (96.0, 20.0, -1.0)
    assert (v[2]["x"], v[2]["y"], v[2]["facing"]) == (95.2, 30.0, 90.0)  # takes the wall's orientation


def _route(**kw):
    from deadbymapper.learning.placement import RouteStop, TrialRoute

    base = dict(
        session="2026-11-10_221500",
        trial=0,
        map_id="test_realm.test_arena",
        started_unix=1_700_000_000.0,
        duration_s=412.0,
        length_m=106.4,
        route=((0.0, 0.0), (10.0, 0.0), (10.0, -10.0)),
        stops=(RouteStop(10.0, 0.0, "generator", 30.0),),
    )
    base.update(kw)
    return TrialRoute(**base)


def test_route_view_starts_placed_then_suggested_then_centred():
    from deadbymapper.ui.bridge import route_view
    from deadbymapper.world.map_registry import MapRegistry

    arena = MapRegistry.load().get("test_realm.test_arena")
    centred = route_view(_route(), arena, now=1_700_000_000.0 + 60)
    assert centred["state"] == "waiting" and centred["origin"] == "centre" and centred["confidenceWord"] == ""
    c = centred["centroid"]
    assert centred["start"]["x0"] + c["x"] == pytest.approx(arena.width_m / 2, abs=0.01)
    assert centred["start"]["y0"] + c["y"] == pytest.approx(arena.height_m / 2, abs=0.01)
    assert centred["length"] == "106 m" and centred["duration"] == "6:52" and centred["mapName"] == "Test Arena"
    assert centred["when"].startswith("Today ")
    sug = route_view(_route(suggestion=(30.0, 60.0, 370.0), suggestion_confidence=0.55), arena)
    assert sug["origin"] == "suggestion"
    assert sug["start"] == {
        "x0": 30.0, "y0": 60.0, "psi": 10.0, "scale": 1.0, "pins": [], "anchors": [], "joins": [], "splits": []
    }  # fmt: skip
    assert sug["confidenceWord"] == "a rough guess"
    placed = route_view(_route(suggestion=(1.0, 2.0, 3.0), placed=(20.0, 75.0, 35.0)), arena)
    assert placed["state"] == "placed" and placed["origin"] == "placed" and placed["start"]["psi"] == 35.0
    auto = route_view(_route(auto_placed=True, suggestion=(1.0, 2.0, 3.0), suggestion_confidence=0.9), arena)
    assert auto["state"] == "auto" and auto["stateLabel"] == "Placed automatically"
    assert route_view(_route(map_id="nope"), None)["mapName"] == "Unknown map"  # never an id


def test_when_label_words():
    from datetime import datetime

    from deadbymapper.ui.bridge import when_label

    now = datetime(2026, 11, 10, 23, 40).timestamp()
    assert when_label(datetime(2026, 11, 10, 21, 5).timestamp(), now) == "Today 21:05"
    assert when_label(datetime(2026, 11, 9, 22, 26).timestamp(), now) == "Yesterday 22:26"
    assert when_label(datetime(2026, 11, 2, 8, 0).timestamp(), now) == "Nov 2, 08:00"
    assert when_label(None, now) == "Earlier"


def test_window_geometry_is_kept_per_mode_and_recovers_from_a_lost_monitor():
    from deadbymapper.config.settings import UiSettings
    from deadbymapper.ui.pane_window import PANE_H, PANE_W, WINDOW_MAX, WINDOW_MIN, Rect, remember_rect, restore_rect

    screens = [Rect(0, 0, 1920, 1040), Rect(1920, 0, 2560, 1400)]
    ui = UiSettings()
    over = restore_rect("overlay", ui, screens)
    assert (over.x, over.y, over.w, over.h) == (1920 - PANE_W - 24, 72, PANE_W, PANE_H)  # top-right default
    win = restore_rect("window", ui, screens)
    assert (win.w, win.h) == (PANE_W, PANE_H) and win.x < 1920  # centred on the primary
    assert remember_rect("window", ui, Rect(2100, 200, 800, 900)) is True
    assert remember_rect("overlay", ui, Rect(40, 60, 999, 999)) is True  # overlay keeps its fixed size
    assert remember_rect("window", ui, Rect(2100, 200, 800, 900)) is False  # unchanged: no save
    assert restore_rect("window", ui, screens) == Rect(2100, 200, 800, 900)
    assert restore_rect("overlay", ui, screens) == Rect(40, 60, PANE_W, PANE_H)  # separate geometry
    # the second monitor is gone: the window comes back on the primary instead of off-screen
    assert restore_rect("window", ui, screens[:1]).x < 1920
    ui.window_w, ui.window_h = 10, 99999
    r = restore_rect("window", ui, screens)
    assert (r.w, r.h) == (WINDOW_MIN[0], WINDOW_MAX[1])


def test_pane_flags_overlay_vs_window():
    from PySide6.QtCore import Qt

    from deadbymapper.ui.pane_window import pane_flags

    W = Qt.WindowType
    ov = pane_flags("overlay", True)
    for f in (
        W.Tool,
        W.FramelessWindowHint,
        W.WindowStaysOnTopHint,
        W.WindowDoesNotAcceptFocus,
        W.WindowTransparentForInput,
    ):
        assert ov & f == f
    assert not pane_flags("overlay", False) & W.WindowTransparentForInput
    win = pane_flags("window", True)  # click-through never applies to a window
    for f in (W.WindowStaysOnTopHint, W.WindowDoesNotAcceptFocus, W.WindowTransparentForInput, W.FramelessWindowHint):
        assert not win & f
    assert win & W.WindowTitleHint and win & W.WindowCloseButtonHint
    assert (win & W.WindowType_Mask) == W.Window  # a real top-level window: taskbar button


def test_win32_guard_does_the_opposite_in_window_mode():
    from deadbymapper.ui.overlay_window import (
        WS_EX_LAYERED,
        WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW,
        WS_EX_TOPMOST,
        WS_EX_TRANSPARENT,
        pane_exstyle,
    )

    qt_overlay = WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    win = pane_exstyle(qt_overlay, window_mode="window", click_through=True)
    for bit in (WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE):
        assert not win & bit
    ov = pane_exstyle(0, window_mode="overlay", click_through=False)
    assert ov & WS_EX_NOACTIVATE and ov & WS_EX_TOOLWINDOW and ov & WS_EX_TOPMOST and not ov & WS_EX_TRANSPARENT


# ---------------------------------------------------------------------------------------- Qt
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

    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = app_mod.App("live", Settings())
    app.start()
    yield app
    app.stop()


@pytest.fixture
def fake_placement(monkeypatch):
    """learning.placement backed by memory: records calls, flips `placed`."""
    import dataclasses

    from deadbymapper.learning import placement

    routes = [
        _route(),
        _route(session="s2", suggestion=(30.0, 60.0, 10.0), suggestion_confidence=0.8),
        _route(session="s3", placed=(20.0, 75.0, 35.0)),
    ]
    calls: list[tuple] = []

    def place(_store, session, trial, x0, y0, psi, *, scale=1.0, dpc=None):
        calls.append(("place", session, trial, x0, y0, psi))
        for i, r in enumerate(routes):
            if (r.session, r.trial) == (session, trial):
                routes[i] = dataclasses.replace(r, placed=(x0, y0, psi), scale=scale)

    def unplace(_store, session, trial):
        calls.append(("unplace", session, trial))
        for i, r in enumerate(routes):
            if (r.session, r.trial) == (session, trial):
                routes[i] = dataclasses.replace(r, placed=None)

    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: list(routes[:limit]))
    monkeypatch.setattr(placement, "place_trial", place)
    monkeypatch.setattr(placement, "unplace_trial", unplace)
    return calls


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


def _pump(qapp, bridge, n: int = 10) -> None:
    for _ in range(n):
        qapp.processEvents()
        bridge.refresh()
        time.sleep(0.03)


def _window(qapp, title):
    # the NEWEST window of that title: a test that failed earlier may have left its windows behind
    return [w for w in qapp.topLevelWindows() if w.title() == title][-1]


def _publish(app, *events) -> None:
    """Publish and WAIT until the dispatcher has handled the last of them. A fixed sleep loses the race
    whenever one handler is slow (setting the map takes 0.15-0.25 s, more while the game runs) - and a
    GUI test that fails leaves its windows behind, which fails the tests after it."""
    import threading

    if not events:
        return
    done = threading.Event()
    last = events[-1]
    # a handler for every event runs AFTER the typed ones: when it sees the last event, all are handled
    unsubscribe = app.bus.subscribe(None, lambda e: done.set() if e is last else None)
    try:
        for e in events:
            app.bus.publish(e)
        assert done.wait(15.0), "the bus dispatcher did not get through the published events"
    finally:
        unsubscribe()
    end = time.monotonic() + 1.0  # what the handlers published in turn
    while not app.bus._queue.empty() and time.monotonic() < end:
        time.sleep(0.005)
    time.sleep(0.01)


def _wait(qapp, bridge, cond, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        _pump(qapp, bridge, 1)
        if cond():
            return True
    return False


def test_a_generator_is_drawn_on_the_map_as_soon_as_there_is_an_estimate():
    """Worked on a generator -> it is on the map at once, through the ESTIMATE placement (SEARCHING),
    and it moves with the estimate when that is corrected. Without any placement nothing is drawn."""
    from types import SimpleNamespace

    from deadbymapper.core.events import PoseEstimate, PoseStatus
    from deadbymapper.ui.bridge import MAPPED_STATUSES, discovered_view

    assert PoseStatus.SEARCHING in MAPPED_STATUSES and PoseStatus.NO_FIX not in MAPPED_STATUSES
    gen = SimpleNamespace(kind="generator", rx=10.0, ry=0.0, state="touched", visits=1)
    no_fix = PoseEstimate(ts_ns=1, status=PoseStatus.NO_FIX, x=10.0, y=0.0, heading_deg=0.0, relative=True)
    assert discovered_view([gen], no_fix)["frame"] == "route"  # breadcrumb view: relative to the player
    est = PoseEstimate(
        ts_ns=2, status=PoseStatus.SEARCHING, x=50.0, y=40.0, heading_deg=0.0, psi_deg=0.0, rel_xy=(10.0, 0.0)
    )
    view = discovered_view([gen], est)
    assert view["frame"] == "map"
    assert (view["items"][0]["x"], view["items"][0]["y"]) == (50.0, 40.0)  # where the player stands: at the generator
    corrected = PoseEstimate(
        ts_ns=3, status=PoseStatus.SEARCHING, x=80.0, y=20.0, heading_deg=0.0, psi_deg=90.0, rel_xy=(30.0, 0.0)
    )
    moved = discovered_view([gen], corrected)["items"][0]
    assert (round(moved["x"], 2), round(moved["y"], 2)) == (80.0, 0.0)  # 20 m behind the player, turned by 90 degrees


def test_a_spot_saved_by_an_offscreen_warm_up_means_never_placed():
    """Builds before 2026-11-10 could save the top-right corner of Qt's invisible 800 px screen from the
    installer's warm-up run. On a real display that is left of centre: treat it as "never placed"."""
    from deadbymapper.config.settings import UiSettings
    from deadbymapper.ui.pane_window import PANE_H, PANE_W, STALE_OFFSCREEN_SPOT, Rect, restore_rect

    assert STALE_OFFSCREEN_SPOT == (396, 72)
    ui = UiSettings()
    ui.pane_x, ui.pane_y = STALE_OFFSCREEN_SPOT
    real = [Rect(0, 0, 1920, 1040)]
    assert restore_rect("overlay", ui, real) == Rect(1920 - PANE_W - 24, 72, PANE_W, PANE_H)  # top-right
    ui.pane_x = 397  # one pixel off: somebody put it there
    assert restore_rect("overlay", ui, real) == Rect(397, 72, PANE_W, PANE_H)
    ui.window_x, ui.window_y = STALE_OFFSCREEN_SPOT  # window mode has its own geometry: untouched
    assert restore_rect("window", ui, real).x == 396


@pytest.mark.gui
def test_only_a_spot_the_player_chose_is_remembered(qt, live):
    """Showing the pane where the app itself put it must not save that spot as the player's choice (the
    warm-up run did exactly that, on another screen). A drag is remembered, and from then on so is a
    drag back to the very same place."""
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import install_pane_window

    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    ctl = install_pane_window(qt, bridge, live.settings.ui)
    pane = _window(qt, PANE)
    bridge.setPaneMode("on")
    _pump(qt, bridge, 5)
    assert pane.isVisible()
    start = (pane.x(), pane.y())
    pane.setWidth(pane.width())  # the window system reports its geometry again: still the app's spot
    _pump(qt, bridge, 2)
    bridge.flush()
    saved = load_settings().ui
    assert (saved.pane_x, saved.pane_y) == (None, None) and saved.pane_mode == "on"
    pane.setPosition(start[0] - 120, start[1] + 40)  # the player drags it
    _pump(qt, bridge, 2)
    bridge.flush()
    saved = load_settings().ui
    assert (saved.pane_x, saved.pane_y) == (start[0] - 120, start[1] + 40)
    pane.setPosition(*start)  # ... and back: now that is a choice too
    _pump(qt, bridge, 2)
    assert (live.settings.ui.pane_x, live.settings.ui.pane_y) == start
    assert warnings == []
    del ctl, engine


@pytest.mark.gui
def test_pane_mode_on_off_auto_drives_the_pane_and_persists(qt, live):
    from deadbymapper.config.settings import load_settings
    from deadbymapper.core.events import MatchState, MatchStateChanged
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import install_pane_window

    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    ctl = install_pane_window(qt, bridge, live.settings.ui)
    pane = _window(qt, PANE)
    _pump(qt, bridge, 3)
    assert bridge.paneMode == "auto" and not pane.isVisible()  # auto: not outside a trial
    bridge.setPaneMode("on")
    _pump(qt, bridge, 3)
    assert pane.isVisible() and bridge.paneVisible  # e.g. to position it before queueing
    bridge.setPaneMode("off")
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.IN_MATCH))
    _pump(qt, bridge, 5)
    assert bridge.mode == "match" and not pane.isVisible()  # off means off, even in a trial
    bridge.cyclePaneMode()  # off -> auto
    _pump(qt, bridge, 3)
    assert bridge.paneMode == "auto" and pane.isVisible()
    bridge.flush()
    assert load_settings().ui.pane_mode == "auto"
    # closing the pane WINDOW hides it until the next trial
    bridge.dismissPane()
    _pump(qt, bridge, 3)
    assert not pane.isVisible()
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.MENU))
    _pump(qt, bridge, 3)
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.LOADING))
    _pump(qt, bridge, 5)
    assert pane.isVisible()
    assert warnings == []
    del ctl, engine


@pytest.mark.gui
def test_the_in_game_minimap_key_flips_the_pane(qt, live):
    """F7: counted by the app on the bus thread, applied by the bridge on the Qt thread. It shows or
    hides the pane NOW and never touches the saved Auto / On / Off choice: what the key did is forgotten
    when a trial starts and when the player is back in the menus. (As a shortcut to the switch, one
    press left the owner without a minimap for six trials, 2026-11-10.)"""
    from deadbymapper.config.settings import load_settings
    from deadbymapper.core.events import KeyEvent, MatchState, MatchStateChanged
    from deadbymapper.input.hotkeys import HotkeyMapper
    from deadbymapper.input.keymap import VK
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import install_pane_window

    # the live wiring (App._build_live is stubbed out in this fixture): the key -> the app's counter
    HotkeyMapper(live.keymap, commands={"minimap": live.request_pane_toggle}).attach(live.bus)

    def press() -> None:
        now = live.clock.now_ns()
        _publish(live, KeyEvent(ts_ns=now, vk=VK["F7"], down=True), KeyEvent(ts_ns=now + 1, vk=VK["F7"], down=False))

    def state(st: MatchState) -> None:
        _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=st))

    press()  # pressed before the UI exists: never applied late
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    ctl = install_pane_window(qt, bridge, live.settings.ui)
    pane = _window(qt, PANE)
    _pump(qt, bridge, 3)
    assert bridge.paneHotkey == "F7"
    assert bridge.paneMode == "auto" and not pane.isVisible()
    press()  # in the menus: shown for now (e.g. to see where it sits)
    assert _wait(qt, bridge, pane.isVisible) and bridge.paneMode == "auto"
    press()
    assert _wait(qt, bridge, lambda: not pane.isVisible()) and bridge.paneMode == "auto"
    # a trial: Auto shows it; the key hides it for THIS trial only
    state(MatchState.IN_MATCH)
    assert _wait(qt, bridge, lambda: bridge.mode == "match" and pane.isVisible())
    press()
    assert _wait(qt, bridge, lambda: not pane.isVisible()) and bridge.paneMode == "auto"
    press()
    press()  # two presses inside one refresh cancel out
    bridge.refresh()
    assert not pane.isVisible()
    state(MatchState.MENU)
    assert _wait(qt, bridge, lambda: bridge.mode == "idle")
    state(MatchState.IN_MATCH)  # the next trial: the minimap is back by itself
    assert _wait(qt, bridge, lambda: bridge.mode == "match" and pane.isVisible())
    # the saved choice Off (dashboard): the key shows it for this trial, and Off holds again afterwards
    bridge.setPaneMode("off")
    assert _wait(qt, bridge, lambda: not pane.isVisible())
    press()
    assert _wait(qt, bridge, pane.isVisible) and bridge.paneMode == "off"
    state(MatchState.MENU)
    assert _wait(qt, bridge, lambda: bridge.mode == "idle" and not pane.isVisible())  # not left up in the lobby
    state(MatchState.IN_MATCH)
    assert _wait(qt, bridge, lambda: bridge.mode == "match")
    _pump(qt, bridge, 3)
    assert not pane.isVisible() and bridge.paneMode == "off"
    # shown in the lobby with the key and left there: a trial takes over, nothing lingers after it
    bridge.setPaneMode("auto")
    state(MatchState.MENU)
    assert _wait(qt, bridge, lambda: bridge.mode == "idle" and not pane.isVisible())
    press()
    assert _wait(qt, bridge, pane.isVisible)
    state(MatchState.IN_MATCH)
    assert _wait(qt, bridge, lambda: bridge.mode == "match" and pane.isVisible())
    state(MatchState.MENU)
    assert _wait(qt, bridge, lambda: bridge.mode == "idle" and not pane.isVisible())
    # a pane WINDOW closed with its X (hidden until the next trial) comes back on the key as well
    state(MatchState.IN_MATCH)
    assert _wait(qt, bridge, lambda: bridge.mode == "match" and pane.isVisible())
    bridge.dismissPane()
    assert _wait(qt, bridge, lambda: not pane.isVisible())
    press()
    assert _wait(qt, bridge, pane.isVisible) and bridge.paneMode == "auto"
    bridge.flush()
    assert load_settings().ui.pane_mode == "auto"  # the key never wrote a choice of its own
    assert warnings == []
    del ctl, engine


@pytest.mark.gui
def test_window_mode_flips_flags_and_keeps_its_own_geometry(qt, live):
    from PySide6.QtCore import Qt

    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import WINDOW_MIN, install_pane_window

    W = Qt.WindowType
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    ctl = install_pane_window(qt, bridge, live.settings.ui)
    pane = _window(qt, PANE)
    from deadbymapper.core.events import MatchState, MatchStateChanged

    bridge.setPaneMode("on")
    _pump(qt, bridge, 3)
    assert pane.flags() & W.WindowStaysOnTopHint and pane.flags() & W.WindowDoesNotAcceptFocus
    # outside a trial the overlay takes the mouse (drag it into place); in a trial clicks go through
    assert not pane.flags() & W.WindowTransparentForInput and bridge.clickThrough is False
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.IN_MATCH))
    _pump(qt, bridge, 3)
    assert pane.flags() & W.WindowTransparentForInput and bridge.clickThrough  # live default
    assert pane.flags() & W.WindowDoesNotAcceptFocus  # the input flag never drops the focus guard
    assert pane.property("_q_showWithoutActivating") is True  # never pulls focus when it appears
    pane.setPosition(120, 140)  # the player dragged the overlay
    _pump(qt, bridge, 2)
    over_xy = (live.settings.ui.pane_x, live.settings.ui.pane_y)
    assert over_xy == (120, 140)

    bridge.setPaneWindow("window")
    _pump(qt, bridge, 3)
    f = pane.flags()
    assert not f & W.WindowStaysOnTopHint and not f & W.WindowDoesNotAcceptFocus and not f & W.FramelessWindowHint
    assert not f & W.WindowTransparentForInput and bridge.clickThrough is False  # taps simply work
    assert pane.isVisible() and pane.minimumWidth() == WINDOW_MIN[0] and pane.maximumWidth() > 380
    assert pane.property("windowed") is True and pane.property("k") == 1
    pane.setGeometry(200, 100, 760, 904)  # resized: the chrome scales in quarter steps
    _pump(qt, bridge, 3)
    assert pane.property("k") == 2
    assert (live.settings.ui.window_x, live.settings.ui.window_w, live.settings.ui.window_h) == (200, 760, 904)
    assert (live.settings.ui.pane_x, live.settings.ui.pane_y) == over_xy  # the overlay spot is untouched

    bridge.setPaneWindow("overlay")
    _pump(qt, bridge, 3)
    g = pane.geometry()
    assert (g.x(), g.y(), g.width(), g.height()) == (120, 140, 380, 452)  # back where the overlay was
    assert pane.flags() & W.WindowStaysOnTopHint and pane.property("k") == 1
    assert pane.flags() & W.WindowTransparentForInput and pane.flags() & W.WindowDoesNotAcceptFocus  # in a trial
    bridge.setPaneWindow("window")
    _pump(qt, bridge, 3)
    g = pane.geometry()
    assert (g.x(), g.width(), g.height()) == (200, 760, 904)  # and the window where IT was
    bridge.flush()
    saved = load_settings().ui
    assert saved.pane_window == "window" and saved.window_w == 760 and saved.pane_x == 120
    assert warnings == []
    del ctl, engine


@pytest.mark.gui
def test_calibration_properties_and_override_slot(qt, live):
    import threading

    from PySide6.QtCore import QObject

    from deadbymapper.app import CalibrationView
    from deadbymapper.ui.bridge import AppBridge

    got: list = []
    done = threading.Event()

    def fake_override(dpc):
        got.append(dpc)
        done.set()

    live.set_turn_rate_override = fake_override
    live._calibration = CalibrationView("learned", 0.0512, 360 / 0.0512, 0.14, False, 2, "50", "87")
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    dash = _window(qt, DASH)
    dash.setProperty("page", "calibrate")
    _pump(qt, bridge, 3)
    cal = bridge.calibration
    assert cal["source"] == "learned" and cal["countsPerTurn"] == 7031 and cal["rough"] is True
    assert dash.findChild(QObject, "countsPerTurn").property("text") == "7,031"
    assert dash.findChild(QObject, "calibrationWord").property("text") == "Getting there"
    assert bridge.parseTurnRate("7200", "turn") == pytest.approx(0.05) and bridge.parseTurnRate("x", "turn") == -1
    assert bridge.setTurnRate("12", "turn") is False and got == []  # a typo changes nothing
    assert bridge.setTurnRate("7,200", "turn") is True
    assert done.wait(2.0) and got == [pytest.approx(0.05)]
    done.clear()
    bridge.clearTurnRate()
    assert done.wait(2.0) and got[-1] is None  # "use learned value"
    assert warnings == []
    del engine


@pytest.mark.gui
def test_real_override_round_trip_persists(qt, live):
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)
    assert bridge.setTurnRate("0.05", "deg") is True
    assert _wait(qt, bridge, lambda: bridge.calibration.get("source") == "settings")
    assert bridge.calibration["countsPerTurn"] == 7200 and load_settings().input.survivor_deg_per_count == 0.05
    bridge.clearTurnRate()
    assert _wait(qt, bridge, lambda: bridge.calibration.get("source") != "settings")
    assert load_settings().input.survivor_deg_per_count is None


@pytest.mark.gui
def test_discovered_objects_reach_qml_through_the_pose(qt, live):
    from PySide6.QtQuick import QQuickItem

    from deadbymapper.core.events import (
        InteractionKind,
        InteractionObserved,
        MatchState,
        MatchStateChanged,
        PoseEstimate,
        PoseStatus,
        Role,
        TrialCue,
        TrialCueObserved,
        UserMapOverride,
    )
    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    now = app.clock.now_ns
    _publish(
        app,
        UserMapOverride(ts_ns=now(), map_id="test_realm.test_arena"),
        MatchStateChanged(ts_ns=now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
    )
    # locked at (42, 30); the route frame is the map turned by 90 degrees about the player
    pose = dict(
        status=PoseStatus.LOCKED,
        x=42.0,
        y=30.0,
        heading_deg=90.0,
        heading_sigma_deg=10.0,
        sigma_m=1.5,
        psi_deg=90.0,
        rel_xy=(5.0, 5.0),
    )
    _publish(app, PoseEstimate(ts_ns=now(), **pose))
    _publish(app, InteractionObserved(ts_ns=now(), kind=InteractionKind.GENERATOR, active=True))
    _publish(app, InteractionObserved(ts_ns=now(), kind=InteractionKind.EXIT_GATE, active=True))
    # Wait for the result, not for a fixed moment: setting the map keeps the bus thread busy for a
    # quarter of a second (more on a loaded machine), and everything published after it queues up.
    assert _wait(qt, bridge, lambda: len(bridge.discovered.get("items", [])) == 2, timeout=10.0)
    d = bridge.discovered
    assert d["frame"] == "map" and {i["kind"] for i in d["items"]} == {"generator", "exit_gate"}
    gen = next(i for i in d["items"] if i["kind"] == "generator")
    assert (gen["x"], gen["y"]) == pytest.approx((42.0, 30.0)) and gen["state"] == "touched"
    pane = _window(qt, PANE)

    def markers():
        # Repeater delegates live in the visual tree only (no QObject parent): walk childItems()
        out, todo = [], [pane.contentItem()]
        while todo:
            it = todo.pop()
            if it.metaObject().className().startswith("DiscoveredMarker"):
                out.append(it)
            todo.extend(it.childItems())
        return out

    assert len(markers()) == 2 and all(m.isVisible() for m in markers())
    canvas = pane.findChild(QQuickItem, "mapCanvas")
    gm = next(m for m in markers() if m.property("kind") == "generator")
    assert gm.x() == pytest.approx(round(canvas.property("ox") + 42.0 * canvas.property("s")), abs=1)
    # the route is re-placed (a new hypothesis): what was found under a lock stays where it was pinned
    _publish(app, PoseEstimate(ts_ns=now(), **{**pose, "x": 60.0, "y": 44.0}))
    _pump(qt, bridge, 8)
    gen = next(i for i in bridge.discovered["items"] if i["kind"] == "generator")
    assert (gen["x"], gen["y"]) == pytest.approx((42.0, 30.0))
    # gates powered: the remembered gate is emphasised and the hint points at it
    _publish(app, TrialCueObserved(ts_ns=now(), cue=TrialCue.EXIT_GATES_POWERED, source="hud"))
    _pump(qt, bridge, 8)
    gm = next(m for m in markers() if m.property("kind") == "exit_gate")
    assert gm.property("powered") is True and pane.property("rememberedGate") is True
    assert "the gate you found" in pane.findChild(QQuickItem, "paneHint").property("text")
    # the fix is lost: what was pinned stays on the map (the player found it THERE); nothing new is guessed
    _publish(app, PoseEstimate(ts_ns=now(), status=PoseStatus.NO_FIX, relative=False))
    _pump(qt, bridge, 8)
    assert bridge.discovered["frame"] == "map"
    gen = next(i for i in bridge.discovered["items"] if i["kind"] == "generator")
    assert (gen["x"], gen["y"]) == pytest.approx((42.0, 30.0))
    assert warnings == []
    del engine


@pytest.mark.gui
def test_routes_page_lists_and_places_through_learning_placement(qt, live, fake_placement):
    from PySide6.QtCore import QObject

    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    assert _wait(qt, bridge, lambda: bridge.routes.get("state") == "ready")
    rs = bridge.routes
    assert [r["state"] for r in rs["items"]] == ["waiting", "waiting", "placed"] and rs["waiting"] == 2
    dash = _window(qt, DASH)
    assert dash.findChild(QObject, "navRoutes").property("badgeCount") == 2  # rail badge
    dash.setProperty("page", "routes")
    _pump(qt, bridge, 5)
    page = dash.findChild(QObject, "routesPage")
    page.setProperty("selKey", "s2#0")
    _pump(qt, bridge, 3)
    placer = dash.findChild(QObject, "routePlacer")
    assert (placer.property("x0"), placer.property("y0"), placer.property("psi")) == (
        30.0,
        60.0,
        10.0,
    )  # the suggestion
    placer.setProperty("sel", "route")
    _pump(qt, bridge, 1)
    placer.turnTo(100)  # a typed turn, about the route's middle
    assert _wait(qt, bridge, lambda: placer.property("psi") == pytest.approx(100.0))
    view = bridge.routeMap("test_realm.test_arena")
    assert view["map"]["name"] == "Test Arena" and len(view["gens"]) > 0
    bridge.placeRoute("s2", 0, 31.5, 61.0, 100.0)
    assert _wait(qt, bridge, lambda: bridge.routes["items"][1]["state"] == "placed")
    assert fake_placement[-1] == ("place", "s2", 0, 31.5, 61.0, 100.0)
    assert bridge.routes["waiting"] == 1
    bridge.unplaceRoute("s3", 0)
    assert _wait(qt, bridge, lambda: bridge.routes["items"][2]["state"] == "waiting")
    bridge.placeRoute("s2", 0, float("nan"), 1.0, 2.0)  # never sends garbage to learning
    _pump(qt, bridge, 5)
    assert fake_placement[-1][0] == "unplace"
    assert warnings == []
    del engine


@pytest.mark.gui
def test_routes_page_survives_a_missing_backend(qt, live, monkeypatch):
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge

    def missing(*_a, **_k):
        raise ImportError("routes_for_placement is not in this build")

    monkeypatch.setattr(placement, "trial_routes", missing)
    monkeypatch.setattr(placement, "place_trial", missing)
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    assert _wait(qt, bridge, lambda: bridge.routes.get("state") == "unavailable")
    assert bridge.routes["items"] == [] and bridge.routes["waiting"] == 0
    dash = _window(qt, DASH)
    dash.setProperty("page", "routes")
    _pump(qt, bridge, 5)
    bridge.placeRoute("s1", 0, 1.0, 2.0, 3.0)
    assert _wait(qt, bridge, lambda: bridge.routes.get("detail", "").startswith("Placing routes arrives"))
    assert warnings == []
    del engine


@pytest.mark.gui
def test_every_page_and_pane_form_has_zero_qml_warnings(qt, live, fake_placement):
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import install_pane_window

    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    ctl = install_pane_window(qt, bridge, live.settings.ui)
    dash = _window(qt, DASH)
    for page in ("live", "routes", "learning", "calibrate", "maps", "live"):
        dash.setProperty("page", page)
        _pump(qt, bridge, 4)
    for mode in ("on", "off", "auto", "on"):
        bridge.setPaneMode(mode)
        _pump(qt, bridge, 2)
    for form in ("window", "overlay", "window"):
        bridge.setPaneWindow(form)
        _pump(qt, bridge, 3)
    _window(qt, PANE).setGeometry(100, 100, 1200, 1400)
    _pump(qt, bridge, 3)
    assert warnings == []
    del ctl, engine


def test_a_background_routes_job_never_keeps_the_bridge_alive(qt, monkeypatch):
    """A worker thread holding the last reference to the bridge would destroy that QObject (and its
    timers) on the worker thread when the job ends - an access violation in the next event-loop pass.
    Seen for real once the routes backend took longer than the test that created the bridge."""
    import gc
    import threading
    import weakref

    import deadbymapper.app as app_mod
    from deadbymapper.config.settings import Settings
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge

    started, release = threading.Event(), threading.Event()

    def slow_routes(store, registry, *, limit=20):
        started.set()
        release.wait(5.0)
        return []

    monkeypatch.setattr(placement, "trial_routes", slow_routes)
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = app_mod.App("live", Settings())
    app.start()
    try:
        bridge = AppBridge(app)
        bridge.refreshRoutes()
        assert started.wait(5.0)  # the job is running on its worker thread now
        ref = weakref.ref(bridge)
        del bridge
        gc.collect()
        assert ref() is None  # destroyed here, on the Qt thread - the worker held no reference to it
        release.set()
        for _ in range(20):  # the job finishes; nothing is left that could touch a dead QObject
            qt.processEvents()
            time.sleep(0.02)
    finally:
        release.set()
        app.stop()


@pytest.mark.gui
def test_the_dashboard_stays_open_during_a_detected_trial_unless_switched_off(qt, live):
    """The owner, 2026-12-14: "I don't want the actual settings pane to close during a game ... in case I
    need to fix the selected map". The default keeps it; the switch gives the old behaviour back, live."""
    from deadbymapper.config.settings import Settings
    from deadbymapper.core.events import MatchState, MatchStateChanged, Role
    from deadbymapper.ui.bridge import AppBridge

    assert Settings().ui.dashboard_in_trial is True
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    dash = _window(qt, DASH)
    _pump(qt, bridge, 3)
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert _wait(qt, bridge, lambda: bridge.mode == "match")
    _pump(qt, bridge, 3)
    assert dash.isVisible() and bridge.showDashboardInMatch and not bridge.dashboardForced
    bridge.setDashboardInTrial(False)  # only the minimap, from now on - also in the running trial
    assert _wait(qt, bridge, lambda: not dash.isVisible())
    assert live.settings.ui.dashboard_in_trial is False
    bridge.setDashboardInTrial(True)
    assert _wait(qt, bridge, dash.isVisible)
    from PySide6.QtCore import QObject

    switch = dash.findChild(QObject, "dashboardInTrialSwitch")  # the Minimap card's TRIAL row
    assert switch is not None and switch.property("current") == 0
    bridge.setDashboardInTrial(False)
    assert _wait(qt, bridge, lambda: switch.property("current") == 1)
    bridge.setDashboardInTrial(True)
    assert warnings == []
    del engine


@pytest.mark.gui
def test_a_second_launch_brings_the_dashboard_up_during_a_trial(qt, live):
    """With the dashboard switched off for trials, a detected trial hides it. Starting the app again must
    not start a second copy (two copies answer the same F7): the running one shows its dashboard, until the
    trial is over."""
    from deadbymapper.core.events import MatchState, MatchStateChanged, Role
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.qt_app import raise_dashboard

    live.settings.ui.dashboard_in_trial = False  # the "only the minimap during a trial" choice
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    dash = _window(qt, DASH)
    _pump(qt, bridge, 3)
    assert dash.isVisible() and not bridge.dashboardForced
    # started again in the MENUS (the usual case): the dashboard only comes to the front - nothing is left
    # behind that would keep it up through the next trial (fair-play review 5)
    bridge.showDashboard()
    assert raise_dashboard(qt) and not bridge.dashboardForced
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert _wait(qt, bridge, lambda: bridge.mode == "match" and not dash.isVisible())  # only the pane remains
    bridge.showDashboard()  # what the request file of a second launch triggers
    assert raise_dashboard(qt)
    _pump(qt, bridge, 3)
    assert dash.isVisible() and bridge.dashboardForced and bridge.mode == "match"
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.MENU))
    assert _wait(qt, bridge, lambda: bridge.mode == "idle" and not bridge.dashboardForced)
    assert dash.isVisible()  # back to the normal rule
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert _wait(qt, bridge, lambda: not dash.isVisible())  # the next trial hides it again
    assert warnings == []
    del engine


def test_structures_that_move_are_reference_material_on_the_live_pane():
    """The layout diagrams' main building / shack / maze tiles are ONE possible layout (`fixed: false`):
    the map view marks them `ref`, and the live pane draws them only under the tiles switch and then
    only as reference (dashed, never filled). With the switch off the live pane is as before: without
    them (the lead relaxed CLAUDE.md's "never on the live pane" for exactly this, round 4)."""
    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.bridge import map_view
    from deadbymapper.world.map_registry import MapRegistry

    reg = MapRegistry.load()
    chapel = reg.get("crotus_prenn_asylum.father_campbells_chapel")
    assert any(s.id.startswith("layout_") and not s.fixed for s in chapel.structures)
    view = map_view(chapel)
    # every derived structure is reference material; the ones the tile grid already draws as squares
    # (M, S) are left to the grid, so no dashed line is drawn twice
    assert all(s["fixed"] is False and s["ref"] is True for s in view["structures"])
    assert {r["k"] for r in view["tiles"]["refs"]} >= {"M", "S"}
    authored = map_view(reg.get("test_realm.test_arena"))["structures"]
    assert [s["name"] for s in authored if s["ref"]] == ["Jungle gym (one arrangement)"]
    assert all(
        s["fixed"] is True and s["ref"] is False for s in authored if s["name"] != "Jungle gym (one arrangement)"
    )
    qml = (qml_dir() / "components" / "MapCanvas.qml").read_text(encoding="utf-8")
    assert "visible: !cv.live || modelData.fixed !== false || cv.tiles" in qml
    assert 'fillColor: !parent.ref && modelData.solid ? theme.structFillGlass : "transparent"' in qml
    assert "strokeColor: parent.ref ? theme.refStroke" in qml
