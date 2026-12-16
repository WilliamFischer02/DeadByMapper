"""F9 / F10 / F8 on the pane (lane m10/mark-feedback, the owner's first laptop trial, 2026-12-14): on an
outline-only map with the position shown as an AREA, six F9 and five F10 presses changed nothing on the pane.

Every press must be answered at once, a generator / gate mark becomes a find where the player stands
(merged with one already there), and while no position is earned the pane counts what was noted - never
drawing a find at a guessed place. Model and bridge first, then the pane offscreen (GUI tests wait for a
RESULT, never for a fixed number of pumps)."""

from __future__ import annotations

import os
import threading
import time

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    InteractionKind,
    InteractionObserved,
    MatchState,
    MatchStateChanged,
    PoseEstimate,
    PoseStatus,
    Role,
    UserMapOverride,
    UserMark,
)
from deadbymapper.world.map_registry import MapRegistry
from deadbymapper.world.match_model import MatchModel

S = 1_000_000_000
THOMPSON = "coldwind_farm.thompson_house"  # outline only: no generator / gate spots
ARENA = "test_realm.test_arena"
PANE = "DeadByMapper - Minimap"


def _model(map_id: str = THOMPSON) -> tuple[MatchModel, EventBus]:
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    bus.publish(UserMapOverride(ts_ns=1, map_id=map_id))
    return model, bus


def _area(t: float, rel: tuple[float, float], x: float = 28.0, y: float = 96.0) -> PoseEstimate:
    """The recorded situation: SEARCHING, the governor shows soft regions only."""
    return PoseEstimate(
        ts_ns=int(t * S),
        status=PoseStatus.SEARCHING,
        x=x,
        y=y,
        heading_deg=10.0,
        psi_deg=40.0,
        rel_xy=rel,
        display="area",
        regions=((x, y, 12.0, 0.4),),
        reason="not sure yet",
    )


def _mark(t: float, kind: str) -> UserMark:
    return UserMark(ts_ns=int(t * S), kind=kind)


# --------------------------------------------------------------------------- the model
def test_a_mark_under_an_area_display_is_one_find_that_is_not_pinned():
    model, bus = _model()
    bus.publish(_area(400.0, (63.6, -107.7)))
    for i in range(5):  # the owner's five F10 presses within 1.3 s
        bus.publish(_mark(458.2 + 0.3 * i, "exit_gate"))
    snap = model.snapshot()
    (gate,) = snap.discovered
    assert (gate.kind, gate.state, gate.visits, gate.marked) == ("exit_gate", "touched", 5, True)
    assert (gate.rx, gate.ry) == (63.6, -107.7)
    assert (gate.mx, gate.my, gate.pin) == (None, None, 0)  # an area is not a place (review 8)
    assert (snap.mark_seq, snap.mark_kind, snap.mark_find) == (5, "exit_gate", 0)
    # a generator further along the route is a second find; F8 is confirmed but is no find
    bus.publish(_area(500.0, (-6.3, -105.7)))
    bus.publish(_mark(509.8, "generator"))
    bus.publish(_mark(512.0, "note"))
    snap = model.snapshot()
    assert [d.kind for d in snap.discovered] == ["exit_gate", "generator"]
    assert (snap.mark_seq, snap.mark_kind, snap.mark_find) == (7, "note", -1)


def test_a_mark_at_a_generator_being_repaired_is_the_same_find():
    model, bus = _model()
    bus.publish(_area(100.0, (10.0, 0.0)))
    bus.publish(InteractionObserved(ts_ns=101 * S, kind=InteractionKind.GENERATOR, active=True))
    bus.publish(_area(104.0, (11.5, 1.0)))
    bus.publish(_mark(105.0, "generator"))
    (gen,) = model.snapshot().discovered
    assert (gen.visits, gen.state, gen.marked) == (2, "touched", True)
    assert model.snapshot().mark_find == 0


def test_a_mark_before_any_map_position_counts_at_the_route_position():
    """The owner's first F9, 14 s into the trial: NO_FIX, a relative pose (the route frame itself)."""
    model, bus = _model()
    bus.publish(PoseEstimate(ts_ns=14 * S, status=PoseStatus.NO_FIX, x=6.4, y=8.7, relative=True, display="none"))
    bus.publish(_mark(14.4, "generator"))
    (gen,) = model.snapshot().discovered
    assert (gen.rx, gen.ry, gen.located, gen.pin) == (6.4, 8.7, True, 0)
    # once a dot is earned it is pinned through it, like a generator worked on
    bus.publish(
        PoseEstimate(
            ts_ns=60 * S, status=PoseStatus.SEARCHING, x=50.0, y=50.0, psi_deg=0.0, rel_xy=(6.4, 8.7), display="dot"
        )
    )
    (gen,) = model.snapshot().discovered
    assert (gen.mx, gen.my, gen.pin) == (50.0, 50.0, 1)


def test_a_mark_with_no_position_at_all_is_counted_but_never_placed():
    model, bus = _model()
    assert model.snapshot().pose is None
    bus.publish(_mark(3.0, "generator"))
    bus.publish(_mark(3.4, "generator"))  # the same press repeated: one object
    (gen,) = model.snapshot().discovered
    assert (gen.located, gen.visits) == (False, 2)
    # a later pose with a placement never pins it (it has no place in the route), nor merges into it
    bus.publish(
        PoseEstimate(
            ts_ns=9 * S, status=PoseStatus.LOCKED, x=40.0, y=40.0, psi_deg=0.0, rel_xy=(0.0, 0.0), display="dot"
        )
    )
    bus.publish(_mark(9.5, "generator"))
    found = model.snapshot().discovered
    assert len(found) == 2 and (found[0].mx, found[0].pin) == (None, 0) and found[1].pin == 2


def test_a_mark_outside_a_trial_changes_nothing_and_a_new_trial_starts_clean():
    model, bus = _model()
    bus.publish(_area(10.0, (0.0, 0.0)))
    bus.publish(_mark(11.0, "exit_gate"))
    bus.publish(MatchStateChanged(ts_ns=20 * S, state=MatchState.POST_MATCH))
    bus.publish(_mark(21.0, "generator"))
    snap = model.snapshot()
    assert len(snap.discovered) == 1 and snap.mark_seq == 1  # the scoreboard press: nothing
    bus.publish(MatchStateChanged(ts_ns=30 * S, state=MatchState.MENU))
    bus.publish(MatchStateChanged(ts_ns=40 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert model.snapshot().discovered == ()  # nothing a key did outlives its trial


def test_a_map_with_spots_still_confirms_the_spot_under_a_lock():
    model, bus = _model(ARENA)
    gen = next(g for g in model.snapshot().gens if g.state == "candidate")
    bus.publish(
        PoseEstimate(
            ts_ns=10 * S, status=PoseStatus.LOCKED, x=gen.x, y=gen.y, psi_deg=0.0, rel_xy=(0.0, 0.0), display="dot"
        )
    )
    bus.publish(_mark(11.0, "generator"))
    snap = model.snapshot()
    assert next(g for g in snap.gens if g.id == gen.id).state == "spawned"
    (d,) = snap.discovered
    assert (d.mx, d.my, d.pin) == (round(gen.x, 2), round(gen.y, 2), 2)


# --------------------------------------------------------------------------- the bridge's pure parts
def test_noted_counts_only_what_the_pane_does_not_draw():
    from deadbymapper.ui.bridge import discovered_view, drawn_finds, mark_where, noted_view

    model, bus = _model()
    bus.publish(_area(100.0, (0.0, 0.0)))
    bus.publish(_mark(101.0, "generator"))
    bus.publish(_area(150.0, (40.0, 0.0)))
    bus.publish(_mark(151.0, "generator"))
    bus.publish(_mark(152.0, "exit_gate"))
    snap = model.snapshot()
    view = discovered_view(snap.discovered, snap.pose)
    assert view == {"frame": "none", "items": []}  # nothing at a map position
    drawn = drawn_finds(view, has_map=True)
    assert noted_view(snap.discovered, drawn) == {"generator": 2, "exit_gate": 1, "pallet": 0}
    assert mark_where(snap.discovered, snap.mark_find, drawn, view["frame"]) == "later"
    # a dot: each find is pinned through it and drawn; the tally only counts what is not drawn
    bus.publish(
        PoseEstimate(
            ts_ns=200 * S, status=PoseStatus.LOCKED, x=56.0, y=56.0, psi_deg=0.0, rel_xy=(40.0, 0.0), display="dot"
        )
    )
    snap = model.snapshot()
    view = discovered_view(snap.discovered, snap.pose)
    assert view["frame"] == "map" and len(view["items"]) == 3
    drawn = drawn_finds(view, has_map=True)
    assert noted_view(snap.discovered, drawn) == {"generator": 0, "exit_gate": 0, "pallet": 0}
    assert mark_where(snap.discovered, snap.mark_find, drawn, "map") == "map"
    # a breadcrumb view on a map WITH geometry does not exist: those finds are noted, not drawn
    crumbs = {"frame": "route", "items": [{"i": 0}, {"i": 1}]}
    assert drawn_finds(crumbs, has_map=True) == set() and drawn_finds(crumbs, has_map=False) == {0, 1}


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
    settings.ui.map_view = "2d"  # the toast's place is checked against the 2-D dot
    settings.ui.pane_center = "map"  # the map view's answers ("around you": tests/test_ui_around_pane.py)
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


def _discovered_markers(pane):
    out, todo = [], [pane.contentItem()]
    while todo:
        it = todo.pop()
        if it.metaObject().className().startswith("DiscoveredMarker") and it.isVisible():
            out.append(it)
        todo.extend(it.childItems())
    return out


@pytest.mark.gui
def test_the_pane_confirms_every_press_and_counts_what_it_cannot_draw(qt, live, monkeypatch):
    from PySide6.QtCore import QObject

    import deadbymapper.ui.bridge as bridge_mod
    from deadbymapper.ui.bridge import AppBridge

    monkeypatch.setattr(bridge_mod, "MARK_FLASH_S", 0.6)
    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    now = app.clock.now_ns
    _publish(
        app,
        MatchStateChanged(ts_ns=now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=now(), map_id=THOMPSON),
    )
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    find = lambda name: pane.findChild(QObject, name)  # noqa: E731
    assert _wait(qt, bridge, lambda: bridge.map.get("id") == THOMPSON)
    _publish(app, _area(now() / S, (63.6, -107.7)))
    assert _wait(qt, bridge, lambda: bridge.player.get("display") == "area")
    chip, hint, tally = find("paneMark"), find("paneHint"), find("paneNoted")
    assert chip.property("visible") is False and tally.property("visible") is False
    _publish(app, *[UserMark(ts_ns=now(), kind="exit_gate") for _ in range(5)])
    # at once: which key it was, and where it will be shown - never a place on the map
    assert _wait(qt, bridge, lambda: chip.property("visible") is True)
    assert bridge.hud["markFlash"] == "exit_gate" and bridge.hud["markWhere"] == "later"
    assert find("paneMarkText").property("text") == "Exit gate noted"
    assert find("paneMarkDetail").property("text") == " — shown once you're located"
    # one line: the confirmation takes the whole of it for a moment (hint, tally and legend give way)
    assert hint.property("visible") is False and tally.property("visible") is False
    assert find("paneRefLegend").property("visible") is False
    assert _wait(qt, bridge, lambda: bridge.noted == {"generator": 0, "exit_gate": 1, "pallet": 0})
    assert bridge.discovered["items"] == [] and _discovered_markers(pane) == []
    # the confirmation goes; the tally stays while the gate is not drawn
    assert _wait(qt, bridge, lambda: chip.property("visible") is False)
    assert _wait(qt, bridge, lambda: hint.property("visible") is True and tally.property("visible") is True)
    assert _discovered_markers(pane) == []
    # F8: confirmed, no find
    _publish(app, UserMark(ts_ns=now(), kind="note"))
    assert _wait(
        qt, bridge, lambda: find("paneMarkText").property("text") == "Moment noted" and chip.property("visible")
    )
    assert find("paneMarkDetail").property("text") == ""
    # a dot is earned where the player stands: the gate is pinned and drawn, the tally empties
    _publish(
        app,
        PoseEstimate(
            ts_ns=now(),
            status=PoseStatus.LOCKED,
            x=70.0,
            y=12.0,
            heading_deg=0.0,
            heading_sigma_deg=10.0,
            sigma_m=2.0,
            psi_deg=0.0,
            rel_xy=(63.6, -107.7),
            display="dot",
        ),
    )
    assert _wait(qt, bridge, lambda: bridge.noted == {"generator": 0, "exit_gate": 0, "pallet": 0})
    assert _wait(qt, bridge, lambda: tally.property("visible") is False and len(_discovered_markers(pane)) == 1)
    _publish(app, UserMark(ts_ns=now(), kind="generator"))
    assert _wait(qt, bridge, lambda: find("paneMarkText").property("text") == "Generator noted")
    assert _wait(qt, bridge, lambda: find("paneMarkDetail").property("text") == " — on the map")
    assert _wait(qt, bridge, lambda: len(_discovered_markers(pane)) == 2)
    assert warnings == []
    del engine


@pytest.mark.gui
def test_the_toast_answers_on_the_map_restarts_on_a_second_press_and_avoids_the_dot(qt, live, monkeypatch):
    """Mid-chase nobody reads an 11 px footer: each press shows a toast over the map for MARK_FLASH_S."""
    from PySide6.QtCore import QObject

    import deadbymapper.ui.bridge as bridge_mod
    from deadbymapper.ui.bridge import AppBridge

    monkeypatch.setattr(bridge_mod, "MARK_FLASH_S", 1.2)
    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    now = app.clock.now_ns
    _publish(
        app,
        MatchStateChanged(ts_ns=now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        UserMapOverride(ts_ns=now(), map_id=ARENA),
    )
    pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
    find = lambda name: pane.findChild(QObject, name)  # noqa: E731
    canvas, toast, text = find("mapCanvas"), find("paneToast"), find("paneToastText")
    assert _wait(qt, bridge, lambda: canvas.property("hasMap"))

    def dot(x: float, y: float) -> None:
        _publish(
            app,
            PoseEstimate(
                ts_ns=now(), status=PoseStatus.LOCKED, x=x, y=y, heading_deg=0.0, heading_sigma_deg=10.0,
                sigma_m=2.0, psi_deg=0.0, rel_xy=(x, y), display="dot",
            ),
        )  # fmt: skip
        assert _wait(qt, bridge, lambda: canvas.property("shownMX") == x and canvas.property("shownMY") == y)

    def one_refresh() -> None:
        bridge.refresh()
        qt.processEvents()

    dot(48.0, 20.0)  # far from the toast's low spot
    assert toast.property("visible") is False
    _publish(app, UserMark(ts_ns=now(), kind="generator"))
    one_refresh()  # within one refresh of the mark
    assert toast.property("visible") is True and text.property("text") == "Generator noted"
    assert toast.property("atTop") is False and toast.property("opacity") == 1.0
    # over the bottom of the map, centred, above the scale-bar row
    map_bottom = canvas.property("y") + canvas.property("oy") + canvas.property("mapH") * canvas.property("s")
    assert toast.property("y") + toast.property("height") < map_bottom - 20
    cx = toast.property("x") + toast.property("width") / 2
    assert abs(cx - (canvas.property("x") + canvas.property("width") / 2)) <= 1
    # a second press 0.9 s later restarts it: still fully there when the first would have faded
    time.sleep(0.9)
    _publish(app, UserMark(ts_ns=now(), kind="exit_gate"))
    one_refresh()
    assert toast.property("starts") == 2 and text.property("text") == "Exit gate noted"
    first_end = time.monotonic() + 0.4
    assert _wait(qt, bridge, lambda: time.monotonic() > first_end)
    assert toast.property("visible") is True and toast.property("opacity") == 1.0
    # gone after MARK_FLASH_S
    assert _wait(qt, bridge, lambda: toast.property("visible") is False, timeout=2.0)
    # the dot right where the toast would sit: the toast goes to the top of the map
    s, oy = canvas.property("s"), canvas.property("oy")
    low_mid = (toast.property("lowY") + toast.property("height") / 2 - oy) / s
    dot(48.0, round(low_mid, 1))
    _publish(app, UserMark(ts_ns=now(), kind="note"))
    one_refresh()
    assert toast.property("visible") is True and text.property("text") == "Moment noted"
    assert toast.property("atTop") is True
    assert toast.property("y") + toast.property("height") < canvas.property("y") + canvas.property("ppy") - 10
    assert warnings == []
    del engine


def test_f6_is_the_floor_change_mark_a_label_that_is_answered_and_never_a_find():
    """The owner's key for "I am changing floor here" (2026-12-14): F6 -> UserMark("floor_change"). The
    pane answers it like a note; it is no find, and the localizer does nothing with it yet."""
    from deadbymapper.core.events import KeyEvent
    from deadbymapper.input.hotkeys import HotkeyMapper
    from deadbymapper.input.keymap import MARK_KINDS, VK, KeyMap
    from deadbymapper.world.match_model import MARKABLE

    assert "floor_change" in MARK_KINDS and "floor_change" not in MARKABLE
    model, bus = _model()
    marks: list[UserMark] = []
    bus.subscribe(UserMark, marks.append)
    HotkeyMapper(KeyMap.load()).attach(bus)
    before = model.snapshot()
    bus.publish(KeyEvent(ts_ns=2, vk=VK["F6"], down=True))
    bus.publish(KeyEvent(ts_ns=3, vk=VK["F6"], down=False))
    assert [m.kind for m in marks] == ["floor_change"]
    snap = model.snapshot()
    assert snap.mark_seq == before.mark_seq + 1 and snap.mark_kind == "floor_change" and snap.mark_find == -1
    assert len(snap.discovered) == len(before.discovered)  # not a find
