"""Pallets the player dropped, vaults and the basement on the pane and the Routes page (lane m12/places-ui).

The owner's wish: "mark on the map where the player dropped a pallet or slid over a dropped pallet, so they
know which pallets along their route are already down"; mark the basement when they find out where it is.

The honesty rules of every other find apply without exception: nothing is drawn when the display governor
refuses the placement ("area" / "none"), a find pinned under an estimate is dimmed, the basement is ALWAYS an
approximate AREA, and nothing is snapped onto one of the map's spots. A vault is a window OR a fallen pallet -
never drawn or called a pallet. Old sessions have no places and show nothing, without an error."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    MatchState,
    MatchStateChanged,
    PlaceObserved,
    PoseEstimate,
    PoseStatus,
    Role,
    UserMapOverride,
)
from deadbymapper.world.map_registry import MapRegistry
from deadbymapper.world.match_model import MatchModel


def _append_to(path):
    """Open for appending; the running app's ``digest.being_written`` probe shuts writers out for an instant."""
    for _ in range(20):
        try:
            return path.open("a", encoding="utf-8")
        except PermissionError:
            time.sleep(0.05)
    return path.open("a", encoding="utf-8")


S = 1_000_000_000
ARENA = "test_realm.test_arena"
THOMPSON = "coldwind_farm.thompson_house"  # outline only: no generator / gate spots
PANE = "DeadByMapper - Minimap"


class Trial:
    """A match model in a trial on ``map_id``; the player walks east along y = 0 of the route frame at 4 m/s.
    ``pose`` decides how the route sits on the map (default: a lock, map = route + (10, 60))."""

    def __init__(self, map_id: str = ARENA):
        self.bus = EventBus(synchronous=True)
        self.model = MatchModel(MapRegistry.load(), ManualClock())
        self.model.attach(self.bus)
        self.bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.LOADING))
        self.bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.bus.publish(UserMapOverride(ts_ns=2, map_id=map_id))
        self.t = 0.0

    def walk(self, t_end: float, x=lambda t: 4.0 * t, y=lambda t: 0.0, **pose) -> None:
        while self.t < t_end - 1e-9:
            self.t = round(self.t + 0.1, 3)
            rx, ry = x(self.t), y(self.t)
            kw = {
                "status": PoseStatus.LOCKED,
                "x": rx + 10.0,
                "y": ry + 60.0,
                "psi_deg": 0.0,
                "rel_xy": (rx, ry),
                "heading_deg": 90.0,
                "display": "dot",
            } | pose
            self.bus.publish(PoseEstimate(ts_ns=int(self.t * S), **kw))

    def act(self, kind: str, act_s: float, **kw) -> None:
        self.bus.publish(PlaceObserved(ts_ns=int(self.t * S), kind=kind, act_ns=int(act_s * S), **kw))

    @property
    def snap(self):
        return self.model.snapshot()


# --------------------------------------------------------------------------- the bridge's pure parts
def test_places_are_drawn_under_a_lock_and_never_snapped_onto_a_map_spot():
    from deadbymapper.ui.bridge import discovered_view

    tr = Trial()
    gen = next(g for g in tr.snap.gens if g.state == "candidate")
    # walk right past one of the map's generator spots, 2 m beside it, and drop a pallet there
    gx, gy = gen.x - 10.0, gen.y - 60.0 + 2.0
    tr.walk(5.0, x=lambda t: gx - 4.0 * (5.0 - t), y=lambda t: gy)
    tr.act("pallet_dropped", 4.8)
    tr.walk(9.0, x=lambda t: gx + 4.0 * (t - 5.0), y=lambda t: gy)
    tr.act("vaulted", 8.5)  # 14 m on: a vault spot of unknown kind
    tr.act("basement_exit", 8.9)
    view = discovered_view(tr.snap.discovered, tr.snap.pose, tr.snap.gens, tr.snap.gates)
    assert view["frame"] == "map"
    by_kind = {it["kind"]: it for it in view["items"]}
    assert set(by_kind) == {"pallet", "vault", "basement"}
    pallet = by_kind["pallet"]
    assert (pallet["state"], pallet["approx"]) == ("dropped", False)
    assert pallet["x"] != pytest.approx(gen.x, abs=0.05) or pallet["y"] != pytest.approx(gen.y, abs=0.05)
    assert abs(pallet["y"] - (gen.y + 2.0)) < 0.6  # where the player stood, not on the generator spot
    assert by_kind["vault"]["approx"] is False and by_kind["vault"]["state"] == "seen"
    # the basement is an area, approximate even under a lock
    assert by_kind["basement"]["approx"] is True and by_kind["basement"]["r"] == pytest.approx(15.0)
    # drawing order: the basement area under everything, vaults, then pallets; objectives come after them
    assert [it["kind"] for it in view["items"]] == ["basement", "vault", "pallet"]


def test_a_refused_placement_draws_no_place_and_the_tally_counts_the_pallets_only():
    from deadbymapper.ui.bridge import discovered_view, drawn_finds, noted_view

    tr = Trial(THOMPSON)
    area = {"status": PoseStatus.SEARCHING, "display": "area", "regions": ((40.0, 60.0, 12.0, 0.5),)}
    tr.walk(10.0, **area)
    tr.act("pallet_dropped", 5.0)
    tr.act("vaulted", 9.0)
    tr.act("basement_exit", 9.9)
    tr.walk(30.0, **area)
    tr.act("pallet_dropped", 29.0)
    snap = tr.snap
    assert sorted(d.kind for d in snap.discovered) == ["basement", "pallet", "pallet", "vault"]
    view = discovered_view(snap.discovered, snap.pose, snap.gens, snap.gates)
    assert view == {"frame": "none", "items": []}  # an area is not a place (review 8)
    drawn = drawn_finds(view, has_map=True)
    assert noted_view(snap.discovered, drawn) == {"generator": 0, "exit_gate": 0, "pallet": 2}


def test_a_place_pinned_under_an_estimate_is_dimmed():
    from deadbymapper.ui.bridge import discovered_view

    tr = Trial()
    tr.walk(6.0, status=PoseStatus.SEARCHING)
    tr.act("pallet_dropped", 5.5)
    tr.act("vaulted", 5.9)  # 1.6 m on, after the drop: a visit to the pallet, not a second marker
    view = discovered_view(tr.snap.discovered, tr.snap.pose, tr.snap.gens, tr.snap.gates)
    (pallet,) = view["items"]
    assert (pallet["kind"], pallet["approx"], pallet["visits"]) == ("pallet", True, 2)


def test_breadcrumb_trials_draw_places_in_route_coordinates():
    from deadbymapper.ui.bridge import discovered_view, drawn_finds, noted_view

    tr = Trial(THOMPSON)
    rel = {"status": PoseStatus.NO_MAP, "relative": True, "psi_deg": None, "rel_xy": None, "display": ""}
    tr.walk(8.0, x=lambda t: 4.0 * t, **rel)
    tr.act("pallet_dropped", 3.0)
    tr.act("basement_exit", 7.5)
    view = discovered_view(tr.snap.discovered, tr.snap.pose)
    assert view["frame"] == "route"
    by_kind = {it["kind"]: it for it in view["items"]}
    assert by_kind["pallet"]["x"] == pytest.approx(22.0, abs=0.5)  # route x = pose x = 4 t + 10 at 3 s
    assert by_kind["basement"]["approx"] is True  # an area, whatever the frame
    # without map geometry the breadcrumb view draws them; on a map WITH geometry nothing is drawn: counted
    assert drawn_finds(view, has_map=False) == {0, 1}
    assert noted_view(tr.snap.discovered, drawn_finds(view, has_map=True))["pallet"] == 1


# --------------------------------------------------------------------------- the Routes page (pure)
def _acts(*rows):
    return [{"act_ns": int(t * S), "kind": k, "detail": d} for t, k, d in rows]


def test_the_watched_route_gets_the_same_places_as_the_pane():
    from deadbymapper.ui.playback import places_from_acts

    def at(t):  # east at 4 m/s, then a turn back west at 20 s
        return (4.0 * t, 0.0) if t <= 20 else (80.0 - 4.0 * (t - 20.0), 0.0)

    acts = _acts(
        (5.0, "pallet_dropped", "stun"),
        (5.6, "pallet_dropped", ""),  # the same drop, reported twice
        (12.0, "vaulted", "fast"),  # a window or a pallet somewhere: a vault spot
        (12.3, "vaulted", ""),  # the same spot again
        (34.6, "vaulted", ""),  # back west at x = 18.4 m: within 4 m of the pallet at 20 m -> a visit to it
        (30.0, "basement_exit", ""),
        (50.0, "basement_exit", ""),  # one basement per map
        (51.0, "something_new", ""),
    )
    places, ticks = places_from_acts(acts, 0, at)
    assert [(p["kind"], p["visits"]) for p in places] == [("pallet", 2), ("vault", 2), ("basement", 1)]
    assert places[0]["x"] == pytest.approx(20.0) and places[1]["x"] == pytest.approx(48.0)
    assert places[2]["t"] == pytest.approx(28.0) and places[2]["x"] == pytest.approx(48.0)  # 2 s before the line
    kinds = [(k["t"], k["kind"]) for k in ticks]
    assert kinds.count((5.0, "place_pallet")) == 1 and len([k for k in kinds if k[1] == "place_pallet"]) == 1
    assert [k for k in kinds if k[1] == "place_vault"] == [
        (12.0, "place_vault"),
        (12.3, "place_vault"),
        (34.6, "place_vault"),
    ]
    labels = {k["t"]: k["label"] for k in ticks}
    assert "stunned" in labels[5.0]
    assert "window or a pallet" in labels[12.0] and "pallet you dropped" in labels[34.6]
    assert all("pallet" not in p["kind"] for p in places if p["kind"] == "vault")
    assert len([k for k in kinds if k[1] == "place_basement"]) == 2  # two moments, one area


def test_a_vault_before_the_drop_is_not_at_the_pallet():
    from deadbymapper.ui.playback import places_from_acts

    places, ticks = places_from_acts(_acts((3.0, "vaulted", ""), (7.0, "pallet_dropped", "")), 0, lambda t: (20.0, 0.0))
    assert [p["kind"] for p in places] == ["vault", "pallet"]
    assert "window or a pallet" in ticks[0]["label"]


def test_places_are_read_from_the_session_events_and_old_sessions_have_none(tmp_path):
    from deadbymapper.ui.playback import _read_session_events

    d = tmp_path / "s"
    d.mkdir()
    start, end = 100 * S, 200 * S
    lines = [
        {"type": "UserMark", "ts_ns": 120 * S, "kind": "generator", "note": ""},
        {"type": "PlaceObserved", "ts_ns": 131 * S, "kind": "pallet_dropped", "act_ns": 130 * S, "detail": "stun"},
        {"type": "PlaceObserved", "ts_ns": 150 * S, "kind": "vaulted", "act_ns": 0},  # act unknown: publication time
        {"type": "PlaceObserved", "ts_ns": 99 * S, "kind": "vaulted", "act_ns": 98 * S},  # before the trial
        {"type": "PlaceObserved", "ts_ns": 201 * S, "kind": "basement_exit", "act_ns": 201 * S},  # after it
    ]
    text = "\n".join(json.dumps(r) for r in lines) + '\n{"type": "PlaceObserved", broken\n'
    (d / "events.jsonl").write_text(text, encoding="utf-8")
    marks, places = _read_session_events(d, start, end)
    assert marks == [(120 * S, "generator")]
    assert places == [
        {"act_ns": 130 * S, "kind": "pallet_dropped", "detail": "stun"},
        {"act_ns": 150 * S, "kind": "vaulted", "detail": ""},
    ]
    old = tmp_path / "old"
    old.mkdir()
    (old / "events.jsonl").write_text(json.dumps(lines[0]) + "\n", encoding="utf-8")
    assert _read_session_events(old, start, end) == ([(120 * S, "generator")], [])
    assert _read_session_events(tmp_path / "missing", start, end) == ([], [])


def test_load_playback_carries_places_and_an_old_session_shows_none(tmp_path):
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.ui.playback import load_playback, playback_view
    from test_ui_routes_playback import SID, START_NS, _write_knowledge, _write_session

    store = KnowledgeStore(tmp_path / "knowledge")
    _write_knowledge(store)
    d = _write_session(tmp_path / "rec", video=False)
    old = playback_view(load_playback(store, tmp_path / "rec", SID, 0))
    assert old["places"] == [] and not any(k["kind"].startswith("place_") for k in old["ticks"])
    with _append_to(d / "events.jsonl") as fh:
        for act_s, kind in ((8.0, "pallet_dropped"), (30.0, "vaulted"), (47.0, "basement_exit")):
            rec = {
                "type": "PlaceObserved",
                "ts_ns": START_NS + int((act_s + 1) * S),
                "kind": kind,
                "act_ns": START_NS + int(act_s * S),
                "detail": "",
                "confidence": 0.9,
                "source": "prompt+feed",
            }
            fh.write(json.dumps(rec) + "\n")
    v = playback_view(load_playback(store, tmp_path / "rec", SID, 0))
    assert [p["kind"] for p in v["places"]] == ["basement", "vault", "pallet"]  # drawing order
    pallet = next(p for p in v["places"] if p["kind"] == "pallet")
    assert pallet["t"] == 8.0 and pallet["y"] < 0  # on the route, walked "up" first
    assert [k["kind"] for k in v["ticks"] if k["kind"].startswith("place_")] == [
        "place_pallet",
        "place_vault",
        "place_basement",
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

    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = app_mod.App("live", Settings())
    # held: the session and its evidence are written by hand (test_ui_routes_playback.live)
    app.digest.busy = lambda: True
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


def _items(pane, name):
    """Visible items called ``name`` anywhere in the pane's item tree (Repeater delegates included)."""
    out, todo = [], [pane.contentItem()]
    while todo:
        it = todo.pop()
        if it.objectName() == name and it.isVisible():
            out.append(it)
        todo.extend(it.childItems())
    return out


def _markers(pane):
    out, todo = [], [pane.contentItem()]
    while todo:
        it = todo.pop()
        if it.metaObject().className().startswith("DiscoveredMarker") and it.isVisible():
            out.append(it)
        todo.extend(it.childItems())
    return sorted(str(m.property("kind")) for m in out)


def _poses(app, t0_s: float, n: int, **kw):
    """Locked poses walking east along route y = 0 (map = route + (10, 60)), 0.1 s apart."""
    out = []
    for i in range(n):
        t = t0_s + 0.1 * i
        rx = 2.0 * (t - t0_s)
        base = {
            "status": PoseStatus.LOCKED,
            "x": rx + 10.0,
            "y": 60.0,
            "psi_deg": 0.0,
            "rel_xy": (rx, 0.0),
            "heading_deg": 90.0,
            "sigma_m": 1.5,
            "display": "dot",
        }
        out.append(PoseEstimate(ts_ns=int(t * S), **(base | kw)))
    return out


@pytest.mark.gui
def test_the_pane_draws_places_under_a_dot_and_counts_pallets_under_an_area(qt, live):
    from PySide6.QtCore import QObject

    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    try:
        t0 = app.clock.now_ns() / S
        _publish(
            app,
            MatchStateChanged(ts_ns=int(t0 * S), state=MatchState.LOADING),
            MatchStateChanged(ts_ns=int(t0 * S) + 1, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
            UserMapOverride(ts_ns=int(t0 * S) + 2, map_id=ARENA),
        )
        pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
        find = lambda name: pane.findChild(QObject, name)  # noqa: E731
        assert _wait(qt, bridge, lambda: bridge.map.get("id") == ARENA)
        _publish(app, *_poses(app, t0, 60))
        t1 = t0 + 6.0
        _publish(
            app,
            PlaceObserved(ts_ns=int(t1 * S), kind="pallet_dropped", act_ns=int((t0 + 1.0) * S)),
            PlaceObserved(ts_ns=int(t1 * S), kind="vaulted", act_ns=int((t0 + 4.0) * S)),
            PlaceObserved(ts_ns=int(t1 * S), kind="basement_exit", act_ns=int((t0 + 5.9) * S)),
        )
        assert _wait(qt, bridge, lambda: _markers(pane) == ["basement", "pallet", "vault"]), _markers(pane)
        assert find("paneNoted").property("visible") is False  # everything noted is drawn
        # the basement says what it is; the pallet / vault markers are glyphs only
        assert len(_items(pane, "basementLabel")) == 1
        # the placement is refused from here on: what was pinned under the lock stays, a new drop is counted
        area = {"status": PoseStatus.SEARCHING, "display": "area", "regions": ((60.0, 60.0, 12.0, 0.5),)}
        _publish(app, *_poses(app, t1 + 0.1, 30, **area))
        t2 = t1 + 3.0
        _publish(app, PlaceObserved(ts_ns=int(t2 * S), kind="pallet_dropped", act_ns=int((t2 - 1.0) * S)))
        assert _wait(qt, bridge, lambda: bridge.noted.get("pallet") == 1)
        assert _wait(qt, bridge, lambda: find("paneNoted").property("visible") is True)
        assert find("paneNoted").property("pallets") == 1
        assert _markers(pane) == ["basement", "pallet", "vault"]  # the new pallet is not drawn
        assert warnings == []
    finally:
        del engine


@pytest.mark.gui
def test_the_routes_page_draws_the_places_on_the_watched_route_and_its_timeline(qt, live, monkeypatch):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir, recordings_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme
    from test_ui_routes_playback import START_NS, _route_item, _write_knowledge, _write_session

    _write_knowledge(live.knowledge)
    d = _write_session(recordings_dir(), video=False)
    with _append_to(d / "events.jsonl") as fh:
        for act_s, kind in ((8.0, "pallet_dropped"), (30.0, "vaulted"), (47.0, "basement_exit")):
            rec = {
                "type": "PlaceObserved",
                "ts_ns": START_NS + int((act_s + 1) * S),
                "kind": kind,
                "act_ns": START_NS + int(act_s * S),
                "detail": "",
                "confidence": 0.9,
                "source": "prompt+feed",
            }
            fh.write(json.dumps(rec) + "\n")
    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: [_route_item()])
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        assert engine.rootObjects(), warnings
        assert _wait(qt, bridge, lambda: bridge.routes.get("state") == "ready")
        dash = [w for w in qt.topLevelWindows() if w.title() == "DeadByMapper"][-1]
        dash.setProperty("page", "routes")
        assert _wait(qt, bridge, lambda: bridge.playback.get("state") == "ready")
        assert [p["kind"] for p in bridge.playback["places"]] == ["basement", "vault", "pallet"]

        def drawn():
            out, todo = [], [dash.contentItem()]
            while todo:
                it = todo.pop()
                if it.metaObject().className().startswith("DiscoveredMarker") and it.isVisible():
                    out.append((str(it.property("kind")), round(float(it.property("opacity")), 2)))
                todo.extend(it.childItems())
            return sorted(out)

        bridge.seekPlayback(20.0)  # after the drop, before the vault and the basement: those two are dim
        assert _wait(qt, bridge, lambda: drawn() == [("basement", 0.35), ("pallet", 1.0), ("vault", 0.35)]), drawn()
        assert len(_items(dash, "mapPlaceLegend")) == 1
        bridge.seekPlayback(55.0)
        assert _wait(qt, bridge, lambda: drawn() == [("basement", 1.0), ("pallet", 1.0), ("vault", 1.0)]), drawn()
        assert warnings == []
    finally:
        bridge.flush()
        del engine


@pytest.mark.gui
def test_the_tally_keeps_generators_and_gates_first_and_folds_extra_pallets_into_the_plus(qt):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlComponent, QQmlEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.theme import theme

    engine = QQmlEngine()
    engine.rootContext().setContextProperty("theme", theme())
    comp = QQmlComponent(engine, QUrl.fromLocalFile(str(qml_dir() / "components" / "NotedTally.qml")))
    tally = comp.create()
    assert tally is not None, comp.errorString()
    try:
        for (gens, gates, pallets), (shown, more) in {
            (0, 0, 2): (2, False),
            (1, 0, 5): (3, True),  # at most three pallet glyphs
            (5, 2, 3): (2, True),  # nine glyphs in all: the pallets give way, never a generator or gate
            (7, 3, 1): (0, True),
        }.items():
            tally.setProperty("gens", gens)
            tally.setProperty("gates", gates)
            tally.setProperty("pallets", pallets)
            assert tally.property("shownGens") == min(gens, 7) and tally.property("shownGates") == min(gates, 7)
            assert (tally.property("shownPallets"), tally.property("more")) == (shown, more)
    finally:
        del tally
        del engine
