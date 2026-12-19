from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from deadbymapper.core import events as ev
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock, ns_to_s, s_to_ns
from deadbymapper.core.geometry import (
    angle_diff_deg,
    circular_mean_deg,
    heading_of,
    heading_unit,
    intent_angle_deg,
    points_in_polygon,
    polygon_area,
    wrap_deg_signed,
)


# --------------------------------------------------------------------------- clock
def test_manual_clock_monotonic():
    c = ManualClock(5)
    c.advance_s(0.5)
    assert c.now_ns() == 5 + 500_000_000
    with pytest.raises(ValueError):
        c.set_ns(0)
    assert ns_to_s(s_to_ns(1.25)) == 1.25


# --------------------------------------------------------------------------- events
def _sample_events() -> list[ev.Event]:
    return [
        ev.Tick(ts_ns=1),
        ev.KeyEvent(ts_ns=2, vk=0x57, down=True),
        ev.MouseDelta(ts_ns=3, dx=-12, dy=4),
        ev.MatchStateChanged(ts_ns=4, state=ev.MatchState.IN_MATCH, role=ev.Role.SURVIVOR),
        ev.MapIdentified(ts_ns=5, map_id="macmillan_estate.coal_tower", confidence=0.9, source=ev.MapSource.OCR_INTRO),
        ev.InteractionObserved(ts_ns=6, kind=ev.InteractionKind.GENERATOR, active=True),
        ev.TerrorRadiusObserved(ts_ns=7, tier=2, bpm=95.0),
        ev.UserFix(ts_ns=8, pos_m=(10.5, 20.0)),
        ev.MapAmbiguous(ts_ns=9, candidates=("a.b", "c.d")),
        ev.MapCleared(ts_ns=9, reason="the next trial is loading"),
        ev.PoseEstimate(
            ts_ns=10,
            status=ev.PoseStatus.LOCKED,
            x=1.0,
            y=2.0,
            heading_deg=90.0,
            sigma_m=1.5,
            hypotheses=((1.0, 2.0, 0.9), (30.0, 40.0, 0.1)),
            psi_deg=12.0,
            rel_xy=(3.0, 4.0),
        ),
        ev.PoseEstimate(ts_ns=11, status=ev.PoseStatus.NO_FIX),  # sigma inf, heading None
        ev.PoseEstimate(  # round 4: a governed pose (area with two regions)
            ts_ns=11,
            status=ev.PoseStatus.SEARCHING,
            x=1.0,
            y=2.0,
            display="area",
            regions=((1.0, 2.0, 12.0, 0.3), (40.0, 50.0, 30.0, 0.1)),
            switch_seq=3,
            reason="two places look alike",
        ),
        ev.MouseDelta(ts_ns=11, dx=40, dy=-2, reports=5),
        ev.GameSettingsObserved(
            ts_ns=11,
            values={"SurvivorMouseSensitivity": "50", "FieldOfView": "87"},
            source="GameUserSettings.ini",
            changed=("FieldOfView",),
        ),
        ev.LogEvent(ts_ns=12, kind="map_hint", data={"token": "Ind_CoalTower"}),
        ev.UserMark(ts_ns=13, kind="generator"),
        ev.HeadingAnchorObserved(ts_ns=13, anchor="moon", bearing_deg=-12.5, elevation_deg=31.0, confidence=0.8),
        ev.HeadingAnchorObserved(ts_ns=13),
        ev.UserTrialControl(ts_ns=14, action="start", role=ev.Role.SURVIVOR),
        ev.MatchStateChanged(ts_ns=15, state=ev.MatchState.IN_MATCH, role=ev.Role.SURVIVOR, manual=True),
    ]


def test_event_record_roundtrip():
    for e in _sample_events():
        rec = ev.to_record(e)
        back = ev.from_record(rec)
        assert back == e, (e, back)
        assert type(back) is type(e)


def test_every_event_type_is_registered_and_frozen():
    types = ev.event_types()
    assert {"Tick", "PoseEstimate", "KeyEvent", "ScreenObserved"} <= set(types)
    e = ev.Tick(ts_ns=1)
    with pytest.raises(AttributeError):
        e.ts_ns = 2  # type: ignore[misc]


# --------------------------------------------------------------------------- bus
def test_bus_dispatch_by_type_mro_and_wildcard():
    bus = EventBus(synchronous=True)
    got: dict[str, list] = {"tick": [], "any": [], "base": []}
    bus.subscribe(ev.Tick, got["tick"].append)
    bus.subscribe(ev.Event, got["base"].append)
    bus.subscribe(None, got["any"].append)
    bus.publish(ev.Tick(ts_ns=1))
    bus.publish(ev.KeyEvent(ts_ns=2, vk=1, down=True))
    assert len(got["tick"]) == 1 and len(got["base"]) == 2 and len(got["any"]) == 2


def test_bus_handler_errors_are_isolated():
    bus = EventBus(synchronous=True)
    seen = []

    def boom(_e):
        raise RuntimeError("x")

    bus.subscribe(ev.Tick, boom)
    bus.subscribe(ev.Tick, seen.append)
    bus.publish(ev.Tick(ts_ns=1))
    assert seen and bus.error_count == 1


def test_bus_unsubscribe_and_threaded_order():
    bus = EventBus()
    seen: list[int] = []
    done = threading.Event()

    def h(e):
        seen.append(e.ts_ns)
        if e.ts_ns == 99:
            done.set()

    unsub = bus.subscribe(ev.Tick, h)
    bus.start()
    for i in range(100):
        bus.publish(ev.Tick(ts_ns=i))
    assert done.wait(2.0)
    bus.stop()
    assert seen == list(range(100))
    unsub()
    sync = EventBus(synchronous=True)
    u = sync.subscribe(ev.Tick, seen.append)
    u()
    sync.publish(ev.Tick(ts_ns=1000))
    assert 1000 not in seen
    time.sleep(0)


# --------------------------------------------------------------------------- geometry
def test_heading_conventions():
    assert heading_unit(0) == pytest.approx((0.0, -1.0))  # north = up = -y
    assert heading_unit(90) == pytest.approx((1.0, 0.0))  # east = +x
    assert heading_of(0, -5) == pytest.approx(0.0)
    assert heading_of(5, 0) == pytest.approx(90.0)
    assert heading_of(0, 5) == pytest.approx(180.0)
    assert angle_diff_deg(10, 350) == pytest.approx(20.0)
    assert wrap_deg_signed(190) == pytest.approx(-170.0)


@pytest.mark.parametrize(
    ("keys", "angle"),
    [
        ((True, False, False, False), 0.0),
        ((False, False, False, True), 90.0),
        ((False, True, False, False), 180.0),
        ((False, False, True, False), 270.0),
        ((True, False, False, True), 45.0),
        ((True, True, False, False), None),
    ],
)
def test_intent_angle(keys, angle):
    got = intent_angle_deg(*keys)
    assert (got is None and angle is None) or got == pytest.approx(angle)


def test_circular_mean_wraps():
    mean, std = circular_mean_deg(np.array([350.0, 10.0]))
    assert mean == pytest.approx(0.0, abs=1e-6) or mean == pytest.approx(360.0, abs=1e-6)
    assert std < 15


def test_points_in_polygon_and_area():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    xs = np.array([5.0, 11.0, 0.5])
    ys = np.array([5.0, 5.0, 9.5])
    assert points_in_polygon(xs, ys, sq).tolist() == [True, False, True]
    assert polygon_area(sq) == pytest.approx(100.0)
    assert math.isclose(polygon_area([(0, 0), (4, 0), (0, 3)]), 6.0)


def test_records_written_before_round_4_still_load():
    """Old recordings have no display / regions / switch_seq / reason on a pose and no reports on a mouse
    delta: the defaults apply (ungoverned pose, one report)."""
    pose = ev.from_record({"type": "PoseEstimate", "ts_ns": 5, "status": "searching", "x": 1.0, "y": 2.0})
    assert pose.display == "" and pose.regions == () and pose.switch_seq == 0 and pose.reason == ""
    delta = ev.from_record({"type": "MouseDelta", "ts_ns": 6, "dx": 3, "dy": -1})
    assert delta.reports == 1


def test_replay_skips_and_counts_records_this_build_cannot_read(tmp_path):
    """m14/integrity: an unknown event type was skipped (KeyError), an unknown ENUM value (a newer build's
    MatchState, PlayerStatus ...) raised ValueError and ended the whole replay."""
    import json

    from deadbymapper.core.events import MatchState, MatchStateChanged, Tick, to_record
    from deadbymapper.recording.replayer import read_events

    good = [Tick(ts_ns=1), Tick(ts_ns=4)]
    rec_state = to_record(MatchStateChanged(ts_ns=2, state=MatchState.IN_MATCH))
    rec_state["state"] = "a_state_from_a_newer_build"
    lines = [to_record(good[0]), rec_state, {"type": "EventFromTheFuture", "ts_ns": 3}, to_record(good[1])]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    assert list(read_events(tmp_path, skip_types=())) == good  # the replay goes on past both records
    skipped: dict[str, int] = {}
    got = list(read_events(tmp_path, skip_types=(), skipped=skipped))
    assert got == good
    assert skipped == {"unknown_value": 1, "unknown_type": 1}


def test_a_test_never_gets_the_players_real_folder(monkeypatch):
    """A debugging test run from a scratch folder (no conftest) wrote a session into the owner's recordings and
    knowledge (2026-12-17): under pytest ``user_dir`` refuses to fall back to the real folder."""
    from deadbymapper.config import paths

    monkeypatch.delenv("DBM_USER_DIR")
    with pytest.raises(RuntimeError, match="DBM_USER_DIR"):
        paths.user_dir()
    with pytest.raises(RuntimeError, match="DBM_USER_DIR"):
        paths.recordings_dir()


def test_the_grid_point_in_polygon_is_bit_identical_to_the_general_one(registry):
    """``grid_in_polygon`` replaced ``points_in_polygon`` in the occupancy grid for speed only: every real outline, at
    sample points like the grid's own, and odd polygons (a vertex on a sample row, a horizontal edge, a closed ring)."""
    import numpy as np

    from deadbymapper.core.geometry import grid_in_polygon, points_in_polygon

    def same(poly, xs, ys):
        mesh_x, mesh_y = np.meshgrid(xs, ys)
        return np.array_equal(grid_in_polygon(xs, ys, poly), points_in_polygon(mesh_x, mesh_y, poly))

    checked = 0
    for m in registry.all():
        if not m.has_geometry:
            continue
        polys = [m.bounds_polygon_m, *(s.polygon_m for s in m.structures)]
        for ox, oy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75)):
            xs = (np.arange(int(m.width_m)) + ox) * 1.0  # 1 m: every edge is crossed, the test stays quick
            ys = (np.arange(int(m.height_m)) + oy) * 1.0
            assert all(same(p, xs, ys) for p in polys), m.id
        checked += 1
    assert checked >= 40
    xs = np.arange(0.0, 12.0, 0.5)
    ys = np.arange(0.0, 9.0, 0.5)
    odd = [
        [(1.0, 1.0), (10.0, 1.0), (10.0, 8.0), (1.0, 8.0)],  # vertices and horizontal edges ON sample rows
        [(1.0, 1.0), (10.0, 1.0), (10.0, 8.0), (1.0, 8.0), (1.0, 1.0)],  # a closed ring
        [(0.3, 0.2), (11.2, 3.5), (6.0, 4.0), (10.7, 8.4), (2.2, 7.9), (5.5, 4.0)],  # concave, a vertex on a row
        [(3.0, 3.0), (3.0, 3.0), (7.0, 3.0), (7.0, 6.0)],  # a doubled point
    ]
    rng = np.random.default_rng(7)
    odd += [[tuple(p) for p in rng.uniform(-1, 13, (k, 2)).round(2)] for k in (3, 5, 9, 17, 40)]  # self-crossing too
    assert all(same(p, xs, ys) for p in odd)
