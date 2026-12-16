"""Round 7 (lane m12/motion): the exit tail - an escape walks THROUGH the outer wall (docs/LOCALIZATION.md
"Round 7"). Leaving is allowed only after the gates had power / a gate was opened / the player was at a gate,
never after a death, only past the OUTER wall and at most EXIT_TAIL_M (an ASSUMPTION) beyond it."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.core.events import (
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    Tick,
    TrialCue,
    TrialCueObserved,
)
from deadbymapper.localization import exit_tail
from deadbymapper.localization.exit_tail import (
    EXIT_TAIL_M,
    ExitOccupancy,
    ExitWatch,
    exit_from_t,
    exit_from_ticks,
    exit_index,
    exit_open_t,
    exit_outside_field,
    exterior_mask,
    trailing_exit,
)
from deadbymapper.localization.global_match import StartPoseGrid
from deadbymapper.localization.occupancy import Occupancy
from deadbymapper.sim.maps import azarov_like, strip_landmarks

DPC = 0.05


def test_the_switch_is_on_and_the_tail_is_an_assumption_of_25_m():
    assert exit_tail.EXIT_TAIL_ON is True
    assert EXIT_TAIL_M == 25.0  # = ui/playback.py EXIT_TAIL_M (not measured; the owner's description)


# ------------------------------------------------------------------ when
def test_exit_moment_is_the_first_one_and_never_after_a_death():
    assert exit_from_t([300.0, 250.0], died=False) == 250.0
    assert exit_from_t([], died=False) is None
    assert exit_from_t([250.0], died=True) is None
    ticks = [
        {"t": 120.0, "kind": "generator"},
        {"t": 400.0, "kind": "gates_powered"},
        {"t": 380.0, "kind": "mark_exit_gate"},
    ]
    assert exit_from_ticks(ticks, []) == 400.0  # offline an F10 counts only in a trial without power
    assert exit_from_ticks(ticks[:1] + ticks[2:], []) == 380.0
    assert exit_from_ticks(ticks[:1] + ticks[2:], [], counter=[(300.0, 2)]) is None  # generators left at the F10
    assert exit_from_ticks(ticks, [(500.0, "dead")]) is None
    assert exit_from_ticks([{"t": 10.0, "kind": "generator"}], []) is None


def test_exit_index_is_after_the_moment_and_within_the_last_tail_metres():
    t = np.arange(0.0, 100.0, 1.0)
    length = np.arange(0.0, 400.0, 4.0)  # 4 m/s
    assert exit_index(t, length, None) == len(t)
    # the moment is early: only the last 25 m count
    i = exit_index(t, length, 10.0)
    assert length[-1] - length[i] <= EXIT_TAIL_M and length[-1] - length[i - 1] > EXIT_TAIL_M
    # the moment is late: from the moment on
    assert exit_index(t, length, 97.0) == 97


def test_trailing_exit_is_the_routes_page_rule():
    out = np.array([False] * 8 + [True] * 3)
    d = np.array([0.0] * 8 + [3.0, 9.0, 14.0])
    assert trailing_exit(out, d, leave_from=5) == 8
    assert trailing_exit(out, d, leave_from=9) == -1  # left before the moment
    assert trailing_exit(out, np.array([0.0] * 8 + [3.0, 9.0, 40.0]), leave_from=5) == -1  # too far out
    assert trailing_exit(np.array([False, True, False]), np.zeros(3), leave_from=0) == -1  # back inside: not a tail


def test_exit_watch_keeps_the_earliest_moment_and_a_death_closes_it():
    w = ExitWatch()
    assert not w.allowed(1e9)
    w.note(300.0, "gate_opened")
    w.note(250.0, "gates_powered")
    assert w.allowed_t == 250.0 and w.why == "gates_powered"
    assert not w.allowed(249.0) and w.allowed(251.0)
    w.note_died()
    assert not w.allowed(400.0)
    w.reset()
    assert w.allowed_t is None and not w.died


# ------------------------------------------------------------------ where
@pytest.fixture(scope="module")
def occ_structures() -> Occupancy:
    occ = Occupancy.from_map(strip_landmarks(azarov_like(with_structures=True)))
    assert occ is not None
    return occ


def test_exterior_is_outside_the_outer_wall_not_a_building(occ_structures):
    occ = occ_structures
    pad = 4
    ext = exterior_mask(occ, pad)
    assert ext[0, 0]  # the padded corner
    # the main building (30..54 x 40..58) is blocked but NOT exterior
    iy, ix = int(49.0 / occ.res) + pad, int(42.0 / occ.res) + pad
    assert not occ.is_walkable_pt(42.0, 49.0)
    assert not ext[iy, ix]


def test_exit_occupancy_lets_the_escape_through_the_outer_wall_only(occ_structures):
    occ = occ_structures
    eo = ExitOccupancy(occ)
    # azarov_like: the top edge is y = 0 for x in 16..80; 10 m above it is outside the map
    assert not occ.is_walkable_pt(48.0, -10.0)
    assert bool(eo.is_walkable(np.array([48.0]), np.array([-10.0]))[0])
    assert not bool(eo.is_walkable(np.array([48.0]), np.array([-30.0]))[0])  # beyond EXIT_TAIL_M
    assert not bool(eo.is_walkable(np.array([42.0]), np.array([49.0]))[0])  # into the building: still a wall
    assert eo.outside_by(48.0, -10.0) == pytest.approx(10.0, abs=1.0)
    assert eo.outside_by(48.0, 20.0) is None  # inside
    assert eo.outside_by(42.0, 49.0) is None  # inside a structure
    assert eo.outside_by(48.0, -500.0) == math.inf


def test_exit_field_softens_only_the_exterior(occ_structures):
    occ = occ_structures
    g = StartPoseGrid(occ)
    f = exit_outside_field(occ, g._pad, g._out_flat)
    base = g._out_flat
    assert np.all(f <= base + 1e-6)
    ext = exterior_mask(occ, g._pad).ravel()
    assert np.allclose(f[~ext], base[~ext])  # buildings cost exactly what they did
    far = ext & (base > EXIT_TAIL_M + 5.0)
    assert np.allclose(f[far], base[far] - EXIT_TAIL_M, atol=1e-4)
    near = ext & (base < EXIT_TAIL_M - 1.0)
    assert np.all(f[near] == 0.0)
    # the grid uses it only for points marked exit_ok
    d_plain = g.outside_of((0.0, -40.0))
    d_exit = g.field_at((0.0, -40.0), f)
    assert float(d_exit.sum()) < float(d_plain.sum())


# ------------------------------------------------------------------ the grid feed keeps the moment
def test_grid_feed_keeps_the_exit_spans_across_a_rebuild(occ_structures):
    from deadbymapper.localization.grid_feed import GridFeeder

    f = GridFeeder(occ_structures, None, 1.0, 0.03)
    for _ in range(40):
        f.step(0.0, 0.0, 1.0)
    f.exit_open()
    assert f.exit_spans == [[40, None]] and f.exit_is_open
    for _ in range(10):
        f.step(0.0, 0.0, 1.0)
    f.exit_close()  # a death
    assert f.exit_spans == [[40, 50]] and not f.exit_is_open
    f.rebuild(1.05, 0.03)
    assert f.exit_spans == [[40, 50]]
    f.exit_open()  # a misread death: reopened
    assert f.exit_spans == [[40, 50], [50, None]]


# ------------------------------------------------------------------ offline: the trial knows its exit moment
def test_trial_data_exit_moment_from_gate_stops_and_cues_never_after_a_death(monkeypatch):
    from deadbymapper.localization.layout_learning import TrialData

    stops = [{"t0_s": 100.0, "t1_s": 180.0, "what": "generator"}, {"t0_s": 400.0, "t1_s": 420.0, "what": "exit_gate"}]
    td = TrialData("k", None, stops, DPC, 0.03, [], cues=[(380.0, "gates_powered")])  # type: ignore[arg-type]
    assert td.exit_t == 380.0
    td.statuses = [(300.0, "hooked"), (500.0, "dead")]
    assert td.exit_t is None
    td.statuses = []
    monkeypatch.setattr(exit_tail, "EXIT_TAIL_ON", False)
    assert td.exit_t is None


# ------------------------------------------------------------------ live
def _localizer(m, *, n: int = 1500, seed: int = 0):
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.localization.localizer import Localizer
    from deadbymapper.world.map_registry import MapRegistry

    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=n, seed=seed)
    loc.attach(bus)
    return clock, bus, loc


def _start(m, clock, bus, loc):
    from deadbymapper.core.events import MapIdentified, MapSource

    bus.publish(MapIdentified(ts_ns=0, map_id=m.id, source=MapSource.MANUAL, confidence=1.0))
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.IN_MATCH))
    for i in range(1, 30):
        clock.set_ns(i * 50_000_000)
        bus.publish(Tick(ts_ns=clock.now_ns()))


def test_live_holds_a_pose_past_the_outer_wall_at_the_wall_only_after_power_and_never_after_a_death():
    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    assert loc._exit_spot(48.0, -10.0) is None  # gates have no power yet: no tail
    bus.publish(TrialCueObserved(ts_ns=clock.now_ns(), cue=TrialCue.EXIT_GATES_POWERED, source="test"))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    spot = loc._exit_spot(48.0, -10.0)
    assert spot is not None
    assert loc.occ is not None and loc.occ.is_walkable_pt(*spot)  # the dot is AT the wall, inside
    assert abs(spot[0] - 48.0) < 2.0 and spot[1] < 3.0  # where the route left, not somewhere else inside
    assert loc._exit_spot(48.0, -40.0) is None  # beyond the tail: refused as before
    assert loc._on_map_ok(48.0, -10.0)
    bus.publish(PlayerStatusObserved(ts_ns=clock.now_ns(), status=PlayerStatus.DEAD))
    assert loc._exit_spot(48.0, -10.0) is None
    assert not loc._on_map_ok(48.0, -10.0)
    assert bus.error_count == 0


def test_live_tail_opens_on_the_gen_counter_at_zero_and_resets_with_a_new_trial():
    from deadbymapper.core.events import GenCounterObserved

    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    bus.publish(GenCounterObserved(ts_ns=clock.now_ns(), remaining=1))
    assert loc.exit.allowed_t is None
    bus.publish(GenCounterObserved(ts_ns=clock.now_ns(), remaining=0))
    assert loc.exit.allowed_t is not None
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert loc._exit_open
    assert loc.pf is None or loc.pf.exit_occ is not None
    bus.publish(MatchStateChanged(ts_ns=clock.now_ns(), state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=clock.now_ns() + 1, state=MatchState.IN_MATCH))
    assert not loc._exit_open and loc.exit.allowed_t is None
    assert bus.error_count == 0


def test_switch_off_means_no_tail(monkeypatch):
    m = strip_landmarks(azarov_like())
    monkeypatch.setattr(exit_tail, "EXIT_TAIL_ON", False)
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    bus.publish(TrialCueObserved(ts_ns=clock.now_ns(), cue=TrialCue.EXIT_GATE_OPENED, source="test"))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert not loc._exit_open
    assert loc._exit_spot(48.0, -10.0) is None


# ------------------------------------------------------------------ simulator
def test_sim_escape_walks_out_through_the_wall_and_the_default_stream_is_unchanged():
    from deadbymapper.sim.simulator import TrialPlan, run_trial_scenario

    truth = azarov_like(with_objects=True)
    base = run_trial_scenario(truth, seed=7, plan=TrialPlan(duration_s=90, end_at_gate=True), deg_per_count_true=DPC)
    again = run_trial_scenario(truth, seed=7, plan=TrialPlan(duration_s=90, end_at_gate=True), deg_per_count_true=DPC)
    assert len(base.events) == len(again.events)
    assert not any(isinstance(e, TrialCueObserved) for e in base.events)
    plan = TrialPlan(duration_s=90, end_at_gate=True, power_cue=True, escape_m=12.0)
    res = run_trial_scenario(truth, seed=7, plan=plan, deg_per_count_true=DPC)
    cues = [e for e in res.events if isinstance(e, TrialCueObserved)]
    assert [c.cue for c in cues] == [TrialCue.EXIT_GATES_POWERED]
    assert any(isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.ESCAPED for e in res.events)
    occ = Occupancy.from_map(truth)
    assert occ is not None
    _t, x, y, _h = res.truth[-1]
    assert not occ.is_walkable_pt(x, y)  # ended past the wall ...
    assert ExitOccupancy(occ).outside_by(x, y) == pytest.approx(12.0, abs=3.0)  # ... by about escape_m
    # the stream up to the escape is the same as without it (no random draws added)
    n = len(base.truth)
    assert np.allclose(np.array(res.truth[: n // 2]), np.array(base.truth[: n // 2]))


def test_trial_tracks_stores_the_exit_moments_of_a_trial():
    from deadbymapper.core.events import UserMark
    from deadbymapper.learning.learners import trial_tracks as tt

    assert tt.TrialTracksLearner.version >= 5
    s0 = 10_000_000_000
    timeline = [
        {"kind": "gen_counter", "t_ns": s0 + 100_000_000_000, "remaining": 1},
        {"kind": "gen_counter", "t_ns": s0 + 200_000_000_000, "remaining": 0},
        {"kind": "cue", "t_ns": s0 + 230_000_000_000, "cue": "exit_gate_opened"},
        {"kind": "cue", "t_ns": s0 + 900_000_000_000, "cue": "exit_gates_powered"},  # another trial
    ]
    events = [UserMark(ts_ns=s0 + 220_000_000_000, kind="exit_gate"), UserMark(ts_ns=s0 + 5, kind="generator")]
    cues = tt.exit_cues(timeline, events, s0, s0 + 300_000_000_000)
    assert cues == [
        {"t_s": 100.0, "kind": "gen_counter", "remaining": 1},
        {"t_s": 200.0, "kind": "gen_counter", "remaining": 0},
        {"t_s": 220.0, "kind": "mark_exit_gate"},
        {"t_s": 230.0, "kind": "gate_opened"},
    ]
    from deadbymapper.localization.layout_learning import TrialData

    stops = [{"t0_s": 60.0, "t1_s": 70.0, "what": "exit_gate"}]  # at a switch with generators left
    td = TrialData("k", None, stops, DPC, 0.03, [], counter=[(10.0, 4)])  # type: ignore[arg-type]
    assert td.exit_t is None
    td.counter.append((300.0, 0))
    assert td.exit_t == 300.0


def test_sim_steps_out_of_the_gate_and_walks_back_in():
    from deadbymapper.sim.simulator import TrialPlan, run_trial_scenario

    truth = azarov_like(with_objects=True)
    plan = TrialPlan(duration_s=90, end_at_gate=True, power_cue=True, escape_m=10.0, escape_back=True)
    res = run_trial_scenario(truth, seed=7, plan=plan, deg_per_count_true=DPC)
    assert not any(isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.ESCAPED for e in res.events)
    kinds = [k[0] for k in res.realism_log]
    assert "stepped_out" in kinds and "back_in" in kinds
    occ = Occupancy.from_map(truth)
    assert occ is not None
    _t, x, y, _h = res.truth[-1]
    assert occ.nearest_walkable(x, y, 2.0) is not None  # back inside (at the gate)


# ------------------------------------------------------------------ an F10 is not power (lead's review of c9e4ddd)
def test_an_f10_before_power_does_not_open_the_wall():
    f10 = [(60.0, "mark_exit_gate")]
    power = [(400.0, "gates_powered")]
    # the counter read 3 when the F10 came: nothing opens until the power
    assert exit_open_t(f10, [(50.0, 3)], complete=False) is None
    assert exit_open_t(f10 + power, [(50.0, 3)], complete=False) == 400.0
    assert exit_open_t(f10 + power, [(50.0, 3)], complete=True) == 400.0
    assert exit_open_t(f10, [(50.0, 3), (400.0, 0)], complete=True) == 400.0  # the counter at 0 is power
    # no counter read at all: the F10 opens (live); offline only when the trial has no power at all
    assert exit_open_t(f10, [], complete=False) == 60.0
    assert exit_open_t(f10, [], complete=True) == 60.0
    assert exit_open_t(f10 + power, [], complete=True) == 400.0
    # the counter's last reading before the F10 was 0: nothing contradicts it
    assert exit_open_t([(500.0, "stop_exit_gate")], [(450.0, 0)], complete=False) == 450.0
    assert exit_open_t(f10 + power, [(50.0, 3)], died=True) is None


def test_exit_watch_waits_for_power_when_the_counter_contradicts_an_f10():
    w = ExitWatch()
    w.note_counter(50.0, 3)
    w.note(60.0, "mark_exit_gate")
    assert w.allowed_t is None
    w.note_counter(400.0, 0)
    assert w.allowed_t == 400.0 and w.allowed(401.0)


def test_live_f10_with_generators_left_keeps_the_wall_until_the_power():
    from deadbymapper.core.events import GenCounterObserved, UserMark

    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    bus.publish(GenCounterObserved(ts_ns=clock.now_ns(), remaining=3))
    bus.publish(UserMark(ts_ns=clock.now_ns(), kind="exit_gate"))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert not loc._exit_open and loc._exit_spot(48.0, -10.0) is None
    bus.publish(GenCounterObserved(ts_ns=clock.now_ns(), remaining=0))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert loc._exit_open
    assert bus.error_count == 0


def test_a_misread_death_closes_the_tail_and_a_living_status_reopens_it():
    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    bus.publish(TrialCueObserved(ts_ns=clock.now_ns(), cue=TrialCue.EXIT_GATES_POWERED, source="test"))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert loc._exit_open and loc.feed is not None and loc.feed.exit_is_open
    bus.publish(PlayerStatusObserved(ts_ns=clock.now_ns(), status=PlayerStatus.DEAD))
    assert not loc._exit_open and not loc.feed.exit_is_open  # the feed's span is closed too
    assert loc.pf is None or loc.pf.exit_occ is None
    assert loc._exit_spot(48.0, -10.0) is None
    bus.publish(PlayerStatusObserved(ts_ns=clock.now_ns(), status=PlayerStatus.INJURED))  # alive after all
    assert loc._exit_open and loc.feed.exit_is_open
    assert len(loc.feed.exit_spans) == 2
    assert loc._exit_spot(48.0, -10.0) is not None
    assert bus.error_count == 0


def test_sound_never_opens_the_wall():
    """Review 11: a cue from sound (source "audio") does not open the exit tail; the HUD / screen / sim do."""
    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    for cue in (TrialCue.EXIT_GATES_POWERED, TrialCue.EXIT_GATE_OPENED):
        bus.publish(TrialCueObserved(ts_ns=clock.now_ns(), cue=cue, source="audio"))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert not loc._exit_open and loc._exit_spot(48.0, -10.0) is None
    bus.publish(TrialCueObserved(ts_ns=clock.now_ns(), cue=TrialCue.EXIT_GATE_OPENED, source="screen"))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert loc._exit_open
    assert bus.error_count == 0


def test_a_counter_zero_contradicted_later_is_taken_back_offline():
    """Review 11: the count never goes up - a 0 followed by a reading > 0 was a misread, not power."""
    assert exit_tail.counter_readings([(40.0, 0), (41.0, 4), (90.0, 0)]) == [(40.0, 4), (41.0, 4), (90.0, 0)]
    assert exit_open_t([], [(40.0, 0), (41.0, 4)]) is None
    assert exit_open_t([], [(40.0, 0), (41.0, 4), (300.0, 0)]) == 300.0
    # something else showed power: the misread 0 does not take that back
    assert exit_open_t([(200.0, "gates_powered")], [(40.0, 0), (41.0, 4)]) == 200.0
    # a misread 0 before an F10 is no longer "the counter last read 0": the F10 waits like any other
    assert exit_open_t([(60.0, "mark_exit_gate")], [(40.0, 0), (41.0, 4)], complete=False) is None
    assert exit_from_ticks([], [], [(40.0, 0), (41.0, 4)]) is None


def test_exit_watch_takes_a_misread_zero_back_live():
    w = ExitWatch()
    w.note_counter(40.0, 0)
    assert w.allowed(40.5)
    w.note_counter(41.0, 4)
    assert not w.allowed(100.0)  # the 0 at 40 s was a misread
    w.note_counter(300.0, 0)
    assert w.allowed(300.0) and not w.allowed(299.0)


def test_live_tail_closes_again_when_the_counter_contradicts_its_zero():
    from deadbymapper.core.events import GenCounterObserved

    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    _start(m, clock, bus, loc)
    bus.publish(GenCounterObserved(ts_ns=clock.now_ns(), remaining=0))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert loc._exit_open
    bus.publish(GenCounterObserved(ts_ns=clock.now_ns(), remaining=4))
    clock.set_ns(clock.now_ns() + 50_000_000)
    bus.publish(Tick(ts_ns=clock.now_ns()))
    assert not loc._exit_open and loc.feed is not None and not loc.feed.exit_is_open
    assert loc._exit_spot(48.0, -10.0) is None
    assert bus.error_count == 0
