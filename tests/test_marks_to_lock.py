"""Round 5 (lane m10/marks-to-lock): the player's own F9 / F10 marks on maps WITHOUT candidates.

An exit gate is in the outer wall, so "I am at a gate switch" puts the player in a band just inside the
outline; a generator being repaired is inside it. Everything runs on the simulator / synthetic data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    InteractionObserved,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    PoseEstimate,
    PoseStatus,
    Role,
    Tick,
    UserMark,
)
from deadbymapper.localization import batch_align
from deadbymapper.localization import localizer as localizer_mod
from deadbymapper.localization.global_match import outside_distance
from deadbymapper.localization.grid_feed import _Field
from deadbymapper.localization.input_trace import InputTrace
from deadbymapper.localization.localizer import Localizer
from deadbymapper.localization.occupancy import Occupancy
from deadbymapper.localization.outline import GATE_SIGMA_M, OutlineFields
from deadbymapper.localization.track import integrate, sample_trace
from deadbymapper.sim.maps import azarov_like, strip_landmarks
from deadbymapper.sim.simulator import WRONG_MARK_MIN_IN_M, TrialPlan, nearest_on_outline, run_trial_scenario
from deadbymapper.world.map_registry import MapRegistry

DPC = 0.05


def _run(m, events, *, until_s: float | None = None, n: int = 1500, seed: int = 0):
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=n, seed=seed)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    for e in events:
        if until_s is not None and e.ts_ns > until_s * 1e9:
            break
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    return loc, poses


def _preamble(m):
    return [
        MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO),
    ]


def _gate_fields(loc: Localizer) -> int:
    assert loc.feed is not None and loc.outline is not None
    gate = loc.outline.gate_here_grid  # (gate SIGHTINGS are fields too)
    return sum(1 for _, ev in loc.feed.slices[0].events if isinstance(ev, _Field) and ev.fn == gate)


# =========================================================================== simulator knobs
def test_the_simulator_marks_like_the_owner_and_can_press_f10_by_mistake():
    truth = azarov_like(with_objects=True)
    plan = TrialPlan(duration_s=150, marks=True, perceive=False, gate_at_s=40, wrong_gate_mark_at_s=90)
    res = run_trial_scenario(truth, seed=4, plan=plan, emit_preamble=False)
    marks = [e for e in res.events if isinstance(e, UserMark)]
    assert not any(isinstance(e, InteractionObserved) for e in res.events)  # the HUD was not read
    assert sum(1 for e in marks if e.kind == "generator") == len(res.visited_gens)
    gate = [r for r in res.realism_log if r[0] == "gate"]
    wrong = [r for r in res.realism_log if r[0] == "wrong_gate_mark"]
    assert len(gate) == 1 and nearest_on_outline(truth, gate[0][2], gate[0][3])[2] < 3.0
    assert len(wrong) == 1 and nearest_on_outline(truth, wrong[0][2], wrong[0][3])[2] >= WRONG_MARK_MIN_IN_M
    assert sum(1 for e in marks if e.kind == "exit_gate") == 2


def test_the_default_trial_stream_is_unchanged_by_the_new_knobs():
    truth = azarov_like(with_objects=True)
    a = run_trial_scenario(truth, seed=9, plan=TrialPlan(duration_s=90, end_at_gate=True), emit_preamble=False)
    b = run_trial_scenario(
        truth,
        seed=9,
        plan=TrialPlan(duration_s=90, end_at_gate=True, marks=False, perceive=True, gate_at_s=None),
        emit_preamble=False,
    )
    assert [type(e).__name__ for e in a.events] == [type(e).__name__ for e in b.events]
    assert a.truth == b.truth


# =========================================================================== F10 = the outline band
def test_gate_band_is_wider_than_the_stance_alone_and_never_a_veto(arena):
    m = strip_landmarks(arena)
    f = OutlineFields(m, Occupancy.from_map(m))
    assert pytest.approx(math.hypot(1.5, 2.0)) == GATE_SIGMA_M
    d = np.array([0.0, 1.8, 6.0, 40.0])
    ll = f._stand_ll(d)
    assert ll[1] == ll.max()
    assert ll[1] - ll[3] < 3.5  # one gate reading moves the odds by at most ~3.3 nats (mixture)
    assert ll[2] < ll[1] - 0.5  # but it does prefer the band


def test_an_f10_mark_on_an_outline_map_moves_the_posterior_to_the_wall():
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    plan = TrialPlan(duration_s=120, marks=True, perceive=False, gate_at_s=45)
    res = run_trial_scenario(truth, seed=4, plan=plan, emit_preamble=False)
    t_mark = next(e.ts_ns for e in res.events if isinstance(e, UserMark) and e.kind == "exit_gate") / 1e9
    loc, _ = _run(app, _preamble(app) + res.events, until_s=t_mark + 0.5)
    assert loc.diag_marks["gate_applied"] == 1
    g = loc.feed.grid
    x, y, p, _ = g._support(loc.feed.rel)
    d = loc.outline._at(loc.outline.edge_in, x, y)
    assert float(np.sum(p[d < 5.0])) > 0.5  # most of the mass now stands near the wall


def test_the_mark_switch_restores_the_old_behaviour(monkeypatch):
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    plan = TrialPlan(duration_s=90, marks=True, perceive=False, gate_at_s=30)
    res = run_trial_scenario(truth, seed=5, plan=plan, emit_preamble=False)
    monkeypatch.setattr(localizer_mod, "MARK_GATE_ON_OUTLINE", False)
    loc, _ = _run(app, _preamble(app) + res.events)
    assert loc.diag_marks["gate_applied"] == 0 and _gate_fields(loc) == 0


def test_the_switches_are_where_the_bench_left_them():
    """A flip of one of these must show up in review, with its bench row (docs/LOCALIZATION.md round 5)."""
    assert localizer_mod.GEN_INSIDE_FIELD is False  # brings the first fix forward but shows more wrong dots
    assert localizer_mod.MARK_GATE_ON_OUTLINE is True and localizer_mod.MARK_GEN_CLOSURE is True
    assert localizer_mod.MARK_GATE_WEIGHT == 0.5  # the player's word alone: half a perceived gate


def test_a_gate_mark_counts_half_and_the_perceived_gate_tops_it_up():
    """The first real F10 sat 16 m inside the wall under the only placement the picture supports. A mark
    is half a reading; the HUD seeing that gate being opened adds the other half, never more than one."""
    from deadbymapper.core.events import InteractionKind, InteractionObserved

    app = strip_landmarks(azarov_like())
    ev = [*_preamble(app)]
    t = 0.0
    for _ in range(120):
        t += 1 / 60
        ev.append(Tick(ts_ns=int(t * 1e9)))
    ev.append(UserMark(ts_ns=int(t * 1e9), kind="exit_gate"))
    loc, _ = _run(app, ev)
    assert loc.diag_marks["gate_applied"] == 1 and loc._gate_w == [pytest.approx(0.45)]  # 0.9 x 0.5
    seen = InteractionObserved(ts_ns=int((t + 20.0) * 1e9), kind=InteractionKind.EXIT_GATE, active=True, confidence=0.9)
    again = InteractionObserved(
        ts_ns=int((t + 40.0) * 1e9), kind=InteractionKind.EXIT_GATE, active=True, confidence=0.9
    )
    loc, _ = _run(app, [*ev, seen, again])
    assert loc.diag_marks["gate_applied"] == 1 and loc.diag_marks["gate_topped_up"] == 1
    assert loc.diag_marks["gate_same"] == 1 and loc._gate_w == [pytest.approx(0.9)]
    assert _gate_fields(loc) == 2  # the half, then the other half - together one full reading


def test_five_presses_and_a_second_visit_of_one_gate_count_once():
    app = strip_landmarks(azarov_like())
    ev = [*_preamble(app)]
    t = 0.0
    for _ in range(120):  # stand still, ticking (the localizer only acts in a running trial)
        t += 1 / 60
        ev.append(Tick(ts_ns=int(t * 1e9)))
    for dt in (0.0, 0.6, 0.9, 1.1, 1.3):  # the owner's five presses within 1.3 s
        ev.append(UserMark(ts_ns=int((t + dt) * 1e9), kind="exit_gate"))
    ev.append(UserMark(ts_ns=int((t + 30.0) * 1e9), kind="exit_gate"))  # back at the same switch later
    loc, _ = _run(app, ev)
    assert loc.diag_marks["gate_applied"] == 1
    assert loc.diag_marks["gate_same"] == 1  # the presses within 3 s are not even looked at
    assert _gate_fields(loc) == 1


def test_a_perceived_gate_and_its_mark_count_once():
    app = strip_landmarks(azarov_like())
    ev = [*_preamble(app), Tick(ts_ns=int(1e9)), Tick(ts_ns=int(1.02e9))]
    ev.append(InteractionObserved(ts_ns=int(2e9), kind=localizer_mod.InteractionKind.EXIT_GATE, active=True))
    ev.append(UserMark(ts_ns=int(3e9), kind="exit_gate"))
    loc, _ = _run(app, ev)
    assert _gate_fields(loc) == 1


# =========================================================================== F9 = a repair start
def test_f9_marks_feed_the_turn_scale_closures_on_an_outline_map(monkeypatch):
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    plan = TrialPlan(duration_s=240, marks=True, perceive=False, interrupt_prob=1.0, return_prob=1.0)
    res = run_trial_scenario(truth, seed=8, plan=plan, emit_preamble=False)
    assert len(res.visited_gens) > len(set(res.visited_gens))  # it did come back to a generator
    loc, _ = _run(app, _preamble(app) + res.events)
    assert loc.turn.closures >= 1
    monkeypatch.setattr(localizer_mod, "MARK_GEN_CLOSURE", False)
    off, _ = _run(app, _preamble(app) + res.events)
    assert off.turn.closures == 0  # before round 5 an F9 on an outline map did nothing at all


def test_the_generator_inside_field_prefers_inside_and_caps_its_penalty(arena):
    m = strip_landmarks(arena)
    f = OutlineFields(m, Occupancy.from_map(m))
    inside = f.gen_inside_particles(np.array([48.0]), np.array([48.0]))[0]
    at_wall = f.gen_inside_particles(np.array([48.0]), np.array([0.2]))[0]
    assert inside > at_wall
    ll = OutlineFields._inside_ll(np.array([40.0, 0.0, -3.0, -25.0]))  # signed metres inside the outline
    assert ll[0] > ll[1] > ll[2] > ll[3]
    assert ll[0] - ll[3] <= math.log(10.0) + 1e-6  # a mixture: never a veto


def test_generator_inside_evidence_once_per_generator(monkeypatch):
    monkeypatch.setattr(localizer_mod, "GEN_INSIDE_FIELD", True)
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    plan = TrialPlan(duration_s=200, marks=True, perceive=True, interrupt_prob=1.0, return_prob=1.0)
    res = run_trial_scenario(truth, seed=8, plan=plan, emit_preamble=False)
    loc, _ = _run(app, _preamble(app) + res.events)
    assert 0 < loc.diag_marks["gen_applied"] <= len(set(res.visited_gens))


# =========================================================================== batch alignment with fields
def test_batch_alignment_takes_outline_fields_at_route_indices():
    truth = azarov_like(with_objects=True)
    m = strip_landmarks(truth)
    occ = Occupancy.from_map(m)
    plan = TrialPlan(duration_s=120, marks=True, perceive=False, gate_at_s=40)
    res = run_trial_scenario(truth, seed=4, plan=plan, emit_preamble=False)
    ticks = [e.ts_ns for e in res.events if isinstance(e, Tick)]
    samples = sample_trace(InputTrace.from_events(res.events), ticks[0], ticks[-1])
    route = integrate(samples, DPC)
    t_mark = next(e.ts_ns for e in res.events if isinstance(e, UserMark) and e.kind == "exit_gate")
    i = int(np.searchsorted(route.t_s, (t_mark - ticks[0]) / 1e9))
    outline = OutlineFields(m, occ)
    out = outside_distance(occ)
    plain, _ = batch_align.forward_pass(occ, out, route)
    gated, _ = batch_align.forward_pass(occ, out, route, fields=[(i, outline.gate_here_grid)])
    assert not np.allclose(plain.logp, gated.logp)
    # the whole-route smoothing still keeps the truth plausible with the gate in
    _modes, _fixes, g, start_logp = batch_align.smooth(occ, out, route, [], fields=[(i, outline.gate_here_grid)])
    _t, tx, ty, th = res.truth[0]
    h = int(np.argmin((g.x0 - tx) ** 2 + (g.y0 - ty) ** 2))
    j = int(np.argmin(np.abs((g.psi - th + 180.0) % 360.0 - 180.0)))
    assert float(start_logp[h, j]) > -6.0

    # a term AT the first sample reaches the smoothed start posterior (it once fell between the passes)
    def veto_west(grid, _rel, _heading):
        return np.where(grid.x0 < 48.0, -30.0, 0.0)[:, None] + np.zeros((1, grid.psi.size))

    *_, g0, lp0 = batch_align.smooth(occ, out, route, [], fields=[(0, veto_west)])
    west = g0.x0 < 48.0
    assert float(lp0[west].max()) < float(lp0[~west].max()) - 20.0


@pytest.mark.slow
def test_a_false_f10_never_produces_a_wrong_locked():
    """The worst bug hides in new evidence paths: a mark pressed mid-map must not lock the dot elsewhere."""
    truth = azarov_like(with_structures=True, with_objects=True)
    app = strip_landmarks(truth)
    for seed in (3000, 3003, 3006):
        plan = TrialPlan(duration_s=240, marks=True, gate_at_s=150, wrong_gate_mark_at_s=60, carry_at_s=110)
        res = run_trial_scenario(truth, seed=seed, plan=plan, emit_preamble=False)
        _loc, poses = _run(app, _preamble(app) + res.events, n=2000, seed=seed)
        tr = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
        for p in poses:
            key = round(p.ts_ns / 1e9 * 60)
            if p.status == PoseStatus.LOCKED and key in tr:
                assert math.hypot(p.x - tr[key][0], p.y - tr[key][1]) <= 5.0
