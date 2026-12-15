"""Round 6 (lane m11/placement): heading breaks in the batch alignment, the heading-consistency veto before
LOCKED, false F9 marks, automatic placement of a finished trial (built, OFF). docs/LOCALIZATION.md "Round 6"."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.core.events import PlayerStatusObserved, Tick
from deadbymapper.localization import batch_align
from deadbymapper.localization.global_match import outside_distance
from deadbymapper.localization.input_trace import InputTrace
from deadbymapper.localization.occupancy import Occupancy
from deadbymapper.localization.track import HeadingBreak, heading_breaks, integrate, sample_trace
from deadbymapper.sim.maps import azarov_like, strip_landmarks
from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario

DPC = 0.05


# =========================================================================== heading breaks (track)
def test_heading_breaks_from_foreign_intervals():
    t = np.arange(0.0, 100.0, 0.05)
    length = t * 2.0  # 2 m/s
    assert heading_breaks(t, length, None) == []
    got = heading_breaks(t, length, [(-1.0, 10.0), (30.0, 40.0), (38.0, 45.0), (90.0, 200.0)])
    # the one covering the start is dropped (the start heading is free anyway); overlapping ones merge;
    # i1 is the first sample after the interval (like Carry.i1)
    assert [(round(float(t[b.i0]), 2), round(float(t[b.i1]), 2)) for b in got] == [(30.0, 45.05), (90.0, 99.95)]
    assert got[0].radius_m == pytest.approx(30.0, abs=0.2)  # route length walked inside the break


def test_integrate_without_foreign_intervals_is_unchanged():
    rng = np.random.default_rng(1)
    from deadbymapper.localization.track import K_CONTROL, K_FWD, TrackSamples

    n = 400
    tr = TrackSamples(np.arange(n) * 50, np.cumsum(rng.integers(-20, 20, n)), np.full(n, K_FWD | K_CONTROL))
    a = integrate(tr, DPC)
    b = integrate(tr, DPC, foreign=[])
    assert a.breaks == [] and b.breaks == []
    assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)
    c = integrate(tr, DPC, foreign=[(5.0, 8.0)])
    assert np.array_equal(a.x, c.x)  # breaks never move the route itself - only how it is aligned
    assert len(c.breaks) == 1 and isinstance(c.breaks[0], HeadingBreak)


# =========================================================================== heading breaks (batch alignment)
def _carry_trial(turn_deg: float, seed: int = 3000):
    truth = azarov_like(with_structures=True, with_objects=True)
    plan = TrialPlan(duration_s=200.0, carry_at_s=80.0, carry_s=(8.0, 9.0), hooked_s=6.0)
    res = run_trial_scenario(
        truth, seed=seed, plan=plan, emit_preamble=False, realism=Realism(carry_turn=True, carry_turn_deg=turn_deg)
    )
    ticks = [e.ts_ns for e in res.events if isinstance(e, Tick)]
    st = ticks[0]
    samples = sample_trace(InputTrace.from_events(res.events), st, ticks[-1])
    statuses = [((e.ts_ns - st) / 1e9, e.status.value) for e in res.events if isinstance(e, PlayerStatusObserved)]
    carry = next(r for r in res.realism_log if r[0] == "carry")
    hooked_end = next(t for t, s in statuses if s == "injured" and t > carry[2])
    foreign = [(carry[1] - st / 1e9 - 2.0, hooked_end + 2.0)]
    return truth, res, samples, statuses, foreign, st / 1e9


def _truth_logp_after(sm, g, route, res, t0_s: float, after_s: float, dpc_true: float) -> float:
    """Smoothed log posterior (0 = best) at the TRUE pose of the first anchor later than ``after_s``."""
    anchors = sorted(sm)
    a = next(a for a in anchors if route.t_s[a] > after_s + 1.0)
    t = route.t_s[a]
    row = min(res.truth, key=lambda r: abs(r[0] - (t + t0_s)))
    _, tx, ty, th = row
    # map heading = psi + route heading; the route integrated the counts at dpc_true -> psi = th - counted yaw
    # (read back from the route: the direction of motion around the anchor at k = 1 equals the camera + intent)
    h = int(np.argmin((g.x0 - tx) ** 2 + (g.y0 - ty) ** 2))
    lp = sm[a][h]
    return float(np.max(lp))  # best psi at the true position (position is what a stop's spot depends on)


def test_a_turned_carry_needs_the_heading_break_to_keep_the_truth():
    """The killer's walk turns the camera by 150 deg with zero counts. Without a break the route after the carry
    is rigidly rotated against the truth and the smoothing pushes the truth away; with the break (a free
    rotation across the foreign-camera interval) the true position after the carry stays plausible."""
    truth, res, samples, statuses, foreign, t0 = _carry_trial(150.0)
    m = strip_landmarks(truth)
    occ = Occupancy.from_map(m)
    out = outside_distance(occ)
    carry = next(r for r in res.realism_log if r[0] == "carry")
    plain = integrate(samples, res.dpc_true or DPC, statuses=statuses)
    broke = integrate(samples, res.dpc_true or DPC, statuses=statuses, foreign=foreign)
    assert len(broke.breaks) == 1 and plain.breaks == []
    sm0, g0, _ = batch_align.smoothed_anchors(occ, out, plain)
    sm1, g1, _ = batch_align.smoothed_anchors(occ, out, broke)
    after = carry[2] - t0 + 10.0
    lp_plain = _truth_logp_after(sm0, g0, plain, res, t0, after, DPC)
    lp_break = _truth_logp_after(sm1, g1, broke, res, t0, after, DPC)
    assert lp_break > -4.0, lp_break
    assert lp_break > lp_plain + 1.0, (lp_plain, lp_break)


def test_the_break_transition_forgets_the_heading_but_not_the_position():
    m = strip_landmarks(azarov_like())
    g = batch_align._grid(Occupancy.from_map(m), None)
    g.logp[:] = -40.0
    g.logp[50, 3] = 0.0
    batch_align._break(g, 0.0)
    p = g.posterior()
    assert p[50].sum() == pytest.approx(1.0, abs=1e-6)  # all mass stays at the cell
    assert np.allclose(p[50], 1.0 / g.psi.size, atol=1e-6)  # ... with any heading
    assert batch_align.BREAK_PSI_KEEP == 0.0  # a free rotation (round 6; the owner's carry + hook)


def test_smooth_follows_its_branch_across_a_break():
    truth, res, samples, statuses, foreign, t0 = _carry_trial(150.0, seed=3001)
    occ = Occupancy.from_map(strip_landmarks(truth))
    route = integrate(samples, res.dpc_true or DPC, statuses=statuses, foreign=foreign)
    b = route.breaks[0]
    stops = [(b.i0 // 2, "generator"), (min(b.i1 + 200, len(route.t_s) - 1), "generator")]
    modes, fixes, _g, _lp = batch_align.smooth(occ, outside_distance(occ), route, stops)
    assert modes and len(fixes) == 2  # the stop after the break got a position (no 30-deg branch limit there)
    assert all(math.isfinite(f.x) and math.isfinite(f.y) for f in fixes)


# =========================================================================== LOCKED tenure (heading-consistency veto)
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


def test_tenure_counts_metres_of_one_steady_placement():
    from deadbymapper.localization import localizer as loc_mod

    _c, _b, loc = _localizer(strip_landmarks(azarov_like()))
    loc.rel_x = loc.rel_y = loc.rel_len = 0.0
    psi = 90.0  # the breadcrumb's +y (down) is the map's -x ... any fixed rotation
    r = math.radians(psi)
    x0, y0 = 50.0, 40.0
    held = []
    for i in range(60):  # walk 1 m per step along the breadcrumb's x axis
        loc.rel_x, loc.rel_len = float(i), float(i)
        held.append(loc._hold(x0 + math.cos(r) * i, y0 + math.sin(r) * i, psi, 0.8))
    assert held[-1] == pytest.approx(59.0)
    # the same place but another rotation: a different placement, the count starts again
    loc.rel_x, loc.rel_len = 60.0, 60.0
    assert loc._hold(x0 + math.cos(r) * 60, y0 + math.sin(r) * 60, psi + 40.0, 0.8) == 0.0
    # a placement that is not held (mass below CONVERGING) has no tenure
    assert loc._hold(0.0, 0.0, 0.0, loc_mod.LOCK_TENURE_MASS - 0.01) == 0.0 and loc._tenure is None
    # a jump of the reported place (another cluster) restarts it too
    loc._hold(10.0, 10.0, 0.0, 0.8)
    loc.rel_x, loc.rel_len = 61.0, 61.0
    assert loc._hold(30.0, 10.0, 0.0, 0.8) == 0.0
    assert loc.diag_lock["tenure_restarts"] >= 2


def test_a_held_placement_that_survives_new_evidence_is_confirmed_early():
    """The authored trials end at their 4th generator: the fix after the hold began confirms it - but evidence
    right at the start of the hold is what made the placement heavy (seed 3002's F10) and confirms nothing."""
    from deadbymapper.localization import localizer as loc_mod

    _c, _b, loc = _localizer(strip_landmarks(azarov_like()))
    loc.rel_x = loc.rel_y = loc.rel_len = 0.0
    loc._hold(50.0, 40.0, 0.0, 0.8)
    loc._evidence_len = 5.0  # (a fix 5 m into the hold)
    loc.rel_x = loc.rel_len = 5.0
    assert loc._hold(55.0, 40.0, 0.0, 0.8) == pytest.approx(5.0)
    loc._evidence_len = loc_mod.LOCK_CONFIRM_MIN_M + 1.0
    loc.rel_x = loc.rel_len = loc_mod.LOCK_CONFIRM_MIN_M + 1.0
    assert loc._hold(50.0 + loc.rel_x, 40.0, 0.0, 0.8) == loc_mod.LOCK_TENURE_M


def test_a_fix_confirms_the_hypothesis_it_tested_but_not_the_one_it_created():
    """LOCK_PRIOR: right after a fix against known spots, the placement the filter reports counts as confirmed
    when it was already one of the clusters before the fix (carried along the breadcrumb by its psi) AND the fix
    alone left it at the LOCKED mass. A placement that was not there before (re-seeded by the matcher) is a
    postdiction; one the fix left lighter (seed 1010's twin: 0.73, LOCKED 8 s later with no new evidence) has
    not passed either. Both must still hold LOCK_TENURE_M."""
    from deadbymapper.localization import localizer as loc_mod

    heavy = loc_mod.LOCK_PRIOR_MIN_MASS + 0.05
    _c, _b, loc = _localizer(strip_landmarks(azarov_like()))
    loc.rel_x = loc.rel_y = loc.rel_len = 0.0
    # before the fix: two light hypotheses, one at (50, 40) psi 0 and its twin at (20, 70) psi 180
    loc._tested = (0.0, 0.0, [(50.0, 40.0, 0.0), (20.0, 70.0, 180.0)])
    loc.rel_x = loc.rel_len = 2.0  # walked 2 m along the breadcrumb's x since
    assert loc._hold(52.0, 40.0, 0.0, heavy) == loc_mod.LOCK_TENURE_M
    assert loc.diag_lock["tested_confirms"] == 1 and loc._tested is None
    loc.rel_x = loc.rel_len = 3.0  # the same placement stays confirmed while it is held
    assert loc._hold(53.0, 40.0, 0.0, 0.5) == loc_mod.LOCK_TENURE_M
    # a different placement after the next fix, not among the clusters before it: no confirmation
    loc._tested = (3.0, 0.0, [(53.0, 40.0, 0.0)])
    assert loc._hold(80.0, 10.0, 90.0, heavy) == 0.0
    loc.rel_x = loc.rel_len = 8.0
    assert loc._hold(80.0, 15.0, 90.0, heavy) == pytest.approx(5.0)  # the tested set is used once only
    # a placement that existed before the fix but that the fix left below the LOCKED mass: not confirmed, and
    # the mass rising afterwards without new evidence does not confirm it either
    loc._tested = (8.0, 0.0, [(80.0, 15.0, 90.0)])
    loc.rel_x = loc.rel_len = 9.0
    assert loc._hold(80.0, 16.0, 90.0, 0.73) == pytest.approx(6.0)
    loc.rel_x = loc.rel_len = 10.0
    assert loc._hold(80.0, 17.0, 90.0, heavy) == pytest.approx(7.0)


def test_the_tenure_switch_is_where_the_bench_left_it():
    """A change must come with its bench rows (docs/LOCALIZATION.md "Round 6")."""
    from deadbymapper.localization import localizer as loc_mod

    assert loc_mod.LOCK_TENURE_M == 40.0 and loc_mod.LOCK_TENURE_MASS == 0.4
    assert loc_mod.LOCK_CONFIRM_MIN_M == 10.0
    assert loc_mod.LOCK_TENURE_SAME_M == 5.0 and loc_mod.LOCK_TENURE_SAME_DEG == 20.0
    assert loc_mod.LOCK_PRIOR_MASS == 0.05 and loc_mod.LOCK_PRIOR_HYPS == 6
    assert loc_mod.LOCK_PRIOR_MIN_MASS == 0.75


def _false_locked(m_app, res, *, n: int = 5000, seed: int, dpc_believed: float) -> list[float]:
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.core.events import PoseEstimate, PoseStatus
    from deadbymapper.localization.localizer import Localizer
    from deadbymapper.world.map_registry import MapRegistry

    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m_app.id: m_app}), deg_per_count=dpc_believed, n_particles=n, seed=seed)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    # "never LOCKED" proves nothing if the localizer raised: the bus swallows handler errors (a shadowed method
    # once failed every tick on the outline path and this test still passed)
    assert bus.error_count == 0
    assert any(p.status in (PoseStatus.SEARCHING, PoseStatus.CONVERGING) for p in poses)
    tr = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
    out = []
    for p in poses:
        key = round(p.ts_ns / 1e9 * 60)
        if p.status == PoseStatus.LOCKED and key in tr and math.hypot(p.x - tr[key][0], p.y - tr[key][1]) > 5.0:
            out.append(p.ts_ns / 1e9)
    return out


def test_the_authored_arena_twin_after_a_heading_jump_no_longer_locks():
    """bench_localization --realism seed 1010: a 24-deg heading jump with a speed burst killed the true
    hypotheses; the third generator fix put 0.73 on a twin rotated by 157 deg, and LOCKED followed 8 s later
    41 m wrong (round 4's 1.02 % false-LOCKED). It has to hold 40 m first - and it does not."""
    from deadbymapper.sim.simulator import run_gen_scenario
    from deadbymapper.world.map_registry import MapRegistry

    m = MapRegistry.load().get("test_realm.test_arena")
    res = run_gen_scenario(m, n_visits=4, seed=1010, deg_per_count_true=DPC, realism=Realism.from_names([]))
    assert _false_locked(m, res, seed=1010, dpc_believed=DPC * 1.015) == []


@pytest.mark.slow
def test_the_square_outline_twin_no_longer_locks():
    """bench_global --scenario trial --realism --marks --no-perceive --gate-at 100 --carry-at 160 --gate, seed
    3002: LOCKED at 148.6 s, 72 m wrong, heading 88 deg off, 20 m after the grid handed over at 0.71."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import bench_global as bg

    seed = 3002
    truth = bg.truth_maps()["test_arena_nolm"]
    m = bg.app_map(truth, 0)
    e_yaw, e_speed = np.random.default_rng(seed).uniform(-0.03, 0.03, 2)
    plan = TrialPlan(duration_s=240, carry_at_s=160, end_at_gate=True, marks=True, perceive=False, gate_at_s=100)
    res = run_trial_scenario(
        truth, seed=seed, plan=plan, deg_per_count_true=bg.DPC, run_speed=4.0 * (1 + e_speed),
        emit_preamble=False, realism=Realism.from_names([]),
    )  # fmt: skip
    res.events[:0] = bg._preamble_for(m)
    assert _false_locked(m, res, seed=seed, dpc_believed=bg.DPC * (1 + e_yaw)) == []


# =========================================================================== a false F9 (simulator)
def test_a_false_f9_is_one_extra_mark_away_from_every_generator():
    from deadbymapper.core.events import UserMark
    from deadbymapper.sim import simulator as sim_mod

    truth = azarov_like(with_structures=True, with_objects=True)
    base = TrialPlan(duration_s=200, marks=True, perceive=False)
    wrong = TrialPlan(duration_s=200, marks=True, perceive=False, wrong_gen_mark_at_s=60.0)
    a = run_trial_scenario(truth, seed=3001, plan=base, emit_preamble=False)
    b = run_trial_scenario(truth, seed=3001, plan=wrong, emit_preamble=False)
    log = [r for r in b.realism_log if r[0] == "wrong_gen_mark"]
    assert len(log) == 1
    _, t, x, y = log[0]
    assert t >= 60.0
    assert all(math.hypot(x - g.pos_m[0], y - g.pos_m[1]) >= sim_mod.WRONG_GEN_MARK_CLEAR_M for g in truth.generators)
    extra = [e for e in b.events if e not in a.events]
    assert len(extra) == 1 and isinstance(extra[0], UserMark) and extra[0].kind == "generator"
    assert len(b.events) == len(a.events) + 1 and a.truth == b.truth  # the same trial otherwise (paired benches)


# =========================================================================== automatic placement (built, OFF)
def test_auto_placement_is_off_and_its_rule_is_where_the_bench_left_it():
    from deadbymapper.localization import layout_learning as ll

    assert ll.AUTO_PLACE is False  # flipping it needs tools/bench_placement.py rows + a learner version bump
    assert (ll.AUTO_MIN_MASS, ll.AUTO_MIN_RATIO, ll.AUTO_WIDE_K_SIGMA) == (0.8, 5.0, 0.25)
    assert (ll.AUTO_FAMILY_M, ll.AUTO_FAMILY_DEG, ll.AUTO_SAME_M, ll.AUTO_GEN_GAP_M) == (10.0, 30.0, 6.0, 12.0)
    assert (ll.AUTO_SPOT_WEIGHT, ll.AUTO_SPOT_SIGMA_M) == (0.5, 3.0)


def test_families_pool_near_modes_and_the_rule_needs_mass_and_a_lead():
    from deadbymapper.localization.global_match import Mode
    from deadbymapper.localization.layout_learning import family_verdict, start_families

    modes = [Mode(10, 10, 90, 0.5), Mode(14, 12, 100, 0.35), Mode(60, 40, 270, 0.1), Mode(12, 9, 150, 0.05)]
    fams = start_families(modes)
    assert [round(f.mass, 2) for f in fams] == [0.85, 0.1, 0.05]  # the 150-deg one is another rotation
    assert family_verdict(fams) == (True, "ok")  # 0.85 >= 0.8 and 8.5 : 1
    assert not family_verdict(start_families(modes, 0.9))[0]  # 0.77 once the turn-scale share is applied
    assert not family_verdict([*fams[:1], type(fams[0])(0, 0, 0, 0.2)])[0]  # 0.85 / 0.2 < 5


def test_placed_generator_stops_must_be_one_generator_or_two():
    from deadbymapper.localization.batch_align import StopFix
    from deadbymapper.localization.layout_learning import pairs_verdict

    fixes = [StopFix(10, "generator", 20.0, 20.0, 0.9), StopFix(50, "generator", 29.0, 20.0, 0.9)]
    t_of = {10: 5.0, 50: 60.0}
    ok, why = pairs_verdict(fixes, t_of)
    assert not ok and "9.0 m apart" in why  # 6 < 9 < 12: neither the same generator nor two
    fixes[1] = StopFix(50, "generator", 24.0, 20.0, 0.9)
    assert pairs_verdict(fixes, t_of)[0]
    assert not pairs_verdict(fixes, t_of, diff_pairs=[(5.0, 60.0)])[0]  # the picture says: two generators
    fixes[1] = StopFix(50, "generator", 40.0, 20.0, 0.9)
    assert not pairs_verdict(fixes, t_of, same_pairs=[(5.0, 60.0)])[0]


def test_an_approximate_spot_never_reaches_the_map_alone():
    from deadbymapper.localization.layout_learning import merge_learned

    m = strip_landmarks(azarov_like())
    one = {"kind": "generator", "x": 30.0, "y": 30.0, "sigma": 1.5, "visits": 2, "trials": 1, "approx": True}
    assert merge_learned(m, [one], min_trials=1).generators == []
    two = {**one, "trials": 2}
    g = merge_learned(m, [two], min_trials=1).generators
    assert len(g) == 1 and g[0].sigma_m >= 3.0 and (g[0].note or "").startswith("approx")
    plain = {**one, "approx": False}
    assert len(merge_learned(m, [plain], min_trials=1).generators) == 1  # (unchanged for placed trials)


def test_learn_map_uses_an_auto_placement_only_when_switched_on(monkeypatch):
    from deadbymapper.localization import layout_learning as ll
    from deadbymapper.sim.learning_sim import track_from_sim
    from deadbymapper.sim.simulator import run_gen_scenario
    from deadbymapper.world.map_registry import MapRegistry

    truth = MapRegistry.load().get("test_realm.test_arena")
    app = strip_landmarks(truth)
    tds = []
    for seed in (11, 12):
        res = run_gen_scenario(truth, n_visits=3, seed=seed, deg_per_count_true=DPC)
        td = track_from_sim(res, DPC, f"sim#{seed}").data
        _t, x0, y0, h = res.truth[0]
        r = td.route()
        stops = []
        for i, kind, _c, t0 in td.learn_stops(r):
            rr = math.radians(h)
            px, py = float(r.x[i]), float(r.y[i])
            stops.append({"t0_s": t0, "what": kind, "x": x0 + math.cos(rr) * px - math.sin(rr) * py,
                          "y": y0 + math.sin(rr) * px + math.cos(rr) * py, "mass": 0.9})  # fmt: skip
        auto = {"placed": True, "x0": x0, "y0": y0, "psi": h, "dpc": DPC, "mass": 0.9}
        td.batch = {"x0": x0, "y0": y0, "psi": h, "conf": 0.3, "dpc": DPC, "stops": stops, "auto": auto}
        tds.append(td)
    off = ll.learn_map(app, tds)
    assert all(al.source == "outline" for al in off.alignments.values()) and off.candidates == []
    monkeypatch.setattr(ll, "AUTO_PLACE", True)
    on = ll.learn_map(app, tds)
    assert all(al.source == "auto" for al in on.alignments.values())
    assert on.candidates and all(c.approx and c.sigma >= ll.AUTO_SPOT_SIGMA_M for c in on.candidates)
