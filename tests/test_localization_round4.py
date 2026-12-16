"""Round 4 (lane m10/display-governor): simulator realism switches, the display governor, the
k-consistent route read-out, heading loss across carries (docs/LOCALIZATION.md "Round 4")."""

from __future__ import annotations

import itertools
import math

import pytest

from deadbymapper.core.events import MouseDelta, PlayerStatus, PlayerStatusObserved, Tick
from deadbymapper.sim.simulator import (
    REALISM_SWITCHES,
    Realism,
    TrialPlan,
    run_gen_scenario,
    run_trial_scenario,
)
from deadbymapper.world.map_registry import MapRegistry

ARENA = "test_realm.test_arena"


@pytest.fixture(scope="module")
def arena():
    return MapRegistry.load().get(ARENA)


def _trial(arena, realism: Realism | None, *, seed: int = 11, duration: float = 60.0, carry_at: float | None = None):
    plan = TrialPlan(duration_s=duration, carry_at_s=carry_at, carry_s=(6.0, 8.0), hooked_s=3.0)
    return run_trial_scenario(arena, seed=seed, plan=plan, realism=realism)


def _counted_vs_truth(res, dpc: float) -> list[tuple[float, float]]:
    """Per tick: (t, truth heading - heading integrated from the mouse counts), unwrapped."""
    counts = 0
    at_tick = []
    for e in res.events:
        if isinstance(e, MouseDelta):
            counts += e.dx
        elif isinstance(e, Tick) and e.ts_ns > 0:  # (the preamble's Tick at 0 has no truth row)
            at_tick.append(counts)
    out = []
    d0 = None
    for (t, _x, _y, h), c in zip(res.truth, at_tick, strict=False):
        d = h - c * dpc
        d0 = d if d0 is None else d0
        out.append((t, (d - d0 + 180.0) % 360.0 - 180.0))
    return out


# ---------------------------------------------------------------- realism: off by default, each switch
def test_realism_is_off_by_default_and_changes_nothing(arena):
    assert not Realism().any
    a = _trial(arena, None, duration=40.0)
    b = _trial(arena, Realism(), duration=40.0)
    assert a.events == b.events
    assert a.truth == b.truth
    assert a.realism_log == [] and a.dpc_true == pytest.approx(0.05)


def test_realism_names_bundle_all_switches():
    every = Realism.from_names([])
    assert every.heading_jump_every_s > 0 and every.carry_turn and every.turn_offset_sigma > 0
    assert every.burst_frac > 0 and every.obstacle_every_s > 0 and every.speed_burst_every_s > 0
    for name in REALISM_SWITCHES:
        one = Realism.from_names([name])
        assert one.any and one != every
    with pytest.raises(ValueError):
        Realism.from_names(["teleport"])


def test_heading_jumps_turn_the_camera_without_counts(arena):
    res = _trial(arena, Realism(heading_jump_every_s=8.0), duration=60.0)
    jumps = [r for r in res.realism_log if r[0] == "heading_jump"]
    assert len(jumps) >= 3
    # the counted heading parts from the truth by exactly the jumps (count rounding stays < 0.1 deg)
    diff = _counted_vs_truth(res, res.dpc_true)
    final = diff[-1][1]
    expected = (sum(j[2] for j in jumps) + 180.0) % 360.0 - 180.0
    assert abs(((final - expected) + 180.0) % 360.0 - 180.0) < 0.5
    before_first = [d for t, d in diff if t < jumps[0][1] - 0.05]
    assert max(abs(d) for d in before_first) < 0.5


def test_carry_turns_the_camera_while_the_counts_are_zero(arena):
    res = _trial(arena, Realism(carry_turn=True, carry_turn_deg=120.0), duration=60.0, carry_at=10.0)
    carries = [r for r in res.realism_log if r[0] == "carry"]
    assert len(carries) == 1
    _, t0, t1, turned = carries[0]
    assert turned == pytest.approx(120.0, abs=1.0)
    assert not any(isinstance(e, MouseDelta) and t0 * 1e9 < e.ts_ns < t1 * 1e9 for e in res.events)
    statuses = [e.status for e in res.events if isinstance(e, PlayerStatusObserved)]
    assert PlayerStatus.CARRIED in statuses and PlayerStatus.HOOKED in statuses
    # random killer path: the camera still turns (some amount) with no counts
    rnd = _trial(arena, Realism(carry_turn=True), duration=60.0, carry_at=10.0, seed=12)
    assert [r for r in rnd.realism_log if r[0] == "carry"]
    # and without the switch the carry does not turn the camera at all
    plain = _trial(arena, None, duration=60.0, carry_at=10.0)
    diff = dict(_counted_vs_truth(plain, plain.dpc_true))
    assert max(abs(d) for d in diff.values()) < 0.5


def test_turn_offset_changes_the_true_rate_per_trial(arena):
    rates = {_trial(arena, Realism(turn_offset_sigma=0.05), seed=s, duration=20.0).dpc_true for s in (1, 2, 3)}
    assert len(rates) == 3
    assert all(0.04 < r < 0.06 for r in rates)
    res = _trial(arena, Realism(turn_offset_sigma=0.05), seed=4, duration=30.0)
    diff = _counted_vs_truth(res, res.dpc_true)
    assert max(abs(d) for _t, d in diff) < 0.5  # the counts follow the TRUE rate of that trial


def test_count_bursts_deliver_the_same_counts_late(arena):
    plain = _trial(arena, None, duration=60.0)
    late = _trial(arena, Realism(burst_frac=0.3), duration=60.0)
    assert plain.truth == late.truth  # the route is the same: only the delivery is late
    assert sum(e.dx for e in plain.events if isinstance(e, MouseDelta)) == sum(
        e.dx for e in late.events if isinstance(e, MouseDelta)
    )
    bursts = [r for r in late.realism_log if r[0] == "count_burst"]
    assert bursts
    assert all(0.0 < t1 - t0 <= 0.9 + 1e-6 for _k, t0, t1, _c in bursts)


def test_unmapped_obstacles_stop_the_player_while_the_keys_push(arena):
    res = _trial(arena, Realism(obstacle_every_s=6.0), duration=60.0)
    blocks = [r for r in res.realism_log if r[0] == "obstacle"]
    assert len(blocks) >= 2
    _, t0, t1 = blocks[0]
    inside = [(x, y) for t, x, y, _h in res.truth if t0 + 0.05 < t < t1 - 0.05]
    assert inside and max(math.hypot(x - inside[0][0], y - inside[0][1]) for x, y in inside) < 1e-9


def test_speed_bursts_make_the_player_faster(arena):
    res = run_gen_scenario(arena, n_visits=2, seed=5, realism=Realism(speed_burst_every_s=5.0))
    bursts = [r for r in res.realism_log if r[0] == "speed_burst"]
    assert bursts
    tr = res.truth
    fastest = max(math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in itertools.pairwise(tr))
    assert fastest > 4.0 * 1.4


# ---------------------------------------------------------------- the display governor (pure)
from deadbymapper.core.events import PoseStatus  # noqa: E402
from deadbymapper.localization import display as disp  # noqa: E402
from deadbymapper.localization.display import DisplayGovernor, Placement  # noqa: E402


def _feed(gov, t, placements, *, status=PoseStatus.SEARCHING, rel=(0.0, 0.0), **kw):
    return gov.update(t, status, relative=False, rel=rel, frame="f", placements=placements, pose_xy=(1.0, 1.0), **kw)


def test_governor_none_for_statuses_without_a_map_position():
    gov = DisplayGovernor()
    for st in (PoseStatus.NO_MAP, PoseStatus.NO_FIX):
        d = gov.update(1.0, st, relative=True, none_reason="waiting for a generator")
        assert d.display == "none" and d.regions == () and d.reason == "waiting for a generator"
    d = gov.update(1.0, PoseStatus.SEARCHING, relative=True)  # a relative pose is never drawn on the map
    assert d.display == "none"


def test_governor_locked_and_converging_are_dots_and_never_governed():
    gov = DisplayGovernor()
    for st in (PoseStatus.LOCKED, PoseStatus.CONVERGING):
        d = gov.update(1.0, st, relative=False, pose_xy=(5.0, 5.0), pose_head=10.0)
        assert d.display == "dot" and d.dot is None  # the localizer's own pose is drawn


def test_governor_dot_needs_mass_ratio_and_dwell():
    gov = DisplayGovernor()
    strong = [Placement(50.0, 50.0, 0.0, 0.6, 2.0)]
    levels = [_feed(gov, 0.5 * i, strong).display for i in range(30)]  # 0 .. 14.5 s
    first_dot = levels.index("dot")
    assert levels[:first_dot] == ["area"] * first_dot
    assert set(levels[first_dot:]) == {"dot"}
    # a new placement is smoothed in from "almost nothing" (MASS_TAU_S), then must hold for DWELL_S
    climb = disp.MASS_TAU_S * math.log(math.log(0.6 / disp.UNSEEN_MASS) / math.log(0.6 / disp.DOT_MIN_MASS))
    assert disp.DWELL_S <= 0.5 * first_dot <= disp.DWELL_S + climb + 1.0
    # below the floor: never a dot, however long
    gov = DisplayGovernor()
    weak = [Placement(50.0, 50.0, 0.0, 0.1, 2.0)]
    assert {_feed(gov, 0.5 * i, weak).display for i in range(40)} == {"area"}


def test_governor_two_alike_placements_are_an_area_with_both_regions():
    gov = DisplayGovernor()
    pls = [Placement(20.0, 20.0, 0.0, 0.40, 3.0), Placement(70.0, 70.0, 180.0, 0.30, 3.0)]
    for i in range(20):
        d = _feed(gov, 0.5 * i, pls)
    assert d.display == "area" and d.reason == disp.REASON_ALIKE
    assert len(d.regions) == 2
    (x0, y0, r0, w0), (x1, y1, r1, w1) = d.regions
    assert (x0, y0) == (20.0, 20.0) and w0 > w1
    assert disp.REGION_MIN_M <= r0 <= disp.REGION_MAX_M


def test_governor_tracks_a_placement_along_the_breadcrumb():
    """A placement read out every 0.5 s while the player walks keeps its identity (and its dwell clock)."""
    gov = DisplayGovernor()
    seq = []
    for i in range(16):
        rel = (0.0, -2.0 * i)  # walking 'up' in the route frame
        # psi 90: route-frame up (0, -1) maps to map-frame (+1, 0): the placement moves right on the map
        pl = [Placement(30.0 + 2.0 * i, 40.0, 90.0, 0.7, 2.0)]
        seq.append(_feed(gov, 0.5 * i, pl, rel=rel))
    assert seq[-1].display == "dot"
    assert len(gov.tracks) == 1 and gov.switch_seq == 0
    # between read-outs the dot is propagated through its rotation
    d = gov.update(8.1, PoseStatus.SEARCHING, relative=False, rel=(0.0, -32.0), frame="f", placements=None,
                   pose_xy=(1.0, 1.0))  # fmt: skip
    assert d.display == "dot" and d.dot is not None
    assert d.dot.x == pytest.approx(30.0 + 30.0 + 2.0, abs=0.01) and d.dot.y == pytest.approx(40.0, abs=0.01)


def test_governor_jump_budget_limits_switches():
    gov = DisplayGovernor()
    a = Placement(10.0, 10.0, 0.0, 0.6, 2.0)  # (below LOCKED_GRADE_MASS: the budget applies)
    b = Placement(80.0, 80.0, 0.0, 0.6, 2.0)
    t = 0.0
    shown = []
    for k in range(10):  # the estimator flips between two far places every 12 s
        for _ in range(24):
            d = _feed(gov, t, [a if k % 2 == 0 else b])
            shown.append((t, d.display, None if d.dot is None else (d.dot.x, d.dot.y)))
            t += 0.5
    assert gov.diag["granted"] <= disp.JUMP_TOKENS + int(t / disp.JUMP_REFILL_S) + 1
    assert gov.diag["withheld"] >= 1
    # every granted switch is announced to the UI
    assert gov.switch_seq == gov.diag["granted"]


def test_governor_carry_is_an_area_and_withholds_switches_after_it():
    gov = DisplayGovernor()
    pl = [Placement(40.0, 40.0, 0.0, 0.9, 2.0)]
    for i in range(10):
        _feed(gov, 0.5 * i, pl)
    d = _feed(gov, 5.0, pl, carried_radius_m=18.0)
    assert d.display == "area" and d.reason == disp.REASON_CARRIED and d.regions[0][2] == pytest.approx(18.0)
    gov.carry_ended(6.0)
    far = [Placement(80.0, 10.0, 0.0, 0.9, 2.0)]
    d = _feed(gov, 6.5, far)
    assert d.display == "area"  # no switch (and no first dot) within CARRY_WITHHOLD_S of the carry


def test_governor_never_draws_more_than_the_status_allows():
    gov = DisplayGovernor()
    pl = [Placement(40.0, 40.0, 0.0, 0.95, 2.0)]
    for i in range(20):
        for st in PoseStatus:
            rel = st in (PoseStatus.NO_MAP, PoseStatus.NO_FIX)
            d = gov.update(0.5 * i, st, relative=rel, frame="f", placements=pl, pose_xy=None if rel else (1, 1))
            assert disp.LEVEL[d.display] <= disp.LEVEL[disp.MAX_LEVEL[st]]


# ---------------------------------------------------------------- governor wired into the localizer
from deadbymapper.core.bus import EventBus  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import PoseEstimate  # noqa: E402
from deadbymapper.localization import localizer as locmod  # noqa: E402
from deadbymapper.localization.localizer import Localizer  # noqa: E402
from deadbymapper.sim.maps import azarov_like, strip_landmarks  # noqa: E402


def _replay(m_app, res, *, seed, dpc_believed=0.05, rel_sigma=None, governor=True, n=2000):
    old = locmod.DISPLAY_GOVERNOR
    locmod.DISPLAY_GOVERNOR = governor
    try:
        reg = MapRegistry({m_app.id: m_app})
        clock = ManualClock()
        bus = EventBus(synchronous=True)
        loc = Localizer(clock, reg, deg_per_count=dpc_believed, deg_per_count_rel_sigma=rel_sigma, n_particles=n,
                        seed=seed)  # fmt: skip
        loc.attach(bus)
        poses: list[PoseEstimate] = []
        bus.subscribe(PoseEstimate, poses.append)
        for e in res.events:
            clock.set_ns(max(clock.now_ns(), e.ts_ns))
            bus.publish(e)
        return loc, poses
    finally:
        locmod.DISPLAY_GOVERNOR = old


def _with_preamble(truth_map, app_map, **kw):
    from deadbymapper.core.events import MapIdentified, MapSource, MatchState, MatchStateChanged, Role

    res = run_trial_scenario(truth_map, emit_preamble=False, **kw)
    res.events[:0] = [
        MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        MapIdentified(ts_ns=0, map_id=app_map.id, confidence=1.0, source=MapSource.DEMO),
    ]
    return res


@pytest.mark.parametrize("which", ["arena_outline", "azarov_structures", "arena_authored"])
def test_governor_never_upgrades_a_status_on_bench_seeds(arena, which):
    """Bench seeds (bench_global's first seeds): with the governor the STATUS stream is identical to the
    ungoverned one, and no pose is drawn as more than its status allows (relative -> none, LOCKED stays the
    localizer's)."""
    if which == "arena_outline":
        truth, app = arena, strip_landmarks(arena)
    elif which == "azarov_structures":
        truth = azarov_like(with_structures=True, with_objects=True)
        app = strip_landmarks(truth)
    else:
        truth = app = arena
    for seed in (3000,) if which == "arena_authored" else (3000, 3001):  # (the landmark path is the slow one)
        plan = TrialPlan(duration_s=150.0, carry_at_s=70.0)
        res = _with_preamble(truth, app, seed=seed, plan=plan)
        _, on = _replay(app, res, seed=seed)
        _, off = _replay(app, res, seed=seed, governor=False)
        assert [p.status for p in on] == [p.status for p in off]
        assert all(p.display == "" for p in off)
        for p in on:
            assert p.display in ("none", "area", "dot")
            if p.relative:
                assert p.display == "none"
            assert disp.LEVEL[p.display] <= disp.LEVEL[disp.MAX_LEVEL[p.status]]
            if p.status in (PoseStatus.LOCKED, PoseStatus.CONVERGING):
                # a dot - or, with DOT_NEEDS_CONFIRMED (round 7), an area when _hold has not confirmed it
                assert p.display == "dot" or (p.display == "area" and p.reason == disp.REASON_UNSURE)
            if p.display == "area":
                assert p.regions and all(r > 0 for _x, _y, r, _w in p.regions)
            else:
                assert p.regions == ()


def test_route_points_use_the_estimates_turn_scale():
    """route_points integrates the trial's steps at the scale of the published placement and ends at it."""
    loc = Localizer(ManualClock(), MapRegistry({}), deg_per_count=0.05)
    loc._steps = [(0.0, 0.0, 1.0)] * 10 + [(900.0, 0.0, 1.0)] * 10  # 10 m 'up', then turned 900 x k deg
    loc._step_t = [0.1 * i for i in range(20)]
    k = 0.1  # 900 counts-degrees x 0.1 = 90 deg: the second leg goes RIGHT in the route frame
    loc._route_basis = (50.0, 50.0, 0.0, k, 20)
    pts = loc.route_points(since_s=100.0, max_points=500)
    assert pts[-1] == (50.0, 50.0)
    assert pts[0][0] == pytest.approx(40.0, abs=0.01) and pts[0][1] == pytest.approx(60.0, abs=0.01)
    corner = min(pts, key=lambda p: math.hypot(p[0] - 40.0, p[1] - 50.0))
    assert math.hypot(corner[0] - 40.0, corner[1] - 50.0) < 0.5
    # through a rotated placement (psi 90): 'up' in the route frame is +x on the map
    loc._route_basis = (50.0, 50.0, 90.0, k, 20)
    pts = loc.route_points(since_s=100.0, max_points=500)
    assert pts[0][0] == pytest.approx(40.0, abs=0.01) and pts[0][1] == pytest.approx(40.0, abs=0.01)
    assert len(loc.route_points(since_s=100.0, max_points=5)) <= 6
    assert len(loc.route_points(since_s=0.5)) < len(pts)  # only the recent part
    loc._route_basis = None
    assert loc.route_points() == []


def test_route_points_follow_the_truth_once_locked(arena):
    """On the authored Test Arena the trail through route_points lies on the true route after the lock."""
    res = run_gen_scenario(arena, n_visits=4, seed=1001)
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry.load(), deg_per_count=0.05 * 1.015, n_particles=3000, seed=1001)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    assert poses[-1].status in (PoseStatus.LOCKED, PoseStatus.CONVERGING)
    pts = loc.route_points(since_s=20.0)
    t_end = res.truth[-1][0]
    recent = [(x, y) for t, x, y, _h in res.truth if t >= t_end - 25.0]
    err = sorted(min(math.hypot(px - x, py - y) for x, y in recent) for px, py in pts)
    assert len(pts) >= 5 and err[len(err) // 2] < 2.5


def test_bridge_passes_the_governed_display_through_and_lists_regions():
    from types import SimpleNamespace

    from deadbymapper.ui.bridge import AppBridge, regions_view

    area = PoseEstimate(ts_ns=1, status=PoseStatus.SEARCHING, x=10.0, y=20.0, psi_deg=0.0, rel_xy=(0.0, 0.0),
                        display="area", regions=((10.0, 20.0, 12.0, 0.2), (60.0, 70.0, 30.0, 0.05)),
                        switch_seq=2, reason="two places look alike")  # fmt: skip
    rv = regions_view(area)
    assert rv == [{"x": 10.0, "y": 20.0, "r": 12.0, "w": 0.2}, {"x": 60.0, "y": 70.0, "r": 30.0, "w": 0.05}]
    snap = SimpleNamespace(match=SimpleNamespace(pose=area))
    shown = SimpleNamespace(_s={"map": {"w": 100.0}})  # a bridge that shows a map
    pl = AppBridge._player(shown, snap)  # type: ignore[arg-type]
    # MapCanvas draws the regions itself (no dot, no trail): the pose stays a map pose, not a breadcrumb
    assert pl["relative"] is False and pl["display"] == "area" and pl["switchSeq"] == 2
    assert pl["reason"] == "two places look alike"
    assert (pl["x"], pl["y"], pl["heading"]) == (0.0, 0.0, -1.0)  # nothing of the position reaches the pane
    dot = PoseEstimate(ts_ns=1, status=PoseStatus.SEARCHING, x=10.0, y=20.0, display="dot")
    pl = AppBridge._player(shown, SimpleNamespace(match=SimpleNamespace(pose=dot)))  # type: ignore[arg-type]
    assert pl["relative"] is False and regions_view(dot) == []
    old = PoseEstimate(ts_ns=1, status=PoseStatus.SEARCHING, x=10.0, y=20.0)  # ungoverned: today's behaviour
    pl = AppBridge._player(shown, SimpleNamespace(match=SimpleNamespace(pose=old)))  # type: ignore[arg-type]
    assert pl["relative"] is False and pl["display"] == ""


# ---------------------------------------------------------------- item 3: heading lost across a carry
def _learned_spots_map(truth, spots: int, seed: int = 0):
    """bench_global.app_map: outline (+ structures) plus ``spots`` true generator spots as LEARNED ones."""
    import numpy as np

    from deadbymapper.world.map_model import SpawnCandidate

    m = strip_landmarks(truth)
    rng = np.random.default_rng(seed)
    gens = list(truth.generators)
    order = rng.permutation(len(gens))[:spots]
    learned = [
        SpawnCandidate(
            id=f"learned_g{i}",
            pos_m=(gens[j].pos_m[0] + float(rng.normal(0, 0.7)), gens[j].pos_m[1] + float(rng.normal(0, 0.7))),
            sigma_m=2.0,
        )
        for i, j in enumerate(order)
    ]
    return m.model_copy(update={"id": f"{m.id}_spots{spots}", "generators": learned})


def _post_carry_confident(poses, res, t_end, *, governed: bool):
    truth_at = {round(t * 60): (x, y) for t, x, y, _h in res.truth}
    out = []
    for p in poses:
        key = round(p.ts_ns / 1e9 * 60)
        if p.relative or key not in truth_at or p.ts_ns / 1e9 < t_end:
            continue
        dot = p.display == "dot" if governed else True  # ungoverned: every map pose is drawn as a dot
        if dot or p.status in (PoseStatus.LOCKED, PoseStatus.CONVERGING):
            out.append((p.ts_ns / 1e9, p.status, math.hypot(p.x - truth_at[key][0], p.y - truth_at[key][1])))
    return out


@pytest.mark.parametrize("heading_model", ["default", "heavy_tail_and_carry_loss"])
def test_a_120_degree_carry_turn_does_not_end_in_a_confident_wrong_placement(monkeypatch, heading_model):
    """Azarov-like + 2 structures, 6 learned spots, seed 3000: the killer's walk turns the camera by 120 deg
    while the counts are zero. Ungoverned (round 3) the pane drew the old-heading placement as a dot 20-30 m off
    for most of the rest of the trial; with the display governor nothing confident may be > 20 m wrong after the
    carry - with the default heading model and with round 4's heading switches on."""
    from deadbymapper.localization import grid_feed

    if heading_model != "default":
        monkeypatch.setattr(grid_feed, "HEADING_JUMPS", True)
        monkeypatch.setattr(grid_feed, "CARRY_LOSES_HEADING", True)
    truth = azarov_like(with_structures=True, with_objects=True)
    app = _learned_spots_map(truth, 6)
    plan = TrialPlan(duration_s=240.0, carry_at_s=100.0)
    res = _with_preamble(truth, app, seed=3000, plan=plan, realism=Realism(carry_turn=True, carry_turn_deg=120.0))
    carry = [r for r in res.realism_log if r[0] == "carry"]
    assert carry and carry[0][3] == pytest.approx(120.0, abs=1.0)
    t_end = carry[0][2]
    _, poses = _replay(app, res, seed=3000, dpc_believed=0.05 * 1.01, n=5000)
    bad = [c for c in _post_carry_confident(poses, res, t_end, governed=True) if c[2] > 20.0]
    assert not bad, bad[:3]
    assert any(p.ts_ns / 1e9 > t_end and not p.relative for p in poses)  # it still shows an estimate (an area)
    if heading_model == "default":  # the test bites: without the governor this trial draws a wrong dot
        _, raw = _replay(app, res, seed=3000, dpc_believed=0.05 * 1.01, n=5000, governor=False)
        assert sum(c[2] > 20.0 for c in _post_carry_confident(raw, res, t_end, governed=False)) > 100


def test_heading_loss_and_heavy_tail_keep_the_belief_normalised():
    import numpy as np

    from deadbymapper.localization.global_match import StartPoseGrid
    from deadbymapper.localization.occupancy import Occupancy
    from deadbymapper.localization.particle_filter import ParticleFilter, PFConfig

    occ = Occupancy.from_map(strip_landmarks(MapRegistry.load().get(ARENA)))
    g = StartPoseGrid(occ)
    g.logp[:] = -40.0
    g.logp[10, 0] = 0.0  # one cell, one heading
    g.lose_heading(keep=0.3, sigma_deg=30.0)
    p = g.posterior()
    assert p.sum() == pytest.approx(1.0)
    assert p[10].sum() == pytest.approx(1.0, abs=1e-3)  # the position belief stays
    assert p[10].min() > 0.5 * 0.7 / g.psi.size  # every heading is possible again
    assert p[10, 0] > p[10, 45]  # ... the old one a little more
    g.reanchor((0.0, 0.0), 40.0, jump_p=0.15)
    assert g.posterior().sum() == pytest.approx(1.0)
    pf = ParticleFilter(PFConfig(n=4000), occ, np.random.default_rng(1), 0.05)
    pf.psi[:] = 90.0
    pf.lose_heading(keep=0.3, sigma_deg=30.0)
    far = np.abs((pf.psi - 90.0 + 180.0) % 360.0 - 180.0) > 90.0
    assert 0.25 < far.mean() < 0.45  # ~0.7 x half the circle is re-drawn far away


def test_a_find_is_not_pinned_or_drawn_through_a_placement_the_governor_hides():
    """Review 8: under "area" / "none" the heaviest placement is a guess the pane refuses to show; a
    generator worked on must not be pinned through it or drawn through it either."""
    from deadbymapper.ui.bridge import route_to_map as bridge_route_to_map
    from deadbymapper.world.match_model import pose_pin_quality, route_to_map

    kw = dict(ts_ns=1, status=PoseStatus.SEARCHING, x=10.0, y=20.0, psi_deg=0.0, rel_xy=(0.0, 0.0))
    for display in ("area", "none"):
        hidden = PoseEstimate(**kw, display=display)
        assert pose_pin_quality(hidden) == 0
        assert route_to_map(1.0, 2.0, hidden) is None and bridge_route_to_map(1.0, 2.0, hidden) is None
    for display in ("dot", ""):
        shown = PoseEstimate(**kw, display=display)
        assert pose_pin_quality(shown) == 1
        assert route_to_map(1.0, 2.0, shown) is not None and bridge_route_to_map(1.0, 2.0, shown) is not None
    assert pose_pin_quality(PoseEstimate(**{**kw, "status": PoseStatus.LOCKED}, display="dot")) == 2


def test_dot_needs_confirmed_turns_unconfirmed_dots_into_areas(arena, monkeypatch):
    """Round 7 switch DOT_NEEDS_CONFIRMED (default ON since round 7): every dot is the placement the LOCKED test
    confirmed (held LOCK_TENURE_M / evidence / tested) - an unconfirmed CONVERGING pose goes through the governor
    as an area with the "not sure" reason, nothing is pinned to the map from it, statuses are unchanged, and
    OFF draws what it drew before."""
    from deadbymapper.world.match_model import pose_pin_quality, route_to_map

    assert locmod.DOT_NEEDS_CONFIRMED is True
    plan = TrialPlan(duration_s=150.0, carry_at_s=70.0)
    res = _with_preamble(arena, arena, seed=3000, plan=plan)
    loc_on, on = _replay(arena, res, seed=3000)
    monkeypatch.setattr(locmod, "DOT_NEEDS_CONFIRMED", False)
    _loc_off, off = _replay(arena, res, seed=3000)
    assert [p.status for p in on] == [p.status for p in off]
    downgraded = [(a, b) for a, b in zip(off, on, strict=True) if a.display == "dot" and b.display != "dot"]
    assert downgraded, "the seed must exercise an unconfirmed dot"
    for a, b in downgraded:
        assert b.display == "area" and b.reason == disp.REASON_UNSURE and b.regions
        assert a.status in (PoseStatus.CONVERGING, PoseStatus.SEARCHING)
        assert pose_pin_quality(b) == 0 and route_to_map(1.0, 1.0, b) is None  # no find is pinned through it
    assert all(b.display != "dot" or a.display == "dot" for a, b in zip(off, on, strict=True))
    assert loc_on.diag_lock.get("dot_unconfirmed", 0) == len(downgraded)
