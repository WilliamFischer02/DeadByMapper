"""Positioning, round 3: absolute route-vs-map fit, turn-scale refit, the dot stays on the map, the
"outer wall first" habit, heading anchors (moon / sun).

Everything runs on the simulator / synthetic data (no real frames, no recordings)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    HeadingAnchorObserved,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    PoseEstimate,
    PoseStatus,
    Role,
)
from deadbymapper.localization.global_match import StartPoseGrid
from deadbymapper.localization.localizer import Localizer
from deadbymapper.localization.occupancy import Occupancy
from deadbymapper.localization.outline import OutlineFields
from deadbymapper.localization.turn_scale import TurnScaleEstimator
from deadbymapper.sim.maps import azarov_like, strip_landmarks
from deadbymapper.sim.simulator import TrialPlan, nearest_on_outline, run_trial_scenario
from deadbymapper.world.map_registry import MapRegistry

DPC = 0.05


def _run(m, events, *, dpc=DPC, rel_sigma=None, n=1500, seed=0, wall_first=False):
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(
        clock, MapRegistry({m.id: m}), deg_per_count=dpc, deg_per_count_rel_sigma=rel_sigma, n_particles=n,
        seed=seed, wall_first=wall_first,
    )  # fmt: skip
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    for e in events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    return loc, poses


def _preamble(m):
    return [
        MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO),
    ]


def _truth_err(res, poses):
    truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
    out = []
    for p in poses:
        key = round(p.ts_ns / 1e9 * 60)
        if key in truth and not p.relative:
            out.append((p, math.hypot(p.x - truth[key][0], p.y - truth[key][1])))
    return out


# =========================================================================== absolute fit
def test_misfit_is_zero_for_a_route_that_fits_and_grows_when_none_does(arena):
    occ = Occupancy.from_map(strip_landmarks(arena))
    g = StartPoseGrid(occ)
    for i in range(1, 16):  # 30 m straight: fits a 96 m arena in many places
        g.add_point((0.0, -2.0 * i), 2.0 * i)
    assert g.misfit_since(0.0) < 0.5
    h = StartPoseGrid(occ)
    for i in range(1, 100):  # 200 m straight without re-anchoring: fits nowhere
        h.add_point((0.0, -2.0 * i), 2.0 * i)
    assert h.misfit_since(0.0) > 50.0
    assert h.misfit_since(100.0) > 25.0  # the window counts the recent points only
    # normalisation hides it: the best hypothesis still reads as 0 nats
    assert float(h.logp.max()) == 0.0


@pytest.mark.parametrize("scale", [0.1, -0.117])  # x0.1; the owner's corrupted rate (-0.01188 vs 0.10172)
def test_a_route_that_fits_nowhere_is_never_handed_over_nor_locked(scale):
    """Mother's Dwelling, 2026-11-10: the learned turn rate was corrupted to -0.01188 deg/count, the route
    spanned 431 x 487 m on a 112 x 96 m map, and the pane said CONVERGING / LOCKED. Nothing that fits
    nowhere may be confirmed: no hand-over, never CONVERGING / LOCKED."""
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    res = run_trial_scenario(truth, seed=3001, plan=TrialPlan(duration_s=200, carry_at_s=90), emit_preamble=False)
    loc, poses = _run(app, _preamble(app) + res.events, dpc=DPC * scale, rel_sigma=0.25, seed=3001)
    assert not any(p.status in (PoseStatus.CONVERGING, PoseStatus.LOCKED) for p in poses)
    assert not loc._grid_confirmed
    assert loc.diag["nofit"] >= 1  # and it says so: NO_FIX, not an edge-hugging estimate ...
    late = [p for p in poses if p.ts_ns > 120e9]
    assert sum(p.relative for p in late) >= 0.8 * len(late)  # ... for (nearly) the rest of the trial


# =========================================================================== the dot stays on the map
def test_a_published_map_pose_is_on_the_walkable_area(arena):
    m = strip_landmarks(arena)
    loc, _ = _run(m, _preamble(m))
    occ = loc.occ
    assert occ is not None
    fx, fy = occ.sample_uniform(1, np.random.default_rng(0))
    inside = PoseEstimate(ts_ns=1, status=PoseStatus.SEARCHING, x=float(fx[0]), y=float(fy[0]))
    assert loc._keep_on_map(inside, 0) is inside
    y = next(v for v in np.arange(2.0, 94.0, 0.5) if occ.is_walkable_pt(1.0, float(v)))  # free along the left edge
    near = PoseEstimate(ts_ns=1, status=PoseStatus.SEARCHING, x=-1.0, y=float(y), hypotheses=((-1.0, float(y), 0.3),))
    snapped = loc._keep_on_map(near, 0)
    assert not snapped.relative and occ.is_walkable_pt(snapped.x, snapped.y) and abs(snapped.x + 1.0) < 3.0
    assert snapped.hypotheses[0][:2] == (round(snapped.x, 2), round(snapped.y, 2))
    far = PoseEstimate(ts_ns=1, status=PoseStatus.LOCKED, x=-20.0, y=float(y))
    out = loc._keep_on_map(far, 0)
    assert out.relative and out.status == PoseStatus.NO_FIX


def test_no_map_pose_leaves_the_map_in_a_whole_trial():
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    res = run_trial_scenario(truth, seed=3002, plan=TrialPlan(duration_s=150), emit_preamble=False)
    loc, poses = _run(app, _preamble(app) + res.events, dpc=DPC * 1.04, rel_sigma=0.069, seed=3002)
    occ = loc.occ
    mapped = [p for p in poses if not p.relative]
    assert mapped  # an estimate was shown (from the first generator on)
    assert all(occ.is_walkable_pt(p.x, p.y) for p in mapped)


# =========================================================================== turn-scale refit
def test_refit_moves_the_bank_toward_a_scale_that_fits(arena):
    """The bank covers +-2 sigma of the calibration; a turn rate 2x off fits nowhere in it. Instead of
    confirming nonsense, a wider bank is built around the best-fitting slice."""
    from deadbymapper.localization.grid_feed import KBankFeeder

    occ = Occupancy.from_map(strip_landmarks(arena))
    bank = KBankFeeder(occ, 1.0, 0.069)
    k0 = bank.ks.copy()
    for i in range(400):  # 200 m of steps, turning a little
        bank.step(0.2 * i, 0.0, 0.5)
    bank.flush_all()
    bank.refit(1.2, 0.2, 160.0)
    assert bank.catching_up  # replayed work is queued, not done on one tick
    assert bank.ks.max() > k0.max() + 0.2
    for _ in range(2000):
        bank.tick()
        if not bank.catching_up:
            break
    assert not bank.catching_up
    assert 140.0 <= bank.length <= 170.0  # only the tail was replayed


# =========================================================================== heading anchors
def test_anchor_sightings_pin_the_turn_scale():
    est = TurnScaleEstimator(0.07)
    k_true, az = 1.06, 123.0
    rng = np.random.default_rng(0)
    yaw = 0.0
    n = 0
    for _ in range(40):
        yaw += float(rng.uniform(90.0, 400.0)) * (1 if rng.random() < 0.7 else -1)  # counts x dpc, unscaled
        heading = 17.0 + k_true * yaw
        bearing = ((az - heading + 180.0) % 360.0) - 180.0
        if abs(bearing) < 47.0:
            n += est.anchor("moon", yaw, bearing + float(rng.normal(0, 1.5)), 0.8)
    assert n >= 3
    assert est.mean() == pytest.approx(k_true, abs=0.01)
    assert est.std() < 0.01


def test_anchor_sightings_with_too_little_turn_or_other_ids_add_nothing():
    est = TurnScaleEstimator(0.07)
    assert not est.anchor("moon", 0.0, 10.0)
    assert not est.anchor("moon", 20.0, -10.0)  # 20 deg turned: nothing about k
    assert not est.anchor("sun", 400.0, 5.0)  # another anchor starts its own chain
    assert est.anchor_closures == 0 and not est.informed


def test_the_localizer_uses_heading_anchors_and_ignores_them_out_of_trial(arena):
    m = strip_landmarks(arena)
    loc, _ = _run(m, [MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO)], rel_sigma=0.07)
    loc.in_match = False
    loc._on_anchor(HeadingAnchorObserved(ts_ns=1, anchor="moon", bearing_deg=3.0, confidence=0.9))
    assert loc.turn._anchors == {}
    loc.in_match = True
    loc._on_anchor(HeadingAnchorObserved(ts_ns=2, anchor="moon", bearing_deg=3.0, confidence=0.9))
    assert "moon" in loc.turn._anchors


@pytest.mark.slow
def test_a_virtual_moon_sharpens_the_turn_scale_in_a_trial():
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    seed = 3003
    res = run_trial_scenario(
        truth, seed=seed, plan=TrialPlan(duration_s=150), emit_preamble=False, anchor_azimuth_deg=200.0
    )
    assert any(isinstance(e, HeadingAnchorObserved) for e in res.events)
    loc, poses = _run(app, _preamble(app) + res.events, dpc=DPC / 1.06, rel_sigma=0.069, seed=seed)
    ts = loc.turn.summary()
    assert loc.turn.anchor_closures >= 2
    assert ts.k == pytest.approx(1.06, abs=0.02)
    for p, err in _truth_err(res, poses):
        assert p.status != PoseStatus.LOCKED or err <= 5.0


# =========================================================================== the "outer wall first" habit
def test_wall_field_prefers_the_boundary_facing_outward(arena):
    m = strip_landmarks(arena)
    occ = Occupancy.from_map(m)
    f = OutlineFields(m, occ)
    # 0.5 m below the top wall pushing up (heading 0) vs. the same spot pushing down, vs. the middle
    at_wall = f.wall_here_particles(np.array([48.0]), np.array([0.6]), np.array([0.0]))
    backwards = f.wall_here_particles(np.array([48.0]), np.array([0.6]), np.array([180.0]))
    middle = f.wall_here_particles(np.array([48.0]), np.array([48.0]), np.array([0.0]))
    assert at_wall[0] - middle[0] > 1.5
    assert at_wall[0] - backwards[0] > 1.0
    assert middle[0] > math.log(0.3 / 30.0) - 1e-6  # a tree in the middle costs at most the uniform floor


def test_wall_first_is_used_once_before_the_first_generator_and_only_when_switched_on():
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    res = run_trial_scenario(truth, seed=3004, plan=TrialPlan(duration_s=60, start="wall"), emit_preamble=False)
    q, _h, d = nearest_on_outline(truth, *res.truth[0][1:3])
    assert d >= 0.0 and q is not None
    on, _ = _run(app, _preamble(app) + res.events, wall_first=True, seed=1)
    off, _ = _run(app, _preamble(app) + res.events, wall_first=False, seed=1)
    assert on._wall_used and not off._wall_used


@pytest.mark.slow
@pytest.mark.parametrize("start", ["wall", "tree"])
def test_wall_first_never_makes_the_dot_confidently_wrong(start):
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    for seed in (3005, 3006):
        res = run_trial_scenario(truth, seed=seed, plan=TrialPlan(duration_s=150, start=start), emit_preamble=False)
        _loc, poses = _run(app, _preamble(app) + res.events, wall_first=True, dpc=DPC * 1.02, seed=seed)
        for p, err in _truth_err(res, poses):
            assert p.status != PoseStatus.LOCKED or err <= 5.0


# =========================================================================== trial_tracks windows (lead, round 3)
def test_trial_tracks_never_falls_back_to_match_states_and_skips_fragments(tmp_path, arena):
    import json

    from deadbymapper.core.events import to_record
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners.trial_tracks import TrialTracksLearner
    from deadbymapper.learning.session import SessionData
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.sim.simulator import run_wander_scenario

    res = run_wander_scenario(strip_landmarks(arena), duration_s=70.0, seed=5, deg_per_count_true=DPC)
    t_end = res.events[-1].ts_ns
    d = tmp_path / "rec" / "s1"
    d.mkdir(parents=True)
    # the recorded states say IN_MATCH for the whole session (preamble of the wander scenario)
    (d / "events.jsonl").write_text("\n".join(json.dumps(to_record(e)) for e in res.events) + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"learn": True, "game_settings": {}}), encoding="utf-8")
    store = KnowledgeStore(tmp_path / "kb")
    learner = TrialTracksLearner()
    assert learner.version >= 3
    frag = [{"kind": "trial_fragment", "index": 0, "start_ns": int(1e9), "end_ns": int(30e9), "role": "survivor"}]
    assert learner.extract(SessionData(d), LearnerContext(store, {"trial_timeline": frag})) == []
    short = [{"kind": "trial", "index": 0, "start_ns": int(1e9), "end_ns": int(40e9), "role": "survivor"}]
    assert learner.extract(SessionData(d), LearnerContext(store, {"trial_timeline": short})) == []
    full = [{"kind": "trial", "index": 0, "start_ns": int(1e9), "end_ns": int(t_end), "role": "survivor"}]
    assert len(learner.extract(SessionData(d), LearnerContext(store, {"trial_timeline": full}))) == 1
    # no timeline evidence at all: the recorded match states still count (sessions before the vision lane)
    assert len(learner.extract(SessionData(d), LearnerContext(store, {"trial_timeline": []}))) == 1
