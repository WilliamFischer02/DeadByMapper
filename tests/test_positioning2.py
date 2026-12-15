"""Positioning, round 2: statuses, turn scale, carries, outline gates, batch alignment, placement, digests.

Everything runs on the simulator / synthetic data (no real frames)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    MotionObserved,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
    Role,
    Tick,
    to_record,
)
from deadbymapper.learning.learner import DigestInterrupted, LearnerContext
from deadbymapper.learning.learners.map_layout import MapLayoutLearner
from deadbymapper.learning.learners.mouse_yaw import MouseYawLearner, aggregate_yaw
from deadbymapper.learning.learners.trial_tracks import TrialTracksLearner
from deadbymapper.learning.placement import REVIEW_OWNER, place_trial, trial_routes, unplace_trial
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization import batch_align
from deadbymapper.localization.global_match import StartPoseGrid, outside_distance
from deadbymapper.localization.input_trace import InputTrace
from deadbymapper.localization.layout_learning import (
    _compose,
    _invert,
    _rigid_error,
    batch_trial,
    dequantize_logp,
    learn_map,
    quantize_logp,
)
from deadbymapper.localization.localizer import Localizer
from deadbymapper.localization.occupancy import Occupancy
from deadbymapper.localization.outline import OutlineFields
from deadbymapper.localization.track import (
    K_CONTROL,
    K_FWD,
    K_LEFT,
    K_RIGHT,
    K_SPRINT,
    TrackSamples,
    integrate,
    sample_trace,
)
from deadbymapper.localization.turn_scale import TurnScaleEstimator
from deadbymapper.sim.learning_sim import track_from_sim
from deadbymapper.sim.maps import azarov_like, strip_landmarks
from deadbymapper.sim.simulator import TrialPlan, run_gen_scenario, run_trial_scenario, run_wander_scenario
from deadbymapper.world.map_registry import MapRegistry

DPC = 0.05


def _samples(keys: list[int], yaw: list[int] | None = None, hz: float = 20.0) -> TrackSamples:
    n = len(keys)
    t = (np.arange(n) * 1000 / hz).astype(np.int64)
    return TrackSamples(t, np.asarray(yaw if yaw is not None else [0] * n, np.int64), np.asarray(keys, np.int64))


# =========================================================================== statuses in the route
def test_statuses_lock_crawl_and_break_the_route():
    run = K_FWD | K_SPRINT | K_CONTROL
    tr = _samples([run] * 200)  # 10 s holding W + sprint
    free = integrate(tr, DPC)
    assert free.length[-1] == pytest.approx(4.0 * 199 / 20, rel=1e-6)
    st = [(0.0, "healthy"), (2.0, "downed"), (4.0, "carried"), (6.0, "hooked"), (8.0, "injured")]
    r = integrate(tr, DPC, statuses=st)
    crawl = 0.5 * (0.7 + 1.05)
    # 2 s run + 2 s crawl + (carried: no route motion) + (hooked: locked) + 2 s run
    assert r.length[-1] == pytest.approx(4.0 * 2 + crawl * 2 + 4.0 * 1.95, abs=0.3)
    assert len(r.carries) == 1 and r.carries[0].seconds == pytest.approx(2.0, abs=0.06)
    assert r.carries[0].radius_m() == pytest.approx(3.68 * 2.0, abs=0.3)
    assert "carried" in r.gait and "locked" in r.gait and "crawl" in r.gait


def test_wiggling_while_carried_does_not_move_the_route():
    wiggle = [(K_LEFT if (i // 6) % 2 else K_RIGHT) | K_CONTROL for i in range(100)]
    r = integrate(_samples(wiggle), DPC, statuses=[(0.0, "carried")])
    assert r.length[-1] == 0.0 and r.carries and r.carries[0].i0 == 0


def test_recorded_flow_stops_motion_when_stuck_and_round_trips():
    run = K_FWD | K_SPRINT | K_CONTROL
    tr = _samples([run] * 100)
    tr.tp = np.array([100] * 50 + [10] * 50, dtype=np.uint8)  # the last 2.5 s: pushing into a wall
    r = integrate(tr, DPC)
    assert r.length[-1] == pytest.approx(4.0 * 50 / 20, rel=0.03)
    back = TrackSamples.from_json(json.loads(json.dumps(tr.to_json())))
    assert back.tp is not None and np.array_equal(back.tp, tr.tp)
    assert TrackSamples.from_json(_samples([run] * 3).to_json()).tp is None


# =========================================================================== turn scale from loop closures
def _loop_steps(k_true: float, n_laps: int = 1):
    """A 40 x 30 m rectangle walked with turns: (yaw deg at k=1, intent, dist) as the localizer sees it,
    where the TRUE heading turns k_true times the counted yaw."""
    steps = []
    yaw = 0.0
    for _ in range(n_laps):
        for side in (40.0, 30.0, 40.0, 30.0):
            for _ in range(int(side / 0.5)):
                steps.append((yaw, 0.0, 0.5))
            yaw += 90.0 / k_true  # the counts say 90/k: truly it turned 90
    return steps


def test_repairing_the_same_generator_twice_estimates_the_turn_scale():
    est = TurnScaleEstimator(0.15)
    est.repair()
    for yaw, intent, d in _loop_steps(1.12):
        est.step(yaw, intent, d)
    assert est.repair()  # back at the first generator: a closure
    assert est.mean() == pytest.approx(1.12, abs=0.03)
    assert est.std() < 0.08


def test_a_distant_repair_is_not_a_closure():
    est = TurnScaleEstimator(0.05)
    est.repair()
    for _ in range(200):
        est.step(0.0, 0.0, 0.5)  # 100 m straight away
    assert not est.repair()
    assert est.std() == pytest.approx(0.05, rel=0.2)


def test_uncalibrated_optical_flow_is_ignored_and_calibrated_flow_is_used():
    blind = TurnScaleEstimator(0.15)
    seen = TurnScaleEstimator(0.15, flow_gain=0.8)
    for _ in range(200):
        blind.flow(0.8 * 110.0, 100.0)
        seen.flow(0.8 * 110.0, 100.0)  # the sensor under-reads by 0.8; truly 1.1 x the count rate
    assert not blind.informed and blind.mean() == pytest.approx(1.0, abs=0.01)
    assert seen.informed and seen.mean() == pytest.approx(1.1, abs=0.02)


def test_a_carry_loosens_the_closure():
    est = TurnScaleEstimator(0.15)
    est.repair()
    for yaw, intent, d in _loop_steps(1.12):
        est.step(yaw, intent, d)
    est.add_break(30.0)  # carried up to 30 m in between: the loop says little
    est.repair()
    assert est.std() > 0.06


# =========================================================================== grid mechanics
def test_diffuse_spreads_mass_without_losing_it(arena):
    occ = Occupancy.from_map(strip_landmarks(arena))
    g = StartPoseGrid(occ)
    g.logp[:] = -40.0
    h = int(np.argmin((g.x0 - 48.0) ** 2 + (g.y0 - 48.0) ** 2))
    g.logp[h, 0] = 0.0
    g.diffuse(20.0)
    p = g.posterior()
    assert p.sum() == pytest.approx(1.0)
    d = np.hypot(g.x0 - 48.0, g.y0 - 48.0)
    assert float(p[d > 6.0].sum()) > 0.3  # spread out ...
    assert float(p[d < 25.0].sum()) > 0.8  # ... by about the carry radius
    assert float(p[:, 1:].sum()) < 1e-6  # psi untouched


def test_reanchor_snaps_targets_just_outside_walkable_space(arena):
    occ = Occupancy.from_map(strip_landmarks(arena))
    g = StartPoseGrid(occ)
    g.logp[:] = -40.0
    h = int(np.argmin((g.x0 - 48.0) ** 2 + (g.y0 - 48.0) ** 2))
    g.logp[h, 0] = 0.0  # psi = 0: route +y (down) maps to map +y
    edge = occ.rows * occ.res
    walk = edge - 0.6 - g.y0[h]  # end 0.6 m inside the outline: the cell centre may be outside
    g.reanchor((0.0, walk), walk)
    x, y, p, _ = g._support((0.0, walk))
    assert float(p[np.hypot(x - g.x0[h], y - (g.y0[h] + walk)) < 4.0].sum()) > 0.6  # not deleted, not reset


def test_exit_gate_fields_prefer_the_outline(arena):
    m = strip_landmarks(arena)
    occ = Occupancy.from_map(m)
    f = OutlineFields(m, occ)
    near = f.gate_here_particles(np.array([48.0]), np.array([2.0]))
    far = f.gate_here_particles(np.array([48.0]), np.array([48.0]))
    assert near[0] - far[0] > 2.5
    # a gate seen 10 m straight ahead while 10 m from the top wall, facing up
    on = f.gate_sighted_particles(np.array([48.0]), np.array([10.0]), np.array([0.0]), 0.0, 10.0)
    off = f.gate_sighted_particles(np.array([48.0]), np.array([30.0]), np.array([0.0]), 0.0, 10.0)
    assert on[0] - off[0] > 1.5


def test_turn_scale_bank_spans_an_unsettled_calibration_and_samples_each_scale(arena):
    from deadbymapper.localization.grid_feed import KBankFeeder

    occ = Occupancy.from_map(strip_landmarks(arena))
    assert len(KBankFeeder(occ, 1.0, 0.02).slices) == 1  # settled: one grid
    bank = KBankFeeder(occ, 1.0, 0.15)
    assert len(bank.slices) == 7 and bank.ks.min() == pytest.approx(0.7) and bank.ks.max() == pytest.approx(1.3)
    for _ in range(100):  # 50 m straight: queued work runs <= 2 slices per tick
        bank.step(0.0, 0.0, 0.5)
        bank.tick()
    bank.flush_all()
    assert all(f.pending == 0 for f in bank.slices)
    w = bank.weights()
    assert w.sum() == pytest.approx(1.0) and w.argmax() == 3  # straight line: no scale is preferred
    x, y, psi, k = bank.sample(500, np.random.default_rng(0))
    assert len(x) == 500 and set(np.round(k, 3)) <= set(np.round(bank.ks, 3))


# =========================================================================== localizer behaviour
def _run(m, events, *, dpc=DPC, rel_sigma=None, n=1500, seed=0):
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(
        clock, MapRegistry({m.id: m}), deg_per_count=dpc, deg_per_count_rel_sigma=rel_sigma, n_particles=n, seed=seed
    )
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


def test_a_carry_widens_the_outline_match_instead_of_forgetting_it():
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    res = run_trial_scenario(truth, seed=21, plan=TrialPlan(duration_s=150, carry_at_s=60), emit_preamble=False)
    loc, _ = _run(app, _preamble(app) + res.events)
    assert loc.feed is not None
    # the outline evidence from before the carry is still there: points keep counting from the start
    assert loc.feed.grid.n_points * 2.0 >= 0.9 * loc.feed.length
    assert any(isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.CARRIED for e in res.events)
    assert loc.turn.break_m > 0.0


def test_returning_to_a_generator_does_not_count_its_spot_evidence_twice():
    """One object observed twice is not two observations: with an UNLEARNED generator the double count
    made the outline grid confidently wrong (bench_global --spots 10: 23 % false LOCKED)."""
    from deadbymapper.localization.grid_feed import _Landmark

    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth).model_copy(
        update={
            "id": "sim.spots",
            "generators": [
                type(truth.generators[0])(id=f"learned_g{i}", pos_m=g.pos_m) for i, g in enumerate(truth.generators[:6])
            ],
        }
    )
    plan = TrialPlan(duration_s=200, interrupt_prob=1.0, return_prob=1.0)
    res = run_trial_scenario(truth, seed=8, plan=plan, emit_preamble=False)
    loc, _ = _run(app, _preamble(app) + res.events)
    n_landmarks = sum(1 for _, ev in loc.feed.slices[0].events if isinstance(ev, _Landmark))
    assert len(res.visited_gens) > len(set(res.visited_gens))  # the scenario did return
    assert n_landmarks <= len(set(res.visited_gens))


@pytest.mark.slow
def test_no_false_locked_with_an_unsettled_turn_rate():
    """The worst bug: LOCKED while wrong. A one-trial calibration (15 %) bends the route; the outline
    used to lock confidently wrong (bench_global --turn-sigma 0.15: 100 % false LOCKED before)."""
    reg = MapRegistry.load()
    app = strip_landmarks(reg.get("test_realm.test_arena"))
    for seed in (3000, 3007, 3013):
        e = float(np.clip(np.random.default_rng(seed + 77).normal(0.0, 0.15), -0.375, 0.375))
        res = run_wander_scenario(app, duration_s=150, seed=seed, deg_per_count_true=DPC)
        _loc, poses = _run(app, res.events, dpc=DPC * (1 + e), rel_sigma=0.15, n=2000, seed=seed)
        truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
        for p in poses:
            key = round(p.ts_ns / 1e9 * 60)
            if p.status == PoseStatus.LOCKED and key in truth:
                assert math.hypot(p.x - truth[key][0], p.y - truth[key][1]) <= 5.0


def test_an_exit_gate_interaction_moves_the_outline_posterior_to_the_edge(arena):
    truth = azarov_like(with_objects=True)
    app = strip_landmarks(truth)
    res = run_trial_scenario(truth, seed=4, plan=TrialPlan(duration_s=60, end_at_gate=True), emit_preamble=False)
    loc, _ = _run(app, _preamble(app) + res.events)
    g = loc.feed.grid
    x, y, p, _ = g._support(loc.feed.rel)
    f = loc.outline
    d = f._at(f.edge_in, x, y)
    assert float(np.sum(p[d < 5.0])) > 0.5  # most of the mass now stands near the wall


# =========================================================================== batch alignment
def test_batch_alignment_keeps_the_true_start_pose_plausible():
    m = azarov_like(with_structures=True)
    occ = Occupancy.from_map(m)
    res = run_wander_scenario(m, duration_s=120, seed=4001, deg_per_count_true=DPC)
    ticks = [e.ts_ns for e in res.events if isinstance(e, Tick)]
    samples = sample_trace(InputTrace.from_events(res.events), ticks[0], ticks[-1])
    route = integrate(samples, DPC)
    modes, _fixes, g, start_logp = batch_align.smooth(occ, outside_distance(occ), route, [])
    _t, tx, ty, th = res.truth[0]
    h = int(np.argmin((g.x0 - tx) ** 2 + (g.y0 - ty) ** 2))
    j = int(np.argmin(np.abs((g.psi - th + 180.0) % 360.0 - 180.0)))
    assert float(start_logp[h, j]) > -6.0  # the truth survives the whole-route smoothing
    assert modes


def test_quantized_start_posterior_round_trips():
    lp = -np.abs(np.random.default_rng(1).normal(0, 10, (50, 90)))
    back = dequantize_logp(quantize_logp(lp))
    ok = lp - lp.max() > -40
    assert np.max(np.abs(back[ok] - (lp - lp.max())[ok])) <= 0.5 / 6.0 + 1e-9


def test_loop_composition_helpers():
    T = (30.0, 5.0, -2.0)
    assert _rigid_error(_compose(T, _invert(T))) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert _rigid_error(_compose(T, T))[1] == pytest.approx(60.0)


def test_learning_never_trusts_a_lone_outline_only_trial(arena):
    app = strip_landmarks(arena)
    occ = Occupancy.from_map(app)
    res = run_gen_scenario(arena, n_visits=4, seed=5003, deg_per_count_true=DPC)
    tr = track_from_sim(res, DPC, "t")
    got = batch_trial(occ, tr.data)
    assert got is not None
    tr.data.batch, tr.data.start_logp = got
    out = learn_map(app, [tr.data])
    assert all(a.conf < 0.75 for a in out.alignments.values())
    assert not [c for c in out.candidates if c.trials >= 2]


# =========================================================================== placement backend
def _track_item(res, trial: int, map_id: str) -> dict:
    tr = track_from_sim(res, DPC, "x")
    return {
        "kind": "track",
        "trial": trial,
        "map_id": map_id,
        "duration_s": round(res.truth[-1][0], 1),
        "samples": tr.data.samples.to_json(),
        "stops": [{**s, "conf": 0.85, "source": "timeline"} for s in tr.data.stops],
        "statuses": [],
        "settings": "SurvivorMouseSensitivity=50|FieldOfView=95",
        "dpc_used": DPC,
        "dpc_source": "learned",
        "route_m": round(float(tr.length[-1]), 1),
    }


def test_placement_backend_lists_places_and_unplaces(tmp_path, arena):
    store = KnowledgeStore(tmp_path / "kb")
    registry = MapRegistry.load()
    sessions = ["2026-11-09_100000", "2026-11-10_100000"]
    for i, s in enumerate(sessions):
        res = run_gen_scenario(arena, n_visits=3, seed=7100 + i, deg_per_count_true=DPC)
        store.write_evidence("trial_tracks", s, 2, [_track_item(res, 0, arena.id)])
    # other authors' labels must survive; a round-one style shared alignment label is read too
    labels = store.root / "labels"
    labels.mkdir(parents=True)
    (labels / f"{sessions[0]}.vision.json").write_text(json.dumps([{"kind": "status", "t_ns": 1, "status": "hooked"}]))
    (labels / f"{sessions[0]}.json").write_text(
        json.dumps([{"kind": "alignment", "trial": 0, "x0": 10, "y0": 20, "psi_deg": 30}])
    )

    routes = trial_routes(store, registry)
    assert [r.session for r in routes] == sessions[::-1]  # newest first
    newest, oldest = routes
    assert newest.placed is None and oldest.placed == (10.0, 20.0, 30.0)
    assert newest.length_m > 20 and len(newest.route) >= 2 and newest.stops
    assert all(s.what == "generator" for s in newest.stops)

    place_trial(store, sessions[1], 0, 40.0, 50.0, 370.0)
    review = json.loads((labels / f"{sessions[1]}.{REVIEW_OWNER}.json").read_text())
    assert review[0]["kind"] == "alignment" and review[0]["psi_deg"] == pytest.approx(10.0)
    assert review[0]["dpc"] == pytest.approx(DPC)
    k = store.section("map_layout")["by_map"][arena.id]
    assert k["alignments"][f"{sessions[1]}#0"]["source"] == "manual"
    assert k["aligned"] == 2  # learned right away, both placements (shared + review label)
    assert k["generators"]
    assert trial_routes(store, registry)[0].placed == (40.0, 50.0, 10.0)
    # the review owner wins over the shared file for the same trial
    place_trial(store, sessions[0], 0, 11.0, 21.0, 31.0)
    assert trial_routes(store, registry)[1].placed == (11.0, 21.0, 31.0)
    unplace_trial(store, sessions[0], 0)
    assert trial_routes(store, registry)[1].placed == (10.0, 20.0, 30.0)  # back to the shared label
    unplace_trial(store, sessions[1], 0)
    assert trial_routes(store, registry)[0].placed is None
    assert (labels / f"{sessions[0]}.vision.json").exists()
    assert store.section("map_layout")["by_map"][arena.id]["aligned"] == 1


def test_a_placed_size_and_the_drawn_turn_rate_reach_the_learned_spots(tmp_path, arena):
    """The size the player gives the route shrinks the learned spots about the placement's origin, and the
    turn rate the page DREW the route with is the one saved - also when a placed route is placed again."""
    store = KnowledgeStore(tmp_path / "kb")
    registry = MapRegistry.load()
    sid = "2026-11-09_100000"
    res = run_gen_scenario(arena, n_visits=3, seed=7100, deg_per_count_true=DPC)
    store.write_evidence("trial_tracks", sid, 2, [_track_item(res, 0, arena.id)])

    def spots():
        gens = store.section("map_layout")["by_map"][arena.id]["generators"]
        return sorted((g["x"] - 40.0, g["y"] - 50.0) for g in gens)

    shown = trial_routes(store, registry)[0]
    assert shown.scale == 1.0 and shown.dpc == pytest.approx(DPC)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    full = spots()
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, scale=0.5, dpc=shown.dpc)
    half = spots()
    assert full and len(half) == len(full)
    for (fx, fy), (hx, hy) in zip(full, half, strict=True):
        assert (hx, hy) == pytest.approx((fx / 2, fy / 2), abs=0.1)
    again = trial_routes(store, registry)[0]
    assert again.scale == 0.5 and again.placed == (40.0, 50.0, 0.0)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, dpc=DPC * 1.1)
    assert trial_routes(store, registry)[0].dpc == pytest.approx(DPC * 1.1)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, scale=50.0)  # held to what the page offers
    assert trial_routes(store, registry)[0].scale == 2.0


def test_an_alignment_made_with_a_disproved_turn_rate_neither_shapes_nor_places_the_route(tmp_path, arena):
    """Thompson House on the laptop: aligned at 0.045 deg/count, learned since: 0.1324. The page drew the old
    shape - 358 x 271 m on a 112 x 112 m map (2026-12-15)."""
    registry = MapRegistry.load()
    res = run_gen_scenario(arena, n_visits=3, seed=7100, deg_per_count_true=DPC)
    sid = "2026-12-14_164517"
    for n, (factor, stale) in enumerate(((0.34, True), (1.5, True), (1.08, False))):
        store = KnowledgeStore(tmp_path / f"kb{n}")
        store.write_evidence("trial_tracks", sid, 2, [_track_item(res, 0, arena.id)])
        batch = {
            "kind": "batch", "trial": 0, "map_id": arena.id, "x0": 30.0, "y0": 40.0, "psi": 10.0,
            "conf": 0.56, "dpc": DPC * factor, "modes": [], "stops": [],
        }  # fmt: skip
        store.write_evidence("map_layout", sid, 3, [batch])
        route = trial_routes(store, registry)[0]
        assert route.dpc == pytest.approx(DPC if stale else DPC * factor)
        assert (route.suggestion is None) is stale
    # what the alignment itself corrected (k) is a measurement, not a disproved rate (review 10c)
    store.write_evidence("map_layout", sid, 3, [{**batch, "dpc": DPC * 0.6, "dpc_base": DPC * 0.95}])
    assert trial_routes(store, registry)[0].dpc == pytest.approx(DPC * 0.6)


def test_placement_suggestion_comes_from_the_batch_alignment(tmp_path, arena):
    store = KnowledgeStore(tmp_path / "kb")
    s = "2026-11-10_120000"
    res = run_gen_scenario(arena, n_visits=3, seed=7200, deg_per_count_true=DPC)
    store.write_evidence("trial_tracks", s, 2, [_track_item(res, 0, arena.id)])
    session_dir = tmp_path / "rec" / s
    session_dir.mkdir(parents=True)
    ln = MapLayoutLearner()
    ctx = LearnerContext(
        store, {"trial_tracks": store.evidence_doc("trial_tracks", s)["items"]}, store.evidence_dir(ln.name, s)
    )
    items = ln.extract(SessionData(session_dir), ctx)
    batch = [i for i in items if i["kind"] == "batch"]
    assert batch and (store.evidence_dir(ln.name, s) / "start_0.npz").exists()
    store.write_evidence(ln.name, s, ln.version, items)
    store.write_section(ln.name, ln.aggregate(store.evidence(ln.name), LearnerContext(store)))
    r = trial_routes(store, MapRegistry.load())[0]
    assert r.suggestion is not None and 0.0 <= r.suggestion_confidence <= 1.0
    assert r.placed is None and r.auto_placed == (r.suggestion_confidence >= 0.75)


# =========================================================================== digest manners
def _write_session(root: Path, name: str, events: list) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text("\n".join(json.dumps(to_record(e)) for e in events) + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"learn": True, "game_settings": {}}), encoding="utf-8")
    return d


def test_learners_declare_the_timeline_and_bumped_versions():
    assert TrialTracksLearner().requires == ("trial_timeline",) and TrialTracksLearner().version >= 2
    assert MouseYawLearner().requires == ("trial_timeline",) and MouseYawLearner().version >= 2
    assert MapLayoutLearner().version >= 2


def test_trial_tracks_uses_timeline_windows_statuses_and_flow(tmp_path, arena):
    res = run_gen_scenario(arena, n_visits=2, seed=12, deg_per_count_true=DPC)
    t_end = res.events[-1].ts_ns
    evs = [*res.events, *[MotionObserved(ts_ns=int(t), translating_prob=0.9) for t in np.linspace(1e9, t_end, 40)]]
    evs.sort(key=lambda e: e.ts_ns)
    d = _write_session(tmp_path / "rec", "s1", evs)
    timeline = [
        {
            "kind": "trial",
            "index": 0,
            "start_ns": int(1e9),
            "end_ns": max(int(t_end), int(47e9)),  # trial_tracks v3 skips trials under 45 s
            "role": "survivor",
            "map_id": arena.id,
        },
        {"kind": "status", "t_ns": int(5e9), "status": "injured"},
        {"kind": "status", "t_ns": int(9e9), "status": "carried"},
        {"kind": "status", "t_ns": int(12e9), "status": "hooked"},
    ]
    store = KnowledgeStore(tmp_path / "kb")
    items = TrialTracksLearner().extract(SessionData(d), LearnerContext(store, {"trial_timeline": timeline}))
    assert len(items) == 1
    it = items[0]
    assert it["start_ns"] == int(1e9) and [s["status"] for s in it["statuses"]] == ["injured", "carried", "hooked"]
    assert TrackSamples.from_json(it["samples"]).tp is not None


def test_extractions_yield_to_a_trial(tmp_path, arena):
    res = run_gen_scenario(arena, n_visits=2, seed=12, deg_per_count_true=DPC)
    d = _write_session(tmp_path / "rec", "s1", res.events)
    store = KnowledgeStore(tmp_path / "kb")
    long_trial = {"kind": "trial", "index": 0, "start_ns": 0, "end_ns": max(res.events[-1].ts_ns, int(47e9))}
    stop = LearnerContext(store, {"trial_timeline": [long_trial]}, should_stop=lambda: True)  # >= 45 s: extracted
    with pytest.raises(DigestInterrupted):
        TrialTracksLearner().extract(SessionData(d), stop)
    item = _track_item(res, 0, arena.id)
    ctx = LearnerContext(store, {"trial_tracks": [item]}, tmp_path / "side", should_stop=lambda: True)
    (tmp_path / "side").mkdir()
    with pytest.raises(DigestInterrupted):
        MapLayoutLearner().extract(SessionData(d), ctx)


def test_the_live_flow_gain_is_learned_from_recorded_motion_events(tmp_path):
    from deadbymapper.core.events import InputFocusChanged, MouseDelta
    from deadbymapper.learning.learners.mouse_yaw import learned_flow_gain, motion_flow_slope

    evs: list = [InputFocusChanged(ts_ns=0, camera_control=True)]
    for i in range(1, 400):
        t = int(i * 1e9 / 15)
        evs.append(MouseDelta(ts_ns=t - 1000, dx=60, dy=0))  # 900 counts/s = 45 deg/s at 0.05 deg/count
        evs.append(MotionObserved(ts_ns=t, translating_prob=0.1, yaw_rate_dps=0.8 * 45.0))
    d = _write_session(tmp_path / "rec", "s1", evs)
    got = motion_flow_slope(SessionData(d), InputTrace.from_events(evs), 0, int(30e9))
    assert got["motion_flow_dpc"] == pytest.approx(0.8 * DPC, rel=0.02)
    ev = [
        # two distinct trials whose camera owner (HUD status) was known: "settled" needs both (mouse_yaw v4)
        {
            "kind": "yaw_estimate",
            "settings": "a",
            "closure_deg_per_count": DPC,
            "closure_sigma": 0.0005,
            "camera_owner_known": True,
            "_session": "s1",
            "trial": 0,
            **got,
        },
        {
            "kind": "yaw_estimate",
            "settings": "a",
            "closure_deg_per_count": DPC,
            "closure_sigma": 0.0005,
            "camera_owner_known": True,
            "_session": "s2",
            "trial": 0,
            **got,
        },
    ]
    entry = aggregate_yaw(ev)["by_settings"]["a"]
    assert entry["settled"] and entry["motion_flow_gain"] == pytest.approx(0.8, rel=0.03)
    store = KnowledgeStore(tmp_path / "kb")
    store.write_section("mouse_yaw", {"by_settings": {"a": entry}})
    from deadbymapper.learning.learners import mouse_yaw as my

    key_settings = {k: v for k, v in zip(my.SETTINGS_KEYS, ("?", "?"), strict=True)}
    assert learned_flow_gain(store, key_settings) is None  # other settings key
    store.write_section("mouse_yaw", {"by_settings": {my.settings_key(key_settings): entry}})
    assert learned_flow_gain(store, key_settings) == pytest.approx(0.8, rel=0.03)


def test_mouse_yaw_takes_confident_route_turn_scales():
    ev = [
        {"kind": "yaw_estimate", "settings": "a", "flow_deg_per_count": 0.08, "flow_sigma": 0.01, "deg_per_count": 0.08}
    ]
    plain = aggregate_yaw(ev)["by_settings"]["a"]
    routed = aggregate_yaw(ev, route_estimates=[{"settings": "a", "dpc": 0.1, "sigma": 0.003}])["by_settings"]["a"]
    assert routed["route_trials"] == 1 and plain["route_trials"] == 0
    assert routed["deg_per_count"] > plain["deg_per_count"] + 0.01
