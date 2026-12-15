"""Learned localization: mouse-yaw self-calibration, durable tracks, map learning, outline-only lock.

Everything here runs on synthetic data (rendered rotating views, the simulator) - no real frames.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    InteractionKind,
    InteractionObserved,
    KeyEvent,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    MouseDelta,
    PoseEstimate,
    PoseStatus,
    Tick,
    to_record,
)
from deadbymapper.input.keymap import VK
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners.map_layout import MapLayoutLearner, learned_map
from deadbymapper.learning.learners.mouse_yaw import (
    MouseYawLearner,
    aggregate_yaw,
    learned_deg_per_count,
    learned_yaw,
    settings_key,
)
from deadbymapper.learning.learners.trial_tracks import TrialTracksLearner
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization import yaw_calibration as yc
from deadbymapper.localization.input_trace import InputTrace
from deadbymapper.localization.layout_learning import learn_layout, merge_learned
from deadbymapper.localization.localizer import Localizer
from deadbymapper.localization.track import TrackSamples, find_stops, integrate, sample_trace
from deadbymapper.sim.camera_views import CylinderScene
from deadbymapper.sim.learning_sim import track_from_sim
from deadbymapper.sim.maps import azarov_like, strip_landmarks
from deadbymapper.sim.simulator import run_gen_scenario, run_wander_scenario
from deadbymapper.world.map_registry import MapRegistry

DPC = 0.05


# =========================================================================== L1 mouse yaw
def _render_sequence(hfov: float, steps_deg: list[float], seed: int = 3) -> list[np.ndarray]:
    scene = CylinderScene(seed=seed, pano_w=2048, pano_h=512)
    yaw = 0.0
    out = [yc.prepare_gray(scene.render(yaw, hfov_deg=hfov, width=1280, height=720))]
    for s in steps_deg:
        yaw += s
        out.append(yc.prepare_gray(scene.render(yaw, hfov_deg=hfov, width=1280, height=720)))
    return out


@pytest.mark.parametrize("hfov", [95.0, 75.0])
def test_focal_length_and_yaw_scale_recovered_from_rotating_views(hfov):
    rng = np.random.default_rng(1)
    steps = list(rng.normal(0.0, 5.0, 40))
    frames = _render_sequence(hfov, steps)
    pairs = list(itertools.pairwise(frames))
    f, _trace = yc.solve_focal(pairs)
    assert f is not None
    assert yc.hfov_deg(f, yc.WORK_WIDTH) == pytest.approx(hfov, abs=1.5)
    maps = yc.cylindrical_maps(f, 640, 360)
    true_dpc = 0.0806
    counts = np.array(steps) / true_dpc
    d = []
    for (a, b), c in zip(pairs, counts, strict=True):
        prior = -math.radians(c * true_dpc * 1.15) * f  # a 15 % wrong prior only centres the search
        cs = yc.cyl_shift(yc.to_cylinder(a, maps), yc.to_cylinder(b, maps), maps.phi, prior_px=prior)
        d.append(-math.degrees(cs.shift / f))
    est = yc.ratio_slope(counts, np.array(d), min_abs_x=5.0)
    assert est == pytest.approx(true_dpc, rel=0.02)


def test_large_turns_are_measured_with_a_count_prior():
    frames = _render_sequence(95.0, [22.0, -25.0])  # far beyond one strip width per frame
    f = yc.focal_from_hfov(95.0, 640)
    maps = yc.cylindrical_maps(f, 640, 360)
    for (a, b), step in zip(itertools.pairwise(frames), [22.0, -25.0], strict=True):
        cs = yc.cyl_shift(
            yc.to_cylinder(a, maps), yc.to_cylinder(b, maps), maps.phi, prior_px=-math.radians(step * 0.9) * f
        )
        assert -math.degrees(cs.shift / f) == pytest.approx(step, abs=0.6)


def test_fov_axis_tells_horizontal_from_vertical():
    fh = yc.focal_from_hfov(95.0, 640)
    fv = 180.0 / math.tan(math.radians(47.5))
    assert yc.fov_axis(fh * 1.05, 640, 360, 95.0) == "horizontal"
    assert yc.fov_axis(fv * 0.97, 640, 360, 95.0) == "vertical"
    assert yc.fov_axis(fh * 1.6, 640, 360, 95.0) == ""


def test_360_closure_from_a_full_turn():
    true_dpc = 0.08
    steps = [6.0] * 70  # 420 degrees, one direction
    frames = _render_sequence(95.0, steps)
    maps = yc.cylindrical_maps(yc.focal_from_hfov(95.0, 640), 640, 360)
    descs = np.stack([yc.closure_descriptor(yc.to_cylinder(g, maps)) for g in frames])
    counts = np.concatenate([[0.0], np.cumsum(steps)]) / true_dpc
    c360 = yc.closure_from_turn(counts, descs)
    assert c360 is not None
    assert 360.0 / c360 == pytest.approx(true_dpc, rel=0.02)


def test_robust_slope_ignores_lever_point_outliers():
    rng = np.random.default_rng(0)
    x = rng.uniform(-300, 300, 400)
    y = 0.08 * x + rng.normal(0, 0.5, 400)
    x = np.concatenate([x, rng.uniform(200, 600, 80)])  # camera did not turn while counts arrived
    y = np.concatenate([y, np.zeros(80)])
    ls = float(np.sum(x * y) / np.sum(x * x))
    assert ls < 0.07  # least squares is dragged far down by the lever points
    assert yc.ratio_slope(x, y) == pytest.approx(0.08, rel=0.04)


def _yaw_item(settings: str, *, flow: float, closure: float | None = None, sigma: float = 0.004) -> dict:
    return {
        "kind": "yaw_estimate",
        "settings": settings,
        "deg_per_count": closure or flow,
        "flow_deg_per_count": flow,
        "flow_sigma": sigma,
        "closure_deg_per_count": closure,
        "closure_sigma": 0.0005 if closure else None,
        "hfov_deg": 95.0,
        "fov_axis": "horizontal",
        "latency_ms": 20.0,
    }


def test_mouse_yaw_aggregate_prefers_closure_learns_parallax_and_keys_by_settings(tmp_path):
    k50 = settings_key({"SurvivorMouseSensitivity": "50", "FieldOfView": "95"})
    k70 = settings_key({"SurvivorMouseSensitivity": "70", "FieldOfView": "95"})
    ev = [
        {**_yaw_item(k50, flow=0.072, closure=0.080), "_session": "a"},
        {**_yaw_item(k50, flow=0.073), "_session": "b"},  # flow only: corrected by the learned parallax 0.9
        {**_yaw_item(k70, flow=0.10), "_session": "c"},
    ]
    k = aggregate_yaw(ev)
    assert k["parallax_factor"] == pytest.approx(0.9, rel=1e-6)
    e50 = k["by_settings"][k50]
    assert e50["deg_per_count"] == pytest.approx(0.080, rel=0.02)
    assert e50["closure_trials"] == 1 and e50["trials"] == 2
    assert k["by_settings"][k70]["deg_per_count"] == pytest.approx(0.10 / 0.9, rel=0.02)
    store = KnowledgeStore(tmp_path / "kb")
    store.write_section("mouse_yaw", k)
    got = learned_yaw(store, {"SurvivorMouseSensitivity": "50", "FieldOfView": "95"})
    assert got is not None and got[0] == pytest.approx(0.080, rel=0.02)
    assert learned_deg_per_count(store, {"SurvivorMouseSensitivity": "99", "FieldOfView": "95"}) is None
    ln = MouseYawLearner()
    assert any("Mouse turn rate: learned from 2 trials" in line for line in ln.describe(k))
    assert 0.0 <= ln.level(k) <= 1.0
    assert isinstance(ln.evaluate(ev, k), dict)


def test_one_bad_measurement_cannot_take_over_the_learned_turn_rate(tmp_path):
    """2026-11-10: a 7.5 s trial fragment gave -0.0086 deg/count with a formal sigma of 0.0009; the
    weighted median followed it, the result (-0.012, "settled") was applied live and a whole trial's
    route became a 400 m drift on a 112 m map. The real numbers of that day, and two variations."""
    gs = {"SurvivorMouseSensitivity": "50", "FieldOfView": "95"}
    key = settings_key(gs)

    def flow(v: float, sigma: float, session: str) -> dict:
        return {**_yaw_item(key, flow=v, sigma=sigma), "_session": session}

    good = [
        flow(0.07855, 0.01038, "a"),
        {**_yaw_item(key, flow=0.0790, closure=0.10172), "closure_sigma": 0.00798, "_session": "b"},
        flow(0.07899, 0.01378, "b"),
        flow(0.08801, 0.01519, "d"),
    ]
    want = aggregate_yaw(good)["by_settings"][key]
    assert want["usable"] and 0.08 < want["deg_per_count"] < 0.11

    negative = aggregate_yaw([*good, flow(-0.00862, 0.00086, "c")])["by_settings"][key]
    assert negative["rejected"] == 1 and negative["usable"]
    assert negative["deg_per_count"] == pytest.approx(want["deg_per_count"], rel=0.02)
    assert negative["rel_sigma"] > 0

    # a positive but absurd one with a tiny sigma: an outlier against the others, and no lone decider
    tiny = aggregate_yaw([*good, flow(0.004, 0.00001, "c")])["by_settings"][key]
    assert tiny["rejected"] == 1 and tiny["deg_per_count"] == pytest.approx(want["deg_per_count"], rel=0.02)
    # two measurements that disagree: neither wins by its claimed precision alone
    two = aggregate_yaw([flow(0.080, 0.012, "a"), flow(0.160, 0.00001, "b")])["by_settings"][key]
    assert not two["settled"]

    # knowledge an older build wrote must never be handed out either
    store = KnowledgeStore(tmp_path / "kb")
    bad = {"deg_per_count": -0.01188, "rel_sigma": -8.4, "settled": True, "usable": True, "motion_flow_gain": -5.77}
    store.write_section("mouse_yaw", {"by_settings": {key: bad}})
    assert learned_yaw(store, gs) is None and learned_deg_per_count(store, gs) is None
    from deadbymapper.learning.learners.mouse_yaw import learned_flow_gain

    assert learned_flow_gain(store, gs) is None


def test_uncertain_yaw_is_not_usable_and_flow_without_parallax_is_inflated():
    key = settings_key({})
    k = aggregate_yaw([{**_yaw_item(key, flow=0.08, sigma=0.03), "_session": "a"}])
    e = k["by_settings"][key]
    assert not e["usable"] and not e["settled"]
    k2 = aggregate_yaw([{**_yaw_item(key, flow=0.08, sigma=0.001), "_session": "a"}])
    assert k2["by_settings"][key]["rel_sigma"] >= 0.07  # unknown parallax bias is part of the uncertainty


def test_learned_rel_sigma_widens_the_yaw_scale_prior(registry):
    loc = Localizer(ManualClock(), registry, deg_per_count=0.08, deg_per_count_rel_sigma=0.15, n_particles=100)
    assert loc.cfg.yaw_scale_init_sigma == pytest.approx(0.15)
    assert loc.cfg.yaw_scale_min <= 0.55 and loc.cfg.yaw_scale_max >= 1.45


# =========================================================================== L3 tracks
def test_track_integration_matches_the_live_breadcrumb_and_reintegrates(registry, arena):
    res = run_gen_scenario(arena, n_visits=2, seed=11, deg_per_count_true=DPC, emit_preamble=False)
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, registry, deg_per_count=DPC, n_particles=200, seed=1, require_match_state=False)
    loc.attach(bus)
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    ticks = [e.ts_ns for e in res.events if isinstance(e, Tick)]
    samples = sample_trace(InputTrace.from_events(res.events), ticks[0], ticks[-1])
    route = integrate(samples, DPC)
    assert math.hypot(route.x[-1] - loc.rel_x, route.y[-1] - loc.rel_y) < 0.03 * loc.rel_len + 0.5
    assert route.length[-1] == pytest.approx(loc.rel_len, rel=0.03)
    # truth-relative check: the route is the true path rotated by the unknown start heading
    t0x, t0y = res.truth[0][1], res.truth[0][2]
    true_d = math.hypot(res.truth[-1][1] - t0x, res.truth[-1][2] - t0y)
    assert math.hypot(route.x[-1], route.y[-1]) == pytest.approx(true_d, abs=0.05 * route.length[-1] + 1.0)
    # durable form round-trips, and a better calibration re-integrates to a rotated-scaled route
    again = TrackSamples.from_json(json.loads(json.dumps(samples.to_json())))
    assert np.array_equal(again.yaw, samples.yaw) and np.array_equal(again.keys, samples.keys)
    r2 = integrate(again, DPC * 1.1)
    assert r2.length[-1] == pytest.approx(route.length[-1], rel=1e-6)
    assert math.hypot(r2.x[-1] - route.x[-1], r2.y[-1] - route.y[-1]) > 1.0
    stops = find_stops(samples)
    assert len(stops) >= 2  # the two repairs


def _write_session(root: Path, name: str, events: list, settings: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text("\n".join(json.dumps(to_record(e)) for e in events) + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"learn": True, "game_settings": settings or {}}), encoding="utf-8")
    return d


def test_trial_tracks_learner_extracts_routes_and_input_only_stops(tmp_path, arena):
    res = run_gen_scenario(arena, n_visits=2, seed=12, deg_per_count_true=DPC)
    # the sim repairs while looking around without interact held: emulate holding M1 during repairs
    from deadbymapper.core.events import MouseButton

    evs = []
    for e in res.events:
        evs.append(e)
        if isinstance(e, InteractionObserved) and e.kind == InteractionKind.GENERATOR:
            evs.append(MouseButton(ts_ns=e.ts_ns, button="left", down=e.active))
    # trial_tracks v3 skips trials under 45 s: the player walks on until 47 s (ends the last stop) before the end
    from deadbymapper.core.events import KeyEvent
    from deadbymapper.input.keymap import VK

    t_last = evs[-1].ts_ns
    if t_last < int(47e9):
        evs.append(KeyEvent(ts_ns=t_last + int(0.5e9), vk=VK["W"], down=True))
        evs.append(KeyEvent(ts_ns=int(47e9), vk=VK["W"], down=False))
    evs.append(MatchStateChanged(ts_ns=max(t_last, int(47e9)) + 1, state=MatchState.POST_MATCH))
    d = _write_session(tmp_path / "rec", "s1", evs, {"SurvivorMouseSensitivity": "50", "FieldOfView": "95"})
    store = KnowledgeStore(tmp_path / "kb")
    ln = TrialTracksLearner()
    items = ln.extract(SessionData(d), LearnerContext(store))
    assert len(items) == 1
    it = items[0]
    # nothing learned, no mouse_yaw evidence: the shipped seed for these settings, never the placeholder
    assert it["map_id"] == arena.id and it["dpc_source"] == "seed"
    assert it["dpc_used"] == pytest.approx(0.109, abs=0.001)
    inter = [s for s in it["stops"] if s["what"] == "interact?"]
    assert len(inter) == 2
    assert TrackSamples.from_json(it["samples"]).t_ms.size > 100
    store.write_evidence("trial_tracks", "s1", 1, items)
    k = ln.aggregate(store.evidence("trial_tracks"), LearnerContext(store))
    assert k["trials"] == 1 and ln.describe(k)


def test_new_learners_are_discovered():
    names = {ln.name for ln in all_learners()}
    assert {"mouse_yaw", "trial_tracks", "map_layout"} <= names
    ml = MapLayoutLearner()
    assert ml.requires == ("trial_tracks",) and not ml.needs_media


# =========================================================================== L4 map learning
def _learn(arena_map, n: int, first_seed: int = 5000, placed: int = 2):
    """``placed`` trials carry the player's after-trial alignment label; the rest align automatically."""
    tracks = []
    for i, seed in enumerate(range(first_seed, first_seed + n)):
        rng = np.random.default_rng(seed)
        e_yaw, e_speed = rng.uniform(-0.01, 0.01, 2)
        res = run_gen_scenario(arena_map, n_visits=4, seed=seed, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed))
        tracks.append(track_from_sim(res, DPC * (1 + e_yaw), f"t{seed}", placed_by_player=rng if i < placed else None))
    return learn_layout(strip_landmarks(arena_map), tracks)


def _good_spots(cands, arena_map, min_trials=2) -> tuple[int, int]:
    true = np.array([g.pos_m for g in arena_map.generators])
    good = bad = 0
    for c in cands:
        if c.trials < min_trials:
            continue
        if float(np.min(np.hypot(true[:, 0] - c.x, true[:, 1] - c.y))) <= 4.0:
            good += 1
        else:
            bad += 1
    return good, bad


@pytest.mark.slow
def test_more_trials_learn_more_generator_spots(arena):
    g_few, _b_few = _good_spots(_learn(arena, 3).candidates, arena)
    g_many, b_many = _good_spots(_learn(arena, 10).candidates, arena)
    assert g_many > g_few
    assert b_many <= max(1, g_many // 3)  # wrong spots stay rare


def test_outline_alone_never_claims_a_confident_single_trial_alignment(arena):
    """Honesty: one short trial against the outline must not come back confidently aligned."""
    out = _learn(arena, 1, first_seed=5003, placed=0)
    assert all(a.conf < 0.45 for a in out.alignments.values())
    assert not [c for c in out.candidates if c.trials >= 2]


def test_merge_learned_adds_only_multi_trial_spots_and_keeps_authored(arena):
    base = strip_landmarks(arena)
    learned = [
        {"kind": "generator", "x": 42.0, "y": 30.0, "sigma": 1.2, "visits": 3, "trials": 3},
        {"kind": "generator", "x": 70.0, "y": 60.0, "sigma": 2.0, "visits": 1, "trials": 1},
        {"kind": "exit_gate", "x": 24.0, "y": 1.0, "sigma": 2.0, "visits": 2, "trials": 2},
    ]
    m = merge_learned(base, learned)
    assert [g.pos_m for g in m.generators] == [(42.0, 30.0)]
    assert m.generators[0].sigma_m >= 1.5 and len(m.exit_gates) == 1
    m2 = merge_learned(arena, learned)  # authored candidate at (42, 30) wins
    assert len(m2.generators) == len(arena.generators)


def test_learned_map_reads_the_store(tmp_path, arena):
    store = KnowledgeStore(tmp_path / "kb")
    base = strip_landmarks(arena)
    store.write_section(
        "map_layout",
        {
            "by_map": {
                base.id: {
                    "generators": [{"kind": "generator", "x": 10.0, "y": 46.0, "sigma": 2.0, "visits": 4, "trials": 2}]
                }
            }
        },
    )
    assert len(learned_map(store, base).generators) == 1
    assert learned_map(store, arena) is arena


# =========================================================================== L5 locating without touching anything
def _run(m, res, *, n=3000, seed=0, dpc=DPC):
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=dpc, n_particles=n, seed=seed)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    return loc, poses


def test_perceived_repair_drives_the_same_landmark_fix_as_a_hotkey(registry, arena):
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, registry, deg_per_count=DPC, n_particles=1000, seed=3, require_match_state=False)
    loc.attach(bus)
    loc.set_map(arena.id)
    calls: list[float] = []
    real = loc._landmark_fix
    loc._landmark_fix = lambda lm, conf: (calls.append(conf), real(lm, conf))  # type: ignore[method-assign]
    bus.publish(Tick(ts_ns=0))
    bus.publish(InteractionObserved(ts_ns=1, kind=InteractionKind.GENERATOR, active=True, confidence=0.8))
    assert calls == [0.8] and loc.pf is not None and loc.current_pose().status != PoseStatus.NO_FIX


def test_learned_spots_take_the_grid_path_with_an_unknown_spot_component(arena):
    """Learned spots are incomplete: a repair at an unlearned generator must not collapse the estimate
    onto a learned one (that produced 100 % false LOCKED before this path existed)."""
    learned = [
        {"kind": "generator", "x": g.pos_m[0], "y": g.pos_m[1], "sigma": 2.0, "visits": 2, "trials": 2}
        for g in arena.generators[:3]
    ]
    m = merge_learned(strip_landmarks(arena), learned).model_copy(update={"id": "test_realm.learned3"})
    loc = Localizer(
        ManualClock(), MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=500, seed=1, require_match_state=False
    )
    loc.set_map(m.id)
    assert loc.learned_candidates and loc.grid is not None
    assert loc.p_unknown == pytest.approx(1.0 - 3 / 14)


def test_maps_with_landmarks_keep_the_landmark_path(registry, arena):
    loc = Localizer(ManualClock(), registry, deg_per_count=DPC, n_particles=500, seed=1, require_match_state=False)
    loc.set_map(arena.id)
    assert loc.grid is None and loc.status == PoseStatus.NO_FIX


def test_outline_only_map_matches_globally_from_the_first_step():
    """No waiting for a landmark: the exhaustive start-pose grid scores every walked metre. While no
    place stands out the honest output is the relative breadcrumb (NO_FIX); the particle filter is
    only created at the hand-over."""
    m = azarov_like(with_structures=True)
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=1000, seed=1)
    loc.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    bus.publish(MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO))
    bus.publish(Tick(ts_ns=0))
    bus.publish(KeyEvent(ts_ns=1, vk=VK["W"], down=True))
    bus.publish(KeyEvent(ts_ns=1, vk=VK["LSHIFT"], down=True))
    bus.publish(MouseDelta(ts_ns=1, dx=10, dy=0))
    for i in range(1, 180):  # 3 s running = 12 m
        bus.publish(Tick(ts_ns=int(i * 1e9 / 60)))
    p = loc.current_pose()
    assert loc.grid is not None and loc.grid.n_points >= 5
    assert loc.pf is None
    assert p.status in (PoseStatus.NO_FIX, PoseStatus.SEARCHING)
    assert p.status != PoseStatus.NO_FIX or p.relative


def test_an_estimate_is_shown_from_the_first_generator_and_stays_put():
    """The player asked for it (2026-11-10): no dot for most of a trial is worse than a rough one. Once a
    generator has been started the best placement is always shown - as SEARCHING (the pane says
    ESTIMATE), with a wide halo while it is weak, never LOCKED - and it does not hop between placements
    of similar weight."""
    from deadbymapper.core.events import InteractionKind, InteractionObserved
    from deadbymapper.localization import localizer as lz

    m = azarov_like(with_structures=True)
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=1000, seed=1)
    loc.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    bus.publish(MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO))
    bus.publish(Tick(ts_ns=0))
    bus.publish(KeyEvent(ts_ns=1, vk=VK["W"], down=True))
    bus.publish(KeyEvent(ts_ns=1, vk=VK["LSHIFT"], down=True))

    def run(t0_s: float, t1_s: float) -> None:
        for i in range(int(t0_s * 60) + 1, int(t1_s * 60) + 1):
            bus.publish(Tick(ts_ns=int(i * 1e9 / 60)))

    run(0.0, 3.0)  # 12 m: nothing stands out on this outline
    before = loc.current_pose()
    assert before.status == PoseStatus.NO_FIX and before.relative

    bus.publish(InteractionObserved(ts_ns=int(3.0e9), kind=InteractionKind.GENERATOR, active=True, confidence=1.0))
    p = loc.current_pose()
    assert p.status == PoseStatus.SEARCHING and not p.relative  # at once, not at the next read-out
    assert p.psi_deg is not None and p.rel_xy is not None  # a placement: finds and route can be drawn
    assert p.confidence < 0.5 and 10.0 < p.sigma_m <= lz.EST_SIGMA_MAX_M  # weak = wide halo, honestly
    assert loc.pf is None  # an estimate is not a confirmation

    # standing at the generator and then walking on: the shown placement only moves with the player
    bus.publish(KeyEvent(ts_ns=int(3.0e9) + 1, vk=VK["W"], down=False))
    run(3.0, 5.0)
    still = loc.current_pose()
    assert still.status == PoseStatus.SEARCHING
    assert math.hypot(still.x - p.x, still.y - p.y) < 1.0
    psi0, x0, y0 = loc._est
    # the repair ends and the player walks on: the same placement, the dot moves as the player does
    bus.publish(InteractionObserved(ts_ns=int(5.0e9), kind=InteractionKind.GENERATOR, active=False, confidence=1.0))
    bus.publish(KeyEvent(ts_ns=int(5.0e9) + 1, vk=VK["W"], down=True))
    run(5.0, 6.0)  # 4 m further
    moved = loc.current_pose()
    assert moved.status == PoseStatus.SEARCHING and loc._est is not None
    if abs(loc._est[0] - psi0) < 1e-6:  # still the same placement (nothing else became 1.5x as heavy in 4 m)
        assert math.hypot(loc._est[1] - x0, loc._est[2] - y0) < 1.0  # it follows its own cluster, no more
        assert 3.0 < math.hypot(moved.x - still.x, moved.y - still.y) < 5.0


def test_the_shown_placement_changes_only_for_a_clearly_heavier_one():
    from deadbymapper.localization import localizer as lz
    from deadbymapper.localization.global_match import Mode

    m = azarov_like(with_structures=True)
    loc = Localizer(ManualClock(), MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=200, seed=1)
    bus = EventBus(synchronous=True)
    loc.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    bus.publish(MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO))
    assert loc.feed is not None

    def shown(modes: list[Mode]) -> Mode:
        loc._est_fresh = True  # as after a new grid read-out
        return loc._shown_mode(modes)

    a = Mode(30.0, 30.0, 0.0, 0.04, 3.0)
    b = Mode(90.0, 80.0, 90.0, 0.05, 3.0)
    assert shown([b, a]) is b  # nothing shown yet: the heaviest
    b2 = Mode(90.5, 80.5, 92.0, 0.05, 3.0)  # the same placement at the next read-out
    heavier = Mode(30.0, 30.0, 0.0, 0.05 * lz.EST_SWITCH_RATIO * 0.9, 3.0)
    assert shown([heavier, b2]) is b2  # 1.35x its mass is not enough to make the dot jump
    turned = Mode(90.0, 80.0, 180.0, 0.06, 3.0)  # the same spot but the map turned round: another placement
    assert shown([turned, b2]) is b2
    much = Mode(30.0, 30.0, 0.0, 0.05 * lz.EST_SWITCH_RATIO * 1.2, 3.0)
    assert shown([much, b2]) is much  # 1.8x is
    assert shown([much, b2]) is much  # ... and now that one is kept
    # between read-outs nothing is reconsidered (and no mass look-up is paid): the shown one just moves along
    far_heavier = Mode(90.0, 80.0, 90.0, 0.9, 3.0)
    between = loc._shown_mode([far_heavier, much])
    assert (between.x, between.y, between.psi_deg, between.mass) == (much.x, much.y, much.psi_deg, much.mass)


@pytest.mark.slow
def test_symmetric_outline_never_locks_and_shows_the_mirror_hypothesis():
    m = azarov_like()  # mirror + 180-degree symmetric: the outline cannot decide
    res = run_wander_scenario(m, duration_s=120.0, seed=21, deg_per_count_true=DPC)
    loc, poses = _run(m, res)
    assert poses and not any(p.status == PoseStatus.LOCKED for p in poses)
    late = [p for p in poses if p.ts_ns > 60e9]
    assert max(len(p.hypotheses) for p in late) >= 2


@pytest.mark.slow
def test_outline_grid_never_discards_the_truth_and_never_locks_wrong():
    m = azarov_like(with_structures=True)
    res = run_wander_scenario(m, duration_s=150.0, seed=23, deg_per_count_true=DPC, run_speed=4.0 * 1.02)
    loc, poses = _run(m, res, dpc=DPC * 0.985)  # 1.5 % yaw-scale and 2 % speed error
    truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
    for p in poses:
        k = round(p.ts_ns / 1e9 * 60)
        if p.status == PoseStatus.LOCKED and k in truth:
            assert math.hypot(p.x - truth[k][0], p.y - truth[k][1]) <= 5.0
    g = loc.grid
    assert g is not None and g.n_points > 100
    # the true current pose is still among the plausible hypotheses (within 5 nats of the best)
    t_end, tx, ty, cam = res.truth[-1]
    psi_true = (cam - loc.input.snapshot().yaw_counts * loc.dpc) % 360.0
    x, y = g.map_points((loc.rel_x, loc.rel_y))
    k = int(round(psi_true / (g.psi[1] - g.psi[0]))) % g.psi.size
    near = np.hypot(x[:, k] - tx, y[:, k] - ty) <= 4.0
    assert near.any() and float(np.max(g.logp[near, k])) >= -5.0


def test_a_sessions_routes_use_its_own_closures_before_anything_carried(tmp_path):
    """The owner's first laptop trials were integrated with the placeholder (0.04; the truth was 0.132):
    nothing was learned for those settings and mouse_yaw ran after trial_tracks. Now mouse_yaw runs first
    (``uses``) and the session's own picture closures decide; flow-only evidence is second choice."""
    from types import SimpleNamespace

    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners import trial_tracks as tt
    from deadbymapper.learning.store import KnowledgeStore

    def S():
        return sess

    sess = SimpleNamespace(id="s1", game_settings={"SurvivorMouseSensitivity": "50", "FieldOfView": "87"})

    assert "mouse_yaw" in tt.TrialTracksLearner.uses and tt.TrialTracksLearner.version >= 4
    store = KnowledgeStore(tmp_path / "kb")
    ctx = LearnerContext(store)
    dpc, src = tt._session_dpc(S(), ctx)  # nothing known here: the seed carried to FOV 87
    assert src == "seed" and 0.10 < dpc < 0.11
    flow = {"kind": "yaw_estimate", "deg_per_count": 0.0972, "closure_deg_per_count": None}
    store.write_evidence("mouse_yaw", "s1", 5, [flow])
    assert tt._session_dpc(S(), ctx) == (pytest.approx(0.0972), "this_session")
    closed = {"kind": "yaw_estimate", "deg_per_count": 0.1324, "closure_deg_per_count": 0.1324}
    store.write_evidence("mouse_yaw", "s1", 5, [flow, closed])
    assert tt._session_dpc(S(), ctx) == (pytest.approx(0.1324), "this_session")  # not the median with the flow
    sess.game_settings = {}  # no config was read and nothing measured: only then the placeholder
    store.write_evidence("mouse_yaw", "s1", 5, [])
    assert tt._session_dpc(S(), ctx) == (tt.PLACEHOLDER_DPC, "placeholder")
