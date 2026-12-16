"""Moving single generators of a placed route: the path bends to them, and they teach the map."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from deadbymapper.learning.placement import REVIEW_OWNER, place_trial, trial_routes, unplace_trial
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization.route_bend import Bend, Pin, apply_leg, pins_from
from deadbymapper.world.map_registry import MapRegistry
from test_positioning2 import DPC, _track_item, run_gen_scenario

PLACED = (10.0, 20.0, 30.0, 1.1)


def square(stops=((10.0, "generator"), (20.0, "generator"), (30.0, "generator")), placement=PLACED, pins=()):
    """40 s at 1 m/s round a 10 m square: a corner every 10 s."""
    t = np.arange(0.0, 40.01, 0.5)
    c = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], dtype=float)
    x, y = np.interp(t, np.arange(5) * 10.0, c[:, 0]), np.interp(t, np.arange(5) * 10.0, c[:, 1])
    return t, Bend(t, x, y, t.copy(), stops, placement, pins), x, y


def test_without_a_moved_stop_the_route_is_the_placement():
    t, b, x, y = square()
    assert len(b.legs) == 1 and not b.legs[0].changed
    r, s = math.radians(30.0), 1.1
    want = np.stack([s * (math.cos(r) * x - math.sin(r) * y) + 10, s * (math.sin(r) * x + math.cos(r) * y) + 20], 1)
    assert np.allclose(b.points(np.stack([x, y], 1), t), want)


def test_moving_one_generator_changes_only_the_path_to_its_neighbours():
    _, before, _, _ = square()
    t, b, x, y = square(pins=[Pin(20.0, "generator", 60.0, 5.0)])
    assert b.at(20.0) == pytest.approx((60.0, 5.0))
    for s in (10.0, 30.0):  # the stops on either side stay
        assert b.at(s) == pytest.approx(before.at(s))
    pts, old = b.points(np.stack([x, y], 1), t), before.points(np.stack([x, y], 1), t)
    same = np.hypot(*(pts - old).T) < 1e-9
    assert same[(t <= 10) | (t >= 30)].all() and not same[(t > 10.5) & (t < 29.5)].any()
    assert np.hypot(*np.diff(pts, axis=0).T).max() < 8.0  # connected everywhere: no jump at a stop


def test_the_first_and_last_stretch_go_with_their_generator_unturned():
    _, before, _, _ = square()
    _, b, _, _ = square(pins=[Pin(10.0, "generator", 0.0, 0.0)])
    d = np.subtract(b.at(10.0), before.at(10.0))
    assert np.subtract(b.at(0.0), before.at(0.0)) == pytest.approx(d)
    assert b.at(35.0) == pytest.approx(before.at(35.0))


def test_two_moved_generators_turn_the_path_between_them_with_them():
    """The true path was the recorded one turned by 50 degrees: with both ends right, so is all between."""
    t, before, _, _ = square()
    r = math.radians(50.0)
    px, py = before.at(10.0)

    def true(s):
        qx, qy = np.subtract(before.at(s), (px, py))
        return px + math.cos(r) * qx - math.sin(r) * qy, py + math.sin(r) * qx + math.cos(r) * qy

    stops = ((10.0, "generator"), (25.0, "generator"))
    _, b, _, _ = square(stops, pins=[Pin(10.0, "generator", px, py), Pin(25.0, "generator", *true(25.0))])
    assert b.legs[1].turn == pytest.approx(50.0) and b.legs[1].stretch == pytest.approx(1.0)
    for s in (12.0, 17.0, 20.0, 24.0):
        assert b.at(s) == pytest.approx(true(s))


def test_a_loop_back_to_the_same_place_never_explodes():
    """A path that ends where it began has no direction to compare: the move is spread along it."""
    t, b, x, y = square(((0.5, "generator"), (39.5, "generator")), pins=[Pin(39.5, "generator", 40.0, 60.0)])
    pts = b.points(np.stack([x, y], 1), t)
    assert b.at(39.5) == pytest.approx((40.0, 60.0))
    assert np.hypot(*np.diff(pts, axis=0).T).max() < 3.0
    assert np.isfinite(pts).all()


def test_stops_without_a_step_between_them_move_together():
    stops = ((10.0, "generator"), (10.8, "generator"), (30.0, "generator"))
    _, b, _, _ = square(stops, pins=[Pin(10.8, "generator", 50.0, 50.0)])
    assert len(b.knots) == 2 and b.at(10.0) == pytest.approx((50.0, 50.0))


def test_one_by_one_and_all_at_once_and_the_page_agree():
    t, b, x, y = square(pins=[Pin(10.0, "generator", 5, 60), Pin(30.0, "generator", 33, 20)])
    many = b.points(np.stack([x, y], 1), t)
    for k in range(0, len(t), 7):
        assert b.point(x[k], y[k], t[k]) == pytest.approx(tuple(many[k]))
        assert apply_leg(b.leg_at(t[k]), x[k], y[k], t[k]) == pytest.approx(tuple(many[k]))


def test_pins_are_read_defensively():
    good = {"t": 12.0, "what": "generator", "x": 1, "y": 2}
    nan = {**good, "x": float("nan")}
    assert pins_from([good, None, {"t": 1}, nan, {**good, "what": "hook", "t": 3}, "x"]) == (
        Pin(12.0, "generator", 1, 2),
    )
    assert pins_from([good, {**good, "x": 9}]) == (Pin(12.0, "generator", 9.0, 2.0),)  # the last word wins
    assert pins_from(None) == ()
    _, b, _, _ = square(pins=[Pin(15.0, "generator", 0, 0), Pin(20.0, "exit_gate", 0, 0)])
    assert b.used == () and len(b.legs) == 1  # no such stop in the trial: they say nothing


def test_a_moved_generator_is_saved_and_becomes_the_spot(tmp_path):
    registry = MapRegistry.load()
    arena = registry.get("test_realm.test_arena")
    store = KnowledgeStore(tmp_path / "kb")
    sid = "2026-11-09_100000"
    res = run_gen_scenario(arena, n_visits=3, seed=7100, deg_per_count_true=DPC)
    item = _track_item(res, 0, arena.id)
    store.write_evidence("trial_tracks", sid, 2, [item])
    gens = [s for s in item["stops"] if s["what"] == "generator"]
    assert len(gens) >= 2
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    before = store.section("map_layout")["by_map"][arena.id]["generators"]
    pin = Pin(float(gens[1]["t0_s"]), "generator", 71.0, 13.0)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, pins=[pin])
    after = store.section("map_layout")["by_map"][arena.id]["generators"]
    hit = [g for g in after if math.hypot(g["x"] - 71.0, g["y"] - 13.0) < 0.1]
    assert len(hit) == 1 and hit[0]["weight"] == pytest.approx(1.0)
    assert not any(math.hypot(g["x"] - 71.0, g["y"] - 13.0) < 5 for g in before)
    # the stops nobody touched, beside one that was far off, say next to nothing now
    assert max(g["weight"] for g in before) > 0.5
    assert all(g["weight"] < 0.1 for g in after if g is not hit[0])
    route = trial_routes(store, registry)[0]
    assert route.pins == (pin,) and route.on_map and route.placed == (40.0, 50.0, 0.0)
    label = json.loads((store.root / "labels" / f"{sid}.{REVIEW_OWNER}.json").read_text())
    assert label[0]["pins"] == [pin.to_json()]
    unplace_trial(store, sid, 0)
    route = trial_routes(store, registry)[0]
    assert route.pins == () and route.on_map is None


def _two_trials(tmp_path, map_id=None):
    """One recorded trial, stored as two sessions (the same routes, so two placements can agree)."""
    registry = MapRegistry.load()
    arena = registry.get("test_realm.test_arena")
    store = KnowledgeStore(tmp_path / "kb")
    res = run_gen_scenario(arena, n_visits=3, seed=7100, deg_per_count_true=DPC)
    sids = ("2026-11-09_100000", "2026-11-09_110000")
    for sid in sids:
        item = _track_item(res, 0, map_id or arena.id)
        store.write_evidence("trial_tracks", sid, 2, [item])
    gens = [float(s["t0_s"]) for s in item["stops"] if s["what"] == "generator"]
    return registry, store, sids, gens, map_id or arena.id


def test_a_moved_stop_that_is_no_stop_any_more_neither_blocks_saving_nor_empties_the_map(tmp_path):
    """The trial was analysed again and its stops shifted: saving raised, and the digest dropped every learned spot
    of the map (review 12)."""
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners.map_layout import MapLayoutLearner

    registry, store, (sid, _), gens, map_id = _two_trials(tmp_path)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    plain = store.section("map_layout")["by_map"][map_id]["generators"]
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, pins=[Pin(gens[1] + 5.0, "generator", 71.0, 13.0)])
    assert store.section("map_layout")["by_map"][map_id]["generators"] == plain  # it says nothing
    built = MapLayoutLearner().aggregate([], LearnerContext(store))["by_map"]
    assert built[map_id]["generators"] == plain
    route = trial_routes(store, registry)[-1]
    assert route.session == sid and route.pins == () and route.on_map is None and route.lost_pins == 1


def test_one_odd_trial_never_empties_what_was_known_of_a_map(tmp_path, monkeypatch):
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners import map_layout as ml

    _registry, store, (sid, _), _gens, map_id = _two_trials(tmp_path)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    known = store.section("map_layout")["by_map"][map_id]
    assert known["generators"]

    def breaks(*_a, **_k):
        raise ValueError("odd trial")

    monkeypatch.setattr(ml, "layout_entry", breaks)
    kept = ml.MapLayoutLearner().aggregate([], LearnerContext(store))["by_map"][map_id]
    assert kept == {**known, "stale": True}
    progress = ml.map_progress({"by_map": {map_id: kept}})[0]
    assert progress.stale and "the last update failed" in progress.line()
    # ... but a placement the player took back does not live on in it
    (store.root / "labels" / f"{sid}.{REVIEW_OWNER}.json").write_text("[]", encoding="utf-8")
    kept = ml.MapLayoutLearner().aggregate([], LearnerContext(store))["by_map"][map_id]
    assert kept["generators"] == [] and kept["aligned"] == 0


def test_only_a_stop_the_trial_is_sure_of_confirms_a_spot_for_the_live_map(tmp_path):
    """One trial's moved generator stays off the live map, and an untouched stop beside one that was 40 m off does
    not count as the second trial (it lies there by chance)."""
    from deadbymapper.learning.learners.map_layout import learned_map
    from deadbymapper.localization.layout_learning import CONFIRM_MIN_WEIGHT, cluster_stops

    registry, store, (a, b), gens, map_id = _two_trials(tmp_path)
    arena = registry.get(map_id)

    def live_at(x, y):
        near = [c for c in cluster_like(store, map_id) if math.hypot(c["x"] - x, c["y"] - y) < 1.0]
        return near[0]["trials"] if near else 0

    def cluster_like(st, mid):
        return st.section("map_layout")["by_map"][mid]["generators"]

    place_trial(store, a, 0, 40.0, 50.0, 0.0, pins=[Pin(gens[1], "generator", 71.0, 13.0)])
    assert live_at(71.0, 13.0) == 1  # one trial, however sure
    place_trial(store, b, 0, 40.0, 50.0, 0.0, pins=[Pin(gens[1], "generator", 71.5, 13.0)])
    assert live_at(71.25, 13.0) == 2  # both moved it there: confirmed
    assert learned_map(store, arena) is not None
    strong, weak = ("generator", 10.0, 10.0, 1.0, "a#0"), ("generator", 11.0, 10.0, 0.005, "b#0")
    assert cluster_stops([strong, weak])[0].trials == 1 and cluster_stops([strong, weak])[0].visits == 2
    enough = ("generator", 11.0, 10.0, CONFIRM_MIN_WEIGHT + 0.01, "b#0")
    assert cluster_stops([strong, enough])[0].trials == 2


def test_saving_a_placement_teaches_nothing_on_a_two_floor_map(tmp_path):
    """The digest wrote no spots there, every save did (review 12)."""
    from deadbymapper.learning.learners.map_layout import learned_map

    midwich = next(m for m in MapRegistry.load().all() if m.is_multi_floor and m.has_geometry)
    _registry, store, sids, gens, map_id = _two_trials(tmp_path, midwich.id)
    for sid in sids:
        place_trial(store, sid, 0, 30.0, 30.0, 0.0, pins=[Pin(gens[0], "generator", 40.0, 40.0)])
    entry = store.section("map_layout")["by_map"][map_id]
    assert entry == {"trials": 2, "waiting_for": "floors", "generators": [], "exit_gates": []}
    assert not [g for g in learned_map(store, midwich).generators if g.id.startswith("learned_")]


def test_a_chain_of_close_stops_is_one_place():
    from deadbymapper.localization.route_bend import stop_groups

    assert stop_groups([]) == [] and stop_groups([3.0]) == [0]
    assert stop_groups([0.0, 1.2, 2.4, 10.0]) == [0, 0, 0, 1]  # first and last of the chain are 2.4 m apart
