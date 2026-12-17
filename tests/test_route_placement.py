"""Saving / loading the route editor's keyframes and learning from solved routes (M16 lane solver)."""

from __future__ import annotations

import json
import math

import pytest

from deadbymapper.learning.placement import REVIEW_OWNER, place_trial, trial_routes, unplace_trial
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization.layout_learning import alignment_labels, edit_labels, pin_labels
from deadbymapper.localization.old_labels import Pin, pins_from
from deadbymapper.localization.route_edit import Anchor
from deadbymapper.world.map_registry import MapRegistry
from test_positioning2 import DPC, _track_item, run_gen_scenario

# learned spots of three placed trials WITHOUT pins / keyframes, as the code before M16 computed them (commit 3b9d419,
# scratch script golden.py): old placements must keep teaching exactly this
GOLDEN_GENERATORS = [
    [53.3, 45.72, 0.833, 1], [53.91, 7.08, 0.784, 1], [28.31, 18.75, 0.768, 1], [19.04, 48.62, 0.749, 1],
    [33.33, -1.38, 0.716, 1], [60.23, 24.26, 0.642, 1], [36.98, 78.15, 0.629, 1], [68.95, -11.45, 0.586, 1],
    [6.71, 18.14, 0.447, 1],
]  # fmt: skip


@pytest.fixture(scope="module")
def arena():
    return MapRegistry.load().get("test_realm.test_arena")


def _store(tmp_path, arena, seeds=(7100,)):
    store = KnowledgeStore(tmp_path / "kb")
    sids = []
    for n, seed in enumerate(seeds):
        res = run_gen_scenario(arena, n_visits=3, seed=seed, deg_per_count_true=DPC)
        sid = f"2026-11-09_1{n}0000"
        item = _track_item(res, 0, arena.id)
        store.write_evidence("trial_tracks", sid, 2, [item])
        sids.append((sid, item, res))
    return store, sids


def _spots(store, arena):
    e = store.section("map_layout")["by_map"][arena.id]
    return [[round(g["x"], 3), round(g["y"], 3), round(g["weight"], 4), g.get("trials")] for g in e["generators"]]


def test_old_placements_without_keyframes_teach_what_they_taught(tmp_path, arena):
    store, sids = _store(tmp_path, arena, (7100, 7101, 7102))
    for n, (sid, _i, _r) in enumerate(sids):
        place_trial(
            store, sid, 0, *((40.0, 50.0, 0.0), (35.0, 45.0, 20.0), (50.0, 40.0, 350.0))[n], scale=1.0 + 0.02 * n
        )
    assert _spots(store, arena) == GOLDEN_GENERATORS


def test_keyframes_joins_and_splits_are_saved_next_to_the_old_fields_and_come_back(tmp_path, arena):
    store, [(sid, item, _res)] = _store(tmp_path, arena)
    gens = [float(s["t0_s"]) for s in item["stops"] if s["what"] == "generator"]
    a = (Anchor(gens[0], "generator", 41.0, 52.0, locked=True, blind=True),
         Anchor(gens[1] + 3.0, "point", 60.0, 20.0, 4.0, source="auto"))  # fmt: skip
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, anchors=a, joins=[(gens[0], gens[2])], splits=[gens[1]])
    label = json.loads((store.root / "labels" / f"{sid}.{REVIEW_OWNER}.json").read_text())[0]
    assert {"x0", "y0", "psi_deg", "dpc", "scale"} <= set(label) and "pins" not in label
    assert label["anchors"] == [x.to_json() for x in a]
    assert label["joins"] == [[round(gens[0], 2), round(gens[2], 2)]] and label["splits"] == [round(gens[1], 2)]
    # what an older app reads of the same file still works (it ignores the new keys)
    assert alignment_labels(store, sid)[0][:3] == (40.0, 50.0, 0.0) and pin_labels(store, sid)[0] == ()
    assert edit_labels(store, sid)[0] == (a, ((round(gens[0], 2), round(gens[2], 2)),), (round(gens[1], 2),))
    route = trial_routes(store, MapRegistry.load())[0]
    assert route.anchors == a and route.joins and route.splits and route.on_map
    unplace_trial(store, sid, 0)
    route = trial_routes(store, MapRegistry.load())[0]
    assert route.anchors == () and route.on_map is None


def test_an_old_pins_label_arrives_as_keyframes(tmp_path, arena):
    store, [(sid, item, _res)] = _store(tmp_path, arena)
    gens = [float(s["t0_s"]) for s in item["stops"] if s["what"] == "generator"]
    pin = Pin(gens[1], "generator", 71.0, 13.0)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, pins=[pin])  # an old caller
    route = trial_routes(store, MapRegistry.load())[0]
    assert route.pins == (pin,)
    assert [(x.t, x.kind, x.x, x.y) for x in route.anchors] == [(round(gens[1], 2), "generator", 71.0, 13.0)]
    assert pins_from(json.loads((store.root / "labels" / f"{sid}.{REVIEW_OWNER}.json").read_text())[0]["pins"])


def test_a_keyframe_on_a_stop_is_learned_at_full_weight_and_auto_ones_never(tmp_path, arena):
    store, [(sid, item, _res)] = _store(tmp_path, arena)
    gens = [float(s["t0_s"]) for s in item["stops"] if s["what"] == "generator"]
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    plain = _spots(store, arena)
    # a proposal nobody confirmed changes nothing that is learned
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, anchors=[Anchor(gens[1], "generator", 71.0, 13.0, source="auto")])
    assert _spots(store, arena) == plain
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, anchors=[Anchor(gens[1], "generator", 71.0, 13.0)])
    after = store.section("map_layout")["by_map"][arena.id]["generators"]
    hit = [g for g in after if math.hypot(g["x"] - 71.0, g["y"] - 13.0) < 0.1]
    assert len(hit) == 1 and hit[0]["weight"] == pytest.approx(1.0)
    assert all(g["weight"] < 0.5 for g in after if g is not hit[0])  # beside a keyframe that was moved far


def test_an_about_here_keyframe_teaches_less_than_an_exact_one_and_cannot_confirm_a_spot(tmp_path, arena):
    """The player said "about here": learning must not turn that into a precise generator spot."""
    from deadbymapper.localization.layout_learning import CONFIRM_MIN_WEIGHT

    weight = {}
    for name, sigma in (("exact", 2.0), ("about", 6.0)):
        store, [(sid, item, _res)] = _store(tmp_path / name, arena)
        t = next(float(s["t0_s"]) for s in item["stops"] if s["what"] == "generator")
        place_trial(store, sid, 0, 40.0, 50.0, 0.0, anchors=[Anchor(t, "generator", 41.0, 52.0, sigma)])
        weight[name] = next(w for x, y, w, _n in _spots(store, arena) if math.hypot(x - 41.0, y - 52.0) < 0.1)
    assert weight["about"] < CONFIRM_MIN_WEIGHT < weight["exact"]


def test_only_the_players_own_keyframes_teach_spots(tmp_path, arena):
    """A hold, an unconfirmed keyframe and a guess lie where the PROGRAM drew the route: on a stop nobody touched they
    must not become an exact spot (review of M16, the BLOCK). The player's own one still does."""
    for source in ("hold", "draft", "auto"):
        store, [(sid, item, _res)] = _store(tmp_path / source, arena)
        gens = [float(s["t0_s"]) for s in item["stops"] if s["what"] == "generator"]
        place_trial(store, sid, 0, 40.0, 50.0, 0.0, anchors=[
            Anchor(gens[0], "generator", 41.0, 52.0),
            Anchor(gens[1], "point", 70.0, 20.0, 1.5, source=source),
        ])  # fmt: skip
        spots = _spots(store, arena)
        assert any(math.hypot(x - 41.0, y - 52.0) < 0.1 and w > 0.8 for x, y, w, _n in spots), source
        assert not any(math.hypot(x - 70.0, y - 20.0) < 1.0 and w > 0.8 for x, y, w, _n in spots), source


def test_an_unknown_source_is_never_the_players_word():
    from deadbymapper.localization.route_edit import anchors_from

    raw = [{"t": 1.0, "kind": "point", "x": 0, "y": 0, "source": "from a newer version"}]
    assert anchors_from(raw)[0].source == "auto"


def test_an_accepted_guess_teaches_like_an_automatic_placement(tmp_path, arena):
    """ "This is right" on the untouched proposal: half weight, marked approximate, so it never makes a spot alone.
    Saved again after a real change it is the player's word."""
    store, [(sid, _item, _res)] = _store(tmp_path, arena)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    own = store.section("map_layout")["by_map"][arena.id]["generators"]
    place_trial(store, sid, 0, 40.0, 50.0, 0.0, origin="proposal")
    guess = store.section("map_layout")["by_map"][arena.id]["generators"]
    assert guess and all(g.get("approx") for g in guess) and not any(g.get("approx") for g in own)
    assert sum(g["weight"] for g in guess) == pytest.approx(0.5 * sum(g["weight"] for g in own), rel=0.05)
    place_trial(store, sid, 0, 40.0, 50.0, 0.0)
    assert store.section("map_layout")["by_map"][arena.id]["generators"] == own
