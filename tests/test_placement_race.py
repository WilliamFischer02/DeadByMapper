"""The map_layout placement race (review of M19, proposal of m20/core): the worker's aggregate read the labels
before the player placed a route and wrote its section after the app had relearned the map - the placement was gone
from the map, and nothing said the section was owed."""

from __future__ import annotations

from typing import Any

from deadbymapper.learning import digest as dg
from deadbymapper.learning import labels
from deadbymapper.learning.learners import map_layout as ml
from deadbymapper.learning.placement import place_trial
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.world.map_registry import MapRegistry
from test_positioning2 import DPC, _track_item, run_gen_scenario

SIDS = ("2026-11-09_100000", "2026-11-09_110000")


class Layout(type(ml.LEARNERS[0])):  # type: ignore[misc]
    """map_layout without its upstream learners (its aggregate reads the trial_tracks evidence by itself)."""

    requires: tuple[str, ...] = ()


def _store(tmp_path: Any) -> tuple[KnowledgeStore, Any, Any]:
    arena = MapRegistry.load().get("test_realm.test_arena")
    store = KnowledgeStore(tmp_path / "kb")
    for n, sid in enumerate(SIDS):
        res = run_gen_scenario(arena, n_visits=3, seed=7100 + n, deg_per_count_true=DPC)
        store.write_evidence("trial_tracks", sid, 2, [_track_item(res, 0, arena.id)])
        store.write_evidence("map_layout", sid, ml.LEARNERS[0].version, [])
    return store, arena, [Layout()]


def _alignment(store: KnowledgeStore, arena: Any, sid: str) -> Any:
    return ((store.section("map_layout").get("by_map") or {}).get(arena.id) or {}).get("alignments", {}).get(f"{sid}#0")


def test_a_worker_aggregate_overtaken_by_a_placement_leaves_the_section_owed(tmp_path, monkeypatch):
    store, arena, learners = _store(tmp_path)
    learner = learners[0]
    place_trial(store, SIDS[0], 0, 40.0, 50.0, 0.0)
    assert "map_layout" not in dg.aggregates_owed(store)  # the app's rebuild of the map counts
    real = type(learner).aggregate

    def overtaken(self: Any, evidence: list[dict[str, Any]], ctx: Any) -> dict[str, Any]:
        out = real(self, evidence, ctx)  # the labels are read in here ...
        place_trial(store, SIDS[1], 0, 41.0, 50.0, 0.0)  # ... then the player places a route (the app relearns it)
        return out  # ... and the worker writes what it read before

    with monkeypatch.context() as mp:  # (never ``monkeypatch.undo()``: it would end the isolation from the real folder)
        mp.setattr(type(learner), "aggregate", overtaken)
        dg.rebuild(store, learners)  # the worker rebuilds map_layout
    placed = _alignment(store, arena, SIDS[1])
    assert "map_layout" in dg.aggregates_owed(store)  # the race is SEEN
    dg.finish_aggregates(store, learners)
    assert "map_layout" not in dg.aggregates_owed(store)
    fresh = _alignment(store, arena, SIDS[1])
    assert fresh is not None and fresh != placed  # the placement is on the map again


def test_the_apps_claim_is_only_made_on_a_section_that_was_current(tmp_path):
    """A section the worker left stale (an earlier race) stays owed through the next placement on another trial: the
    app relearns one map, it cannot vouch for the others."""
    store, arena, _learners = _store(tmp_path)
    place_trial(store, SIDS[0], 0, 40.0, 50.0, 0.0)
    rev = labels.placed_rev(store)
    section = store.section("map_layout")
    store.write_section("map_layout", {**section, "_meta": {**section["_meta"], "placed_rev": rev - 1}})  # stale
    assert "map_layout" in dg.aggregates_owed(store)
    place_trial(store, SIDS[1], 0, 41.0, 50.0, 0.0)
    assert "map_layout" in dg.aggregates_owed(store)


def test_no_placement_ever_owes_nothing(tmp_path):
    store, _arena, learners = _store(tmp_path)
    dg.rebuild(store, learners)
    assert labels.placed_rev(store) == 0 and "map_layout" not in dg.aggregates_owed(store)


def test_a_counter_that_cannot_be_read_is_not_stamped(tmp_path, monkeypatch):
    """Review N4: a counter held open this instant read as 0 and was stamped - now nothing is stamped (the section is
    owed until a rebuild could read it)."""
    store, arena, learners = _store(tmp_path)
    place_trial(store, SIDS[0], 0, 40.0, 50.0, 0.0)

    def locked(_store: Any, *, strict: bool = False) -> int:
        if strict:
            raise PermissionError("held open")
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(labels, "placed_rev", locked)
        dg.rebuild(store, learners)
    assert "placed_rev" not in store.section("map_layout").get("_meta", {})
    assert "map_layout" in dg.aggregates_owed(store)
    dg.rebuild(store, learners)
    assert store.section("map_layout")["_meta"]["placed_rev"] == labels.placed_rev(store) >= 1
    assert "map_layout" not in dg.aggregates_owed(store)
