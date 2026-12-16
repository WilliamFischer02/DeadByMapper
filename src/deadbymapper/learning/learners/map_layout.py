"""Learner: generator / exit-gate spots of each map, learned from the trials played on it.

extract   per trial on a map with an outline: a WHOLE-TRIAL BATCH alignment (forward-backward over the
          route, turn scale searched, carries modelled; localization/batch_align.py) against the outline
          and the spots learned so far from OTHER sessions - a few seconds per trial, checkpointed. The
          evidence item keeps the start pose, the turn scale, every stop's smoothed map position; the
          start-pose posterior is a small sidecar (``start_<trial>.npz``, uint8) for joint alignment.
aggregate per map: the player's ``alignment`` labels (read LIVE from every label owner - the review
          screen's win), confident batch alignments, outline + leave-one-out spots, and loop-checked
          joint alignment of trials through shared stops; clustered into spots
          (localization/layout_learning.learn_map). Maps that are still stubs are listed as waiting.
evaluate  per map: spots seen in >= 2 trials, aligned-trial fraction.

The live app uses ``learned_map(store, map_data)`` to add the learned spots to a map; the dashboard's
Routes page uses learning/placement.py (backed by layout_learning.routes_for_placement).
"""

from __future__ import annotations

import logging
from typing import Any

from ...localization.layout_learning import (
    ALIGN_MIN_CONF,
    batch_trial,
    candidates_from_json,
    floors_entry,
    layout_entry,
    map_trials,
    merge_learned,
    save_start_posterior,
    trial_data_from_track,
)
from ...localization.occupancy import Occupancy
from ...world.map_model import MapData
from ..learner import LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore
from ..view import map_progress

log = logging.getLogger(__name__)

NAME = "map_layout"
MIN_TRIALS_FOR_USE = 2


class MapLayoutLearner:
    name = NAME
    # 2: whole-trial batch alignment per trial (+ start-posterior sidecars)
    # 3: nothing is aligned or learned by itself on a map with more than one floor
    version = 3
    requires: tuple[str, ...] = ("trial_tracks",)
    needs_media = False
    title = "Generator spots"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        from ...world.map_registry import MapRegistry

        tracks = [t for t in ctx.evidence_of("trial_tracks") if t.get("kind") == "track"]
        items: list[dict[str, Any]] = [
            {"kind": "trial_ref", "trial": t.get("trial"), "map_id": t.get("map_id")} for t in tracks
        ]
        if not tracks:
            return items
        try:
            registry = MapRegistry.load()
        except Exception:
            log.exception("map registry failed to load")
            return items
        yaw = ctx.knowledge("mouse_yaw")
        layout = ctx.knowledge(NAME).get("by_map", {})
        occs: dict[str, Occupancy | None] = {}
        for t in tracks:
            map_id = t.get("map_id")
            if not map_id or map_id not in registry:
                continue
            m = registry.get(map_id)
            if not m.has_geometry or m.is_multi_floor:  # no automatic alignment on a footprint of two floors
                continue
            if map_id not in occs:
                occs[map_id] = Occupancy.from_map(m)
            occ = occs[map_id]
            td = trial_data_from_track(t, yaw, session=session.id)
            if occ is None or td is None:
                continue
            known = layout.get(map_id, {})
            spots = [
                c
                for c in candidates_from_json(list(known.get("generators", [])) + list(known.get("exit_gates", [])))
                if not c.members or any(not mk.startswith(session.id + "#") for mk in c.members)
            ]  # spots this session alone made cannot confirm it
            got = batch_trial(occ, td, spots, checkpoint=ctx.checkpoint)
            if got is None:
                continue
            item, start_logp = got
            item.update({"trial": t.get("trial"), "map_id": map_id})
            if start_logp is not None and ctx.sidecar_dir is not None:
                save_start_posterior(ctx.sidecar_dir, int(t.get("trial", 0)), start_logp)
            items.append(item)
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        from ...world.map_registry import MapRegistry

        tracks = [t for t in ctx.store.evidence("trial_tracks") if t.get("kind") == "track"]
        try:
            registry = MapRegistry.load()
        except Exception:
            log.exception("map registry failed to load")
            return {"by_map": {}}
        by_map: dict[str, Any] = {}
        for map_id in sorted({str(t.get("map_id")) for t in tracks if t.get("map_id")}):
            if map_id not in registry:
                continue
            m = registry.get(map_id)
            n = sum(1 for t in tracks if t.get("map_id") == map_id)
            if not m.has_geometry:
                by_map[map_id] = {"trials": n, "waiting_for": "map outline", "generators": [], "exit_gates": []}
                continue
            if m.is_multi_floor:
                # the outline is the footprint of all floors, its scale unchecked: nothing is aligned or
                # learned by itself there yet (review 10; the owner can still place a route by hand)
                by_map[map_id] = floors_entry(n)
                continue
            try:
                by_map[map_id] = layout_entry(m, map_trials(ctx.store, map_id, learner=NAME))
            except Exception:
                log.exception("map layout failed for %s", map_id)
                before = (ctx.store.section(NAME).get("by_map") or {}).get(map_id)
                if before is not None:  # what was known stays: one odd trial must not empty the live map
                    by_map[map_id] = before
        return {"by_map": by_map}

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for map_id, k in knowledge.get("by_map", {}).items():
            out[f"{map_id}:spots"] = float(
                sum(1 for c in k.get("generators", []) if int(c.get("trials", 0)) >= MIN_TRIALS_FOR_USE)
            )
            if k.get("trials"):
                out[f"{map_id}:aligned_frac"] = float(k.get("aligned", 0)) / float(k["trials"])
        return out

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        maps = map_progress(knowledge, min_trials=MIN_TRIALS_FOR_USE)
        if not maps:
            return []
        on = [p for p in maps if p.placed > 0]
        routes, spots = sum(p.placed for p in on), sum(p.spots for p in on)
        # The first line is the one the Learning page shows: the whole picture, so that a route placed
        # by hand is visible there (it used to be one map's line, the first in the alphabet).
        if routes:
            lines = [
                f"{routes} route{'' if routes == 1 else 's'} placed on {len(on)} map{'' if len(on) == 1 else 's'}: "
                f"{spots} generator spots, {sum(p.confirmed for p in on)} confirmed by a second trial"
            ]
        else:
            lines = [f"{sum(p.trials for p in maps)} trials on {len(maps)} maps, no route placed yet"]
        for map_id, k in knowledge.get("by_map", {}).items():
            name = map_id.split(".", 1)[-1].replace("_", " ").title()
            if k.get("waiting_for") == "floors":
                lines.append(f"{name}: {k['trials']} trial(s) kept - two floors, nothing is placed by itself yet")
                continue
            if k.get("waiting_for"):
                lines.append(f"{name}: {k['trials']} trial(s) kept until the map outline is known")
                continue
            n = sum(1 for c in k.get("generators", []) if int(c.get("trials", 0)) >= MIN_TRIALS_FOR_USE)
            aligned = int(k.get("aligned", 0))
            lines.append(
                f"Generator spots on {name}: {n} learned from {k.get('trials', 0)} trials ({aligned} placed on the map)"
            )
        return lines

    def level(self, knowledge: dict[str, Any]) -> float:
        best = 0.0
        for k in knowledge.get("by_map", {}).values():
            n = sum(1 for c in k.get("generators", []) if int(c.get("trials", 0)) >= MIN_TRIALS_FOR_USE)
            best = max(best, min(1.0, n / 10.0))
        return best


def learned_map(store: KnowledgeStore, m: MapData, *, min_trials: int = MIN_TRIALS_FOR_USE) -> MapData:
    """``m`` with the spots learned from play added (authored candidates win). Unchanged when nothing
    has been learned for this map."""
    k = store.section(NAME).get("by_map", {}).get(m.id)
    if not k:
        return m
    return merge_learned(m, list(k.get("generators", [])) + list(k.get("exit_gates", [])), min_trials=min_trials)


__all__ = ["ALIGN_MIN_CONF", "LEARNERS", "MapLayoutLearner", "learned_map"]

LEARNERS = [MapLayoutLearner()]
