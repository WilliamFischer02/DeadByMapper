"""Learner: generator / exit-gate spots of each map, learned from the trials played on it.

extract   per trial: a reference to its ``trial_tracks`` item plus any explicit ALIGNMENT label the
          player gave (after a trial, placing the route on the map). Manual label item (in
          ``knowledge/labels/<session>.json``):
              {"kind": "alignment", "trial": <trial index>, "x0": <m>, "y0": <m>, "psi_deg": <deg>}
          meaning   map_xy = (x0, y0) + R(psi) @ trial_xy   (trial frame: origin = trial start,
          heading 0 = camera direction at the start; R rotates clockwise like every heading here).
aggregate re-integrates EVERY stored trial with the current mouse-yaw knowledge, aligns it to the map
          (outline + solid structures, then also the spots learned so far; manual alignments win),
          and clusters the interaction stops into candidates (localization/layout_learning.py).
          Needs the map's outline (``bounds_polygon_m``); maps that are still stubs are listed as
          waiting for it.
evaluate  per map: spots seen in >= 2 trials, aligned-trial fraction.

The live app uses ``learned_map(store, map_data)`` to add the learned spots to a map.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ...localization.layout_learning import ALIGN_MIN_CONF, TrackInput, candidates_to_json, learn_layout, merge_learned
from ...localization.track import TrackSamples, integrate
from ...world.map_model import MapData
from ..labels import manual_labels
from ..learner import LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore

log = logging.getLogger(__name__)

NAME = "map_layout"
INPUT_ONLY_CONF = 0.6  # x the stop's own 0.5: "interact held without moving" may be a heal / chest / totem
MIN_TRIALS_FOR_USE = 2


def _stop_kind(what: str) -> tuple[str, float] | None:
    if what in ("generator", "exit_gate"):
        return what, 1.0
    if what == "interact?":
        return "generator", INPUT_ONLY_CONF
    return None


def _dpc_for(track: dict[str, Any], yaw_knowledge: dict[str, Any]) -> float:
    entry = yaw_knowledge.get("by_settings", {}).get(track.get("settings", ""), {})
    if entry.get("usable") and entry.get("deg_per_count"):
        return float(entry["deg_per_count"])
    return float(track.get("dpc_used") or 0.04)


def track_inputs(
    tracks: list[dict[str, Any]], alignments: dict[str, tuple[float, float, float]], yaw_knowledge: dict[str, Any]
) -> list[TrackInput]:
    out: list[TrackInput] = []
    for t in tracks:
        key = f"{t.get('_session', '')}#{t.get('trial', 0)}"
        samples = TrackSamples.from_json(t["samples"])
        if len(samples.t_ms) < 2:
            continue
        route = integrate(samples, _dpc_for(t, yaw_knowledge))
        stops = []
        t_s = route.t_s
        for s in t.get("stops", []):
            k = _stop_kind(str(s.get("what", "")))
            if k is None:
                continue
            i = int(np.clip(np.searchsorted(t_s, float(s["t0_s"])), 0, len(t_s) - 1))
            conf = k[1] * float(s.get("conf", 1.0))
            stops.append(((float(route.x[i]), float(route.y[i])), float(route.length[i]), k[0], conf))
        out.append(TrackInput(key, np.stack([route.x, route.y], axis=1), route.length, stops, alignments.get(key)))
    return out


class MapLayoutLearner:
    name = NAME
    version = 1
    requires: tuple[str, ...] = ("trial_tracks",)
    needs_media = False
    title = "Generator spots"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [
            {"kind": "trial_ref", "trial": t.get("trial"), "map_id": t.get("map_id")}
            for t in ctx.evidence_of("trial_tracks")
            if t.get("kind") == "track"
        ]
        for lab in manual_labels(ctx.store, session.id):
            if lab.get("kind") == "alignment" and all(k in lab for k in ("trial", "x0", "y0", "psi_deg")):
                items.append(
                    {
                        "kind": "alignment",
                        "trial": int(lab["trial"]),
                        "x0": float(lab["x0"]),
                        "y0": float(lab["y0"]),
                        "psi_deg": float(lab["psi_deg"]),
                    }
                )
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        from ...world.map_registry import MapRegistry

        tracks = [t for t in ctx.store.evidence("trial_tracks") if t.get("kind") == "track"]
        alignments = {
            f"{a['_session']}#{a['trial']}": (a["x0"], a["y0"], a["psi_deg"])
            for a in evidence
            if a.get("kind") == "alignment"
        }
        yaw = ctx.store.section("mouse_yaw")
        try:
            registry = MapRegistry.load()
        except Exception:
            log.exception("map registry failed to load")
            return {"by_map": {}}
        by_map: dict[str, Any] = {}
        for map_id in sorted({str(t.get("map_id")) for t in tracks if t.get("map_id")}):
            mt = [t for t in tracks if t.get("map_id") == map_id]
            if map_id not in registry:
                continue
            m = registry.get(map_id)
            if not m.has_geometry:
                by_map[map_id] = {"trials": len(mt), "waiting_for": "map outline", "generators": [], "exit_gates": []}
                continue
            res = learn_layout(m, track_inputs(mt, alignments, yaw))
            cands = candidates_to_json(res.candidates)
            by_map[map_id] = {
                "trials": len(mt),
                "aligned": sum(1 for a in res.alignments.values() if a.conf >= ALIGN_MIN_CONF),
                "alignments": {
                    k: {
                        "conf": round(a.conf, 3),
                        "source": a.source,
                        "x0": round(a.x0, 1),
                        "y0": round(a.y0, 1),
                        "psi": round(a.psi, 1),
                    }
                    for k, a in res.alignments.items()
                },
                "generators": [c for c in cands if c["kind"] == "generator"],
                "exit_gates": [c for c in cands if c["kind"] == "exit_gate"],
            }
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
        lines = []
        for map_id, k in knowledge.get("by_map", {}).items():
            name = map_id.split(".", 1)[-1].replace("_", " ").title()
            if k.get("waiting_for"):
                lines.append(f"{name}: {k['trials']} trial(s) kept until the map outline is known")
                continue
            n = sum(1 for c in k.get("generators", []) if int(c.get("trials", 0)) >= MIN_TRIALS_FOR_USE)
            lines.append(f"Generator spots on {name}: {n} learned from {k.get('trials', 0)} trials")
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


LEARNERS = [MapLayoutLearner()]
