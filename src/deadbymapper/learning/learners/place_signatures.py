"""place_signatures (vision lane): what each spot the player stood at LOOKED like - kept after the video.

Per trial, every standing interaction from the trial_timeline evidence (generator, totem, heal, hook,
exit gate; >= ``MIN_STOP_S``) becomes one ``place`` item with a binary sidecar: the place signature of
perception/place.py (views of ORB descriptors + screen angles + the dead-reckoned camera heading).
Never pixels; the HUD, the own character and the portrait / name column are masked before any
keypoint is taken.

Within the trial every pair of places is matched (``place_match`` items): same place yes / no, the
evidence (spread, support) and the HEADING DRIFT between the two visits (degrees the dead-reckoned
heading of the later visit is ahead of the earlier one for the same true direction).

Status: research-grade (perception/place.py "STATUS"): on the recorded trials a "same" verdict was
never wrong, but it is given for returns within about a minute only. Nothing consumes these items
yet; their purpose is that the signatures SURVIVE the pruning of the video, so that cross-trial
recognition (two trials on one map) can be tested on them later.

Headings are mouse counts x ``dpc_used`` (the learned turn rate when there is one, else the
localizer's uncalibrated placeholder - flagged ``dpc_learned: false``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..learner import LearnerContext
from ..session import SessionData

log = logging.getLogger(__name__)

SECTION = "place_signatures"
KINDS = ("generator", "totem", "heal", "hook", "exit_gate")
MIN_STOP_S = 2.0
EDGE_S = (0.3, 0.2)  # skip the first / last moments of a stop (walking up, letting go)
FRAME_EVERY_S = 0.25
MAX_FRAMES = 240


def _trials(timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [t for t in timeline if t.get("kind") == "trial" and t.get("role", "survivor") == "survivor"]


def _trial_of(trials: list[dict[str, Any]], t_ns: int) -> dict[str, Any] | None:
    for t in trials:
        if int(t["start_ns"]) <= t_ns <= int(t["end_ns"]):
            return t
    return None


def load_signature(path: Path):
    from ...perception.place import PlaceSignature

    with np.load(path) as z:
        return PlaceSignature.from_arrays({k: z[k] for k in ("heading", "view", "theta", "phi", "desc", "cell")})


class PlaceSignaturesLearner:
    name = SECTION
    title = "Recognising places"
    version = 1
    requires: tuple[str, ...] = ("trial_timeline",)
    needs_media = True

    # ------------------------------------------------------------------ extract
    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        timeline = ctx.evidence_of("trial_timeline")
        trials = _trials(timeline)
        stops = [
            i
            for i in timeline
            if i.get("kind") == "interaction"
            and i.get("what") in KINDS
            and int(i["t1_ns"]) - int(i["t0_ns"]) >= int(MIN_STOP_S * 1e9)
            and _trial_of(trials, int(i["t0_ns"])) is not None
        ]
        if not stops or not session.has_video:
            return []
        import cv2

        from ...localization.input_trace import InputTrace
        from ...localization.localizer import UNCALIBRATED_DEG_PER_COUNT
        from ...perception.place import SignatureBuilder, match_places
        from .mouse_yaw import learned_deg_per_count

        cv2.setNumThreads(1)
        learned = learned_deg_per_count(ctx.store, session.game_settings)
        dpc = learned or UNCALIBRATED_DEG_PER_COUNT
        from ...gamelink.game_config import field_of_view

        hfov = field_of_view(session.game_settings) or 95.0
        trace = InputTrace.from_events(session.events)
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        items: list[dict[str, Any]] = []
        sigs: list[tuple[int, int, Any, dict[str, Any]]] = []  # (stop no, trial index, signature, item)
        for k, it in enumerate(stops):
            a = int(it["t0_ns"]) + int(EDGE_S[0] * 1e9)
            b = int(it["t1_ns"]) - int(EDGE_S[1] * 1e9)
            every = max(FRAME_EVERY_S, (b - a) / 1e9 / MAX_FRAMES)
            builder = SignatureBuilder(hfov_deg=hfov)
            for ts, img in session.iter_frames(a, b, every_s=every):
                ctx.checkpoint()
                i = int(trace.index_at(ts)) if len(trace) else -1
                yaw = float(trace.yaw[i]) if i >= 0 else 0.0
                pitch = -float(trace.pitch[i]) if i >= 0 else 0.0  # + up (mouse counts are + down)
                builder.add_frame(img, yaw * dpc, pitch * dpc, (ts - a) / 1e9)
            sig = builder.signature()
            trial = _trial_of(trials, int(it["t0_ns"])) or {}
            item: dict[str, Any] = {
                "kind": "place",
                "stop": k,
                "what": it.get("what"),
                "t0_ns": int(it["t0_ns"]),
                "t1_ns": int(it["t1_ns"]),
                "trial": int(trial.get("index", 0)),
                "map_id": str(trial.get("map_id") or ""),
                "frames": builder.frames,
                "views": len(sig.views),
                "points": len(sig),
                "dpc_used": dpc,
                "dpc_learned": learned is not None,
                "hfov": hfov,
                "file": "",
            }
            if sig.views:
                fname = f"place_{k:03d}.npz"
                np.savez_compressed(out_dir / fname, **sig.to_arrays())
                item["file"] = fname
                item["bytes"] = sig.nbytes
                sigs.append((k, item["trial"], sig, item))
            items.append(item)
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                ka, ta, sa, ia = sigs[i]
                kb, tb, sb, ib = sigs[j]
                if ta != tb:
                    continue
                ctx.checkpoint()
                m = match_places(sa, sb)
                if m is None:
                    continue
                items.append(
                    {
                        "kind": "place_match",
                        "a": ka,
                        "b": kb,
                        "trial": ta,
                        "t_a_ns": ia["t0_ns"],
                        "t_b_ns": ib["t0_ns"],
                        "same": m.same_place,
                        "spread": m.spread,
                        "inliers": m.inliers,
                        "support": m.support,
                        "diversity": m.diversity,
                        "drift_deg": round(m.drift_deg, 2),
                        "drift_sd_deg": round(m.drift_sd_deg, 2),
                        "confidence": m.confidence,
                    }
                )
        return items

    # ------------------------------------------------------------------ aggregate
    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        places = [e for e in evidence if e.get("kind") == "place" and e.get("file")]
        matches = [e for e in evidence if e.get("kind") == "place_match"]
        same = [m for m in matches if m.get("same")]
        by_map: dict[str, int] = {}
        for e in places:
            if e.get("map_id"):
                by_map[str(e["map_id"])] = by_map.get(str(e["map_id"]), 0) + 1
        return {
            "places": len(places),
            "sessions": len({str(e.get("_session", "")) for e in places}),
            "places_by_map": dict(sorted(by_map.items())),
            # a map with places from two or more sessions is where cross-trial recognition can be tested
            "maps_with_repeat_sessions": sorted(
                m for m in by_map if len({str(e.get("_session")) for e in places if e.get("map_id") == m}) >= 2
            ),
            "bytes": int(sum(int(e.get("bytes", 0)) for e in places)),
            "matches": len(matches),
            "same_place_pairs": len(same),
            "drifts_deg": [float(m["drift_deg"]) for m in same][-50:],
        }

    # ------------------------------------------------------------------ evaluate / describe
    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {
            "places": float(knowledge.get("places", 0)),
            "same_place_pairs": float(knowledge.get("same_place_pairs", 0)),
        }

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n = int(knowledge.get("places", 0))
        if not n:
            return []
        lines = [f"Remembers what {n} spot{'s' if n != 1 else ''} you worked at looked like"]
        if knowledge.get("same_place_pairs"):
            lines.append(f"Recognised {knowledge['same_place_pairs']} return(s) to a spot within a trial")
        return lines

    def level(self, knowledge: dict[str, Any]) -> float:
        return min(1.0, 0.05 * int(knowledge.get("places", 0)))


# HELD BACK by the lead (2026-11-10): not registered, so the digest does not run it. On the six recorded
# trials the signature misses every return after more than a minute (0 of 14) and the other side of an
# object, so the format will change; storing v1 for ever (0.5-3 MB and about a minute of CPU per trial,
# on a drive that is tight) buys nothing yet. The newest trials keep their video (10 GB budget), which is
# what the cross-trial test needs. Register it again - ``LEARNERS = [PlaceSignaturesLearner()]`` - when a
# signature that survives long returns exists (docs/MAP_DETECTION.md "Place recognition").
LEARNERS: list[PlaceSignaturesLearner] = []
