"""Learner: why the counted path put a generator in the wrong place (localization lane).

On the Routes page the player moves single generators of a placed trial to where they really were (pins in the
review label, ``learning/placement.py``). For every stretch between two consecutive MOVED generators this learner
compares the counted path with the player's word and looks for the cause in the recording around it
(``localization/leg_review.py``: carries, hooks, crawling, a starved recording, input stalls, F6 floor changes,
the trial's own turn-rate error - or "unknown").

extract   only for sessions with moved generators (``input_stamp``: the pins and placement of each trial; when they
          change, this learner alone is due again for this session - learning/digest.py). Events only, no media.
aggregate turn-rate measurements per game-settings key (from the trials whose stretches fit one turn-rate error),
          the walking-speed scale of clean stretches, the direction lost across each carry / hook, cause counts.
          STORED AND REPORTED ONLY: nothing here steers the live app (``USE_*`` switches, all OFF - the bench in
          docs/LOCALIZATION.md "Round 8" decides).

The page reads ``leg_reviews(store, session, trial)`` - pure, no computation, only what the worker stored for the
pins as they are NOW (stale reviews of pins that moved since are never returned).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from typing import Any

import numpy as np

from ...core.events import PlaceObserved, UserMark
from ...localization.layout_learning import alignment_labels, pin_labels, trial_data_from_track
from ...localization.leg_review import LegContext, review_trial
from ..learner import LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore, read_json
from .mouse_yaw import combine_trials, input_stall_intervals, plausible_dpc, starved_intervals

log = logging.getLogger(__name__)

NAME = "leg_review"
# Learned numbers that could steer the live app one day - each OFF until its bench passes (docs/LOCALIZATION.md):
USE_TURN_RATE = False  # a trial's leg-fit turn-rate error as an absolute measurement for mouse_yaw
USE_SPEED_SCALE = False  # the walking-speed scale of clean stretches for the motion model
USE_CARRY_TURN = False  # the direction lost per carry / hook as the localizer's heading noise
STAMP_KEYS = ("x0", "y0", "psi_deg", "dpc", "scale", "pins")


# =========================================================================== the input stamp
def _review_items(store: KnowledgeStore, session: str) -> list[dict[str, Any]]:
    from ..placement import REVIEW_OWNER

    items = read_json(store.root / "labels" / f"{session}.{REVIEW_OWNER}.json", None)
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def trial_stamps(store: KnowledgeStore, session: str) -> dict[int, str]:
    """trial -> fingerprint of its placement and moved generators, for the trials with at least two moved."""
    out: dict[int, str] = {}
    for it in _review_items(store, session):
        if it.get("kind") != "alignment" or not isinstance(it.get("pins"), list) or len(it["pins"]) < 2:
            continue
        try:
            trial = int(it["trial"])
        except (KeyError, TypeError, ValueError):
            continue
        blob = json.dumps({k: it.get(k) for k in STAMP_KEYS}, sort_keys=True, default=str)
        out[trial] = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
    return out


def session_stamp(store: KnowledgeStore, session: str) -> str:
    """Empty when no trial of the session has two moved generators (nothing to do)."""
    st = trial_stamps(store, session)
    return "|".join(f"{k}:{v}" for k, v in sorted(st.items()))


# =========================================================================== extraction
def _trial_context(session: SessionData, start: int, end: int, statuses: list[tuple[float, str]],
                   multi_floor: bool) -> LegContext:  # fmt: skip
    def s(ns: int) -> float:
        return (ns - start) / 1e9

    starved, _frac = starved_intervals(session, start, end)
    stalls = input_stall_intervals(session, start, end)
    acts = [(s(e.act_ns or e.ts_ns), e.kind) for e in session.events_of(PlaceObserved, start - int(5e9), end)]
    floors = [s(e.ts_ns) for e in session.events_of(UserMark, start, end) if e.kind == "floor_change"]
    return LegContext(
        statuses=statuses,
        starved=[(s(a), s(b)) for a, b in starved],
        stalls=[(s(a), s(b)) for a, b in stalls],
        acts=acts,
        floor_marks=floors,
        multi_floor=multi_floor,
    )


def _multi_floor(map_id: Any) -> bool:
    try:
        from ...world.map_registry import MapRegistry

        registry = MapRegistry.load()
        return bool(map_id in registry and registry.get(map_id).is_multi_floor)
    except Exception:
        log.exception("map registry failed to load")
        return False


def review_session(store: KnowledgeStore, session: SessionData, tracks: list[dict[str, Any]],
                   checkpoint: Any = None) -> list[dict[str, Any]]:  # fmt: skip
    """Evidence items of one session: a ``leg`` item per checked stretch and a ``trial`` item per trial."""
    stamps = trial_stamps(store, session.id)
    if not stamps:
        return []
    pins = pin_labels(store, session.id)
    placed = alignment_labels(store, session.id)
    by_trial = {int(t.get("trial", -1)): t for t in tracks if t.get("kind") == "track"}
    yaw = store.section("mouse_yaw")
    items: list[dict[str, Any]] = []
    for trial, stamp in sorted(stamps.items()):
        if checkpoint is not None:
            checkpoint()
        t, p = by_trial.get(trial), placed.get(trial)
        head = {"kind": "trial", "trial": trial, "stamp": stamp}
        td = trial_data_from_track(t, yaw, session=session.id) if t is not None else None
        if td is None or p is None:
            items.append({**head, "legs": 0, "why": "no route for this trial" if p is not None else "not placed"})
            continue
        x0, y0, psi, dpc_m, scale = p
        dpc = float(dpc_m) if dpc_m and plausible_dpc(dpc_m) else td.dpc
        route = td.route(dpc)
        multi = _multi_floor(t.get("map_id"))
        if t.get("start_ns") is not None and t.get("end_ns") is not None:
            ctx = _trial_context(session, int(t["start_ns"]), int(t["end_ns"]), td.statuses, multi)
        else:  # (a track without its session times: statuses only)
            ctx = LegContext(statuses=td.statuses, multi_floor=multi)
        stops = [(float(s.get("t0_s", 0.0)), str(s.get("what", ""))) for s in td.stops]
        rv = review_trial(route, td.samples, dpc, stops, pins.get(trial, ()), (x0, y0, psi, scale), ctx)
        for leg in rv.legs:
            items.append({"kind": "leg", "trial": trial, "stamp": stamp, **leg.to_json()})
        items.append(
            {
                **head,
                "legs": len(rv.legs),
                "map_id": t.get("map_id"),
                "settings": t.get("settings", ""),
                "dpc": dpc,
                "turn_rate": rv.turn_rate.to_json() if rv.turn_rate is not None else None,
                "speed_scale": None if rv.speed_scale is None else {
                    "scale": round(rv.speed_scale[0], 4), "sigma_log": round(rv.speed_scale[1], 4),
                    "legs": rv.speed_scale[2],
                },
                "gap_turns": rv.gap_turns,
            }
        )  # fmt: skip
    return items


class LegReviewLearner:
    name = NAME
    version = 2  # 2: generators numbered like the Routes page (no pins exist yet: free)
    requires: tuple[str, ...] = ("trial_tracks",)
    needs_media = False
    title = "Moved generators"

    def input_stamp(self, store: KnowledgeStore, session_id: str) -> str:
        return session_stamp(store, session_id)

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        return review_session(ctx.store, session, ctx.evidence_of("trial_tracks"), ctx.checkpoint)

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        causes: dict[str, int] = {}
        legs = 0
        rates: dict[str, list[dict[str, Any]]] = {}
        speeds: list[tuple[float, float]] = []
        gaps: dict[str, list[float]] = {}
        for e in evidence:
            if e.get("kind") == "leg":
                legs += 1
                causes[str(e.get("cause"))] = causes.get(str(e.get("cause")), 0) + 1
                continue
            if e.get("kind") != "trial":
                continue
            fit, dpc = e.get("turn_rate"), e.get("dpc")
            if isinstance(fit, dict) and plausible_dpc(dpc):
                v = float(dpc) * (1.0 + float(fit["eps"]))
                if plausible_dpc(v):
                    rates.setdefault(str(e.get("settings", "")), []).append(
                        {"session": e.get("_session"), "trial": e.get("trial"), "deg_per_count": round(v, 6),
                         "rel_sigma": round(float(fit["sigma"]) / max(1.0 + float(fit["eps"]), 1e-6), 5),
                         "significant": bool(fit.get("significant"))}
                    )  # fmt: skip
            sp = e.get("speed_scale")
            if isinstance(sp, dict):
                speeds.append((float(sp["scale"]), float(sp["sigma_log"])))
            for g in e.get("gap_turns") or []:
                gaps.setdefault("+".join(g.get("kinds") or ["?"]), []).append(float(g["turn_deg"]))
        by_settings = {}
        for key, ms in rates.items():
            comb = combine_trials([m["deg_per_count"] for m in ms], [m["deg_per_count"] * m["rel_sigma"] for m in ms])
            by_settings[key] = {"measurements": ms, "combined": comb, "used": USE_TURN_RATE}
        speed = None
        if speeds:
            w = np.array([1.0 / max(s, 1e-3) ** 2 for _v, s in speeds])
            mu = float(np.sum(w * np.log([v for v, _s in speeds])) / np.sum(w))
            speed = {"scale": round(math.exp(mu), 4), "sigma_log": round(1.0 / math.sqrt(float(np.sum(w))), 4),
                     "trials": len(speeds), "used": USE_SPEED_SCALE}  # fmt: skip
        return {
            "legs": legs,
            "causes": causes,
            "turn_rate": by_settings,
            "speed_scale": speed,
            "gap_turns": {k: {"n": len(v), "median_abs_deg": round(float(np.median(np.abs(v))), 1),
                              "values": [round(x, 1) for x in v], "used": USE_CARRY_TURN} for k, v in gaps.items()},
        }  # fmt: skip

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        causes = knowledge.get("causes", {})
        legs = int(knowledge.get("legs", 0))
        explained = sum(v for k, v in causes.items() if k not in ("unknown", "too_short", "ok", "inherited"))
        return {"legs": float(legs), "explained": float(explained), "unknown": float(causes.get("unknown", 0))}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        legs = int(knowledge.get("legs", 0))
        if not legs:
            return []
        c = knowledge.get("causes", {})
        explained = sum(v for k, v in c.items() if k not in ("unknown", "too_short", "ok", "inherited"))
        return [
            f"Moved generators: {legs} stretch{'es' if legs != 1 else ''} checked, {explained} explained, "
            f"{int(c.get('unknown', 0))} unexplained"
        ]

    def level(self, knowledge: dict[str, Any]) -> float:
        return float(min(1.0, int(knowledge.get("legs", 0)) / 30.0))


LEARNERS = [LegReviewLearner()]


# =========================================================================== for the Routes page
PAGE_KEYS = ("t0", "t1", "cause", "text", "turn_deg", "stretch", "sure")


def leg_reviews(store: KnowledgeStore, session: str, trial: int) -> list[dict[str, Any]]:
    """The checked stretches of one trial, in time order, for the pins as they are NOW. Keys: t0, t1 (trial
    seconds of the two moved stops), cause (``leg_review.CAUSES``), text (one sentence), turn_deg (clockwise, vs
    the placement; None = too short), stretch (true / counted length; None = unknown), sure (bool) - plus the
    detail (from / to labels, sigmas, turn_prev_deg, evidence). Empty while the digest worker has not looked at
    the current pins yet (``leg_reviews_pending``) or when fewer than two stops of the trial were moved."""
    stamp = trial_stamps(store, session).get(int(trial))
    if stamp is None:
        return []
    doc = store.evidence_doc(NAME, session)
    items = doc.get("items", []) if isinstance(doc, dict) else []
    legs = [
        {k: v for k, v in it.items() if k not in ("kind", "stamp", "trial")}
        for it in items
        if isinstance(it, dict)
        and it.get("kind") == "leg"
        and it.get("trial") == int(trial)
        and it.get("stamp") == stamp
    ]
    from .leg_footage import picture_cause, pictures

    pics = pictures(store, session, int(trial))
    for lg in legs:
        pic = pics.get((round(float(lg.get("t0") or 0.0), 2), round(float(lg.get("t1") or 0.0), 2)))
        if pic is not None:  # the footage check of this stretch (learners/leg_footage.py)
            lg["picture"] = pic.get("picture")
            lg["picture_text"] = pic.get("text")
            picture_cause(lg)
    return sorted(legs, key=lambda d: float(d.get("t0") or 0.0))


def leg_reviews_pending(store: KnowledgeStore, session: str, trial: int) -> bool:
    """True while the trial has two or more moved stops and the worker has not reviewed them as they are now."""
    stamp = trial_stamps(store, session).get(int(trial))
    if stamp is None:
        return False
    doc = store.evidence_doc(NAME, session)
    items = doc.get("items", []) if isinstance(doc, dict) else []
    return not any(
        isinstance(it, dict)
        and it.get("kind") == "trial"
        and it.get("trial") == int(trial)
        and it.get("stamp") == stamp
        for it in items
    )
