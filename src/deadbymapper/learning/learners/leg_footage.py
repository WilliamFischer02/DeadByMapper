"""Learner: the footage check of the stretches the leg review could not explain (localization lane).

The owner, 2026-12-15: "the program should observe the footage during, before, and after the time of the moved
generator so it can learn why it placed that generator in the wrong part of the map".

``leg_review`` (events only, fast) writes its verdict first - the Routes page has an answer at once. This learner
runs after it in the same digest and looks at the stored PICTURE, only for stretches whose direction is off or
whose cause is "unknown": first around both moved generators (``leg_picture.END_S`` before / during / after),
then along the stretch (``localization/leg_picture.py``; frames via ``learning/footage.py``).

Bounded: at most ``BUDGET_S`` of work per session (the worker runs at idle priority), ``ctx.checkpoint()`` per
batch of frames (a trial pauses it; the app closing stops it - the ledger then leaves this learner owed for the
session and the next digest does it again). A stretch the budget did not reach says so. Video pruned or never
recorded: the item says "no video any more" and the review stands as it is.

Privacy: frames only inside ``ui.playback.safe_video_windows``, the name column blacked out before anything looks
at a frame, nothing stored but numbers (``learning/footage.py``).

Causes: the picture's findings are stored next to the leg (``picture``). A stretch the events left "unknown" gets
the cause ``picture_turn`` when the picture shows a turn the mouse did not make - only with ``PICTURE_CAUSES``, which
is OFF: its bench (docs/LOCALIZATION.md "Round 8b") did not stay silent on untouched footage. Until then the page
gets the picture's sentence next to the review's own ("picture_text"). Keys held while the picture stood still are
evidence too (9 of 9 injected found, none on untouched footage - too few cases for a cause).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ...localization.layout_learning import trial_data_from_track
from ...localization.leg_picture import END_S, check_window, counted_heading_at, leg_windows, picture_sentence
from ...localization.leg_review import labelled_foreign
from ..learner import LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore
from .leg_review import NAME as REVIEW
from .leg_review import alignment_labels, plausible_dpc, session_stamp, trial_stamps

log = logging.getLogger(__name__)

NAME = "leg_footage"
BUDGET_S = 150.0  # work per session at the worker's idle priority (~0.1 s per second of trial measured)
PICTURE_CAUSES = False  # bench round 8b: 0 misplaced, but 3-4 jumps per 48 min of untouched footage that nobody can
# call real or false, and only 30-44 % of dropped counts found (31-37 % of moments no view pair spans): evidence only
MOVE_KEYS = 0x0F  # K_FWD | K_BACK | K_LEFT | K_RIGHT (localization/track.py)


def wants_picture(leg: dict[str, Any]) -> bool:
    """A stretch whose direction is off, or whose cause nothing in the events singles out."""
    return leg.get("turn_deg") is not None and (bool(leg.get("turn_cause")) or leg.get("cause") == "unknown")


def _video_windows(store: KnowledgeStore, session: SessionData, track: dict[str, Any], samples: Any,
                   timeline: list[dict[str, Any]]) -> tuple[list[tuple[int, int]], Any]:  # fmt: skip
    from ...ui.playback import name_mask_rects, recorded_hud_scales, safe_video_windows

    a, b = int(track["start_ns"]), int(track["end_ns"])
    wins = safe_video_windows(timeline, a, b, samples)
    if not wins:
        return [], ()
    fr = session.frame_at(wins[0][0])
    session.close()
    if fr is None:
        return [], ()
    h, w = fr[1].shape[:2]
    rects = name_mask_rects(w, h, recorded_hud_scales(session.dir))
    # nobody knows where the names are: nothing is looked at, as on the Routes page (review 12b)
    return (wins, rects) if rects else ([], ())


def footage_session(store: KnowledgeStore, session: SessionData, tracks: list[dict[str, Any]],
                    reviews: list[dict[str, Any]], timeline: list[dict[str, Any]], checkpoint: Any = None,
                    budget_s: float = BUDGET_S) -> list[dict[str, Any]]:  # fmt: skip
    """``picture`` items (one per stretch that wants one) and a ``footage`` item per trial."""
    from ..footage import Budget, Footage, OutOfTimeError, measure, uncovered

    stamps = trial_stamps(store, session.id)
    if not stamps:
        return []
    by_trial = {int(t.get("trial", -1)): t for t in tracks if t.get("kind") == "track"}
    placed = alignment_labels(store, session.id)
    yaw = store.section("mouse_yaw")
    asked = session_stamp(store, session.id)
    budget = Budget(budget_s, checkpoint, lambda: session_stamp(store, session.id) != asked)
    has_video = session.has_video
    items: list[dict[str, Any]] = []
    for trial, stamp in sorted(stamps.items()):
        legs = [
            r for r in reviews
            if r.get("kind") == "leg" and r.get("trial") == trial and r.get("stamp") == stamp and wants_picture(r)
        ]  # fmt: skip
        head = {"kind": "footage", "trial": trial, "stamp": stamp, "legs": len(legs)}
        t = by_trial.get(trial)
        td = trial_data_from_track(t, yaw, session=session.id) if t is not None else None
        why = None
        if not legs:
            why = "nothing to look at"
        elif not has_video:
            why = "no video any more"
        elif td is None or t is None or t.get("start_ns") is None or t.get("end_ns") is None:
            why = "no route for this trial"
        if why is not None:
            items.append({**head, "why": why})
            for lg in legs:
                items.append(_picture_item(trial, stamp, lg, {"video": has_video, "why": why}))
            continue
        assert td is not None and t is not None
        wins, rects = _video_windows(store, session, t, td.samples, timeline)
        if not wins:
            items.append({**head, "why": "no part of this trial may be looked at"})
            for lg in legs:
                items.append(_picture_item(trial, stamp, lg, {"video": True, "why": "not the player's own picture"}))
            continue
        p = placed.get(trial)
        dpc = float(p[3]) if p is not None and p[3] and plausible_dpc(p[3]) else td.dpc
        route = td.route(dpc)
        foreign = labelled_foreign(td.statuses, float(route.t_s[-1]) if len(route.t_s) else 0.0)
        breaks = sorted(x for x, _y, k in foreign if k in ("carried", "hooked"))
        keys = (np.asarray(td.samples.keys) & MOVE_KEYS) != 0
        t_ms = np.asarray(td.samples.t_ms, np.float64)

        def path_at(x: float, _r: Any = route) -> float:
            return float(np.interp(x, _r.t_s, _r.length))

        def carry_at(x: float, _b: list[float] = breaks) -> int:
            return sum(1 for y in _b if y <= x)

        def keys_at(x: float, _k: np.ndarray = keys, _t: np.ndarray = t_ms) -> bool:
            return bool(_k[min(int(np.searchsorted(_t, x * 1000.0)), len(_k) - 1)]) if len(_k) else False

        foot = Footage()
        plan = [w for lg in legs for w in leg_windows(float(lg["t0"]), float(lg["t1"]))[:2]]
        plan += [w for lg in legs for w in leg_windows(float(lg["t0"]), float(lg["t1"]))[2:]]
        done = 0
        for _what, w0, w1 in plan:
            try:
                measure(session, foot, int(t["start_ns"]), max(0.0, w0), w1, samples=td.samples, dpc=dpc,
                        path_at=path_at, carry_at=carry_at, keys_at=keys_at, windows_ns=wins, mask_rects=rects,
                        budget=budget)  # fmt: skip
                done += 1
            except OutOfTimeError:
                break
        free = [(x, y) for x, y, k in foreign if k in ("carried", "hooked")]
        heading = counted_heading_at(t_ms, np.asarray(td.samples.yaw), dpc, [k.t_s for k in foot.kfs])
        for lg in legs:
            a, b = float(lg["t0"]), float(lg["t1"])
            reached = not uncovered(foot.covered, max(0.0, a - END_S), b + END_S)
            chk = check_window(foot.kfs, foot.shifts, heading, max(0.0, a - END_S), b + END_S, free=free)
            pic = {"video": True, "complete": reached, **chk.to_json()}
            if not reached:
                pic["why"] = "the time budget ran out before all of it was seen"
            items.append(_picture_item(trial, stamp, lg, pic))
        items.append({**head, "windows": len(plan), "measured": done, "keyframes": len(foot.kfs),
                      "pairs": len(foot.shifts), "frames": foot.frames_read,
                      "seconds": round(foot.seconds, 1)})  # fmt: skip
    return items


def picture_cause(leg: dict[str, Any]) -> None:
    """A stretch the events left unexplained, whose picture shows a turn the mouse did not make (the reader
    applies it: the review's own evidence stays as it was written)."""
    pic = leg.get("picture") or {}
    if (
        not PICTURE_CAUSES
        or leg.get("cause") != "unknown"
        or leg.get("turn_cause") != "unknown"
        or not pic.get("jumps")
    ):
        return
    leg["cause"] = "picture_turn"
    base = str(leg.get("text") or "").split(": ", 1)[0]
    pt = str(leg.get("picture_text") or "").removeprefix("Footage: ")
    leg["text"] = f"{base}: {pt[:1].lower()}{pt[1:]}" if base and pt else pt


def _picture_item(trial: int, stamp: str, leg: dict[str, Any], pic: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "picture", "trial": trial, "stamp": stamp, "t0": leg.get("t0"), "t1": leg.get("t1"),
            "picture": pic, "text": picture_sentence(pic)}  # fmt: skip


class LegFootageLearner:
    name = NAME
    version = 1
    requires: tuple[str, ...] = ("trial_tracks", REVIEW)
    uses: tuple[str, ...] = ("trial_timeline",)
    needs_media = False  # without video it still writes "no video any more"
    title = "Moved generators: the picture"

    def input_stamp(self, store: KnowledgeStore, session_id: str) -> str:
        return session_stamp(store, session_id)

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        return footage_session(ctx.store, session, ctx.evidence_of("trial_tracks"), ctx.evidence_of(REVIEW),
                               ctx.evidence_of("trial_timeline"), ctx.checkpoint)  # fmt: skip

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        pics = [e.get("picture", {}) for e in evidence if e.get("kind") == "picture"]
        return {
            "stretches": len(pics),
            "with_video": sum(1 for p in pics if p.get("keyframes")),  # really looked at
            "jumps": sum(len(p.get("jumps") or []) for p in pics),
            "still_keys": sum(1 for p in pics if (p.get("still_keys_s") or 0) > 0),
            "seconds": round(sum(float(e.get("seconds", 0.0)) for e in evidence if e.get("kind") == "footage"), 1),
            "causes_used": PICTURE_CAUSES,
        }

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {"stretches": float(knowledge.get("stretches", 0)), "jumps": float(knowledge.get("jumps", 0))}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n, j = int(knowledge.get("with_video", 0)), int(knowledge.get("jumps", 0))
        if not n:
            return []
        return [f"Moved generators: footage of {n} stretch{'es' if n != 1 else ''} looked at, {j} "
                f"moment{'s' if j != 1 else ''} where picture and mouse seem to part"]  # fmt: skip

    def level(self, knowledge: dict[str, Any]) -> float:
        return float(min(1.0, int(knowledge.get("stretches", 0)) / 30.0))


LEARNERS = [LegFootageLearner()]


def pictures(store: KnowledgeStore, session: str, trial: int) -> dict[tuple[float, float], dict[str, Any]]:
    """(t0, t1) -> picture item of the trial, for the pins as they are now."""
    stamp = trial_stamps(store, session).get(int(trial))
    if stamp is None:
        return {}
    doc = store.evidence_doc(NAME, session)
    items = doc.get("items", []) if isinstance(doc, dict) else []
    return {
        (round(float(it["t0"]), 2), round(float(it["t1"]), 2)): it
        for it in items
        if isinstance(it, dict) and it.get("kind") == "picture" and it.get("trial") == int(trial)
        and it.get("stamp") == stamp and it.get("t0") is not None and it.get("t1") is not None
    }  # fmt: skip


def footage_pending(store: KnowledgeStore, session: str, trial: int) -> bool:
    stamp = trial_stamps(store, session).get(int(trial))
    if stamp is None:
        return False
    doc = store.evidence_doc(NAME, session)
    items = doc.get("items", []) if isinstance(doc, dict) else []
    return not any(
        isinstance(it, dict) and it.get("kind") == "footage" and it.get("trial") == int(trial)
        and it.get("stamp") == stamp
        for it in items
    )  # fmt: skip
