"""The Routes page's route editor (M16): what the player says about one trial's route, and what to draw.

Plain objects, no Qt (CLAUDE.md: a worker thread never holds a QObject, and the tests run without a window). The bridge
owns one ``EditSession`` per route key; QML sends gestures (``apply``) and only DRAWS ``view()``. All geometry lives
here: the solve (``localization.route_edit.solve`` - lane ``solver`` replaces the reference behind the same function),
snapping to the outline, turning a selection about a pivot, the object groups, the checks and the words.

The route is solved on the DRAWN polyline (``PlaybackData.path``: a vertex every 0.75 m walked, at most 1500, each with
its trial time): a drag costs one solve of <= 1500 points and the result is per drawn vertex - nothing to resample.

Safety (docs/UI_DESIGN.md "Routes: the editor"):
* every change is ONE undo step with words ("Undo: move generator 3"); a drag is one step, a burst of keys is one step;
* a LOCKED keyframe never moves: a selection that holds one turns about it and cannot be moved, two hold it still;
* nothing here throws the player's work away: a session with unsaved changes survives a reload of the list and a visit
  to another trial (the bridge keeps it), and every reset is itself undoable.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from ..localization import route_edit as re_
from ..localization import route_objects as ro
from ..localization.route_edit import Anchor, ObjectGroup, Proposal, Question, RouteEdit, RouteInput, Solved
from ..localization.route_objects import APPLY_SURE

log = logging.getLogger(__name__)

SIGMA_EXACT = 2.0  # "exact" (the contract's default)
SIGMA_ABOUT = 6.0  # "about here"
SIGMA_OBJECT = 1.5  # a generator / gate visit: whichever side it was worked on from, it is this close to its middle
SIGMA_HANDLE = 4.0  # the two points that hold a piece the player moved or turned by hand
HOLD_NEAR_S = 3.0  # a hold point this close in time to an existing keyframe is not needed
GUESS_SAME_M = 0.5  # a drawn route this close to a guess everywhere IS that guess, whatever was clicked since
SIGMA_HOLD = SIGMA_OBJECT  # ... held as firmly as a generator the player put (never firmer than their word)
# A guess's own points (source "auto"): two per piece, exactly on ONE rigid pose of that piece (the guess's bends are no
# evidence). They only say where an UNTOUCHED piece lies and never argue with the player (lead, 2026-12-16: 30 of the
# placer's points held a wrong guess 150 m off two perfect keyframes, with no warning): ``EditSession._effective``.
SIGMA_GUESS = 1.0
# Anchor.source (contract, review 13): "player" - they moved it, locked it or said "It is right here" (the only one
# learned from); "hold" - the page keeps the route where it is drawn; "draft" - a keyframe put where the program draws
# the route, not yet moved or confirmed; "auto" - a guess. The solver treats all but "auto" as firm.
PLAYER, HOLD, DRAFT, AUTO = "player", "hold", "draft", "auto"
KEY_KINDS = ("point", "corner")  # what a keyframe is (a generator / gate the player put is an object)
GUESS_AT = (0.0, 1.0)  # where along a piece (share of its samples) its two guess points sit
SAME_KEY_S = 0.5  # "I was here" this close to a keyframe selects it instead of adding one
COALESCE_S = 0.8  # repeated keys with the same words within this are one undo step
SIZE_RANGE = (0.4, 2.0)
UNDO_MAX = 200
CORNER_DEG = 25.0  # an outline vertex whose walls turn by more than this is a corner
KEY_SIZE_SPAN_M = 15.0  # keyframes at least this far apart in one piece can tell the route's size
# Solved.strain per sample: 1 = as far as dead reckoning can plausibly be wrong. Drawn only where CLEARLY above that
# (1.5: bent beyond what walking explains; 3: cannot be right), only stretches of a few samples (not one noisy point)
STRAIN_BENT, STRAIN_WRONG = 1.5, 3.0
STRAIN_MIN_SAMPLES = 3
SIZE_STRAIN_SAME = 1.25  # every piece's median strain within this factor of the others: the size, said once
GATE_AT_WALL_M = 4.0  # (playback.GATE_AT_WALL_M)
HANDLE_AT = (0.2, 0.8)  # where along a piece (share of its length) its two hand-placement points sit
# "Help me place it": pieces shorter than this are not asked about; questions this far apart; good under GUIDE_GOOD_M
GUIDE_PIECE_S, GUIDE_PIECE_M = 8.0, 30.0
GUIDE_APART_S, GUIDE_STEP_S = 8.0, 1.0
GUIDE_GOOD_M = 8.0  # outlook.md 4.1: stop asking when the spread is under 8 m
GUIDE_FITS_M = 15.0  # a proposal "left" puts the route this close to every answer
GUIDE_SCRUB_S = 4.0  # the still can be scrubbed this far around the question's moment

KIND_WORD = {"generator": "Generator", "exit_gate": "Exit gate", "corner": "Corner", "point": "Keyframe"}
WHY_WORD = {"carry": "Carried", "hook": "On the hook"}
ISSUE_ADVICE = {
    "anchor_conflict": "Check this keyframe against the video, or make it “about here”.",
    "gap_too_long": "Move or turn the piece after it closer, or check the keyframes after it.",
    "gate_off_wall": "Exit gates are in the outer wall.",
    "third_gate": "A trial has two exit gates: join this one with the gate it really was.",
    "outside": "Move or turn that piece back inside the outline.",
    "too_many_gens": "A trial has seven generators: drag one onto another that is the same.",
    "solve_failed": "The last change could not be drawn; undo it.",
    "rigid_fallback": "Look at its keyframes against the video: one of them may be in the wrong place.",
}


# worst first: what makes the route impossible, then what is off the map, then what counting says
ISSUE_RANK = {
    "solve_failed": 0,
    "gap_too_long": 1,
    "anchor_conflict": 2,
    "rigid_fallback": 2,
    "outside": 3,
    "third_gate": 4,
    "too_many_gens": 5,
    "gate_off_wall": 6,
}
GUESS_LINE = "A guess. Put two or three keyframes on each piece, or use Help me place it."
LOOKING_LINE = "Looking for the best placement\u2026"


def fmt_t(t: float) -> str:
    s = max(0, int(math.floor(t)))
    return f"{s // 60}:{s % 60:02d}"


def _rot(d: float) -> tuple[float, float]:
    r = math.radians(d)
    return math.cos(r), math.sin(r)


def similarity(
    x: float, y: float, *, dx: float, dy: float, dpsi: float, k: float, px: float, py: float
) -> tuple[float, float]:
    """T(p) = k R(dpsi) (p - P) + P + (dx, dy), clockwise in the y-down map frame."""
    c, s = _rot(dpsi)
    ux, uy = x - px, y - py
    return k * (c * ux - s * uy) + px + dx, k * (s * ux + c * uy) + py + dy


def corners_of(outline: np.ndarray) -> np.ndarray:
    """Outline vertices whose walls turn by more than ``CORNER_DEG`` (collinear vertices are not corners)."""
    n = len(outline)
    if n < 3:
        return np.zeros((0, 2))
    a, b = np.roll(outline, 1, axis=0), np.roll(outline, -1, axis=0)
    u, v = outline - a, b - outline
    ang = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))
    return outline[ang > CORNER_DEG]


def wall_point(outline: np.ndarray, x: float, y: float) -> tuple[float, float, float]:
    """Nearest point of the outline to (x, y) and its distance."""
    from .playback import _wall

    if len(outline) < 3:
        return x, y, 0.0
    d, near = _wall(outline, np.array([[x, y]], dtype=np.float64))
    return float(near[0, 0]), float(near[0, 1]), float(d[0])


def snap_point(
    outline: np.ndarray,
    corners: np.ndarray,
    x: float,
    y: float,
    radius: float,
    *,
    corner: bool = True,
    wall: bool = True,
) -> tuple[float, float, str]:
    """(x, y) pulled onto a wall corner within ``radius`` metres, else onto a wall within 3/4 of it."""
    if radius <= 0:
        return x, y, ""
    if corner and len(corners):
        d = np.hypot(corners[:, 0] - x, corners[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] <= radius:
            return float(corners[j, 0]), float(corners[j, 1]), "corner"
    if wall and len(outline) >= 3:
        wx, wy, d = wall_point(outline, x, y)
        if d <= 0.75 * radius:
            return wx, wy, "wall"
    return x, y, ""


def piece_index(inp: RouteInput, t: float) -> int:
    """The piece the moment ``t`` belongs to (a moment inside a gap: the piece after it)."""
    pieces = inp.pieces
    for k, (_i0, i1) in enumerate(pieces):
        if t <= float(inp.t[i1 - 1]) + 1e-6:
            return k
    return max(len(pieces) - 1, 0)


def _route_at(inp: RouteInput, t: float) -> tuple[float, float]:
    return float(np.interp(t, inp.t, inp.x)), float(np.interp(t, inp.t, inp.y))


def keyframe_scale(inp: RouteInput, anchors: Sequence[Anchor]) -> float | None:
    """The route's size from the player's keyframes: per piece with two or more of them at least ``KEY_SIZE_SPAN_M``
    apart, map spread / route spread; pieces combined by their spread. None when no piece can tell."""
    num = den = 0.0
    for i0, i1 in inp.pieces:
        lo, hi = float(inp.t[i0]), float(inp.t[i1 - 1])
        mine = [a for a in anchors if a.source == "player" and a.kind in ("point", "corner") and lo <= a.t <= hi]
        if len(mine) < 2:
            continue
        p = np.array([_route_at(inp, a.t) for a in mine])
        q = np.array([(a.x, a.y) for a in mine])
        if float(np.ptp(q, axis=0).max()) < KEY_SIZE_SPAN_M:
            continue
        sp = float(np.sqrt(((p - p.mean(0)) ** 2).sum()))
        sq = float(np.sqrt(((q - q.mean(0)) ** 2).sum()))
        if sp < 1.0:
            continue
        num += sp * sp * math.log(sq / sp)
        den += sp * sp
    if den <= 0:
        return None
    return float(min(max(math.exp(num / den), SIZE_RANGE[0]), SIZE_RANGE[1]))


def fit_similarity(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> tuple[float, float, float, float]:
    """Weighted similarity (Umeyama, no mirror) taking route points ``p`` onto map points ``q``: scale, psi, tx, ty."""
    w = w / w.sum()
    mp, mq = (w[:, None] * p).sum(0), (w[:, None] * q).sum(0)
    a, b = p - mp, q - mq
    c = float((w * (a * b).sum(1)).sum())
    s = float((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum())
    var = float((w * (a**2).sum(1)).sum())
    psi = math.degrees(math.atan2(s, c))
    scale = math.hypot(c, s) / var if var > 1e-9 else 1.0
    scale = min(max(scale, SIZE_RANGE[0]), SIZE_RANGE[1])
    co, si = _rot(psi)
    return (
        scale,
        psi % 360.0,
        float(mq[0] - scale * (co * mp[0] - si * mp[1])),
        float(mq[1] - scale * (si * mp[0] + co * mp[1])),
    )


# ================================================================================================= input
def input_from_playback(data: Any) -> RouteInput:
    """The DRAWN polyline of a loaded trial as the solver's input: its vertices with their times and walked length;
    gaps, stops, counted yaw, counter, marks, exit time and escape through ``route_solve.route_input_arrays`` - the
    same code the placer uses (``route_input_from``)."""
    from ..localization.route_solve import route_input_arrays

    path = list(getattr(data, "path", ()) or ())
    t = np.array([p[2] for p in path], dtype=np.float64)
    x = np.array([p[0] for p in path], dtype=np.float64)
    y = np.array([p[1] for p in path], dtype=np.float64)
    if len(t) > 1:  # strictly increasing (times are rounded to 0.01 s)
        t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-6)
    src_len = np.asarray(getattr(data, "length", np.zeros(0)), dtype=np.float64)
    if len(src_len) and len(src_len) == len(data.t):
        length = np.interp(t, np.asarray(data.t, dtype=np.float64), src_len)
    else:
        length = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))]) if len(x) else np.zeros(0)
    duration = float(getattr(data, "duration", t[-1] if len(t) else 0.0))
    stops = [
        (float(s["t"]), float(s["t"]) + float(s.get("secs", 0.0)), str(s["what"]))
        for s in (getattr(data, "stops", ()) or ())
    ]
    marks = [(float(m["t"]), str(m["kind"])) for m in (getattr(data, "marks", ()) or ())]
    st = np.asarray(getattr(data, "t", np.zeros(0)), dtype=np.float64)
    cam = np.asarray(getattr(data, "cam", np.zeros(0)), dtype=np.float64)
    has_cam = len(cam) >= 2 and len(cam) == len(st)
    return route_input_arrays(
        t, x, y, length, statuses=list(getattr(data, "statuses", ()) or ()), stops=stops,
        heading_t=st if has_cam else None, heading_deg=cam if has_cam else None,
        counter=list(getattr(data, "counter", ()) or ()), marks=marks, end_t=duration,
        # the trial's moments (gates powered, a gate opened): from when the route may run past the outer wall
        cues=[(float(k["t"]), str(k["kind"])) for k in (getattr(data, "ticks", ()) or ()) if "t" in k and "kind" in k],
    )  # fmt: skip


def _counted_yaw(data: Any, at: np.ndarray) -> np.ndarray | None:
    """The SIGNED cumulative counted heading at the times ``at`` (``route_solve.counted_heading``, the one rule); None
    when the trial has no camera heading."""
    from ..localization.route_solve import counted_heading

    st = np.asarray(getattr(data, "t", np.zeros(0)), dtype=np.float64)
    cam = np.asarray(getattr(data, "cam", np.zeros(0)), dtype=np.float64)
    if len(cam) < 2 or len(cam) != len(st) or not np.isfinite(cam).all() or not len(at):
        return None
    return counted_heading(st, cam, sorted(getattr(data, "statuses", ()) or ()), at)


def showable_from(data: Any, *, gap_s: float = 1.0) -> tuple[tuple[float, float], ...]:
    """The trial-time windows whose picture may be SHOWN (``PlaybackData.frames`` holds only the safe frames)."""
    frames = getattr(data, "frames", ()) or ()
    start = int(getattr(data, "start_ns", 0))
    ts = sorted((int(f[2]) - start) / 1e9 for f in frames)
    out: list[tuple[float, float]] = []
    for v in ts:
        if out and v - out[-1][1] <= gap_s:
            out[-1] = (out[-1][0], v)
        else:
            out.append((v, v))
    return tuple((round(a, 2), round(b, 2)) for a, b in out if b - a >= 1.0)


def input_from_points(points: Sequence[tuple[float, float]]) -> RouteInput:
    """An UNTIMED route (the list's points, before the trial's timed route is loaded): pseudo-times = metres walked."""
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(xy) == 0:
        xy = np.zeros((1, 2))
    length = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))])
    t = length + np.arange(len(xy)) * 1e-6
    return RouteInput(t, xy[:, 0].copy(), xy[:, 1].copy(), length)


def edit_from_start(start: dict[str, Any] | None) -> RouteEdit:
    """The list item's ``start`` (a saved placement, old ``pins`` included) as an edit."""
    s = start or {}

    def num(k: str, d: float) -> float:
        try:
            v = float(s.get(k, d))
        except (TypeError, ValueError):
            return d
        return v if math.isfinite(v) else d

    anchors = list(re_.anchors_from(list(s.get("anchors") or [])))
    have = {round(a.t, 2) for a in anchors}
    for a in re_.anchors_from(list(s.get("pins") or [])):  # old pins become anchors (one per moment)
        if round(a.t, 2) not in have:
            anchors.append(replace(a, sigma_m=SIGMA_OBJECT))
    joins = tuple(
        tuple(sorted(float(v) for v in j))
        for j in (s.get("joins") or [])
        if isinstance(j, (list, tuple)) and len(j) > 1
    )
    splits = tuple(sorted(float(v) for v in (s.get("splits") or []) if isinstance(v, (int, float))))
    scale = num("scale", 1.0)
    return RouteEdit(
        num("x0", 0.0),
        num("y0", 0.0),
        num("psi", 0.0) % 360.0,
        min(max(scale if scale > 0 else 1.0, SIZE_RANGE[0]), SIZE_RANGE[1]),
        tuple(sorted(anchors, key=lambda a: a.t)),
        joins,
        splits,
    )


def proposals_from_suggestions(suggestions: Sequence[dict[str, Any]]) -> tuple[Proposal, ...]:
    """ADAPTER until lane ``placer`` merges: the offline alignment's candidate placements as proposals."""
    from .playback import suggestion_word

    out = []
    total = sum(max(float(s.get("mass", 0.0)), 0.0) for s in suggestions) or 1.0
    for s in suggestions:
        try:
            m = max(float(s.get("mass", 0.0)), 0.0)
            edit = RouteEdit(float(s["x0"]), float(s["y0"]), float(s["psi"]) % 360.0, 1.0)
        except (KeyError, TypeError, ValueError):
            continue
        why = f"The route search fits it here ({suggestion_word(m)})."
        out.append(Proposal(edit, min(m / total, 1.0), (why,)))
    return tuple(sorted(out, key=lambda p: -p.share))


def placer_proposals(
    inp: RouteInput, mp: Any, learned: Any, exclude: tuple[str, int] | None = None, *, strict: bool = False
) -> tuple[Proposal, ...] | None:
    """Lane ``placer``'s ``propose`` when it is there; None otherwise (the caller falls back to the suggestions).
    ``exclude`` = (session, trial start_ns): a trial placed before must not vote for its own placement. A TypeError
    is a broken contract, not a reason to fall back quietly: logged as an error, raised with ``strict`` (tests)."""
    try:
        from ..localization import route_autoplace  # type: ignore[attr-defined]
    except ImportError:
        return None
    try:
        got = route_autoplace.propose(inp, mp, learned, None, 5, exclude=exclude)
    except TypeError:
        log.exception("route_autoplace.propose does not take (inp, map, learned, edit, limit, exclude=)")
        if strict:
            raise
        return None
    except Exception:
        log.exception("automatic placement failed")
        return None
    return tuple(p for p in got if isinstance(p, Proposal))


def next_question(
    inp: RouteInput, mp: Any, learned: Any, edit: RouteEdit, proposals: tuple[Proposal, ...],
    showable: tuple[tuple[float, float], ...], exclude: tuple[str, int] | None = None,
) -> Question | None:  # fmt: skip
    """Lane ``placer``'s ``ask_next`` (raises when it is missing or fails: the caller asks in its own order). A
    TypeError (another signature) is logged as an error of its own."""
    from ..localization import route_autoplace  # type: ignore[attr-defined]

    windows = tuple(showable)

    def may_show(t: float) -> bool:  # ask_next takes a callable (review 13: the windows went over as a tuple)
        return _in_windows(float(t), windows)

    try:
        got = route_autoplace.ask_next(inp, mp, learned, edit, proposals, showable=may_show, exclude=exclude)
    except TypeError:
        log.exception(
            "route_autoplace.ask_next does not take (inp, map, learned, edit, proposals, showable=, exclude=)"
        )
        raise
    return got if isinstance(got, Question) else None


class ProposalJob:
    """Lane ``placer``'s ``propose`` off the Qt thread. A PLAIN object: the worker never holds the bridge (CLAUDE.md);
    the bridge polls ``take()`` from its refresh."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._result: tuple[str, tuple[Proposal, ...]] | None = None

    def run(self, key: str, inp: RouteInput, mp: Any, learned: Any, exclude: tuple[str, int] | None = None) -> None:
        props: tuple[Proposal, ...] = ()
        try:
            props = tuple(placer_proposals(inp, mp, learned, exclude) or ())
        except Exception:  # the page must hear that it ended, or it says "Looking for ..." for ever
            log.exception("route proposals failed")
        finally:
            with self._lock:
                self._result = (key, props)

    def take(self) -> tuple[str, tuple[Proposal, ...]] | None:
        with self._lock:
            got, self._result = self._result, None
            return got


def asker_available() -> bool:
    """Is lane ``placer``'s ``ask_next`` in this build? Else the page asks in its own order (``fallback_question``)."""
    try:
        from ..localization import route_autoplace  # type: ignore[attr-defined]
    except ImportError:
        return False
    return callable(getattr(route_autoplace, "ask_next", None))


class QuestionJob:
    """Lane ``placer``'s ``ask_next`` off the Qt thread; plain object, polled by the bridge (never holds it)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._result: tuple[str, int, Question | None, bool] | None = None

    def run(self, key: str, seq: int, inp: RouteInput, mp: Any, learned: Any, edit: RouteEdit,
            proposals: tuple[Proposal, ...], showable: tuple[tuple[float, float], ...],
            exclude: tuple[str, int] | None = None) -> None:  # fmt: skip
        ok, q = True, None
        try:
            q = next_question(inp, mp, learned, edit, proposals, showable, exclude)
        except Exception:
            log.exception("choosing the next question failed: the page asks in its own order")
            ok = False
        with self._lock:
            self._result = (key, seq, q, ok)

    def take(self) -> tuple[str, int, Question | None, bool] | None:
        with self._lock:
            got, self._result = self._result, None
            return got


# What a proposal's (calibrated) share is worth, lane placer round 2 on 600 cases with the player's anchors: below 0.2
# right 3 %, 0.2-0.5 31 %, 0.5-0.8 75 %, 0.8 and more 51 %. Not monotonic and never sure: two words, no "likely".
SHARE_GUESS = 0.5
FITS_KEYS_M = 3.0  # a guess passes this close to every keyframe of the player's: "fits your keyframes" (a fact)


def share_word(share: float, fit_m: float | None = None) -> str:
    """A proposal in words that do not overclaim. ``fit_m``: how far the guess passes from the player's keyframes at
    worst (None: there were none) - "fits your keyframes" is a statement of that measurement, never a probability."""
    if fit_m is not None and fit_m <= FITS_KEYS_M:
        return f"fits your keyframes within {max(1, math.ceil(fit_m))} m"
    return "a guess" if share >= SHARE_GUESS else "a wild guess"


# ================================================================================================= session
@dataclass(frozen=True)
class State:
    edit: RouteEdit
    handles: frozenset[float] = frozenset()  # anchor times added to hold a piece moved by hand
    auto_size: bool = False  # the size follows the keyframes (two corners tell it)
    size_by_hand: bool = False


@dataclass
class EditSession:
    """One trial's route being placed. ``apply`` changes it, ``view`` says what to draw."""

    key: str
    inp: RouteInput
    timed: bool
    outline: np.ndarray
    saved: RouteEdit | None  # what is on disk (None: never placed)
    origin: str = "centre"  # how the opening state came about: placed | proposal | suggestion | centre
    box: tuple[float, float] = (0.0, 0.0)
    marks: tuple[tuple[float, str], ...] = ()  # the player's hotkey marks (t, kind): F10 gates count as gates
    leave_from: int = -1  # first drawn vertex from which an escape may leave the map (playback.exit_from)
    untimed_stops: tuple[tuple[float, float, str], ...] = ()  # route-frame stops of an untimed route (drawn only)
    proposals: tuple[Proposal, ...] = ()
    saved_guess: bool = False  # what is on disk is the program's guess the player accepted (label "origin")
    used_guesses: list[RouteEdit] = field(default_factory=list)  # guess cards chosen; the cards may be replaced later
    draft_guess: RouteEdit | None = None  # unsaved work of an earlier run that still lay where the program put it
    state: State = field(init=False)
    opened: State = field(init=False)
    corners: np.ndarray = field(init=False)
    undo_stack: list[tuple[str, State]] = field(default_factory=list)
    redo_stack: list[tuple[str, State]] = field(default_factory=list)
    message: str = ""
    snapped: dict[str, Any] = field(default_factory=dict)
    select: str = ""
    compare: bool = False
    proposal_idx: int = -1
    # The best placement lands by itself only on a route the player has not interacted with AT ALL (lead, 2026-12-16:
    # propose() takes 0.5-3 s and once moved the route from under a generator being pressed). Any op but "view", and
    # "touch" (a press / zoom / pan / key the page handles itself), ends that for this session.
    interacted: bool = False
    looking: bool = False  # the automatic placement is being worked out (the bridge's job)
    accepted: bool = False  # "This is right" on an untouched guess: only then (or after a change) may it be saved
    fit_seq: int = 0  # bumped when a placement landed by itself: the page fits the view once
    proposal_fit: tuple[float | None, ...] = ()  # per proposal: worst distance to the player's keyframes (m)
    wall_dismissed: set[float] = field(default_factory=set)  # keyframes whose wall question was put away
    # "Help me place it" (docs/UI_DESIGN.md "Routes", outlook.md 4.1 / 4.2): one moment at a time, the route HIDDEN
    showable: tuple[tuple[float, float], ...] = ()  # trial-time windows whose picture may be shown
    exclude: tuple[str, int] | None = (
        None  # (session, trial start_ns): its own placement does not vote (route_autoplace)
    )
    external_asker: bool = False  # lane placer's ask_next chooses the questions (the bridge runs it off the Qt thread)
    guide_on: bool = False
    guide_q: Question | None = None
    guide_seq: int = 0  # the question asked for; an answer from the asker for an older one is dropped
    guide_wait: bool = False  # the asker is choosing
    guide_end: str = ""  # why there is nothing more to ask ("" = there is)
    guide_history: list[tuple[float, bool]] = field(default_factory=list)  # (moment, answered) in the order asked
    guide_avoid: set[float] = field(default_factory=set)  # moments answered "not sure" / "not a place I know"
    _gesture: tuple[str, State] | None = None
    _last: tuple[str, float] = ("", 0.0)
    _cache: tuple[tuple[RouteEdit, frozenset[float]], Solved, float] | None = None
    _warm: Solved | None = None  # the last solve of this session, handed to the next (``route_edit.solve(warm=)``)

    def __post_init__(self) -> None:
        self.outline = np.asarray(self.outline, dtype=np.float64).reshape(-1, 2)
        self.corners = corners_of(self.outline)
        start = self.saved if self.saved is not None else RouteEdit()
        self.state = self.opened = self._normal(_state_of(start))

    # ------------------------------------------------------------------------------------------------ state
    @property
    def edit(self) -> RouteEdit:
        return self.state.edit

    @property
    def dirty(self) -> bool:
        return self.state.edit != (self.saved if self.saved is not None else self.opened.edit)

    def reopen(self, saved: RouteEdit | None, origin: str, guess: bool = False) -> None:
        """The list was read again. Unsaved work stays (only what "saved" means is updated); otherwise the new saved
        state is shown. A save this page made itself, read back with fewer fields (an older backend), is not news."""
        if saved is not None and self.saved is not None and _same_placement(saved, self.saved):
            return
        if self.dirty:
            self.saved, self.saved_guess = saved, guess
            return
        if saved is None and self.saved is None and self.origin == "proposal":
            return  # the list says "nobody placed it" - the guess on screen stays the guess it is
        self.saved, self.origin, self.saved_guess = saved, origin, guess
        if saved is not None:
            self.state = self.opened = self._normal(_state_of(saved))
            self.undo_stack.clear()
            self.redo_stack.clear()

    def upgrade(self, inp: RouteInput, *, marks: tuple[tuple[float, str], ...], leave_from: int) -> None:
        """The timed route arrived for a session opened on the untimed points: the same placement, now with times."""
        self.inp, self.timed, self.marks, self.leave_from, self.untimed_stops = inp, True, marks, leave_from, ()
        self._cache = None
        if self.saved is not None and not self.dirty:
            self.state = self.opened = self._normal(_state_of(self.saved))

    def set_opening(self, edit: RouteEdit) -> None:
        """Where a route nobody placed starts (the suggestion, or the middle of the map): no change of the player's."""
        self.state = self.opened = self._normal(replace(self.state, edit=edit))

    def restore_draft(self, edit: RouteEdit, when: str = "", guess: bool = False) -> None:
        """Unsaved work of an earlier run (the app was ended without asking): back as it was, unsaved, one undo step
        from the opening state."""
        before = self.state
        st = self._normal(
            replace(_state_of(edit), auto_size=self.state.auto_size, size_by_hand=self.state.size_by_hand)
        )
        if st.edit == before.edit:
            return
        self.draft_guess = edit if guess else None
        self.undo_stack.append(("bring back the unsaved changes", before))
        self.state = st
        self._cache = None
        day = f" ({when[:10]} {when[11:16]})" if len(when) >= 16 else ""
        self.message = f"Your unsaved changes from last time{day} are back. Save them, or Reset."

    def set_proposals(self, proposals: Sequence[Proposal]) -> bool:
        """Automatic placements, best first. A route nobody placed lands on the best one only while the player has not
        interacted with it at all; afterwards a late result fills the guess cards and moves nothing. True when the
        placement changed (the page fits the view once)."""
        got = [self._rigid_proposal(p) for p in proposals]
        self.proposals = tuple(p for p, _ in got)
        self.proposal_fit = tuple(f for _, f in got)
        untouched = not self.interacted and self._gesture is None and not self.undo_stack and not self.dirty
        if not (self.proposals and self.saved is None and untouched):
            return False
        p = self.proposals[0]
        self.state = self.opened = self._normal(State(_with_proposal(self.state.edit, p.edit)))
        self.origin, self.proposal_idx = "proposal", 0
        self._cache = None
        self.fit_seq += 1
        return True

    def _rigid_proposal(self, p: Proposal) -> tuple[Proposal, float | None]:
        """A guess reduced to ONE rigid pose per piece (a fit of its drawn line at the trial's size) and two points on
        it; its elastic bends are not evidence worth keeping. With it: how far its line passes from the player's own
        keyframes at worst (None: none went in)."""
        if not self.timed or not self.inp.pieces:
            return p, None
        try:
            sol = re_.solve(self.inp, p.edit, None)
        except Exception:
            log.exception("a guess could not be solved: kept as it came")
            return p, None
        keys = [a for a in p.edit.anchors if a.source == PLAYER]
        fit = (
            max(math.dist(sol.at(a.t, self.inp.t), (a.x, a.y)) for a in keys) if keys else None
        )  # fmt: skip
        if not any(a.source == "auto" for a in p.edit.anchors):
            return p, fit
        mine = tuple(a for a in p.edit.anchors if a.source != "auto")
        pts: list[Anchor] = []
        for i0, i1 in self.inp.pieces:
            if i1 - i0 < 2:
                continue
            idx = np.arange(i0, i1)
            fake = [
                Anchor(float(self.inp.t[i]), "point", float(sol.x[i]), float(sol.y[i]), SIGMA_GUESS, None, "auto")
                for i in idx[:: max(1, len(idx) // 40)]
            ]
            pts += _rigid_guess(self.inp, fake, p.edit.scale, None, at=(i0, i1))
        return replace(p, edit=replace(p.edit, anchors=tuple(sorted(mine + tuple(pts), key=lambda a: a.t)))), fit

    def mark_saved(self) -> None:
        self.saved_guess = self.is_guess()  # before "saved" changes: it is one of the things compared with
        self.saved = self.state.edit
        self.origin = "placed"

    def is_guess(self) -> bool:
        """Does the route still lie where the PROGRAM put it? Decided by what is drawn, not by what was clicked: a new
        keyframe nobody moved, another guess chosen, a join or a saved guess opened again say nothing about the place.
        Only a keyframe of the player's, or the route drawn somewhere else, makes it theirs."""
        if any(a.source == PLAYER for a in self.edit.anchors):
            return False
        offered = [p.edit for p in self.proposals] + self.used_guesses
        made = [self._normal(State(_with_proposal(RouteEdit(), e))).edit for e in offered]
        if self.saved is None or self.saved_guess:
            made.append(self.opened.edit)
        if self.saved is not None and self.saved_guess:
            made.append(self.saved)
        if self.draft_guess is not None:
            made.append(self.draft_guess)
        here = self._drawn(self.edit, self.state.handles)
        return any(self._same_line(here, self._drawn(e, frozenset())) for e in made)

    def _drawn(self, edit: RouteEdit, handles: frozenset[float]) -> tuple[np.ndarray, np.ndarray]:
        """The line of an edit, solved apart from the page's own cache (a timed route) or placed as a whole."""
        sol = _rigid_solved(self.inp, edit)
        if self.timed:
            try:
                wall = self.outline if len(self.outline) >= 3 else None
                sol = re_.solve(self.inp, self._effective(edit, handles), wall)
            except Exception:
                log.exception("route solve failed for %s", self.key)
        return np.asarray(sol.x, dtype=np.float64), np.asarray(sol.y, dtype=np.float64)

    @staticmethod
    def _same_line(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
        return len(a[0]) == len(b[0]) and bool(np.all(np.hypot(a[0] - b[0], a[1] - b[1]) <= GUESS_SAME_M))

    # ------------------------------------------------------------------------------------------------ changes
    def _normal(self, st: State, prev: State | None = None) -> State:
        """What every state must be: anchors in time order, locks / handles only of anchors that exist, the size from
        the keyframes when it follows them - turned on by itself only by a CHANGE (``prev``) that lets two corners tell
        it for the first time. Opening a saved route, a proposal or a draft never resizes it: a saved route opened
        "Changed - not saved" at 1.53 x its size (Coal Tower, 2026-12-16)."""
        e = st.edit
        anchors = tuple(sorted(e.anchors, key=lambda a: a.t))
        times = {a.t for a in anchors}
        auto = st.auto_size
        ks = self._size_from(anchors, st.handles)
        if (
            ks is not None
            and not auto
            and not st.size_by_hand
            and prev is not None
            and self._size_from(prev.edit.anchors, prev.handles) is None
        ):
            auto = True
        scale = ks if (auto and ks is not None) else e.scale
        e = replace(e, anchors=anchors, scale=float(min(max(scale, SIZE_RANGE[0]), SIZE_RANGE[1])), psi=e.psi % 360.0)
        return replace(st, edit=e, handles=st.handles & times, auto_size=auto)

    def _size_from(self, anchors: Sequence[Anchor], handles: frozenset[float]) -> float | None:
        """The size the player's points tell: what the solver is given of them (``_effective``: the page's holds count
        only where the player has not put two keyframes)."""
        if not self.timed:
            return None
        drop = self._outvoted_holds(anchors, handles)
        return keyframe_scale(self.inp, [a for a in anchors if a.t not in drop])

    def _outvoted_holds(self, anchors: Sequence[Anchor], handles: frozenset[float]) -> set[float]:
        """The page's holds in pieces with two or more of the player's keyframes: never given to the solver there."""
        if not handles or not self.inp.pieces:
            return set()
        out: set[float] = set()
        for i0, i1 in self.inp.pieces:
            t0, t1 = float(self.inp.t[i0]), float(self.inp.t[i1 - 1])
            keys = [
                a for a in anchors
                if t0 <= a.t <= t1 and a.t not in handles and a.source != "auto" and a.kind in KEY_KINDS
            ]  # fmt: skip
            if len(keys) >= 2:
                out |= {a.t for a in anchors if a.t in handles and t0 <= a.t <= t1}
        return out

    def _change(self, words: str, new: State, *, coalesce: bool = False) -> None:
        new = self._normal(new, self.state)
        if new == self.state:
            return
        if self._gesture is None:
            now = time.monotonic()
            if not (coalesce and self._last[0] == words and now - self._last[1] < COALESCE_S):
                self.undo_stack.append((words, self.state))
                del self.undo_stack[:-UNDO_MAX]
                self.redo_stack.clear()
            self._last = (words, now)
        self.state = new

    def _refuse(self, text: str) -> None:
        self.message = text

    def apply(self, op: str, args: dict[str, Any] | None = None) -> None:
        """One gesture or command from the page. Never raises: a refused change sets ``message``."""
        a = args or {}
        if op == "touch":  # nothing changes (not even the selection): only the interaction is noted
            self.interacted = True
            self.select = ""
            return
        if op not in ("view", "end", "cancel", "compare"):  # a refusal stays said until the next change is tried
            self.message = ""
        self.select = ""
        if op not in ("snap_clear",):
            self.snapped = {}
        if self.compare and op not in ("compare", "view"):
            return self._refuse("Let go of Compare to change the route.")
        if op != "view":
            self.interacted = True
        fn = getattr(self, "_op_" + op, None)
        if fn is None:
            return
        try:
            fn(a)
        except (KeyError, TypeError, ValueError) as e:
            log.warning("route edit %s refused: %s", op, e)
            self._refuse("That change could not be made.")

    def _op_view(self, a: dict[str, Any]) -> None:
        return

    def _op_accept(self, a: dict[str, Any]) -> None:
        """ "This is right" on the guess shown: the player vouches for it, so it may be saved (and teach the map)."""
        if self.saved is None and self.origin == "proposal":
            self.accepted = True

    @property
    def can_save(self) -> bool:
        """Saving teaches the map: never our own untouched guess with one click - a change, or "This is right"."""
        return self.dirty or (self.saved is None and self.accepted)

    def _op_compare(self, a: dict[str, Any]) -> None:
        self.compare = bool(a.get("on")) and self.saved is not None

    def _op_begin(self, a: dict[str, Any]) -> None:
        self._gesture = (str(a.get("words") or "change the route"), self.state)

    def _op_end(self, a: dict[str, Any]) -> None:
        if self._gesture is None:
            return
        words, before = self._gesture
        self._gesture = None
        if self.state != before:
            self.undo_stack.append((words, before))
            del self.undo_stack[:-UNDO_MAX]
            self.redo_stack.clear()
            self._last = (words, 0.0)

    def _op_cancel(self, a: dict[str, Any]) -> None:
        if self._gesture is not None:
            self.state = self._gesture[1]
            self._gesture = None

    def _op_undo(self, a: dict[str, Any]) -> None:
        if self._gesture is not None or not self.undo_stack:
            return
        words, st = self.undo_stack.pop()
        self.redo_stack.append((words, self.state))
        self.state, self._last = st, ("", 0.0)

    def _op_redo(self, a: dict[str, Any]) -> None:
        if self._gesture is not None or not self.redo_stack:
            return
        words, st = self.redo_stack.pop()
        self.undo_stack.append((words, self.state))
        self.state, self._last = st, ("", 0.0)

    def _base(self, a: dict[str, Any]) -> State:
        """Gesture-relative changes (a drag sends its TOTAL since the press) start from the state at the press."""
        return self._gesture[1] if a.get("rel") == "gesture" and self._gesture is not None else self.state

    # ---- keyframes
    def _anchor(self, st: State, t: float) -> Anchor | None:
        return next((x for x in st.edit.anchors if abs(x.t - t) < 0.005), None)

    def _without(self, st: State, times: Sequence[float]) -> tuple[Anchor, ...]:
        return tuple(x for x in st.edit.anchors if all(abs(x.t - t) >= 0.005 for t in times))

    def _op_add_key(self, a: dict[str, Any]) -> None:
        if not self.timed:
            return self._refuse("Keyframes need the trial's timed route; it appears once the trial is learned.")
        t = min(max(float(a["t"]), float(self.inp.t[0])), float(self.inp.t[-1]))
        near = [x for x in self.edit.anchors if abs(x.t - t) < SAME_KEY_S and x.source != "auto"]
        if near:
            self.select = f"anchor:{near[0].t}"
            return self._refuse(f"There is a keyframe at {fmt_t(near[0].t)} already.")
        # a guess's own point there gives way: the player's word replaces the program's
        kept = tuple(x for x in self.edit.anchors if not (x.source == "auto" and abs(x.t - t) < SAME_KEY_S))
        if len(kept) >= re_.MAX_ANCHORS:
            return self._refuse("That is as many keyframes as a route can hold.")
        kind = str(a.get("kind") or "")
        if kind not in re_.ANCHOR_KINDS:
            kind = next(
                (w for t0, t1, w in self.inp.stops if t0 - 0.5 <= t <= t1 + 0.5 and w in ("generator", "exit_gate")),
                "point",
            )
        x, y = self.solved().at(t, self.inp.t)
        # where the PROGRAM draws the route: a draft until the player moves, locks or confirms it (review 13: saved
        # as it was, "I was here" taught the map our own guess)
        new = Anchor(round(t, 2), kind, round(x, 2), round(y, 2), SIGMA_EXACT, None, DRAFT)
        self._change(
            f"add a keyframe at {fmt_t(t)}",
            replace(self.state, edit=replace(self.edit, anchors=(*kept, new))),
        )
        self.select = f"anchor:{new.t}"

    def _op_move_anchor(self, a: dict[str, Any]) -> None:
        st = self._base(a)
        t = float(a["t"])
        old = self._anchor(st, t)
        if old is None:
            return
        if t in _locked(st):
            return self._refuse(f"The keyframe at {fmt_t(t)} is locked. Unlock it to move it.")
        x, y, what = float(a["x"]), float(a["y"]), ""
        if a.get("snap", True) and old.kind != "generator":
            r = float(a.get("snapM", 0.0))
            x, y, what = snap_point(self.outline, self.corners, x, y, r, corner=old.kind != "exit_gate")
            if what:
                self.snapped = {"what": what, "x": round(x, 2), "y": round(y, 2)}
        # `snapped` = the PAGE put it on the published outline (never the player's word about the wall: `wall` is)
        # moved with the route SHOWN: no longer a blind answer (only blind keyframes may score the program)
        new = replace(old, x=round(x, 2), y=round(y, 2), source="player", snapped=bool(what), blind=False)
        words = (
            f"move the {KIND_WORD[old.kind].lower()} at {fmt_t(t)}"
            if old.kind in ("corner", "point")
            else f"move the keyframe at {fmt_t(t)}"
        )
        self._change(
            words,
            replace(st, edit=replace(st.edit, anchors=(*self._without(st, [t]), new)), handles=st.handles - {old.t}),
            coalesce=True,
        )

    def _op_set_anchor(self, a: dict[str, Any]) -> None:
        t = float(a["t"])
        old = self._anchor(self.state, t)
        if old is None:
            return
        st, new, words = self.state, old, ""
        if "kind" in a and str(a["kind"]) in re_.ANCHOR_KINDS and a["kind"] != old.kind:
            new, words = (
                replace(new, kind=str(a["kind"])),
                f"call the keyframe at {fmt_t(t)} {KIND_WORD[str(a['kind'])].lower()}",
            )
        if "exact" in a:
            sig = SIGMA_EXACT if a["exact"] else SIGMA_ABOUT
            if abs(sig - old.sigma_m) > 1e-6:
                new, words = (
                    replace(new, sigma_m=sig),
                    f"mark the keyframe at {fmt_t(t)} {'exact' if a['exact'] else 'about here'}",
                )
        if "wall" in a and str(a["wall"]) in ("outer", "inner", "") and a["wall"] != old.wall:
            word = {"outer": "at the outer wall", "inner": "inside the level", "": "not said where"}[str(a["wall"])]
            new, words = replace(new, wall=str(a["wall"])), f"say the keyframe at {fmt_t(t)} is {word}"
        if "locked" in a and bool(a["locked"]) != old.locked:
            new, words = (
                replace(new, locked=bool(a["locked"]), source=PLAYER if a["locked"] else new.source),
                f"{'lock' if a['locked'] else 'unlock'} the keyframe at {fmt_t(t)}",
            )
        if a.get("confirm") and new.source != PLAYER:  # "It is right here"
            new, words = replace(new, source=PLAYER), f"confirm the keyframe at {fmt_t(t)}"
        if words and t in st.handles and new.source == PLAYER:  # the player's word now, not the page's hold
            st = replace(st, handles=st.handles - {t})
        if words:
            self._change(words, replace(st, edit=replace(st.edit, anchors=(*self._without(st, [t]), new))))

    def _op_wall_later(self, a: dict[str, Any]) -> None:
        """The wall question put away: not asked again for this keyframe (not an undo step: nothing changed)."""
        self.wall_dismissed.add(round(float(a["t"]), 2))

    def _op_delete_anchor(self, a: dict[str, Any]) -> None:
        t = float(a["t"])
        old = self._anchor(self.state, t)
        if old is None:
            return
        if old.t in _locked(self.state):
            return self._refuse(f"The keyframe at {fmt_t(t)} is locked. Unlock it to delete it.")
        self._change(
            f"delete the keyframe at {fmt_t(t)}",
            replace(self.state, edit=replace(self.edit, anchors=self._without(self.state, [t]))),
        )

    # ---- selections: move, turn, size about a pivot
    def _piece_anchors(self, st: State, k: int) -> list[Anchor]:
        pieces = self.inp.pieces
        if not 0 <= k < len(pieces):
            return []
        i0, i1 = pieces[k]
        lo, hi = float(self.inp.t[i0]), float(self.inp.t[i1 - 1])
        return [x for x in st.edit.anchors if lo - 1e-6 <= x.t <= hi + 1e-6]

    def _with_handles(self, st: State, k: int) -> State:
        """A piece moved by hand is held by two points ("about here") at its current place - which changes nothing
        drawn - so that it can move without its neighbours."""
        mine = self._piece_anchors(st, k)
        if len(mine) >= 2 or not self.timed:
            return st
        i0, i1 = self.inp.pieces[k]
        length = self.inp.length[i0:i1]
        if len(length) < 2 or float(length[-1] - length[0]) < 1.0:
            return st
        times = [
            float(np.interp(length[0] + f * (length[-1] - length[0]), length, self.inp.t[i0:i1])) for f in HANDLE_AT
        ]
        if mine:  # one keyframe there already: the other end, the farther one from it
            la = float(np.interp(mine[0].t, self.inp.t, self.inp.length))
            times = [max(times, key=lambda tt: abs(float(np.interp(tt, self.inp.t, self.inp.length)) - la))]
        sol = self._solve(st.edit, st.handles)[0]
        add = []
        for tt in times:
            x, y = sol.at(tt, self.inp.t)
            add.append(Anchor(round(tt, 2), "point", round(x, 2), round(y, 2), SIGMA_HANDLE, None, HOLD))
        return replace(
            st, edit=replace(st.edit, anchors=(*st.edit.anchors, *add)), handles=st.handles | {h.t for h in add}
        )

    def _hold_neighbourhood(self, st: State, visits: Sequence[float]) -> State:
        """One generator / gate moved: only its NEIGHBOURHOOD bends. The stops before and after it in its piece and
        the piece's ends are held where they are drawn (handles, which changes nothing drawn), unless a keyframe
        already holds that stretch. Only in a piece the player has put somewhere (a saved placement, a keyframe, a move
        by hand): on a guess the one point they know carries its piece along, as it should.

        Why it stays (lead, M16): a saved placement is evidence - the page's statement that the rest of the piece is
        where the player left it, not the solver's choice. Holds only the dragged piece, are never learned from (saved
        as source "auto", read back as holds) and never outvote the player: in a piece with two of the player's
        keyframes they are not given to the solver (``_effective``). Guard:
        tests/test_ui_route_editor.py::test_a_drop_never_moves_a_piece_that_was_not_touched_and_has_two_keyframes."""
        if not self.timed:
            return st
        touched = self._touched(st)
        sol = self._solve(st.edit, st.handles)[0]
        have = [x.t for x in st.edit.anchors]
        mine = {round(v, 2) for v in visits}
        stops = sorted({round(t0, 2) for t0, _t1, w in self.inp.stops if w in ("generator", "exit_gate")} - mine)
        add: list[Anchor] = []
        for k in sorted({piece_index(self.inp, v) for v in visits}):
            if touched is not None and k not in touched:
                continue
            i0, i1 = self.inp.pieces[k]
            t0, t1 = float(self.inp.t[i0]), float(self.inp.t[i1 - 1])
            first, last = (
                min(v for v in visits if piece_index(self.inp, v) == k),
                max(v for v in visits if piece_index(self.inp, v) == k),
            )
            before = [t for t in stops if t0 <= t < first]
            after = [t for t in stops if last < t <= t1]
            holds = [t0, t1, *before[-1:], *after[:1]]
            for tt in holds:
                if any(abs(tt - h) < HOLD_NEAR_S for h in [*have, *visits, *(x.t for x in add)]):
                    continue
                x, y = sol.at(tt, self.inp.t)
                add.append(Anchor(round(tt, 2), "point", round(x, 2), round(y, 2), SIGMA_HOLD, None, HOLD))
        if add:
            st = replace(
                st, edit=replace(st.edit, anchors=(*st.edit.anchors, *add)), handles=st.handles | {h.t for h in add}
            )
        return st

    def _op_transform(self, a: dict[str, Any]) -> None:
        target = str(a.get("target") or "route")
        dx, dy = float(a.get("dx", 0.0)), float(a.get("dy", 0.0))
        dpsi, k = float(a.get("dpsi", 0.0)), float(a.get("k", 1.0))
        px, py = float(a.get("px", 0.0)), float(a.get("py", 0.0))
        words = str(a.get("words") or "")
        if not all(math.isfinite(v) for v in (dx, dy, dpsi, k, px, py)) or k <= 0:
            return
        base = self._base(a)
        moving = abs(dx) > 1e-9 or abs(dy) > 1e-9
        if target == "route":
            inside = list(base.edit.anchors)
            name = "the whole route"
        elif target.startswith("piece:"):
            kp = int(target.split(":")[1])
            if abs(k - 1.0) > 1e-9:
                return self._refuse("Size is the same for the whole route (it is the walking speed).")
            base = self._with_handles(base, kp)
            inside = self._piece_anchors(base, kp)
            name = f"piece {kp + 1}"
        elif target.startswith("anchor:"):
            t = float(target.split(":")[1])
            old = self._anchor(base, t)
            if old is None:
                return
            if old.t in _locked(base):
                return self._refuse(f"The keyframe at {fmt_t(t)} is locked. Unlock it to move it.")
            x, y = old.x + dx, old.y + dy
            new = replace(old, x=round(x, 2), y=round(y, 2), source="player", blind=False)
            self._change(
                words or f"move the keyframe at {fmt_t(t)}",
                replace(base, edit=replace(base.edit, anchors=(*self._without(base, [t]), new))),
                coalesce=a.get("rel") != "gesture",
            )
            return
        elif target.startswith("object:"):
            g = self._group(float(target.split(":")[1]))
            if g is None:
                return
            ox, oy = self._object_xy(g, base)
            self._move_object(g, ox + dx, oy + dy, words, base=base, coalesce=a.get("rel") != "gesture")
            return
        else:
            return
        locked = [x for x in inside if x.t in _locked(base)]
        if len(locked) >= 2:
            return self._refuse(f"Two locked keyframes hold {name}. Unlock one to move it.")
        if len(locked) == 1:
            if moving:
                return self._refuse(
                    f"The keyframe at {fmt_t(locked[0].t)} is locked: {name} can turn about it, not move. "
                    f"Unlock it to move {name}."
                )
            px, py = locked[0].x, locked[0].y
        times = {x.t for x in inside if x.t not in _locked(base)}
        e = base.edit
        if target == "route":
            scale = min(max(e.scale * k, SIZE_RANGE[0]), SIZE_RANGE[1])
            k = scale / e.scale
            x0, y0 = similarity(e.x0, e.y0, dx=dx, dy=dy, dpsi=dpsi, k=k, px=px, py=py)
            e = replace(e, x0=x0, y0=y0, psi=(e.psi + dpsi) % 360.0, scale=scale)
        moved = []
        for x in e.anchors:
            if x.t in times:
                nx, ny = similarity(x.x, x.y, dx=dx, dy=dy, dpsi=dpsi, k=k, px=px, py=py)
                moved.append(replace(x, x=round(nx, 3), y=round(ny, 3), blind=False))  # moved with the route shown
            else:
                moved.append(x)
        e = replace(e, anchors=tuple(moved))
        new = replace(base, edit=e)
        if target == "route" and abs(k - 1.0) > 1e-9:
            new = replace(new, auto_size=False, size_by_hand=True)
        if not words:
            words = ("size " if abs(k - 1) > 1e-9 else "turn " if abs(dpsi) > 1e-9 else "move ") + name
        self._change(words, new, coalesce=a.get("rel") != "gesture")

    def _op_set_placement(self, a: dict[str, Any]) -> None:
        """Whole-route numbers (typed, or a guess picked): the player's keyframes stay, a guess's own points go."""
        e = self.edit
        scale = float(a.get("scale", e.scale))
        new = replace(
            e,
            x0=float(a.get("x0", e.x0)),
            y0=float(a.get("y0", e.y0)),
            psi=float(a.get("psi", e.psi)) % 360.0,
            scale=min(max(scale, SIZE_RANGE[0]), SIZE_RANGE[1]),
        )
        st = replace(self.state, edit=new)
        if abs(new.scale - e.scale) > 1e-9:
            st = replace(st, auto_size=False, size_by_hand=True)
        self._change(str(a.get("words") or "set the route's numbers"), st)

    def _op_size_from_keys(self, a: dict[str, Any]) -> None:
        on = bool(a.get("on", True))
        if on and keyframe_scale(self.inp, self.edit.anchors) is None:
            return self._refuse(f"Two keyframes at least {KEY_SIZE_SPAN_M:.0f} m apart (two corners) tell the size.")
        self._change(
            "size from your keyframes" if on else "size set by hand",
            replace(self.state, auto_size=on, size_by_hand=not on),
        )

    def _op_proposal(self, a: dict[str, Any]) -> None:
        i = int(a["i"])
        if not 0 <= i < len(self.proposals):
            return
        if self.proposals[i].edit not in self.used_guesses:
            self.used_guesses.append(self.proposals[i].edit)
        new = _with_proposal(self.edit, self.proposals[i].edit)
        if any(x.source == DRAFT for x in new.anchors):
            # a keyframe nobody has moved lay on the guess before: it goes along, it does not hold the old place
            x_, y_ = self._drawn(
                replace(new, anchors=tuple(x for x in new.anchors if x.source != DRAFT)), self.state.handles
            )
            t_ = self.inp.t
            new = replace(new, anchors=tuple(
                replace(x, x=float(np.interp(x.t, t_, x_)), y=float(np.interp(x.t, t_, y_)))
                if x.source == DRAFT else x for x in new.anchors
            ))  # fmt: skip
        self._change(f"use guess {i + 1}", replace(self.state, edit=new))
        self.proposal_idx = i

    def _op_best_fit(self, a: dict[str, Any]) -> None:
        """Keep the player's keyframes and fit the route's placement and size to them (the piece with the widest spread
        of keyframes decides; the solver fits the other pieces to their own)."""
        # only what the player said: a keyframe nobody has moved lies where the program drew the route
        if not any(x.source == PLAYER for x in self.edit.anchors):
            if any(x.source == DRAFT for x in self.edit.anchors):
                return self._refuse("Drag a keyframe to where you were first, or press “It is right here”.")
            return self._refuse("Add a keyframe first: pause where you know the place, press “I was here”.")
        best, spread = None, -1.0
        for k in range(len(self.inp.pieces)):
            got = [x for x in self._piece_anchors(self.state, k) if x.source == PLAYER]
            if not got:
                continue
            q = np.array([(x.x, x.y) for x in got])
            sp = float(np.ptp(q, axis=0).max()) if len(got) > 1 else 0.0
            if sp > spread:
                best, spread = got, sp
        assert best is not None
        p = np.array([_route_at(self.inp, x.t) for x in best])
        q = np.array([(x.x, x.y) for x in best])
        e = self.edit
        if len(best) >= 2 and spread >= 2.0:
            scale, psi, tx, ty = fit_similarity(p, q, np.array([1.0 / x.sigma_m**2 for x in best]))
            if spread < KEY_SIZE_SPAN_M:
                scale = e.scale  # too close together to tell the size
                co, si = _rot(psi)
                tx = float(q[:, 0].mean() - scale * (co * p[:, 0].mean() - si * p[:, 1].mean()))
                ty = float(q[:, 1].mean() - scale * (si * p[:, 0].mean() + co * p[:, 1].mean()))
        else:
            scale, psi = e.scale, e.psi
            co, si = _rot(psi)
            tx, ty = q[0, 0] - scale * (co * p[0, 0] - si * p[0, 1]), q[0, 1] - scale * (si * p[0, 0] + co * p[0, 1])
        auto = [x for x in e.anchors if x.source == "auto"]
        new = replace(
            e, x0=float(tx), y0=float(ty), psi=psi, scale=scale, anchors=tuple(x for x in e.anchors if x not in auto)
        )
        self._change(
            "fit the route to your keyframes",
            replace(self.state, edit=new, auto_size=spread >= KEY_SIZE_SPAN_M, size_by_hand=False),
        )

    # ---- generators and gates
    def groups(self, edit: RouteEdit | None = None) -> tuple[ObjectGroup, ...]:
        if not self.timed:
            return ()
        try:
            return tuple(self._solve(edit or self.edit)[0].objects) or re_.group_objects(self.inp, edit or self.edit)
        except Exception:
            log.exception("object groups failed")
            return ()

    def _group(self, t: float, edit: RouteEdit | None = None) -> ObjectGroup | None:
        return next((g for g in self.groups(edit) if any(abs(v - t) < 0.005 for v in g.visits)), None)

    def _object_xy(self, g: ObjectGroup, st: State | None = None) -> tuple[float, float]:
        st = st or self.state
        mine = [self._anchor(st, v) for v in g.visits]
        got = [x for x in mine if x is not None]
        if got:
            return float(np.mean([x.x for x in got])), float(np.mean([x.y for x in got]))
        sol = self._solve(st.edit, st.handles)[0]
        pts = [sol.at(v, self.inp.t) for v in g.visits]
        return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))

    def _name(self, g: ObjectGroup, edit: RouteEdit | None = None) -> str:
        same = [x for x in self.groups(edit) if x.kind == g.kind]
        n = next((i + 1 for i, x in enumerate(same) if x.visits[0] == g.visits[0]), 0)
        return f"{KIND_WORD.get(g.kind, g.kind).lower()} {n}"

    def _move_object(
        self,
        g: ObjectGroup,
        x: float,
        y: float,
        words: str = "",
        *,
        base: State | None = None,
        snap: bool = False,
        snap_m: float = 0.0,
        coalesce: bool = False,
        on_wall: bool = False,
    ) -> None:
        st = base or self.state
        if any(v in _locked(st) for v in g.visits):
            return self._refuse(f"{self._name(g).capitalize()} is locked. Unlock it to move it.")
        what = ""
        if snap and g.kind == "exit_gate":
            x, y, what = snap_point(self.outline, self.corners, x, y, snap_m, corner=False)
            if what:
                self.snapped = {"what": what, "x": round(x, 2), "y": round(y, 2)}
        st = self._hold_neighbourhood(st, g.visits)
        was = {round(v, 2): self._anchor(st, v) for v in g.visits}
        put = [
            Anchor(
                round(v, 2),
                g.kind,
                round(x, 2),
                round(y, 2),
                SIGMA_OBJECT,
                wall=(was[round(v, 2)].wall if was[round(v, 2)] else ""),
                snapped=bool(what) or on_wall,
            )
            for v in g.visits
        ]
        self._change(
            words or f"move {self._name(g)}",
            replace(
                st,
                edit=replace(st.edit, anchors=(*self._without(st, g.visits), *put)),
                handles=frozenset(h for h in st.handles if all(abs(h - v) >= 0.005 for v in g.visits)),
            ),
            coalesce=coalesce,
        )

    def _op_object_move(self, a: dict[str, Any]) -> None:
        base = self._base(a)
        g = self._group(float(a["t"]), base.edit)
        if g is not None:
            self._move_object(
                g,
                float(a["x"]),
                float(a["y"]),
                str(a.get("words") or ""),
                base=base,
                snap=bool(a.get("snap", True)),
                snap_m=float(a.get("snapM", 0.0)),
                coalesce=True,
            )

    def _op_object_here(self, a: dict[str, Any]) -> None:
        """ "It is right here": the object stays where it is drawn, now as the player's word."""
        g = self._group(float(a["t"]))
        if g is not None:
            x, y = self._object_xy(g)
            self._move_object(g, x, y, f"confirm {self._name(g)}")

    def _op_object_reset(self, a: dict[str, Any]) -> None:
        g = self._group(float(a["t"]))
        if g is None:
            return
        if any(v in _locked(self.state) for v in g.visits):
            return self._refuse(f"{self._name(g).capitalize()} is locked. Unlock it first.")
        self._change(
            f"put {self._name(g)} back on the route",
            replace(self.state, edit=replace(self.edit, anchors=self._without(self.state, g.visits))),
        )

    def _op_merge(self, a: dict[str, Any]) -> None:
        """Two generators (or gates) are one: their visits join, and the one dropped onto keeps its place."""
        ga, gb = self._group(float(a["a"])), self._group(float(a["b"]))
        if ga is None or gb is None or ga.visits == gb.visits:
            return
        if ga.kind != gb.kind:
            return self._refuse("A generator and an exit gate cannot be one object.")
        words = f"join {self._name(ga)} and {self._name(gb)}"
        visits = tuple(sorted({*ga.visits, *gb.visits}))
        e = self.edit
        joins = (*tuple(j for j in e.joins if not set(j) <= set(visits)), visits)
        splits = tuple(s for s in e.splits if all(abs(s - v) >= 0.005 for v in visits))
        st = replace(self.state, edit=replace(e, joins=joins, splits=splits))
        anchored = [g for g in (gb, ga) if any(self._anchor(self.state, v) for v in g.visits)]
        if anchored:  # the merged object sits where the player put one of them (the target first)
            x, y = self._object_xy(anchored[0])
            put = [Anchor(round(v, 2), ga.kind, round(x, 2), round(y, 2), SIGMA_OBJECT) for v in visits]
            st = replace(st, edit=replace(st.edit, anchors=(*self._without(st, visits), *put)))
        self._change(words, st)

    def _op_split(self, a: dict[str, Any]) -> None:
        """One visit is NOT the object it was grouped with."""
        t = float(a["t"])
        g = self._group(t)
        if g is None or len(g.visits) < 2:
            return
        e = self.edit
        joins = tuple(tuple(v for v in j if abs(v - t) >= 0.005) for j in e.joins)
        joins = tuple(j for j in joins if len(j) > 1)
        anchors = (
            self._without(self.state, [t])
            if self._anchor(self.state, t) and self._anchor(self.state, t).kind == g.kind
            else e.anchors
        )
        new = replace(e, joins=joins, splits=tuple(sorted({*e.splits, round(t, 2)})), anchors=anchors)
        self._change(f"split the visit at {fmt_t(t)} from {self._name(g)}", replace(self.state, edit=new))

    def _op_keep_apart(self, a: dict[str, Any]) -> None:
        g = self._group(float(a["t"]))
        if g is None or len(g.visits) < 2:
            return
        e = self.edit
        rest = [round(v, 2) for v in g.visits[1:]]
        joins = tuple(j for j in e.joins if not any(abs(v - w) < 0.005 for v in j for w in g.visits))
        self._change(
            f"keep the visits of {self._name(g)} apart",
            replace(self.state, edit=replace(e, joins=joins, splits=tuple(sorted({*e.splits, *rest})))),
        )

    def _op_join(self, a: dict[str, Any]) -> None:
        g = self._group(float(a["t"]))
        if g is None or len(g.visits) < 2:
            return
        e = self.edit
        visits = tuple(sorted(round(v, 2) for v in g.visits))
        joins = (*tuple(j for j in e.joins if not set(j) <= set(visits)), visits)
        self._change(f"confirm {self._name(g)} is one", replace(self.state, edit=replace(e, joins=joins)))

    def _op_gate_to_wall(self, a: dict[str, Any]) -> None:
        g = self._group(float(a["t"]))
        if g is None or len(self.outline) < 3:
            return
        x, y = self._object_xy(g)
        wx, wy, _d = wall_point(self.outline, x, y)
        self._move_object(g, wx, wy, f"put {self._name(g)} on the wall", on_wall=True)

    # ---- resets
    def _op_reset(self, a: dict[str, Any]) -> None:
        target = str(a.get("target") or "route")
        base = self.saved if self.saved is not None else self.opened.edit
        st = self.state
        if target == "route":
            keep = [x for x in st.edit.anchors if x.t in _locked(st)]
            back = tuple(x for x in base.anchors if all(abs(x.t - k.t) >= 0.005 for k in keep)) + tuple(keep)
            self._change(
                "reset everything",
                replace(st, edit=replace(base, anchors=back), handles=frozenset(), auto_size=False, size_by_hand=False),
            )
        elif target.startswith("piece:"):
            k = int(target.split(":")[1])
            if not 0 <= k < len(self.inp.pieces):
                return
            i0, i1 = self.inp.pieces[k]
            lo, hi = float(self.inp.t[i0]) - 1e-6, float(self.inp.t[i1 - 1]) + 1e-6
            keep = [x for x in st.edit.anchors if not lo <= x.t <= hi or x.t in _locked(st)]
            back = [x for x in base.anchors if lo <= x.t <= hi and all(abs(x.t - y.t) >= 0.005 for y in keep)]
            self._change(f"reset piece {k + 1}", replace(st, edit=replace(st.edit, anchors=tuple(keep + back))))
        elif target.startswith("anchor:"):
            t = float(target.split(":")[1])
            if t in _locked(st):
                return self._refuse(f"The keyframe at {fmt_t(t)} is locked. Unlock it to reset it.")
            was = next((x for x in base.anchors if abs(x.t - t) < 0.005), None)
            anchors = self._without(st, [t]) + ((was,) if was else ())
            self._change(f"reset the keyframe at {fmt_t(t)}", replace(st, edit=replace(st.edit, anchors=anchors)))
        elif target.startswith("object:"):
            g = self._group(float(target.split(":")[1]))
            if g is None:
                return
            was = [x for x in base.anchors if any(abs(x.t - v) < 0.005 for v in g.visits)]
            self._change(
                f"reset {self._name(g)}",
                replace(st, edit=replace(st.edit, anchors=self._without(st, g.visits) + tuple(was))),
            )

    # ------------------------------------------------------------------------------------------------ solve
    # ---- "Help me place it": where were you here?
    def _op_guide_start(self, a: dict[str, Any]) -> None:
        if not self.timed:
            return self._refuse("Questions need the trial's timed route; it appears once the trial is learned.")
        if not self.showable:
            return self._refuse("This trial has no picture that can be shown, so there is nothing to ask about.")
        self.guide_on, self.guide_end = True, ""
        self._next_question()

    def _op_guide_stop(self, a: dict[str, Any]) -> None:
        self.guide_on, self.guide_q, self.guide_wait, self.guide_end = False, None, False, ""
        self.guide_seq += 1

    def _op_guide_skip(self, a: dict[str, Any]) -> None:
        """ "Not sure, another one" / "Not a place I know": the moment is not asked again."""
        if not self.guide_on or self.guide_q is None:
            return
        self.guide_avoid.add(round(self.guide_q.t, 2))
        self.guide_history.append((round(self.guide_q.t, 2), False))
        self._next_question()

    def _op_guide_answer(self, a: dict[str, Any]) -> None:
        """The player's click, confirmed: a keyframe placed BLIND (the route was hidden) at the question's moment."""
        if not self.guide_on or self.guide_q is None:
            return
        t = round(self.guide_q.t, 2)
        x, y = float(a["x"]), float(a["y"])
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        kind = next(
            (w for t0, t1, w in self.inp.stops if t0 - 0.5 <= t <= t1 + 0.5 and w in ("generator", "exit_gate")),
            "point",
        )
        old = next((v for v in self.edit.anchors if abs(v.t - t) < SAME_KEY_S), None)
        new = Anchor(t, kind, round(x, 2), round(y, 2), SIGMA_EXACT, blind=True)
        times = [old.t] if old is not None else []
        st = replace(self.state, edit=replace(self.edit, anchors=(*self._without(self.state, times), new)))
        self._change(f"say where you were at {fmt_t(t)}", replace(st, handles=st.handles - set(times)))
        self.guide_history.append((t, True))
        self._next_question()

    def _op_guide_back(self, a: dict[str, Any]) -> None:
        """Back: the previous question again; its answer (if there was one) is taken back."""
        if not self.guide_on or not self.guide_history:
            return
        t, answered = self.guide_history.pop()
        self.guide_avoid.discard(t)
        if answered:
            old = self._anchor(self.state, t)
            if old is not None and old.blind:
                st = replace(self.state, edit=replace(self.edit, anchors=self._without(self.state, [t])))
                self._change(f"take back the answer at {fmt_t(t)}", st)
        q = self.guide_q
        self.guide_seq += 1
        self.guide_wait, self.guide_end = False, ""
        self.guide_q = Question(t, "You were asked this one before.", q.spread_m if q is not None else 0.0)

    def _next_question(self) -> None:
        self.guide_seq += 1
        self.guide_q, self.guide_end = None, ""
        if self.external_asker:
            self.guide_wait = True  # the bridge runs ask_next and calls set_question
            return
        self.set_question(self.guide_seq, None, asked=False)

    def set_question(self, seq: int, q: Question | None, *, asked: bool = True) -> bool:
        """The next question (from ``ask_next``, or None: the page's own order). False when it came for an older one."""
        if seq != self.guide_seq or not self.guide_on:
            return False
        self.guide_wait = False
        if q is not None and not self._askable(q.t):
            q, asked = None, False  # a moment whose picture may not be shown: the page's own order instead
        if q is None and asked and self._every_piece_answered():
            self.guide_end = (
                "good"  # the asker has nothing that would help: the placement is as good as questions make it
            )
            return True
        # None while a piece has no point of the player's: the automatic placements AGREE, which does not make them
        # right (shares stay under 0.5 on real trials) - the page's own order asks for that piece first
        if q is None:
            q = fallback_question(self.inp, self.edit, self.showable, self._asked_times())
            if q is None:
                self.guide_end = "asked"  # the fixed order is through
        self.guide_q = q
        return True

    def _every_piece_answered(self) -> bool:
        player = [v.t for v in self.edit.anchors if v.source == "player" and v.t not in self.state.handles]
        return all(
            any(float(self.inp.t[i0]) <= t <= float(self.inp.t[i1 - 1]) for t in player) for i0, i1 in self.inp.pieces
        )

    def _asked_times(self) -> set[float]:
        return {t for t, _ in self.guide_history} | self.guide_avoid

    def _askable(self, t: float) -> bool:
        return _in_windows(t, self.showable) and all(abs(t - v) >= 4.0 for v in self.guide_avoid)

    def guide_status(self, st: State) -> dict[str, Any]:
        """How sure the placement is from the player's own answers, in words: per piece, and whether it is enough."""
        words, enough, n_long = [], True, 0
        player = [v for v in st.edit.anchors if v.source == "player" and v.t not in st.handles]
        for k, (i0, i1) in enumerate(self.inp.pieces):
            walked = float(self.inp.length[i1 - 1] - self.inp.length[i0]) if len(self.inp.length) else 0.0
            if walked < GUIDE_PIECE_M:
                continue
            n_long += 1
            mine = [v for v in player if piece_index(self.inp, v.t) == k]
            within = _within_m(self.inp, mine)
            if within is None:
                enough = False
                words.append(f"Piece {k + 1}: {'not placed yet' if not mine else 'can still turn about your answer'}")
            else:
                enough &= within <= GUIDE_GOOD_M
                words.append(f"Piece {k + 1}: within about {within:.0f} m")
        left = None
        if self.proposals and player:
            left = sum(1 for p in self.proposals if _fits_answers(self.inp, p.edit, player))
        spread = self.guide_q.spread_m if self.guide_q is not None and self.guide_q.spread_m > 0 else None
        if spread is not None and spread <= GUIDE_GOOD_M:
            enough = True
        return {"pieces": words, "enough": enough and n_long > 0, "left": left, "spread": spread}

    def _solve(self, edit: RouteEdit, handles: frozenset[float] | None = None) -> tuple[Solved, float]:
        if handles is None:
            handles = self.state.handles if edit == self.state.edit else frozenset()
        if self._cache is not None and self._cache[0] == (edit, handles):
            return self._cache[1], self._cache[2]
        t0 = time.perf_counter()
        sol = None
        try:
            eff = self._effective(edit, handles)
            # warm: the last result of THIS session (one route input, one outline): the solver reuses what did not
            # change and checks the input itself - bit-identical to a cold solve, a drag step 5-8 ms instead of 12-16
            sol = re_.solve(self.inp, eff, self.outline if len(self.outline) >= 3 else None, warm=self._warm)
            n = len(self.inp.t)
            if len(sol.x) != n or len(sol.y) != n or not (np.isfinite(sol.x).all() and np.isfinite(sol.y).all()):
                raise ValueError("the solver returned a route of another length or non-finite points")
        except Exception:
            log.exception("route solve failed for %s", self.key)
            sol = _rigid_solved(self.inp, edit)
        self._warm = sol if sol.warm is not None else None
        ms = (time.perf_counter() - t0) * 1000.0
        self._cache = ((edit, handles), sol, ms)
        return sol, ms

    def _effective(self, edit: RouteEdit, handles: frozenset[float]) -> RouteEdit:
        """What the solver gets. Per piece, with the player's own points (keyframes, generators / gates they put; not
        the page's holds): none - the guess's points as they are (re-placed at the route's size); one - the guess's
        points move so that the piece keeps its own turn and passes through that point; two or more - no guess points
        and no page-made holds in that piece (the player's word alone). Pure: the stored edit is never changed, so
        removing a keyframe or undo gives exactly the state before."""
        autos = [a for a in edit.anchors if a.source == "auto"]
        if not self.timed or not self.inp.pieces:
            return edit
        rest = [a for a in edit.anchors if a.source != "auto"]
        mine = [a for a in rest if a.t not in handles]
        drop = self._outvoted_holds(edit.anchors, handles)  # holds never outvote two keyframes of the player's
        keep: list[Anchor] = []
        for i0, i1 in self.inp.pieces:
            t0, t1 = float(self.inp.t[i0]), float(self.inp.t[i1 - 1])
            pts = [a for a in mine if t0 <= a.t <= t1]
            au = [a for a in autos if t0 <= a.t <= t1]
            if not au or len(pts) >= 2:
                continue
            keep += _rigid_guess(self.inp, au, edit.scale, pts[0] if pts else None)
        out = sorted([a for a in rest if a.t not in drop] + keep, key=lambda a: a.t)
        eff = replace(edit, anchors=tuple(out)) if (autos or drop) else edit
        return self._base_from_anchors(eff, handles)

    def _base_from_anchors(self, edit: RouteEdit, handles: frozenset[float]) -> RouteEdit:
        """The placement the solver starts from agrees with what the first piece's points say: the solver takes the
        placement's turn (and size) as a PRIOR, and a guess's turn left there bent the route between two perfect
        keyframes (25 deg off: median 6.5 m, 77 m at the piece's end; M16 solver round 2). Turn and place only, from a
        rigid fit at the route's size of the first piece's keyframes (the player's, or the guess's own) when two of them
        are far enough apart; a moved generator bends its stretch and the page's holds keep the rest, neither re-turns
        the route. The size is the page's auto size (``_normal``)."""
        i0, i1 = self.inp.pieces[0]
        t0, t1 = float(self.inp.t[i0]), float(self.inp.t[i1 - 1])
        pts = [a for a in edit.anchors if t0 <= a.t <= t1 and a.kind in KEY_KINDS and a.t not in handles]
        if len(pts) < 2:
            return edit
        q = np.array([complex(a.x, a.y) for a in pts])
        if float(np.max(np.abs(q - q.mean()))) * 2.0 < KEY_SIZE_SPAN_M:
            return edit
        p = np.array([complex(*_route_at(self.inp, a.t)) for a in pts]) * edit.scale
        w = np.array([1.0 / max(a.sigma_m, 0.1) ** 2 for a in pts])
        pc, qc = np.sum(w * p) / w.sum(), np.sum(w * q) / w.sum()
        rot = np.sum(w * (q - qc) * np.conj(p - pc))
        if abs(rot) < 1e-9:
            return edit
        rot /= abs(rot)
        tr = qc - rot * pc
        return replace(
            edit, x0=float(tr.real), y0=float(tr.imag), psi=math.degrees(math.atan2(rot.imag, rot.real)) % 360.0
        )

    def solved(self) -> Solved:
        return self._solve(self.edit)[0]

    def _touched(self, st: State) -> set[int] | None:
        """The pieces the player has put somewhere (None: all of them). A saved placement is the player's; a guess is
        nobody's until a keyframe is made, an object or a piece is moved, or the whole route is moved by hand."""
        if self.origin == "placed" or not self.timed:
            return None
        e = st.edit

        def spot(r: RouteEdit) -> tuple[float, ...]:
            return (round(r.x0, 3), round(r.y0, 3), round(r.psi % 360.0, 2), round(r.scale, 4))

        guesses = {spot(self.opened.edit), *(spot(_with_proposal(e, p.edit)) for p in self.proposals)}
        if spot(e) not in guesses:
            return None
        return {piece_index(self.inp, x.t) for x in e.anchors if x.source != "auto"}

    # ------------------------------------------------------------------------------------------------ view
    def view(self) -> dict[str, Any]:
        """Everything the page draws, plain types only. Indices run into the DRAWN polyline (``pb.path``)."""
        t_start = time.perf_counter()
        st = State(self.saved) if self.compare and self.saved is not None else self.state
        edit = st.edit
        sol, ms = self._solve(edit, st.handles)
        inp = self.inp
        xs, ys = np.round(sol.x, 2), np.round(sol.y, 2)
        pieces = []
        for k, (i0, i1) in enumerate(inp.pieces):
            mine = self._piece_anchors(st, k)
            locked = [x for x in mine if x.t in _locked(st)]
            player = [x for x in mine if x.source == "player" and x.t not in st.handles]
            if locked:
                pv, why = (locked[0].x, locked[0].y), "about the locked keyframe"
            elif len(player) == 1:
                pv, why = (player[0].x, player[0].y), "about your keyframe"
            else:
                pv, why = (float(xs[i0:i1].mean()), float(ys[i0:i1].mean())), "about its middle"
            pieces.append(
                {
                    "k": k,
                    "i0": i0,
                    "i1": i1,
                    "t0": round(float(inp.t[i0]), 2),
                    "t1": round(float(inp.t[i1 - 1]), 2),
                    "turn": round(float(sol.turn[(i0 + i1 - 1) // 2]) % 360.0, 1),
                    "anchors": len(mine),
                    "locked": len(locked),
                    "px": round(pv[0], 2),
                    "py": round(pv[1], 2),
                    "pivotWhy": why,
                    "handles": sum(1 for x in mine if x.t in st.handles),
                }
            )
        locked_all = [x for x in edit.anchors if x.t in _locked(st)]
        if len(locked_all) == 1:
            rp, rwhy = (locked_all[0].x, locked_all[0].y), "about the locked keyframe"
        else:
            rp, rwhy = (float(xs.mean()), float(ys.mean())) if len(xs) else (0.0, 0.0), "about its middle"
        links = []
        mine_k = {piece_index(inp, x.t) for x in edit.anchors if x.source != "auto"}
        for lk in sol.links:
            dist = math.hypot(lk.bx - lk.ax, lk.by - lk.ay)
            word = WHY_WORD.get(lk.why, lk.why.capitalize())
            ka, kb = piece_index(inp, lk.t0), piece_index(inp, lk.t1)
            # a distance only between two pieces the PLAYER put somewhere: otherwise it is where they happen to lie
            known = ka in mine_k and kb in mine_k
            label = f"{word} {lk.t1 - lk.t0:.0f} s" + (f" · {dist:.0f} m" if known else "")
            if known and not lk.ok:
                label += f" (the killer walks {lk.limit_m:.0f} m at most)"
            links.append(
                {
                    "t0": round(lk.t0, 2),
                    "t1": round(lk.t1, 2),
                    "ax": round(lk.ax, 2),
                    "ay": round(lk.ay, 2),
                    "bx": round(lk.bx, 2),
                    "by": round(lk.by, 2),
                    "why": lk.why,
                    "limit": round(lk.limit_m, 1),
                    "dist": round(dist, 1),
                    "known": known,
                    "ok": bool(lk.ok) or not known,
                    "label": label,
                    "pieceA": ka,
                    "pieceB": kb,
                }
            )
        objects, gens_xy, gates_xy = self._objects_view(st, sol)
        anchors = []
        object_kinds = ("generator", "exit_gate")
        stop_ts = {round(t0, 2) for t0, _t1, w in inp.stops if w in object_kinds}
        for x in edit.anchors:
            rx, ry = sol.at(x.t, inp.t)
            miss = float(sol.residual_m.get(x.t, math.hypot(rx - x.x, ry - x.y)))
            anchors.append(
                {
                    "t": x.t,
                    "kind": x.kind,
                    "x": round(x.x, 2),
                    "y": round(x.y, 2),
                    "rx": round(rx, 2),
                    "ry": round(ry, 2),
                    "sigma": round(x.sigma_m, 2),
                    "exact": x.sigma_m <= SIGMA_EXACT + 1e-6,
                    "locked": x.t in _locked(st),
                    "handle": x.t in st.handles,
                    # a hold the page put on a generator / gate stop: the object's marker is the thing to click
                    # a guess's own points are how the program placed it, not keyframes: never drawn or grabbed
                    # (34 rings and "Keyframes (34)" on Sanctum after the placer merge)
                    "hidden": (x.t in st.handles and round(x.t, 2) in stop_ts) or x.source == "auto",
                    "source": x.source,
                    "draft": x.source == DRAFT,  # where the program drew it: not the player's word until moved
                    "miss": round(miss, 1),
                    "missWord": miss_word(miss),
                    "piece": piece_index(inp, x.t),
                    "object": x.kind in object_kinds,
                    "label": f"{KIND_WORD.get(x.kind, 'Keyframe')} · {fmt_t(x.t)}",
                    "wall": x.wall,
                    "snapped": x.snapped,
                    "blind": x.blind,
                    "askWall": x.snapped
                    and not x.wall
                    and round(x.t, 2) not in self.wall_dismissed
                    and x.source == "player",
                }
            )
        strain = np.asarray(sol.strain, dtype=np.float64) if len(sol.strain) == len(xs) else np.zeros(len(xs))
        stretches = _stretches(strain, inp, [x.t for x in edit.anchors if x.t not in st.handles])
        size_line = size_strain(strain, inp, sol.scales)
        if size_line:  # the size, not a place: no piece is blamed (and nothing drawn for it)
            stretches = [sx for sx in stretches if not sx["whole"]]
        level = np.zeros(len(strain), dtype=np.int64)
        for sx in stretches:  # drawn only where a stretch is (a whole piece's strain: where a keyframe would help)
            seg = strain[sx["i0"] : sx["i1"] + 1]
            level[sx["i0"] : sx["i1"] + 1] = np.where(seg >= STRAIN_WRONG, 2, 1)
        runs = _level_runs(level)
        check = self._check(sol, gens_xy, gates_xy)
        touched = self._touched(st)
        issues = [i for i in self._issues(st, sol, objects, check) if touched is None or i["piece"] in touched]
        issues.sort(key=lambda i: (ISSUE_RANK.get(i["kind"], 9), i["t"]))
        guess_line = GUESS_LINE if touched is not None and not touched and self.timed else ""
        if guess_line and self.looking and self.saved is None:
            guess_line = LOOKING_LINE
        sz = edit.scale
        size_word = (
            "from your keyframes"
            if st.auto_size and keyframe_scale(inp, edit.anchors) is not None
            else ("set by you" if st.size_by_hand or abs(sz - 1.0) > 1e-6 else "as walked")
        )
        out = {
            "ok": True,
            "key": self.key,
            "timed": self.timed,
            "xs": xs.tolist(),
            "ys": ys.tolist(),
            "pieces": pieces,
            "routePivot": {"x": round(rp[0], 2), "y": round(rp[1], 2), "why": rwhy},
            "links": links,
            "objects": objects,
            "anchors": anchors,
            "issues": issues,
            "guessLine": guess_line,
            "touched": sorted(touched) if touched is not None else [-1],
            "strainRuns": runs,
            "stretches": stretches,
            "sizeLine": size_line,
            "placement": {
                "x0": round(float(edit.x0), 3),
                "y0": round(float(edit.y0), 3),
                "psi": round(float(edit.psi) % 360.0, 2),
                "scale": round(float(edit.scale), 4),
            },
            "sizeWord": size_word,
            "autoSize": bool(st.auto_size),
            "canSizeFromKeys": keyframe_scale(inp, edit.anchors) is not None,
            "dirty": self.dirty,
            "canSave": self.can_save,
            "accepted": self.accepted,
            "looking": self.looking,
            "fitSeq": self.fit_seq,
            "interacted": self.interacted,
            "canAccept": self.saved is None
            and self.origin == "proposal"
            and not self.dirty
            and not self.accepted
            and not self.looking,
            "placed": self.saved is not None,
            "origin": self.origin,
            "savedGuess": self.saved_guess,
            "canUndo": bool(self.undo_stack) and self._gesture is None,
            "canRedo": bool(self.redo_stack) and self._gesture is None,
            "undoWords": ("Undo: " + self.undo_stack[-1][0]) if self.undo_stack else "",
            "redoWords": ("Redo: " + self.redo_stack[-1][0]) if self.redo_stack else "",
            "message": self.message,
            "snap": dict(self.snapped),
            "select": self.select,
            "compare": self.compare,
            "check": check,
            "proposals": [
                {
                    "i": i,
                    "share": round(float(p.share), 3),
                    "word": share_word(p.share, self.proposal_fit[i] if i < len(self.proposal_fit) else None),
                    "reasons": [str(r) for r in p.reasons],
                    "why": (str(p.reasons[0]) if p.reasons else ""),
                    "active": i == self.proposal_idx,
                }
                for i, p in enumerate(self.proposals)
            ],
            "playerKeys": sum(1 for x in edit.anchors if x.source == "player" and x.t not in st.handles),
            # keyframes put on the page, drafts too (the first-use hint has done its job after two)
            "keyCount": sum(1 for x in edit.anchors if x.source in (PLAYER, DRAFT) and x.t not in st.handles),
            "ms": round(ms, 2),
        }
        out["scaleWords"] = scale_words(getattr(sol, "scales", {}) or {})
        out["guide"] = self._guide_view(st)
        if out["guide"]["blind"]:
            _blind(out)
        out["msView"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        return out

    def _guide_view(self, st: State) -> dict[str, Any]:
        q = self.guide_q
        status = (
            self.guide_status(st) if self.guide_on else {"pieces": [], "enough": False, "left": None, "spread": None}
        )
        lead = ""
        if status["left"] is not None and len(self.proposals) > 1:
            lead = f"{status['left']} placement{'s' if status['left'] != 1 else ''} left"
        if status["spread"] is not None:
            lead = (lead + ", " if lead else "") + f"within about {status['spread']:.0f} m"
        win = _window_of(q.t, self.showable) if q is not None else None
        return {
            "on": self.guide_on,
            # while a question is open the program's route and guesses are HIDDEN: the answer must not repeat them
            "blind": self.guide_on and (q is not None or self.guide_wait),
            "wait": self.guide_wait,
            "t": round(q.t, 2) if q is not None else -1.0,
            "why": q.why if q is not None else "",
            "from": round(max(q.t - GUIDE_SCRUB_S, win[0]), 2) if q is not None and win else -1.0,
            "to": round(min(q.t + GUIDE_SCRUB_S, win[1]), 2) if q is not None and win else -1.0,
            "end": self.guide_end,
            "answered": sum(1 for _, ans in self.guide_history if ans),
            "canBack": bool(self.guide_history),
            "pieces": status["pieces"],
            "enough": status["enough"],
            "lead": lead,
            "canStart": self.timed and bool(self.showable),
        }

    def _objects_view(self, st: State, sol: Solved) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
        out: list[dict[str, Any]] = []
        gens, gates = [], []
        if not self.timed:  # the list's stops: drawn where the rigid placement puts them, nothing to drag
            e = st.edit
            co, si = _rot(e.psi)
            n = 0
            for x, y, what in self.untimed_stops:
                mx, my = e.scale * (co * x - si * y) + e.x0, e.scale * (si * x + co * y) + e.y0
                if what == "generator":
                    n += 1
                    gens.append((mx, my))
                elif what == "exit_gate":
                    gates.append((mx, my))
                out.append(
                    {
                        "id": -1.0,
                        "kind": what,
                        "n": n if what == "generator" else 0,
                        "x": round(mx, 2),
                        "y": round(my, 2),
                        "visits": [],
                        "spokes": [],
                        "count": 0,
                        "sure": 1.0,
                        "why": "",
                        "anchored": False,
                        "static": True,
                        "label": KIND_WORD.get(what, what),
                    }
                )
            return out, np.array(gens).reshape(-1, 2), np.array(gates).reshape(-1, 2)
        counts: dict[str, int] = {}
        for g in self.groups(st.edit):
            counts[g.kind] = counts.get(g.kind, 0) + 1
            n = counts[g.kind]
            ox, oy = self._object_xy(g, st)
            spokes = []
            for v in g.visits:
                vx, vy = sol.at(v, self.inp.t)
                spokes.append({"t": v, "x": round(vx, 2), "y": round(vy, 2)})
            # the player's word on it (a hold the page put there to keep the stretch still is not)
            anchored = any(self._anchor(st, v) is not None and round(v, 2) not in st.handles for v in g.visits)
            locked = any(v in _locked(st) for v in g.visits)
            word = KIND_WORD.get(g.kind, g.kind)
            label = f"{word} {n}" + (f" · visited {len(g.visits)} times" if len(g.visits) > 1 else "")
            # a grouping the evidence does not decide is a QUESTION, not a fact: its visits are drawn apart (each where
            # the route has it), joined by a dashed line, and the page asks (route_objects.APPLY_SURE)
            question = len(g.visits) > 1 and float(g.sure) < APPLY_SURE and not anchored
            parts = []
            if question:
                for v in g.visits:
                    a = self._anchor(st, v)
                    px_, py_ = (a.x, a.y) if a is not None else sol.at(v, self.inp.t)
                    parts.append({"t": round(v, 2), "x": round(px_, 2), "y": round(py_, 2)})
                ox = float(np.mean([q["x"] for q in parts[:2]]))
                oy = float(np.mean([q["y"] for q in parts[:2]]))
                spokes = []
                label = f"{word} {n}: {len(g.visits)} visits that may be one"
            item = {
                "id": g.visits[0],
                "kind": g.kind,
                "n": n,
                "x": round(ox, 2),
                "y": round(oy, 2),
                "visits": [round(v, 2) for v in g.visits],
                "spokes": spokes,
                "count": len(g.visits),
                "sure": round(float(g.sure), 2),
                "why": g.why,
                "anchored": anchored,
                "locked": locked,
                "static": False,
                "label": label,
                "question": question,
                "parts": parts,
                "ask": ("Same generator?" if g.kind == "generator" else "Same exit gate?") if question else "",
            }
            if g.kind == "exit_gate" and len(self.outline) >= 3:
                wx, wy, d = wall_point(self.outline, ox, oy)
                item.update(
                    {"wx": round(wx, 2), "wy": round(wy, 2), "wallD": round(d, 1), "atWall": d <= GATE_AT_WALL_M}
                )
                gates.append((ox, oy))
            elif g.kind == "generator":
                gens.extend([(q["x"], q["y"]) for q in parts] if question else [(ox, oy)])
            out.append(item)
        for t, kind in self.marks:  # an F10 the player pressed: a gate where they stood (not an object to drag)
            if kind == "exit_gate":
                gates.append(sol.at(t, self.inp.t))
        return out, np.array(gens, dtype=np.float64).reshape(-1, 2), np.array(gates, dtype=np.float64).reshape(-1, 2)

    def _check(self, sol: Solved, gens: np.ndarray, gates: np.ndarray) -> dict[str, Any]:
        from .playback import check_points

        if len(self.outline) < 3:
            return {"line": "", "level": "none", "outside": [], "gate": {}, "gensIn": 0, "gens": 0}
        path = np.stack([sol.x, sol.y], axis=1)
        res = check_points(self.outline, gens, gates, path, leave_from=self.leave_from)
        res["gate"] = res.get("gate") or {}
        return res

    def _issues(
        self, st: State, sol: Solved, objects: list[dict[str, Any]], check: dict[str, Any]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []

        def add(
            t: float, kind: str, text: str, x: float, y: float, action: dict[str, Any] | None = None,
            actions: list[dict[str, Any]] | None = None,
        ) -> None:  # fmt: skip
            out.append(
                {
                    "t": round(t, 2),
                    "kind": kind,
                    "text": text,
                    "advice": ISSUE_ADVICE.get(kind, ""),
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "piece": piece_index(self.inp, t) if self.timed else 0,
                    "action": action or {},
                    "actions": actions if actions is not None else ([action] if action else []),
                }
            )

        for i in sol.issues:
            x, y = sol.at(i.t, self.inp.t)
            action: dict[str, Any] = {}
            actions: list[dict[str, Any]] | None = None
            if i.kind == "anchor_conflict" and any(abs(i.t - h) < 0.005 for h in st.handles):
                continue  # a point the page added to hold a stretch: the player's own point next to it says it
            if i.kind == "anchor_conflict":
                # a keyframe that does not fit the others: look at it (select + the video there), loosen it, or drop it
                a = self._anchor(st, i.t)
                actions = []
                if a is not None:
                    actions.append({"select": f"anchor:{a.t}", "seek": a.t, "label": "Look at it"})
                    if a.t not in _locked(st):
                        if a.sigma_m <= SIGMA_EXACT + 1e-6:
                            actions.append(
                                {"op": "set_anchor", "args": {"t": a.t, "exact": False}, "label": "About here"}
                            )
                        actions.append({"op": "delete_anchor", "args": {"t": a.t}, "label": "Delete"})
                action = actions[0] if actions else {}
            elif i.kind == "rigid_fallback":
                # the solver could not bend the piece to its keyframes and shows it placed as a whole: look at it
                k = piece_index(self.inp, i.t)
                a = self._anchor(st, i.t)
                action = (
                    {"select": f"anchor:{a.t}", "seek": a.t, "label": "Look at it"}
                    if a is not None
                    else {"select": f"piece:{k}", "seek": i.t, "label": "Look at it"}
                )
            elif i.kind == "gap_too_long":
                k = piece_index(self.inp, i.t)
                action = {"select": f"piece:{k}", "label": f"Select piece {k + 1}"}
            elif i.kind in ("third_gate", "too_many_gens"):  # counting's (Solved.issues has route_objects.issues)
                g = next((o for o in objects if i.t in o["visits"]), None)
                if g is not None:
                    x, y, action = g["x"], g["y"], {"select": f"object:{g['id']}", "label": "Look at it"}
            add(i.t, i.kind, i.text, x, y, action, actions)
        have = {i["kind"] for i in out}
        gates = [o for o in objects if o["kind"] == "exit_gate" and not o.get("static")]
        gens = [o for o in objects if o["kind"] == "generator" and not o.get("static")]
        if "gate_off_wall" not in have:
            for g in gates:
                if g.get("atWall") is False:
                    add(
                        g["visits"][0],
                        "gate_off_wall",
                        f"Exit gate {g['n']} is {g['wallD']:.0f} m from the outer wall.",
                        g["x"],
                        g["y"],
                        {"op": "gate_to_wall", "args": {"t": g["id"]}, "label": "Put it on the wall"},
                    )
        for i in ro.issues(self.groups(st.edit)):  # what counting decided (an eighth generator, a third gate)
            if i.kind in have:
                continue
            g = next((o for o in objects if i.t in o["visits"]), None)
            if g is not None:
                act = {"select": f"object:{g['id']}", "label": "Look at it"}
                add(i.t, i.kind, i.text, g["x"], g["y"], act)
        have = {i["kind"] for i in out}
        if "third_gate" not in have and len(gates) > re_.MAX_GATES:
            g = gates[-1]
            other = min(gates[:-1], key=lambda o: math.hypot(o["x"] - g["x"], o["y"] - g["y"]))
            add(
                g["visits"][0],
                "third_gate",
                f"This is a third exit gate, {math.hypot(other['x'] - g['x'], other['y'] - g['y']):.0f} m "
                f"from exit gate {other['n']}.",
                g["x"],
                g["y"],
                {"op": "merge", "args": {"a": g["id"], "b": other["id"]}, "label": f"Join with exit gate {other['n']}"},
            )
        if "too_many_gens" not in have and len(gens) > re_.MAX_GENERATORS:
            g = gens[-1]
            add(
                g["visits"][0],
                "too_many_gens",
                f"{len(gens)} generators on this route; a trial has {re_.MAX_GENERATORS}.",
                g["x"],
                g["y"],
            )
        if "outside" not in have and check.get("level") == "warn" and check.get("outside"):
            run = check["outside"][0]
            i = min(max(int(run[0]) + 1, 0), len(self.inp.t) - 1)
            k = piece_index(self.inp, float(self.inp.t[i]))
            add(
                float(self.inp.t[i]),
                "outside",
                "Part of the route is outside the map.",
                float(sol.x[i]),
                float(sol.y[i]),
                {"select": f"piece:{k}", "label": f"Select piece {k + 1}"},
            )
        return sorted(out, key=lambda i: i["t"])

    # ------------------------------------------------------------------------------------------------ save
    def save_args(self) -> dict[str, Any]:
        """What ``place_trial`` gets: the placement, generators / gates the player put (``pins``, every build reads
        them), every keyframe, the joins and the splits."""
        from ..localization.old_labels import Pin

        e = self._effective(self.edit, self.state.handles)
        stops = {round(t0, 2): w for t0, _t1, w in self.inp.stops}
        pins = [Pin(x.t, x.kind, x.x, x.y) for x in e.anchors if _old_pin_ok(x) and stops.get(round(x.t, 2)) == x.kind]
        out: dict[str, Any] = {}
        if self.is_guess():
            out["origin"] = "proposal"  # it lies where the program put it: the label says whose it is
        return out | {
            "x0": e.x0,
            "y0": e.y0,
            "psi": e.psi % 360.0,
            "scale": e.scale,
            "pins": pins,
            "anchors": [x.to_json() for x in e.anchors],
            "joins": [list(j) for j in e.joins],
            "splits": list(e.splits),
        }


def _in_windows(t: float, windows: Sequence[tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in windows)


def _window_of(t: float, windows: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    return next(((a, b) for a, b in windows if a <= t <= b), None)


def _within_m(inp: RouteInput, mine: Sequence[Anchor]) -> float | None:
    """How far off a piece can still be from the player's answers in it: None while it can turn (fewer than two answers,
    or two too close together to fix the turn); else the misfit of a rigid fit to them, at least the answers' size."""
    if len(mine) < 2:
        return None
    p = np.array([_route_at(inp, v.t) for v in mine])
    q = np.array([(v.x, v.y) for v in mine])
    if float(np.max(np.hypot(*(p - p.mean(axis=0)).T))) * 2.0 < KEY_SIZE_SPAN_M:
        return None
    k, psi, tx, ty = fit_similarity(p, q, np.ones(len(mine)))
    c, s_ = _rot(psi)
    fit = np.column_stack([k * (c * p[:, 0] - s_ * p[:, 1]) + tx, k * (s_ * p[:, 0] + c * p[:, 1]) + ty])
    rms = float(np.sqrt(np.mean(np.sum((fit - q) ** 2, axis=1))))
    return max(2.0 * rms, 2.0 * SIGMA_EXACT)


def _fits_answers(inp: RouteInput, e: RouteEdit, answers: Sequence[Anchor], tol_m: float = GUIDE_FITS_M) -> bool:
    """Does a placement (rigid, as a proposal is) put the route within ``tol_m`` of every answer?"""
    for v in answers:
        rx, ry = _route_at(inp, v.t)
        mx, my = similarity(rx, ry, dx=e.x0, dy=e.y0, dpsi=e.psi, k=e.scale, px=0.0, py=0.0)
        if math.hypot(mx - v.x, my - v.y) > tol_m:
            return False
    return True


def fallback_question(
    inp: RouteInput, edit: RouteEdit, showable: Sequence[tuple[float, float]], asked: set[float]
) -> Question | None:
    """ADAPTER until lane ``placer``'s ``ask_next``: the start, the end, then the middle of the longest piece without an
    answer, then the far end of a piece that can still turn. Only moments whose picture may be shown, none near one
    asked before."""
    pieces = [(k, i0, i1) for k, (i0, i1) in enumerate(inp.pieces) if inp.t[i1 - 1] - inp.t[i0] >= GUIDE_PIECE_S]
    if not pieces:
        return None
    player = [v for v in edit.anchors if v.source in (PLAYER, DRAFT)]
    near = [v.t for v in player] + sorted(asked)

    def ok(t: float) -> bool:
        return _in_windows(t, showable) and all(abs(t - v) >= GUIDE_APART_S for v in near)

    def around(t: float, lo: float, hi: float) -> float | None:  # the askable moment nearest to t inside [lo, hi]
        for d in np.arange(0.0, max(hi - lo, 0.0) + GUIDE_STEP_S, GUIDE_STEP_S):
            for c in (t + d, t - d):
                if lo <= c <= hi and ok(c):
                    return round(float(c), 2)
        return None

    def lo_hi(i0: int, i1: int) -> tuple[float, float]:
        return float(inp.t[i0]) + 2.0, float(inp.t[i1 - 1]) - 2.0

    k0, a0, b0 = pieces[0]
    lo, hi = lo_hi(a0, b0)
    t = around(lo, lo, hi)
    if t is not None and not any(v for v in player if piece_index(inp, v.t) == k0):
        return Question(t, "The start of your trial: where did you begin?", 0.0)
    _k1, a1, b1 = pieces[-1]
    lo, hi = lo_hi(a1, b1)
    t = around(hi, lo, hi)
    if t is not None and not any(abs(v.t - hi) < max(10.0, 0.25 * (hi - lo)) for v in player):
        return Question(t, "The end of your trial: where were you?", 0.0)
    empty = [(k, i0, i1) for k, i0, i1 in pieces if not any(piece_index(inp, v.t) == k for v in player)]
    for k, i0, i1 in sorted(empty, key=lambda p: -(inp.length[p[2] - 1] - inp.length[p[1]])):
        lo, hi = lo_hi(i0, i1)
        t = around(
            float(np.interp((inp.length[i0] + inp.length[i1 - 1]) / 2.0, inp.length[i0:i1], inp.t[i0:i1])), lo, hi
        )
        if t is not None:
            return Question(t, f"The middle of piece {k + 1}, which has no place yet.", 0.0)
    for k, i0, i1 in pieces:
        mine = [v for v in player if piece_index(inp, v.t) == k]
        if _within_m(inp, mine) is not None:
            continue
        lo, hi = lo_hi(i0, i1)
        far = max(((float(inp.t[i]), min(abs(float(inp.length[i]) - float(np.interp(v.t, inp.t, inp.length)))
                                          for v in mine)) for i in range(i0, i1)), key=lambda c: c[1])[0]  # fmt: skip
        t = around(far, lo, hi)
        if t is not None:
            return Question(t, f"Piece {k + 1} can still turn about your answer: this moment fixes it.", 0.0)
    return None


def scale_words(scales: dict[str, float]) -> str:
    """The solver's fitted corrections in words (only when they are worth saying). ``turn`` is route_solve's k (heading
    error = k x counted turn: 0 = the turns were right), ``length`` the fitted size with walking = 1."""
    out = []
    k = scales.get("turn")
    if k is not None and math.isfinite(k) and abs(k) >= 0.02:
        out.append(f"this trial's turns were counted {abs(k) * 100:.0f} % too {'small' if k > 0 else 'large'}")
    r = size_ratio(scales)
    if r is not None and abs(r - 1.0) >= 0.03:
        out.append(f"its distances {abs(r - 1.0) * 100:.0f} % too {'short' if r > 1 else 'long'}")
    return (out[0][0].upper() + ", ".join(out)[1:] + ".") if out else ""


def _blind(out: dict[str, Any]) -> None:
    """A view with nothing of the program's placement in it: the outline, and the player's own answers (no misses)."""
    out.update(
        xs=[], ys=[], links=[], objects=[], issues=[], strainRuns=[], proposals=[], check={}, snap={},
        routePivot={"x": 0.0, "y": 0.0, "why": ""}, placement={"x0": 0.0, "y0": 0.0, "psi": 0.0, "scale": 1.0},
        scaleWords="", guessLine="", stretches=[], sizeLine="",
    )  # fmt: skip
    out["pieces"] = [{**p, "px": 0.0, "py": 0.0, "turn": 0.0} for p in out["pieces"]]
    out["anchors"] = [
        {**a, "rx": a["x"], "ry": a["y"], "miss": 0.0, "missWord": ""}
        for a in out["anchors"]
        if a["source"] == "player" and not a["handle"] and not a["object"]
    ]


def _locked(st: State) -> frozenset[float]:
    return frozenset(x.t for x in st.edit.anchors if x.locked)


def miss_word(m: float) -> str:
    return "on it" if m < 1.0 else f"{m:.0f} m off"


def _stretches(strain: np.ndarray, inp: RouteInput, keys: Sequence[float]) -> list[dict[str, Any]]:
    """Where the route had to bend clearly beyond what walking explains, with the words the page says when one is
    selected. A run over (nearly) a whole piece is the piece's size or turn, not a place: it is shown and said where one
    more keyframe would settle it - the longest stretch of the piece without one."""
    out: list[dict[str, Any]] = []
    t = inp.t
    if len(strain) != len(t):
        return out
    for k, (p0, p1) in enumerate(inp.pieces):
        on = np.concatenate([[False], strain[p0:p1] >= STRAIN_BENT, [False]])
        edges = np.flatnonzero(np.diff(on.astype(np.int8)))
        for r0, r1 in zip(edges[::2], edges[1::2], strict=True):
            i0, i1 = p0 + int(r0), p0 + int(r1) - 1
            if i1 - i0 + 1 < STRAIN_MIN_SAMPLES:
                continue
            top = float(strain[i0 : i1 + 1].max())
            if (i1 - i0 + 1) >= 0.8 * (p1 - p0) and p1 - p0 > 1:
                marks = sorted({float(t[p0]), float(t[p1 - 1]), *(x for x in keys if t[p0] <= x <= t[p1 - 1])})
                a, b = max(pairwise(marks), key=lambda ab: ab[1] - ab[0])
                i0 = int(np.searchsorted(t, a))
                i1 = max(int(np.searchsorted(t, b, side="right")) - 1, i0)
                words = (
                    f"Piece {k + 1} had to bend {top:.1f} × more than walking explains: one more keyframe between "
                    f"{fmt_t(a)} and {fmt_t(b)} would settle it."
                )
            else:
                words = f"Stretched {top:.1f} × more than walking explains: one more keyframe here would settle it."
            out.append({"i0": i0, "i1": i1, "t0": round(float(t[i0]), 2), "t1": round(float(t[i1]), 2),
                        "max": round(top, 1), "piece": k, "words": words,
                        "whole": words.startswith("Piece ")})  # fmt: skip
    return out


def size_ratio(scales: dict[str, float]) -> float | None:
    """The drawn size against what the counted walking explains: route_solve's ``scales["length"]`` is the fitted size
    with walking = 1 (its strain measures ``log`` of it against SPEED_SCALE_SIGMA). None when nothing measured it."""
    ln = scales.get("length")
    return float(ln) if ln is not None and math.isfinite(ln) and ln > 0 else None


def size_strain(strain: np.ndarray, inp: RouteInput, scales: dict[str, float]) -> str:
    """Every piece strained about the same: that is the trial's SIZE, not a bad stretch. Said once ("This trial's route
    is drawn 53 % too large for its walking ...") and no piece is blamed. Empty when the pieces differ or nothing is
    strained."""
    if len(strain) != len(inp.t) or not inp.pieces:
        return ""
    med = [float(np.median(strain[i0:i1])) for i0, i1 in inp.pieces if i1 - i0 >= STRAIN_MIN_SAMPLES]
    if not med or min(med) < STRAIN_BENT or max(med) > SIZE_STRAIN_SAME * min(med):
        return ""
    r = size_ratio(scales)
    if r is None or abs(r - 1.0) < 0.03:
        return "Every piece bends about the same: that is this trial's size, not one wrong place."
    return (
        f"This trial's route is drawn {abs(r - 1.0) * 100:.0f} % too {'large' if r > 1 else 'small'} for its walking: "
        "every piece bends the same, so it is the size (or the walking was counted short), not one wrong place."
        if r > 1
        else f"This trial's route is drawn {abs(r - 1.0) * 100:.0f} % too small for its walking: every piece bends "
        "the same, so it is the size, not one wrong place."
    )


def _level_runs(level: np.ndarray) -> list[dict[str, int]]:
    out, start = [], -1
    vals = level.tolist()
    for i, v in enumerate([*vals, 0]):
        if start >= 0 and (i == len(vals) or v != vals[start]):
            out.append({"i0": max(start - 1, 0), "i1": min(i, len(vals) - 1), "level": int(vals[start])})
            start = -1
        if i < len(vals) and v and start < 0:
            start = i
    return out


def _with_proposal(edit: RouteEdit, p: RouteEdit) -> RouteEdit:
    """A guess's placement and its own (automatic) points; the player's keyframes, joins and splits stay."""
    mine = tuple(x for x in edit.anchors if x.source != "auto")
    auto = tuple(x for x in p.anchors if all(abs(x.t - m.t) >= 0.005 for m in mine))
    auto = tuple(
        replace(x, t=float(x.t), x=float(x.x), y=float(x.y), sigma_m=float(x.sigma_m)) for x in auto
    )  # plain floats: numpy scalars reach QML as wrapped objects ("Unable to assign ... to double")
    return replace(
        edit, x0=float(p.x0), y0=float(p.y0), psi=float(p.psi) % 360.0, scale=float(p.scale), anchors=mine + auto
    )


def _same_placement(a: RouteEdit, b: RouteEdit) -> bool:
    """``a`` (read back) is the save of ``b`` (made here) - an older backend keeps the placement and the pins only."""
    if (
        abs(a.x0 - b.x0) > 0.05
        or abs(a.y0 - b.y0) > 0.05
        or abs((a.psi - b.psi + 180) % 360 - 180) > 0.05
        or abs(a.scale - b.scale) > 0.002
    ):
        return False
    mine = {(round(x.t, 1), round(x.x, 1), round(x.y, 1)) for x in b.anchors}
    return all((round(x.t, 1), round(x.x, 1), round(x.y, 1)) in mine for x in a.anchors)


def _state_of(edit: RouteEdit) -> State:
    """A stored edit as a state: the page's own holds (source "hold"; a build of 2026-12-16 wrote them as "auto" with
    their sigma) are holds again."""
    old = {a.t for a in edit.anchors if a.source == AUTO and a.sigma_m in (SIGMA_HOLD, SIGMA_HANDLE)}
    hs = {a.t for a in edit.anchors if a.source == HOLD} | old
    if not hs:
        return State(edit)
    anchors = tuple(replace(a, source=HOLD) if a.t in old else a for a in edit.anchors)
    return State(replace(edit, anchors=anchors), handles=frozenset(hs))


def _old_pin_ok(x: Anchor) -> bool:
    """A ``pins`` entry for an older app (which ignores sigma and source): only the player's own exact word."""
    return x.source == PLAYER and x.kind in ("generator", "exit_gate") and x.sigma_m <= SIGMA_EXACT


def _rigid_guess(
    inp: RouteInput,
    au: Sequence[Anchor],
    scale: float,
    through: Anchor | None,
    at: tuple[int, int] | None = None,
) -> list[Anchor]:
    """A guess's points on one piece as ONE rigid pose at the route's size: fitted to ``au`` (turn and place; the size
    is the route's), moved so that it passes through ``through`` when given. ``at``: return two new points at GUESS_AT
    of that piece instead of ``au`` re-placed. With fewer than two points the turn is unknown: one point moves along
    with ``through`` (or stays), never turns."""
    p = np.array([complex(*_route_at(inp, a.t)) for a in au]) * scale
    q = np.array([complex(a.x, a.y) for a in au])
    if len(au) >= 2 and float(np.max(np.abs(p - p.mean()))) > 1e-6:
        pc, qc = p.mean(), q.mean()
        rot = np.sum((q - qc) * np.conj(p - pc))
        rot = rot / abs(rot) if abs(rot) > 1e-12 else 1.0 + 0j
        tr = qc - rot * pc
    else:
        rot, tr = 1.0 + 0j, (q[0] - p[0]) if len(au) else 0j
    d = 0j
    if through is not None:
        d = complex(through.x, through.y) - (rot * complex(*_route_at(inp, through.t)) * scale + tr)
    if at is not None:
        i0, i1 = at
        ts = [float(inp.t[i0 + int(round(f * (i1 - 1 - i0)))]) for f in GUESS_AT]
        times = sorted(set(round(t, 2) for t in ts))
        return [
            Anchor(t, "point", *_cxy(rot * complex(*_route_at(inp, t)) * scale + tr + d), SIGMA_GUESS, None, "auto")
            for t in times
        ]
    return [replace(a, x=_cxy(rot * pi + tr + d)[0], y=_cxy(rot * pi + tr + d)[1]) for a, pi in zip(au, p, strict=True)]


def _cxy(z: complex) -> tuple[float, float]:
    return round(float(z.real), 3), round(float(z.imag), 3)


def _rigid_solved(inp: RouteInput, edit: RouteEdit) -> Solved:
    """The whole route as one rigid placement: what is drawn when the solver failed (never a broken page)."""
    co, si = _rot(edit.psi)
    x = edit.scale * (co * inp.x - si * inp.y) + edit.x0
    y = edit.scale * (si * inp.x + co * inp.y) + edit.y0
    n = len(inp.t)
    issue = re_.Issue(float(inp.t[0]) if n else 0.0, "solve_failed", "The route could not be fitted to your keyframes.")
    return Solved(x, y, np.full(n, edit.psi), np.zeros(n), (), (), (issue,), {})


# ------------------------------------------------------------------------------------------------ drafts
# Unsaved routes when the app is ended without asking (the quit.request file, the recorder's hand-over): kept on disk
# as drafts and offered again at the next start. Never knowledge: a draft teaches nothing until the player saves it.
DRAFTS_FILE = "route_drafts.json"


def draft_of(sess: EditSession) -> dict[str, Any]:
    """The session's edit as plain JSON (the list item's ``start`` shape, so ``edit_from_start`` reads it back)."""
    e = sess.edit
    return {
        "x0": e.x0,
        "y0": e.y0,
        "psi": e.psi % 360.0,
        "scale": e.scale,
        "anchors": [x.to_json() for x in e.anchors],
        "joins": [list(j) for j in e.joins],
        "splits": list(e.splits),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **({"origin": "proposal"} if sess.is_guess() else {}),
    }


def save_args_of_draft(draft: dict[str, Any]) -> dict[str, Any]:
    """What ``place_trial`` gets for a draft whose session was never opened in this run (``EditSession.save_args``)."""
    from ..localization.old_labels import Pin

    e = edit_from_start(draft)
    return {
        **({"origin": "proposal"} if draft.get("origin") == "proposal" else {}),
        "x0": e.x0,
        "y0": e.y0,
        "psi": e.psi % 360.0,
        "scale": e.scale,
        "pins": [Pin(x.t, x.kind, x.x, x.y) for x in e.anchors if _old_pin_ok(x)],
        "anchors": [x.to_json() for x in e.anchors],
        "joins": [list(j) for j in e.joins],
        "splits": list(e.splits),
    }


def read_drafts(folder: Path) -> dict[str, dict[str, Any]]:
    """The drafts on disk; a file that cannot be read is no drafts (logged), never an error for the page."""
    path = folder / DRAFTS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.exception("could not read the route drafts")
        return {}
    return (
        {str(k): v for k, v in data.items() if isinstance(v, dict) and "#" in str(k)} if isinstance(data, dict) else {}
    )


def write_drafts(folder: Path, drafts: dict[str, dict[str, Any]]) -> None:
    """Replace the drafts file as a whole (or remove it when there is nothing left)."""
    path = folder / DRAFTS_FILE
    try:
        if not drafts:
            path.unlink(missing_ok=True)
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(drafts, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        log.exception("could not write the route drafts")
