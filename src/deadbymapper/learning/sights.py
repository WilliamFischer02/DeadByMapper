"""What the player said a kept picture shows: "What is this?" on the Routes page (lane m20/sights).

A map's only unique, fixed things are its main building and its shack, and no matcher tells them from the look of their
realm (docs/research/2026-12-17/landmarks.md). So the program asks the PLAYER, after a trial, about a few of the trial's
kept pictures (``learners/trial_pictures``: the player's own trial picture, names already blacked out): main building,
shack, neither, or can't tell. Each answer is a label no model could make, and the place the placed route gives it is
the check of the drawn building boxes. Nothing here steers anything yet; no learner reads these files.

``knowledge/labels/<session>.sights.json`` - written by the APP only, replaced as a whole, read strictly before it is
written back (a locked file raises, never reads as empty)::

    {"version": 1, "trials": {"<trial>": [{"picture": "<the kept picture's file name in its trial's zip>",
        "t_ns": <its session time>, "what": "main_building" | "shack" | "neither" | "unsure",
        "picked": "near_box" | "spread" | "random", "map_id": "<realm.map>", "answered_unix": <float>}]}}

One entry per picture (the newest counts); taking an answer back removes it. No picture bytes are copied: an answer
points at the kept picture and stays valid as "at this time the player saw X" when the picture is thinned away
(``digest.thin_pictures`` thins sets with a building answer last). ``picked`` says how the picture came to be asked:
without it nobody could later tell a high yes-rate from a biased sample. ``map_id`` is the trial's map (fixed per trial)
so a count per map needs no evidence.

Readers: ``answers(store)`` (rejected trials left out, the rule of all evidence), ``totals(store)`` (the Learning
page's line), ``summary(store, registry)`` (per map: the counts, and where the player stood and looked for answers on
trials with a placed route - what a later learner and the check of the boxes start from). The questions themselves:
``pick(store, registry, session, trial)``. No model is involved.

Why the label files are safe: every other reader of ``labels/`` reads LISTS of timeline items (``labels.manual_labels``,
``layout_learning.alignment_labels``); this document is a dict and is skipped by them.
"""

from __future__ import annotations

import logging
import random
import time
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .store import _read_json, read_json, write_json

if TYPE_CHECKING:
    from .store import KnowledgeStore

log = logging.getLogger(__name__)

VERSION = 1
SUFFIX = ".sights.json"
WHATS = ("main_building", "shack", "neither", "unsure")
BUILDINGS = ("main_building", "shack")
PICKED = ("near_box", "spread", "random")
BOX_TYPES = {"main_building": "main_building", "killer_shack": "shack"}

MAX_PER_TRIAL = 8  # questions per trial, answered ones included
NEAR_MAX = 3  # (a) pictures where the placed route is close to a drawn box and looks at it
RANDOM_MIN = 2  # (c) at least this many at random: the "neither" examples and the check on our own guesses
NEAR_M = 30.0  # "close to the box": metres from its outline (0 inside)
HALF_FOV_DEG = 45.0  # when the picture does not say its field of view
NEAR_GAP_S = 8.0  # two near-box pictures at least this far apart in time
SLOW_DEG_S = 40.0  # a camera turning slower than this gives a picture worth asking about
TURN_HALF_S = 0.07  # the camera's speed at a picture: heading over +- this (as trial_pictures picks its frames)


# ===================================================================================================== storage
def sights_path(store: KnowledgeStore, session: str) -> Path:
    return store.root / "labels" / f"{session}{SUFFIX}"


def _clean(doc: Any) -> dict[str, Any]:
    trials = doc.get("trials") if isinstance(doc, dict) else None
    out: dict[str, list[dict[str, Any]]] = {}
    for k, v in (trials or {}).items() if isinstance(trials, dict) else ():
        if isinstance(v, list):
            out[str(k)] = [e for e in v if isinstance(e, dict) and isinstance(e.get("picture"), str)]
    return {"version": VERSION, "trials": out}


def read_doc(store: KnowledgeStore, session: str, *, strict: bool = False) -> dict[str, Any]:
    """The session's answers document. ``strict``: a file that exists but stays locked raises (before a write-back)."""
    path = sights_path(store, session)
    return _clean(_read_json(path, {}, strict=True) if strict else read_json(path, {}))


def _newest(entries: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """picture -> its newest answer (one entry per picture is written; older files may hold more)."""
    out: dict[str, dict[str, Any]] = {}
    for e in entries:
        if e.get("what") not in WHATS:
            continue
        p = str(e["picture"])
        if p not in out or float(e.get("answered_unix", 0.0)) >= float(out[p].get("answered_unix", 0.0)):
            out[p] = e
    return out


def set_answer(
    store: KnowledgeStore,
    session: str,
    trial: int,
    picture: str,
    *,
    t_ns: int,
    what: str,
    picked: str,
    map_id: str = "",
    now: float | None = None,
) -> None:
    """The player's answer for one picture (a new one replaces the old). Raises ValueError for an unknown answer and
    OSError when the file stays locked: nothing is written then, and every other answer stays."""
    if what not in WHATS:
        raise ValueError(f"not an answer: {what!r}")
    if picked not in PICKED:
        raise ValueError(f"not a way of picking: {picked!r}")
    doc = read_doc(store, session, strict=True)
    key = str(int(trial))
    entries = [e for e in doc["trials"].get(key, []) if e.get("picture") != picture]
    entries.append(
        {
            "picture": str(picture),
            "t_ns": int(t_ns),
            "what": what,
            "picked": picked,
            "map_id": str(map_id),
            "answered_unix": round(time.time() if now is None else float(now), 3),
        }
    )
    doc["trials"][key] = sorted(entries, key=lambda e: (int(e.get("t_ns", 0)), str(e["picture"])))
    write_json(sights_path(store, session), doc)


def take_back(store: KnowledgeStore, session: str, trial: int, picture: str) -> bool:
    """Forget the answer for one picture; False when there was none (nothing written)."""
    doc = read_doc(store, session, strict=True)
    key = str(int(trial))
    before = doc["trials"].get(key, [])
    after = [e for e in before if e.get("picture") != picture]
    if len(after) == len(before):
        return False
    if after:
        doc["trials"][key] = after
    else:
        doc["trials"].pop(key, None)
    write_json(sights_path(store, session), doc)
    return True


def trial_answers(store: KnowledgeStore, session: str, trial: int) -> dict[str, dict[str, Any]]:
    """picture -> the newest answer, for one trial."""
    return _newest(read_doc(store, session)["trials"].get(str(int(trial)), []))


def _sessions(store: KnowledgeStore) -> list[str]:
    root = store.root / "labels"
    return sorted(p.name[: -len(SUFFIX)] for p in root.glob(f"*{SUFFIX}")) if root.is_dir() else []


def answers(store: KnowledgeStore, *, rejected: bool = False) -> list[dict[str, Any]]:
    """Every answer (the newest per picture) with ``session`` and ``trial``; trials the player rejected are left out
    unless ``rejected`` (``learning/rejected.py``: the same rule as evidence)."""
    from .rejected import keys, trial_key

    gone = frozenset() if rejected else keys(store)
    out: list[dict[str, Any]] = []
    for session in _sessions(store):
        for key, entries in read_doc(store, session)["trials"].items():
            if not key.lstrip("-").isdigit() or trial_key(session, int(key)) in gone:
                continue
            for e in sorted(_newest(entries).values(), key=lambda e: int(e.get("t_ns", 0))):
                out.append({**e, "session": session, "trial": int(key)})
    return out


def building_trials(store: KnowledgeStore) -> set[tuple[str, int]]:
    """(session, trial) of every trial with at least one picture the player said shows a building."""
    return {(a["session"], a["trial"]) for a in answers(store, rejected=True) if a.get("what") in BUILDINGS}


def totals(store: KnowledgeStore) -> dict[str, int]:
    """Counts for the Learning page: building pictures confirmed, on how many maps, and every answer given."""
    got = answers(store)
    building = [a for a in got if a.get("what") in BUILDINGS]
    return {
        "answers": len(got),
        "buildings": len(building),
        "maps": len({str(a.get("map_id") or "") for a in building} - {""}),
    }


def totals_line(t: dict[str, int]) -> str:
    """The Learning page's one line (a count, no promise)."""
    n, m = int(t.get("buildings", 0)), int(t.get("maps", 0))
    if n <= 0:
        if int(t.get("answers", 0)) > 0:
            return "No main building or shack confirmed in a picture yet."
        return "None yet. After a trial, the Routes page can ask what a few of its pictures show."
    return (
        f"You confirmed {n} picture{'s' if n != 1 else ''} of a main building or shack, "
        f"on {m} map{'s' if m != 1 else ''}."
    )


# ===================================================================================================== kept pictures
@dataclass(frozen=True, slots=True)
class KeptSet:
    """One trial's kept pictures (``trial_pictures`` evidence): file, names and times."""

    session: str
    trial: int
    map_id: str
    start_ns: int
    zip_path: Path
    names: tuple[str, ...]  # picture file names inside the zip, in time order
    t_s: tuple[float, ...]  # seconds since the trial's start
    half_fov: float

    def t_ns(self, i: int) -> int:
        return self.start_ns + round(self.t_s[i] * 1e9)


def picture_item(store: KnowledgeStore, session: str, trial: int) -> dict[str, Any] | None:
    from .learners.trial_pictures import NAME

    doc = store.evidence_doc(NAME, session) or {}
    return next(
        (
            i
            for i in doc.get("items", [])
            if isinstance(i, dict) and i.get("kind") == "pictures" and int(i.get("trial", -1)) == int(trial)
        ),
        None,
    )


def kept_pictures(store: KnowledgeStore, session: str, trial: int) -> KeptSet | None:
    """The trial's kept pictures, or None (none kept, thinned, or the file cannot be read). Reads the zip's
    directory only."""
    from .learners.trial_pictures import NAME

    item = picture_item(store, session, trial)
    if item is None or not item.get("file") or not int(item.get("n", 0)):
        return None
    path = store.root / "evidence" / NAME / session / str(item["file"])
    try:
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist() if n.endswith(".webp") and n.split(".", 1)[0].isdigit())
    except (OSError, zipfile.BadZipFile):
        return None
    if not names:
        return None
    hfov = item.get("hfov")
    half = float(hfov) / 2.0 if isinstance(hfov, (int, float)) and 20.0 <= float(hfov) <= 150.0 else HALF_FOV_DEG
    return KeptSet(
        session=session,
        trial=int(trial),
        map_id=str(item.get("map_id") or ""),
        start_ns=int(item.get("start_ns", 0)),
        zip_path=path,
        names=tuple(names),
        t_s=tuple(int(n.split(".", 1)[0]) / 1000.0 for n in names),
        half_fov=half,
    )


def read_picture(path: Path, name: str) -> bytes | None:
    """One kept picture's bytes as stored (already blacked out where names are), or None."""
    try:
        with zipfile.ZipFile(path) as z:
            return z.read(name)
    except (OSError, KeyError, zipfile.BadZipFile):
        return None


# ================================================================================================ where the player was
def _track(store: KnowledgeStore, session: str, trial: int) -> dict[str, Any] | None:
    doc = store.evidence_doc("trial_tracks", session) or {}
    return next(
        (
            t
            for t in doc.get("items", [])
            if isinstance(t, dict) and t.get("kind") == "track" and int(t.get("trial", -1)) == int(trial)
        ),
        None,
    )


def _trial_data(store: KnowledgeStore, session: str, trial: int, track: dict[str, Any]) -> Any:
    """The trial as map learning sees it, with the player's saved placement (``layout_learning.map_trials``, for one
    trial)."""
    from ..localization import layout_learning as ll

    td = ll.trial_data_from_track({**track, "_session": session}, store.section("mouse_yaw"), session=session)
    if td is None:
        return None
    placed = ll.alignment_labels(store, session).get(int(trial))
    if placed is not None:
        td.manual, td.manual_scale = placed[:4], placed[4]
        td.pins = ll.pin_labels(store, session).get(int(trial), ())
        td.anchors, td.joins, td.splits = ll.edit_labels(store, session).get(int(trial), ((), (), ()))
        td.guess = int(trial) in ll.guess_labels(store, session)
    return td


@dataclass
class TrialPath:
    """A trial's route in its own frame (no placement): where the player was relative to the spawn, the camera's speed,
    and which piece (between carries / hooks) each sample belongs to."""

    t: np.ndarray  # (N,) trial seconds
    x: np.ndarray
    y: np.ndarray
    cam: np.ndarray  # (N,) counted camera heading, degrees (route frame)
    piece: np.ndarray  # (N,) piece number, -1 inside a gap (carried, hooked)
    statuses: list[tuple[float, str]]

    def index(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))

    def at(self, t: float) -> tuple[float, float]:
        return float(np.interp(t, self.t, self.x)), float(np.interp(t, self.t, self.y))

    def turn_speed(self, t: float) -> float:
        a, b = (float(np.interp(v, self.t, self.cam)) for v in (t - TURN_HALF_S, t + TURN_HALF_S))
        return abs(b - a) / (2 * TURN_HALF_S)


@dataclass
class PlacedTrack:
    """A trial's route ON THE MAP as the player saved it: the same solver call that draws a saved route on the Routes
    page (``layout_learning._solved_view``: ``route_solve.solve_route`` through the player's keyframes), and the heading
    rule of its "you" marker (``playback.cursor_at``: the counted camera heading, none while the camera is not the
    player's, turned by the solved route's own turn there)."""

    path: TrialPath
    x: np.ndarray  # (N,) map metres
    y: np.ndarray
    turn: np.ndarray  # (N,) degrees from the recorded heading to the map heading

    def at(self, t: float) -> tuple[float, float, float | None]:
        """(x, y, heading) on the map at trial second ``t``; heading None while the camera is not the player's."""
        from ..ui.playback import STATUS_WORD, status_at

        p = self.path
        x, y = float(np.interp(t, p.t, self.x)), float(np.interp(t, p.t, self.y))
        if status_at(p.statuses, t) in STATUS_WORD:
            return x, y, None
        j = p.index(t)
        return x, y, (float(p.cam[j]) + float(self.turn[j])) % 360.0


def trial_path(store: KnowledgeStore, session: str, trial: int) -> tuple[TrialPath, Any] | None:
    """The route in its own frame and the trial data it came from (None: no stored route)."""
    track = _track(store, session, trial)
    if track is None:
        return None
    td = _trial_data(store, session, trial, track)
    if td is None:
        return None
    from ..localization.route_solve import route_input_from

    dpc = float(td.aligned_dpc)
    r = td.route(dpc)
    inp = route_input_from(td, dpc, r)
    t = np.asarray(inp.t, np.float64)
    if len(t) < 2:
        return None
    piece = np.full(len(t), -1, dtype=np.int64)
    for k, (i0, i1) in enumerate(inp.pieces):
        piece[i0:i1] = k
    cam = np.asarray(td.samples.yaw, np.float64) * dpc
    if len(cam) != len(t):
        cam = np.zeros(len(t))
    path = TrialPath(
        t=t,
        x=np.asarray(inp.x, np.float64),
        y=np.asarray(inp.y, np.float64),
        cam=cam,
        piece=piece,
        statuses=sorted((float(a), str(b)) for a, b in td.statuses),
    )
    return path, (td, dpc, r, inp)


def placed_track(store: KnowledgeStore, session: str, trial: int, got: Any = None) -> PlacedTrack | None:
    """Where the player was on the map, from the PLAYER's saved placement. None when the route is not placed, or its
    placement is the program's own guess accepted as it was (a guess gives no place), or the solver fails."""
    got = got if got is not None else trial_path(store, session, trial)
    if got is None:
        return None
    path, (td, _dpc, r, inp) = got
    if td.manual is None or td.guess:
        return None
    try:
        from ..localization.route_edit import RouteEdit
        from ..localization.route_solve import solve_route

        anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale))
        sol = solve_route(inp, RouteEdit(*td.manual[:3], td.manual_scale, anchors, td.joins, td.splits))
    except Exception:  # a route the solver cannot take gives no place, never an error on the page
        log.exception("could not solve the placed route of %s#%s", session, trial)
        return None
    if len(sol.x) != len(path.t):
        return None
    return PlacedTrack(path, np.asarray(sol.x, np.float64), np.asarray(sol.y, np.float64), np.asarray(sol.turn))


# ===================================================================================================== which pictures
def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _edge_distance(poly: np.ndarray, x: float, y: float) -> float:
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    ln = np.maximum((ab**2).sum(axis=1), 1e-12)
    f = np.clip(((np.array([x, y]) - a) * ab).sum(axis=1) / ln, 0.0, 1.0)
    q = a + f[:, None] * ab
    return float(np.sqrt(((q - np.array([x, y])) ** 2).sum(axis=1)).min())


def _angle(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def box_score(
    poly: np.ndarray, x: float, y: float, heading: float | None, half_fov: float = HALF_FOV_DEG
) -> float | None:
    """How well a picture taken at (x, y) looking along ``heading`` (map degrees, 0 = up, clockwise) shows the box:
    metres from it plus a little for looking off its centre; None when it is farther than ``NEAR_M`` or not in view.
    Standing inside counts whatever the heading."""
    if _inside(poly, x, y):
        return 0.0
    d = _edge_distance(poly, x, y)
    if d > NEAR_M or heading is None:
        return None
    pts = np.vstack([poly, poly.mean(axis=0)])
    bearings = np.degrees(np.arctan2(pts[:, 0] - x, -(pts[:, 1] - y))) % 360.0
    off = min(_angle(float(b), heading) for b in bearings)
    if off > half_fov:
        return None
    return d + 0.1 * off


def map_boxes(mp: Any) -> list[tuple[str, np.ndarray]]:
    """(answer kind, outline) of the map's drawn main buildings and shacks (``verified: false``: a guess to check)."""
    out = []
    for s in getattr(mp, "structures", None) or []:
        kind = BOX_TYPES.get(str(getattr(s, "type", "")))
        poly = np.asarray(getattr(s, "polygon_m", ()), np.float64)
        if kind and poly.ndim == 2 and len(poly) >= 3:
            out.append((kind, poly[:, :2]))
    return out


def near_box_scores(
    kept: KeptSet, track: PlacedTrack, boxes: Sequence[tuple[str, np.ndarray]]
) -> list[tuple[float, int, int] | None]:
    """Per picture: (score, box number, picture index) for the box it shows best, or None."""
    out: list[tuple[float, int, int] | None] = []
    for i, t in enumerate(kept.t_s):
        x, y, heading = track.at(t)
        best: tuple[float, int, int] | None = None
        for b, (_kind, poly) in enumerate(boxes):
            s = box_score(poly, x, y, heading, kept.half_fov)
            if s is not None and (best is None or s < best[0]):
                best = (s, b, i)
        out.append(best)
    return out


def choose(
    t_s: Sequence[float],
    *,
    near: Sequence[tuple[float, int, int] | None] | None = None,
    xy: Sequence[tuple[float, float]] | None = None,
    piece: Sequence[int] | None = None,
    turn: Sequence[float] | None = None,
    seed: int = 0,
    limit: int = MAX_PER_TRIAL,
) -> list[tuple[int, str]]:
    """(picture index, how it was picked) of at most ``limit`` pictures, in the order picked. Deterministic for a seed.

    (a) ``near``: up to ``NEAR_MAX`` pictures where the placed route is close to a drawn box and looks at it, best
        first, taking turns between the boxes, ``NEAR_GAP_S`` apart;
    (b) spread over the trial's pieces (in proportion to their pictures), a slow camera first, then as far from the
        pictures already picked as there is (``xy``: the route frame, within a piece; without it, in time);
    (c) at least ``RANDOM_MIN`` at random among the rest (all the rest, when (b) runs out)."""
    n = len(t_s)
    if n == 0 or limit <= 0:
        return []
    picked: list[tuple[int, str]] = []
    used: set[int] = set()
    # ---- (a) near a drawn box
    if near is not None:
        by_box: dict[int, list[tuple[float, int]]] = {}
        for got in near:
            if got is not None:
                by_box.setdefault(got[1], []).append((got[0], got[2]))
        queues = [sorted(v) for _b, v in sorted(by_box.items())]
        cap = min(NEAR_MAX, limit)
        while queues and len(picked) < cap:
            for q in list(queues):
                while q and any(abs(t_s[q[0][1]] - t_s[j]) < NEAR_GAP_S for j in used):
                    q.pop(0)
                if not q:
                    queues.remove(q)
                    continue
                i = q.pop(0)[1]
                picked.append((i, "near_box"))
                used.add(i)
                if len(picked) >= cap:
                    break
    # ---- (b) spread over the pieces
    room = max(0, min(limit, n) - len(picked) - RANDOM_MIN)
    pieces = [int(p) for p in piece] if piece is not None else [0] * n
    rest = [i for i in range(n) if i not in used and pieces[i] >= 0]
    if room and rest:
        groups: dict[int, list[int]] = {}
        for i in rest:
            groups.setdefault(pieces[i], []).append(i)
        # largest remainder: every piece in proportion to its pictures (a small piece gets one if there is room)
        total = sum(len(v) for v in groups.values())
        share = {k: room * len(v) / total for k, v in groups.items()}
        quota = {k: min(len(groups[k]), int(s)) for k, s in share.items()}
        for k in sorted(groups, key=lambda k: (-(share[k] - int(share[k])), k)):
            if sum(quota.values()) >= room:
                break
            if quota[k] < len(groups[k]):
                quota[k] += 1

        def coord(i: int) -> np.ndarray:
            return np.asarray(xy[i], np.float64) if xy is not None else np.array([float(t_s[i]), 0.0])

        for k in sorted(groups):
            members = groups[k]
            for _ in range(quota[k]):
                free = [i for i in members if i not in used]
                if not free:
                    break
                pool = [i for i in free if turn is None or turn[i] <= SLOW_DEG_S] or free  # a slow camera first
                mine = [j for j in used if pieces[j] == k]
                if not mine:  # the first of a piece: the one nearest its middle in time
                    mid = 0.5 * (t_s[members[0]] + t_s[members[-1]])
                    i = min(pool, key=lambda i: (abs(t_s[i] - mid), i))
                else:
                    i = max(pool, key=lambda i: (min(float(np.linalg.norm(coord(i) - coord(j))) for j in mine), -i))
                picked.append((i, "spread"))
                used.add(i)
    # ---- (c) at random among the rest
    left = [i for i in range(n) if i not in used]
    want = min(len(left), max(0, limit - len(picked)))
    for i in sorted(random.Random(seed).sample(left, want)):
        picked.append((i, "random"))
    return picked


def trial_seed(session: str, trial: int) -> int:
    return zlib.crc32(f"{session}#{int(trial)}".encode())


def pick(
    store: KnowledgeStore,
    registry: Any,
    session: str,
    trial: int,
    *,
    seed: int | None = None,
    limit: int = MAX_PER_TRIAL,
    answered: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """What the Routes page asks about one trial, in time order: ``{"picture", "t_ns", "t", "picked", "what", "kept"}``
    (``what`` = the player's answer, "" while unanswered). At most ``limit`` pictures, answered ones included and
    never asked again; the choice is made without looking at the answers (so it stays the same while they come in). A
    trial without kept pictures gives []."""
    kept = kept_pictures(store, session, trial)
    answered = trial_answers(store, session, trial) if answered is None else answered
    if kept is None:
        return []
    got = trial_path(store, session, trial)
    path = got[0] if got is not None else None
    near = None
    if got is not None and kept.map_id and registry is not None:
        try:
            mp = registry.get(kept.map_id) if kept.map_id in registry else None
        except Exception:
            mp = None
        boxes = map_boxes(mp) if mp is not None else []
        placed = placed_track(store, session, trial, got) if boxes else None
        if placed is not None:
            near = near_box_scores(kept, placed, boxes)
    xy = piece = turn = None
    if path is not None:
        xy = [path.at(t) for t in kept.t_s]
        piece = [int(path.piece[path.index(t)]) for t in kept.t_s]
        turn = [path.turn_speed(t) for t in kept.t_s]
    chosen = choose(
        kept.t_s, near=near, xy=xy, piece=piece, turn=turn,
        seed=trial_seed(session, trial) if seed is None else seed, limit=limit,
    )  # fmt: skip
    index = {name: i for i, name in enumerate(kept.names)}
    rows: dict[str, dict[str, Any]] = {}
    for name, a in answered.items():  # answered ones stay on the list, wherever they came from
        i = index.get(name)
        t_ns = int(a.get("t_ns", kept.t_ns(i) if i is not None else 0))
        rows[name] = {
            "picture": name,
            "t_ns": t_ns,
            "t": round((t_ns - kept.start_ns) / 1e9, 2),
            "picked": str(a.get("picked", "")),
            "what": str(a.get("what", "")),
            "kept": i is not None,
        }
    for i, how in chosen:
        name = kept.names[i]
        if name in rows:
            continue
        if len(rows) >= limit:
            break
        rows[name] = {"picture": name, "t_ns": kept.t_ns(i), "t": round(kept.t_s[i], 2), "picked": how, "what": "",
                      "kept": True}  # fmt: skip
    return sorted(rows.values(), key=lambda r: (r["t_ns"], r["picture"]))


# ===================================================================================================== what they tell
def summary(store: KnowledgeStore, registry: Any = None) -> dict[str, dict[str, Any]]:
    """Per map: how many pictures got each answer, and - for answers on trials whose route the PLAYER placed - where
    the player stood and looked at that moment (map metres, heading 0 = up, clockwise; None while the camera was not
    theirs). A route not placed, or placed as the program's guess, gives no place (``unplaced`` counts those)."""
    out: dict[str, dict[str, Any]] = {}
    tracks: dict[tuple[str, int], tuple[PlacedTrack | None, int]] = {}
    for a in answers(store):
        sess, trial = a["session"], a["trial"]
        if (sess, trial) not in tracks:
            track = _track(store, sess, trial)
            start = int(track.get("start_ns", 0)) if track else 0
            tracks[(sess, trial)] = (placed_track(store, sess, trial) if track else None, start)
        placed, start = tracks[(sess, trial)]
        map_id = str(a.get("map_id") or "")
        if not map_id:
            item = picture_item(store, sess, trial) or _track(store, sess, trial) or {}
            map_id = str(item.get("map_id") or "")
        m = out.setdefault(map_id, {"counts": dict.fromkeys(WHATS, 0), "placed": [], "unplaced": 0})
        m["counts"][a["what"]] += 1
        if placed is None:
            m["unplaced"] += 1
            continue
        x, y, heading = placed.at((int(a["t_ns"]) - start) / 1e9)
        m["placed"].append(
            {
                "session": sess,
                "trial": trial,
                "picture": a["picture"],
                "t_ns": int(a["t_ns"]),
                "what": a["what"],
                "picked": a.get("picked", ""),
                "x": round(x, 2),
                "y": round(y, 2),
                "heading": None if heading is None else round(heading, 1),
            }
        )
    return out
