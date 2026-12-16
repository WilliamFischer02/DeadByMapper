"""The pane's "around you" view (docs/UI_DESIGN.md "Around you"): the trial's OWN map in the route frame.

Where the player is relative to their own trail and finds is known from the first step; where they are on the
published map is known in a third to half of the trials at best, after minutes. So while the pose is not LOCKED
the pane centres on the player: a sharp dot, the current route SEGMENT's trail and finds around it (route frame,
up = the way the player looked at the start), the published map as a small inset with its soft area.

Honesty (pure functions here, tested in tests/test_ui_around.py):
- everything is dead-reckoned: a find's error grows with the length WALKED since the player was last there.
  MEASURED on 13 picture-confirmed revisits in 10 recorded trials (scratchpad revisit_error.py; interaction stops
  whose frames match, ORB >= 60 inliers): 0.8-4.5 m after 9-51 m walked (median 2.5), 2.9-9.2 m after 74-110 m,
  10 m after 328 m, 42-57 m after 565-695 m. ``err90`` = 3 m + 9 % of the walked length bounds all but one
  (57 m at 565 m: 52 m); the median runs at about 2.5 m + 3.5 %. Fade and soft base follow ``err90``.
- a carry, a hook or an unhook starts a new segment (world/match_model.py); nothing of an earlier one is drawn
  (9 revisits across one were 18-85 m off), only counted ("3 before the hook").
- no conversion between the route frame and the map frame here: the display governor keeps ruling the map.
- no distance finer than 5 m, none across segments.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from deadbymapper.core.events import PoseStatus

# measured (module docstring): p90 error of a find = ERR_BASE_M + ERR_PER_M x metres walked since the last visit
ERR_BASE_M = 3.0
ERR_PER_M = 0.09
ERR_MEDIAN = (2.5, 0.035)  # the median's (base, per metre): for the report, not drawn
FADE_SHARP_M = 6.0  # p90 below this: drawn sharp (about 33 m walked)
FADE_FLOOR_M = 30.0  # p90 at which the fade reaches its floor (300 m walked)
FADE_FLOOR = 0.3  # never fainter than this while drawn
ERR_DROP_M = 40.0  # p90 beyond this (about 410 m walked): wider than the view - not drawn, counted as "faded"
TRAIL_CHUNK_M = 20.0  # the trail is drawn in pieces of this many metres walked (each fades as a whole)
TRAIL_KEEP_M = (FADE_FLOOR_M - ERR_BASE_M) / ERR_PER_M  # trail older than this (walked) is not drawn

RADIUS_MIN_M, RADIUS_MAX_M = 25.0, 40.0  # the view shows this much around the player (short half-side)
RADIUS_HYST_M = 4.0  # the zoom changes only when the wanted radius moved this much

TO_MAP_S = 3.0  # LOCKED held this long: the pane switches to the map view
TO_YOU_S = 5.0  # no lock for this long: back to "around you"

AROUND_KINDS = ("generator", "exit_gate", "pallet", "vault", "basement")
ARROW_KINDS = ("generator", "exit_gate")
MAX_ARROWS = 4
CAUSE_WORD = {"carry": "the carry", "hook": "the hook", "unhook": "the hook"}  # an unhook ends a hook
CAUSE_TALLY = {cause: f"before {word}" for cause, word in CAUSE_WORD.items()}  # the pane's tally word
CENTRES = ("you", "map")


def norm_center(v: Any) -> str:
    return v if v in CENTRES else "you"


def err90(walked_since: float) -> float:
    """The p90 distance (metres) between where a find is drawn and where it is, ``walked_since`` metres after the
    player was last at it (MEASURED, module docstring)."""
    return ERR_BASE_M + ERR_PER_M * max(0.0, walked_since)


def fade(walked_since: float, spread_m: float = 0.0) -> float:
    """Opacity of a find / a piece of trail walked ``walked_since`` metres ago (0 = not drawn); ``spread_m``: what a
    relink chain adds to its uncertainty (a find of an earlier segment brought back by a relink)."""
    e = err90(walked_since) + max(0.0, spread_m)
    if e > ERR_DROP_M:
        return 0.0
    if e <= FADE_SHARP_M:
        return 1.0
    t = min(1.0, (e - FADE_SHARP_M) / (FADE_FLOOR_M - FADE_SHARP_M))
    return round(1.0 - t * (1.0 - FADE_FLOOR), 3)


def coarse_m(d: float) -> int:
    """A distance for words: steps of 5 m below 30 m, 10 m below 100 m, then 50 m; never below 5 m."""
    step = 5 if d < 30 else 10 if d < 100 else 50
    return max(5, int(d / step + 0.5) * step)


def route_pose(pose: Any) -> tuple[float, float, float] | None:
    """The player in the ROUTE frame: (x, y, heading deg or -1). The heading is the camera's in the route frame
    (0 = the way the player looked at the start). None: no route position yet."""
    if pose is None:
        return None
    if getattr(pose, "relative", False):
        x, y = float(pose.x), float(pose.y)
        h = pose.heading_deg
    else:
        rel = getattr(pose, "rel_xy", None)
        if rel is None:
            return None
        x, y = float(rel[0]), float(rel[1])
        h = None if pose.heading_deg is None or pose.psi_deg is None else pose.heading_deg - pose.psi_deg
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y, -1.0 if h is None or not math.isfinite(h) else float(h) % 360.0)


def pose_locked(pose: Any) -> bool:
    """A LOCKED dot the pane may draw (the governor's "dot", or an ungoverned pose) - the only time the map view
    takes over from "around you"."""
    return (
        pose is not None
        and not getattr(pose, "relative", False)
        and pose.status == PoseStatus.LOCKED
        and getattr(pose, "display", "") in ("", "dot")
    )


class AroundSwitch:
    """Which view the pane shows in a trial, with hysteresis (never flaps): "around you" from the trial's start;
    the map once a LOCKED dot has held TO_MAP_S; back after TO_YOU_S without one."""

    def __init__(self) -> None:
        self.on = False
        self._started = False  # in a trial (and enabled) since the last update
        self._since: float | None = None  # when the condition to switch began

    def update(self, *, enabled: bool, in_trial: bool, locked: bool, now: float) -> bool:
        if not (enabled and in_trial):
            self.on, self._started, self._since = False, False, None
            return False
        if not self._started:  # a trial begins (or the player switched to "you"): no waiting
            self.on, self._started, self._since = not locked, True, None
            return self.on
        wants_switch = locked if self.on else not locked
        if not wants_switch:
            self._since = None
        elif self._since is None:
            self._since = now
        elif now - self._since >= (TO_MAP_S if self.on else TO_YOU_S):
            self.on, self._since = not self.on, None
        return self.on


def wanted_radius(nearest_m: float | None) -> float:
    """The view's radius: the nearest unfinished generator in view with a margin, within 25-40 m."""
    if nearest_m is None:
        return RADIUS_MIN_M
    return max(RADIUS_MIN_M, min(RADIUS_MAX_M, 1.15 * nearest_m + 3.0))


def next_radius(prev: float | None, nearest_m: float | None) -> float:
    want = wanted_radius(nearest_m)
    at_limit = want in (RADIUS_MIN_M, RADIUS_MAX_M) and want != prev
    if prev is None or abs(want - prev) >= RADIUS_HYST_M or at_limit:
        return round(want, 1)
    return prev


def linked(d: Any) -> bool:
    """A find of an earlier segment that a relink placed in the current frame (DiscoveredView.ax / ay)."""
    return getattr(d, "ax", None) is not None and getattr(d, "ay", None) is not None


def since_w(d: Any) -> float:
    """The walked length the find's error grows from: its last visit, or the relink that brought it back."""
    return float(getattr(d, "link_walked_m", 0.0)) if linked(d) else float(getattr(d, "last_walked_m", 0.0))


def spread_of(d: Any) -> float:
    return float(getattr(d, "link_spread_m", 0.0)) if linked(d) else 0.0


def _where(d: Any) -> tuple[float, float]:
    if linked(d):
        return float(d.ax), float(d.ay)
    lx, ly = getattr(d, "lx", None), getattr(d, "ly", None)
    if lx is not None and ly is not None:
        return float(lx), float(ly)
    return float(d.rx), float(d.ry)


def find_key(d: Any) -> str:
    """A find's identity across snapshots (its kind, the moment and the place it was first found)."""
    return f"{getattr(d, 'kind', '')}:{getattr(d, 'first_ns', 0)}:{getattr(d, 'rx', 0.0)}:{getattr(d, 'ry', 0.0)}"


def on_screen(finds: Sequence[Any], at: tuple[float, float], radius: float, arrows: Sequence[Mapping]) -> list[Any]:
    """The finds the view really shows: inside the view radius (the arrow rule's 0.92) or with an edge pointer.
    Anything else - a 5th pointer, a pallet out of view, a faded find - is counted in the tally, never lost."""
    keys = {a.get("key") for a in arrows}
    return [
        d
        for d in finds
        if find_key(d) in keys or math.hypot(_where(d)[0] - at[0], _where(d)[1] - at[1]) <= radius * 0.92
    ]


def tally_word(items: Sequence[Any], drawn: set[int], segment: int, cause: str) -> str:
    """The tally's word: "before the hook" only when EVERY counted, undrawn find is from an earlier segment;
    "noted" when any of this segment's is among them (out of view, faded, beyond the pointers)."""
    undrawn = [
        d for n, d in enumerate(items or ()) if getattr(d, "kind", "") in ("generator", "exit_gate") and n not in drawn
    ]
    if undrawn and all(int(getattr(d, "segment", 0)) != segment for d in undrawn):
        return CAUSE_TALLY.get(cause, "noted")
    return "noted"


def current_finds(items: Iterable[Any], segment: int, walked: float) -> tuple[list[Any], list[Any], int]:
    """(drawable finds: this segment's and earlier ones a relink brought back; earlier segments' finds that no link
    places - counted, never drawn; finds faded out by distance). A find merged into another by a relink is neither:
    the one it merged into stands for it."""
    now, before, faded = [], [], 0
    for d in items or ():
        if getattr(d, "kind", "") not in AROUND_KINDS or not getattr(d, "located", True):
            continue
        if int(getattr(d, "merged_into", -1)) >= 0:
            continue
        if int(getattr(d, "segment", 0)) != segment and not linked(d):
            before.append(d)
        elif fade(walked - since_w(d), spread_of(d)) <= 0.0:
            faded += 1
        else:
            now.append(d)
    return now, before, faded


def before_view(before: Sequence[Any], cause: str) -> dict[str, Any]:
    """The tally of finds of earlier segments: never drawn, never a distance - "3 before the hook"."""
    counted = [d for d in before if getattr(d, "kind", "") in ("generator", "exit_gate", "pallet")]
    if not counted:
        return {"n": 0, "text": ""}
    word = CAUSE_WORD.get(cause, "the break")
    return {"n": len(counted), "text": f"{len(counted)} before {word}"}


def finds_view(finds: Sequence[Any], walked: float, models: Mapping[str, list] | None = None) -> list[dict[str, Any]]:
    """This segment's finds for the view, north first (the tilted view paints far to near). ``w``: walked at the
    last visit - the view fades each with (walked now - w). ``models``: 3-D faces per kind/state key."""
    out = []
    for d in finds:
        x, y = _where(d)
        item = {
            "kind": d.kind,
            "x": round(x, 1),
            "y": round(y, 1),
            "state": str(d.state),
            "w": round(since_w(d), 1),
            "sp": round(spread_of(d), 1),  # > 0: brought back by a relink (the view fades it in, once)
            "id": f"{d.kind}:{d.first_ns}",
        }
        if models is not None:
            faces = models.get(model_key(d.kind, str(d.state)), [])
            item["faces"] = faces
            item["box"] = model_box(faces)
        out.append(item)
    out.sort(key=lambda it: (it["kind"] != "basement", it["y"]))
    return out


def model_box(faces: Sequence[Mapping[str, Any]]) -> list[float]:
    """A model's extent in its own ground metres (u0, v0, u1, v1; v on the tilted ground, as Faces3D maps it): the
    view draws a find only while this box (scaled as drawn) lies inside the canvas."""
    us = [v for f in faces for v in list(f.get("p", []))[0::2]]
    vs = [v for f in faces for v in list(f.get("p", []))[1::2]]
    if not us:
        return [0.0, 0.0, 0.0, 0.0]
    return [round(min(us), 2), round(min(vs), 2), round(max(us), 2), round(max(vs), 2)]


def clip_polyline(
    pts: Sequence[tuple[float, float]], x0: float, y0: float, x1: float, y1: float
) -> list[list[tuple[float, float]]]:
    """The parts of a polyline inside the rectangle [x0, x1] x [y0, y1] (Liang-Barsky per segment, runs joined).
    The view cuts its own geometry to the canvas instead of trusting the scene graph's clip (the software
    renderer drew shapes over the header at 150 / 200 %). QML mirror: AroundView.clipRuns."""
    runs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for (ax, ay), (bx, by) in itertools.pairwise(pts):
        dx, dy = bx - ax, by - ay
        t0, t1, ok = 0.0, 1.0, True
        for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
            if p == 0:
                if q < 0:
                    ok = False
                    break
                continue
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                ok = False
                break
        if not ok:
            if cur:
                runs.append(cur)
                cur = []
            continue
        a = (ax + t0 * dx, ay + t0 * dy)
        b = (ax + t1 * dx, ay + t1 * dy)
        if not cur:
            cur = [a]
        cur.append(b)
        if t1 < 1.0:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) > 1]


def model_key(kind: str, state: str) -> str:
    return f"{kind}:{'completed' if kind == 'generator' and state == 'completed' else ''}"


def trail_chunks(trail: Sequence[tuple[float, float, float]], walked: float) -> tuple[list[dict], list[dict]]:
    """The segment's trail in pieces of TRAIL_CHUNK_M walked: (closed pieces, the open last piece's points).
    Closed pieces only change when one closes (every ~20 m) - the view fades each as a whole with its end's
    walked length. Pieces older than TRAIL_KEEP_M are left out."""
    if not trail:
        return [], []
    closed: list[dict] = []
    cur: list[dict] = []
    start_w = trail[0][2]
    bound = math.floor(start_w / TRAIL_CHUNK_M) * TRAIL_CHUNK_M + TRAIL_CHUNK_M
    for x, y, w in trail:
        cur.append({"x": round(x, 2), "y": round(y, 2)})
        if w >= bound:
            if walked - w <= TRAIL_KEEP_M and len(cur) >= 2:
                closed.append({"w": round(w, 1), "pts": cur})
            cur = [cur[-1]]
            bound = math.floor(w / TRAIL_CHUNK_M) * TRAIL_CHUNK_M + TRAIL_CHUNK_M
    return closed, cur


LINKED_POINTS = 600  # a returning segment's trail is drawn with at most this many points
REVIEW_POINTS = 500  # ... and each segment of the review


def _thin(pts: Sequence[tuple[float, float, float]], most: int) -> list[tuple[float, float, float]]:
    if len(pts) <= most:
        return list(pts)
    step = math.ceil(len(pts) / most)
    out = list(pts[::step])
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


def linked_view(linked_trails: Sequence[Any]) -> list[dict[str, Any]]:
    """Earlier segments' trails a relink chain brought into the current frame: one piece per segment (one opacity:
    its error is the chain's spread plus the walking since the link)."""
    out = []
    for seg, spread, link_w, pts in linked_trails or ():
        if len(pts) < 2:
            continue
        out.append(
            {
                "seg": int(seg),
                "sp": round(float(spread), 1),
                "w": round(float(link_w), 1),
                "pts": [{"x": round(x, 2), "y": round(y, 2)} for x, y, _w in _thin(pts, LINKED_POINTS)],
            }
        )
    return out


def review_view(match: Any, models: Mapping[str, list] | None = None) -> dict[str, Any]:
    """The whole trial's own route after it ended (escaped / died / trial over), in the route frame, never on the
    map: every segment as walked (a segment a relink chain ties to the last one is drawn in its frame; the others
    as they were dead-reckoned), broken where it broke; the finds on it (merged ones once); start and end. Empty
    when there is no route."""
    segs: list[dict[str, Any]] = []
    placed = {int(seg): pts for seg, _sp, _w, pts in getattr(match, "linked_trails", ()) or ()}
    for seg, pts in getattr(match, "past_trails", ()) or ():
        use = placed.get(int(seg), pts)
        if len(use) >= 2:
            segs.append({"seg": int(seg), "linked": int(seg) in placed, "pts": _thin(use, REVIEW_POINTS)})
    cur = getattr(match, "seg_trail", ()) or ()
    if len(cur) >= 2:
        segs.append({"seg": int(getattr(match, "segment", 0)), "linked": False, "pts": _thin(cur, REVIEW_POINTS)})
    if not segs:
        return {}
    segs.sort(key=lambda s: s["seg"])
    finds = []
    for d in getattr(match, "discovered", ()) or ():
        if getattr(d, "kind", "") not in AROUND_KINDS or not getattr(d, "located", True):
            continue
        if int(getattr(d, "merged_into", -1)) >= 0:
            continue
        x, y = _where(d)
        item = {"kind": d.kind, "x": round(x, 1), "y": round(y, 1), "state": str(d.state), "w": 0.0, "sp": 0.0,
                "id": f"{d.kind}:{d.first_ns}"}  # fmt: skip
        if models is not None:
            faces = models.get(model_key(d.kind, str(d.state)), [])
            item["faces"] = faces
            item["box"] = model_box(faces)
        finds.append(item)
    finds.sort(key=lambda it: (it["kind"] != "basement", it["y"]))
    xs = [p[0] for s in segs for p in s["pts"]] + [f["x"] for f in finds]
    ys = [p[1] for s in segs for p in s["pts"]] + [f["y"] for f in finds]
    first, last = segs[0]["pts"][0], segs[-1]["pts"][-1]
    return {
        "segs": [
            {
                "seg": s["seg"],
                "linked": s["linked"],
                "pts": [{"x": round(p[0], 2), "y": round(p[1], 2)} for p in s["pts"]],
            }
            for s in segs
        ],
        "finds": finds,
        "start": {"x": round(first[0], 2), "y": round(first[1], 2)},
        "end": {"x": round(last[0], 2), "y": round(last[1], 2)},
        "box": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
        "breaks": len(segs) - 1,
    }


def trail_head(trail: Sequence[tuple[float, float, float]], split_w: float) -> list[dict]:
    """The open last piece of the trail: the points from the last closed piece's end (walked ``split_w``) on,
    read from the end (a few dozen points, every tick)."""
    out: list[dict] = []
    for x, y, w in reversed(trail):
        out.append({"x": round(x, 2), "y": round(y, 2)})
        if w <= split_w:
            break
    out.reverse()
    return out


def arrows_view(
    finds: Sequence[Any], at: tuple[float, float], walked: float, radius: float
) -> tuple[list[dict[str, Any]], float | None]:
    """Edge pointers to this segment's generators not done and exit gates outside the view radius, nearest
    unfinished generator first, with a coarse distance; and the distance to the nearest unfinished generator
    (for the zoom). Bearing: degrees in the route frame, 0 = up, clockwise (quantised to 5 deg)."""
    rows = []
    for d in finds:
        if d.kind not in ARROW_KINDS or (d.kind == "generator" and d.state == "completed"):
            continue
        x, y = _where(d)
        dist = math.hypot(x - at[0], y - at[1])
        rows.append((d.kind != "generator", dist, d, x, y))
    rows.sort(key=lambda r: (r[0], r[1]))
    # no distance across segments: a find a relink brought back gets a pin, never a number or the first place
    gens = [r[1] for r in rows if not r[0] and not linked(r[2])]
    nearest = gens[0] if gens else None
    out = []
    for gate, dist, d, x, y in rows:
        if dist <= radius * 0.92:
            continue
        bearing = math.degrees(math.atan2(x - at[0], -(y - at[1]))) % 360.0
        err = err90(walked - since_w(d)) + spread_of(d)
        out.append(
            {
                "key": find_key(d),
                # the hint states the distance only while the find's own error is under half of it
                "sure": not linked(d) and err <= dist / 2.0,
                "kind": d.kind,
                "x": round(x, 1),
                "y": round(y, 1),
                "bearing": round(bearing / 5.0) * 5.0 % 360.0,
                "label": "" if linked(d) else f"{coarse_m(dist)} m",
                "first": not gate and not linked(d) and dist == nearest,
                "a": fade(walked - since_w(d), spread_of(d)),
            }
        )
        if len(out) >= MAX_ARROWS:
            break
    return out, nearest
