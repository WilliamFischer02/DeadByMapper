"""What the player found this trial and where the pane may draw it: finds pinned on the map, the route frame's
breadcrumb, the soft regions of an "area" pose, the "noted" tally and the answer to a hotkey mark."""

from __future__ import annotations

import math
from typing import Any

from ...core.events import PoseStatus
from .common import _f, _i

DISCOVERED_KINDS = ("generator", "exit_gate", "chest", "totem", "hook", "pallet", "vault", "basement")
# What the player did at a place (PlaceObserved, match_model._on_place): a pallet they dropped, a vault (a window
# OR a fallen pallet - never drawn or called a pallet), the basement's stairs. Never snapped onto a map spot.
PLACE_KINDS = ("pallet", "vault", "basement")
# The basement is an AREA, never a point: its stairs are up to ~15 m back along the route from where the
# BASEMENT TIME line put it (docs/research/2026-12-15/2_pallets_stairs_basement.md, 1.3 and 5).
BASEMENT_AREA_M = 15.0
# A find this close to one of the map's own generator / gate spots IS that object: it is drawn on the
# spot (one marker, not two side by side), and a gate takes the spot's wall orientation.
SNAP_GEN_M = 5.0
SNAP_GATE_M = 8.0
# Statuses whose pose carries a placement of the route on the map. SEARCHING is the ESTIMATE: the best
# placement so far, shown from the first generator on (the player asked for it, 2026-11-10). What was
# found and the recent route are drawn through it and move with it when it is corrected.
MAPPED_STATUSES = (PoseStatus.LOCKED, PoseStatus.CONVERGING, PoseStatus.LOST, PoseStatus.SEARCHING)


def route_to_map(rx: float, ry: float, pose: Any) -> tuple[float, float] | None:
    """A point in the trial's ROUTE frame -> map metres through the current pose hypothesis
    (world = R(psi) @ (p_rel - rel_xy) + (x, y), clockwise in the y-down frame). None when the pose
    has no placement (breadcrumb, no fix yet) - then nothing is drawn on the map. An ESTIMATE (status
    SEARCHING) is a placement: it is drawn, labelled as an estimate, and corrected as the trial goes on."""
    if (
        pose is None
        or pose.relative
        or pose.psi_deg is None
        or pose.rel_xy is None
        or pose.status not in MAPPED_STATUSES
        or getattr(pose, "display", "") in ("area", "none")  # an area is not a place (review 8)
    ):
        return None
    px, py = _f(pose.x, float("nan")), _f(pose.y, float("nan"))
    psi = _f(pose.psi_deg, float("nan"))
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(psi)):
        return None
    c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
    dx, dy = _f(rx) - _f(pose.rel_xy[0]), _f(ry) - _f(pose.rel_xy[1])
    return (c * dx - s * dy + px, s * dx + c * dy + py)


def regions_view(pose: Any) -> list[dict[str, float]]:
    """The soft regions of an "area" pose (round 4, localization/display.py), heaviest first:
    {x, y, r (metres), w (smoothed mass)}. Empty for every other pose."""
    if pose is None or getattr(pose, "display", "") != "area":
        return []
    out = []
    for reg in getattr(pose, "regions", ()) or ():
        x, y, r, w = (_f(v, float("nan")) for v in reg)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(r) and r > 0:
            out.append({"x": round(x, 2), "y": round(y, 2), "r": round(r, 1), "w": _f(w, 0.0, 3)})
    return out


def _snap(x: float, y: float, spots: Any, radius: float) -> Any:
    best, best_d = None, radius
    for sp in spots or ():
        if getattr(sp, "state", "") == "not_spawned":
            continue
        d = math.hypot(_f(sp.x) - x, _f(sp.y) - y)
        if d <= best_d:
            best, best_d = sp, d
    return best


def discovered_view(items: Any, pose: Any, gens: Any = (), gates: Any = ()) -> dict[str, Any]:
    """What the player found this trial, for the pane. ``frame``: "map" = mapped through the pose
    (drawn on the map), "route" = route coordinates (drawn in the breadcrumb view), "none" = cannot
    be placed yet (a mapped trial without a fix: never draw a guessed spot). On the map, a find next
    to one of the map's generator / gate spots is drawn ON that spot (``gens`` / ``gates``: the
    match's GenView / GateView); ``facing`` is the gate's wall orientation, -1 when unknown."""
    # ``i``: the find's index in the snapshot (what is drawn vs. noted only, ``noted_view``). A mark made
    # before the route had any position (``located`` False) has no place to be drawn at.
    indexed = [
        (n, d)
        for n, d in enumerate(items or ())
        if getattr(d, "kind", "") in DISCOVERED_KINDS and getattr(d, "located", True)
    ]
    items = [d for _n, d in indexed]
    index = {id(d): n for n, d in indexed}
    if not items:
        return {"frame": "none", "items": []}
    if pose is not None and pose.relative:
        frame = "route"
        pts = [(_f(d.rx), _f(d.ry)) for d in items]
    else:
        # a find is drawn where it was PINNED (match_model.DiscoveredView); only one that has no pin
        # yet goes through the current pose
        mapped = [
            (_f(d.mx), _f(d.my))
            if getattr(d, "mx", None) is not None and getattr(d, "my", None) is not None
            else route_to_map(d.rx, d.ry, pose)
            for d in items
        ]
        # (one found before the trial had any placement, and still without one, is simply not drawn)
        placed = [(d, p) for d, p in zip(items, mapped, strict=True) if p is not None]
        if pose is None or not placed:
            return {"frame": "none", "items": []}
        frame = "map"
        items = [d for d, _p in placed]
        pts = [p for _d, p in placed]
    out = []
    for d, (px, py) in zip(items, pts, strict=True):
        x, y, facing = px, py, -1.0
        # Pinned under a mere estimate (or not pinned at all): the spot is approximate. It is drawn
        # dimmed and never snapped onto one of the map's own spots - a guess must not look exact.
        # (a find without a pin is drawn through the pose of the moment: as good as that pose)
        pinned = getattr(d, "mx", None) is not None and getattr(d, "my", None) is not None
        quality = int(getattr(d, "pin", 0) or 0) if pinned else (2 if pose.status == PoseStatus.LOCKED else 1)
        # the basement is never a spot: up to ~15 m off by nature, so it is approximate in every frame
        approx = (frame == "map" and quality < 2) or d.kind == "basement"
        if not approx and frame == "map" and d.kind == "generator":
            spot = _snap(px, py, gens, SNAP_GEN_M)
            if spot is not None:
                x, y = _f(spot.x), _f(spot.y)
        elif not approx and frame == "map" and d.kind == "exit_gate":
            spot = _snap(px, py, gates, SNAP_GATE_M)
            if spot is not None:
                x, y, facing = _f(spot.x), _f(spot.y), _f(getattr(spot, "facing_deg", None), -1.0)
        item = {
            "kind": d.kind,
            "x": round(x, 1),
            "y": round(y, 1),
            "state": str(d.state),
            "visits": _i(d.visits),
            "facing": facing,
            "approx": approx,
            "i": index[id(d)],
        }
        if d.kind == "basement":
            item["r"] = BASEMENT_AREA_M  # metres: drawn as an area of this radius, never a marker
        out.append(item)
    # what the player did at places lies UNDER the objectives (quieter: a trial can hold 15+ vaults); the
    # basement area under everything, then vaults, then pallets
    order = {"basement": 0, "vault": 1, "pallet": 2}
    out.sort(key=lambda it: order.get(it["kind"], 3))
    return {"frame": frame, "items": out}


# what the pane's "noted" tally counts: generators and gates first; dropped pallets after them (the owner's
# "which pallets along my route are already down" - nothing is drawn on most real trials yet). A vault spot is
# not counted (a window or a pallet: 15+ a trial), nor the basement (an area, not a thing to count).
NOTED_KINDS = ("generator", "exit_gate", "pallet")


def drawn_finds(view: dict[str, Any], has_map: bool) -> set[int]:
    """Indices of the finds the pane DRAWS for ``view`` (discovered_view): on the map (frame "map"), or
    in the breadcrumb view, which only exists on a map without geometry. A route-frame find on a map WITH
    geometry (no fix yet) is not drawn anywhere: a guessed spot would read as knowledge."""
    frame = view.get("frame", "none")
    if frame == "map" or (frame == "route" and not has_map):
        return {int(it["i"]) for it in view.get("items", ()) if "i" in it}
    return set()


def noted_view(items: Any, drawn: set[int]) -> dict[str, int]:
    """The pane's tally: generators and exit gates found or marked this trial that are NOT drawn (no
    position earned yet, or no position at all). It never says where they are."""
    out = dict.fromkeys(NOTED_KINDS, 0)
    for n, d in enumerate(items or ()):
        kind = getattr(d, "kind", "")
        if kind in out and n not in drawn:
            out[kind] += 1
    return out


def mark_where(items: Any, find: int, drawn: set[int], frame: str) -> str:
    """Where the find a hotkey mark went to is shown, for the confirmation: "map" (drawn on the map),
    "route" (in the breadcrumb view), "later" (noted; drawn once the position is known), "unknown" (made
    before the route had any position: it will never be placed), "" (a note, or nothing to say)."""
    items = tuple(items or ())
    if find < 0 or find >= len(items):
        return ""
    if not getattr(items[find], "located", True):
        return "unknown"
    if find in drawn:
        return "map" if frame == "map" else "route"
    return "later"
