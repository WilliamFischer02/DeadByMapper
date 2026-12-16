"""The pane's "around you" view (docs/UI_DESIGN.md "Around you"; ui/around.py has the geometry): the current
segment's finds and trail, where the player is in the ROUTE frame, and the whole trial's route after it."""

from __future__ import annotations

from typing import Any

from .. import around as ar
from .finds import BASEMENT_AREA_M
from .map3d_layers import _squash3d, _symbol_m

# "around you" (ui/around.py): nothing to draw (out of a trial, LOCKED, or the player chose the map)
EMPTY_AROUND: dict[str, Any] = {
    "seg": 0,
    "cause": "",
    "before": {"n": 0, "text": ""},
    "faded": 0,
    "finds": [],
    "trail": [],
}


def around_content(
    m: Any, seg: int, before: Any, faded: int, finds: Any, walked: float, closed: list[Any], models: Any
) -> dict[str, Any]:
    """What the view draws of the current segment (``ar.current_finds``: finds, before, faded; ``closed``: the
    trail's closed pieces, ``ar.trail_chunks``). ``models``: the 3-D find models, None in the 2-D view."""
    return {
        "seg": seg,
        "cause": m.segment_cause,
        "before": ar.before_view(before, m.segment_cause),
        "faded": faded,
        "finds": [
            {**it, "r": BASEMENT_AREA_M} if it["kind"] == "basement" else it
            for it in ar.finds_view(finds, walked, models)
        ],
        "trail": closed,
        "errBase": ar.ERR_BASE_M,
        "errPer": ar.ERR_PER_M,
        "fadeSharp": ar.FADE_SHARP_M,
        "fadeFloorM": ar.FADE_FLOOR_M,
        "fadeFloor": ar.FADE_FLOOR,
        "errDrop": ar.ERR_DROP_M,
        "squash": _squash3d() if models is not None else 1.0,
        "symbolM": _symbol_m(),
        "view3d": models is not None,
    }


def around_at(x: float, y: float, heading: float, walked: float, radius: Any, placed: bool) -> dict[str, Any]:
    """Where the player is in the ROUTE frame (changes every tick while walking: nothing drawn as a path uses it)."""
    return {
        "x": round(x, 2),
        "y": round(y, 2),
        "heading": round(heading, 1),
        "walked": round(walked, 1),
        "radius": radius,
        "placed": placed,
    }


def review_for_view(view: dict[str, Any], models: Any) -> dict[str, Any]:
    """``ar.review_view`` with the 2-D / 3-D drawing parameters (empty stays empty)."""
    if view:
        view = {**view, "squash": _squash3d() if models is not None else 1.0, "symbolM": _symbol_m(),
                "view3d": models is not None}  # fmt: skip
    return view
