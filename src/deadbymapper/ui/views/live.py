"""The pane in a trial: the player's dot, the generators and gates, the trail, the ghost rings, the terror band
and heartbeat, and the header's numbers and line (docs/UI_DESIGN.md "The glance contract")."""

from __future__ import annotations

import math
from typing import Any

from ...core.events import MatchState, PlayerStatus, PoseStatus
from .common import _f, _i, _r
from .finds import MAPPED_STATUSES, mark_where

ROUTE_POINTS = 360  # post-match route: enough for a smooth polyline, cheap for the scene graph
BEAT_LOW = 0.45  # the heartbeat meter's low between beats


def beat_at(t_ms: float, bpm: float) -> float:
    """The beat at ``t_ms``: one per 60 / bpm s, 110 ms at full, then down to BEAT_LOW (OutCubic); 0.05 steps."""
    period = 60000.0 / max(bpm, 30.0)
    ph = t_ms % period
    if ph < 110.0:
        return 1.0
    u = min(1.0, (ph - 110.0) / max(220.0, period - 110.0))
    return round((1.0 - (1.0 - BEAT_LOW) * (1.0 - (1.0 - u) ** 3)) * 20.0) / 20.0


def gens_view(gens: Any) -> list[dict[str, Any]]:
    return [
        {
            "id": g.id,
            "x": _f(g.x),
            "y": _f(g.y),
            "state": g.state,
            "sigma": _f(g.sigma_m, -1.0),
            "fixed": bool(g.fixed),
            "rank": _i(g.recommended_rank or 0),
        }
        for g in gens
    ]


def gates_view(gates: Any) -> list[dict[str, Any]]:
    return [
        {
            "id": g.id,
            "x": _f(g.x),
            "y": _f(g.y),
            "state": g.state,
            "facing": _f(g.facing_deg, -1.0),
        }
        for g in gates
    ]


def crumbs_view(path: list[Any]) -> list[dict[str, float]]:
    """The breadcrumb (route frame) of a pose without a placement: the localizer's ``rel_path`` (t, x, y)."""
    return [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for _t, x, y in path]


def hyp_view(p: Any) -> list[dict[str, float]]:
    """The ghost rings: the other hypotheses of a pose that is still locating."""
    hyp = []
    if p is not None and p.status in (PoseStatus.SEARCHING, PoseStatus.CONVERGING, PoseStatus.LOST):
        hyp = [
            {"x": _r(x, 0.5), "y": _r(y, 0.5), "w": _f(w, 0.0, 2)}
            for x, y, w in p.hypotheses[1:]
            if _f(w) > 0.06 and _f(x, -1.0) != -1.0 and _f(y, -1.0) != -1.0
        ]
    return hyp


def terror_view(t: Any) -> dict[str, Any]:
    return (
        {
            "active": True,
            "tier": max(0, min(3, _i(t.tier))),
            "inner": _f(t.inner_m, 0.0, 2),
            "outer": _f(t.outer_m, 0.0, 2),
            "chase": bool(t.in_chase),
            "bpm": _f(t.bpm, 0.0, 1),
            "lullaby": bool(t.lullaby),
            # False: presence/intensity only - never show a distance in metres for it
            "calibrated": bool(getattr(t, "calibrated", False)),
        }
        if t is not None and _f(t.age_s, 99.0) < 3.0
        else {"active": False}
    )


def hud_view(
    m: Any, snap: Any, *, cue_seq: int, elapsed: int, flashing: bool, drawn: set[int], frame: str
) -> dict[str, Any]:
    """The pane's header and the dashboard's trial card. ``cue_seq`` counts the trial cues seen, ``elapsed`` is the
    trial's length (kept after it), ``flashing``: a hotkey mark is being confirmed; ``drawn`` / ``frame``: what the
    pane draws of the finds (finds.drawn_finds, the discovered view's frame)."""
    top = m.strategy.ranking[0] if m.strategy and m.strategy.ranking else None
    last = m.cues[-1] if m.cues else None
    return {
        "gensRemaining": _i(m.gens_remaining, -1) if m.gens_remaining is not None else -1,
        # False: counted down from 5 by trial sounds; the HUD counter has not confirmed it yet
        "gensConfirmed": bool(m.gens_counter_seen),
        "gatesPowered": bool(m.gates_powered),
        "survivorsLost": _i(m.survivors_lost),
        "outcome": m.outcome,
        "playerStatus": m.player_status.value if m.player_status != PlayerStatus.UNKNOWN else "",
        "lastCue": last.cue if last is not None else "",
        "cueSeq": cue_seq,
        "gensDone": sum(1 for g in m.gens if g.state == "completed"),
        "elapsed": elapsed,
        "next": top.gen_id if top else "",
        "nextReason": top.reasons[0] if top else "",
        "interaction": m.active_interaction.value if m.active_interaction else "",
        "calibrated": bool(snap.calibrated),
        "ambiguous": list(snap.ambiguous_maps),
        "trialManual": bool(m.manual_trial),
        "inTrial": m.match_state == MatchState.IN_MATCH,
        # the last F9 / F10 / F8 press, confirmed on the pane for MARK_FLASH_S ("" = nothing to show)
        "markSeq": _i(m.mark_seq),
        "markFlash": m.mark_kind if flashing else "",
        "markWhere": mark_where(m.discovered, m.mark_find, drawn, frame) if flashing else "",
    }


def route_points_view(path: list[Any]) -> list[dict[str, float]]:
    """Post-match: the whole route of the trial (``MatchModel.full_path``: t, x, y), downsampled to ROUTE_POINTS."""
    step = max(1, math.ceil(len(path) / ROUTE_POINTS))
    pts = path[::step]
    if path and pts[-1] != path[-1]:
        pts.append(path[-1])
    return [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for _t, x, y in pts] if len(pts) > 1 else []


def trail_view(p: Any, localizer: Any) -> list[dict[str, float]]:
    """Recent route = the dead-reckoned breadcrumb mapped through the CURRENT hypothesis.
    Smooth by construction (no estimator jitter) and it snaps as a whole if the lock changes.
    Round 4: only where the pane may draw a dot (``display`` "dot", or "" from an ungoverned pose), and
    through ``Localizer.route_points`` - the route at the turn scale the estimate uses."""
    if p is None or p.relative or p.psi_deg is None or p.rel_xy is None or p.status not in MAPPED_STATUSES:
        return []
    if getattr(p, "display", "") in ("none", "area"):
        return []  # an area is not a place: no crisp line through one of its guesses
    route = getattr(localizer, "route_points", None)
    if callable(route):
        pts = route()
        if len(pts) >= 2:
            return [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for x, y in pts]
    path = list(localizer.rel_path[-400:])  # ~40 s of movement at 10 Hz
    if len(path) < 2:
        return []
    psi = math.radians(_f(p.psi_deg))
    c, s = math.cos(psi), math.sin(psi)
    rx, ry = _f(p.rel_xy[0]), _f(p.rel_xy[1])
    px, py = _f(p.x, float("nan")), _f(p.y, float("nan"))
    if not (math.isfinite(px) and math.isfinite(py)):
        return []
    step = max(1, len(path) // 160)
    out = [
        {"x": _f(c * (x - rx) - s * (y - ry) + px, 0.0, 2), "y": _f(s * (x - rx) + c * (y - ry) + py, 0.0, 2)}
        for _t, x, y in path[::step]
    ]
    out.append({"x": round(px, 2), "y": round(py, 2)})
    return out


def player_view(p: Any, map_w: Any) -> dict[str, Any]:
    """The player for MapCanvas. ``map_w``: the shown map's width (falsy: no map geometry - breadcrumb view)."""
    if p is None:
        return {
            "status": "no_map",
            "x": 0.0,
            "y": 0.0,
            "heading": -1.0,
            "sigma": -1.0,
            "conf": 0.0,
            "relative": True,
            "display": "none",
            "switchSeq": 0,
            "reason": "",
        }
    x, y = _f(p.x, float("nan")), _f(p.y, float("nan"))
    display = str(getattr(p, "display", "") or "")
    relative = bool(p.relative) or not (math.isfinite(x) and math.isfinite(y))  # no usable fix: breadcrumb
    # Round 4: "area" / "none" = the pane may not draw a dot. MapCanvas reads ``display`` itself: soft
    # regions (``bridge.regions``) for "area", nothing of the player for "none", plus ``reason``.
    heading = _f(p.heading_deg, -1.0)
    if display in ("area", "none") and map_w:
        # nothing of the player's position is drawn on a map under "area" / "none" (soft regions come from
        # bridge.regions, "around you" from bridge.aroundAt): the dict changes only with what IS shown, and
        # the pane repaints only when its content changes (perf review: a `player` emit on every pose)
        return {
            "display": display,
            "switchSeq": _i(getattr(p, "switch_seq", 0)),
            "reason": str(getattr(p, "reason", "") or ""),
            "status": p.status.value,
            "x": 0.0,
            "y": 0.0,
            "heading": -1.0,
            "sigma": -1.0,
            "conf": 0.0,
            "relative": relative,
        }
    return {
        "display": display,
        "switchSeq": _i(getattr(p, "switch_seq", 0)),
        "reason": str(getattr(p, "reason", "") or ""),
        "status": p.status.value,
        "x": round(x, 2) if math.isfinite(x) else 0.0,
        "y": round(y, 2) if math.isfinite(y) else 0.0,
        "heading": round(heading % 360.0, 1) if heading >= 0 and _f(p.heading_sigma_deg, 180.0) < 60 else -1.0,
        "sigma": _f(p.sigma_m, -1.0, 2),
        "conf": _f(p.confidence, 0.0, 2),
        "relative": relative,
    }
