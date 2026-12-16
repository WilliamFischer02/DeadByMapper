"""The pane's 3-D map (docs/UI_DESIGN.md "3-D map"): which spots and finds it draws as models, and when a pose
may carry it (ui/map3d/live.py builds the layers; this side only chooses what goes in)."""

from __future__ import annotations

import time
from typing import Any

from ...core.events import PoseStatus
from .common import _f


def _squash3d() -> float:
    from ..map3d.live import SQUASH

    return round(SQUASH, 6)


def _symbol_m() -> float:
    from ..map3d.live import SYMBOL_M

    return float(SYMBOL_M)


EMPTY_MAP3D: dict[str, Any] = {
    "on": False,
    "id": "",
    "base": [],
    "objects": [],
    "walls": [],
    "inset": [],
    "wallsAt": "",
    "zReserve": 0.0,
    "squash": 1.0,
    "zk": 0.0,
    "genTop": 0.0,
    "symbolM": 0.0,
    "models": [],
    "floors": [],
}
GEN_PERCEIVED = ("spawned", "completed", "regressing")
GATE_PERCEIVED = ("found", "opened")


def map3d_dot(pose: Any) -> bool:
    """The 2-D pane draws a LOCKED dot for this pose, so the 3-D map may build on it (a roof cut, walls at map
    position): the display is a dot (or ungoverned) and the pose is LOCKED. An estimate (a dot labelled as one), an
    area, nothing: no - walls placed through a guess would look like a fact."""
    if pose is None or pose.relative:
        return False
    disp = getattr(pose, "display", "") or ""
    return disp in ("dot", "") and pose.status == PoseStatus.LOCKED


def map3d_spots(gens: list[dict[str, Any]], gates: list[dict[str, Any]]) -> list[Any]:
    """bridge.gens / bridge.gates -> 3-D spots: perceived this trial (worked on / seen) or learned from the player's
    trials (``learned_*`` ids, confidence from their spread); an authored candidate stays a 2-D hollow diamond."""
    from ..map3d.live import Spot, spot_conf

    out = []
    for g in gens:
        st = str(g.get("state", ""))
        if st == "not_spawned":
            continue
        src = "perceived" if st in GEN_PERCEIVED else "learned" if str(g.get("id", "")).startswith("learned_") else ""
        if src:
            out.append(
                Spot(str(g["id"]), "generator", _f(g["x"]), _f(g["y"]), src, spot_conf(_f(g.get("sigma"), 4.0)), st)
            )
    for e in gates:
        st = str(e.get("state", ""))
        src = "perceived" if st in GATE_PERCEIVED else "learned" if str(e.get("id", "")).startswith("learned_") else ""
        if src:
            out.append(
                Spot(str(e["id"]), "exit_gate", _f(e["x"]), _f(e["y"]), src, 1.0, st, facing=_f(e.get("facing"), -1.0))
            )
    return out


def map3d_finds(items: list[dict[str, Any]]) -> list[Any]:
    """bridge.discovered items (already only the ones with a pin) -> 3-D finds."""
    from ..map3d.live import Find

    return [
        Find(
            str(it.get("id", i)),
            str(it.get("kind", "")),
            round(_f(it.get("x")), 1),
            round(_f(it.get("y")), 1),
            bool(it.get("approx")),
            _f(it.get("facing"), -1.0),
        )
        for i, it in enumerate(items)
        if it.get("x") is not None and it.get("y") is not None
    ]


def _inside(p: tuple[float, float], poly: Any) -> bool:
    from ..map3d.scene import point_in_polygon

    return point_in_polygon(p, poly)


def page_map3d(mp: Any, th: dict[str, object], level: int, yaw: float, t0: float) -> dict[str, Any]:
    """The Maps page's 3-D map of ``mp`` (which has floors): its reference layout and the spots learned from the
    player's trials, turned by ``yaw``. ``t0``: ``time.perf_counter()`` when the build began (for ``ms``)."""
    from ..map3d import live

    lvl = int(level) if int(level) >= 0 and mp.is_multi_floor else None
    spots = [
        live.Spot(
            g.id,
            "generator",
            _f(g.pos_m[0]),
            _f(g.pos_m[1]),
            "learned",
            live.spot_conf(_f(g.sigma_m, 4.0)),
            floor=g.floor,
        )
        for g in mp.generators
        if str(g.id).startswith("learned_")
    ] + [
        live.Spot(
            e.id,
            "exit_gate",
            _f(e.pos_m[0]),
            _f(e.pos_m[1]),
            "learned",
            live.spot_conf(_f(e.sigma_m, 4.0)),
            facing=_f(getattr(e, "facing_deg", None), -1.0),
            floor=getattr(e, "floor", "ground"),
        )
        for e in mp.exit_gates
        if str(e.id).startswith("learned_")
    ]
    turn = live.Turn.of(mp, float(yaw))
    base = live.base_layer(mp, th, level=lvl, reference=True, turn=turn)
    objects = live.object_layer(mp, th, spots, [], turn=turn)
    return {
        "on": True,
        "id": mp.id,
        "base": base,
        "objects": objects,
        "models": [sp.id for sp in spots if sp.kind == "generator"],
        "walls": [],
        "inset": [],
        "wallsAt": "",
        "zReserve": live.z_reserve(mp),
        **live.view_params(),
        "yaw": round(float(yaw) % 360.0, 2),
        "w": turn.w if turn is not None else float(mp.width_m or 96.0),
        "h": turn.h if turn is not None else float(mp.height_m or 96.0),
        "floors": live.floors_of(mp),
        "level": -1 if lvl is None else lvl,
        "learned": len(spots),
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
