"""The owner's placed trials, read through the app's own code (layout_learning / route_solve), on the COPY of the knowledge
folder. Gives, per placed trial, the solved route on the map: time, map x / y, the map heading of the camera (counted heading
+ the solver's turn), the player's own points (anchors with source "player"), and the map's outline."""

from __future__ import annotations

from dataclasses import dataclass

import common
import numpy as np

from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization.layout_learning import map_trials
from deadbymapper.localization.route_edit import RouteEdit
from deadbymapper.localization.route_solve import route_input_from, solve_route
from deadbymapper.world.map_registry import MapRegistry


@dataclass
class Placed:
    key: str
    map_id: str
    t: np.ndarray  # s since the trial start
    x: np.ndarray  # map metres
    y: np.ndarray
    heading: np.ndarray | None  # deg, clockwise from map up (camera's counted heading + solver turn)
    rx: np.ndarray  # route frame (dead reckoning)
    ry: np.ndarray
    ryaw: np.ndarray | None
    anchors: list  # the player's own points: (t, kind, x, y, wall)
    outline: np.ndarray
    rigid: tuple[float, float, float]  # the player's rigid placement (x0, y0, psi)


_REG: MapRegistry | None = None


def registry() -> MapRegistry:
    global _REG
    if _REG is None:
        _REG = MapRegistry.load()
    return _REG


def placed_trials(map_ids: set[str] | None = None) -> dict[str, Placed]:
    store = KnowledgeStore(common.KNOW)
    reg = registry()
    out: dict[str, Placed] = {}
    ids = map_ids or {m.id for m in reg.all()}
    for mid in sorted(ids or []):
        try:
            m = reg.get(mid)
        except Exception:
            continue
        poly = np.asarray(getattr(m, "bounds_polygon_m", None) or [], float)
        for td in map_trials(store, mid):
            if td.manual is None:
                continue
            r = td.route(td.aligned_dpc)
            anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale))
            edit = RouteEdit(*td.manual[:3], td.manual_scale, anchors, td.joins, td.splits)
            inp = route_input_from(td, td.aligned_dpc, r)
            sol = solve_route(inp, edit, poly if len(poly) else None)
            yaw = None if inp.yaw is None else np.asarray(inp.yaw, float)
            out[td.key] = Placed(
                td.key, mid, np.asarray(inp.t, float), np.asarray(sol.x), np.asarray(sol.y),
                None if yaw is None else yaw + np.asarray(sol.turn), np.asarray(inp.x), np.asarray(inp.y), yaw,
                [(a.t, a.kind, a.x, a.y, a.wall) for a in anchors if getattr(a, "source", "") == "player"],
                poly, tuple(td.manual[:3]),
            )  # fmt: skip
    return out
