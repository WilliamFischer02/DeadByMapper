"""Measurements that use the map OUTLINE itself (maps with bounds but no gate candidates).

Exit gates are cut into the map's outer wall, so:
  * an exit-gate interaction (opening a gate) puts the player ~1-3 m inside the outline;
  * a sighted gate (``ObjectSighted(kind="exit_gate", bearing_deg, range_m)``) lies ON the outline.
Both are mixtures with a uniform component: a misdetected gate or a mis-drawn outline must never veto
the truth. Fields are distances on the occupancy grid of the bounds polygon alone (structures are not
walls of the map).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ..world.map_model import MapData
from .global_match import StartPoseGrid
from .occupancy import Occupancy

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

GATE_STAND_IN_M = 1.8  # player root while opening a gate: ~1-2 m inside the wall line (assumption, unverified)
GATE_STAND_SIGMA_M = 1.5
GATE_HIT = 0.85  # P(the reading is right) - the rest is uniform
GATE_UNIFORM_SPAN_M = 30.0
SIGHT_SIGMA_M = 2.0  # + SIGHT_RANGE_FRAC x range: projected range from the picture is rough
SIGHT_RANGE_FRAC = 0.15
SIGHT_HIT = 0.8
# "Outer wall first" (the owner's habit, opt-in). ASSUMPTIONS, unverified on real data: the survivor's
# root stops ~0.5 m from a wall (capsule radius + the wall's own thickness in the outline), the wall the
# player was stopped by is the outer one with P = 0.7 (else a tree, a rock, a teammate: uniform).
WALL_STAND_IN_M = 0.5
WALL_STAND_SIGMA_M = 1.2  # + outline drawing error
WALL_AHEAD_M = 2.5  # a point this far along the push direction lies at / beyond the wall ...
WALL_FACING_SIGMA_M = 1.0  # ... softly (metres inside the outline at that point)
WALL_HIT = 0.7


class OutlineFields:
    """Distance fields of the bounds polygon on the localizer's occupancy grid (same resolution)."""

    def __init__(self, m: MapData, occ: Occupancy) -> None:
        import cv2

        bounds = Occupancy.from_map(m.model_copy(update={"structures": []}), res_m=occ.res)
        inside = bounds.walkable if bounds is not None else occ.walkable
        if inside.shape != occ.walkable.shape:
            fixed = np.zeros(occ.walkable.shape, dtype=bool)
            r, c = min(inside.shape[0], fixed.shape[0]), min(inside.shape[1], fixed.shape[1])
            fixed[:r, :c] = inside[:r, :c]
            inside = fixed
        pad = np.pad(inside, 1, constant_values=False).astype(np.uint8)
        d_in = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1] * occ.res
        d_out = cv2.distanceTransform(1 - pad, cv2.DIST_L2, 5)[1:-1, 1:-1] * occ.res
        self.res = occ.res
        self.rows, self.cols = inside.shape
        self.edge_in: F32 = np.where(inside, d_in, 0.0).astype(np.float32)  # metres inside the outline
        self.edge_abs: F32 = np.where(inside, d_in, d_out).astype(np.float32)  # metres to the outline
        self._padded: dict[tuple[int, str], F32] = {}

    def _grid_field(self, grid: StartPoseGrid, name: str) -> F32:
        key = (id(grid._out_flat), name)  # one padded copy per grid geometry
        f = self._padded.get(key)
        if f is None:
            src = self.edge_in if name == "in" else self.edge_abs
            f = self._padded[key] = grid.padded(src, fill=0.0 if name == "in" else 25.0)
        return f

    def _at(self, field: F32, x: F64, y: F64) -> F32:
        ix = np.clip((x / self.res).astype(np.int64), 0, self.cols - 1)
        iy = np.clip((y / self.res).astype(np.int64), 0, self.rows - 1)
        return field[iy, ix]

    # ------------------------------------------------------------------ exit gate opened here
    @staticmethod
    def _stand_ll(d: NDArray[np.floating]) -> NDArray[np.floating]:
        g = np.exp(-0.5 * ((d - GATE_STAND_IN_M) / GATE_STAND_SIGMA_M) ** 2) / (
            math.sqrt(2.0 * math.pi) * GATE_STAND_SIGMA_M
        )
        return np.log(GATE_HIT * g + (1.0 - GATE_HIT) / GATE_UNIFORM_SPAN_M)

    def gate_here_grid(self, grid: StartPoseGrid, rel: tuple[float, float], _heading: float) -> F32:
        return self._stand_ll(grid.field_at(rel, self._grid_field(grid, "in"))).astype(np.float32)

    def gate_here_particles(self, x: F64, y: F64) -> F64:
        return self._stand_ll(self._at(self.edge_in, x, y).astype(np.float64))

    # ------------------------------------------------------------------ blocked at the outer wall (habit)
    @staticmethod
    def _wall_ll(d_here: NDArray[np.floating], d_ahead: NDArray[np.floating]) -> NDArray[np.floating]:
        """Root WALL_STAND_IN_M inside the outline AND the point WALL_AHEAD_M along the push direction
        at / beyond it (facing the wall) - with probability WALL_HIT; else anything (a tree, a rock)."""
        g = np.exp(-0.5 * ((d_here - WALL_STAND_IN_M) / WALL_STAND_SIGMA_M) ** 2) / (
            math.sqrt(2.0 * math.pi) * WALL_STAND_SIGMA_M
        )
        facing = np.exp(-0.5 * (d_ahead / WALL_FACING_SIGMA_M) ** 2)  # 1 when the point ahead is outside
        return np.log(WALL_HIT * g * facing + (1.0 - WALL_HIT) / GATE_UNIFORM_SPAN_M)

    def wall_here_grid(
        self, grid: StartPoseGrid, rel: tuple[float, float], heading_offset: float, push_deg: float
    ) -> F32:
        """``push_deg``: the key intent relative to the camera (W = 0); per psi the push heading is
        psi + heading_offset + push_deg."""
        f_in = self._grid_field(grid, "in")
        here = grid.field_at(rel, f_in)
        h = np.radians(grid.psi + heading_offset + push_deg)
        ahead = grid.field_at(rel, f_in, extra=(WALL_AHEAD_M * np.sin(h), -WALL_AHEAD_M * np.cos(h)))
        return self._wall_ll(here, ahead).astype(np.float32)

    def wall_here_particles(self, x: F64, y: F64, push_heading_deg: F64) -> F64:
        h = np.radians(push_heading_deg)
        here = self._at(self.edge_in, x, y).astype(np.float64)
        ahead = self._at(self.edge_in, x + WALL_AHEAD_M * np.sin(h), y - WALL_AHEAD_M * np.cos(h)).astype(np.float64)
        return self._wall_ll(here, ahead)

    # ------------------------------------------------------------------ exit gate seen at a bearing / range
    @staticmethod
    def _sight_ll(d: NDArray[np.floating], range_m: float) -> NDArray[np.floating]:
        s = SIGHT_SIGMA_M + SIGHT_RANGE_FRAC * range_m
        g = np.exp(-0.5 * (d / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
        return np.log(SIGHT_HIT * 2.0 * g + (1.0 - SIGHT_HIT) / GATE_UNIFORM_SPAN_M)

    def gate_sighted_grid(
        self, grid: StartPoseGrid, rel: tuple[float, float], heading_offset: float, bearing_deg: float, range_m: float
    ) -> F32:
        h = np.radians(grid.psi + heading_offset + bearing_deg)
        extra = (range_m * np.sin(h), -range_m * np.cos(h))
        d = grid.field_at(rel, self._grid_field(grid, "abs"), extra=extra)
        return self._sight_ll(d, range_m).astype(np.float32)

    def gate_sighted_particles(self, x: F64, y: F64, heading_deg: F64, bearing_deg: float, range_m: float) -> F64:
        h = np.radians(heading_deg + bearing_deg)
        gx = x + range_m * np.sin(h)
        gy = y - range_m * np.cos(h)
        return self._sight_ll(self._at(self.edge_abs, gx, gy).astype(np.float64), range_m)
