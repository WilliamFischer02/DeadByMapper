"""Offline 3-D scan of a map from a trial whose route the player placed by hand (lane m17/recon).

Pure: camera poses (map frame) + a depth picture or triangulated points per frame -> a map-frame grid of
``CELL_M`` cells with what was seen there: floor, structure (anything standing 0.5 - 8 m above the floor), the
tallest structure (a height band), how many INDEPENDENT views saw the cell (views more than ``VIEW_S`` apart) and a
confidence. Nothing here feeds the live localizer, the match model or the strategy: it is research output and, if it
beats its controls, an input for the 3-D map's "seen" layer (``ui/map3d/live.ObservedMap``) - never the map data.

Frames: metres, map frame (+x right, +y DOWN), headings in degrees, 0 = map up, clockwise (``core/geometry.py``).
Camera: x right, y down, z forward (the picture's own axes); it looks ``pitch_deg`` down, rides ``boom_m`` behind the
character on the camera heading at ``height_m`` above the floor (measured: docs/research/2026-12-16/depth.md 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

CELL_M = 0.5
VIEW_S = 10.0  # two looks at a cell count as independent views when they are at least this far apart in time
FLOOR_MAX_M = 0.35  # a point below this height is floor
STRUCT_MIN_M = 0.5  # ... above this, something standing (a pallet is ~1 m, a generator ~1 m, a wall 2.5 m +)
STRUCT_MAX_M = 8.0  # ... above this: sky, canopy, a misread - ignored
MIN_RANGE_M = 1.0  # nearer than this: the own character (masked anyway)
MAX_RANGE_M = 12.0  # the trustworthy range of picture depth is ~6 m (depth.md 3); farther points count less
FREE_STOP_M = 0.75  # free space is carved along a ray up to this far before what it hit
BANDS_M = (1.2, 2.5)  # height bands: low (vaultable: pallets, windows, rocks) / mid / tall


@dataclass(frozen=True, slots=True)
class Camera:
    hfov_deg: float = 87.0  # the laptop's FOV (the desktop: 95)
    height_m: float = 1.64  # MEASURED on the laptop (desktop 1.73)
    pitch_deg: float = 14.0  # MEASURED (FOE row): 14.4 laptop, 12.8 desktop
    boom_m: float = 1.8  # GUESS-ish (model-scaled), depth.md 2

    def fx(self, width: int) -> float:
        return width / 2.0 / math.tan(math.radians(self.hfov_deg) / 2.0)


def camera_xy(x: float, y: float, heading_deg: float, cam: Camera) -> tuple[float, float]:
    """The camera's map position: ``boom_m`` behind the character on the camera heading."""
    h = math.radians(heading_deg)
    return x - cam.boom_m * math.sin(h), y + cam.boom_m * math.cos(h)


def camera_to_map(pc: F64, cam_xy: tuple[float, float], heading_deg: float, cam: Camera) -> F64:
    """(N, 3) camera-frame points (x right, y down, z forward) -> (N, 3) map points (X, Y, height above floor)."""
    p = math.radians(cam.pitch_deg)
    xc, yc, zc = pc[:, 0], pc[:, 1], pc[:, 2]
    fwd = zc * math.cos(p) - yc * math.sin(p)
    up = -yc * math.cos(p) - zc * math.sin(p)
    h = math.radians(heading_deg)
    ch, sh = math.cos(h), math.sin(h)
    X = cam_xy[0] + xc * ch + fwd * sh
    Y = cam_xy[1] + xc * sh - fwd * ch
    return np.stack([X, Y, cam.height_m + up], 1)


def map_to_camera(pm: F64, cam_xy: tuple[float, float], heading_deg: float, cam: Camera) -> F64:
    """Inverse of ``camera_to_map``."""
    h = math.radians(heading_deg)
    ch, sh = math.cos(h), math.sin(h)
    dx, dy = pm[:, 0] - cam_xy[0], pm[:, 1] - cam_xy[1]
    xc = dx * ch + dy * sh
    fwd = dx * sh - dy * ch
    up = pm[:, 2] - cam.height_m
    p = math.radians(cam.pitch_deg)
    zc = fwd * math.cos(p) - up * math.sin(p)
    yc = -fwd * math.sin(p) - up * math.cos(p)
    return np.stack([xc, yc, zc], 1)


def backproject(z: F64, u: F64, v: F64, width: int, height: int, cam: Camera) -> F64:
    """Pixels (u, v) of a ``width`` x ``height`` picture with depth ``z`` along the optical axis -> camera points."""
    f = cam.fx(width)
    return np.stack([(u - width / 2.0) / f * z, (v - height / 2.0) / f * z, z], 1)


def ray_dirs(u: F64, v: F64, width: int, height: int, cam: Camera) -> F64:
    """Camera-frame directions (z = 1) through the pixels."""
    f = cam.fx(width)
    return np.stack([(u - width / 2.0) / f, (v - height / 2.0) / f, np.ones_like(u)], 1)


def triangulate(d1: F64, c1: F64, d2: F64, c2: F64) -> tuple[F64, F64, F64]:
    """Midpoint triangulation of ray pairs in the MAP frame: rays c1 + s d1 and c2 + t d2 ((N, 3) each, c as (3,) or
    (N, 3)). Returns (points (N, 3), s, gap (N,) = the rays' closest distance, m)."""
    w0 = np.broadcast_to(np.asarray(c1, np.float64) - np.asarray(c2, np.float64), d1.shape)
    a = np.einsum("ij,ij->i", d1, d1)
    b = np.einsum("ij,ij->i", d1, d2)
    c = np.einsum("ij,ij->i", d2, d2)
    d = np.einsum("ij,ij->i", d1, w0)
    e = np.einsum("ij,ij->i", d2, w0)
    den = a * c - b * b
    den = np.where(np.abs(den) < 1e-12, np.nan, den)
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    p1 = c1 + s[:, None] * d1
    p2 = c2 + t[:, None] * d2
    return (p1 + p2) / 2.0, s, np.linalg.norm(p1 - p2, axis=1)


def dirs_to_map(dc: F64, heading_deg: float, cam: Camera) -> F64:
    """Camera-frame directions -> map-frame directions (X, Y, up), not normalised."""
    zero = (0.0, 0.0)
    m = camera_to_map(dc, zero, heading_deg, Camera(cam.hfov_deg, 0.0, cam.pitch_deg, cam.boom_m))
    return m


def robust_scale(model_z: F64, true_z: F64, *, min_n: int = 8) -> tuple[float, float, int] | None:
    """Per-frame scale s with true ~ s x model from point pairs: median of the ratios after a 3-MAD cut.
    Returns (s, robust relative spread, n used) or None when too few agree."""
    ok = np.isfinite(model_z) & np.isfinite(true_z) & (model_z > 0) & (true_z > 0)
    r = np.log(true_z[ok] / model_z[ok])
    if len(r) < min_n:
        return None
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med))) * 1.4826 + 1e-6
    keep = np.abs(r - med) <= 3.0 * mad
    if keep.sum() < min_n:
        return None
    med = float(np.median(r[keep]))
    return math.exp(med), float(np.median(np.abs(r[keep] - med)) * 1.4826), int(keep.sum())


@dataclass
class ScanGrid:
    """Evidence per ``cell_m`` cell, row = y, column = x, cell (0, 0)'s corner at (x0, y0)."""

    x0: float
    y0: float
    nx: int
    ny: int
    cell_m: float = CELL_M
    floor: F64 = field(init=False)
    struct: F64 = field(init=False)
    free: F64 = field(init=False)
    hmax: F64 = field(init=False)
    views: NDArray[np.int32] = field(init=False)
    _last_view: NDArray[np.int64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape = (self.ny, self.nx)
        self.floor = np.zeros(shape)
        self.struct = np.zeros(shape)
        self.free = np.zeros(shape)
        self.hmax = np.zeros(shape)
        self.views = np.zeros(shape, np.int32)
        self._last_view = np.full(shape, -(10**9), np.int64)

    @classmethod
    def around(cls, xs: F64, ys: F64, pad_m: float = 20.0, cell_m: float = CELL_M) -> ScanGrid:
        x0, y0 = float(np.min(xs)) - pad_m, float(np.min(ys)) - pad_m
        nx = int(math.ceil((float(np.max(xs)) + pad_m - x0) / cell_m))
        ny = int(math.ceil((float(np.max(ys)) + pad_m - y0) / cell_m))
        return cls(x0, y0, nx, ny, cell_m)

    def index(self, x: F64, y: F64) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
        i = np.floor((np.asarray(x) - self.x0) / self.cell_m).astype(np.int64)
        j = np.floor((np.asarray(y) - self.y0) / self.cell_m).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return i, j, ok

    def add_frame(self, pts: F64, cam_xy: tuple[float, float], t_s: float, *, weight: float = 1.0) -> int:
        """One frame's map points (X, Y, height). Returns how many points counted."""
        if len(pts) == 0:
            return 0
        rng = np.hypot(pts[:, 0] - cam_xy[0], pts[:, 1] - cam_xy[1])
        h = pts[:, 2]
        use = (rng >= MIN_RANGE_M) & (rng <= MAX_RANGE_M) & np.isfinite(h)
        pts, rng, h = pts[use], rng[use], h[use]
        if len(pts) == 0:
            return 0
        w = weight / (1.0 + (rng / 6.0) ** 2)  # far points count less (depth error grows with range)
        is_floor = np.abs(h) <= FLOOR_MAX_M
        is_struct = (h >= STRUCT_MIN_M) & (h <= STRUCT_MAX_M)
        i, j, ok = self.index(pts[:, 0], pts[:, 1])
        np.add.at(self.floor, (j[ok & is_floor], i[ok & is_floor]), w[ok & is_floor])
        s = ok & is_struct
        np.add.at(self.struct, (j[s], i[s]), w[s])
        np.maximum.at(self.hmax, (j[s], i[s]), h[s])
        # free space along each ray (floor or structure hit), up to FREE_STOP_M before the hit
        hit = is_floor | is_struct
        self._carve(pts[hit], rng[hit], cam_xy, w[hit])
        # views: a cell seen by this frame counts once per VIEW_S
        vid = int(math.floor(t_s / VIEW_S))
        seen = ok & hit
        if seen.any():
            jj, ii = j[seen], i[seen]
            fresh = self._last_view[jj, ii] < vid
            uj, ui = jj[fresh], ii[fresh]
            if len(uj):
                flat = np.unique(uj * self.nx + ui)
                fj, fi = flat // self.nx, flat % self.nx
                self.views[fj, fi] += 1
                self._last_view[fj, fi] = vid
        return int(use.sum())

    def _carve(self, pts: F64, rng: F64, cam_xy: tuple[float, float], w: F64) -> None:
        if len(pts) == 0:
            return
        step = self.cell_m
        n = int(math.ceil(MAX_RANGE_M / step))
        s = np.arange(1, n + 1) * step  # (K,)
        frac_end = np.maximum(rng - FREE_STOP_M, 0.0)  # (N,)
        dx = (pts[:, 0] - cam_xy[0]) / np.maximum(rng, 1e-6)
        dy = (pts[:, 1] - cam_xy[1]) / np.maximum(rng, 1e-6)
        valid = s[None, :] <= frac_end[:, None]
        xs = cam_xy[0] + dx[:, None] * s[None, :]
        ys = cam_xy[1] + dy[:, None] * s[None, :]
        ww = np.broadcast_to(w[:, None], valid.shape)
        i, j, ok = self.index(xs[valid], ys[valid])
        np.add.at(self.free, (j[ok], i[ok]), ww[valid][ok] * 0.5)

    # ------------------------------------------------------------------------------------------- results
    def state(self, *, min_struct: float = 1.0, ratio: float = 0.5) -> NDArray[np.int8]:
        """Per cell: 0 = not seen, 1 = floor / free, 2 = structure."""
        tot = self.floor + self.struct + self.free
        out = np.zeros(self.struct.shape, np.int8)
        out[tot > 0.3] = 1
        out[(self.struct >= min_struct) & (self.struct >= ratio * tot)] = 2
        return out

    def band(self) -> NDArray[np.int8]:
        """0 = no structure, 1 = low (< 1.2 m), 2 = mid (< 2.5 m), 3 = tall."""
        b = np.zeros(self.hmax.shape, np.int8)
        has = self.hmax > 0
        b[has] = 1 + np.searchsorted(np.asarray(BANDS_M), self.hmax[has], side="right").astype(np.int8)
        return b

    def confidence(self) -> F64:
        """0..1: grows with independent views and with how one-sided the evidence is."""
        tot = self.floor + self.struct + self.free
        side = np.abs(self.struct - (self.floor + self.free)) / np.maximum(tot, 1e-9)
        return side * (1.0 - np.exp(-self.views / 2.0))

    def logodds(self) -> F64:
        """Structure log-odds per cell (for ``ui/map3d/live.cells_from_grid``)."""
        return np.log((self.struct + 0.5) / (self.floor + self.free + 0.5))

    def summary(self) -> dict[str, Any]:
        st = self.state()
        return {
            "cell_m": self.cell_m, "x0": round(self.x0, 2), "y0": round(self.y0, 2), "nx": self.nx, "ny": self.ny,
            "cells_seen": int((st > 0).sum()), "cells_floor": int((st == 1).sum()),
            "cells_structure": int((st == 2).sum()),
            "cells_2plus_views": int((self.views >= 2).sum()),
            "median_views_seen": float(np.median(self.views[st > 0])) if (st > 0).any() else 0.0,
        }  # fmt: skip


# ----------------------------------------------------------------------------------------------- scoring
def lookup(st: NDArray[np.int8], grid: ScanGrid, x: F64, y: F64) -> NDArray[np.int8]:
    """The state at map points (0 outside the grid)."""
    i, j, ok = grid.index(x, y)
    out = np.zeros(len(np.atleast_1d(x)), np.int8)
    out[ok] = st[j[ok], i[ok]]
    return out


def near_state(
    st: NDArray[np.int8], grid: ScanGrid, x: F64, y: F64, radius_m: float, value: int = 2
) -> NDArray[np.bool_]:
    """Does any cell within ``radius_m`` of each point have ``value``?"""
    r = int(math.ceil(radius_m / grid.cell_m))
    i, j, ok = grid.index(x, y)
    out = np.zeros(len(np.atleast_1d(x)), bool)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if (di * di + dj * dj) * grid.cell_m**2 > radius_m**2 + 1e-9:
                continue
            ii, jj = i + di, j + dj
            k = ok & (ii >= 0) & (ii < grid.nx) & (jj >= 0) & (jj < grid.ny)
            out[k] |= st[jj[k], ii[k]] == value
    return out


def inside_polygon(poly: F64, x: F64, y: F64) -> NDArray[np.bool_]:
    """Even-odd point-in-polygon for many points."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    out = np.zeros(x.shape, bool)
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        out ^= cross & (x < xi)
    return out


def transformed(st: NDArray[np.int8], how: str) -> NDArray[np.int8]:
    """A control that knows nothing about where things are: the finished grid mirrored or turned (about its centre;
    the grid must be square for "rot90" - pad it with ``square``)."""
    if how == "mirror_x":
        return st[:, ::-1].copy()
    if how == "mirror_y":
        return st[::-1, :].copy()
    if how == "rot90":
        return np.rot90(st).copy()
    if how == "rot180":
        return np.rot90(st, 2).copy()
    return st


def square(grid: ScanGrid) -> ScanGrid:
    """The same evidence in a square grid with the same centre (for the rot90 control)."""
    n = max(grid.nx, grid.ny)
    cx, cy = grid.x0 + grid.nx * grid.cell_m / 2.0, grid.y0 + grid.ny * grid.cell_m / 2.0
    g = ScanGrid(cx - n * grid.cell_m / 2.0, cy - n * grid.cell_m / 2.0, n, n, grid.cell_m)
    oi, oj = (n - grid.nx) // 2, (n - grid.ny) // 2
    for name in ("floor", "struct", "free", "hmax"):
        getattr(g, name)[oj : oj + grid.ny, oi : oi + grid.nx] = getattr(grid, name)
    g.views[oj : oj + grid.ny, oi : oi + grid.nx] = grid.views
    g.x0 = grid.x0 - oi * grid.cell_m
    g.y0 = grid.y0 - oj * grid.cell_m
    return g


def coarse(grid: ScanGrid, k: int) -> ScanGrid:
    """The same evidence in cells ``k`` times larger (sums; height = max; views = max): for comparisons that the
    pose error (metres) would otherwise decide cell by cell."""
    ny, nx = grid.ny // k, grid.nx // k
    g = ScanGrid(grid.x0, grid.y0, nx, ny, grid.cell_m * k)

    def pool(a: F64, how: str) -> F64:
        b = a[: ny * k, : nx * k].reshape(ny, k, nx, k)
        return b.sum(axis=(1, 3)) if how == "sum" else b.max(axis=(1, 3))

    g.floor, g.struct, g.free = pool(grid.floor, "sum"), pool(grid.struct, "sum"), pool(grid.free, "sum")
    g.hmax = pool(grid.hmax, "max")
    g.views = pool(grid.views, "max").astype(np.int32)
    return g


def pass_agreement(a: NDArray[np.int8], b: NDArray[np.int8]) -> dict[str, float]:
    """Two scans of the same place from separate passes: how often a cell both saw agrees, against what two
    independent scans with the same rates would agree by chance (Cohen's kappa)."""
    both = (a > 0) & (b > 0)
    n = int(both.sum())
    if n == 0:
        return {"cells": 0, "agree": float("nan"), "chance": float("nan"), "kappa": float("nan")}
    sa, sb = a[both] == 2, b[both] == 2
    agree = float(np.mean(sa == sb))
    pa, pb = float(sa.mean()), float(sb.mean())
    chance = pa * pb + (1 - pa) * (1 - pb)
    kappa = (agree - chance) / (1 - chance) if chance < 1 else 0.0
    return {"cells": n, "agree": agree, "chance": chance, "kappa": kappa, "struct_a": pa, "struct_b": pb}


# ----------------------------------------------------------------------------------------- wall pieces
def wall_segments(
    grid: ScanGrid, *, min_conf: float = 0.3, min_views: int = 2, merge_m: float = 1.0
) -> list[tuple[tuple[float, float], tuple[float, float], float, float]]:
    """Low-poly wall pieces from the structure cells: cells merged to ``merge_m`` squares, horizontal and vertical
    runs of them as segments ((x0, y0), (x1, y1), confidence, height m). Map frame."""
    st = grid.state()
    conf = grid.confidence()
    keep = (st == 2) & (conf >= min_conf) & (grid.views >= min_views)
    k = max(1, int(round(merge_m / grid.cell_m)))
    ny, nx = (grid.ny + k - 1) // k, (grid.nx + k - 1) // k
    occ = np.zeros((ny, nx), bool)
    cmax = np.zeros((ny, nx))
    hm = np.zeros((ny, nx))
    jj, ii = np.nonzero(keep)
    occ[jj // k, ii // k] = True
    np.maximum.at(cmax, (jj // k, ii // k), conf[jj, ii])
    np.maximum.at(hm, (jj // k, ii // k), grid.hmax[jj, ii])
    size = k * grid.cell_m
    out: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
    used = np.zeros_like(occ)
    for j in range(ny):  # horizontal runs of >= 2 cells
        i = 0
        while i < nx:
            if occ[j, i]:
                i1 = i
                while i1 + 1 < nx and occ[j, i1 + 1]:
                    i1 += 1
                if i1 > i:
                    y = grid.y0 + (j + 0.5) * size
                    out.append(((grid.x0 + i * size, y), (grid.x0 + (i1 + 1) * size, y),
                                float(cmax[j, i : i1 + 1].max()), float(hm[j, i : i1 + 1].max())))  # fmt: skip
                    used[j, i : i1 + 1] = True
                i = i1 + 1
            else:
                i += 1
    for i in range(nx):  # vertical runs, and single cells nothing else took
        j = 0
        while j < ny:
            if occ[j, i]:
                j1 = j
                while j1 + 1 < ny and occ[j1 + 1, i]:
                    j1 += 1
                if j1 > j or not used[j, i]:
                    x = grid.x0 + (i + 0.5) * size
                    y0, y1 = grid.y0 + j * size, grid.y0 + (j1 + 1) * size
                    if j1 == j:
                        y0, y1 = y0 + size * 0.25, y1 - size * 0.25
                    out.append(((x, y0), (x, y1), float(cmax[j : j1 + 1, i].max()), float(hm[j : j1 + 1, i].max())))
                j = j1 + 1
            else:
                j += 1
    return out
