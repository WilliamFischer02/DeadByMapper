"""Extract the landmark layout from a wiki "official" layout diagram into map metres.

Input (local only, the owner's overlays folder - see tools/fetch_overlays.py): the DBD Wiki's
``AltMapOutline_*`` diagram saved as ``<map_id>.official.png``. These diagrams share one visual
style: the playable area as a dark teal-grey floor inside grey border walls, the MAIN BUILDING as
a brown square with a white house icon, the KILLER SHACK as a grey square with a white shack icon,
MAZE TILES as teal squares (16 m) on a grid of thin tick lines, and the EXIT GATES as green bars on
the outer wall with a white exit icon outside.

Method (per map, reproducible, image processing only - nothing is placed by hand):
1. Colour segmentation on a lightly blurred copy (HSV thresholds below), playable region = floor +
   tiles + icons, holes filled.
2. Registration to the map's metric frame: the region is compared with ``bounds_polygon_m`` (the
   wiki outline already in the JSON) under all 8 quarter-turns/mirrors, each with the bbox fit and
   a small wall-thickness allowance; the best IoU wins. Refused when the fit is poor, the x/y scales
   disagree, or a different turn/mirror fits about as well AND would put the landmarks elsewhere.
3. The colour masks are warped into the metric frame; brown / grey squares and teal cells become
   rectangles. A 16 m grid is searched for from the clean rectangles' edges; if every rectangle sits
   on it within ``SNAP_TOL_M`` the rectangles are snapped to it (the grid and the residual are
   reported); otherwise nothing is snapped.
4. Green bars: centre and ends in metres, the outline edge they lie on, its outward normal.

The picture shows ONE published arrangement. Maze-tile contents are random per trial and whether
the main building, shack and gates are always in the same place cannot be known from a picture, so
nothing here is verified: structures are written with ``solid: false, fixed: false``; gate bars go
into ``exit_gate_hints`` (never ``exit_gates``: those are the localizer's candidates).

    uv run python tools/extract_layout.py --report                      # dry run, every map with a diagram
    uv run python tools/extract_layout.py --only coldwind_farm.rotten_fields --preview <dir>
    uv run python tools/extract_layout.py --write                       # update data/maps/**.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from deadbymapper.world.map_model import MapData  # noqa: E402

MAPS_DIR = ROOT / "data" / "maps"
NOTES_MARK = "[layout extraction]"
CALLOUT_MARK = "[callout import]"  # tools/import_callouts.py's paragraph: kept, always last
ID_PREFIX = "layout_"
TILE_M = 16.0
RASTER_PPM = 4.0  # metric raster resolution (px per metre) for the square analysis

# registration acceptance
MIN_IOU = 0.93
MAX_ANISO = 0.04
AMBIG_IOU = 0.02  # another turn/mirror within this IoU of the best is a competitor
WALL_REACH_PX = 13  # floor edge -> outer wall edge is ~11 px in every diagram (688 px, ~4.15 px/m)
WALL_BAND_PX = 7  # grey wall band width; its centre line is the outline
BG_MARGIN_V = 8  # brighter than the measured background by this much = drawn (wall, smudge-free)

# grid / squares
SNAP_TOL_M = 2.0  # every clean rectangle edge within this of the grid -> snap
PHASE_TOL_M = 1.0  # grid phase this close to the outline's 4 m grid is taken as on it
SIZE_TOL_T = 0.2  # rectangle side within this many tiles of an integer count
MIN_FILL = 0.80  # component area / bbox area for a "clean" rectangle
CELL_ON = 0.60  # teal coverage of a grid cell to count as a tile
CELL_AMBIG = 0.25  # coverage between this and CELL_ON: unreadable cell (left out, reported)
MIN_INSIDE = 0.90  # a landmark rectangle must lie this much inside bounds_polygon_m

# gates
GATE_EDGE_TOL_M = 2.5
GATE_END_M = 2.0  # a bar's centre must be at least this far from the ends of its outline edge
GATE_SIGMA_M = 4.0
MIN_CONFIDENCE = 0.5

# orientation tie-break by the callouts overlay's landmark boxes
TIEBREAK_MIN = 0.5  # the chosen option's main building/shack must be at least this covered by boxes
TIEBREAK_MARGIN = 0.3  # ... and by this much more than the runner-up


class RefusalError(ValueError):
    """The diagram does not parse cleanly: nothing is written for this map."""


# --------------------------------------------------------------------------- colour masks
@dataclass
class Masks:
    floor: np.ndarray  # playable floor (dark teal-grey) incl. tiles
    teal: np.ndarray  # maze tiles
    brown: np.ndarray  # main building tile
    grey: np.ndarray  # neutral grey or white (shack square + icons + wall lines)
    green: np.ndarray  # exit-gate bars
    value: np.ndarray  # HSV value of the blurred image (int16)
    white: np.ndarray  # icon strokes (house, shack, exit icons)


def colour_masks(img: np.ndarray) -> Masks:
    """Boolean masks per diagram colour class. ``img`` is BGR uint8."""
    blur = cv2.blur(img, (5, 5))
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    hsv3 = cv2.cvtColor(cv2.blur(img, (3, 3)), cv2.COLOR_BGR2HSV)
    h3, s3, v3 = (hsv3[..., i].astype(np.int16) for i in range(3))
    teal_hue = (h >= 75) & (h <= 105)
    return Masks(
        floor=teal_hue & (s >= 25) & (v >= 24),
        teal=teal_hue & (s >= 70) & (v >= 47),
        brown=(h >= 4) & (h <= 26) & (s >= 60) & (v >= 45),
        grey=(s <= 45) & (v >= 48),
        green=(h3 >= 38) & (h3 <= 80) & (s3 >= 60) & (v3 >= 45),
        value=v,
        white=(s <= 40) & (v >= 120),
    )


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == i


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out > 0


def playable_region(masks: Masks) -> np.ndarray:
    """Outer playable region (holes filled) in image pixels."""
    m = (masks.floor | masks.teal | masks.brown).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # drop thin tick lines
    region = _largest_component(m > 0)
    if not region.any():
        raise RefusalError("no playable region of the expected colour")
    return fill_holes(region)


def wall_centre_region(masks: Masks, floor: np.ndarray) -> np.ndarray:
    """The region bounded by the CENTRE line of the border wall (what ``bounds_polygon_m`` traces).

    The floor colour fades out a few pixels before the grey wall band (~7 px at the diagrams' common
    drawing scale), so: everything brighter than the background within WALL_REACH_PX of the floor (floor +
    shading + wall band, tick lines removed) = region up to the OUTER wall edge; minus half a band.
    The background level differs between diagrams (V ~12 to ~23): it is measured away from the floor."""
    k = 2 * WALL_REACH_PX + 1
    near = cv2.dilate(floor.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    far = ~(cv2.dilate(floor.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
    bg = float(np.median(masks.value[far])) if far.any() else 12.0
    nondark = masks.value >= bg + BG_MARGIN_V
    m = (near & nondark & ~masks.white).astype(np.uint8)  # exit icons must not join the wall
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))  # drop wall overshoots, ticks, strokes
    outer = fill_holes(_largest_component((m > 0) | floor))
    h = WALL_BAND_PX // 2
    return cv2.erode(outer.astype(np.uint8), np.ones((2 * h + 1, 2 * h + 1), np.uint8)) > 0


# --------------------------------------------------------------------------- registration
def dihedral_px(k: int, flip: bool, w: float, h: float) -> np.ndarray:
    """3x3: original pixel coords -> coords in ``np.rot90(img, k)`` (then mirrored left-right)."""
    k %= 4
    if k == 0:
        r = np.eye(3)
    elif k == 1:
        r = np.array([[0, 1, 0], [-1, 0, w], [0, 0, 1]], dtype=float)
    elif k == 2:
        r = np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]], dtype=float)
    else:
        r = np.array([[0, -1, h], [1, 0, 0], [0, 0, 1]], dtype=float)
    if flip:
        wr = h if k % 2 else w
        r = np.array([[-1, 0, wr], [0, 1, 0], [0, 0, 1]], dtype=float) @ r
    return r


def rasterise(poly_m: np.ndarray, width_m: float, height_m: float, ppm: float) -> np.ndarray:
    W, H = int(round(width_m * ppm)), int(round(height_m * ppm))
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly_m) * ppm).astype(np.int32)], 255)
    return m > 0


def warp_to_metric(mask: np.ndarray, px_to_m: np.ndarray, width_m: float, height_m: float, ppm: float):
    A = px_to_m[:2] * ppm
    W, H = int(round(width_m * ppm)), int(round(height_m * ppm))
    return cv2.warpAffine(mask.astype(np.uint8) * 255, A, (W, H), flags=cv2.INTER_NEAREST) > 0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


@dataclass
class Fit:
    k: int
    flip: bool
    iou: float
    aniso: float
    px_to_m: np.ndarray  # 3x3

    @property
    def label(self) -> str:
        return f"turned {self.k * 90} deg" + (" + mirrored" if self.flip else "")


class _IoUScorer:
    """IoU of a pixel mask warped into the metric frame against the outline, on a raster with a margin
    (a too-small or shifted fit is penalised for what falls outside the bbox too)."""

    def __init__(self, poly_m: np.ndarray, width_m: float, height_m: float, ppm: float, margin_m: float = 8.0):
        self.ppm, self.margin = ppm, margin_m
        self.size = (int(round((width_m + 2 * margin_m) * ppm)), int(round((height_m + 2 * margin_m) * ppm)))
        m = np.zeros(self.size[::-1], np.uint8)
        cv2.fillPoly(m, [np.round((np.asarray(poly_m) + margin_m) * ppm).astype(np.int32)], 255)
        self.metric = m > 0

    def __call__(self, mask_u8: np.ndarray, A: np.ndarray) -> float:
        M = A[:2].copy()
        M[:, 2] += self.margin
        warped = cv2.warpAffine(mask_u8, M * self.ppm, self.size, flags=cv2.INTER_NEAREST) > 0
        return _iou(warped, self.metric)


def _refine(score: _IoUScorer, m: np.ndarray, T: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Coordinate ascent on (sx, sy, tx, ty) of ``diag(sx, sy) @ T + (tx, ty)`` maximising IoU."""

    def A_of(q: np.ndarray) -> np.ndarray:
        return np.array([[q[0], 0, q[2]], [0, q[1], q[3]], [0, 0, 1]], dtype=float) @ T

    best = score(m, A_of(p))
    steps = np.array([0.01 * p[0], 0.01 * p[1], 1.0, 1.0])  # 1 % scale, 1 m shift
    for _ in range(4):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for sgn in (1, -1):
                    q = p.copy()
                    q[i] += sgn * steps[i]
                    if abs(q[0] / q[1] - 1.0) > 2 * MAX_ANISO:
                        continue  # never trade shape for overlap
                    s = score(m, A_of(q))
                    if s > best + 1e-6:
                        p, best, improved = q, s, True
        steps /= 2
    return p, A_of(p), best


def fit_transforms(region: np.ndarray, poly_m: np.ndarray, width_m: float, height_m: float) -> list[Fit]:
    """Best fit per turn/mirror (8 entries, best first): bbox fit, then refined by IoU."""
    h, w = region.shape
    coarse = _IoUScorer(poly_m, width_m, height_m, 1.0)
    fine = _IoUScorer(poly_m, width_m, height_m, 3.0)
    m = region.astype(np.uint8) * 255
    ys, xs = np.nonzero(region)
    fits: list[Fit] = []
    for k in range(4):
        for flip in (False, True):
            T = dihedral_px(k, flip, w, h)
            corners = np.array([[xs.min(), ys.min(), 1], [xs.max() + 1, ys.max() + 1, 1]], dtype=float)
            c = (T @ corners.T).T
            x0, x1 = sorted((c[0, 0], c[1, 0]))
            y0, y1 = sorted((c[0, 1], c[1, 1]))
            sx, sy = width_m / (x1 - x0), height_m / (y1 - y0)
            p = np.array([sx, sy, -sx * x0, -sy * y0])
            p, _A, _ = _refine(coarse, m, T, p)
            p, A, iou = _refine(fine, m, T, p)
            fits.append(Fit(k, flip, iou, abs(p[0] / p[1] - 1.0), A))
    fits.sort(key=lambda f: (f.aniso > MAX_ANISO, -f.iou))  # a distorted fit never ranks first
    return fits


# --------------------------------------------------------------------------- squares
@dataclass
class Rect:
    kind: str  # main_building | killer_shack | tile
    x0: float
    y0: float
    x1: float
    y1: float
    snapped: bool = False

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def centre(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)


def _components(mask: np.ndarray, min_area: float) -> list[tuple[np.ndarray, tuple[int, int, int, int], int]]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a >= min_area:
            out.append((lab == i, (x, y, w, h), a))
    return out


def _tiles_count(side_m: float) -> int | None:
    n = side_m / TILE_M
    k = int(round(n))
    return k if k >= 1 and abs(n - k) <= SIZE_TOL_T else None


def _phase(edges: list[float], period: float) -> tuple[float, float]:
    """Circular mean phase of ``edges`` modulo ``period`` and the largest residual."""
    if not edges:
        return 0.0, 0.0
    ang = np.asarray(edges) / period * 2 * np.pi
    mean = math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean()))
    phase = (mean / (2 * np.pi) * period) % period
    res = [abs((e - phase + period / 2) % period - period / 2) for e in edges]
    return phase, float(max(res))


@dataclass
class Grid:
    phase_x: float
    phase_y: float
    max_residual: float
    n_edges: int
    snapped: bool
    measured: tuple[float, float] | None = None  # phase as measured, when aligned to the outline's 4 m grid

    def describe(self) -> str:
        if not self.n_edges:
            return "no grid (no clean rectangle)"
        st = "snapped" if self.snapped else "NOT snapped (residual too large)"
        al = (
            f", measured phase ({self.measured[0]:.1f}, {self.measured[1]:.1f}) m taken as the outline's 4 m grid"
            if self.measured
            else ""
        )
        return (
            f"16 m grid with lines at x = {self.phase_x:g} + 16k m, y = {self.phase_y:g} + 16k m "
            f"(from the centres of {self.n_edges} rectangles, largest residual {self.max_residual:.1f} m{al}; {st})"
        )


@dataclass
class Gate:
    pos_m: tuple[float, float]
    length_m: float
    facing_deg: float
    edge: str
    dist_m: float


@dataclass
class Layout:
    map_id: str
    image: str
    fit: Fit
    competitor: Fit | None
    rects: list[Rect]
    gates: list[Gate]
    grid: Grid
    left_out: list[str] = field(default_factory=list)
    confidence: float = 0.0
    tiebreak: str = ""

    @property
    def confidence_label(self) -> str:
        c = self.confidence
        return "high" if c >= 0.85 else "medium" if c >= 0.65 else "low"

    def count(self, kind: str) -> int:
        return sum(r.kind == kind for r in self.rects)


def _square_masks(img: np.ndarray, masks: Masks, region: np.ndarray, fit: Fit, W: float, H: float):
    """Brown / shack / teal masks in the metric raster (RASTER_PPM px per metre)."""
    ppm_img = 1.0 / math.sqrt(abs(np.linalg.det(fit.px_to_m[:2, :2])))  # image px per metre
    wall = max(3, int(round(1.5 * ppm_img)))
    interior = cv2.erode(region.astype(np.uint8), np.ones((2 * wall + 1, 2 * wall + 1), np.uint8)) > 0
    k5 = np.ones((5, 5), np.uint8)
    brown = cv2.morphologyEx((masks.brown & interior).astype(np.uint8), cv2.MORPH_CLOSE, k5) > 0
    brown = fill_holes(cv2.morphologyEx(brown.astype(np.uint8), cv2.MORPH_OPEN, k5) > 0)
    # shack: grey square with a white icon (and the icon's dark strokes): grey/white, closed, holes filled,
    # then opened with a ~3 m kernel so wall lines and tile borders (thin) disappear
    not_brown = ~(cv2.dilate(brown.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    grey = masks.grey & interior & not_brown
    grey = cv2.morphologyEx(grey.astype(np.uint8), cv2.MORPH_CLOSE, k5) > 0
    # a pale frame around the main building would otherwise fill into a big grey square
    grey = fill_holes(grey) & not_brown
    ko = max(5, int(round(3.0 * ppm_img)) | 1)
    grey = cv2.morphologyEx(grey.astype(np.uint8), cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8)) > 0
    teal = masks.teal & interior
    teal = cv2.morphologyEx(teal.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    teal = cv2.morphologyEx(teal, cv2.MORPH_CLOSE, k5) > 0
    A = fit.px_to_m
    return (
        warp_to_metric(brown, A, W, H, RASTER_PPM),
        warp_to_metric(grey, A, W, H, RASTER_PPM),
        warp_to_metric(teal, A, W, H, RASTER_PPM),
    )


def _rects_from(mask_m: np.ndarray, kind: str, left_out: list[str]) -> tuple[list[Rect], list[np.ndarray]]:
    """Clean rectangles (near-integer tile sides, filled) and the components that are not."""
    tile_px = TILE_M * RASTER_PPM
    rects, odd = [], []
    for comp, (x, y, w, h), area in _components(mask_m, 0.3 * tile_px**2):
        nx, ny = _tiles_count(w / RASTER_PPM), _tiles_count(h / RASTER_PPM)
        if nx is not None and ny is not None and area / (w * h) >= MIN_FILL:
            rects.append(Rect(kind, x / RASTER_PPM, y / RASTER_PPM, (x + w) / RASTER_PPM, (y + h) / RASTER_PPM))
        else:
            odd.append(comp)
            left_out.append(
                f"{kind} blob {w / RASTER_PPM:.0f}x{h / RASTER_PPM:.0f} m at "
                f"({x / RASTER_PPM:.0f},{y / RASTER_PPM:.0f}) is not a clean tile rectangle"
            )
    return rects, odd


def implied_edges(rects: list[Rect]) -> tuple[list[float], list[float]]:
    """Left/top grid line implied by each rectangle's CENTRE and its whole-tile size.

    The diagram draws its squares with insets and border strokes of varying width (a 16 m tile measures
    15-17.5 m, the 32 m main building ~30 m), so edges are noisy; centres are not."""
    xs, ys = [], []
    for r in rects:
        nx, ny = _tiles_count(r.w) or 1, _tiles_count(r.h) or 1
        cx, cy = r.centre
        xs.append(cx - TILE_M * nx / 2)
        ys.append(cy - TILE_M * ny / 2)
    return xs, ys


def find_grid(rects: list[Rect]) -> Grid:
    xs, ys = implied_edges(rects)
    px, rx = _phase(xs, TILE_M)
    py, ry = _phase(ys, TILE_M)
    return Grid(px, py, max(rx, ry), len(xs), False)


def residual_to(rects: list[Rect], phase_x: float, phase_y: float) -> float:
    def d(v: float, p: float) -> float:
        return abs((v - p + TILE_M / 2) % TILE_M - TILE_M / 2)

    xs, ys = implied_edges(rects)
    res = [d(v, phase_x) for v in xs] + [d(v, phase_y) for v in ys]
    return max(res) if res else 0.0


def snap_rect(r: Rect, g: Grid) -> Rect:
    """The whole-tile rectangle on the grid nearest to ``r``'s centre."""
    nx, ny = _tiles_count(r.w) or 1, _tiles_count(r.h) or 1
    cx, cy = r.centre
    x0 = g.phase_x + round((cx - TILE_M * nx / 2 - g.phase_x) / TILE_M) * TILE_M
    y0 = g.phase_y + round((cy - TILE_M * ny / 2 - g.phase_y) / TILE_M) * TILE_M
    return Rect(r.kind, x0, y0, x0 + TILE_M * nx, y0 + TILE_M * ny, True)


def _cells_from_grid(teal_m: np.ndarray, g: Grid, W: float, H: float, left_out: list[str]) -> list[Rect]:
    """16 m grid cells whose teal coverage says 'tile'."""
    cells = []
    x = g.phase_x - TILE_M * math.ceil(g.phase_x / TILE_M)
    while x < W:
        y = g.phase_y - TILE_M * math.ceil(g.phase_y / TILE_M)
        while y < H:
            a0, a1 = int(round(max(x, 0) * RASTER_PPM)), int(round(min(x + TILE_M, W) * RASTER_PPM))
            b0, b1 = int(round(max(y, 0) * RASTER_PPM)), int(round(min(y + TILE_M, H) * RASTER_PPM))
            full = (TILE_M * RASTER_PPM) ** 2
            cov = float(teal_m[b0:b1, a0:a1].sum()) / full if a1 > a0 and b1 > b0 else 0.0
            if cov >= CELL_ON:
                cells.append(Rect("tile", x, y, x + TILE_M, y + TILE_M, True))
            elif cov >= CELL_AMBIG:
                left_out.append(f"grid cell at ({x:.0f},{y:.0f}) m is {cov * 100:.0f}% teal - unreadable")
            y += TILE_M
        x += TILE_M
    return cells


def split_tiles(r: Rect) -> list[Rect]:
    nx, ny = _tiles_count(r.w), _tiles_count(r.h)
    assert nx is not None and ny is not None
    sw, sh = r.w / nx, r.h / ny
    return [
        Rect("tile", r.x0 + i * sw, r.y0 + j * sh, r.x0 + (i + 1) * sw, r.y0 + (j + 1) * sh, r.snapped)
        for j in range(ny)
        for i in range(nx)
    ]


# --------------------------------------------------------------------------- gates
def _point_in_poly(poly: np.ndarray, p: tuple[float, float]) -> bool:
    return cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) > 0


def edge_label(facing_deg: float) -> str:
    return ("north", "east", "south", "west")[int(((facing_deg + 45) % 360) // 90)]


def gate_on_outline(a: np.ndarray, b: np.ndarray, poly_m: np.ndarray) -> Gate | None:
    """Bar from ``a`` to ``b`` (metres) -> gate on the nearest parallel outline edge, or None."""
    c = (a + b) / 2
    d = b - a
    length = float(np.hypot(*d))
    best = None
    n = len(poly_m)
    for i in range(n):
        p, q = poly_m[i], poly_m[(i + 1) % n]
        e = q - p
        el = float(np.hypot(*e))
        if el < 1e-6:
            continue
        cosang = abs(float(np.dot(d, e))) / (length * el + 1e-9)
        if cosang < 0.9:
            continue
        t = float(np.dot(c - p, e) / el**2)
        if not (GATE_END_M / el <= t <= 1 - GATE_END_M / el):
            continue  # a bar centred at (or past) a corner of the outline is not on this edge
        proj = p + t * e
        dist = float(np.hypot(*(c - proj)))
        if best is None or dist < best[0]:
            best = (dist, proj, e / el)
    if best is None or best[0] > GATE_EDGE_TOL_M:
        return None
    dist, proj, u = best
    normal = np.array([u[1], -u[0]])
    if _point_in_poly(poly_m, tuple(proj + 0.75 * normal)):
        normal = -normal
    facing = math.degrees(math.atan2(normal[0], -normal[1])) % 360
    facing = round(facing / 90) * 90 % 360 if min(abs(normal[0]), abs(normal[1])) < 1e-6 else round(facing, 1)
    return Gate((float(proj[0]), float(proj[1])), length, float(facing), edge_label(facing), dist)


def _gate_bars_px(
    masks: Masks, region: np.ndarray, ppm_img: float, rejects: list[np.ndarray] | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Green bars near the region border, as (end, end) in image pixels. Green blobs that are not
    bar-shaped but at least 2 m long go to ``rejects`` (their centres) so they can be reported."""
    # bars sit ON the outer wall: search a band from ~3 m inside the floor's edge to just outside the wall
    k = 2 * WALL_REACH_PX + 1
    near = cv2.dilate(region.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    e = 2 * int(round(3.0 * ppm_img)) + 1
    deep = cv2.erode(region.astype(np.uint8), np.ones((e, e), np.uint8)) > 0
    g = (masks.green & near & ~deep).astype(np.uint8)
    used = np.zeros(g.shape, bool)
    out = []
    # bars are drawn with a dark texture that breaks them into pieces: close ALONG the bar only
    # (horizontal bars with a horizontal kernel, vertical with a vertical one) so nothing beside a bar
    # is merged into it
    gap = max(9, int(round(4.0 * ppm_img)) | 1)
    for horizontal in (True, False):
        # (5 px across: the bar's thin fill and frame strokes become one piece)
        kern = np.ones((5, gap), np.uint8) if horizontal else np.ones((gap, 5), np.uint8)
        gc = cv2.morphologyEx(g, cv2.MORPH_CLOSE, kern)
        for comp, (x, y, w, h), _a in _components(gc > 0, 0.5 * ppm_img**2):
            long_, short = (w, h) if horizontal else (h, w)
            if long_ < 4 * ppm_img or long_ < 3 * short:
                continue
            used |= comp
            ys, xs = np.nonzero(comp)
            if horizontal:
                yc = float(np.median(ys)) + 0.5
                out.append((np.array([x, yc], float), np.array([x + w, yc], float)))
            else:
                xc = float(np.median(xs)) + 0.5
                out.append((np.array([xc, y], float), np.array([xc, y + h], float)))
    if rejects is not None:
        for _comp, (x, y, w, h), _a in _components((g > 0) & ~used, 0.5 * ppm_img**2):
            if max(w, h) >= 2 * ppm_img:
                rejects.append(np.array([x + w / 2, y + h / 2], float))
    return out


# --------------------------------------------------------------------------- per map
def _apply(A: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (A[:2, :2] @ p) + A[:2, 2]


def landmark_score(lay: Layout, boxes_m: np.ndarray) -> float:
    """How well the main building / shack match the callouts image's landmark boxes: per rectangle, the
    largest fraction of any one box lying inside it (the boxes are drawn smaller than the tiles and
    other boxes mark other things), averaged over the rectangles."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(boxes_m.astype(np.uint8), connectivity=8)
    fr = []
    for r in lay.rects:
        if r.kind == "tile":
            continue
        a0, a1 = max(int(round(r.x0 * RASTER_PPM)), 0), max(int(round(r.x1 * RASTER_PPM)), 0)
        b0, b1 = max(int(round(r.y0 * RASTER_PPM)), 0), max(int(round(r.y1 * RASTER_PPM)), 0)
        cell = lab[b0:b1, a0:a1]
        best = 0.0
        for i in range(1, n):
            inside = float((cell == i).sum())
            if inside:
                best = max(best, inside / float(stats[i, cv2.CC_STAT_AREA]))
        fr.append(best)
    return float(np.mean(fr)) if fr else 0.0


def extract(
    img: np.ndarray,
    poly_m,
    width_m: float,
    height_m: float,
    map_id: str = "",
    image: str = "",
    landmark_boxes_m: np.ndarray | None = None,
) -> Layout:
    """Parse one diagram. Raises RefusalError when it does not parse cleanly.

    ``landmark_boxes_m``: optional mask (metric raster, RASTER_PPM) of the landmark boxes of the map's
    registered callouts overlay; used ONLY to choose between turns/mirrors the outline cannot tell apart."""
    poly = np.asarray(poly_m, dtype=float)
    masks = colour_masks(img)
    region = playable_region(masks)
    fits = fit_transforms(wall_centre_region(masks, region), poly, width_m, height_m)
    best = fits[0]
    if best.iou < MIN_IOU:
        raise RefusalError(f"diagram outline does not match the map outline (best IoU {best.iou:.3f}, {best.label})")
    if best.aniso > MAX_ANISO:
        raise RefusalError(f"x/y scales disagree by {best.aniso * 100:.1f}% ({best.label})")
    layout = _extract_with(img, masks, region, best, poly, width_m, height_m, map_id, image)
    # every other turn/mirror that fits about as well is a competitor; those that put the landmarks
    # somewhere else make the outline ambiguous
    options = [layout]
    for f in fits[1:]:
        if f.iou < best.iou - AMBIG_IOU or f.aniso > MAX_ANISO:
            continue
        other = _extract_with(img, masks, region, f, poly, width_m, height_m, map_id, image)
        if _same_places(layout, other):
            layout.competitor = layout.competitor or f
        elif not any(_same_places(o, other) for o in options):
            options.append(other)
    if len(options) > 1:
        desc = ", ".join(f"{o.fit.label} (IoU {o.fit.iou:.3f})" for o in options)
        if landmark_boxes_m is None:
            raise RefusalError(
                f"outline is ambiguous: {desc} fit about equally but put the landmarks in different places"
            )
        scores = sorted(((landmark_score(o, landmark_boxes_m), i) for i, o in enumerate(options)), reverse=True)
        (s1, i1), (s2, _i2) = scores[0], scores[1]
        sc = ", ".join(f"{options[i].fit.label}: {s:.2f}" for s, i in scores)
        if s1 < TIEBREAK_MIN or s1 - s2 < TIEBREAK_MARGIN:
            raise RefusalError(
                f"outline is ambiguous: {desc}; the callouts image's landmark boxes do not settle it "
                f"(main building/shack covered by its boxes - {sc})"
            )
        chosen = options[i1]
        chosen.tiebreak = (
            f"the outline alone fits {desc} about equally; chosen by the callouts overlay's landmark boxes "
            f"(fraction of the main building/shack covered - {sc})"
        )
        layout = chosen
    outside = [s for s in layout.left_out if "inside the outline" in s]
    if outside:
        raise RefusalError(f"the diagram and the outline describe different layouts ({'; '.join(outside)})")
    if layout.count("main_building") + layout.count("killer_shack") + layout.count("tile") == 0:
        raise RefusalError("no landmark tile found (unusual style?)")
    layout.confidence = _confidence(layout)
    if layout.confidence < MIN_CONFIDENCE:
        raise RefusalError(f"confidence {layout.confidence:.2f} below {MIN_CONFIDENCE} ({'; '.join(layout.left_out)})")
    return layout


def _same_places(a: Layout, b: Layout, tol: float = 2.0) -> bool:
    def keyset(lay: Layout) -> list[tuple[str, float, float]]:
        pts = [(r.kind, *r.centre) for r in lay.rects] + [("gate", *g.pos_m) for g in lay.gates]
        return sorted(pts)

    ka, kb = keyset(a), keyset(b)
    if len(ka) != len(kb):
        return False
    used = [False] * len(kb)
    for kind, x, y in ka:
        j = next(
            (
                j
                for j, (k2, x2, y2) in enumerate(kb)
                if not used[j] and k2 == kind and math.hypot(x - x2, y - y2) <= tol
            ),
            None,
        )
        if j is None:
            return False
        used[j] = True
    return True


def _extract_with(img, masks, region, fit: Fit, poly, W, H, map_id, image) -> Layout:
    left_out: list[str] = []
    brown_m, grey_m, teal_m = _square_masks(img, masks, region, fit, W, H)
    mb, _ = _rects_from(brown_m, "main_building", left_out)
    shack, _ = _rects_from(grey_m, "killer_shack", left_out)
    tiles_raw, _odd = _rects_from(teal_m, "tile", left_out)
    clean = mb + shack + [t for r in tiles_raw for t in split_tiles(r)]
    grid = find_grid(clean)
    if grid.n_edges:
        # the outline was traced on a 4 m grid: a grid phase within PHASE_TOL_M of it is taken as exact,
        # provided every rectangle edge is still within SNAP_TOL_M of that grid
        ax, ay = round(grid.phase_x / 4.0) * 4.0, round(grid.phase_y / 4.0) * 4.0
        if abs(ax - grid.phase_x) <= PHASE_TOL_M and abs(ay - grid.phase_y) <= PHASE_TOL_M:
            res = residual_to(clean, ax, ay)
            if res <= SNAP_TOL_M:
                grid.measured = (grid.phase_x, grid.phase_y)
                grid.phase_x, grid.phase_y, grid.max_residual = ax % TILE_M, ay % TILE_M, res
        grid.snapped = grid.max_residual <= SNAP_TOL_M
    if grid.snapped:
        mb = [snap_rect(r, grid) for r in mb]
        shack = [snap_rect(r, grid) for r in shack]
        # teal: sample every grid cell (handles L / S shaped runs of adjacent tiles); a teal blob that is
        # not a clean rectangle is then read cell by cell - a cell it covers only partly is reported
        # as unreadable by _cells_from_grid, so the blob notes are not needed twice
        left_out[:] = [s for s in left_out if not s.startswith("tile blob")]
        tiles = _cells_from_grid(teal_m, grid, W, H, left_out)
    else:
        tiles = [t for r in tiles_raw for t in split_tiles(r)]
    # gates
    ppm_img = 1.0 / math.sqrt(abs(np.linalg.det(fit.px_to_m[:2, :2])))
    gates = []
    rejects: list[np.ndarray] = []
    for a, b in _gate_bars_px(masks, region, ppm_img, rejects):
        am, bm = _apply(fit.px_to_m, a), _apply(fit.px_to_m, b)
        g = gate_on_outline(am, bm, poly)
        if g is None:
            c = (am + bm) / 2
            left_out.append(f"green bar at ({c[0]:.0f},{c[1]:.0f}) m is not on the outline")
        else:
            gates.append(g)
    for c in rejects:
        cm = _apply(fit.px_to_m, c)
        left_out.append(f"green mark at ({cm[0]:.0f},{cm[1]:.0f}) m is not bar-shaped")
    gates.sort(key=lambda g: (g.edge, g.pos_m))
    # a landmark square that sticks out of the outline means the diagram and the wiki outline disagree there
    inside = rasterise(poly, W, H, RASTER_PPM)
    kept = []
    for r in mb + shack + tiles:
        a0, a1 = max(int(round(r.x0 * RASTER_PPM)), 0), max(int(round(r.x1 * RASTER_PPM)), 0)
        b0, b1 = max(int(round(r.y0 * RASTER_PPM)), 0), max(int(round(r.y1 * RASTER_PPM)), 0)
        full = max(1.0, (r.x1 - r.x0) * (r.y1 - r.y0) * RASTER_PPM**2)
        frac = float(inside[b0:b1, a0:a1].sum()) / full
        if frac < MIN_INSIDE:
            left_out.append(
                f"{r.kind} at ({r.x0:.0f},{r.y0:.0f}) m is only {frac * 100:.0f}% inside the outline "
                f"(diagram and outline disagree there)"
            )
        else:
            kept.append(r)
    rects = sorted(kept, key=lambda r: (r.kind, r.y0, r.x0))
    return Layout(map_id, image, fit, None, rects, gates, grid, left_out)


def _confidence(lay: Layout) -> float:
    reg = min(1.0, max(0.0, (lay.fit.iou - 0.90) / 0.07))
    aniso = 1.0 - min(1.0, lay.fit.aniso / MAX_ANISO) * 0.3
    if lay.grid.n_edges == 0:
        grid = 0.6
    elif lay.grid.snapped:
        grid = 1.0 - 0.2 * lay.grid.max_residual / SNAP_TOL_M
    else:
        grid = 0.6
    missing = 1.0 - 0.15 * len(lay.left_out)
    mb = 1.0 if lay.count("main_building") <= 1 and lay.count("killer_shack") <= 1 else 0.7
    tie = 0.85 if lay.tiebreak else 1.0  # orientation needed a second source
    return round(max(0.0, reg * aniso * grid * missing * mb * tie), 2)


# --------------------------------------------------------------------------- JSON update
def _r1(v: float) -> float:
    return round(float(v), 1) + 0.0


def apply_layout(data: dict, lay: Layout, source: dict | None, today: str) -> dict:
    """New map dict with the layout; authored entries (ids without the ``layout_`` prefix) are kept."""
    out = dict(data)
    keep_s = [s for s in data.get("structures", []) if not s["id"].startswith(ID_PREFIX)]
    keep_t = [t for t in data.get("tile_slots", []) if not t["id"].startswith(ID_PREFIX)]
    keep_g = [g for g in data.get("exit_gate_hints", []) if not g["id"].startswith(ID_PREFIX)]
    structs, slots = [], []
    names = {"main_building": "Main building", "killer_shack": "Killer shack"}
    count: dict[str, int] = {}
    for r in lay.rects:
        poly = [[_r1(r.x0), _r1(r.y0)], [_r1(r.x1), _r1(r.y0)], [_r1(r.x1), _r1(r.y1)], [_r1(r.x0), _r1(r.y1)]]
        count[r.kind] = count.get(r.kind, 0) + 1
        if r.kind == "tile":
            slots.append(
                {
                    "id": f"{ID_PREFIX}tile_{count['tile']:02d}",
                    "origin_m": [_r1(r.x0), _r1(r.y0)],
                    "size_m": [_r1(r.w), _r1(r.h)],
                    "allowed": [],
                    "note": "Maze tile on the wiki layout diagram (one published arrangement; contents random "
                    "per trial; position not verified in game).",
                }
            )
        else:
            n = count[r.kind]
            sid = f"{ID_PREFIX}{r.kind}" + (f"_{n}" if n > 1 else "")
            structs.append(
                {
                    "id": sid,
                    "type": r.kind,
                    "name": f"{names[r.kind]} (wiki layout diagram, unverified)",
                    "polygon_m": poly,
                    "floor": "ground",
                    "solid": False,
                    "fixed": False,
                }
            )
    hints = []
    for i, g in enumerate(lay.gates, 1):
        hints.append(
            {
                "id": f"{ID_PREFIX}gate_{i}",
                "pos_m": [_r1(g.pos_m[0]), _r1(g.pos_m[1])],
                "floor": "ground",
                "sigma_m": GATE_SIGMA_M,
                "fixed": False,
                "slot": None,
                "note": "Green exit bar on the wiki layout diagram - not verified in game, not a candidate.",
                "facing_deg": g.facing_deg,
                "edge": g.edge,
            }
        )
    out["structures"] = keep_s + structs
    out["tile_slots"] = keep_t + slots
    out["exit_gate_hints"] = keep_g + hints
    if source is not None:
        have = {(s.get("url"), s.get("title")) for s in out.get("sources", [])}
        if (source.get("url"), source.get("title")) not in have:
            out["sources"] = [*out.get("sources", []), source]
    out["notes"] = _notes(data.get("notes"), lay, today)
    MapData.model_validate(out)
    return out


def describe_layout(lay: Layout) -> str:
    comp = f"; {lay.competitor.label} fits as well and gives the same places" if lay.competitor else ""
    if lay.tiebreak:
        comp += f"; {lay.tiebreak}"
    gates = ", ".join(f"{g.edge} wall at ({g.pos_m[0]:.0f},{g.pos_m[1]:.0f})" for g in lay.gates) or "none"
    left = f" Left out (unreadable): {'; '.join(lay.left_out)}." if lay.left_out else ""
    return (
        f"diagram registered to this frame by its outline ({lay.fit.label}, IoU {lay.fit.iou:.3f}, x/y scale "
        f"diff {lay.fit.aniso * 100:.1f}%{comp}); {lay.count('main_building')} main building (brown tile), "
        f"{lay.count('killer_shack')} killer shack (grey tile), {lay.count('tile')} maze tiles (teal) as tile_slots; "
        f"{lay.grid.describe()}; {len(lay.gates)} exit-gate bars as exit_gate_hints ({gates}).{left}"
    )


def _notes(prev: str | None, lay: Layout, today: str) -> str:
    text = (
        f"{NOTES_MARK} SOURCED: the official layout diagram (BHVR art, shown on the DBD Wiki; {lay.image} in the "
        f"owner's overlays folder, never committed). DERIVED by tools/extract_layout.py on {today} by image processing "
        f"(confidence {lay.confidence:.2f}, {lay.confidence_label}): {describe_layout(lay)} UNVERIFIED: the diagram is "
        f"ONE published arrangement and may predate a rework; maze-tile contents are random per trial; whether the "
        f"main building, the shack and the gate positions are the same in every trial cannot be known from a picture "
        f"(structures solid=false, fixed=false). Gate bars are hints only - they are NOT exit_gates candidates. "
        f"Nothing here was checked in game."
    )
    prev = prev or ""
    tail = ""
    if CALLOUT_MARK in prev:
        prev, rest = prev.split(CALLOUT_MARK, 1)
        tail = (CALLOUT_MARK + rest).strip()
    keep = prev.split(NOTES_MARK)[0].strip()
    return " ".join(x for x in (keep, " ".join(text.split()), tail) if x)


def callouts_boxes_metric(cimg: np.ndarray, px_to_m, width_m: float, height_m: float) -> np.ndarray:
    """Black lettered landmark boxes of a Hens' callouts image, warped into the metric raster."""
    a, b, _c, d, e, _f = px_to_m
    ppm_img = 1.0 / math.sqrt(abs(a * e - b * d))
    black = (cimg.max(axis=2) < 24).astype(np.uint8)
    thin = max(3, int(round(1.0 * ppm_img)) | 1)
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((thin, thin), np.uint8))  # drop the outline stroke
    big = max(5, int(round(2.5 * ppm_img)) | 1)
    black = cv2.morphologyEx(black, cv2.MORPH_CLOSE, np.ones((big, big), np.uint8))  # bridge the white letters
    black = fill_holes(black > 0).astype(np.uint8)
    k = max(5, int(round(4.0 * ppm_img)) | 1)
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0  # boxes only (>= 4 m)
    A = np.vstack([np.asarray(px_to_m, float).reshape(2, 3), [0, 0, 1]])
    return warp_to_metric(black, A, width_m, height_m, RASTER_PPM)


def landmark_boxes_for(data: dict, folder: Path) -> np.ndarray | None:
    ov = data.get("overlay") or {}
    if ".callouts." not in ov.get("image", ""):
        return None
    cimg = cv2.imread(str(folder / ov["image"]), cv2.IMREAD_COLOR)
    if cimg is None:
        return None
    return callouts_boxes_metric(cimg, ov["px_to_m"], data["width_m"], data["height_m"])


def official_image(folder: Path, map_id: str) -> Path | None:
    p = folder / f"{map_id}.official.png"
    return p if p.exists() else None


def run_map(data: dict, folder: Path) -> tuple[Layout, np.ndarray]:
    mid = data["id"]
    path = official_image(folder, mid)
    if path is None:
        raise FileNotFoundError(mid)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RefusalError(f"cannot decode {path.name}")
    boxes = landmark_boxes_for(data, folder)
    lay = extract(img, data["bounds_polygon_m"], data["width_m"], data["height_m"], mid, path.name, boxes)
    return lay, img


def main(argv: list[str] | None = None) -> int:
    from deadbymapper.config.paths import overlays_dir
    from fetch_overlays import load_manifest

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--overlays", help="overlay folder (default: the app's overlays folder; read only)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--write", action="store_true", help="update data/maps/**.json")
    ap.add_argument("--preview", help="folder for preview PNGs (contain the third-party image: never commit)")
    args = ap.parse_args(argv)
    folder = Path(args.overlays) if args.overlays else overlays_dir()
    manifest = load_manifest()
    today = dt.date.today().isoformat()
    multi = sorted(p.name for p in folder.glob("*.official_*.png"))
    for name in multi:
        print(f"SKIP {name}: multi-floor diagram (out of scope)")
    rc = 0
    for path in sorted(MAPS_DIR.rglob("*.json")):
        if path.name.startswith("_") or "_test" in path.parts:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        mid = data["id"]
        if args.only and mid not in args.only:
            continue
        if data["status"] != "partial" or not data.get("bounds_polygon_m"):
            if official_image(folder, mid):
                print(f"SKIP {mid}: status {data['status']} (only partial maps with an outline)")
            continue
        if len(data.get("floors", [])) != 1:
            print(f"SKIP {mid}: multi-floor map")
            continue
        try:
            lay, img = run_map(data, folder)
        except FileNotFoundError:
            continue
        except RefusalError as exc:
            print(f"REFUSE {mid}: {exc}")
            continue
        print(
            f"{mid:46} conf={lay.confidence:.2f} ({lay.confidence_label:6}) MB={lay.count('main_building')} "
            f"shack={lay.count('killer_shack')} tiles={lay.count('tile'):2d} gates={len(lay.gates)} "
            f"IoU={lay.fit.iou:.3f} {lay.fit.label} aniso={lay.fit.aniso * 100:.1f}%"
        )
        if args.report:
            print("    " + describe_layout(lay))
            print(
                "    gate bars: "
                + ", ".join(f"{g.edge} {g.length_m:.1f} m long, {g.dist_m:.1f} m off" for g in lay.gates)
            )
        if args.preview:
            from overlay_preview import render

            m = MapData.model_validate(apply_layout(data, lay, None, today))
            canvas = render(m, None, background=(img, tuple(lay.fit.px_to_m[:2].reshape(-1))))
            out = Path(args.preview)
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{mid}.layout.png"), canvas)
        if args.write:
            entry = next((e for e in manifest.for_map(mid) if e.variant == "official"), None)
            src = None
            if entry is not None:
                src = {
                    "title": f"{data['name']} - official layout diagram ({entry.url.rsplit('/', 1)[-1]}), BHVR art "
                    f"via the DBD Wiki",
                    "url": entry.page_url or entry.url,
                    "accessed": entry.fetched or today,
                }
            new = apply_layout(data, lay, src, today)
            path.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
