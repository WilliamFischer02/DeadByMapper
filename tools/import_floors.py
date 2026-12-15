"""Per-floor outlines, stairs, drops and exit-gate hints of multi-floor maps from the wiki's per-floor drawings.

Inputs (local files only, in the overlays folder - see tools/fetch_overlays.py): the DBD Wiki "Map Layout" drawing
of each floor, ``<map_id>.outline_lower.png`` / ``.outline_upper.png``. The wiki publishes each floor's area in
8 m tiles (also in its ``Module:Datatable``); some drawings mark stairs (green, or a black hatch), holes / drops
(red) and exit gates (yellow) with a legend.

What it writes, per map listed in ``SPECS`` (never a verified / synthetic map, never anything a person authored):
* ``floors[i].bounds_polygon_m`` / ``holes_m`` / ``size_tiles_reported`` / ``source`` (``verified: false``), all
  in ONE frame: the floors are registered to each other (how: per map, see ``SPECS`` and the notes paragraph);
* the map-level ``bounds_polygon_m`` / ``width_m`` / ``height_m`` = the FOOTPRINT (union of the floors), which is
  what the localizer, the map-layout learner and the pane read today;
* ``connectors[]`` ``floorplan_*``: stairs drawn on BOTH floors at the same place (after registration) and
  holes / drops (red) - only where the drawing shows them, never inferred;
* ``exit_gate_hints[]`` ``floorplan_gate_*`` for yellow bars on a floor's outer wall (hints, not candidates);
* ``overlay`` = the lowest floor's drawing (``calibrated: false``), ``sources``, ``status: partial``, and a notes
  paragraph after ``[floor import]`` (SOURCED / DERIVED / UNVERIFIED).
Entries whose id does not start with ``floorplan_`` are never touched. It REFUSES a map (writes nothing) when the
measured areas disagree with the published ones beyond the spec's tolerance or the floors cannot be registered.

    uv run python tools/import_floors.py --report [--only <id>] [--preview <scratch dir>]
    uv run python tools/import_floors.py --write

The preview PNGs contain the third-party drawings: look at them, never commit them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

os.environ.setdefault("OMP_NUM_THREADS", "2")
import cv2
import numpy as np

cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from deadbymapper.world.map_model import MapData  # noqa: E402

MAPS_DIR = ROOT / "data" / "maps"
TILE_M = 8.0
NOTES_MARK = "[floor import]"
PREFIX = "floorplan_"
SNAP_M = 0.5
BG_BGR = (0x69, 0x69, 0x69)  # the wiki drawings' background grey
# legend colours (BGR) of the wiki per-floor drawings
GREEN = ((0x37, 0x9D, 0x0E), (0x4C, 0xB1, 0x22))  # stairs (two greens are used)
RED = ((0x13, 0x0B, 0xDC),)  # holes / drops
YELLOW = ((0x00, 0xF2, 0xFF),)  # exit gates


@dataclass(frozen=True)
class FloorSrc:
    floor_id: str
    variant: str  # overlays file <map_id>.<variant>.png
    tiles: float  # published area of this floor (sqT)
    label: str  # the drawing's own floor caption
    area_tol: float | None = None  # overrides MapSpec.area_tol for this floor - only with a reason in MapSpec.note


@dataclass(frozen=True)
class MapSpec:
    floors: tuple[FloorSrc, ...]  # bottom to top
    scale: Literal["area_of_lowest", "nominal"]
    registration: Literal["same_canvas", "overlap"]
    area_tol: float  # max relative difference measured vs published area, every floor
    nominal_px_per_tile: float = 20.0
    note: str = ""


SPECS: dict[str, MapSpec] = {
    "silent_hill.midwich_elementary_school": MapSpec(
        floors=(
            FloorSrc("ground", "outline_lower", 64.0, "Ground/1st Floor"),
            FloorSrc("upper", "outline_upper", 49.5, "1st/2nd Floor", area_tol=0.07),
        ),
        scale="area_of_lowest",
        registration="same_canvas",
        area_tol=0.05,
        note=(
            "The wiki counts the upper drawing as 'Upper Floors' (plural, 49.5 sqT); its bottom-right staircase is "
            "drawn green and labelled '2nd/3rd Floor', i.e. it goes on to a level the drawing does not show "
            "separately - the measured upper area is about 5 % smaller than the published one, which is why its check "
            "allows 7 % (UNVERIFIED reading; the scale comes from the ground floor alone). "
            "That level has no outline and no floor entry here."
        ),
    ),
    "gideon_meat_plant.game": MapSpec(
        floors=(
            FloorSrc("ground", "outline_lower", 66.0, "Lower Floor"),
            FloorSrc("upper", "outline_upper", 76.0, "Upper Floor"),
        ),
        scale="area_of_lowest",
        registration="overlap",
        area_tol=0.03,
        note=(
            "The two drawings sit at different places on their canvases; they are registered by the best overlap "
            "of the two floors (a pure translation; the drawings share their 16 m block grid), checked by the green "
            "stairs drawn on both floors."
        ),
    ),
}


# --------------------------------------------------------------------------- pure geometry
def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def straighten(pts: np.ndarray, tan_max: float = 0.1) -> np.ndarray:
    out = pts.astype(float).copy()
    n = len(out)
    for i in range(n):
        j = (i + 1) % n
        dx, dy = out[j] - out[i]
        if abs(dx) <= tan_max * abs(dy):
            out[i, 0] = out[j, 0] = (out[i, 0] + out[j, 0]) / 2
        elif abs(dy) <= tan_max * abs(dx):
            out[i, 1] = out[j, 1] = (out[i, 1] + out[j, 1]) / 2
    return out


def simplify(pts: np.ndarray) -> np.ndarray:
    """Drop repeated and collinear vertices."""
    out: list[tuple[float, float]] = []
    for p in pts.tolist():
        if not out or abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9:
            out.append((p[0], p[1]))
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            a, b, c = out[i - 1], out[i], out[(i + 1) % len(out)]
            if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) < 1e-9:
                out.pop(i)
                changed = True
                break
    return np.asarray(out, dtype=float)


def snap(pts: np.ndarray, step: float = SNAP_M) -> np.ndarray:
    return simplify(np.round(straighten(pts) / step) * step)


def outward_heading(poly: np.ndarray, p: np.ndarray) -> tuple[float, str]:
    """Outward normal (deg, 0 = map up, clockwise) of the polygon edge nearest to ``p`` + a compass edge name."""
    best = (1e18, 0.0, 0.0)
    n = len(poly)
    ccw_screen = signed_area(poly) > 0  # +y is DOWN: positive shoelace = clockwise as displayed
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        d = b - a
        L2 = float(d @ d)
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((p - a) @ d) / L2))
        dist = float(np.hypot(*(a + t * d - p)))
        if dist < best[0]:
            # for a polygon clockwise on screen the outward normal of edge d is (d_y, -d_x)
            nx, ny = (d[1], -d[0]) if ccw_screen else (-d[1], d[0])
            best = (dist, float(nx), float(ny))
    _, nx, ny = best
    hdg = math.degrees(math.atan2(nx, -ny)) % 360.0
    edge = ("north", "east", "south", "west")[int(((hdg + 45.0) % 360.0) // 90.0)]
    return round(hdg, 1), edge


# --------------------------------------------------------------------------- drawing analysis
def _colour_mask(img: np.ndarray, colours: tuple[tuple[int, int, int], ...], tol: int = 12) -> np.ndarray:
    m = np.zeros(img.shape[:2], bool)
    for c in colours:
        m |= np.abs(img.astype(int) - np.array(c)).sum(axis=2) <= tol
    return m


def _blobs(mask: np.ndarray, min_area: int, close: int = 5) -> list[tuple[int, int, int, int, int]]:
    """Components of ``mask`` after closing gaps up to ``close`` px (the symbols are hatched: stripes)."""
    m = mask.astype(np.uint8)
    if close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    num, _lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return [tuple(int(v) for v in st[i, :5]) for i in range(1, num) if st[i, 4] >= min_area]


def _comb(b: np.ndarray, min_periods: int = 6) -> np.ndarray:
    """Pixels of row-wise regular stripes (a stair hatch: 1-4 px dark / light runs, >= ``min_periods``)."""
    out = np.zeros_like(b)
    for y in range(b.shape[0]):
        edges = np.flatnonzero(np.diff(b[y].astype(np.int8))) + 1
        if len(edges) < 2 * min_periods:
            continue
        ok = np.diff(edges) <= 4
        i = 0
        while i < len(ok):
            if ok[i]:
                j = i
                while j < len(ok) and ok[j]:
                    j += 1
                if j - i >= 2 * min_periods - 1:
                    out[y, edges[i] : edges[j]] = 1
                i = j
            else:
                i += 1
    return out


@dataclass
class Drawing:
    region: np.ndarray  # bool, the floor (holes cut out)
    outer_px: np.ndarray  # outer outline (wall centre line), px
    holes_px: list[np.ndarray]
    bbox: tuple[int, int, int, int]
    stairs: list[tuple[int, int, int, int, int]]  # x, y, w, h, area (px)
    stair_kinds: list[str]
    reds: list[tuple[int, int, int, int, int]]
    yellows: list[tuple[int, int, int, int, int]]


def analyse(img: np.ndarray, min_hole_px: int = 200) -> Drawing:
    nonbg = np.abs(img.astype(int) - np.array(BG_BGR)).sum(axis=2) > 12
    num, lab, st, _ = cv2.connectedComponentsWithStats(nonbg.astype(np.uint8), connectivity=4)
    if num < 2:
        raise ValueError("no drawing found")
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (lab == k).astype(np.uint8)
    cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = max((c for c, h in zip(cnts, hier[0], strict=True) if h[3] < 0), key=cv2.contourArea)
    holes = [c for c, h in zip(cnts, hier[0], strict=True) if h[3] >= 0 and cv2.contourArea(c) >= min_hole_px]
    region = np.zeros_like(comp)
    cv2.drawContours(region, [outer], -1, 1, cv2.FILLED)
    for h in holes:
        cv2.drawContours(region, [h], -1, 0, cv2.FILLED)
    # the walls are ~2 px dark lines: the outline runs along their centre (half a line in from the outer edge)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [outer], -1, 1, cv2.FILLED)
    filled = cv2.erode(filled, np.ones((3, 3), np.uint8))
    oc, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer_px = cv2.approxPolyDP(max(oc, key=cv2.contourArea), 1.5, True).reshape(-1, 2).astype(float)
    holes_px = []
    for h in holes:
        hm = np.zeros_like(comp)
        cv2.drawContours(hm, [h], -1, 1, cv2.FILLED)
        hm = cv2.dilate(hm, np.ones((3, 3), np.uint8))
        hc, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        holes_px.append(cv2.approxPolyDP(max(hc, key=cv2.contourArea), 1.5, True).reshape(-1, 2).astype(float))
    near = cv2.dilate(region, np.ones((9, 9), np.uint8)).astype(bool)  # legend swatches lie outside the drawing
    green = _colour_mask(img, GREEN) & near
    dark = img.max(axis=2) < 80
    hatch = (_comb(dark) | _comb(dark.T).T).astype(np.uint8)
    hatch = cv2.morphologyEx(hatch, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & near
    stairs, kinds = [], []
    for b in _blobs(green, 40):
        stairs.append(b)
        kinds.append("green")
    for b in _blobs(hatch, 150, close=1):
        if b[2] >= 20 and b[3] >= 20:  # text lines also make stripes, but never a 20 x 20 px block
            stairs.append(b)
            kinds.append("hatch")
    reds = _blobs(_colour_mask(img, RED) & near, 20)
    yellows = _blobs(_colour_mask(img, YELLOW) & near, 15)
    x, y, w, h = cv2.boundingRect(outer)
    return Drawing(region.astype(bool), outer_px, holes_px, (x, y, w, h), stairs, kinds, reds, yellows)


def _centre(b: tuple[int, int, int, int, int]) -> np.ndarray:
    return np.array([b[0] + b[2] / 2.0, b[1] + b[3] / 2.0])


def _overlap(a: tuple[int, ...], b: tuple[int, ...], ta: np.ndarray, tb: np.ndarray, pad: float) -> bool:
    ax0, ay0 = a[0] + ta[0] - pad, a[1] + ta[1] - pad
    bx0, by0 = b[0] + tb[0] - pad, b[1] + tb[1] - pad
    return (
        ax0 < bx0 + b[2] + 2 * pad
        and bx0 < ax0 + a[2] + 2 * pad
        and ay0 < by0 + b[3] + 2 * pad
        and by0 < ay0 + a[3] + 2 * pad
    )


def register_overlap(lo: Drawing, up: Drawing, search_px: int = 60) -> tuple[np.ndarray, float, float]:
    """Integer translation t (px) with ``p_lower = p_upper + t`` that maximises the IoU of the two floors' regions.
    Returns (t, best IoU, best IoU of a translation more than 8 px away - the runner-up)."""
    a = lo.region.astype(np.float32)
    ys, xs = np.nonzero(up.region)
    y0, x0 = int(ys.min()), int(xs.min())
    tpl = up.region[y0 : int(ys.max()) + 1, x0 : int(xs.max()) + 1].astype(np.float32)
    pad = search_px + max(tpl.shape)
    big = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    inter = cv2.matchTemplate(big, tpl, cv2.TM_CCORR)  # = overlap in px for every placement
    iou = inter / (a.sum() + tpl.sum() - inter)
    # placement (u, v) of the template's top-left in ``big`` -> translation of the upper drawing
    tx = np.arange(iou.shape[1]) - pad - x0
    ty = np.arange(iou.shape[0]) - pad - y0
    keep = (np.abs(ty)[:, None] <= search_px) & (np.abs(tx)[None, :] <= search_px)
    iou = np.where(keep, iou, -1.0)
    v, u = np.unravel_index(int(np.argmax(iou)), iou.shape)
    best = float(iou[v, u])
    far = (np.abs(ty - ty[v])[:, None] > 8) | (np.abs(tx - tx[u])[None, :] > 8)
    runner = float(np.where(far, iou, -1.0).max())
    return np.array([float(tx[u]), float(ty[v])]), best, runner


def stairs_agreeing(lo: Drawing, up: Drawing, t: np.ndarray, tol_px: float) -> int:
    """How many upper-floor stair symbols lie within ``tol_px`` of a lower-floor one after the shift ``t``."""
    cl = [_centre(b) for b in lo.stairs]
    return sum(1 for b in up.stairs if cl and min(float(np.hypot(*(x - (_centre(b) + t)))) for x in cl) <= tol_px)


# --------------------------------------------------------------------------- per map
@dataclass
class FloorOut:
    floor_id: str
    poly_m: np.ndarray
    holes_m: list[np.ndarray]
    tiles_published: float
    tiles_measured: float
    source_note: str


@dataclass
class Import:
    map_id: str
    floors: list[FloorOut]
    footprint: np.ndarray
    width_m: float
    height_m: float
    connectors: list[dict]
    gate_hints: list[dict]
    overlay_variant: str
    overlay_px_to_m: tuple[float, ...]
    method: str
    checks: list[str] = field(default_factory=list)


def union_polygon(polys: list[np.ndarray], ppm: float = 4.0) -> np.ndarray:
    """Union of polygons (metres) via a raster at ``ppm`` px/m; refuses floors that do not touch."""
    W = max(float(p[:, 0].max()) for p in polys) + 2
    H = max(float(p[:, 1].max()) for p in polys) + 2
    m = np.zeros((int(H * ppm) + 1, int(W * ppm) + 1), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p * ppm).astype(np.int32)], 1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(cnts) != 1:
        raise ValueError(f"the floors do not form one footprint ({len(cnts)} pieces)")
    c = cv2.approxPolyDP(cnts[0], 1.0, True).reshape(-1, 2).astype(float)
    # pixel-boundary contour -> metres; cv2 contours run on the last inside pixel: add one pixel on the far sides
    c = c / ppm
    xs, ys = c[:, 0], c[:, 1]
    c[:, 0] = np.where(xs > (xs.min() + xs.max()) / 2, xs + 1 / ppm, xs)
    c[:, 1] = np.where(ys > (ys.min() + ys.max()) / 2, ys + 1 / ppm, ys)
    return snap(c)


def build(map_id: str, spec: MapSpec, folder: Path) -> Import:
    imgs, draws = [], []
    for fs in spec.floors:
        p = folder / f"{map_id}.{fs.variant}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        imgs.append(img)
        draws.append(analyse(img))
    checks: list[str] = []
    # ---- registration: translation of every floor into the lowest floor's pixels
    trans = [np.zeros(2)]
    if spec.registration == "same_canvas":
        b0 = draws[0].bbox
        for i, d in enumerate(draws[1:], 1):
            if max(abs(u - v) for u, v in zip(d.bbox, b0, strict=True)) > 1:
                raise ValueError(f"floor {spec.floors[i].floor_id}: outer wall at {d.bbox}, lowest floor at {b0}")
            shared = sum(1 for a in draws[0].stairs for b in d.stairs if _overlap(a, b, np.zeros(2), np.zeros(2), 0.0))
            if shared < 1:
                raise ValueError(f"floor {spec.floors[i].floor_id}: no staircase on top of one below")
            trans.append(np.zeros(2))
            checks.append(
                f"{spec.floors[i].floor_id}: same canvas - outer wall at the same pixels as the lowest floor "
                f"(bbox {d.bbox}), {shared} staircase(s) drawn at the same place on both"
            )
    else:
        for i, d in enumerate(draws[1:], 1):
            t, iou, runner = register_overlap(draws[0], d)
            tol = 2.5 * spec.nominal_px_per_tile / TILE_M  # 2.5 m: a flight's two ends are not drawn on one spot
            n = stairs_agreeing(draws[0], d, t, tol)
            if iou - runner < 0.05 or n < 3:
                raise ValueError(
                    f"floor {spec.floors[i].floor_id}: registration not settled (IoU {iou:.2f} vs runner-up "
                    f"{runner:.2f}, {n} stairs agree)"
                )
            trans.append(t)
            checks.append(
                f"{spec.floors[i].floor_id}: shifted ({t[0]:+.0f}, {t[1]:+.0f}) px onto the lowest floor by the best "
                f"overlap of the two floors (IoU {iou:.2f}, runner-up {runner:.2f}); {n} of {len(d.stairs)} stair "
                f"symbols then lie within 2.5 m of a stair symbol on the floor below"
            )
    # ---- scale
    areas_px = [polygon_area(d.outer_px) - sum(polygon_area(h) for h in d.holes_px) for d in draws]
    if spec.scale == "area_of_lowest":
        ppt = math.sqrt(areas_px[0] / spec.floors[0].tiles)
        how = f"{ppt:.2f} px per 8 m tile from the lowest floor's published area ({spec.floors[0].tiles:g} sqT)"
        if spec.registration == "overlap":  # these drawings follow the wiki's usual 20 px per tile
            checks.append(
                f"scale {ppt:.2f} px/tile vs the wiki's nominal {spec.nominal_px_per_tile:g} "
                f"({(ppt / spec.nominal_px_per_tile - 1) * 100:+.1f} %)"
            )
    else:
        ppt = spec.nominal_px_per_tile
        how = f"the wiki drawings' nominal {ppt:g} px per 8 m tile"
    ppm = ppt / TILE_M
    measured = [a / ppt**2 for a in areas_px]
    for fs, mt in zip(spec.floors, measured, strict=True):
        rel = (mt - fs.tiles) / fs.tiles
        checks.append(f"{fs.floor_id}: measured {mt:.1f} sqT vs published {fs.tiles:g} sqT ({rel * 100:+.1f} %)")
        tol = fs.area_tol if fs.area_tol is not None else spec.area_tol
        if abs(rel) > tol:
            raise ValueError(f"floor {fs.floor_id}: area {mt:.1f} sqT vs published {fs.tiles:g} (> {tol:.0%})")
    # ---- metric frame: origin at the top-left of all floors together
    allpx = np.vstack([d.outer_px + t for d, t in zip(draws, trans, strict=True)])
    o = allpx.min(axis=0)

    def to_m(px: np.ndarray, t: np.ndarray) -> np.ndarray:
        return (px + t - o) / ppm

    floors: list[FloorOut] = []
    for fs, d, t, mt in zip(spec.floors, draws, trans, measured, strict=True):
        poly = snap(to_m(d.outer_px, t))
        holes = [snap(to_m(h, t)) for h in d.holes_px]
        floors.append(FloorOut(fs.floor_id, poly, [h for h in holes if len(h) >= 3], fs.tiles, mt, fs.label))
    foot = union_polygon([f.poly_m for f in floors])
    fx0, fy0 = foot.min(axis=0)
    shift = np.array([fx0, fy0])
    foot = foot - shift
    for f in floors:
        f.poly_m = f.poly_m - shift
        f.holes_m = [h - shift for h in f.holes_m]
    W, H = float(foot[:, 0].max()), float(foot[:, 1].max())

    def px_m(b: tuple[int, ...], i: int) -> np.ndarray:
        return np.round((to_m(_centre(b), trans[i]) - shift) * 2) / 2 + 0.0  # no -0.0 in the JSON

    def box_m(b: tuple[int, ...], i: int) -> list[list[float]]:
        x0, y0 = to_m(np.array([b[0], b[1]], float), trans[i]) - shift
        x1, y1 = to_m(np.array([b[0] + b[2], b[1] + b[3]], float), trans[i]) - shift
        r = [round(float(v) * 2) / 2 for v in (x0, y0, x1, y1)]
        return [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]

    # ---- connectors: stairs drawn on both of two adjacent floors at the same place
    conns: list[dict] = []
    pad_px = 2.0 * ppm  # 2 m
    for i in range(len(draws) - 1):
        lo, up = draws[i], draws[i + 1]
        used: set[int] = set()
        for a in lo.stairs:
            for j, b in enumerate(up.stairs):
                if j in used or not _overlap(a, b, trans[i], trans[i + 1], pad_px):
                    continue
                used.add(j)
                kinds = f"{lo.stair_kinds[lo.stairs.index(a)]} / {up.stair_kinds[j]}"
                conns.append(
                    {
                        "kind": "stairs",
                        "lower": {
                            "floor": spec.floors[i].floor_id,
                            "pos_m": px_m(a, i).tolist(),
                            "polygon_m": box_m(a, i),
                        },
                        "upper": {
                            "floor": spec.floors[i + 1].floor_id,
                            "pos_m": px_m(b, i + 1).tolist(),
                            "polygon_m": box_m(b, i + 1),
                        },
                        "direction": "both",
                        "sigma_m": 2.0,
                        "note": f"drawn on both floors at the same place ({kinds} symbol)",
                    }
                )
                break
        # holes / drops: red marks, one-way down; drawn on either floor, the other end straight below / above
        seen: list[np.ndarray] = []
        for fl, d in ((i + 1, up), (i, lo)):
            for b in d.reds:
                c = px_m(b, fl)
                if any(float(np.hypot(*(c - s))) < 3.0 for s in seen):
                    continue
                seen.append(c)
                lower_poly, upper_poly = floors[i].poly_m, floors[i + 1].poly_m
                if not (_inside(c, lower_poly, 1.0) and _inside(c, upper_poly, 1.0)):
                    checks.append(
                        f"red mark at {c.tolist()} on {spec.floors[fl].floor_id} is not over both floors - no connector"
                    )
                    continue
                end = {"pos_m": c.tolist()}
                conns.append(
                    {
                        "kind": "drop",
                        "lower": {"floor": spec.floors[i].floor_id, **end},
                        "upper": {"floor": spec.floors[i + 1].floor_id, **end, "polygon_m": box_m(b, fl)},
                        "direction": "down",
                        "sigma_m": 3.0,
                        "note": (
                            f"red 'hole / drop' mark drawn on the {spec.floors[fl].label.lower()}; "
                            f"the landing is taken straight below (UNVERIFIED: a ledge drop may land a few metres away)"
                        ),
                    }
                )
    for k, c in enumerate(conns, 1):
        c["id"] = f"{PREFIX}{c['kind']}_{k}"
    # unmatched stairs are reported, never turned into connectors
    # ---- exit-gate hints: yellow bars on a floor's outer wall
    gates: list[dict] = []
    for i, d in enumerate(draws):
        for b in d.yellows:
            c = px_m(b, i)
            hdg, edge = outward_heading(floors[i].poly_m, c)
            gates.append(
                {
                    "id": f"{PREFIX}gate_{len(gates) + 1}",
                    "pos_m": c.tolist(),
                    "floor": spec.floors[i].floor_id,
                    "sigma_m": 3.0,
                    "facing_deg": hdg,
                    "edge": edge,
                    "note": f"yellow exit-gate bar on the wiki drawing ({spec.floors[i].label}); not verified in game",
                }
            )
    n_st = [len(d.stairs) for d in draws]
    checks.append(f"stair symbols per floor {n_st}; {sum(c['kind'] == 'stairs' for c in conns)} drawn on both floors")
    # overlay: the lowest floor's drawing, px -> m
    a = 1.0 / ppm
    c0 = (trans[0] - o) / ppm - shift
    aff = (a, 0.0, float(c0[0]), 0.0, a, float(c0[1]))
    return Import(
        map_id, floors, foot, W, H, conns, gates, spec.floors[0].variant, aff,
        f"{how}; registration '{spec.registration}'", checks,
    )  # fmt: skip


def _inside(pt: np.ndarray, poly: np.ndarray, tol: float) -> bool:
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(c, (float(pt[0]), float(pt[1])), True) >= -tol


# --------------------------------------------------------------------------- JSON update
def _pts(a: np.ndarray) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in a.tolist()]


def apply_import(data: dict, imp: Import, spec: MapSpec, sources: list[dict], attribution: str, today: str) -> dict:
    if data["status"] in ("verified", "synthetic"):
        raise ValueError(f"{imp.map_id}: status {data['status']} is never touched")
    out = dict(data)
    by_id = {f["id"]: f for f in data.get("floors", [])}
    floors = []
    for f in data.get("floors", []):
        floors.append(dict(f))
    for fo in imp.floors:
        if fo.floor_id not in by_id:
            raise ValueError(f"{imp.map_id}: floor {fo.floor_id!r} is not in the map file")
        f = next(x for x in floors if x["id"] == fo.floor_id)
        if f.get("verified"):
            continue  # an in-game checked floor is never overwritten
        f["bounds_polygon_m"] = _pts(fo.poly_m)
        f["holes_m"] = [_pts(h) for h in fo.holes_m]
        f["size_tiles_reported"] = fo.tiles_published
        f["source"] = (
            f"DBD Wiki Map Layout drawing '{fo.source_note}' ({fo.tiles_published:g} sqT published, "
            f"{fo.tiles_measured:.1f} measured); tools/import_floors.py {today}"
        )
        f["verified"] = False
    out["floors"] = floors
    out["status"] = "partial"
    out["width_m"] = imp.width_m
    out["height_m"] = imp.height_m
    out["bounds_polygon_m"] = _pts(imp.footprint)
    out["size_tiles_reported"] = sum(f.tiles for f in spec.floors)
    keep_c = [c for c in data.get("connectors", []) if not str(c.get("id", "")).startswith(PREFIX)]
    src = f"DBD Wiki per-floor Map Layout drawings ({attribution})"
    out["connectors"] = keep_c + [{**c, "source": src, "verified": False} for c in imp.connectors]
    keep_g = [g for g in data.get("exit_gate_hints", []) if not str(g.get("id", "")).startswith(PREFIX)]
    out["exit_gate_hints"] = keep_g + imp.gate_hints
    if not (data.get("overlay") or {}).get("calibrated"):
        out["overlay"] = {
            "image": f"{imp.map_id}.{imp.overlay_variant}.png",
            "px_to_m": [round(v, 6) for v in imp.overlay_px_to_m],
            "opacity": 0.85,
            "calibrated": False,
            "source": attribution,
        }
    have = {s.get("url") for s in data.get("sources", [])}
    out["sources"] = [*data.get("sources", []), *[s for s in sources if s.get("url") not in have]]
    para = (
        f"{NOTES_MARK} SOURCED: one DBD Wiki Map Layout drawing per floor and each floor's published area "
        f"({', '.join(f'{f.floor_id} {f.tiles:g} sqT' for f in spec.floors)}; wiki Module:Datatable agrees). "
        f"DERIVED by image processing (tools/import_floors.py, {today}): each floor's outline (wall centre line) and "
        f"holes, scale = {imp.method}; " + "; ".join(imp.checks) + f". {spec.note} "
        f"The map-level bounds are the FOOTPRINT (union of the floors, {imp.width_m:g} x {imp.height_m:g} m): what "
        f"the localizer reads; it does not know floors yet. Connectors only where the drawings show them; exit "
        f"gates are hints, not candidates. UNVERIFIED: nothing here was checked in game; orientation is the "
        f"drawing's as published. No generator / hook / hatch spots (learned from play)."
    )
    prev = (data.get("notes") or "").split(NOTES_MARK)[0].strip()
    out["notes"] = " ".join(x for x in (prev, " ".join(para.split())) if x)
    MapData.model_validate(out)
    return out


# --------------------------------------------------------------------------- preview (scratch only)
def preview(imp: Import, folder: Path, spec: MapSpec, out_dir: Path, ppm_out: float = 6.0) -> list[Path]:
    """One PNG per floor: the floor's drawing warped into the metric frame, footprint (grey), floor outline (red),
    holes (orange), stairs (green), drops (magenta), gate hints (yellow), an 8 m grid. Third-party pixels inside."""
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = int(imp.width_m * ppm_out) + 40, int(imp.height_m * ppm_out) + 40
    paths = []
    for fo, fs in zip(imp.floors, spec.floors, strict=True):
        img = cv2.imread(str(folder / f"{imp.map_id}.{fs.variant}.png"), cv2.IMREAD_COLOR)
        canvas = np.full((H, W, 3), 30, np.uint8)
        # register the drawing by its outline: fit px -> m with the analysed outline's bbox
        d = analyse(img)
        bx = d.outer_px.min(axis=0)
        sx = (d.outer_px[:, 0].max() - bx[0]) / max(1e-6, float(np.ptp(fo.poly_m[:, 0])))
        m0 = fo.poly_m.min(axis=0)
        A = np.array([[ppm_out / sx, 0, 20 + m0[0] * ppm_out - bx[0] * ppm_out / sx],
                      [0, ppm_out / sx, 20 + m0[1] * ppm_out - bx[1] * ppm_out / sx]])  # fmt: skip
        warped = cv2.warpAffine(img, A, (W, H))
        canvas = cv2.addWeighted(canvas, 0.4, warped, 0.6, 0)
        for gx in np.arange(0, imp.width_m + 0.1, TILE_M):
            cv2.line(canvas, (int(20 + gx * ppm_out), 20), (int(20 + gx * ppm_out), H - 20), (70, 70, 70), 1)
        for gy in np.arange(0, imp.height_m + 0.1, TILE_M):
            cv2.line(canvas, (20, int(20 + gy * ppm_out)), (W - 20, int(20 + gy * ppm_out)), (70, 70, 70), 1)

        def P(a: np.ndarray) -> np.ndarray:
            return np.round(np.asarray(a) * ppm_out + 20).astype(np.int32)

        cv2.polylines(canvas, [P(imp.footprint)], True, (160, 160, 160), 1)
        cv2.polylines(canvas, [P(fo.poly_m)], True, (0, 0, 255), 2)
        for h in fo.holes_m:
            cv2.polylines(canvas, [P(h)], True, (0, 140, 255), 2)
        for c in imp.connectors:
            for end in (c["lower"], c["upper"]):
                if end["floor"] != fo.floor_id:
                    continue
                col = (0, 200, 0) if c["kind"] == "stairs" else (255, 0, 255)
                if end.get("polygon_m"):
                    cv2.polylines(canvas, [P(end["polygon_m"])], True, col, 2)
                cv2.circle(canvas, tuple(P(end["pos_m"])), 4, col, -1)
        for g in imp.gate_hints:
            if g["floor"] == fo.floor_id:
                cv2.circle(canvas, tuple(P(g["pos_m"])), 6, (0, 255, 255), 2)
        p = out_dir / f"{imp.map_id}.{fo.floor_id}.png"
        cv2.imwrite(str(p), canvas)
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    from deadbymapper.config.paths import overlays_dir
    from fetch_overlays import MANIFEST, load_manifest, save_manifest

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--overlays", help="overlay folder (default: the app's overlays folder)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--write", action="store_true", help="update data/maps/**.json")
    ap.add_argument("--preview", help="write per-floor preview PNGs here (scratch folder, never the repo)")
    args = ap.parse_args(argv)
    folder = Path(args.overlays) if args.overlays else overlays_dir()
    manifest = load_manifest()
    today = dt.date.today().isoformat()
    rc = 0
    primaries: dict[str, str] = {}
    for map_id, spec in SPECS.items():
        if args.only and map_id not in args.only:
            continue
        path = MAPS_DIR / map_id.split(".")[0] / f"{map_id.split('.')[1]}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            imp = build(map_id, spec, folder)
        except FileNotFoundError as exc:
            print(f"SKIP {map_id}: {Path(str(exc)).name} is not in the overlays folder (tools/fetch_overlays.py)")
            continue
        except ValueError as exc:
            print(f"REFUSED {map_id}: {exc}")
            rc = 1
            continue
        if args.report or not args.write:
            print(f"{map_id}: footprint {imp.width_m:g} x {imp.height_m:g} m, {imp.method}")
            for fo in imp.floors:
                print(
                    f"   {fo.floor_id}: {len(fo.poly_m)} vertices, {len(fo.holes_m)} holes, {fo.tiles_measured:.1f} sqT"
                )
            for c in imp.connectors:
                lo_e, up_e = c["lower"], c["upper"]
                print(f"   {c['id']}: {c['kind']} {lo_e['floor']}{lo_e['pos_m']} <-> {up_e['floor']}{up_e['pos_m']}")
            for g in imp.gate_hints:
                print(f"   {g['id']}: {g['floor']} {g['pos_m']} facing {g['facing_deg']} ({g['edge']})")
            for ck in imp.checks:
                print(f"   - {ck}")
        if args.preview:
            for p in preview(imp, folder, spec, Path(args.preview)):
                print(f"   preview {p}")
        if args.write:
            entries = {e.variant: e for e in manifest.for_map(map_id)}
            srcs, authors = [], []
            for fs in spec.floors:
                e = entries.get(fs.variant)
                if e is not None and all(s["url"] != e.page_url for s in srcs):
                    srcs.append({"title": e.title or e.variant, "url": e.page_url, "accessed": e.fetched or today})
                if e is not None and e.author and e.author not in authors:
                    authors.append(e.author)
            srcs.append(
                {
                    "title": "Dead by Daylight Wiki - Module:Datatable (per-floor map sizes)",
                    "url": "https://deadbydaylight.wiki.gg/wiki/Module:Datatable",
                    "accessed": today,
                }
            )
            attribution = "; ".join(authors) or "DBD Wiki contributors (CC BY-NC-SA)"
            new = apply_import(data, imp, spec, srcs, attribution, today)
            path.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(ROOT)}")
            primaries[map_id] = spec.floors[0].variant
    if primaries:  # the overlay is the lowest floor's drawing: mark it the map's primary manifest entry
        raw = manifest.raw
        for mid, variant in primaries.items():
            for it in raw["maps"].get(mid, []):
                it["primary"] = it["variant"] == variant
        save_manifest(MANIFEST, raw)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
