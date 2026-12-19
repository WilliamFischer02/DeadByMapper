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
PURPLE = ((0x8D, 0x3F, 0x8D),)  # RPD drawings: basement stairs
# Hens' "no numbers" rasters (hens333.com, variant ``tiles``): 100 px per 8 m tile, a 20 px black outer line and a
# 20 px light wall line, the floor 40 px in (exact on all 38 outdoor maps whose wiki area is known, 2026-12-19)
HENS_VARIANT = "tiles"
HENS_PX_PER_TILE = 100.0
HENS_FRAME_PX = 20  # width of the outer black line and of the light wall line
HENS_FRAME_TOL_PX = 3
HENS_FIT_PPM = 2.0  # comparison grid of the raster fit (px per metre)
HENS_SCALE_NOTE = (
    "Hens' drawing convention (100 px per 8 m tile, 20 px wall strokes) was checked on 2026-12-19: exact on all 38 "
    "outdoor maps that also have a wiki area (raster width = 100 px x tiles + 80); on The Game, the one indoor map "
    "whose wiki area and Hens plan agree in shape, Hens' diamond measured 40 px inside its outer edge (the rule used "
    "here) is 64.0 m on a side, the wiki's lower floor 8 x 8 tiles = 64 m; on Midwich Elementary School Hens' plan is "
    "101 x 94 m against the wiki-area 64 x 64 m, and the owner's dead-reckoned routes (pieces 78 x 75, 92 x 74, "
    "70 x 55 m between carries, three trials) support Hens, not the wiki. So the "
    "scale is a convention read off a drawing, not a published measurement: SCALE UNVERIFIED until a timed run in "
    "game (docs/research/2026-12-14/6_floors.md 4.4)."
)


Colour = tuple[int, int, int]  # BGR


@dataclass(frozen=True)
class FloorSrc:
    floor_id: str
    variant: str  # overlays file <map_id>.<variant>.png
    tiles: float | None  # published area of this floor (sqT); None = not published (no area check)
    label: str  # the drawing's own floor caption
    area_tol: float | None = None  # overrides MapSpec.area_tol for this floor - only with a reason in MapSpec.note
    # colours (BGR) of this floor's walkable area on the drawing; None = the drawing's largest non-background
    # component (Midwich, The Game). Needed where the drawing also shows CLOSED parts (RPD: red) or two floors
    # in one picture (The Underground Complex: the upper floor in green).
    colours: tuple[Colour, ...] | None = None
    # (x, y, w, h) px boxes drawn OVER this floor (a legend box) that hide what is under them: painted as floor
    # before the analysis - never a wrong exclusion (what they hide is unknown; the notes say so)
    fill_px: tuple[tuple[int, int, int, int], ...] = ()


@dataclass(frozen=True)
class MapSpec:
    floors: tuple[FloorSrc, ...]  # bottom to top
    # area_of_lowest: the lowest floor's published area; nominal: the wiki's 20 px per tile; hens_raster: the
    # lowest floor fitted to Hens' "no numbers" raster of the same map, read at its 100 px per 8 m tile
    scale: Literal["area_of_lowest", "nominal", "hens_raster", "canvas_of"]
    # same_canvas: outer walls at the same pixels + a staircase on both; same_canvas_stairs: floors of different
    # shape drawn on one canvas, proved by >= 2 staircases drawn at the same pixels on both; overlap: best shift;
    # one_drawing: every floor is a colour class of ONE picture
    registration: Literal["same_canvas", "overlap", "same_canvas_stairs", "one_drawing"]
    area_tol: float  # max relative difference measured vs published area, every floor that has one
    nominal_px_per_tile: float = 20.0
    note: str = ""
    green_stairs: bool = True  # green = stairs (Midwich, The Game); False where green means doorways (RPD)
    red_drops: bool = True  # red = hole / drop; False where red means closed / blocked (RPD)
    drop_colours: tuple[Colour, ...] = RED  # the drawing's hole / drop colour
    purple_basement: bool = False  # purple stair symbols lead to a level not drawn: reported, never connectors
    hens_turns: tuple[int, ...] = tuple(
        range(8)
    )  # dihedral transforms tried for the raster fit (k % 4 turns, k >= 4 mirror)
    hens_min_iou: float = 0.85
    hens_xy_tol: float = 0.04  # max disagreement of the x and y scales of the raster fit
    hens_min_margin: float = 0.05  # best turn must beat every other tried turn by this IoU
    # scale "canvas_of": the mean metres-per-px of these maps (their lowest drawings must show the same building at
    # the same pixels: checked on the stair hatches)
    canvas_of: tuple[str, ...] = ()
    min_stair_px: tuple[int, int] = (20, 20)  # (shorter, longer) side of a black stair hatch on the drawing
    hatch_colours: tuple[Colour, ...] | None = None  # stripe colour of a stair hatch (None = dark / black)
    hatch_open: int = 0  # > 0: open the stripe mask with this kernel first (drops text that also makes stripes)
    stair_pad_m: float = (
        2.0  # two stair symbols on adjacent floors are one staircase if their boxes, grown by this, overlap
    )


FLOOR_FILL: Colour = (0xB8, 0xB8, 0xB8)
# RPD drawings (wiki): walkable = blue-grey rooms, periwinkle outdoor areas, doorway marks (orange existing, green
# added, yellow exit gate, purple basement stairs), brown walkway; red = closed parts / blocked doorways (never floor)
RPD_FLOOR: tuple[Colour, ...] = (
    (0x98, 0x78, 0x5A),
    (0xD1, 0x8F, 0x76),
    (0x33, 0x99, 0xCC),
    (0x40, 0xFF, 0x00),
    (0x00, 0xF2, 0xFF),
    (0x8D, 0x3F, 0x8D),
    (
        0x57,
        0x7A,
        0xB9,
    ),  # brown "Library Walkway" (full station only): a level above the upper floor, kept in its outline
)
RPD_LEGEND_PX = (354, 380, 207, 57)  # the doorway legend, drawn over the south-east street of the lower floor
RPD_NOTE = (
    "The wiki draws both floors on one 650 x 550 canvas (the title and the staircases at the same pixels) and "
    "colours the parts that are CLOSED on this map red; only the blue / periwinkle parts are floor here. Green marks "
    "are doorways added in DbD (not stairs), red marks blocked doorways (not drops); purple stairs go to the "
    "basement, which no drawing shows. Hens' raster depicts the lower floor only. The doorway legend box is drawn "
    "over the lower floor's south-east street (px 354-561 x 380-437): that area is taken as floor (what it hides is "
    "unknown; Hens' raster shows street and a solid block there). Cross-check: the two wings share the canvas and "
    "were fitted to "
    "their own Hens rasters independently - 0.3261 and 0.3209 m per px, 1.6 % apart (2026-12-19)."
)
# The Underground Complex (wiki): the upper floor is drawn in three greens over the grey ground floor
HAWKINS_UPPER: tuple[Colour, ...] = ((0x33, 0x7B, 0x14), (0x8C, 0xAF, 0x86), (0x4C, 0xB1, 0x22))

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
    "raccoon_city.raccoon_city_police_station_west_wing": MapSpec(
        floors=(
            FloorSrc("ground", "outline_lower", None, "Lower Floor", colours=RPD_FLOOR, fill_px=(RPD_LEGEND_PX,)),
            FloorSrc("upper", "outline_upper", None, "Upper Floor", colours=RPD_FLOOR),
        ),
        scale="hens_raster",
        registration="same_canvas_stairs",
        area_tol=0.05,
        green_stairs=False,
        red_drops=False,
        purple_basement=True,
        min_stair_px=(12, 25),
        hatch_open=3,
        stair_pad_m=1.0,
        note=RPD_NOTE,
    ),
    "raccoon_city.raccoon_city_police_station_east_wing": MapSpec(
        floors=(
            FloorSrc("ground", "outline_lower", None, "Lower Floor", colours=RPD_FLOOR, fill_px=(RPD_LEGEND_PX,)),
            FloorSrc("upper", "outline_upper", None, "Upper Floor", colours=RPD_FLOOR),
        ),
        scale="hens_raster",
        registration="same_canvas_stairs",
        area_tol=0.05,
        green_stairs=False,
        red_drops=False,
        purple_basement=True,
        min_stair_px=(12, 25),
        hatch_open=3,
        stair_pad_m=1.0,
        note=RPD_NOTE,
    ),
    "raccoon_city.raccoon_city_police_station": MapSpec(
        floors=(
            FloorSrc("ground", "outline_lower", None, "Lower Floor", colours=RPD_FLOOR),
            FloorSrc("upper", "outline_upper", None, "Upper Floors", colours=RPD_FLOOR),
        ),
        scale="canvas_of",
        canvas_of=(
            "raccoon_city.raccoon_city_police_station_west_wing",
            "raccoon_city.raccoon_city_police_station_east_wing",
        ),
        registration="same_canvas_stairs",
        area_tol=0.05,
        green_stairs=False,
        red_drops=False,
        purple_basement=True,
        min_stair_px=(12, 25),
        hatch_open=3,
        stair_pad_m=1.0,
        note=RPD_NOTE
        + " The full station (2v8) has no Hens raster: its drawings sit on the wings' canvas, so it takes their scale. "
        "The wiki calls its upper drawing 'Upper Floors' (plural); levels above it have no drawing and no floor entry. "
        "Here the doorway legend box sits between floor (west, north) and the CLOSED red street (east, south): what it "
        "hides is unknown, so it is NOT taken as floor (unlike the wings, where floor surrounds it).",
    ),
    "hawkins_national_laboratory.underground_complex": MapSpec(
        floors=(
            FloorSrc("ground", "outline", None, "The Underground Complex"),
            FloorSrc("upper", "outline", None, "Upper Floor (green)", colours=HAWKINS_UPPER),
        ),
        scale="hens_raster",
        registration="one_drawing",
        area_tol=0.05,
        green_stairs=False,
        hatch_colours=((0x4C, 0xB1, 0x22),),
        drop_colours=((0x24, 0x1C, 0xED),),
        note=(
            "One wiki drawing shows both levels: the upper floor (catwalk offices) in green over the ground floor. The "
            "ground outline is the whole drawing - it includes the ground under the green part, which the drawing does "
            "not show (never a wrong exclusion; UNVERIFIED). The upper outline is the green area, including the lower "
            "halves of its two hatched staircases (a few metres). The wiki's 138 sqT carries its own caveat "
            "('difficult "
            "to assess due to the numerous catwalks') and is not used as a scale."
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


def _needle(a, b, c, max_deg: float = 12.0, max_area_m2: float = 2.0) -> bool:
    """A vertex at the tip of a hair-thin spike (a door gap one pixel wide, after snapping): not floor."""
    u = (a[0] - b[0], a[1] - b[1])
    v = (c[0] - b[0], c[1] - b[1])
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu < 1e-9 or nv < 1e-9:
        return False
    cos = (u[0] * v[0] + u[1] * v[1]) / (nu * nv)
    return cos > math.cos(math.radians(max_deg)) and 0.5 * abs(u[0] * v[1] - u[1] * v[0]) < max_area_m2


def simplify(pts: np.ndarray) -> np.ndarray:
    """Drop repeated and collinear vertices and the tips of hair-thin spikes."""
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
            if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) < 1e-9 or _needle(a, b, c):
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
    basement: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # purple stairs (not connectors)
    pieces_left_out: list[int] = field(default_factory=list)  # px areas of floor pieces not joined to the main one


def _floor_component(img: np.ndarray, colours: tuple[Colour, ...] | None) -> tuple[np.ndarray, list[int]]:
    """The floor as one connected component (uint8) + the px areas of other pieces >= 2 % of it (left out)."""
    nonbg = np.abs(img.astype(int) - np.array(BG_BGR)).sum(axis=2) > 12
    if colours is None:
        mask = nonbg
    else:
        # walls and doorway marks between two parts of the floor are a few px wide: close them, never across
        # the background (a void stays a void); the outer wall line outside the floor colour is added below
        m = _colour_mask(img, colours, tol=14).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = m.astype(bool) & nonbg
    num, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if num < 2:
        raise ValueError("no drawing found")
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    big = int(st[k, cv2.CC_STAT_AREA])
    others = sorted((int(st[i, cv2.CC_STAT_AREA]) for i in range(1, num) if i != k), reverse=True)
    comp = (lab == k).astype(np.uint8)
    if colours is not None:  # reach the centre of the outer wall line like the plain case does (one px)
        comp = (cv2.dilate(comp, np.ones((3, 3), np.uint8)).astype(bool) & nonbg).astype(np.uint8)
    return comp, [a for a in others if a >= 0.02 * big]


def analyse(
    img: np.ndarray,
    min_hole_px: int = 200,
    *,
    colours: tuple[Colour, ...] | None = None,
    green_stairs: bool = True,
    red_drops: bool = True,
    purple_basement: bool = False,
    min_stair_px: tuple[int, int] = (20, 20),
    hatch_colours: tuple[Colour, ...] | None = None,
    hatch_open: int = 0,
    drop_colours: tuple[Colour, ...] = RED,
) -> Drawing:
    """``colours``: the floor's walkable colours (None = the largest non-background component). ``min_stair_px``:
    (shorter, longer) side a black stair hatch must have - text lines also make stripes."""
    comp, left_out = _floor_component(img, colours)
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
    dark = img.max(axis=2) < 80 if hatch_colours is None else _colour_mask(img, hatch_colours)
    hatch = (_comb(dark) | _comb(dark.T).T).astype(np.uint8)
    if hatch_open > 1:
        hatch = cv2.morphologyEx(hatch, cv2.MORPH_OPEN, np.ones((hatch_open, hatch_open), np.uint8))
    hatch = cv2.morphologyEx(hatch, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & near
    purple = _colour_mask(img, PURPLE) & near
    stairs, kinds, basement = [], [], []
    if green_stairs:
        for b in _blobs(_colour_mask(img, GREEN) & near, 40):
            stairs.append(b)
            kinds.append("green")
    lo_side, hi_side = min_stair_px
    for b in _blobs(hatch, 150, close=1):
        if min(b[2], b[3]) >= lo_side and max(b[2], b[3]) >= hi_side:  # text lines are never that big a block
            if purple_basement and purple[b[1] : b[1] + b[3], b[0] : b[0] + b[2]].mean() > 0.15:
                basement.append(b)
                continue
            stairs.append(b)
            kinds.append("hatch")
    if purple_basement:  # purple symbols the hatch test missed (no black stripes): still basement stairs
        for b in _blobs(purple, 40):
            if not any(_overlap(b, a, np.zeros(2), np.zeros(2), 0.0) for a in basement):
                basement.append(b)
    reds = _blobs(_colour_mask(img, drop_colours) & near, 20) if red_drops else []
    # exit-gate bars are long and thin; a legend swatch is a square (judged on the whole mark, not on the part near
    # the floor)
    yellows = [
        b
        for b in _blobs(_colour_mask(img, YELLOW), 15)
        if max(b[2], b[3]) >= 3 * min(b[2], b[3]) and near[b[1] : b[1] + b[3], b[0] : b[0] + b[2]].any()
    ]
    x, y, w, h = cv2.boundingRect(outer)
    return Drawing(
        region.astype(bool), outer_px, holes_px, (x, y, w, h), stairs, kinds, reds, yellows, basement, left_out
    )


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


# --------------------------------------------------------------------------- Hens' raster (scale only)
def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """k % 4 quarter turns (np.rot90, counter-clockwise on screen) after a left-right mirror when k >= 4."""
    return np.rot90(np.fliplr(a) if k >= 4 else a, k % 4)


def dihedral_label(k: int) -> str:
    return ("mirrored, " if k >= 4 else "") + ("as drawn", "turned 90 deg", "turned 180 deg", "turned 270 deg")[k % 4]


def _fill_outer(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return out.astype(bool)


@dataclass
class HensRaster:
    floor: np.ndarray  # bool, raster px: the filled floor (inside the light wall line), voids NOT cut out
    black_px: float  # measured width of the outer black line
    light_px: float  # measured width of the light wall line
    size_px: tuple[int, int]


def hens_raster(img: np.ndarray) -> HensRaster:
    """Floor region of a Hens 'no numbers' raster. Refuses a raster whose outer frame is not the 20 px black line +
    20 px light wall line the 100 px-per-tile convention was measured with."""
    if img.ndim == 3 and img.shape[2] == 4:
        sil = img[:, :, 3] > 127
        rgb = img[:, :, :3]
    else:
        rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        sil = (rgb < 245).any(axis=2)
    sil = _fill_outer(sil)
    dark = rgb.max(axis=2) < 60
    light = rgb.min(axis=2) > 200
    blacks, lights = [], []
    h, w = sil.shape
    for line, d, li in [
        *((sil[y], dark[y], light[y]) for y in range(0, h, max(1, h // 40))),
        *((sil[:, x], dark[:, x], light[:, x]) for x in range(0, w, max(1, w // 40))),
    ]:
        idx = np.flatnonzero(line)
        if len(idx) < 4 * HENS_FRAME_PX:
            continue
        for start, step in ((int(idx[0]), 1), (int(idx[-1]), -1)):
            i, nb = start, 0
            while 0 <= i < len(d) and d[i]:
                i, nb = i + step, nb + 1
            nl = 0
            while 0 <= i < len(li) and li[i]:
                i, nl = i + step, nl + 1
            if nb and nl:
                blacks.append(nb)
                lights.append(nl)
    if not blacks:
        raise ValueError("Hens raster: no outer frame found")
    b, li_ = float(np.median(blacks)), float(np.median(lights))
    if abs(b - HENS_FRAME_PX) > HENS_FRAME_TOL_PX or abs(li_ - HENS_FRAME_PX) > HENS_FRAME_TOL_PX:
        raise ValueError(
            f"Hens raster: outer frame {b:.0f} px black + {li_:.0f} px light, not the {HENS_FRAME_PX} + "
            f"{HENS_FRAME_PX} px the 100 px-per-tile convention was measured with"
        )
    pad = np.pad(sil, 1).astype(np.uint8)
    dist = cv2.distanceTransform(pad, cv2.DIST_C, 3)[1:-1, 1:-1]
    floor = dist > b + li_ - 0.5
    return HensRaster(floor, b, li_, (w, h))


@dataclass
class HensFit:
    k: int  # dihedral transform of the wiki drawing that matches the raster
    s: float  # comparison-grid px per (turned) wiki px
    t: np.ndarray  # translation in the comparison grid
    iou: float
    runner: float  # best IoU of any other tried transform
    xy_ratio: float  # x / y scale of a free anisotropic fit
    m_per_px: float  # metres per wiki px
    wiki_shape: tuple[int, int]
    grid_shape: tuple[int, int]
    others: list[tuple[int, float, float]] = field(default_factory=list)  # (k, IoU, m per px) of the other turns


def _iou_at(src: np.ndarray, dst: np.ndarray, sx: float, sy: float, tx: float, ty: float) -> float:
    M = np.array([[sx, 0.0, tx], [0.0, sy, ty]], np.float32)
    w = cv2.warpAffine(src, M, (dst.shape[1], dst.shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
    u = np.logical_or(w, dst).sum()
    return float(np.logical_and(w, dst).sum() / u) if u else 0.0


def _refine(src: np.ndarray, dst: np.ndarray, p: list[float], iso: bool) -> tuple[list[float], float]:
    """Pattern search on (sx, sy, tx, ty) - sy tied to sx when ``iso`` - maximising the IoU."""
    best = _iou_at(src, dst, p[0], p[0] if iso else p[1], p[2], p[3])
    for ds, dtr in ((0.02, 4.0), (0.005, 1.0), (0.0015, 0.25)):
        improved = True
        while improved:
            improved = False
            for i, d in ((0, ds), (1, ds), (2, dtr), (3, dtr)):
                if iso and i == 1:
                    continue
                for sgn in (1.0, -1.0):
                    q = list(p)
                    q[i] += sgn * (d * q[i] if i < 2 else d)
                    if iso:
                        q[1] = q[0]
                    v = _iou_at(src, dst, q[0], q[1], q[2], q[3])
                    if v > best + 1e-6:
                        best, p, improved = v, q, True
    return p, best


def fit_hens(wiki_region: np.ndarray, raster: HensRaster, turns: tuple[int, ...]) -> HensFit:
    """Similarity (scale + shift, one of the allowed dihedral turns) of the wiki floor onto the raster's floor."""
    g = HENS_FIT_PPM * TILE_M / HENS_PX_PER_TILE  # raster px -> comparison grid
    dst = cv2.resize(raster.floor.astype(np.float32), None, fx=g, fy=g, interpolation=cv2.INTER_AREA) > 0.5
    pad = 20
    dst = np.pad(dst, pad)
    ys, xs = np.nonzero(dst)
    X0, Y0, Wd, Hd = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1
    results = []
    for k in turns:
        src = dihedral(_fill_outer(wiki_region), k).astype(np.uint8)
        sy_, sx_ = np.nonzero(src)
        x0, y0, w, h = sx_.min(), sy_.min(), np.ptp(sx_) + 1, np.ptp(sy_) + 1
        s0 = math.sqrt((Wd / w) * (Hd / h))
        p0 = [s0, s0, X0 + Wd / 2 - s0 * (x0 + w / 2), Y0 + Hd / 2 - s0 * (y0 + h / 2)]
        p_iso, iou = _refine(src, dst, p0, iso=True)
        p_free, _ = _refine(src, dst, list(p_iso), iso=False)
        results.append((iou, k, p_iso, p_free[0] / p_free[1]))
    results.sort(key=lambda r: -r[0])
    iou, k, p, ratio = results[0]
    runner = results[1][0] if len(results) > 1 else 0.0
    m_per_px = p[0] / HENS_FIT_PPM  # grid px per wiki px / grid px per metre
    others = [(r[1], r[0], r[2][0] / HENS_FIT_PPM) for r in results[1:]]
    return HensFit(k, p[0], np.array([p[2], p[3]]), iou, runner, ratio, m_per_px, wiki_region.shape, dst.shape, others)


def hens_floor_in_wiki_px(raster: HensRaster, fit: HensFit) -> np.ndarray:
    """The raster's floor outline mapped into the wiki drawing's pixels (for previews and checks)."""
    g = HENS_FIT_PPM * TILE_M / HENS_PX_PER_TILE
    cnts, _ = cv2.findContours(raster.floor.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float) * g + 20  # the grid's pad
    q = (pts - fit.t) / fit.s  # px of the TURNED wiki drawing
    h, w = fit.wiki_shape
    X = dihedral(np.tile(np.arange(w), (h, 1)), fit.k)
    Y = dihedral(np.tile(np.arange(h)[:, None], (1, w)), fit.k)
    qi = np.clip(np.round(q).astype(int), 0, [X.shape[1] - 1, X.shape[0] - 1])
    return np.stack([X[qi[:, 1], qi[:, 0]], Y[qi[:, 1], qi[:, 0]]], axis=1).astype(float)


# --------------------------------------------------------------------------- per map
@dataclass
class FloorOut:
    floor_id: str
    poly_m: np.ndarray
    holes_m: list[np.ndarray]
    tiles_published: float | None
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
    scale: str = "area_of_lowest"
    hens: HensFit | None = None
    hens_outline_m: np.ndarray | None = None  # the raster's floor in the map frame (preview, checks)
    basement_stairs: list[dict] = field(default_factory=list)  # purple symbols: where, which floor (not connectors)
    m_per_px: float = 0.0  # metres per px of the lowest drawing


def union_polygon(polys: list[np.ndarray], ppm: float = 4.0) -> np.ndarray:
    """Union of polygons (metres) via a raster at ``ppm`` px/m; refuses floors that do not touch.

    Snapping can push a vertex a little below 0 (an edge straightened onto the frame's edge): the raster starts 2 m
    before the smallest coordinate, so nothing is clipped off."""
    lo = np.floor(min(float(p.min()) for p in polys)) - 2.0
    W = max(float(p[:, 0].max()) for p in polys) - lo + 2
    H = max(float(p[:, 1].max()) for p in polys) - lo + 2
    m = np.zeros((int(H * ppm) + 1, int(W * ppm) + 1), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round((p - lo) * ppm).astype(np.int32)], 1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(cnts) != 1:
        raise ValueError(f"the floors do not form one footprint ({len(cnts)} pieces)")
    c = cv2.approxPolyDP(cnts[0], 1.0, True).reshape(-1, 2).astype(float)
    # pixel-boundary contour -> metres; cv2 contours run on the last inside pixel: add one pixel on the far sides
    c = c / ppm
    xs, ys = c[:, 0], c[:, 1]
    c[:, 0] = np.where(xs > (xs.min() + xs.max()) / 2, xs + 1 / ppm, xs)
    c[:, 1] = np.where(ys > (ys.min() + ys.max()) / 2, ys + 1 / ppm, ys)
    return snap(c + lo)


def _hatch_mask(img: np.ndarray) -> np.ndarray:
    dark = img.max(axis=2) < 80
    raw = (_comb(dark) | _comb(dark.T).T).astype(np.uint8)
    return cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def same_building_pixels(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of the stair hatches of two drawings: ~1 when they show one building at the same pixels."""
    if a.shape != b.shape:
        return 0.0
    ha, hb = _hatch_mask(a), _hatch_mask(b)
    u = np.logical_or(ha, hb).sum()
    return float(np.logical_and(ha, hb).sum() / u) if u else 0.0


def build(map_id: str, spec: MapSpec, folder: Path, known_m_per_px: dict[str, float] | None = None) -> Import:
    imgs, draws = [], []
    for fs in spec.floors:
        p = folder / f"{map_id}.{fs.variant}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        imgs.append(img)
        if fs.fill_px:
            img = img.copy()
            paint = (fs.colours or (FLOOR_FILL,))[0]
            for x, y, w, h in fs.fill_px:
                img[max(0, y - 1) : y + h + 1, max(0, x - 1) : x + w + 1] = paint
        draws.append(
            analyse(
                img,
                colours=fs.colours,
                green_stairs=spec.green_stairs,
                red_drops=spec.red_drops,
                purple_basement=spec.purple_basement,
                min_stair_px=spec.min_stair_px,
                hatch_colours=spec.hatch_colours,
                hatch_open=spec.hatch_open,
                drop_colours=spec.drop_colours,
            )
        )
    checks: list[str] = []
    for fs, d in zip(spec.floors, draws, strict=True):
        if d.pieces_left_out:
            checks.append(
                f"{fs.floor_id}: {len(d.pieces_left_out)} separate piece(s) of the floor colour not joined to the main "
                f"one were left out ({', '.join(str(a) for a in d.pieces_left_out[:4])} px)"
            )
    # ---- registration: translation of every floor into the lowest floor's pixels
    trans = [np.zeros(2)]
    if spec.registration == "one_drawing":
        if len({fs.variant for fs in spec.floors}) != 1:
            raise ValueError("one_drawing: every floor must come from the same picture")
        trans += [np.zeros(2) for _ in draws[1:]]
        checks.append("all floors are colour classes of one drawing (one frame by construction)")
    elif spec.registration == "same_canvas_stairs":
        for i, d in enumerate(draws[1:], 1):
            if imgs[i].shape != imgs[0].shape:
                raise ValueError(f"floor {spec.floors[i].floor_id}: canvas {imgs[i].shape} vs {imgs[0].shape}")
            shared = sum(
                1 for a in draws[0].stairs if any(_overlap(a, b, np.zeros(2), np.zeros(2), 1.0) for b in d.stairs)
            )
            if shared < 2:
                raise ValueError(
                    f"floor {spec.floors[i].floor_id}: {shared} staircase(s) at the same pixels on both drawings - "
                    f"two are needed to call it one canvas"
                )
            trans.append(np.zeros(2))
            checks.append(
                f"{spec.floors[i].floor_id}: same canvas ({imgs[i].shape[1]} x {imgs[i].shape[0]} px) - {shared} "
                f"staircases drawn at the same pixels on both floors"
            )
    elif spec.registration == "same_canvas":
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
    hfit: HensFit | None = None
    hens_px: np.ndarray | None = None
    if spec.scale == "hens_raster":
        rp = folder / f"{map_id}.{HENS_VARIANT}.webp"
        rimg = cv2.imread(str(rp), cv2.IMREAD_UNCHANGED)
        if rimg is None:
            raise FileNotFoundError(rp)
        raster = hens_raster(rimg)
        hfit = fit_hens(draws[0].region, raster, spec.hens_turns)
        hens_px = hens_floor_in_wiki_px(raster, hfit)
        # turns that fit about as well (a near-symmetric shape) are acceptable only if they give the SAME scale:
        # the raster gives the scale and nothing else
        ties = [o for o in hfit.others if hfit.iou - o[1] < spec.hens_min_margin]
        tie_ok = all(abs(o[2] / hfit.m_per_px - 1) <= spec.hens_xy_tol for o in ties)
        if hfit.iou < spec.hens_min_iou or abs(hfit.xy_ratio - 1) > spec.hens_xy_tol or not tie_ok:
            raise ValueError(
                f"Hens raster fit not accepted: IoU {hfit.iou:.3f} (min {spec.hens_min_iou}), runner-up "
                f"{hfit.runner:.3f}, x/y scale {hfit.xy_ratio:.3f} (tol {spec.hens_xy_tol}), near-equal turns "
                f"{[(dihedral_label(o[0]), round(o[1], 3), round(o[2], 4)) for o in ties]}"
            )
        if ties:
            checks.append(
                "turns that fit nearly as well give the same scale ("
                + ", ".join(
                    f"{dihedral_label(o[0])}: IoU {o[1]:.3f}, {o[2] / hfit.m_per_px * 100 - 100:+.1f} %" for o in ties
                )
                + ") - the shape is nearly symmetric; only the scale is taken from the raster"
            )
        ppt = TILE_M / hfit.m_per_px
        how = (
            f"{ppt:.2f} px per 8 m tile ({hfit.m_per_px:.4f} m per px) from the lowest floor fitted to Hens' 'no "
            f"numbers' raster read at its {HENS_PX_PER_TILE:g} px per 8 m tile"
        )
        checks.append(
            f"raster fit: the drawing {dihedral_label(hfit.k)}, IoU {hfit.iou:.3f} with the raster's floor (best other "
            f"turn {hfit.runner:.3f}), x/y scales of a free fit agree to {abs(hfit.xy_ratio - 1) * 100:.1f} %; raster "
            f"{raster.size_px[0]} x {raster.size_px[1]} px, outer frame {raster.black_px:.0f} px black + "
            f"{raster.light_px:.0f} px light (the convention's 20 + 20)"
        )
    elif spec.scale == "canvas_of":
        known = known_m_per_px or {}
        vals = []
        for src in spec.canvas_of:
            if src not in known:
                raise ValueError(f"canvas_of: the scale of {src} is not known (import it first)")
            sspec = SPECS[src]
            simg = cv2.imread(str(folder / f"{src}.{sspec.floors[0].variant}.png"), cv2.IMREAD_COLOR)
            if simg is None:
                raise FileNotFoundError(folder / f"{src}.{sspec.floors[0].variant}.png")
            iou = same_building_pixels(imgs[0], simg)
            if iou < 0.9:
                raise ValueError(
                    f"canvas_of: {src} does not show the building at the same pixels (hatch IoU {iou:.2f})"
                )
            vals.append((src, known[src], iou))
        m_px = float(np.mean([v[1] for v in vals]))
        spread = (max(v[1] for v in vals) / min(v[1] for v in vals) - 1) * 100
        ppt = TILE_M / m_px
        how = (
            f"{ppt:.2f} px per 8 m tile ({m_px:.4f} m per px): the mean scale of "
            + ", ".join(f"{v[0].split('.')[1]} ({v[1]:.4f})" for v in vals)
            + ", drawn on the same canvas (stair hatches at the same pixels, IoU "
            + ", ".join(f"{v[2]:.2f}" for v in vals)
            + f"; the two scales differ by {spread:.1f} %)"
        )
    elif spec.scale == "area_of_lowest":
        if spec.floors[0].tiles is None:
            raise ValueError("area_of_lowest needs the lowest floor's published area")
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
        if fs.tiles is None:
            checks.append(f"{fs.floor_id}: measured {mt:.1f} sqT (no published area to check it against)")
            continue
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
    pad_px = spec.stair_pad_m * ppm
    for i in range(len(draws) - 1):
        lo, up = draws[i], draws[i + 1]
        used: set[int] = set()
        for a in lo.stairs:
            # the NEAREST unused symbol whose box overlaps (a dense plan can have two within the pad)
            cands = [
                (float(np.hypot(*(_centre(a) + trans[i] - _centre(b) - trans[i + 1]))), j)
                for j, b in enumerate(up.stairs)
                if j not in used and _overlap(a, b, trans[i], trans[i + 1], pad_px)
            ]
            for _dist, j in sorted(cands)[:1]:
                b = up.stairs[j]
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
                        "sigma_m": 2.0 if spec.registration != "one_drawing" else 3.0,
                        "note": (
                            f"drawn on both floors at the same place ({kinds} symbol)"
                            if spec.registration != "one_drawing"
                            else f"one staircase symbol ({kinds}) in a drawing of both floors: which end is up is not "
                            f"told apart, both ends are the symbol's centre (UNVERIFIED)"
                        ),
                    }
                )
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
            poly = np.asarray(floors[i].poly_m, np.float32).reshape(-1, 1, 2)
            off = abs(cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), True))
            if off > 3.0:  # a legend swatch or a mark inside: not a bar on this floor's outer wall
                checks.append(
                    f"yellow mark at {c.tolist()} on {spec.floors[i].floor_id} is {off:.1f} m from the floor's outer "
                    f"wall - not an exit-gate hint"
                )
                continue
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
    basement: list[dict] = []
    for i, d in enumerate(draws):
        for b in d.basement:
            basement.append({"floor": spec.floors[i].floor_id, "pos_m": px_m(b, i).tolist()})
    if basement:
        checks.append(
            f"{len(basement)} purple 'basement stairs' symbol(s) "
            f"({', '.join(f'{x["floor"]} {x["pos_m"]}' for x in basement)}): they lead to a level the drawings do "
            f"not show - no connector"
        )
    hens_m = None if hens_px is None else to_m(hens_px, trans[0]) - shift
    # overlay: the lowest floor's drawing, px -> m
    a = 1.0 / ppm
    c0 = (trans[0] - o) / ppm - shift
    aff = (a, 0.0, float(c0[0]), 0.0, a, float(c0[1]))
    return Import(
        map_id, floors, foot, W, H, conns, gates, spec.floors[0].variant, aff,
        f"{how}; registration '{spec.registration}'", checks, spec.scale, hfit, hens_m, basement, 1.0 / ppm,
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
        area = (
            f"{fo.tiles_published:g} sqT published, {fo.tiles_measured:.1f} measured"
            if fo.tiles_published is not None
            else f"no area published, {fo.tiles_measured:.1f} sqT measured at Hens' raster scale (UNVERIFIED)"
        )
        f["source"] = f"DBD Wiki Map Layout drawing '{fo.source_note}' ({area}); tools/import_floors.py {today}"
        f["verified"] = False
    out["floors"] = floors
    out["status"] = "partial"
    out["width_m"] = imp.width_m
    out["height_m"] = imp.height_m
    out["bounds_polygon_m"] = _pts(imp.footprint)
    if all(f.tiles is not None for f in spec.floors):
        out["size_tiles_reported"] = sum(f.tiles or 0.0 for f in spec.floors)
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
    if imp.scale in ("hens_raster", "canvas_of"):
        drawings = (
            "one DBD Wiki Map Layout drawing of both floors"
            if spec.registration == "one_drawing"
            else ("one DBD Wiki Map Layout drawing per floor")
        )
        sourced = (
            f"{drawings} (shape, stairs, exit-gate bars) - the wiki publishes NO usable area for this map; the SCALE "
            + (
                "comes from Hens' 'no numbers' raster of the same map (hens333.com, personal reference, no licence; "
                "only the scale is taken from it). "
                if imp.scale == "hens_raster"
                else "is borrowed from the maps drawn on the same wiki canvas, whose scales come from Hens' "
                "'no numbers' rasters (hens333.com, personal reference, no licence; only the scale is taken "
                "from them). "
            )
            + HENS_SCALE_NOTE
        )
    else:
        sourced = (
            f"one DBD Wiki Map Layout drawing per floor and each floor's published area "
            f"({', '.join(f'{f.floor_id} {f.tiles:g} sqT' for f in spec.floors)}; wiki Module:Datatable agrees)."
        )
    para = (
        f"{NOTES_MARK} SOURCED: {sourced} "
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
        if spec.registration == "overlap":
            # register the drawing by its outline: fit px -> m with the analysed outline's bbox
            d = analyse(img, colours=fs.colours)
            bx = d.outer_px.min(axis=0)
            sx = (d.outer_px[:, 0].max() - bx[0]) / max(1e-6, float(np.ptp(fo.poly_m[:, 0])))
            m0 = fo.poly_m.min(axis=0)
            A = np.array([[ppm_out / sx, 0, 20 + m0[0] * ppm_out - bx[0] * ppm_out / sx],
                          [0, ppm_out / sx, 20 + m0[1] * ppm_out - bx[1] * ppm_out / sx]])  # fmt: skip
        else:  # one canvas for every floor: the overlay's own px -> m
            a_, _b, c_, _d, e_, f_ = imp.overlay_px_to_m
            A = np.array([[a_ * ppm_out, 0, 20 + c_ * ppm_out], [0, e_ * ppm_out, 20 + f_ * ppm_out]])
        warped = cv2.warpAffine(img, A, (W, H))
        canvas = cv2.addWeighted(canvas, 0.4, warped, 0.6, 0)
        for gx in np.arange(0, imp.width_m + 0.1, TILE_M):
            cv2.line(canvas, (int(20 + gx * ppm_out), 20), (int(20 + gx * ppm_out), H - 20), (70, 70, 70), 1)
        for gy in np.arange(0, imp.height_m + 0.1, TILE_M):
            cv2.line(canvas, (20, int(20 + gy * ppm_out)), (W - 20, int(20 + gy * ppm_out)), (70, 70, 70), 1)

        def P(a: np.ndarray) -> np.ndarray:
            return np.round(np.asarray(a) * ppm_out + 20).astype(np.int32)

        cv2.polylines(canvas, [P(imp.footprint)], True, (160, 160, 160), 1)
        if imp.hens_outline_m is not None and fo is imp.floors[0]:
            cv2.polylines(canvas, [P(imp.hens_outline_m)], True, (255, 255, 0), 1)  # the raster's floor, fitted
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
    scales: dict[str, float] = {}
    for map_id, spec in SPECS.items():
        if args.only and map_id not in args.only:
            continue
        path = MAPS_DIR / map_id.split(".")[0] / f"{map_id.split('.')[1]}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            for src in spec.canvas_of:  # the maps whose scale this one borrows (built, never written, here)
                if src not in scales:
                    scales[src] = build(src, SPECS[src], folder, scales).m_per_px
            imp = build(map_id, spec, folder, scales)
            scales[map_id] = imp.m_per_px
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
            scale_maps = [map_id] if spec.scale == "hens_raster" else list(spec.canvas_of)
            for sm in scale_maps:
                e = {x.variant: x for x in manifest.for_map(sm)}.get(HENS_VARIANT)
                if e is not None:
                    srcs.append(
                        {
                            "title": f"{e.title or e.variant} - scale only (100 px per 8 m tile)",
                            "url": e.page_url,
                            "accessed": e.fetched or today,
                        }
                    )
                    if e.author and e.author not in authors:
                        authors.append(f"scale: {e.author}")
            srcs.append(
                {
                    "title": "Dead by Daylight Wiki - Module:Datatable (per-floor map sizes)"
                    + ("" if all(f.tiles is not None for f in spec.floors) else "; none usable for this map"),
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
