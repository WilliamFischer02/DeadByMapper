"""Import callout NUMBERS (tile grid, clock, 3 x 3 zones, words, landmark boxes) into data/maps/**.json.

Inputs (all local, in the owner's overlays folder - see tools/fetch_overlays.py; no network here):
* ``dataset.amel_callout_trace.json`` - ``tools/final.json`` of ameljavaid/dbd-clock-overlay (MIT): per map a
  ``grid`` (rows of '#' / '.', one character per 8 m tile, the DBD Wiki's shape), ``labels`` (clock numbers and
  words at normalised x / y; their positions follow Hens' callout sheets) and ``buildings`` (boxes M, S, WT ...
  as normalised x0, y0, x1, y1).
* ``<map_id>.tiles.<ext>`` - Hens' "No numbers" raster (hens333.com/callouts, images by Lethia and diesermerlin):
  a flat palette drawn on the 8 m grid. Only read into cell KINDS where its shape agrees with ours.

What it writes, per ``partial`` map (never ``stub`` - no frame to register to -, never verified / synthetic,
status never changed, the pictures never leave the overlays folder):
* ``tile_grid`` - final.json's grid fitted to ``bounds_polygon_m`` under the 8 quarter-turns / mirrors on 8 m
  cells: accepted only when every cell agrees (a cell counts as inside when >= half of it is inside the
  polygon), or "near-exact" when the few cells that differ are partly-covered cells on a diagonal or half-tile
  wall. Cells are then enriched with 'e' (edge ring), 'M', 'S', 'm' (#262626) and 'L' (#404040) from the Hens
  raster when the raster's own shape matches exactly too.
* ``callouts.clock`` / ``callouts.words`` - final.json's labels, moved through the same fit. ``callouts.zones``
  - the keypad numbers 7 8 9 / 4 5 6 / 1 2 3 computed here: the bbox cut in thirds, each label at the centroid
  of the playable part of its zone, left out when a zone holds no playable ground.
* ``structures[]`` ``callout_main_building`` / ``callout_killer_shack`` / ``callout_<landmark>`` with ``label``,
  ``solid: false``, ``fixed: false``. Where a ``layout_*`` structure of the same kind exists (the wiki diagram's,
  tools/extract_layout.py) nothing is added - the two are compared and the distance is reported.
* a ``sources`` entry per input and a ``notes`` paragraph after the marker ``[callout import]``.
Nothing here is a candidate: no generators / exit_gates / hatches are ever written.

Orientation. A clock number is a statement about a picture: 12 is the top middle of the artist's sheet. On maps
whose frame follows Hens' classic sheet (``overlay.image`` = ``*.callouts.*``, tools/register_overlays.py), the
fit must therefore put "12" at the top middle of our frame; a fit that does not is a DISAGREEMENT between the
sources (or our registration) and the clock, words and boxes are refused for that map (the grid, which does not
depend on the turn among exact fits, is kept). Mirrored fits are used only when no plain turn fits (a drawing
is never mirrored). Several turns that fit equally are settled by the 12-at-top rule on a callouts frame, else
by the wiki diagram's main building / shack (``layout_*``), else refused.

    uv run python tools/import_callouts.py --report               # dry run: every map, coverage table
    uv run python tools/import_callouts.py --only coldwind_farm.rotten_fields --report
    uv run python tools/import_callouts.py --write                # update data/maps/**.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from deadbymapper.world.map_model import MapData  # noqa: E402

MAPS_DIR = ROOT / "data" / "maps"
DATASET_NAME = "amel_callout_trace"
CELL_M = 8.0
NOTES_MARK = "[callout import]"
OTHER_MARKS = ("[overlay registration]", "[layout extraction]")  # paragraphs of the other two tools
ID_PREFIX = "callout_"
NEAR_EXACT_MAX = 4  # at most this many differing cells for a "near-exact" fit ...
PARTIAL_COV = (0.15, 0.85)  # ... each of them only partly inside the polygon (diagonal / half-tile wall)
AGREE_M = 12.0  # main building / shack centres this close = the sources agree
TWELVE_TOP = 1.0 / 3.0  # on a callouts frame "12" lies in the top third ...
TWELVE_MID = 0.30  # ... within this fraction of the width from the middle
ZONE_MIN_AREA_M2 = 1.0
KEYPAD = (("7", "8", "9"), ("4", "5", "6"), ("1", "2", "3"))
# Hens' "No numbers" palette (RGB) -> tile-grid character (TileGrid docstring); '.' = transparent.
PALETTE: dict[tuple[int, int, int], str] = {
    (13, 13, 13): "e",
    (26, 26, 26): "#",
    (38, 38, 38): "m",
    (64, 64, 64): "L",
    (191, 48, 48): "M",
    (120, 48, 191): "S",
}
WALL_RGB = (230, 230, 230)
CELL_UNIFORM = 0.9  # share of a cell's inner area that must be one palette colour
MAX_MIXED = 4  # cells that mix two palette colours (an off-grid square) - read by majority, reported
NAME_ALIASES = {"springwood.badham_preschool": "Badham Preschool I"}
KIND_NAMES = {"main_building": "Main building", "killer_shack": "Killer shack"}


class RefusalError(ValueError):
    """The input cannot be used for this map (reason in the message)."""


# --------------------------------------------------------------------------- dihedral transforms (pure)
Transform = tuple[int, bool]  # (quarter turns as np.rot90 does them, then mirrored left-right)
TRANSFORMS: list[Transform] = [(k, f) for f in (False, True) for k in range(4)]


def dihedral(a: np.ndarray, t: Transform) -> np.ndarray:
    r = np.rot90(a, t[0])
    return r[:, ::-1] if t[1] else r


def dihedral_point(p: tuple[float, float], t: Transform, w: float, h: float) -> tuple[float, float]:
    """Continuous point of a (w x h) frame -> the frame of ``dihedral(array, t)`` (same as the array op)."""
    x, y = p
    for _ in range(t[0] % 4):
        x, y, w, h = y, w - x, h, w
    if t[1]:
        x = w - x
    return x, y


def transform_label(t: Transform) -> str:
    s = f"turned {(t[0] % 4) * 90} deg counter-clockwise"
    return s + " + mirrored" if t[1] else s


# --------------------------------------------------------------------------- polygon helpers (pure)
def polygon_area_centroid(poly: list[tuple[float, float]] | np.ndarray) -> tuple[float, tuple[float, float]]:
    p = np.asarray(poly, dtype=float)
    if len(p) < 3:
        return 0.0, (0.0, 0.0)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-12:
        return 0.0, (float(x.mean()), float(y.mean()))
    cx = ((x + x1) * cross).sum() / (6.0 * a)
    cy = ((y + y1) * cross).sum() / (6.0 * a)
    return abs(float(a)), (float(cx), float(cy))


def clip_to_rect(poly: list[tuple[float, float]], x0: float, y0: float, x1: float, y1: float) -> list:
    """Sutherland-Hodgman clip of any simple polygon by an axis-aligned rectangle. A concave subject can leave
    zero-width bridges, which carry no area: area and centroid stay exact."""
    pts = [tuple(map(float, p)) for p in poly]
    for axis, bound, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not pts:
            break

        def inside(p, axis=axis, bound=bound, keep_ge=keep_ge):
            return p[axis] >= bound if keep_ge else p[axis] <= bound

        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(_cross(prev, cur, axis, bound))
                out.append(cur)
            elif inside(prev):
                out.append(_cross(prev, cur, axis, bound))
        pts = out
    return pts


def _cross(a, b, axis: int, bound: float) -> tuple[float, float]:
    t = (bound - a[axis]) / (b[axis] - a[axis])
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def point_in_polygon(poly, p: tuple[float, float]) -> bool:
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) >= 0


def cell_coverage(poly, nx: int, ny: int, cell: float = CELL_M, sub: int = 16) -> np.ndarray:
    """Fraction of every ``cell`` x ``cell`` square (origin 0, 0) inside the polygon."""
    ppm = sub / cell
    m = np.zeros((ny * sub, nx * sub), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, float) * ppm).astype(np.int32)], 1)
    return m.reshape(ny, sub, nx, sub).mean(axis=(1, 3))


def grid_shape(width_m: float, height_m: float, cell: float = CELL_M) -> tuple[int, int]:
    return int(math.ceil(width_m / cell - 1e-9)), int(math.ceil(height_m / cell - 1e-9))


# --------------------------------------------------------------------------- grid fit (pure)
@dataclass(frozen=True)
class GridFit:
    t: Transform
    differing: int
    partial_only: bool  # every differing cell is only partly inside the polygon

    @property
    def exact(self) -> bool:
        return self.differing == 0

    @property
    def near_exact(self) -> bool:
        return 0 < self.differing <= NEAR_EXACT_MAX and self.partial_only


def fit_grid(mask: np.ndarray, cov: np.ndarray) -> list[GridFit]:
    """Every transform of ``mask`` (True = playable cell) with the shape of ``cov``, best first."""
    fits = []
    for t in TRANSFORMS:
        g = dihedral(mask, t)
        if g.shape != cov.shape:
            continue
        diff = (g & (cov < 0.5)) | (~g & (cov > 0.5))
        partial = bool(np.all((cov[diff] > PARTIAL_COV[0]) & (cov[diff] < PARTIAL_COV[1])))
        fits.append(GridFit(t, int(diff.sum()), partial))
    fits.sort(key=lambda f: (f.differing, f.t[1], f.t[0]))
    return fits


def usable_fits(fits: list[GridFit]) -> list[GridFit]:
    """The fits worth using: the exact ones (else the near-exact ones), plain turns before mirrors."""
    good = [f for f in fits if f.exact] or [f for f in fits if f.near_exact]
    if not good:
        return []
    best = min(f.differing for f in good)
    good = [f for f in good if f.differing == best]
    plain = [f for f in good if not f.t[1]]
    return plain or good


# --------------------------------------------------------------------------- the trace (pure)
def norm_name(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def trace_entry(trace: dict, map_id: str, name: str) -> tuple[str, dict] | None:
    keys = {norm_name(k): k for k in trace}
    for cand in (NAME_ALIASES.get(map_id), name):
        if cand and norm_name(cand) in keys:
            k = keys[norm_name(cand)]
            return k, trace[k]
    return None


def trace_mask(entry: dict) -> np.ndarray:
    rows = entry.get("grid") or []
    if not rows or len({len(r) for r in rows}) != 1 or set("".join(rows)) - set("#."):
        raise RefusalError("trace grid is not a rectangle of '#' / '.'")
    return np.array([[c == "#" for c in r] for r in rows], dtype=bool)


@dataclass
class Box:
    label: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0


def place_trace(entry: dict, t: Transform) -> tuple[list[tuple[str, float, float]], list[Box]]:
    """The trace's labels and boxes in metres of OUR frame (cell grid origin 0, 0) under fit ``t``."""
    rows = entry["grid"]
    w, h = len(rows[0]) * CELL_M, len(rows) * CELL_M
    labels = []
    for text, nx, ny in entry.get("labels", []):
        x, y = dihedral_point((float(nx) * w, float(ny) * h), t, w, h)
        labels.append((str(text), x, y))
    boxes = []
    for label, a, b, c, d in entry.get("buildings", []):
        pts = [dihedral_point((float(px) * w, float(py) * h), t, w, h) for px, py in ((a, b), (c, d))]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        boxes.append(Box(str(label), min(xs), min(ys), max(xs), max(ys)))
    return labels, boxes


def twelve_at_top(labels: list[tuple[str, float, float]], width_m: float, height_m: float) -> bool | None:
    """None when the trace has no "12"."""
    twelve = [(x, y) for text, x, y in labels if text == "12"]
    if not twelve:
        return None
    x, y = twelve[0]
    return y < TWELVE_TOP * height_m and abs(x - width_m / 2.0) < TWELVE_MID * width_m


# --------------------------------------------------------------------------- Hens' tile raster (pure on arrays)
def _rgb_alpha(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise RefusalError("tile raster is not a colour image")
    rgb = img[:, :, 2::-1].astype(np.int16)
    alpha = img[:, :, 3] if img.shape[2] == 4 else np.full(img.shape[:2], 255, np.uint8)
    return rgb, alpha


def _runs(line_rgb: np.ndarray, line_a: np.ndarray) -> list[tuple[int, int, tuple[int, ...] | None]]:
    out: list[tuple[int, int, tuple[int, ...] | None]] = []
    start, prev = 0, None
    for i in range(len(line_a)):
        cur = tuple(int(v) for v in line_rgb[i]) if line_a[i] > 0 else None
        if i == 0:
            prev = cur
            continue
        if cur != prev:
            out.append((start, i - start, prev))
            start, prev = i, cur
    out.append((start, len(line_a) - start, prev))
    return out


def raster_geometry(img: np.ndarray) -> tuple[int, int, int, int]:
    """(margin px, px per tile, columns, rows), read from the frame: outer stroke + wall line = margin, and the
    first edge-ring run after the wall = one tile. Refuses when the scan lines disagree or the size does not
    divide (an indoor wall plan, a numbered sheet, another style)."""
    rgb, alpha = _rgb_alpha(img)
    h, w = alpha.shape
    found: list[tuple[int, int]] = []
    lines = [(rgb[y], alpha[y]) for y in np.linspace(h * 0.2, h * 0.8, 7).astype(int)]
    lines += [(rgb[:, x], alpha[:, x]) for x in np.linspace(w * 0.2, w * 0.8, 7).astype(int)]
    for line_rgb, line_a in lines:
        runs = _runs(line_rgb, line_a)
        for i in range(len(runs) - 2):
            (s0, l0, c0), (_s1, l1, c1), (_s2, l2, c2) = runs[i], runs[i + 1], runs[i + 2]
            outside = s0 == 0 or runs[i - 1][2] is None  # the stroke starts at the edge or after transparency
            if c0 == (0, 0, 0) and c1 == WALL_RGB and c2 == (13, 13, 13) and outside:
                found.append((l0 + l1, l2))
                break
    if not found:
        raise RefusalError("no stroke / wall / edge-ring frame found (not a 'No numbers' tile raster)")
    # A scan line that runs ALONG a stroke or the ring measures a long run: take the most common values
    # (lines that cross the frame square-on), and accept only a size that divides into whole tiles.
    margins = Counter(m for m, _ in found).most_common()
    sizes = Counter(p for _, p in found).most_common()
    margin = margins[0][0]
    if margins[0][1] * 2 <= len(found):
        raise RefusalError(f"no frame width agreed by most scan lines {dict(margins)}")
    ppt = next(
        (p for p, _n in sizes if p >= 8 and (w - 2 * margin) % p == 0 and (h - 2 * margin) % p == 0),
        None,
    )
    if ppt is None:
        raise RefusalError(f"image {w}x{h} px is not a whole number of tiles inside a {margin} px frame {dict(sizes)}")
    return margin, ppt, (w - 2 * margin) // ppt, (h - 2 * margin) // ppt


def read_tile_raster(img: np.ndarray) -> tuple[list[str], list[str]]:
    """Hens' 'No numbers' raster -> (rows of tile-grid characters, row 0 at the top; cells read by majority).

    A cell is one palette colour (>= 90 % of its inner area), or a MIX of palette colours only (an off-grid
    square: read by majority, listed in the second value, at most MAX_MIXED of them). A wall or stroke line
    inside a cell (an indoor wall plan, a diagonal wall) or a colour outside the palette refuses the picture."""
    margin, ppt, nx, ny = raster_geometry(img)
    rgb, alpha = _rgb_alpha(img)
    inset = max(1, int(round(ppt * 0.2)))
    rows = []
    bad: list[str] = []
    mixed: list[str] = []
    for j in range(ny):
        row = []
        for i in range(nx):
            y0, x0 = margin + j * ppt + inset, margin + i * ppt + inset
            a = alpha[y0 : y0 + ppt - 2 * inset, x0 : x0 + ppt - 2 * inset]
            c = rgb[y0 : y0 + ppt - 2 * inset, x0 : x0 + ppt - 2 * inset].reshape(-1, 3)
            vals, counts = np.unique(c[a.reshape(-1) > 0], axis=0, return_counts=True)
            keys = [tuple(int(v) for v in x) for x in vals]
            pal = [(n, k) for n, k in zip(counts.tolist(), keys, strict=True) if k in PALETTE]
            if sum(n for n, _ in pal) < 0.1 * a.size:
                row.append(".")  # outside: transparent, or the outer stroke / wall line of a notch
                continue
            n_top, key = max(pal)
            if n_top < CELL_UNIFORM * a.size:
                if sum(n for n, _ in pal) < CELL_UNIFORM * a.size:
                    bad.append(f"({i},{j})")
                    row.append("?")
                    continue
                mixed.append(f"({i},{j})")
            row.append(PALETTE[key])
        rows.append("".join(row))
    if bad:
        raise RefusalError(f"{len(bad)} cells crossed by a line or off the palette: {', '.join(bad[:6])}")
    if len(mixed) > MAX_MIXED:
        raise RefusalError(f"{len(mixed)} cells mix colours (not drawn on the 8 m grid): {', '.join(mixed[:6])}")
    return rows, mixed


def kind_centres(rows: list[str], kind: str) -> list[tuple[float, float]]:
    """Centre (metres) of every 4-connected group of ``kind`` cells."""
    mask = np.array([[c == kind for c in r] for r in rows], dtype=np.uint8)
    n, _labels, _stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=4)
    return [((float(cx) + 0.5) * CELL_M, (float(cy) + 0.5) * CELL_M) for cx, cy in cents[1:n]]


# --------------------------------------------------------------------------- zones (pure)
def keypad_zones(poly, width_m: float, height_m: float) -> list[dict]:
    """7 8 9 / 4 5 6 / 1 2 3 over the bbox cut in thirds, each at the centroid of its playable part."""
    out = []
    for r, row in enumerate(KEYPAD):
        for c, text in enumerate(row):
            x0, x1 = c * width_m / 3.0, (c + 1) * width_m / 3.0
            y0, y1 = r * height_m / 3.0, (r + 1) * height_m / 3.0
            part = clip_to_rect(poly, x0, y0, x1, y1)
            area, (cx, cy) = polygon_area_centroid(part)
            if area < ZONE_MIN_AREA_M2:
                continue
            if not point_in_polygon(poly, (cx, cy)):
                cx, cy = _nearest_inside(poly, (cx, cy), (x0, y0, x1, y1))
            out.append({"text": text, "pos_m": [_r1(cx), _r1(cy)]})
    return out


def _nearest_inside(poly, p, rect) -> tuple[float, float]:
    x0, y0, x1, y1 = rect
    best, best_d = p, math.inf
    for x in np.arange(x0 + 0.5, x1, 1.0):
        for y in np.arange(y0 + 0.5, y1, 1.0):
            if point_in_polygon(poly, (x, y)):
                d = (x - p[0]) ** 2 + (y - p[1]) ** 2
                if d < best_d:
                    best, best_d = (float(x), float(y)), d
    return best


def _r1(v: float) -> float:
    return round(float(v), 1) + 0.0


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "x"


# --------------------------------------------------------------------------- per map
@dataclass
class Result:
    map_id: str
    trace_key: str | None = None
    fit: GridFit | None = None
    fit_note: str = ""
    rows: list[str] | None = None
    clock: list[dict] = field(default_factory=list)
    words: list[dict] = field(default_factory=list)
    zones: list[dict] = field(default_factory=list)
    structures: list[dict] = field(default_factory=list)
    oriented: bool = False
    orient_note: str = ""
    raster_used: bool = False
    raster_note: str = ""
    compare: list[str] = field(default_factory=list)  # agreement / disagreement lines for the report
    missing_clock: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)

    @property
    def wrote_anything(self) -> bool:
        return bool(self.rows or self.zones)


Centres = dict[str, list[tuple[float, float]]]  # "main_building" / "killer_shack" -> centres


def _layout_centres(data: dict) -> Centres:
    out: Centres = {}
    for s in data.get("structures", []):
        if s["id"].startswith("layout_") and s["type"] in KIND_NAMES:
            out.setdefault(s["type"], []).append(polygon_area_centroid(s["polygon_m"])[1])
    return out


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _box_kind(label: str) -> str:
    return {"M": "main_building", "S": "killer_shack"}.get(label, "landmark")


def _ms(boxes: list[Box]) -> Centres:
    out: Centres = {}
    for b in boxes:
        if b.label in ("M", "S"):
            out.setdefault(_box_kind(b.label), []).append(b.centre)
    return out


def _nearest(p: tuple[float, float], others: list[tuple[float, float]]) -> float:
    return min((_dist(p, q) for q in others), default=math.inf)


def _agreement(ref: Centres, got: Centres) -> tuple[bool | None, list[str]]:
    """Does every M / S of ``ref`` have one of ``got`` within AGREE_M? (verdict, ["M 3 m", ...]); None when the
    two share no kind. One-sided on purpose: the trace sometimes marks two boxes of a kind where a picture has one."""
    common = [k for k in ("main_building", "killer_shack") if ref.get(k) and got.get(k)]
    if not common:
        return None, []
    worst = {k: max(_nearest(p, got[k]) for p in ref[k]) for k in common}
    lines = [f"{'M' if k == 'main_building' else 'S'} {worst[k]:.0f} m" for k in common]
    return all(worst[k] <= AGREE_M for k in common), lines


def choose_label_turn(
    entry: dict,
    shape: tuple[int, int],
    data: dict,
    frame: str,
    grid_turns: list[Transform],
    evidence: Centres,
    ev_name: str,
) -> tuple[Transform | None, str]:
    """The turn that places the trace's labels and boxes in our frame, and how it was chosen (or why not).

    The trace's labels follow Hens' sheet while its grid follows the wiki outline; on some maps the two are
    drawn turned against each other (seen: 180 deg on Garden of Joy and Family Residence), so the labels get
    their own turn: on a callouts frame "12" must be at the top middle, M / S must sit on the independent
    evidence (Hens' raster when its own shape decides its turn, else the wiki diagram), and the grid's own turn
    settles what is left. Plain turns only, unless none has the size (a drawing is never mirrored)."""
    W, H = float(data["width_m"]), float(data["height_m"])
    sized = [t for t in TRANSFORMS if dihedral(np.zeros((len(entry["grid"]), len(entry["grid"][0]))), t).shape == shape]
    cands = [t for t in sized if not t[1]] or sized
    steps: list[str] = []
    has12 = any(str(lab[0]) == "12" for lab in entry.get("labels", []))
    if frame == "callouts" and has12:
        cands = [t for t in cands if twelve_at_top(place_trace(entry, t)[0], W, H)]
        steps.append("'12' at the top middle (this frame follows Hens' classic sheet)")
        if not cands:
            return None, "DISAGREEMENT: no turn puts the trace's '12' at the top middle of this callouts frame"
    if evidence:
        verdicts = {t: _agreement(evidence, _ms(place_trace(entry, t)[1])) for t in cands}
        if any(v[0] is not None for v in verdicts.values()):
            agreeing = [t for t in cands if verdicts[t][0]]
            if not agreeing:
                detail = "; ".join(f"{transform_label(t)}: {', '.join(v[1])}" for t, v in verdicts.items() if v[1])
                return (
                    None,
                    f"DISAGREEMENT: the trace's M / S do not sit on {ev_name}'s under any allowed turn ({detail})",
                )
            cands = agreeing
            steps.append(f"M / S on {ev_name}'s")
    if len(cands) > 1:
        same = [t for t in cands if t in grid_turns]
        if len(same) == 1:
            cands = same
            steps.append("the turn of the trace's own grid")
    if len(cands) != 1:
        return None, f"{len(cands)} turns remain for the labels and nothing independent settles which"
    t = cands[0]
    how = "; ".join(steps) if steps else "the turn of the trace's own grid (no sheet orientation or M / S to check)"
    if grid_turns and t not in grid_turns:
        how += (
            f" - NOTE the trace's grid is drawn {transform_label(grid_turns[0])} from our frame but its labels "
            f"{transform_label(t)}: grid (wiki outline) and labels (Hens' sheet) are turned against each other in "
            f"the trace; the labels follow the sheet"
        )
    return t, f"{transform_label(t)} by {how}"


@dataclass
class RasterFit:
    rows: list[str]  # as read, the raster's own frame
    mixed: list[str]
    turns: list[Transform]  # turns that put it exactly on our grid's shape (plain first)
    note: str = ""


def fit_raster(raster: np.ndarray, ours_rows: list[str]) -> RasterFit | str:
    try:
        rrows, mixed = read_tile_raster(raster)
    except RefusalError as exc:
        return f"tile raster not read: {exc}"
    ours = np.array([[c != "." for c in r] for r in ours_rows], dtype=bool)
    rmask = np.array([[c != "." for c in r] for r in rrows], dtype=bool)
    fits = [
        t for t in TRANSFORMS if dihedral(rmask, t).shape == ours.shape and np.array_equal(dihedral(rmask, t), ours)
    ]
    if not fits:
        return (
            f"tile raster ({rmask.shape[1]}x{rmask.shape[0]} tiles, {int(rmask.sum())} playable) is a DIFFERENT SHAPE "
            f"from ours ({ours.shape[1]}x{ours.shape[0]}, {int(ours.sum())}) - kinds not used"
        )
    return RasterFit(rrows, mixed, [t for t in fits if not t[1]] or fits)


def _raster_turned(rf: RasterFit, t: Transform) -> list[str]:
    return ["".join(r) for r in dihedral(np.array([list(r) for r in rf.rows]), t)]


def _raster_ms(rf: RasterFit, t: Transform) -> Centres:
    rows = _raster_turned(rf, t)
    out: Centres = {}
    for kind, ch in (("main_building", "M"), ("killer_shack", "S")):
        c = kind_centres(rows, ch)
        if c:
            out[kind] = c
    return out


def import_map(data: dict, trace: dict, raster: np.ndarray | None) -> Result:
    mid = data["id"]
    res = Result(mid)
    found = trace_entry(trace, mid, data["name"])
    W, H = float(data["width_m"]), float(data["height_m"])
    poly = [tuple(p) for p in data["bounds_polygon_m"]]
    res.zones = keypad_zones(poly, W, H)
    if found is None:
        res.refusals.append("no entry in the callout trace")
        return res
    res.trace_key, entry = found
    try:
        mask = trace_mask(entry)
    except RefusalError as exc:
        res.refusals.append(str(exc))
        return res
    nx, ny = grid_shape(W, H)
    cov = cell_coverage(poly, nx, ny)
    fits = fit_grid(mask, cov)
    good = usable_fits(fits)
    if not good:
        best = fits[0] if fits else None
        res.refusals.append(
            f"trace grid {mask.shape[1]}x{mask.shape[0]} does not fit our {nx}x{ny} cells"
            + (
                f" (best {transform_label(best.t)}: {best.differing} cells differ)"
                if best
                else " (no turn has the size)"
            )
        )
        return res
    res.fit = good[0]
    res.rows = ["".join("#" if v else "." for v in r) for r in dihedral(mask, good[0].t)]
    kind = "exact" if good[0].exact else f"near-exact ({good[0].differing} partly covered cells differ)"
    ties = f"; {len(good)} turns fit equally (symmetric shape - the grid is the same for all)" if len(good) > 1 else ""
    res.fit_note = f"{kind}, {transform_label(good[0].t)}{ties}"

    rf: RasterFit | None = None
    if raster is not None:
        got = fit_raster(raster, res.rows)
        if isinstance(got, str):
            res.raster_note = got
        else:
            rf = got
    lay = _layout_centres(data)
    if rf is not None and len(rf.turns) == 1:
        evidence, ev_name = _raster_ms(rf, rf.turns[0]), "Hens' tile raster"
    else:
        evidence, ev_name = lay, "the wiki diagram"
    if rf is not None and len(rf.turns) == 1 and lay:
        ok, lines = _agreement(lay, evidence)
        if lines:
            res.compare.append(f"Hens raster vs wiki diagram: {', '.join(lines)} ({'agree' if ok else 'DISAGREE'})")

    frame = "callouts" if ".callouts." in ((data.get("overlay") or {}).get("image") or "") else "outline"
    t, how = choose_label_turn(entry, (ny, nx), data, frame, [f.t for f in good], evidence, ev_name)
    res.orient_note = how
    boxes: list[Box] = []
    if t is not None:
        res.oriented = True
        labels, boxes = place_trace(entry, t)
        _labels_and_boxes(res, data, labels, boxes)
        if evidence:
            ok, lines = _agreement(evidence, _ms(boxes))
            if lines and ev_name != "the wiki diagram":  # the wiki diagram's lines come from _labels_and_boxes
                res.compare.append(f"trace vs {ev_name}: {', '.join(lines)} ({'agree' if ok else 'DISAGREE'})")
            # the agreement is one-sided: say which trace boxes the evidence does NOT show
            for kind, pts in _ms(boxes).items():
                if kind in evidence:
                    lone = [p for p in pts if _nearest(p, evidence[kind]) > AGREE_M]
                    for p in lone:
                        res.compare.append(
                            f"the trace's {'M' if kind == 'main_building' else 'S'} box at ({p[0]:.0f},{p[1]:.0f}) "
                            f"has no counterpart on {ev_name} (added, unconfirmed)"
                        )
    else:
        res.refusals.append(f"clock / words / boxes refused: {how}")
    if rf is not None:
        _use_raster(res, rf, _ms(boxes))
    return res


def _labels_and_boxes(res: Result, data: dict, labels, boxes: list[Box]) -> None:
    W, H = float(data["width_m"]), float(data["height_m"])
    box_labels = {b.label for b in boxes}
    for text, x, y in labels:
        if not (-2.0 <= x <= W + 2.0 and -2.0 <= y <= H + 2.0):
            res.refusals.append(f"label {text!r} at ({x:.0f},{y:.0f}) lies outside the map - left out")
            continue
        item = {"text": text[:12], "pos_m": [_r1(x), _r1(y)]}
        if text.isdigit():
            res.clock.append(item)
        elif text in box_labels:
            continue  # drawn as the box's label
        else:
            res.words.append(item)
    res.clock.sort(key=lambda it: int(it["text"]))
    have = {int(it["text"]) for it in res.clock}
    res.missing_clock = [str(n) for n in range(1, 13) if n not in have]
    lay = _layout_centres(data)
    count: dict[str, int] = {}
    n_of = {lbl: sum(1 for b in boxes if b.label == lbl) for lbl in box_labels}
    for b in boxes:
        kind = _box_kind(b.label)
        if kind in lay:
            d = _nearest(b.centre, lay[kind])
            verdict = "agree" if d <= AGREE_M else "DISAGREE"
            res.compare.append(f"{b.label}: trace box vs wiki-diagram {kind} {d:.0f} m apart ({verdict}); not added")
            continue
        count[b.label] = count.get(b.label, 0) + 1
        base = {"main_building": "main_building", "killer_shack": "killer_shack"}.get(kind, _slug(b.label))
        sid = ID_PREFIX + base + (f"_{count[b.label]}" if n_of[b.label] > 1 else "")
        name = KIND_NAMES.get(kind, f"Landmark '{b.label}'")
        x0, y0 = max(0.0, b.x0), max(0.0, b.y0)
        x1, y1 = min(W, b.x1), min(H, b.y1)
        res.structures.append(
            {
                "id": sid,
                "type": kind,
                "name": f"{name} (callout trace, unverified)",
                "polygon_m": [[_r1(x0), _r1(y0)], [_r1(x1), _r1(y0)], [_r1(x1), _r1(y1)], [_r1(x0), _r1(y1)]],
                "floor": "ground",
                "solid": False,
                "fixed": False,
                "label": b.label[:8],
            }
        )


def _use_raster(res: Result, rf: RasterFit, trace_ms: Centres) -> None:
    chosen: Transform | None = rf.turns[0] if len(rf.turns) == 1 else None
    how = "its shape decides the turn"
    if chosen is None and trace_ms:
        ok = [t for t in rf.turns if _agreement(_raster_ms(rf, t), trace_ms)[0]]
        if len(ok) == 1:
            chosen, how = ok[0], f"of {len(rf.turns)} equal turns the one whose M / S sit on the trace's (placed above)"
    if chosen is None:
        detail = ""
        if trace_ms:
            per = [(t, _agreement(_raster_ms(rf, t), trace_ms)[1]) for t in rf.turns]
            detail = (
                " (its M / S vs the trace's: "
                + "; ".join(f"{transform_label(t)}: {', '.join(v)}" for t, v in per)
                + ")"
            )
        res.raster_note = (
            f"tile raster fits {len(rf.turns)} turns equally and nothing settles which{detail} - kinds not used"
        )
        return
    res.rows = _raster_turned(rf, chosen)
    res.raster_used = True
    mix = f"; {len(rf.mixed)} cells mix two colours (an off-grid square), read by majority" if rf.mixed else ""
    res.raster_note = f"tile raster kinds used ({transform_label(chosen)}: {how}; exact shape{mix})"


# --------------------------------------------------------------------------- JSON update
def apply_import(data: dict, res: Result, today: str, sources: list[dict], raster_source: str | None) -> dict:
    """New map dict; authored and ``layout_*`` entries are kept; previous ``callout_*`` entries are replaced."""
    out = dict(data)
    keep = [s for s in data.get("structures", []) if not s["id"].startswith(ID_PREFIX)]
    out["structures"] = keep + res.structures
    trace_src = "tools/final.json of ameljavaid/dbd-clock-overlay (MIT, github.com/ameljavaid/dbd-clock-overlay)"
    if res.rows is not None:
        src = f"'#' cells: {trace_src}, the DBD Wiki's shape, fitted to bounds_polygon_m ({res.fit_note})"
        if res.raster_used:
            src += (
                f"; cell kinds e / M / S / m / L: {raster_source} - 'm' = #262626 and 'L' = #404040 squares, their "
                "meaning (maze tile / other landmark tile) inferred, UNVERIFIED"
            )
        out["tile_grid"] = {
            "cell_m": CELL_M,
            "origin_m": [0.0, 0.0],
            "rows": res.rows,
            "source": src,
            "verified": False,
        }
    else:
        out.pop("tile_grid", None)
    out["callouts"] = {
        "clock": res.clock,
        "zones": res.zones,
        "words": res.words,
        "source": (
            (
                f"clock and words: {trace_src}, positions following Hens' callout sheets (clock system: 12 = top "
                "middle of the sheet, then clockwise; hens333.com/callouts); "
                if res.clock or res.words
                else ""
            )
            + "zones: computed by tools/import_callouts.py - this frame's bbox cut in thirds, keypad numbering "
            "7 8 9 / 4 5 6 / 1 2 3 (as on KaiserAleex's numbered-zone maps), each at the centroid of its playable part"
        ),
        "verified": False,
    }
    have = {(s.get("url"), s.get("title")) for s in out.get("sources", [])}
    out["sources"] = [*out.get("sources", []), *[s for s in sources if (s.get("url"), s.get("title")) not in have]]
    out["notes"] = _notes(data.get("notes"), res, today)
    MapData.model_validate(out)
    return out


def describe(res: Result) -> str:
    parts = []
    if res.rows is not None:
        parts.append(f"tile grid from the trace '{res.trace_key}' ({res.fit_note})")
        parts.append(res.raster_note or "no tile raster in the overlays folder")
    if res.oriented:
        miss = f", missing {' '.join(res.missing_clock)}" if res.missing_clock else ""
        parts.append(f"turn for labels / boxes: {res.orient_note}")
        parts.append(f"{len(res.clock)} clock numbers{miss}, {len(res.words)} words, {len(res.structures)} boxes added")
    parts.append(f"{len(res.zones)} keypad zones")
    if res.compare:
        parts.append("compared: " + "; ".join(res.compare))
    if res.refusals:
        parts.append("refused: " + "; ".join(res.refusals))
    return "; ".join(parts)


def _notes(prev: str | None, res: Result, today: str) -> str:
    text = (
        f"{NOTES_MARK} SOURCED: tools/final.json of ameljavaid/dbd-clock-overlay (MIT; grid = the DBD Wiki's shape in "
        f"8 m tiles, clock / word positions following Hens' callout sheets) and, for cell kinds, Hens' 'No numbers' "
        f"tile raster (owner's overlays folder, never committed). DERIVED by tools/import_callouts.py on {today}: "
        f"{describe(res)}. UNVERIFIED: a clock number is a statement about a picture (12 = top middle of the sheet) "
        f"and how this frame is turned against a trial is NOT known; boxes and cell kinds are ONE published "
        f"arrangement (structures solid=false, fixed=false); nothing here is a generator / gate / hatch candidate. "
        f"Nothing was checked in game."
    )
    before, _, after = (prev or "").partition(NOTES_MARK)
    # anything another tool wrote after an earlier paragraph of ours is kept (theirs start with a marker)
    starts = [i for i in (after.find(m) for m in OTHER_MARKS) if i >= 0]
    tail = after[min(starts) :] if starts else ""
    return " ".join(x for x in (before.strip(), " ".join(text.split()), tail.strip()) if x)


# --------------------------------------------------------------------------- CLI
def _overlays(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    from deadbymapper.config.paths import overlays_dir

    return overlays_dir()


def _raster_path(folder: Path, map_id: str) -> Path | None:
    return next(iter(sorted(folder.glob(f"{map_id}.tiles.*"))), None)


def _coverage_row(data: dict, res: Result | None, reason: str = "") -> str:
    structs = data.get("structures", [])
    has = {
        "grid": bool(data.get("tile_grid")),
        "kinds": bool(data.get("tile_grid")) and any(set(r) - {".", "#"} for r in data["tile_grid"]["rows"]),
        "clock": bool((data.get("callouts") or {}).get("clock")),
        "zones": bool((data.get("callouts") or {}).get("zones")),
        "M": any(s["type"] == "main_building" for s in structs),
        "S": any(s["type"] == "killer_shack" for s in structs),
    }
    marks = " ".join(f"{k}={'Y' if v else '-'}" for k, v in has.items())
    why = reason or ("; ".join(res.refusals) if res and res.refusals else "")
    return f"{data['id']:46} {marks}  {why}"


def main(argv: list[str] | None = None) -> int:
    from fetch_overlays import MANIFEST, dataset_filename, load_manifest

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--overlays", help="overlay folder (default: the app's overlays folder; read only)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--write", action="store_true", help="update data/maps/**.json")
    args = ap.parse_args(argv)
    folder = _overlays(args.overlays)
    manifest = load_manifest(MANIFEST)
    ds = next((d for d in manifest.datasets if d.name == DATASET_NAME), None)
    if ds is None:
        print(f"ERROR: the manifest lists no dataset {DATASET_NAME!r}")
        return 2
    trace_path = folder / dataset_filename(ds)
    if not trace_path.exists():
        print(f"ERROR: {trace_path} is missing - run tools/fetch_overlays.py --datasets-only")
        return 2
    trace = json.loads(trace_path.read_text(encoding="utf-8-sig"))
    today = dt.date.today().isoformat()
    table: list[str] = []
    for path in sorted(MAPS_DIR.rglob("*.json")):
        if path.name.startswith("_") or "_test" in path.parts:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        mid = data["id"]
        if args.only and mid not in args.only:
            continue
        if data["status"] != "partial" or not data.get("bounds_polygon_m"):
            reason = (
                f"status {data['status']}: no bounds to register to"
                if data["status"] == "stub"
                else f"status {data['status']}: never touched"
            )
            table.append(_coverage_row(data, None, reason))
            continue
        if len(data.get("floors") or [{}]) > 1:  # a file without floors has the model's one default floor
            # the trace is one flat grid; a multi-floor map's bounds are the FOOTPRINT of several floors
            # (tools/import_floors.py) - fitting a single-level grid to it would claim what no source says
            table.append(_coverage_row(data, None, "multi-floor: footprint only (tools/import_floors.py)"))
            continue
        rpath = _raster_path(folder, mid)
        raster = cv2.imread(str(rpath), cv2.IMREAD_UNCHANGED) if rpath else None
        res = import_map(data, trace, raster)
        if args.report or not args.write:
            print(f"{mid}: {describe(res)}")
        new = data
        if args.write and res.wrote_anything:
            entries = {e.variant: e for e in manifest.for_map(mid)}
            srcs = []
            if res.rows is not None or res.clock:
                srcs.append(
                    {"title": ds.title or DATASET_NAME, "url": ds.page_url or ds.url, "accessed": ds.fetched or today}
                )
            rsrc = None
            tiles = entries.get("tiles")
            if res.raster_used and tiles is not None:
                srcs.append(
                    {"title": f"{tiles.title or 'Hens tile raster'} - 'No numbers' tile raster", "url": tiles.page_url,
                     "accessed": tiles.fetched or today}
                )  # fmt: skip
                rsrc = f"Hens' 'No numbers' raster ({tiles.page_url}; {tiles.author})"
            new = apply_import(data, res, today, srcs, rsrc)
            path.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        table.append(_coverage_row(new if args.write else _preview(data, res, today), res))
    print("\ncoverage (after import):" if args.write else "\ncoverage (if written):")
    for line in table:
        print("  " + line)
    return 0


def _preview(data: dict, res: Result, today: str) -> dict:
    if not res.wrote_anything:
        return data
    return apply_import(data, res, today, [], "Hens' 'No numbers' raster")


if __name__ == "__main__":
    raise SystemExit(main())
