"""Map geometry for MapCanvas: outline, structures, the detail layer drawn from numbers (clock and keypad-zone
callouts, callout words, the tile grid) and the player's own reference image under it."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

from ...world.map_model import MapData
from .common import _f


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Even-odd rule."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def clip_to_polygon(
    a: tuple[float, float], b: tuple[float, float], poly: list[tuple[float, float]]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The parts of segment a-b that lie inside ``poly`` (any simple polygon, concave too)."""
    if len(poly) < 3:
        return [(a, b)]
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    ts = [0.0, 1.0]
    n = len(poly)
    for i in range(n):
        (px, py), (qx, qy) = poly[i], poly[(i + 1) % n]
        ex, ey = qx - px, qy - py
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((px - ax) * ey - (py - ay) * ex) / den
        u = ((px - ax) * dy - (py - ay) * dx) / den
        if 0.0 < t < 1.0 and -1e-9 <= u <= 1.0 + 1e-9:
            ts.append(t)
    ts.sort()
    out: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for t0, t1 in itertools.pairwise(ts):
        if t1 - t0 < 1e-9:
            continue
        tm = (t0 + t1) / 2
        if not _point_in_polygon(ax + tm * dx, ay + tm * dy, poly):
            continue
        p0 = (ax + t0 * dx, ay + t0 * dy)
        p1 = (ax + t1 * dx, ay + t1 * dy)
        if out and out[-1][1] == p0:
            out[-1] = (out[-1][0], p1)  # one line, not two pieces that meet
        else:
            out.append((p0, p1))
    return out


def _labels(items: Any) -> list[dict[str, Any]]:
    out = []
    for lab in items or ():
        x, y = _f(lab.pos_m[0], float("nan")), _f(lab.pos_m[1], float("nan"))
        if math.isfinite(x) and math.isfinite(y) and str(lab.text).strip():
            out.append({"t": str(lab.text).strip(), "x": round(x, 2), "y": round(y, 2)})
    return out


# Keypad zones: 7 8 9 / 4 5 6 / 1 2 3 -> (column, row), row 0 at the top of the map.
KEYPAD = {str(d): ((d - 1) % 3, 2 - (d - 1) // 3) for d in range(1, 10)}


def zone_dividers(
    zones: list[dict[str, Any]], w: float, h: float, outline: list[tuple[float, float]]
) -> list[dict[str, float]]:
    """The two vertical and two horizontal lines between the 3 x 3 keypad zones, clipped to the map
    outline. Placed halfway between the zone labels' columns / rows (the labels are the data); where a
    column or row has no label, at the thirds of the map box."""
    if w <= 0 or h <= 0:
        return []
    cols: dict[int, list[float]] = {}
    rows: dict[int, list[float]] = {}
    for z in zones:
        cr = KEYPAD.get(z["t"])
        if cr is not None:
            cols.setdefault(cr[0], []).append(z["x"])
            rows.setdefault(cr[1], []).append(z["y"])

    def cuts(centres: dict[int, list[float]], size: float) -> list[float]:
        mean = {k: sum(v) / len(v) for k, v in centres.items()}
        out = []
        for i in (0, 1):
            if i in mean and i + 1 in mean and mean[i] < mean[i + 1]:
                out.append((mean[i] + mean[i + 1]) / 2)
            else:
                out.append(size * (i + 1) / 3)
        return out

    poly = outline or [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    segs = []
    for x in cuts(cols, w):
        segs += clip_to_polygon((x, 0.0), (x, h), poly)
    for y in cuts(rows, h):
        segs += clip_to_polygon((0.0, y), (w, y), poly)
    return [{"x1": round(p[0], 2), "y1": round(p[1], 2), "x2": round(q[0], 2), "y2": round(q[1], 2)} for p, q in segs]


# Tile-grid squares drawn as REFERENCE (one published arrangement): which carry a letter.
TILE_REF_KINDS = "MSmL"
TILE_LETTERS = "MS"


def _merge_runs(edges: dict[float, list[tuple[float, float]]]) -> list[tuple[float, float, float]]:
    out = []
    for at, runs in edges.items():
        runs.sort()
        cur = list(runs[0])
        for a, b in runs[1:]:
            if abs(a - cur[1]) < 1e-9:
                cur[1] = b
            else:
                out.append((at, cur[0], cur[1]))
                cur = [a, b]
        out.append((at, cur[0], cur[1]))
    return out


def tile_view(grid: Any) -> dict[str, Any]:
    """The tile grid for MapCanvas: the lattice origin and cell, and the reference squares (main building,
    shack, maze tiles, landmarks) as OUTLINES of each connected group of cells - a dashed square around
    a 2 x 2 block, not four little squares - with a label spot on the group's most central cell."""
    if grid is None:
        return {}
    cell = _f(grid.cell_m, 8.0)
    x0, y0 = _f(grid.origin_m[0]), _f(grid.origin_m[1])
    rows = [str(r) for r in grid.rows]
    nr, nc = len(rows), len(rows[0]) if rows else 0
    seen: set[tuple[int, int]] = set()
    refs = []
    for r in range(nr):
        for c in range(nc):
            ch = rows[r][c]
            if ch not in TILE_REF_KINDS or (r, c) in seen:
                continue
            group, todo = set(), [(r, c)]
            seen.add((r, c))
            while todo:  # 4-connected cells of the same kind
                cr, cc = todo.pop()
                group.add((cr, cc))
                for nr_, nc_ in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr_ < nr and 0 <= nc_ < nc and (nr_, nc_) not in seen and rows[nr_][nc_] == ch:
                        seen.add((nr_, nc_))
                        todo.append((nr_, nc_))
            hor: dict[float, list[tuple[float, float]]] = {}
            ver: dict[float, list[tuple[float, float]]] = {}
            for cr, cc in group:
                if (cr - 1, cc) not in group:
                    hor.setdefault(cr, []).append((cc, cc + 1))
                if (cr + 1, cc) not in group:
                    hor.setdefault(cr + 1, []).append((cc, cc + 1))
                if (cr, cc - 1) not in group:
                    ver.setdefault(cc, []).append((cr, cr + 1))
                if (cr, cc + 1) not in group:
                    ver.setdefault(cc + 1, []).append((cr, cr + 1))
            segs = [
                {"x1": x0 + a * cell, "y1": y0 + at * cell, "x2": x0 + b * cell, "y2": y0 + at * cell}
                for at, a, b in _merge_runs(hor)
            ] + [
                {"x1": x0 + at * cell, "y1": y0 + a * cell, "x2": x0 + at * cell, "y2": y0 + b * cell}
                for at, a, b in _merge_runs(ver)
            ]
            mr = sum(g[0] for g in group) / len(group)
            mc = sum(g[1] for g in group) / len(group)
            lr, lc = min(group, key=lambda g: ((g[0] - mr) ** 2 + (g[1] - mc) ** 2, g))
            refs.append(
                {
                    "k": ch,
                    "letter": ch if ch in TILE_LETTERS else "",
                    "segs": [{k: round(v, 2) for k, v in s.items()} for s in segs],
                    "x": round(x0 + (lc + 0.5) * cell, 2),
                    "y": round(y0 + (lr + 0.5) * cell, 2),
                }
            )
    return {"cell": cell, "x0": x0, "y0": y0, "rows": rows, "refs": refs, "verified": bool(grid.verified)}


# A layout-diagram structure and the tile grid's squares are two readings of the same published
# arrangement, about a metre apart: drawn together they double every dashed line. The grid wins.
_GRID_KIND_OF = {"main_building": "M", "killer_shack": "S", "tile": "m"}


def _drawn_by_grid(s: Any, grid_kinds: set[str]) -> bool:
    return (not s.fixed) and s.id.startswith("layout_") and _GRID_KIND_OF.get(s.type, "") in grid_kinds


EMPTY_MAP_VIEW: dict[str, Any] = {
    "id": "",
    "name": "",
    "realm": "",
    "status": "",
    "multiFloor": False,
    "w": 0.0,
    "h": 0.0,
    "bounds": [],
    "structures": [],
    "clock": [],
    "zones": [],
    "words": [],
    "zoneLines": [],
    "calloutsVerified": False,
    "tiles": {},
}


def map_view(mp: MapData | None) -> dict[str, Any]:
    """Map geometry for MapCanvas (ground floor only), with the detail layer drawn from numbers: clock
    and keypad-zone callouts, callout words, the tile grid (lattice + reference squares) and structure
    labels. Which of them is drawn is the player's choice (settings.ui.map_callouts / map_tiles)."""
    if mp is None:
        return dict(EMPTY_MAP_VIEW)
    w, h = _f(mp.width_m), _f(mp.height_m)
    outline = [(_f(x), _f(y)) for x, y in (mp.bounds_polygon_m or [])]
    co = mp.callouts
    zones = _labels(co.zones) if co is not None else []
    grid_kinds = set("".join(mp.tile_grid.rows)) if mp.tile_grid is not None else set()
    return {
        "id": mp.id,
        "name": mp.name,
        "realm": mp.realm,
        "status": mp.status,
        # two floors in one frame: an area at most (localizer.MULTI_FLOOR_AREA_ONLY), never zoomed on
        "multiFloor": bool(mp.is_multi_floor),
        "w": w,
        "h": h,
        "bounds": [{"x": x, "y": y} for x, y in outline],
        "structures": [
            {
                "type": s.type,
                "solid": bool(s.solid),
                # False = a structure whose spot varies from trial to trial (the layout diagrams'
                # main building / shack / maze tiles): the LIVE pane draws it only as REFERENCE (dashed,
                # dim, no fill) and only under the tiles switch - one possible layout must not look like
                # this trial's (review 5; the owner asked for care here).
                "fixed": bool(s.fixed),
                "ref": not s.fixed,
                "name": s.name or "",
                "label": (s.label or "").strip(),
                "points": [{"x": _f(x), "y": _f(y)} for x, y in s.polygon_m],
            }
            for s in mp.structures
            if s.floor == "ground" and not _drawn_by_grid(s, grid_kinds)
        ],
        "clock": _labels(co.clock) if co is not None else [],
        "zones": zones,
        "words": _labels(co.words) if co is not None else [],
        "zoneLines": zone_dividers(zones, w, h, outline) if zones else [],
        "calloutsVerified": bool(co.verified) if co is not None else False,
        "tiles": tile_view(mp.tile_grid),
    }


def overlay_view(mp: MapData | None, folder: Path) -> dict[str, Any]:
    """What MapCanvas needs to draw the player's own reference image under the vector layer.

    Empty when the map has no overlay or the file is not in the overlays folder (silently: the
    image is personal and optional). Only the FILE NAME from the map data is used, so map JSON can
    never point the UI outside the overlays folder.
    """
    ov = getattr(mp, "overlay", None) if mp is not None else None
    if ov is None:
        return {}
    name = Path(str(ov.image)).name
    path = folder / name
    if not name or not path.is_file():
        return {}
    a, b, c, d, e, f = (float(v) for v in ov.px_to_m)
    if not all(math.isfinite(v) for v in (a, b, c, d, e, f)) or abs(a * e - b * d) < 1e-12:
        return {}  # degenerate affine: nothing sensible to draw
    from PySide6.QtCore import QUrl  # the one Qt helper here: a file URL exactly as QML resolves it

    return {
        "mapId": mp.id if mp is not None else "",
        "url": QUrl.fromLocalFile(str(path)).toString(),
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "e": e,
        "f": f,
        "opacity": min(max(float(ov.opacity), 0.0), 1.0),
        "calibrated": bool(getattr(ov, "calibrated", True)),
        "source": str(getattr(ov, "source", None) or ""),
    }


def route_map_view(mp: MapData | None, folder: Path) -> dict[str, Any]:
    """Outline, structures and the reference underlay of any map (the selected route's, Routes page)."""
    # the map's own candidate spots: the stops of a well-placed route sit on them
    gens = [
        {"x": _f(g.pos_m[0]), "y": _f(g.pos_m[1])}
        for g in (getattr(mp, "generators", None) or [])
        if getattr(g, "floor", "ground") == "ground"
    ]
    gates = [
        {"x": _f(g.pos_m[0]), "y": _f(g.pos_m[1]), "facing": _f(getattr(g, "facing_deg", None), -1.0)}
        for g in (getattr(mp, "exit_gates", None) or [])
    ]
    return {"map": map_view(mp), "underlay": overlay_view(mp, folder), "gens": gens, "gates": gates}
