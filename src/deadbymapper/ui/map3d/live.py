"""The 3-D map as the app draws it (lane m14/ui): what is honestly known, as tilted low-poly layers.

Pure: no Qt, no I/O. The bridge calls it ON CHANGE only (a new map, the floor shown, the tiles switch, a
learned or perceived spot, a pinned find, new observed walls, a turn on the Maps page) - never per frame.

THE PROJECTION (docs/UI_DESIGN.md "3-D map"): the map seen from the south, tilted ``TILT_DEG`` above the ground,
parallel (no perspective), yaw 0 on the pane:

    px = ox + x * s
    py = oy + (y * sin(t) - z * Z_EXAG * cos(t)) * s

Ground y is squashed by sin(t), height goes straight up, exaggerated by ``Z_EXAG`` (a drawing style: walls and
symbols read at a glance; nothing is measured from it). px(x) and py(y) stay SEPARABLE: on the ground (z = 0) it
is the 2-D pane's own mapping with a smaller y scale (sy = s * sin t), so every 2-D layer - the dot, the trail,
the soft regions, the badges, the hit test, the lock zoom - keeps its code and only uses ``sy`` for y. Faces are
returned in GROUND METRES (u, v) = (x, y - z * ZK) with ZK = Z_EXAG * cos t / sin t, so the canvas maps them with
the same px = ox + u * s, py = oy + v * sy as the ground: a ground point (z = 0) lands exactly where the 2-D layers
draw it. That is the honesty guarantee: everything that depends on the position is still drawn by the 2-D layers,
gated by the same rules; the 3-D layers only add what does not depend on where the player is (or did not when it
was pinned): the map, the reference buildings, learned spots, pinned finds, observed walls.

The Maps page may turn the model (``Turn``: a yaw about the map's middle, then the same tilt); the pane never does.

Three layers, each a painter-ordered list of faces (``{"p", "h", "fill", "stroke", "dash", "line"}``):
  ``base``     the map: the ground, the outer wall (``OUTER_WALL_H``; the NEAR - south-facing - wall cut low so it
               never hides the floor), buildings with three tones (roof lightest, south wall mid, sides and inside
               darkest) and a short ground shadow; reference buildings / shack / tiles filled translucent with a
               dashed edge ("reference, may differ"); two-floor maps as floor PLATES with a visible gap (unknown
               floor = every plate a ghost, nothing preferred; a chosen floor solid, the other at 25 %);
  ``objects``  generator and gate spots as models standing on the ground - learned ones with their confidence
               (more transparent when less sure), perceived ones (worked on, seen) full; a generator has a base
               mark (a flat diamond) at its true spot; the player's finds of this trial (dropped pallets, vaults,
               gates, basement, generators) ONLY where they have a pin, an approximate pin in reference styling;
               authored candidate spots get no model (the 2-D hollow diamond already says "possible");
  ``walls``    walls the depth lane observed (``ObservedMap``, ROUTE frame), extruded and fading in with
               their confidence ("painted" while walking) - see ``ObservedMap`` for the contract.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from deadbymapper.world.map_model import MapData

from . import mesh
from .mesh import Face, Part, Vec3
from .project import PAINT, REF_EDGE, shade
from .scene import PROP_SCALE, STRUCT_HEIGHT, PlayerLevel, build_scene, level_heights

# ------------------------------------------------------------------------------------------- the view
TILT_DEG = 45.0  # the view's angle above the ground
Z_EXAG = 1.8  # heights drawn 1.8x (a drawing style; nothing is read off it)
_T = math.radians(TILT_DEG)
SQUASH = math.sin(_T)  # screen y per metre of ground y, against screen x per metre of ground x
ZK = Z_EXAG * math.cos(_T) / math.sin(_T)  # ground metres (of v) per metre of height
_TOWARD = (0.0, math.cos(_T), math.sin(_T))  # from the scene toward the camera (south, above)
# Room the canvas keeps above the map for heights (metres of height): the tallest symbol (a generator at
# PROP_SCALE) - constant per map so a new find never re-fits (moves) the map.
Z_RESERVE = 5.0
# symbol scale per model: objects are SYMBOLS, not to scale (a 1.6 m generator would be 5 px on a whole map)
SYMBOL_SCALE = {"generator": PROP_SCALE, "pallet_down": 2.0, "pallet_up": 2.0, "window": 1.6, "exit_gate": 1.0}
GEN_TOP_M = 1.9 * PROP_SCALE  # a generator model's top (its badge stands on it)
SYMBOL_M = 1.6 * PROP_SCALE  # a generator model's width: the canvas shows models only where this is >= ~10 px
FIND_MODEL = {
    "generator": "generator",
    "exit_gate": "exit_gate",
    "pallet": "pallet_down",
    "vault": "window",
    "basement": "basement",
}
OUTER_WALL_H = 3.5  # the map's outer wall (drawing style: it reads as a wall, not a kerb)
NEAR_WALL_H = 0.5  # ... where it faces the viewer: cut low, it never hides the floor
NEAR_NY = 0.35  # an outer-wall piece whose outward normal points this much south is "near"
WALL_PIECE_M = 6.0  # outer-wall pieces at most this long (the painter sorts pieces, not one wall round the map)
MULTI_STOREY_M = 7.0  # a two-floor map's floors this far apart (drawing style: the gap between the plates reads)
PLATE_T = 1.0  # an upper floor's plate thickness (drawing style: its south edge reads as a plate)
GRID_M = 8.0  # the ground grid drawn into a TURNED model (yaw 0: the canvas draws its own 8 m grid)
OTHER_FLOOR_ALPHA = 0.25  # the floor not shown (a two-floor map with a floor chosen)
WALL_H = 2.0  # an observed wall whose height was not measured (drawing style)
MAX_CELLS = 600  # observed cells drawn at most (the lane should send polylines; cells are a fallback)
CONF_MIN_ALPHA = 0.3  # a learned spot at confidence 0 is drawn at 30 % (still there, clearly unsure)
REF_FILL = "m3dRefFill"
SHADOW = "m3dShadow"
WALL_TOP = "m3dWallTop"
# three tones per solid: roof / top lightest, a south-facing wall mid, sides and inside darkest
TONE_TOP, TONE_SOUTH, TONE_SIDE = 1.0, 0.74, 0.52
TONE_TOP_FAR = 0.86  # a roof slope facing away (north): the ridge reads
# painter buckets within a level: floors, shadows on them, everything else, roofs
SUB = {"slab": 0.0, "shadow": 0.5, "roof": 2.0}


def view_params() -> dict[str, float]:
    """What the canvas needs to draw the faces and the 2-D layers on one ground: y squash, height per v metre."""
    return {
        "squash": round(SQUASH, 6),
        "zk": round(ZK, 6),
        "genTop": round(ZK * GEN_TOP_M, 3),
        "symbolM": SYMBOL_M,
    }


@dataclass(frozen=True)
class Turn:
    """The Maps page's turn: a yaw (degrees, clockwise seen from above) about the map's middle; the turned map's
    bounding box starts at (0, 0) and is ``w`` x ``h``. The pane never turns (yaw 0 keeps px / py separable)."""

    yaw_deg: float
    cx: float
    cy: float
    w: float
    h: float

    @classmethod
    def of(cls, m: MapData, yaw_deg: float) -> Turn | None:
        yaw = float(yaw_deg) % 360.0
        if abs(yaw) < 1e-6 or abs(yaw - 360.0) < 1e-6:
            return None
        w, h = float(m.width_m or 96.0), float(m.height_m or 96.0)
        c, s = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
        return cls(yaw, w / 2, h / 2, w * c + h * s, w * s + h * c)

    def pt(self, p: Vec3) -> Vec3:
        a = math.radians(self.yaw_deg)
        c, s = math.cos(a), math.sin(a)
        x, y = p[0] - self.cx, p[1] - self.cy
        return (self.w / 2 + x * c - y * s, self.h / 2 + x * s + y * c, p[2])

    def n(self, v: Vec3) -> Vec3:
        a = math.radians(self.yaw_deg)
        c, s = math.cos(a), math.sin(a)
        return (v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2])


def ground(x: float, y: float, z: float = 0.0) -> tuple[float, float]:
    """(u, v) ground metres of a point at height z (yaw 0): the canvas draws it at (ox + u s, oy + v sy)."""
    return x, y - ZK * z


def unground(u: float, v: float, z: float = 0.0) -> tuple[float, float]:
    """The inverse of ``ground`` for a point known to be at height z."""
    return u, v + ZK * z


# ------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class Spot:
    """A generator or exit-gate spot to stand a model on. ``source``: "learned" (from the player's own trials;
    ``conf`` 0..1), "perceived" (worked on / seen this trial), "reference" (an authored candidate: no model)."""

    id: str
    kind: str  # "generator" | "exit_gate"
    x: float
    y: float
    source: str = "learned"
    conf: float = 1.0
    state: str = ""  # generator: candidate / spawned / completed / regressing; gate: candidate / found / ...
    facing: float = -1.0  # gate: degrees, -1 = not known
    floor: str | None = "ground"


@dataclass(frozen=True)
class Find:
    """A find of this trial WITH a pin in map metres (bridge.discovered, frame "map"); ``approx`` = pinned under
    an estimate (drawn as reference)."""

    id: str
    kind: str
    x: float
    y: float
    approx: bool = False
    facing: float = -1.0


@dataclass(frozen=True)
class ObservedWall:
    """One wall the depth lane observed: a polyline in the TRIAL'S ROUTE FRAME (metres, +x right, +y down,
    heading 0 = up - ``localization/track.py``), with how sure it is."""

    pts: tuple[tuple[float, float], ...]  # at least two points
    confidence: float  # 0..1 (from log-odds: p = 1 / (1 + exp(-l)))
    height_m: float | None = None  # None = not measured -> WALL_H


@dataclass(frozen=True)
class ObservedMap:
    """THE CONTRACT with the depth lane (``localization/local_map.py``): what it has seen of walls around the
    player, in the ROUTE frame. Plain data, no numpy: the bridge compares it with ``seq`` and rebuilds the walls
    layer only when it changed.

    ``walls``: polylines (preferred: few, merged). ``cells``: occupied cells as (x, y, confidence) centres of
    ``cell_m`` squares - a fallback, at most ``MAX_CELLS`` are drawn (merge to >= 1 m first;
    ``cells_from_grid`` does it from a log-odds grid). Shown on the map only while the 2-D pane draws a DOT
    (through the pose's route -> map transform); otherwise in the "around you" inset, centred on the player."""

    seq: int
    walls: tuple[ObservedWall, ...] = ()
    cells: tuple[tuple[float, float, float], ...] = ()
    cell_m: float = 1.0
    ts_ns: int = 0


def cells_from_grid(
    logodds: Sequence[Sequence[float]],
    x0: float,
    y0: float,
    cell_m: float,
    *,
    threshold: float = 1.0,
    merge_m: float = 1.0,
    max_cells: int = MAX_CELLS,
) -> tuple[tuple[tuple[float, float, float], ...], float]:
    """(cells, cell size) for ``ObservedMap.cells`` from a log-odds grid (row = y, column = x; cell (0, 0)'s
    corner at (x0, y0)): cells at or above ``threshold`` merged into ``merge_m`` squares (the strongest cell
    decides), strongest first, at most ``max_cells``. Pure Python (accepts nested lists or a numpy array)."""
    k = max(1, int(round(merge_m / cell_m)))
    best: dict[tuple[int, int], float] = {}
    for j, row in enumerate(logodds):
        for i, v in enumerate(row):
            lv = float(v)
            if lv >= threshold:
                key = (i // k, j // k)
                if lv > best.get(key, -1e9):
                    best[key] = lv
    size = k * cell_m
    out = [
        (x0 + (bi + 0.5) * size, y0 + (bj + 0.5) * size, 1.0 / (1.0 + math.exp(-lv))) for (bi, bj), lv in best.items()
    ]
    out.sort(key=lambda c: -c[2])
    return tuple(out[:max_cells]), size


# ------------------------------------------------------------------------------------------- helpers
def with_alpha(colour: str, a: float) -> str:
    """#AARRGGBB / #RRGGBB with its alpha multiplied by ``a`` (0..1)."""
    h = colour.lstrip("#")
    base, rgb = (int(h[:2], 16), h[2:]) if len(h) == 8 else (255, h)
    return f"#{max(0, min(255, round(base * a))):02X}{rgb.upper()}"


def conf_alpha(conf: float) -> float:
    return CONF_MIN_ALPHA + (1.0 - CONF_MIN_ALPHA) * max(0.0, min(1.0, conf))


def spot_conf(sigma_m: float) -> float:
    """How sure a learned spot is, from its spread: 1.0 at <= 2 m, 0.5 at 4 m, 0.25 at 8 m."""
    return 1.0 if sigma_m <= 2.0 else max(0.0, min(1.0, 2.0 / sigma_m)) if sigma_m > 0 else 0.0


# (part, level, style, group): ``group`` = the nearness of a model's foot (objects are sorted model by model)
Styled = tuple[Part, int, dict, float | None]


def _near(p: Vec3) -> float:
    """Larger = nearer the camera (south, above)."""
    return p[1] * _TOWARD[1] + p[2] * _TOWARD[2]


def _project(items: Iterable[Styled], turn: Turn | None = None) -> list[dict]:
    """Painter's order (level, model, floors / shadows / other / roofs, far to near) with back-face culling; faces
    edge-on to the view (an east / west wall at yaw 0) have no area and are dropped (their edges are other
    faces' edges). Two-sided faces seen from behind are the INSIDE: darkest tone."""
    out: list[tuple[tuple[int, float, float, float], dict]] = []
    for part, level, style, group in items:
        sub = style.get("sub", SUB.get(part.kind, 1.0))
        for f in part.faces:
            pts = f.pts if turn is None else tuple(turn.pt(p) for p in f.pts)
            n = f.normal if turn is None else turn.n(f.normal)
            inside = False
            if not f.is_line:
                d = n[0] * _TOWARD[0] + n[1] * _TOWARD[1] + n[2] * _TOWARD[2]
                if abs(d) < 1e-6:
                    continue
                if d < 0:
                    if not f.two_sided:
                        continue
                    n, inside = (-n[0], -n[1], -n[2]), True
            fill = style.get("fill")
            if fill is not None and not f.is_line and not style.get("flat"):
                fill = shade(fill, _tone(n, inside))
            holes = f.holes if turn is None else tuple(tuple(turn.pt(p) for p in h) for h in f.holes)
            k = len(pts)
            c = (sum(p[0] for p in pts) / k, sum(p[1] for p in pts) / k, sum(p[2] for p in pts) / k)
            out.append(
                (
                    (level, group if group is not None else 0.0, sub, _near(c)),
                    {
                        "p": _ring(pts),
                        "h": [_ring(h) for h in holes],
                        "fill": fill if (fill is not None and not f.is_line) else "transparent",
                        "stroke": style["stroke"],
                        "dash": bool(style.get("dash")),
                        "line": f.is_line,
                    },
                )
            )
    out.sort(key=lambda t: t[0])
    return [it for _, it in out]


def _ring(pts: Sequence[Vec3]) -> list[float]:
    return [round(c, 3) for p in pts for c in (p[0], p[1] - ZK * p[2])]


def _tone(n: Vec3, inside: bool) -> float:
    if n[2] > 0.7:
        return TONE_TOP_FAR if n[1] < -0.1 else TONE_TOP
    if inside or n[1] < 0.2:
        return TONE_SIDE
    return TONE_SOUTH


def _outer_wall(poly: Sequence[Sequence[float]]) -> tuple[Part, Part]:
    """The map's outer wall in pieces: ``OUTER_WALL_H`` high, ``NEAR_WALL_H`` where it faces the viewer (south),
    plus its top edges (the line the eye follows round the map)."""
    pp = [(float(p[0]), float(p[1])) for p in poly]
    ccw = mesh.signed_area(pp) > 0
    faces: list[Face] = []
    tops: list[Face] = []
    for i in range(len(pp)):
        (x0, y0), (x1, y1) = pp[i], pp[(i + 1) % len(pp)]
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            continue
        nx, ny = (dy / ln, -dx / ln) if ccw else (-dy / ln, dx / ln)
        h = NEAR_WALL_H if ny > NEAR_NY else OUTER_WALL_H
        k = max(1, math.ceil(ln / WALL_PIECE_M))
        for j in range(k):
            a, b = j / k, (j + 1) / k
            pa, pb = (x0 + dx * a, y0 + dy * a), (x0 + dx * b, y0 + dy * b)
            q = ((pa[0], pa[1], 0.0), (pb[0], pb[1], 0.0), (pb[0], pb[1], h), (pa[0], pa[1], h))
            faces.append(Face(q, (nx, ny, 0.0), two_sided=True))
            tops.append(mesh.line((pa[0], pa[1], h), (pb[0], pb[1], h)))
    return Part("outer_wall", "wall_low", 0, tuple(faces)), Part("outer_top", "wall_low", 0, tuple(tops))


def _shadow(poly: Sequence[Sequence[float]], h: float) -> Part:
    """A short ground shadow: the footprint moved down-right on screen (east and a little south)."""
    dx, dy = 0.28 * h, 0.18 * h
    return Part("shadow", "slab", 0, (mesh.slab([(p[0] + dx, p[1] + dy) for p in poly], 0.01),))


# ------------------------------------------------------------------------------------------- layers
def base_layer(
    m: MapData,
    theme: Mapping[str, object],
    *,
    level: int | None = None,
    reference: bool = True,
    pos_m: tuple[float, float] | None = None,
    turn: Turn | None = None,
) -> list[dict]:
    """The map itself. ``level``: the floor on view (two-floor maps; None = not known: every floor a ghost).
    ``reference``: draw the reference buildings (the 2-D rule: on the live pane only under the tiles switch).
    ``pos_m``: only while the 2-D pane draws a DOT - the building it is in loses its roof (cut-away).
    ``turn``: the Maps page's yaw (None on the pane)."""
    if not m.floors:
        return []
    t = lambda k: str(theme[k])  # noqa: E731
    multi = m.is_multi_floor
    storey = _storey(m)
    scene = build_scene(m, PlayerLevel(level if multi else 0, pos_m=pos_m), candidates=False, storey=storey)
    ref_ids = {s.id for s in m.structures if not s.fixed}
    items: list[Styled] = []
    for pp in scene.parts:
        if pp.owner.startswith("floor:"):
            continue  # the floors and the outer wall are drawn below (plates / the wall in pieces)
        if pp.vis == "hidden":
            continue
        is_ref_struct = pp.owner.startswith("structure:") and pp.owner.split(":", 1)[1] in ref_ids
        if is_ref_struct and not reference:
            continue
        items.append((pp.part, pp.level, _base_style(pp, is_ref_struct, theme), None))
    lz = level_heights(m, storey) if m.floors else (0.0,)
    if turn is not None and m.bounds_polygon_m:
        # a turned model draws its own ground and 8 m grid (at yaw 0 the canvas's 2-D ground and grid are the floor)
        items.extend(_ground(m, t))
    if not multi:
        poly = m.floors[0].bounds_polygon_m or m.bounds_polygon_m
        if poly:
            wall, tops = _outer_wall(poly)
            items.append((wall, 0, {"fill": t("m3dStruct"), "stroke": t("m3dEdge")}, None))
            items.append((tops, 0, {"fill": None, "stroke": t(WALL_TOP)}, None))
        # short ground shadows under what stands up (a reference building's at half strength)
        for s in m.structures:
            if s.id in ref_ids and not reference:
                continue
            h = _struct_h(s.type)
            if h <= 0 or len(s.polygon_m) < 3:
                continue
            a = 0.5 if s.id in ref_ids else 1.0
            sh = {"fill": with_alpha(t(SHADOW), a), "stroke": "transparent", "flat": True, "sub": SUB["shadow"]}
            items.append((_shadow(s.polygon_m, h), m.floor_index(s.floor), sh, None))
    else:
        for i, f in enumerate(m.floors):
            poly = f.bounds_polygon_m or (m.bounds_polygon_m if i == 0 else None)
            if not poly:
                continue
            pl = [tuple(p) for p in poly]
            z = lz[i]
            faces = [mesh.slab(pl, z, f.holes_m)] if i == 0 else mesh.prism(pl, z - PLATE_T, z)
            if i > 0:  # the plate floats: dashed plumb lines from the ground to its corners show the gap
                faces += [mesh.line((p[0], p[1], 0.0), (p[0], p[1], z - PLATE_T)) for p in pl[:8]]
            if level is None:  # not known: every floor a ghost plate, nothing preferred
                style = {
                    "fill": with_alpha(t("m3dSlabRef"), 0.35 if i == 0 else 0.8),
                    "stroke": t("m3dGhost"),
                    "dash": True,
                }
            elif f.bounds_polygon_m is not None and not f.verified:
                style = {"fill": t("m3dSlabRef"), "stroke": t(REF_EDGE), "dash": True}
            else:
                style = {"fill": t("m3dSlab"), "stroke": t("mapStroke"), "dash": False}
            if level is not None and i != level:
                style = {
                    **style,
                    "fill": with_alpha(style["fill"], OTHER_FLOOR_ALPHA),
                    "stroke": with_alpha(style["stroke"], OTHER_FLOOR_ALPHA),
                }
            style["sub"] = SUB["slab"] if i == 0 else 1.0
            items.append((Part(f"plate{i}", "slab", 0, tuple(faces)), i, style, None))
    return _project(items, turn)


def _ground(m: MapData, t: Callable[[str], str]) -> list[Styled]:
    """The ground of a turned model: the outline's floor and the 8 m grid clipped to the map's box."""
    poly = [tuple(p) for p in m.bounds_polygon_m]
    w, h = float(m.width_m or 96.0), float(m.height_m or 96.0)
    out: list[Styled] = [
        (
            Part("ground", "slab", 0, (mesh.slab(poly, 0.0),)),
            0,
            {"fill": t("mapFillGlass"), "stroke": t("mapStroke"), "flat": True},
            None,
        )
    ]
    lines = [mesh.line((x, 0.0, 0.0), (x, h, 0.0)) for x in _steps(w)]
    lines += [mesh.line((0.0, y, 0.0), (w, y, 0.0)) for y in _steps(h)]
    out.append((Part("grid", "slab", 0, tuple(lines)), 0, {"fill": None, "stroke": t("lattice"), "sub": 0.25}, None))
    return out


def _steps(length: float) -> list[float]:
    return [i * GRID_M for i in range(1, int(length // GRID_M) + 1) if i * GRID_M < length - 1e-6]


def _struct_h(kind: str) -> float:
    if kind in ("main_building", "building", "killer_shack"):
        return mesh.STOREY_M + mesh.ROOF_RISE_M
    return STRUCT_HEIGHT.get(kind, 1.5) if kind not in ("basement", "stairs") else 0.0


def _base_style(pp, is_ref_struct: bool, theme: Mapping[str, object]) -> dict:
    t = lambda k: str(theme[k])  # noqa: E731
    if pp.vis == "ghost":
        return {
            "fill": with_alpha(t("m3dSlabRef"), 0.5) if pp.part.kind == "slab" else None,
            "stroke": t("m3dGhost"),
            "dash": True,
        }
    if is_ref_struct:
        # a published arrangement, not this trial's: filled enough to read as a volume, dashed edge
        return {"fill": t(REF_FILL), "stroke": t(REF_EDGE), "dash": True}
    if pp.honesty == "reference":
        fill = t("m3dSlabRef") if pp.part.kind == "slab" else t(REF_FILL)
        return {"fill": fill, "stroke": t(REF_EDGE), "dash": True}
    fill_tok, edge_tok = PAINT.get(pp.part.paint, PAINT["struct"])
    return {"fill": t(fill_tok) if fill_tok else None, "stroke": t(edge_tok), "dash": False}


GEN_FILL = {"completed": "genDone", "regressing": "genRegress"}
BASE_MARK_M = 2.6  # a generator's base mark: a flat diamond this far from its middle to a corner


def object_layer(
    m: MapData,
    theme: Mapping[str, object],
    spots: Iterable[Spot],
    finds: Iterable[Find],
    *,
    turn: Turn | None = None,
) -> list[dict]:
    """Models standing on the ground: learned / perceived generator and gate spots, then the pinned finds."""
    t = lambda k: str(theme[k])  # noqa: E731
    lz = level_heights(m, _storey(m)) if m.floors else (0.0,)
    floor_of = {f.id: i for i, f in enumerate(m.floors)}
    items: list[Styled] = []
    placed: list[tuple[str, float, float]] = []

    def foot(x: float, y: float, z: float) -> float:
        return _near(turn.pt((x, y, z)) if turn is not None else (x, y, z))

    def put(kind: str, x: float, y: float, yaw: float, style: dict, floor: str | None = "ground") -> None:
        factory = mesh.MODEL_LIBRARY.get(kind)
        if factory is None:
            return
        lvl = floor_of.get(floor or "", 0)
        z = lz[min(lvl, len(lz) - 1)]
        k = SYMBOL_SCALE.get(kind, 1.0)
        model = mesh.transform(factory(), x, y, z, yaw, k)
        g = foot(x, y, z)
        for part in model.parts:
            items.append((part, lvl, style, g))

    def base_mark(x: float, y: float, colour: str, a: float, floor: str | None) -> None:
        lvl = floor_of.get(floor or "", 0)
        z = lz[min(lvl, len(lz) - 1)] + 0.02
        r = BASE_MARK_M
        dia = mesh.slab([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], z)
        style = {"fill": with_alpha(colour, 0.45 * a), "stroke": with_alpha(colour, a), "flat": True, "sub": 0.0}
        items.append((Part("base", "slab", 0, (dia,)), lvl, style, foot(x, y, z)))

    for sp in spots:
        if sp.source not in ("learned", "perceived"):
            continue  # an authored candidate: the 2-D hollow diamond says "possible"; no solid model
        a = 1.0 if sp.source == "perceived" else conf_alpha(sp.conf)
        if sp.kind == "generator":
            fill = t(GEN_FILL.get(sp.state, "gen"))
            base_mark(sp.x, sp.y, fill, a, sp.floor)
            put("generator", sp.x, sp.y, 0.0, _solid(fill, t("onLight"), a), sp.floor)
        elif sp.kind == "exit_gate":
            yaw = sp.facing if sp.facing >= 0 else _wall_yaw(m, sp.x, sp.y)
            put("exit_gate", sp.x, sp.y, yaw, _solid(t("gate"), t("onLight"), a), sp.floor)
        else:
            continue
        placed.append((sp.kind, sp.x, sp.y))

    for fd in finds:
        kind = FIND_MODEL.get(fd.kind)
        if kind is None:
            continue
        if fd.kind in ("generator", "exit_gate") and any(
            k == fd.kind and math.hypot(x - fd.x, y - fd.y) < 4.0 for k, x, y in placed
        ):
            continue  # the spot already stands there
        paint = mesh.MODEL_LIBRARY[kind]().parts[0].paint
        fill_tok = PAINT.get(paint, PAINT["struct"])[0] or "m3dStruct"
        if fd.approx:
            style = {"fill": with_alpha(t(fill_tok), 0.35), "stroke": t(REF_EDGE), "dash": True}
        else:
            style = _solid(t(fill_tok), t("onLight") if paint in ("gen", "gate", "pallet") else t("m3dEdge"), 1.0)
        yaw = fd.facing if fd.facing >= 0 else (_wall_yaw(m, fd.x, fd.y) if kind == "exit_gate" else 0.0)
        put(kind, fd.x, fd.y, yaw, style)
    return _project(items, turn)


def find_model(kind: str, state: str, theme: Mapping[str, object]) -> list[dict]:
    """ONE find's model standing at (0, 0) of its own ground (yaw 0, painter-ordered faces) - the pane's "around
    you" view places a copy per find and fades each by itself (ui/around.py); nothing is rebuilt as the player
    walks. A generator stands on its flat base diamond; "basement" has no model there (an area)."""
    t = lambda k: str(theme[k])  # noqa: E731
    name = FIND_MODEL.get(kind)
    if name is None or kind == "basement":
        return []
    items: list[Styled] = []
    if kind == "generator":
        fill = t(GEN_FILL.get(state, "gen"))
        r = BASE_MARK_M
        dia = mesh.slab([(0.0, -r), (r, 0.0), (0.0, r), (-r, 0.0)], 0.02)
        flat = {"fill": with_alpha(fill, 0.45), "stroke": fill, "flat": True, "sub": 0.0}
        items.append((Part("base", "slab", 0, (dia,)), 0, flat, 0.0))
        style = _solid(fill, t("onLight"), 1.0)
    else:
        paint = mesh.MODEL_LIBRARY[name]().parts[0].paint
        fill_tok = PAINT.get(paint, PAINT["struct"])[0] or "m3dStruct"
        style = _solid(t(fill_tok), t("onLight") if paint in ("gen", "gate", "pallet") else t("m3dEdge"), 1.0)
    model = mesh.transform(mesh.MODEL_LIBRARY[name](), 0.0, 0.0, 0.0, 0.0, SYMBOL_SCALE.get(name, 1.0))
    for part in model.parts:
        items.append((part, 0, style, 1.0))
    return _project(items)


def _solid(fill: str, edge: str, a: float) -> dict:
    return {"fill": with_alpha(fill, a), "stroke": with_alpha(edge, a), "dash": False}


def _wall_yaw(m: MapData, x: float, y: float) -> float:
    """A gate stands along the nearest outer wall (no facing known): yaw 0 for the top / bottom wall."""
    w, h = float(m.width_m or 96.0), float(m.height_m or 96.0)
    return 90.0 if min(x, w - x) < min(y, h - y) else 0.0


def wall_layer(
    obs: ObservedMap | None,
    theme: Mapping[str, object],
    to_frame: Callable[[float, float], tuple[float, float] | None] | None = None,
) -> list[dict]:
    """Observed walls extruded, alpha by confidence (they fade in as the lane grows sure). ``to_frame`` maps a
    ROUTE point into the frame drawn (the map, through the pose); None = the route frame itself (the inset)."""
    if obs is None:
        return []
    # the player's own hue: these walls are what YOU saw on this walk, not the map's data
    fill, edge = str(theme["m3dSeen"]), str(theme["player"])
    items: list[Styled] = []

    def xf(p: tuple[float, float]) -> tuple[float, float] | None:
        return to_frame(p[0], p[1]) if to_frame is not None else (float(p[0]), float(p[1]))

    for w in obs.walls:
        pts = [q for q in (xf(p) for p in w.pts) if q is not None]
        if len(pts) < 2:
            continue
        h = w.height_m if w.height_m and w.height_m > 0 else WALL_H
        a = max(0.0, min(1.0, w.confidence))
        faces = mesh.walls(pts, 0.0, h, closed=False)
        style = {"fill": with_alpha(fill, 0.35 + 0.65 * a), "stroke": with_alpha(edge, 0.3 + 0.7 * a), "dash": a < 0.5}
        items.append((Part("observed", "wall_low", 0, tuple(faces)), 0, style, None))
        # the top edge, a step brighter: the line the eye follows
        tops = tuple(mesh.line((x0, y0, h), (x1, y1, h)) for (x0, y0), (x1, y1) in itertools.pairwise(pts))
        items.append(
            (Part("observed_top", "wall_low", 0, tops), 0, {"fill": None, "stroke": with_alpha(edge, a)}, None)
        )
    half = obs.cell_m / 2
    for x, y, c in obs.cells[:MAX_CELLS]:
        q = xf((x, y))
        if q is None:
            continue
        a = max(0.0, min(1.0, c))
        faces = mesh.box(q[0], q[1], 0.0, 2 * half, 2 * half, WALL_H)
        items.append((Part("cell", "prop", 0, tuple(faces)), 0, _solid(fill, edge, 0.2 + 0.7 * a), None))
    return _project(items)


@dataclass(frozen=True)
class Layers:
    base: list[dict] = field(default_factory=list)
    objects: list[dict] = field(default_factory=list)
    walls: list[dict] = field(default_factory=list)


def z_reserve(m: MapData) -> float:
    """Metres of height the canvas keeps room for on this map: the tallest symbol, the outer wall or the tallest
    structure part (a roof, an upper floor) - one number per map, so nothing that appears later moves the map."""
    if not m.floors:
        return Z_RESERVE
    storey = _storey(m)
    scene = build_scene(m, PlayerLevel(None if m.is_multi_floor else 0), candidates=False, storey=storey)
    # what base_layer draws: structures and connectors (the floors' own walls are not drawn), the upper plates,
    # and a symbol standing on the top floor
    zs = [pt[2] for p in scene.parts if not p.owner.startswith("floor:") for f in p.part.faces for pt in f.pts]
    top_floor = level_heights(m, storey)[-1]
    return round(max(Z_RESERVE, OUTER_WALL_H, max(zs, default=0.0), top_floor + GEN_TOP_M), 2)


def _storey(m: MapData) -> float:
    return MULTI_STOREY_M if m.is_multi_floor else mesh.STOREY_M


def floors_of(m: MapData | None) -> list[str]:
    """The floor names a two-floor map can show (empty for one floor)."""
    if m is None or not m.is_multi_floor:
        return []
    return [f.name or f.id for f in m.floors]


__all__ = [
    "SQUASH",
    "TILT_DEG",
    "ZK",
    "Z_EXAG",
    "Z_RESERVE",
    "Find",
    "Layers",
    "ObservedMap",
    "ObservedWall",
    "Spot",
    "Turn",
    "base_layer",
    "cells_from_grid",
    "conf_alpha",
    "floors_of",
    "ground",
    "object_layer",
    "spot_conf",
    "unground",
    "view_params",
    "wall_layer",
    "with_alpha",
    "z_reserve",
]
