"""The 3-D map as the app draws it (lane m14/ui): what is honestly known, as oblique low-poly layers.

Pure: no Qt, no I/O. The bridge calls it ON CHANGE only (a new map, the floor shown, the tiles switch, a
learned or perceived spot, a pinned find, new observed walls) - never per frame.

The projection is the scaffold's oblique one (project.py, ``Camera()``): the FLOOR PLAN stays exactly the 2-D
pane's (x right, y down, metres), and height goes up and a little right: a point (x, y, z) lands on
``(x + AX * z, y - AY * z)`` in plan metres. Faces are returned in those METRE coordinates, so the canvas maps
them with the very same ``px(x) = ox + x * s`` it uses for the 2-D layers. That is the honesty guarantee:
everything that depends on the position - the dot, the trail, the soft regions, the finds' 2-D badges - is
still drawn by the 2-D layers on the ground plane, gated by the same rules, so nothing appears in 3-D that the
2-D pane would refuse. The 3-D layers only add what does not depend on where the player is (or did not when
it was pinned): the map, the reference buildings, learned spots, pinned finds.

Three layers, each a painter-ordered list of faces (``{"p", "h", "fill", "stroke", "dash", "line"}``):
  ``base``     the map: ground slab, the outer wall extruded from the outline (solid - the outline is the
               map's own data), reference buildings / shack / tiles as GHOSTS (translucent fill, dashed edge;
               "reference, may differ"), two-floor maps with the scaffold's floor rule (unknown = every floor
               a ghost, nothing preferred);
  ``objects``  generator and gate spots as solid models - learned ones with their confidence (more
               transparent when less sure), perceived ones (worked on, seen) full; the player's finds of this
               trial (dropped pallets, vaults, gates, basement, generators) ONLY where they have a pin, an
               approximate pin in reference styling; authored candidate spots get no model (the 2-D hollow
               diamond already says "possible");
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
from .mesh import Face, Part
from .project import PAINT, REF_EDGE, Camera, _View, shade
from .scene import PROP_SCALE, PlayerLevel, build_scene, level_heights

_CAM = Camera()
_V = _View(_CAM, 0.0, 0.0)
AX, AY = _V.ax, _V.ay  # plan metres per metre of height: right, up
# Room the canvas keeps above the map for heights (metres of height): the tallest symbol (a generator at
# PROP_SCALE) - constant per map so a new find never re-fits (moves) the map.
Z_RESERVE = 5.0
# symbol scale per model: objects are SYMBOLS, not to scale (a 1.6 m generator would be 5 px on a whole map)
SYMBOL_SCALE = {"generator": PROP_SCALE, "pallet_down": 2.0, "pallet_up": 2.0, "window": 1.6, "exit_gate": 1.0}
FIND_MODEL = {
    "generator": "generator",
    "exit_gate": "exit_gate",
    "pallet": "pallet_down",
    "vault": "window",
    "basement": "basement",
}
WALL_H = 2.0  # an observed wall whose height was not measured (drawing style)
MAX_CELLS = 600  # observed cells drawn at most (the lane should send polylines; cells are a fallback)
CONF_MIN_ALPHA = 0.3  # a learned spot at confidence 0 is drawn at 30 % (still there, clearly unsure)
REF_FILL = "m3dRefFill"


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


Styled = tuple[Part, int, dict]


def _project(items: Iterable[Styled]) -> list[dict]:
    """Painter's order (level, slab / other / roof, far to near) and back-face culling, as project.py."""
    out: list[tuple[tuple[int, int, float], dict]] = []
    for part, level, style in items:
        sub = 0 if part.kind == "slab" else (2 if part.kind == "roof" else 1)
        for f in part.faces:
            n = f.normal
            toward = n[0] * _V.d[0] + n[1] * _V.d[1] + n[2] * _V.d[2] < 0
            if not f.is_line and not f.two_sided and not toward:
                continue
            if not toward:
                n = (-n[0], -n[1], -n[2])
            fill = style.get("fill")
            if fill is not None and not f.is_line:
                fill = shade(fill, _facing(n))
            c = _centroid(f)
            out.append(
                (
                    (level, sub, -_V.depth(c)),
                    {
                        "p": _ring(f.pts),
                        "h": [_ring(h) for h in f.holes],
                        "fill": fill if (fill is not None and not f.is_line) else "transparent",
                        "stroke": style["stroke"],
                        "dash": bool(style.get("dash")),
                        "line": f.is_line,
                    },
                )
            )
    out.sort(key=lambda t: t[0])
    return [it for _, it in out]


def _ring(pts: Sequence[tuple[float, float, float]]) -> list[float]:
    return [round(c, 3) for p in pts for c in (p[0] + AX * p[2], p[1] - AY * p[2])]


def _facing(n: tuple[float, float, float]) -> float:
    from .project import LIGHT, SHADE_DARK, SHADE_LIT, SHADE_TOP

    if abs(n[2]) > 0.7:
        return SHADE_TOP
    return SHADE_LIT if n[0] * LIGHT[0] + n[1] * LIGHT[1] > -0.1 else SHADE_DARK


def _centroid(f: Face) -> tuple[float, float, float]:
    k = len(f.pts)
    return (sum(p[0] for p in f.pts) / k, sum(p[1] for p in f.pts) / k, sum(p[2] for p in f.pts) / k)


# ------------------------------------------------------------------------------------------- layers
def base_layer(
    m: MapData,
    theme: Mapping[str, object],
    *,
    level: int | None = None,
    reference: bool = True,
    pos_m: tuple[float, float] | None = None,
) -> list[dict]:
    """The map itself. ``level``: the floor on view (two-floor maps; None = not known: every floor a ghost).
    ``reference``: draw the reference buildings (the 2-D rule: on the live pane only under the tiles switch).
    ``pos_m``: only while the 2-D pane draws a DOT - the building it is in loses its roof (cut-away)."""
    if not m.floors:
        return []
    scene = build_scene(m, PlayerLevel(level if m.is_multi_floor else 0, pos_m=pos_m), candidates=False)
    ref_ids = {s.id for s in m.structures if not s.fixed}
    items: list[Styled] = []
    for pp in scene.parts:
        if pp.vis == "hidden":
            continue
        is_ref_struct = pp.owner.startswith("structure:") and pp.owner.split(":", 1)[1] in ref_ids
        if is_ref_struct and not reference:
            continue
        items.append((pp.part, pp.level, _base_style(pp, is_ref_struct, theme)))
    return _project(items)


def _base_style(pp, is_ref_struct: bool, theme: Mapping[str, object]) -> dict:
    t = lambda k: str(theme[k])  # noqa: E731
    if pp.vis == "ghost":
        return {"fill": None, "stroke": t("m3dGhost"), "dash": True}
    if is_ref_struct:
        # a published arrangement, not this trial's: a ghost you can see through, dashed edge
        if pp.part.kind == "slab":
            return {"fill": t(REF_FILL), "stroke": t(REF_EDGE), "dash": True}
        return {"fill": t(REF_FILL), "stroke": t(REF_EDGE), "dash": True}
    if pp.honesty == "reference":
        fill = t("m3dSlabRef") if pp.part.kind == "slab" else None
        return {"fill": fill, "stroke": t(REF_EDGE), "dash": True}
    fill_tok, edge_tok = PAINT.get(pp.part.paint, PAINT["struct"])
    return {"fill": t(fill_tok) if fill_tok else None, "stroke": t(edge_tok), "dash": False}


GEN_FILL = {"completed": "genDone", "regressing": "genRegress"}


def object_layer(m: MapData, theme: Mapping[str, object], spots: Iterable[Spot], finds: Iterable[Find]) -> list[dict]:
    """Solid models: learned / perceived generator and gate spots, then the pinned finds of this trial."""
    t = lambda k: str(theme[k])  # noqa: E731
    lz = level_heights(m) if m.floors else (0.0,)
    floor_of = {f.id: i for i, f in enumerate(m.floors)}
    items: list[Styled] = []
    placed: list[tuple[str, float, float]] = []

    def put(kind: str, x: float, y: float, yaw: float, style: dict, floor: str | None = "ground") -> None:
        factory = mesh.MODEL_LIBRARY.get(kind)
        if factory is None:
            return
        lvl = floor_of.get(floor or "", 0)
        k = SYMBOL_SCALE.get(kind, 1.0)
        model = mesh.transform(factory(), x, y, lz[min(lvl, len(lz) - 1)], yaw, k)
        for part in model.parts:
            items.append((part, lvl, style))

    for sp in spots:
        if sp.source not in ("learned", "perceived"):
            continue  # an authored candidate: the 2-D hollow diamond says "possible"; no solid model
        a = 1.0 if sp.source == "perceived" else conf_alpha(sp.conf)
        if sp.kind == "generator":
            fill = t(GEN_FILL.get(sp.state, "gen"))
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
        items.append((Part("observed", "wall_low", 0, tuple(faces)), 0, style))
        # the top edge, a step brighter: the line the eye follows
        tops = tuple(mesh.line((x0, y0, h), (x1, y1, h)) for (x0, y0), (x1, y1) in itertools.pairwise(pts))
        items.append((Part("observed_top", "wall_low", 0, tops), 0, {"fill": None, "stroke": with_alpha(edge, a)}))
    half = obs.cell_m / 2
    for x, y, c in obs.cells[:MAX_CELLS]:
        q = xf((x, y))
        if q is None:
            continue
        a = max(0.0, min(1.0, c))
        faces = mesh.box(q[0], q[1], 0.0, 2 * half, 2 * half, WALL_H)
        items.append((Part("cell", "prop", 0, tuple(faces)), 0, _solid(fill, edge, 0.2 + 0.7 * a)))
    return _project(items)


@dataclass(frozen=True)
class Layers:
    base: list[dict] = field(default_factory=list)
    objects: list[dict] = field(default_factory=list)
    walls: list[dict] = field(default_factory=list)


def z_reserve(m: MapData) -> float:
    """Metres of height the canvas keeps room for on this map: the tallest symbol or the tallest structure part
    (a roof, an upper floor's walls) - one number per map, so nothing that appears later moves the map."""
    if not m.floors:
        return Z_RESERVE
    scene = build_scene(m, PlayerLevel(None if m.is_multi_floor else 0), candidates=False)
    return round(max(Z_RESERVE, scene.z_top()), 2)


def floors_of(m: MapData | None) -> list[str]:
    """The floor names a two-floor map can show (empty for one floor)."""
    if m is None or not m.is_multi_floor:
        return []
    return [f.name or f.id for f in m.floors]


__all__ = [
    "AX",
    "AY",
    "Z_RESERVE",
    "Find",
    "Layers",
    "ObservedMap",
    "ObservedWall",
    "Spot",
    "base_layer",
    "cells_from_grid",
    "conf_alpha",
    "floors_of",
    "object_layer",
    "spot_conf",
    "wall_layer",
    "with_alpha",
    "z_reserve",
]
