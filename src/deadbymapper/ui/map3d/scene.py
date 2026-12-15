"""MapData + the player's level -> placed model parts with visibility and honesty. Pure: no Qt, no I/O.

The cut-away rule (the owner's words, 2026-12-15): indoors the roof is cut away; on the ground floor
everything above is cut away; on the stairs the upper floor appears / disappears at the halfway point of the
flight; floors and roofs above the player are always hidden (within the building the player is in - the
owner's message of 2026-12-15: "all floors and roof above the player within buildings").

Two pure functions carry it:
  ``stair_upper_shown(progress, was_shown)`` - the halfway switch with hysteresis (no flicker on a landing);
  ``cut_away(kind, level, top, inside)``     - what one part looks like given the top level on view.
``view_level`` turns the player's level + the previous view into the top level on view (the only state).

Honest inputs:
- NO floor is ever guessed. ``PlayerLevel.level = None`` is its own state ("floor unknown"): no level is cut,
  every floor of the multi-floor map is drawn as a GHOST (outline only, dashed, no fill, no walls, no roof),
  objects on a known floor stay on that floor, and an object whose floor is not known is a PLUMB line
  through all floors ("somewhere on this vertical"), never put on a floor. A single-floor map has one level,
  so its level is never unknown (that is not a guess).
- Reference material looks different: a structure with ``fixed: false``, a floor / connector with
  ``verified: false``, an exit-gate hint, a map's candidate spot -> ``honesty = "reference"`` (dashed outline,
  no solid fill; floors keep a faint fill so a floor still reads as a floor). The map-level outline is drawn as
  the 2-D pane draws it (solid). Facts the app perceived this trial (``SceneObject``) are ``solid``.
- Storeys of a building are NOT in the map data (a main building is one storey here unless the caller passes
  ``levels_override``; proposed contract: ``Structure.levels``). Heights are a drawing style, not map data.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from deadbymapper.world.map_model import MapData, Structure

from . import mesh
from .mesh import STOREY_M, Model, Part, Vec2

Vis = Literal["shown", "ghost", "hidden"]
Honesty = Literal["solid", "reference"]

STAIR_HALF = 0.5  # the owner's "halfway point of the flight"
STAIR_BAND = 0.08  # hysteresis: switches at 0.58 going up, 0.42 going down - a landing at 0.5 never flickers
OUTER_WALL_M = 1.2  # the map's outer wall, drawn low (a wall band, so the map reads as a tray)
STRUCT_HEIGHT = {"wall": 2.2, "blocker": 1.5, "landmark": 3.0, "tile": 0.0}
# Objects are SYMBOLS, not to scale: a 1.6 m generator on a whole 96 m map in a 360 px view is 5 px. At 2.5x it
# is ~12-14 px, the size of the 2-D pane's diamond. Map geometry (floors, buildings, stairs) stays to scale.
PROP_SCALE = 2.5


@dataclass(frozen=True)
class PlayerLevel:
    """What the localizer would say about the player's height (proposed contract; nothing provides it yet).

    ``level``: 0 = the lowest floor (``MapData.floors`` order), or a storey of the building the player is in;
    None = NOT KNOWN (never guessed). ``stair_progress``: on a flight from ``level`` to ``level + 1``, 0 at its
    bottom .. 1 at its top; None = not on a flight. ``pos_m``: only when the pane may draw a dot (an area is
    not a place: no building is "the player's" then)."""

    level: int | None
    stair_progress: float | None = None
    pos_m: Vec2 | None = None


@dataclass(frozen=True)
class ViewLevel:
    """The top level on view. ``top = None``: the floor is not known (nothing is cut, floors are ghosts)."""

    top: int | None
    on_stairs: bool = False


@dataclass(frozen=True)
class SceneObject:
    """A thing to stand on the map: a generator worked on, a pallet seen dropped, a window, a gate ...
    ``floor`` None = not known (multi-floor maps draw a plumb line; a single-floor map has one floor)."""

    id: str
    kind: str  # a key of mesh.MODEL_LIBRARY (generator, pallet_up, pallet_down, window, exit_gate, basement ...)
    pos_m: Vec2
    floor: str | None = "ground"
    yaw_deg: float = 0.0
    verified: bool = True


@dataclass(frozen=True)
class PlacedPart:
    owner: str  # "floor:upper", "structure:main", "connector:x", "object:g1", "candidate:g01" ...
    model_kind: str
    part: Part  # faces in the map frame
    level: int  # global level (the floor the model stands on + the part's storey)
    vis: Vis
    honesty: Honesty


@dataclass(frozen=True)
class Scene:
    map_id: str
    width_m: float
    height_m: float
    parts: tuple[PlacedPart, ...]
    view: ViewLevel
    level_z: tuple[float, ...]  # height of each map floor
    player: PlayerLevel

    @property
    def floor_known(self) -> bool:
        return self.view.top is not None

    def visible(self) -> list[PlacedPart]:
        return [p for p in self.parts if p.vis != "hidden"]

    def z_top(self) -> float:
        zs = [pt[2] for p in self.parts for f in p.part.faces for pt in f.pts]
        return max(zs, default=0.0)


# ---------------------------------------------------------------------------------------------- the rule
def stair_upper_shown(progress: float, was_shown: bool, band: float = STAIR_BAND) -> bool:
    """On a flight: is the upper floor on view? It appears once the player is past the halfway point by
    ``band`` and disappears once they are back below it by ``band``; between, it keeps what it was."""
    if progress >= STAIR_HALF + band:
        return True
    if progress <= STAIR_HALF - band:
        return False
    return was_shown


def view_level(player: PlayerLevel, prev: ViewLevel | None = None, n_levels: int = 1) -> ViewLevel:
    """The top level on view. A single-level map is always level 0 (one floor: not a guess)."""
    if player.level is None:
        return ViewLevel(0) if n_levels <= 1 else ViewLevel(None)
    lvl = player.level
    if player.stair_progress is None:
        return ViewLevel(lvl)
    p = min(1.0, max(0.0, player.stair_progress))
    # no history: the plain halfway rule; else what was on view
    was = p >= STAIR_HALF if prev is None or prev.top is None else prev.top >= lvl + 1
    return ViewLevel(lvl + 1 if stair_upper_shown(p, was) else lvl, on_stairs=True)


def cut_away(kind: mesh.PartKind, level: int, top: int | None, inside: bool, *, roofs_outdoors: bool = True) -> Vis:
    """What one part of a building (or of a multi-floor map) looks like.

    ``inside``: the player is in this building (a multi-floor map counts as one building). Outside a
    building nothing of it is cut (roofs per ``roofs_outdoors``). Inside: everything above the top level is
    hidden, the roof is hidden, the storey on view is cut open to its low wall band. Floor unknown
    (``top`` None) inside: floors are ghosts, walls and roof hidden, nothing is cut by level."""
    if not inside:
        if kind == "roof":
            return "shown" if roofs_outdoors else "hidden"
        return "shown"
    if top is None:
        if kind == "slab":
            return "ghost"
        if kind in ("wall_low", "wall_high", "roof"):
            return "hidden"
        return "shown"  # stairs are landmarks; props sit on their own known floor
    if kind == "roof":
        return "hidden"
    if level > top:
        # a thing standing upstairs is information, the floor it stands on is clutter: ghost, not gone
        return "ghost" if kind == "prop" else "hidden"
    if kind == "wall_high" and level == top:
        return "hidden"
    return "shown"


# ---------------------------------------------------------------------------------------------- builder
def level_heights(m: MapData, storey: float = STOREY_M) -> tuple[float, ...]:
    """Height of each floor: ``Floor.z_m`` when the data has it, else one storey per floor (drawing style)."""
    return tuple(f.z_m if f.z_m is not None else i * storey for i, f in enumerate(m.floors))


def point_in_polygon(p: Vec2, poly: Sequence[Sequence[float]]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i][0], poly[i][1]
        x1, y1 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def build_scene(
    m: MapData,
    player: PlayerLevel,
    prev: ViewLevel | None = None,
    *,
    objects: Iterable[SceneObject] = (),
    levels_override: Mapping[str, int] | None = None,
    roofs_outdoors: bool = True,
    candidates: bool = True,
    storey: float = STOREY_M,
    prop_scale: float = PROP_SCALE,
) -> Scene:
    """Everything of ``m`` that has a 3-D model, placed, with visibility from the cut-away rule."""
    levels_override = dict(levels_override or {})
    lz = level_heights(m, storey)
    n_map = len(m.floors)
    multi = m.is_multi_floor
    # the building the player is in (only with a position the pane may draw as a dot)
    home = next(
        (s for s in m.structures if player.pos_m is not None and point_in_polygon(player.pos_m, s.polygon_m)), None
    )
    n_levels = n_map if multi else (levels_override.get(home.id, 1) if home is not None else 1)
    view = view_level(player, prev, n_levels)
    top = view.top
    out: list[PlacedPart] = []

    def add(owner: str, model: Model, base_level: int, inside: bool, honesty: Honesty) -> None:
        for part in model.parts:
            lvl = base_level + part.level
            vis = cut_away(part.kind, lvl, top, inside, roofs_outdoors=roofs_outdoors)
            out.append(PlacedPart(owner, model.kind, part, lvl, vis, honesty))

    # ---- floors (the map is one building when it has more than one floor)
    for i, f in enumerate(m.floors):
        poly = f.bounds_polygon_m or (m.bounds_polygon_m if (i == 0 or not multi) else None)
        if not poly:
            continue
        z = lz[i]
        from_floor = f.bounds_polygon_m is not None and multi
        honesty: Honesty = "reference" if (from_floor and not f.verified) else "solid"
        paint = "ground" if (i == 0 and not multi) else "slab"
        parts = [Part("slab", "slab", 0, (mesh.slab(poly, z, f.holes_m),), paint)]
        h = (lz[i + 1] - z) if (multi and i + 1 < n_map) else (storey if multi else OUTER_WALL_M)
        if multi:
            parts.append(Part("walls_low", "wall_low", 0, tuple(mesh.walls(poly, z, z + mesh.WALL_CUT_M))))
            parts.append(Part("walls_high", "wall_high", 0, tuple(mesh.walls(poly, z + mesh.WALL_CUT_M, z + h))))
        else:
            parts.append(Part("outer_wall", "wall_low", 0, tuple(mesh.walls(poly, z, z + h))))
        add(f"floor:{f.id}", Model("floor", tuple(parts)), i, multi, honesty)

    # ---- connectors (stairs, drops, holes)
    for c in m.connectors:
        lo, hi = m.floor_index(c.lower.floor), m.floor_index(c.upper.floor)
        rise = lz[hi] - lz[lo]
        honesty = "solid" if c.verified else "reference"
        (x0, y0), (x1, y1) = c.lower.pos_m, c.upper.pos_m
        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if c.kind == "stairs" and dist > 2 * c.sigma_m:
            yaw = math.degrees(math.atan2(x1 - x0, -(y1 - y0)))  # heading from the bottom to the top
            model = mesh.transform(mesh.stair_flight(dist, 2.0, rise), (x0 + x1) / 2, (y0 + y1) / 2, lz[lo], yaw)
        elif c.kind == "stairs":
            poly = c.lower.polygon_m or _square(c.lower.pos_m, 1.5)
            model = mesh.transform(mesh.stair_well([tuple(p) for p in poly], rise), 0, 0, lz[lo], 0)
        else:
            model = mesh.transform(mesh.drop_edge(rise), x1, y1, lz[lo], 0)
        add(f"connector:{c.id}", model, lo, multi, honesty)

    # ---- structures
    for s in m.structures:
        model = _structure_model(s, levels_override.get(s.id, 1), storey)
        if model is None:
            continue
        base = m.floor_index(s.floor)
        model = mesh.transform(model, 0, 0, lz[base], 0)
        inside = multi or s is home
        add(f"structure:{s.id}", model, base, inside, "solid" if s.fixed else "reference")

    # ---- the map's candidate spots and exit-gate hints: possible places, never facts
    if candidates:
        for g in m.generators:
            _add_object(
                add, m, lz, f"candidate:{g.id}", "generator", g.pos_m, g.floor, 0.0, "reference", multi, prop_scale
            )
        for e in m.exit_gates:
            _add_object(
                add,
                m,
                lz,
                f"candidate:{e.id}",
                "exit_gate",
                e.pos_m,
                e.floor,
                e.facing_deg or 0.0,
                "reference",
                multi,
                prop_scale,
            )
        for e in m.exit_gate_hints:
            _add_object(
                add,
                m,
                lz,
                f"hint:{e.id}",
                "exit_gate",
                e.pos_m,
                e.floor,
                e.facing_deg or 0.0,
                "reference",
                multi,
                prop_scale,
            )

    # ---- what the app perceived (proposed: from MatchSnapshot); a floor that is not known is a plumb line
    for o in objects:
        _add_object(
            add,
            m,
            lz,
            f"object:{o.id}",
            o.kind,
            o.pos_m,
            o.floor,
            o.yaw_deg,
            "solid" if o.verified else "reference",
            multi,
            prop_scale,
        )

    return Scene(m.id, float(m.width_m or 96.0), float(m.height_m or 96.0), tuple(out), view, lz, player)


def _add_object(
    add: Callable[[str, Model, int, bool, Honesty], None],
    m: MapData,
    lz: tuple[float, ...],
    owner: str,
    kind: str,
    pos: Vec2,
    floor: str | None,
    yaw: float,
    honesty: Honesty,
    multi: bool,
    scale: float = 1.0,
) -> None:
    x, y = pos
    if floor is None and multi:
        model = mesh.transform(mesh.plumb(lz[0], lz[-1] + STOREY_M), x, y, 0, 0)
        add(owner, model, 0, False, "reference")
        return
    lvl = m.floor_index(floor) if floor is not None else 0
    factory = mesh.MODEL_LIBRARY.get(kind)
    if factory is None:
        return
    # a basement is a hole in the floor (map geometry, to scale); everything else is a symbol
    k = 1.0 if kind == "basement" else scale
    add(owner, mesh.transform(factory(), x, y, lz[lvl], yaw, k), lvl, multi, honesty)


def _square(c: Sequence[float], r: float) -> list[Vec2]:
    return [(c[0] - r, c[1] - r), (c[0] + r, c[1] - r), (c[0] + r, c[1] + r), (c[0] - r, c[1] + r)]


def _structure_model(s: Structure, levels: int, storey: float) -> Model | None:
    poly = [tuple(p) for p in s.polygon_m]
    if s.type in ("main_building", "building"):
        return replace(mesh.building(poly, max(1, levels), storey=storey), kind="house" if levels > 1 else "building")
    if s.type == "killer_shack":
        return replace(mesh.building(poly, 1, storey=storey, door_edge=2), kind="shack")
    if s.type == "basement":
        r = mesh._rect_frame(poly)
        cx, cy = (r[0], r[1]) if r else (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
        return mesh.transform(mesh.basement_stairs(), cx, cy, 0, r[4] + 90 if r else 0)
    if s.type == "stairs":
        return mesh.stair_well(poly, storey)
    h = STRUCT_HEIGHT.get(s.type, 1.5)
    if h <= 0:  # a tile: an outline on the ground, nothing to extrude
        return Model("tile", (Part("tile", "slab", 0, (mesh.slab(poly, 0.03),), "ground"),))
    return Model(s.type, (Part(s.type, "prop", 0, tuple(mesh.prism(poly, 0.0, h)), "struct"),))
