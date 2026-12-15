"""Map data model - the single source of truth for ``data/maps/**.json``.

``data/schemas/map.schema.json`` is GENERATED from this model (``tools/gen_schemas.py``) and a
test asserts they match. Edit the model, regenerate the schema, never the other way round.

Coordinates: metres in the map frame (see core/geometry.py). The natural scale reference in
any overhead image is the border wall: post-centre to post-centre is 8 m (16 m double sections
on some maps). Map size in community "tiles" uses 8x8 m units.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec = tuple[float, float]
MapStatus = Literal["stub", "partial", "verified", "synthetic"]
StructureType = Literal[
    "main_building",
    "killer_shack",
    "building",
    "landmark",
    "wall",
    "blocker",
    "tile",
    "stairs",
    "drop",
    "basement",
]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Base):
    title: str
    url: str | None = None
    accessed: str | None = None  # ISO date


class Floor(_Base):
    """One level of a map. ``MapData.floors`` lists them BOTTOM TO TOP, and every floor uses the map's one frame:
    (x, y) is the same place on every floor, so a staircase connects the same spot on both ends.

    The per-floor fields are optional: a single-floor map keeps ``floors = [ground]`` and the map-level
    ``bounds_polygon_m``. On a multi-floor map the map-level bounds are the FOOTPRINT (union of the floors) - the
    honest 2-D outline for anything that does not know floors yet."""

    id: str
    name: str
    z_m: float | None = None
    bounds_polygon_m: list[Vec] | None = Field(
        None, min_length=3, description="This floor's walkable outline in the shared map frame."
    )
    holes_m: list[list[Vec]] = Field(
        default_factory=list,
        description="Areas inside this floor's outline that are not walkable on it (a void, a courtyard below).",
    )
    size_tiles_reported: float | None = Field(None, description="Published area of this floor, 8x8 m tiles.")
    source: str | None = Field(None, description="Where the outline comes from and how it was registered.")
    verified: bool = Field(False, description="True only after an in-game check of this floor's outline.")


ConnectorKind = Literal["stairs", "drop", "hole"]


class ConnectorEnd(_Base):
    floor: str
    pos_m: Vec = Field(description="Where a player stands on this floor when entering / leaving the connector.")
    polygon_m: list[Vec] | None = Field(None, min_length=3, description="Footprint on this floor, if drawn.")


class Connector(_Base):
    """A way between two floors. ``lower`` is on the lower floor, ``upper`` on the upper one (by floor order).

    ``stairs`` are walked both ways; a ``drop`` (ledge) or ``hole`` (opening in the floor) is one-way DOWN, from
    ``upper`` to ``lower``. Positions come from a published picture until an in-game check (``verified``)."""

    id: str
    kind: ConnectorKind
    lower: ConnectorEnd
    upper: ConnectorEnd
    direction: Literal["both", "down"] = "both"
    sigma_m: float = Field(2.0, gt=0, description="Positional uncertainty of the ends.")
    source: str | None = None
    verified: bool = False
    note: str | None = None


class SpawnCandidate(_Base):
    """A *possible* spawn location. DBD spawns 7 generators per 1v4 trial out of a larger,
    predetermined set of locations, so most candidates are 'maybe'."""

    id: str
    pos_m: Vec
    floor: str = "ground"
    sigma_m: float = Field(1.0, gt=0, description="Positional uncertainty (tile-dependent spots: 3-6 m).")
    fixed: bool = Field(False, description="Always spawns in every trial on this map.")
    slot: str | None = Field(None, description="TileSlot id this candidate belongs to, if tile-dependent.")
    note: str | None = None


class ExitGateCandidate(SpawnCandidate):
    facing_deg: float | None = Field(None, description="Outward normal heading (0 = map up, clockwise).")
    edge: Literal["north", "south", "east", "west", "interior"] | None = None


class Structure(_Base):
    id: str
    type: StructureType
    name: str | None = None
    polygon_m: list[Vec] = Field(min_length=3)
    floor: str = "ground"
    solid: bool = Field(False, description="Impassable footprint used by the localizer's occupancy grid.")
    fixed: bool = Field(True, description="Same position every trial (main buildings usually are).")
    label: str | None = Field(None, max_length=8, description='Callout letter drawn on it: "M", "S", "WT", ...')


class TileSlot(_Base):
    """A cell region whose contents vary per trial (tile iteration and rotation are random)."""

    id: str
    origin_m: Vec
    size_m: Vec = (16.0, 16.0)
    allowed: list[str] = Field(default_factory=list, description="Tile type ids, see docs/MAP_SPEC.md#tiles")
    note: str | None = None


class CalloutLabel(_Base):
    """One label of the community's callout system, placed in THIS map's frame."""

    text: str = Field(min_length=1, max_length=12, description='"1".."12", "1".."9", "MID", "TOP MID", ...')
    pos_m: Vec


class Callouts(_Base):
    """The clock callouts players use ("killer at 4"), as numbers - never anybody's picture.

    A callout is a statement about the artist's sheet: 12 is the top middle of the picture, which is this
    map's frame when the overlay was registered. How that frame is turned against a trial is NOT known
    from pictures (``verified`` stays false until an in-game check)."""

    clock: list[CalloutLabel] = Field(default_factory=list, description="1-12 around the edge, 12 = top middle.")
    zones: list[CalloutLabel] = Field(default_factory=list, description="3 x 3 keypad zones: 7 8 9 / 4 5 6 / 1 2 3.")
    words: list[CalloutLabel] = Field(default_factory=list, description="MID, TOP MID, BOT MID, landmark words.")
    source: str | None = Field(None, description="Where the positions come from (attribution).")
    verified: bool = False


class TileGrid(_Base):
    """The map as text: one character per square tile, row 0 at the top (y = origin + row * cell).

    '.' = outside the map; '#' = playable ground; 'e' = the one-tile ring along the wall; 'M' main
    building; 'S' killer shack; 'm' a maze-tile square; 'L' another landmark square. Kinds other than
    '.' / '#' are ONE published arrangement (reference material), never a claim about every trial."""

    cell_m: float = Field(8.0, gt=0)
    origin_m: Vec = (0.0, 0.0)
    rows: list[str] = Field(min_length=1)
    source: str | None = None
    verified: bool = False

    @model_validator(mode="after")
    def _rect(self) -> TileGrid:
        if len({len(r) for r in self.rows}) != 1:
            raise ValueError("tile grid rows must all have the same length")
        bad = set("".join(self.rows)) - set(".#eMSmL")
        if bad:
            raise ValueError(f"tile grid holds unknown characters {sorted(bad)!r}")
        return self


class Overlay(_Base):
    """Personal reference image placed in the user's overlays dir. Never bundled or committed."""

    image: str
    px_to_m: tuple[float, float, float, float, float, float] = Field(
        description="Affine a,b,c,d,e,f: x_m = a*px + b*py + c ; y_m = d*px + e*py + f"
    )
    opacity: float = Field(0.85, ge=0, le=1)
    calibrated: bool = Field(
        False,
        description="True only after an in-game check confirmed the registration (never set from pictures alone).",
    )
    source: str | None = Field(None, description="Attribution for the image, shown in the UI.")


class MapData(_Base):
    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9_]+\.[a-z0-9_]+$", description="<realm_slug>.<map_slug>")
    name: str
    realm: str
    status: MapStatus
    available: bool = Field(True, description="False for removed maps or PTB-only maps.")
    kind: Literal["outdoor", "indoor", "mixed"] = "outdoor"
    modes: list[Literal["1v4", "2v8"]] = Field(default_factory=lambda: ["1v4"])
    aliases: list[str] = Field(default_factory=list, description="Names as shown in-game (all languages) for OCR.")
    log_ids: list[str] = Field(default_factory=list, description="Identifiers seen in DeadByDaylight.log.")
    size_tiles_reported: float | None = Field(None, description="Community measurement, 8x8 m tiles (1v4).")
    size_tiles_2v8: float | None = None
    width_m: float | None = Field(None, gt=0)
    height_m: float | None = Field(None, gt=0)
    bounds_polygon_m: list[Vec] | None = None
    floors: list[Floor] = Field(
        default_factory=lambda: [Floor(id="ground", name="Ground")],
        description="Bottom to top. All floors share the map frame.",
    )
    connectors: list[Connector] = Field(
        default_factory=list, description="Stairs / drops / holes between floors (multi-floor maps only)."
    )
    structures: list[Structure] = Field(default_factory=list)
    tile_slots: list[TileSlot] = Field(default_factory=list)
    generators: list[SpawnCandidate] = Field(default_factory=list)
    exit_gates: list[ExitGateCandidate] = Field(default_factory=list)
    exit_gate_hints: list[ExitGateCandidate] = Field(
        default_factory=list,
        description=(
            "Exit-gate bars seen on the wiki layout diagram (tools/extract_layout.py): NOT verified in game and "
            "NOT used as candidates - exit_gates is the localizer's authoritative list."
        ),
    )
    hatches: list[SpawnCandidate] = Field(default_factory=list)
    survivor_spawns: list[SpawnCandidate] = Field(default_factory=list)
    overlay: Overlay | None = None
    callouts: Callouts | None = None
    tile_grid: TileGrid | None = None
    sources: list[Source] = Field(default_factory=list)
    verified_patch: str | None = None
    notes: str | None = None

    # ------------------------------------------------------------------ validation
    @model_validator(mode="after")
    def _validate(self) -> MapData:
        floor_ids = {f.id for f in self.floors}
        if len(floor_ids) != len(self.floors):
            raise ValueError(f"{self.id}: duplicate floor id")
        self._validate_floors()
        seen: set[str] = set()
        groups: list[list[SpawnCandidate]] = [
            self.generators,
            list(self.exit_gates),
            self.hatches,
            self.survivor_spawns,
        ]
        for group in groups:
            for c in group:
                if c.id in seen:
                    raise ValueError(f"duplicate candidate id {c.id!r}")
                seen.add(c.id)
                if c.floor not in floor_ids:
                    raise ValueError(f"candidate {c.id!r} references unknown floor {c.floor!r}")
        hint_ids: set[str] = set()
        for c in self.exit_gate_hints:
            if c.id in hint_ids or c.id in seen:
                raise ValueError(f"duplicate exit-gate hint id {c.id!r}")
            hint_ids.add(c.id)
            if c.floor not in floor_ids:
                raise ValueError(f"exit-gate hint {c.id!r} references unknown floor {c.floor!r}")
        for s in self.structures:
            if s.floor not in floor_ids:
                raise ValueError(f"structure {s.id!r} references unknown floor {s.floor!r}")
        slot_ids = {t.id for t in self.tile_slots}
        for c in self.generators:
            if c.slot is not None and c.slot not in slot_ids:
                raise ValueError(f"generator {c.id!r} references unknown tile slot {c.slot!r}")

        if self.status in ("partial", "verified", "synthetic") and (
            self.width_m is None or self.height_m is None or self.bounds_polygon_m is None
        ):
            raise ValueError(f"{self.id}: status {self.status!r} requires width_m, height_m, bounds_polygon_m")
        if self.status == "verified":
            need_gens = 7 if "1v4" in self.modes else 13
            if len(self.generators) < need_gens:
                raise ValueError(f"{self.id}: verified maps need >= {need_gens} generator candidates")
            if len(self.exit_gates) < 2:
                raise ValueError(f"{self.id}: verified maps need >= 2 exit gate candidates")
        if self.width_m and self.height_m:
            tol = 2.0
            for group in [*groups, self.exit_gate_hints]:
                for c in group:
                    x, y = c.pos_m
                    if not (-tol <= x <= self.width_m + tol and -tol <= y <= self.height_m + tol):
                        raise ValueError(f"{self.id}: candidate {c.id!r} at {c.pos_m} is outside the map bbox")
        return self

    def _validate_floors(self) -> None:
        order = {f.id: i for i, f in enumerate(self.floors)}
        outlined = [f for f in self.floors if f.bounds_polygon_m is not None]
        if outlined and self.bounds_polygon_m is None:
            raise ValueError(f"{self.id}: per-floor outlines need the map-level footprint (bounds_polygon_m)")
        tol = 2.0
        W, H = self.width_m, self.height_m

        def in_bbox(p: Vec) -> bool:
            return W is None or H is None or (-tol <= p[0] <= W + tol and -tol <= p[1] <= H + tol)

        for f in outlined:
            for p in [*(f.bounds_polygon_m or []), *(q for hole in f.holes_m for q in hole)]:
                if not in_bbox(p):
                    raise ValueError(f"{self.id}: floor {f.id!r} point {p} is outside the map bbox")
        ids: set[str] = set()
        for c in self.connectors:
            if c.id in ids:
                raise ValueError(f"{self.id}: duplicate connector id {c.id!r}")
            ids.add(c.id)
            for end in (c.lower, c.upper):
                if end.floor not in order:
                    raise ValueError(f"{self.id}: connector {c.id!r} references unknown floor {end.floor!r}")
                for p in [end.pos_m, *(end.polygon_m or [])]:
                    if not in_bbox(p):
                        raise ValueError(f"{self.id}: connector {c.id!r} point {p} is outside the map bbox")
            if c.lower.floor == c.upper.floor:
                raise ValueError(f"{self.id}: connector {c.id!r} must join two different floors")
            if order[c.lower.floor] > order[c.upper.floor]:
                raise ValueError(
                    f"{self.id}: connector {c.id!r}: 'lower' must be on a floor below 'upper' (floors bottom to top)"
                )
            if c.kind in ("drop", "hole") and c.direction != "down":
                raise ValueError(f"{self.id}: connector {c.id!r}: a {c.kind} is one-way (direction 'down')")

    # ------------------------------------------------------------------ helpers
    @property
    def is_multi_floor(self) -> bool:
        return len(self.floors) > 1

    def floor_index(self, floor_id: str) -> int:
        """0 = the lowest floor. Raises KeyError for an unknown floor."""
        for i, f in enumerate(self.floors):
            if f.id == floor_id:
                return i
        raise KeyError(floor_id)

    def connectors_on(self, floor_id: str) -> list[Connector]:
        return [c for c in self.connectors if floor_id in (c.lower.floor, c.upper.floor)]

    @property
    def has_geometry(self) -> bool:
        return self.bounds_polygon_m is not None and self.width_m is not None and self.height_m is not None

    @property
    def display_name(self) -> str:
        return self.name

    def all_names(self) -> list[str]:
        names = [self.name, *self.aliases]
        return list(dict.fromkeys(n for n in names if n))
