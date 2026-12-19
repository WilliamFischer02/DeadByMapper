"""Floors and connectors in the map schema (lane m11/floors).

Contract: every floor of a map shares ONE frame (x, y mean the same place on every floor), floors are listed
bottom to top, a connector joins a lower and an upper floor end, drops and holes are one-way down. Single-floor
maps load unchanged; nothing the localizer reads today changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from deadbymapper.world.map_model import Connector, Floor, MapData

ROOT = Path(__file__).resolve().parent.parent

SQUARE = [(0.0, 0.0), (64.0, 0.0), (64.0, 64.0), (0.0, 64.0)]
RING_HOLE = [(16.0, 16.0), (48.0, 16.0), (48.0, 48.0), (16.0, 48.0)]


def _two_floor(**over) -> dict:
    d = {
        "id": "test_realm.two_floor",
        "name": "Two Floor",
        "realm": "Test",
        "status": "partial",
        "kind": "indoor",
        "width_m": 64.0,
        "height_m": 64.0,
        "bounds_polygon_m": SQUARE,
        "floors": [
            {"id": "ground", "name": "Ground", "bounds_polygon_m": SQUARE, "size_tiles_reported": 64.0},
            {"id": "upper", "name": "Upper", "bounds_polygon_m": SQUARE, "holes_m": [RING_HOLE]},
        ],
        "connectors": [
            {
                "id": "stairs_nw",
                "kind": "stairs",
                "lower": {"floor": "ground", "pos_m": (6.0, 6.0), "polygon_m": [(4, 2), (8, 2), (8, 10), (4, 10)]},
                "upper": {"floor": "upper", "pos_m": (6.0, 6.0)},
            },
            {
                "id": "drop_s",
                "kind": "drop",
                "direction": "down",
                "lower": {"floor": "ground", "pos_m": (32.0, 52.0)},
                "upper": {"floor": "upper", "pos_m": (32.0, 50.0)},
            },
        ],
    }
    d.update(over)
    return d


def test_floor_defaults_keep_single_floor_maps_unchanged():
    f = Floor(id="ground", name="Ground")
    assert f.bounds_polygon_m is None and f.holes_m == [] and f.verified is False
    m = MapData(id="a.b", name="B", realm="A", status="stub")
    assert [x.id for x in m.floors] == ["ground"] and m.connectors == []
    assert not m.is_multi_floor


def test_every_committed_map_file_loads_and_dumps_back_the_same_meaning():
    for path in sorted((ROOT / "data" / "maps").rglob("*.json")):
        if path.name.startswith("_"):  # _index.json, _spawn_rules.json: metadata, as MapRegistry.load skips them
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        m = MapData.model_validate(raw)
        again = MapData.model_validate(json.loads(m.model_dump_json()))
        assert again == m, path
        # fields the localizer reads are exactly what the file says
        assert m.bounds_polygon_m == (
            None if raw.get("bounds_polygon_m") is None else [tuple(p) for p in raw["bounds_polygon_m"]]
        )


def test_two_floor_round_trip():
    m = MapData.model_validate(_two_floor())
    assert m.is_multi_floor
    assert m.floor_index("ground") == 0 and m.floor_index("upper") == 1
    again = MapData.model_validate(json.loads(m.model_dump_json()))
    assert again == m
    assert again.connectors[1].direction == "down"
    assert again.connectors[0].direction == "both"
    assert again.connectors[0].verified is False


def test_connectors_on_floor():
    m = MapData.model_validate(_two_floor())
    assert {c.id for c in m.connectors_on("upper")} == {"stairs_nw", "drop_s"}
    assert m.connectors_on("nowhere") == []


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d["connectors"][0]["upper"].update(floor="attic"), "unknown floor"),
        (lambda d: d["connectors"][0]["upper"].update(floor="ground"), "two different floors"),
        (lambda d: d["connectors"][1].update(direction="both"), "one-way"),
        (
            lambda d: d["connectors"][0].update(
                lower={"floor": "upper", "pos_m": (6, 6)}, upper={"floor": "ground", "pos_m": (6, 6)}
            ),
            "below",
        ),
        (lambda d: d["connectors"][1].update(id="stairs_nw"), "duplicate connector"),
        (lambda d: d["floors"][1].update(id="ground"), "duplicate floor"),
        (lambda d: d["floors"][1].update(bounds_polygon_m=[(0, 0), (90, 0), (90, 64)]), "outside the map bbox"),
        (lambda d: d["connectors"][0]["lower"].update(pos_m=(80.0, 6.0)), "outside the map bbox"),
    ],
)
def test_invalid_floor_data_is_rejected(mutate, msg):
    d = _two_floor()
    mutate(d)
    with pytest.raises(ValidationError, match=msg):
        MapData.model_validate(d)


def test_floor_outline_needs_the_map_footprint():
    d = _two_floor(status="stub", width_m=None, height_m=None, bounds_polygon_m=None)
    with pytest.raises(ValidationError, match="footprint"):
        MapData.model_validate(d)


def test_connector_kinds_are_closed():
    with pytest.raises(ValidationError):
        Connector.model_validate(
            {
                "id": "x",
                "kind": "teleport",
                "lower": {"floor": "a", "pos_m": (0, 0)},
                "upper": {"floor": "b", "pos_m": (0, 0)},
            }
        )


def _inside(pt, poly, tol=0.01) -> bool:
    """Point in polygon, points on the boundary (within tol) count as inside."""
    x, y = pt
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
        if (x - x1 - t * dx) ** 2 + (y - y1 - t * dy) ** 2 <= tol * tol:
            return True
    inside = False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def test_committed_floor_outlines_lie_inside_the_footprint_and_connectors_on_their_floors(registry):
    """The map-level bounds (what the localizer reads) must contain every floor: it is their union."""
    seen = 0
    for m in registry.all():
        if not any(f.bounds_polygon_m for f in m.floors):
            continue
        seen += 1
        foot = m.bounds_polygon_m
        for f in m.floors:
            if not f.bounds_polygon_m:
                continue
            for p in f.bounds_polygon_m:
                assert _inside(p, foot, tol=0.5), (m.id, f.id, p)
        floors = {f.id: f for f in m.floors}
        for c in m.connectors:
            for end in (c.lower, c.upper):
                poly = floors[end.floor].bounds_polygon_m
                if poly:
                    assert _inside(end.pos_m, poly, tol=2.0), (m.id, c.id, end.floor, end.pos_m)
    assert seen >= 6, "Midwich, The Game, the three RPD maps and The Underground Complex carry per-floor outlines"


def _area(poly) -> float:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    n = len(poly)
    return 0.5 * abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n)))


def test_committed_floor_areas_match_the_published_ones(registry):
    """Each floor's walkable area (outline minus holes) against the wiki's per-floor area: within 7 % (the one
    floor beyond 5 % - Midwich's 'Upper Floors' - says why in the map notes); the map total is their sum."""
    for m in registry.all():
        outlined = [f for f in m.floors if f.bounds_polygon_m and f.size_tiles_reported]
        if not outlined:
            continue
        for f in outlined:
            area = _area(f.bounds_polygon_m) - sum(_area(h) for h in f.holes_m)
            pub = f.size_tiles_reported * 64
            assert abs(area - pub) <= 0.07 * pub, (m.id, f.id, area, pub)
            if abs(area - pub) > 0.05 * pub:
                assert m.notes and "allows 7 %" in m.notes, (m.id, f.id)
        if len(outlined) == len(m.floors):
            assert m.size_tiles_reported == pytest.approx(sum(f.size_tiles_reported for f in outlined))
            assert _area(m.bounds_polygon_m) >= max(_area(f.bounds_polygon_m) for f in outlined) - 1.0


# ------------------------------------------------------------------ runtime guard (review 10)
# every map that has a 2-D outline AND more than one floor (m22 added the RPD maps and The Underground Complex): the
# localizer gives each an area at most - a new one is added here on purpose, after reading what `partial` switches on
MULTI_FLOOR_PARTIAL = (
    "silent_hill.midwich_elementary_school",
    "gideon_meat_plant.game",
    "raccoon_city.raccoon_city_police_station",
    "raccoon_city.raccoon_city_police_station_east_wing",
    "raccoon_city.raccoon_city_police_station_west_wing",
    "hawkins_national_laboratory.underground_complex",
)
HENS_SCALED = MULTI_FLOOR_PARTIAL[
    2:
]  # no published size: the scale is Hens' drawing convention (tools/import_floors.py)


def test_the_list_of_multi_floor_maps_with_an_outline_is_complete(registry):
    found = {m.id for m in registry.all() if m.is_multi_floor and m.has_geometry}
    assert found == set(MULTI_FLOOR_PARTIAL)


@pytest.mark.parametrize("map_id", MULTI_FLOOR_PARTIAL)
def test_every_multi_floor_map_with_an_outline_is_held_to_an_area_by_the_localizer(registry, map_id):
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.localization.localizer import Localizer

    loc = Localizer(ManualClock(), registry, deg_per_count=0.05, n_particles=200, seed=1)
    loc.set_map(map_id)
    assert loc.map is not None and loc.map.id == map_id
    assert loc._floors_unknown()  # REASON_FLOORS caps the display at "area", never LOCKED (test below)


@pytest.mark.parametrize("map_id", HENS_SCALED)
def test_maps_scaled_from_a_drawing_convention_say_so_and_claim_nothing(registry, map_id):
    m = registry.get(map_id)
    assert m.status == "partial" and m.verified_patch is None
    assert m.notes and m.notes.startswith(("SCALE UNVERIFIED", "Full RPD is 2v8-only. SCALE UNVERIFIED"))
    assert "Hens" in m.notes and "[floor import]" in m.notes
    assert m.generators == [] and m.exit_gates == [] and m.hatches == []  # gate bars are hints, never candidates
    assert all(not f.verified and f.size_tiles_reported is None for f in m.floors)
    assert all(not c.verified for c in m.connectors)
    assert m.overlay is not None and not m.overlay.calibrated
    assert all(f.bounds_polygon_m for f in m.floors)


class _TwoFloorRegistry:
    """The test arena as if it had a second floor: same outline, same spots, two entries in ``floors``."""

    def __init__(self, registry, map_id: str) -> None:
        self._reg, self._id = registry, map_id
        m = registry.get(map_id)
        self._map = m.model_copy(update={"floors": [*m.floors, Floor(id="upper", name="Upper")]})

    def __contains__(self, map_id: str) -> bool:
        return map_id in self._reg

    def get(self, map_id: str):
        return self._map if map_id == self._id else self._reg.get(map_id)

    def __getattr__(self, name: str):
        return getattr(self._reg, name)


def _poses(registry, arena, seed: int):
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.core.events import PoseEstimate
    from deadbymapper.localization.localizer import Localizer
    from deadbymapper.sim.simulator import run_gen_scenario

    dpc = 0.05
    res = run_gen_scenario(arena, n_visits=4, seed=seed, deg_per_count_true=dpc)
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, registry, deg_per_count=dpc * 1.015, n_particles=3000, seed=seed)
    loc.attach(bus)
    poses: list = []
    bus.subscribe(PoseEstimate, poses.append)
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    return poses


def test_a_two_floor_map_gets_an_area_at_most_never_a_dot_or_locked(registry, arena):
    """One outline for two floors, a scale nobody has checked, no false-LOCKED bench row: until the
    localizer knows floors such a map is never LOCKED and never drawn as a dot - on a run that locks
    and shows a dot on the same map with one floor."""
    from deadbymapper.core.events import PoseStatus
    from deadbymapper.localization import localizer as lz
    from deadbymapper.localization.display import REASON_FLOORS

    assert lz.MULTI_FLOOR_AREA_ONLY is True  # the switch is ON; turning it off needs the bench row
    flat = _poses(registry, arena, 101)
    assert any(p.status == PoseStatus.LOCKED for p in flat) and any(p.display == "dot" for p in flat)
    two = _poses(_TwoFloorRegistry(registry, arena.id), arena, 101)
    assert two and not any(p.status == PoseStatus.LOCKED for p in two)
    assert not any(p.display == "dot" for p in two)
    capped = [p for p in two if p.reason == REASON_FLOORS]
    assert capped and all(p.display == "area" and p.regions for p in capped)


def test_two_floor_maps_are_not_aligned_or_learned_by_themselves(registry):
    import inspect

    from deadbymapper.learning.learners import map_layout

    for map_id in MULTI_FLOOR_PARTIAL:
        m = registry.get(map_id)
        assert m.is_multi_floor and m.has_geometry
    src = inspect.getsource(map_layout.MapLayoutLearner)
    assert src.count("is_multi_floor") == 2  # extract (no alignment) and aggregate ("waiting_for": "floors")
    notes = registry.get("silent_hill.midwich_elementary_school").notes or ""
    assert "SCALE IN DOUBT" in notes and "77 x 76 m" in notes
