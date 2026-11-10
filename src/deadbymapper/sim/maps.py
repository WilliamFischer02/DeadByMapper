"""Synthetic map variants for benchmarks: real-map-like outlines with NO landmark knowledge.

``azarov_like`` reproduces the shape class the map lane is registering for real maps (8 m tile grid):
a concave plus/hourglass outline, 8 tiles wide at the top and bottom, 12 tiles at the widest, 18 tiles
tall, notched on both sides in the middle - 176 tiles = 11,264 m^2. It is mirror- AND 180-degree
symmetric, so walkability alone can never tell the mirrored poses apart: the honest answer there is
"two (or four) places", never LOCKED. ``with_structures=True`` adds two asymmetric solid footprints
(a main building and a shack, as community callouts provide) which break the symmetry.
"""

from __future__ import annotations

from ..world.map_model import ExitGateCandidate, MapData, SpawnCandidate, Structure

TILE = 8.0


def azarov_like(*, with_structures: bool = False, with_objects: bool = False) -> MapData:
    """``with_objects``: 14 generator spots and 2 exit gates (synthetic, for the TRUTH side of benches:
    the app is given ``strip_landmarks`` of it, i.e. the outline only)."""
    t = TILE
    # (row range, x0 tile, x1 tile): rows 0-3 narrow, 4-7 wide, 8-9 notch, 10-13 wide, 14-17 narrow
    poly = [
        (2 * t, 0.0), (10 * t, 0.0), (10 * t, 4 * t), (12 * t, 4 * t), (12 * t, 8 * t), (10 * t, 8 * t),
        (10 * t, 10 * t), (12 * t, 10 * t), (12 * t, 14 * t), (10 * t, 14 * t), (10 * t, 18 * t), (2 * t, 18 * t),
        (2 * t, 14 * t), (0.0, 14 * t), (0.0, 10 * t), (2 * t, 10 * t), (2 * t, 8 * t), (0.0, 8 * t),
        (0.0, 4 * t), (2 * t, 4 * t),
    ]  # fmt: skip
    structures: list[Structure] = []
    if with_structures:
        structures = [
            Structure(
                id="main",
                type="main_building",
                polygon_m=[(30.0, 40.0), (54.0, 40.0), (54.0, 58.0), (30.0, 58.0)],
                solid=True,
            ),
            Structure(
                id="shack",
                type="killer_shack",
                polygon_m=[(58.0, 100.0), (70.0, 100.0), (70.0, 110.0), (58.0, 110.0)],
                solid=True,
            ),
        ]
    gens: list[SpawnCandidate] = []
    gates: list[ExitGateCandidate] = []
    if with_objects:
        spots = [
            (24.0, 10.0), (62.0, 14.0), (40.0, 30.0), (74.0, 34.0), (10.0, 44.0), (88.0, 52.0), (60.0, 62.0),
            (22.0, 70.0), (44.0, 84.0), (86.0, 92.0), (8.0, 100.0), (62.0, 104.0) if not with_structures
            else (50.0, 108.0), (30.0, 122.0), (70.0, 134.0),
        ]  # fmt: skip
        gens = [SpawnCandidate(id=f"g{i}", pos_m=p) for i, p in enumerate(spots)]
        gates = [
            ExitGateCandidate(id="gate_n", pos_m=(30.0, 0.6), sigma_m=1.0),
            ExitGateCandidate(id="gate_e", pos_m=(95.4, 96.0), sigma_m=1.0),
        ]
    suffix = ("_structures" if with_structures else "") + ("_objects" if with_objects else "")
    return MapData(
        id="sim.azarov_like" + suffix,
        name="Azarov-like outline" + (" + 2 structures" if with_structures else ""),
        realm="Simulation",
        status="synthetic",
        width_m=12 * t,
        height_m=18 * t,
        bounds_polygon_m=poly,
        structures=structures,
        generators=gens,
        exit_gates=gates,
        survivor_spawns=[
            SpawnCandidate(id="s1", pos_m=(48.0, 6.0)),
            SpawnCandidate(id="s2", pos_m=(48.0, 138.0)),
            SpawnCandidate(id="s3", pos_m=(6.0, 48.0)),
            SpawnCandidate(id="s4", pos_m=(90.0, 96.0)),
        ],
    )


def strip_landmarks(m: MapData) -> MapData:
    """The same map with generator / exit-gate / hatch knowledge removed (bounds + structures only)."""
    return m.model_copy(
        update={
            "id": m.id + "_nolm" if not m.id.endswith("_nolm") else m.id,
            "generators": [],
            "exit_gates": [],
            "hatches": [],
        }
    )


def with_generators(m: MapData, gens: list[SpawnCandidate]) -> MapData:
    return m.model_copy(update={"generators": gens})
