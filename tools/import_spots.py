"""Import PUBLISHED possible spots (generators, exit gates, main building, killer shack) into data/maps/**.json
(``MapData.expected``), and check them against the routes the owner placed by hand.

Public knowledge only (docs/FAIR_PLAY.md): no datamined / extracted game data. Inputs, all already in the repo:

* each map's ``tile_grid`` (the 8 m raster from Hens' "No numbers" style + ameljavaid/dbd-clock-overlay, see
  tools/import_callouts.py): ``M`` main building, ``S`` killer shack, ``m`` maze-tile squares, ``L`` other landmark
  squares - ONE published arrangement;
  maps without a grid fall back to their ``structures`` (main building / shack boxes);
* ``exit_gate_hints`` (green bars on BHVR's layout diagram, tools/extract_layout.py);
* ``data/maps/_published_spots.json``: sentences from the community wiki's map pages ("The Warehouse contains a
  Generator on the Upper Floor"), each with the box it was tied to, plus per-map / per-realm layout facts.

What a spot means is in ``world.map_model.ExpectedSpot``. Nothing here is verified; nothing goes into
``generators`` / ``exit_gates`` (the localizer's lists).

The check (``--check <knowledge copy>``): for every trial the owner placed by hand, its generator stops in map
metres (``layout_learning._placed_points``, stops of one generator merged), the distance to the nearest published
generator spot, against uniform random points inside the outline (Monte Carlo, same number of stops). A map whose
spots are not clearly nearer than chance (one-sided p >= ``P_BETTER``) gets ``no_better_than_chance`` and its
generator weights are multiplied by ``NO_BETTER_FACTOR``. Run it on a COPY of the knowledge folder.

    uv run python tools/import_spots.py --report
    uv run python tools/import_spots.py --check <copy of knowledge> --report
    uv run python tools/import_spots.py --check <copy of knowledge> --write     # update data/maps/**.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.world.map_model import (  # noqa: E402
    ExpectedLayout,
    ExpectedSpot,
    LayoutFact,
    MapData,
    SpotCheck,
)

MAPS_DIR = ROOT / "data" / "maps"
PUBLISHED = MAPS_DIR / "_published_spots.json"
CELL_M = 8.0
TILE_CELLS = 2  # a maze tile is 16 m = 2 x 2 grid cells

# base weights (relative trust before the check), by what the spot rests on
W_TEXT_ALWAYS = 0.7  # the wiki says the building contains / always has a generator
W_TEXT_POTENTIAL = 0.4  # the wiki says "potentially" / one of two spots
W_MAIN_UNSTATED = 0.25  # a main building with no sentence about a generator (most hold one: unverified)
W_TILE = 0.3  # a maze-tile square of the published arrangement ("most can hold a generator")
W_SHACK = 0.2  # the killer shack "may hold a generator"
W_LANDMARK = 0.2  # another landmark square
W_GATE = 0.5  # a green exit bar on BHVR's diagram
W_BUILDING = 0.5  # the main building / shack box itself (kind main_building / killer_shack)
MAPPING_GUESS = 0.8  # the sentence names a building we tied to a box by judgement, not by the source's own words

SIGMA_TILE = 5.0  # uniform over a 16 m square: 16 / sqrt(12) = 4.6 m per axis, plus registration
SIGMA_SHACK = 4.0
SIGMA_GATE = 5.0
SIGMA_FLOOR_PAD = 2.0  # added to a box's own spread (registration of the published arrangement)

HIT_M = 8.0
MERGE_M = 4.0  # stops of one trial closer than this are one generator (several visits)
P_BETTER = 0.05
NO_BETTER_FACTOR = 0.4
MIN_STOPS = 3
MC_DRAWS = 4000
SEED = 20261215


# =========================================================================== geometry
def point_in_polygon(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorised even-odd test; poly (N, 2)."""
    inside = np.zeros(x.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xi)
    return inside


def random_in_polygon(poly: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    out: list[np.ndarray] = []
    got = 0
    while got < n:
        p = rng.uniform(lo, hi, size=(max(64, 2 * (n - got)), 2))
        p = p[point_in_polygon(poly, p[:, 0], p[:, 1])]
        out.append(p)
        got += len(p)
    return np.concatenate(out)[:n]


def nearest_dist(points: np.ndarray, spots: np.ndarray) -> np.ndarray:
    if len(spots) == 0:
        return np.full(len(points), np.inf)
    d = np.hypot(points[:, None, 0] - spots[None, :, 0], points[:, None, 1] - spots[None, :, 1])
    return d.min(axis=1)


# =========================================================================== the published arrangement
@dataclass
class Box:
    kind: str  # "M" | "S" | "m" | "L"
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def centre(self) -> tuple[float, float]:
        return (round((self.x0 + self.x1) / 2, 1), round((self.y0 + self.y1) / 2, 1))

    @property
    def spread(self) -> float:
        """1-sigma radius of a point uniform in the box (rms of the two axes)."""
        w, h = self.x1 - self.x0, self.y1 - self.y0
        return math.sqrt((w * w + h * h) / 12.0 / 2.0)


def grid_components(rows: list[str], ch: str) -> list[list[tuple[int, int]]]:
    seen: set[tuple[int, int]] = set()
    comps = []
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            if v != ch or (r, c) in seen:
                continue
            stack, comp = [(r, c)], []
            seen.add((r, c))
            while stack:
                a, b = stack.pop()
                comp.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    q = (a + da, b + db)
                    if (
                        0 <= q[0] < len(rows)
                        and 0 <= q[1] < len(rows[q[0]])
                        and rows[q[0]][q[1]] == ch
                        and q not in seen
                    ):
                        seen.add(q)
                        stack.append(q)
            comps.append(sorted(comp))
    return comps


def split_tiles(comp: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """A component of maze squares -> 16 m tiles (2 x 2 cells), greedily from the top-left; left-over cells form
    their own (smaller) piece."""
    left = set(comp)
    out = []
    for r, c in sorted(comp):
        block = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
        if all(b in left for b in block):
            out.append(block)
            left -= set(block)
    if left:
        for piece in _connected(left):
            out.append(piece)
    return out


def _connected(cells: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    left = set(cells)
    out = []
    while left:
        stack = [left.pop()]
        comp = list(stack)
        while stack:
            a, b = stack.pop()
            for q in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if q in left:
                    left.discard(q)
                    stack.append(q)
                    comp.append(q)
        out.append(sorted(comp))
    return out


def cells_box(kind: str, cells: list[tuple[int, int]], origin: tuple[float, float], cell: float) -> Box:
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    ox, oy = origin
    return Box(kind, ox + min(cs) * cell, oy + min(rs) * cell, ox + (max(cs) + 1) * cell, oy + (max(rs) + 1) * cell)


def layout_boxes(m: MapData) -> tuple[list[Box], str]:
    """The published arrangement as boxes, and where it came from: the tile grid's kinds first; a kind the grid
    does not hold comes from ``structures`` / ``tile_slots`` (BHVR diagram, callout boxes)."""
    boxes: list[Box] = []
    srcs = []
    have: set[str] = set()
    if m.tile_grid is not None:
        g = m.tile_grid
        for ch in ("M", "S", "L"):
            boxes += [cells_box(ch, comp, g.origin_m, g.cell_m) for comp in grid_components(g.rows, ch)]
        for comp in grid_components(g.rows, "m"):
            boxes += [cells_box("m", t, g.origin_m, g.cell_m) for t in split_tiles(comp)]
        have = {b.kind for b in boxes}
        if have:
            srcs.append("tile_grid")
    extra = []
    for s in m.structures:
        kind = {"main_building": "M", "killer_shack": "S", "tile": "m", "landmark": "L"}.get(s.type)
        if kind is None or kind in have or s.floor != "ground":
            continue
        xs = [p[0] for p in s.polygon_m]
        ys = [p[1] for p in s.polygon_m]
        extra.append(Box(kind, min(xs), min(ys), max(xs), max(ys)))
    if "m" not in have:
        for t in m.tile_slots:
            x, y = t.origin_m
            extra.append(Box("m", x, y, x + t.size_m[0], y + t.size_m[1]))
    if extra:
        srcs.append("structures / tile_slots")
    return boxes + extra, " + ".join(srcs) or "nothing"


# =========================================================================== building the expected block
def _published() -> dict[str, Any]:
    if not PUBLISHED.exists():
        return {"maps": {}, "realms": {}}
    return json.loads(PUBLISHED.read_text(encoding="utf-8"))


def _r1(v: float) -> float:
    return round(float(v), 1)


def build_expected(m: MapData, pub: dict[str, Any], today: str) -> ExpectedLayout | None:
    """Every spot the published sources give for one map (weights BEFORE the check)."""
    if not m.has_geometry:
        return None
    entry = (pub.get("maps") or {}).get(m.id, {})
    realm = (pub.get("realms") or {}).get(m.realm, {})
    boxes, layout_src = layout_boxes(m)
    spots: list[ExpectedSpot] = []
    ids: set[str] = set()

    def add(**kw: Any) -> None:
        base, n = kw["id"], 2
        while kw["id"] in ids:
            kw["id"] = f"{base}_{n}"
            n += 1
        ids.add(kw["id"])
        kw["pos_m"] = (_r1(kw["pos_m"][0]), _r1(kw["pos_m"][1]))
        kw["sigma_m"] = _r1(kw["sigma_m"])
        kw["weight"] = round(min(1.0, max(0.01, kw["weight"])), 3)
        spots.append(ExpectedSpot(**kw))

    by_kind: dict[str, list[Box]] = {}
    for b in boxes:
        by_kind.setdefault(b.kind, []).append(b)
    mains = by_kind.get("M", [])
    shacks = by_kind.get("S", [])
    anchors = {"main_building": mains, "killer_shack": shacks, "landmark": by_kind.get("L", [])}
    stated: set[str] = set()

    # 1. sentences of the wiki tied to a box (a "potentially" about a box that already has an "always" adds nothing)
    sure = {str(g.get("anchor")) for g in entry.get("generators", []) if g.get("certainty") == "always"}
    for i, g in enumerate(entry.get("generators", [])):
        anchor = str(g.get("anchor", ""))
        if g.get("certainty") != "always" and anchor in sure:
            continue
        if anchor == "map_centre":
            pos, sig = (m.width_m / 2, m.height_m / 2), float(g.get("sigma_m", 10.0))
            cand = [(pos, sig)]
        else:
            cand = [(b.centre, b.spread + SIGMA_FLOOR_PAD) for b in anchors.get(anchor, [])]
        if not cand:
            continue  # the sentence names something we cannot place: kept as a fact only
        stated.add(anchor)
        always = g.get("certainty") in ("always", "contains")
        w = W_TEXT_ALWAYS if always else W_TEXT_POTENTIAL
        if g.get("mapping") == "guess":
            w *= MAPPING_GUESS
        for pos, sig in cand:
            add(
                id=f"gen_text_{i + 1}",
                kind="generator",
                pos_m=pos,
                sigma_m=float(g.get("sigma_m", sig)),
                weight=w / max(1, len(cand)) if anchor != "map_centre" else w,
                p_present=1.0 if g.get("certainty") == "always" else None,
                stability="fixed" if anchor == "map_centre" else "anchored",
                anchor=f"{anchor}:{g.get('anchor_name', '')}".rstrip(":"),
                source=f"Dead by Daylight Wiki, map page ({g.get('anchor_name', anchor)} tied to the published "
                f"{anchor.replace('_', ' ')} box of the {layout_src})",
                source_url=g.get("url"),
                accessed=g.get("accessed"),
                quote=g.get("quote"),
                note=g.get("note"),
            )
    # 2. the published arrangement: main building, shack, maze tiles, landmark squares
    for j, b in enumerate(mains):
        add(
            id=f"main_building_{j + 1}",
            kind="main_building",
            pos_m=b.centre,
            sigma_m=b.spread + SIGMA_FLOOR_PAD,
            weight=W_BUILDING,
            stability="anchored",
            anchor="M",
            source=f"Published layout: {layout_src}",
            note=f"box {b.x1 - b.x0:.0f} x {b.y1 - b.y0:.0f} m",
        )
        if "main_building" not in stated:
            add(
                id=f"gen_main_{j + 1}",
                kind="generator",
                pos_m=b.centre,
                sigma_m=b.spread + SIGMA_FLOOR_PAD,
                weight=W_MAIN_UNSTATED,
                stability="anchored",
                anchor="M",
                source=f"Published layout ({layout_src}); no map-page sentence: main buildings usually hold a "
                "generator (wiki Generators: landmark-building generators are usually yellow) - guess",
            )
    for j, b in enumerate(shacks):
        add(
            id=f"killer_shack_{j + 1}",
            kind="killer_shack",
            pos_m=b.centre,
            sigma_m=SIGMA_SHACK,
            weight=W_BUILDING,
            stability="anchored",
            anchor="S",
            source=f"Published layout: {layout_src}",
        )
        if "killer_shack" not in stated:
            add(
                id=f"gen_shack_{j + 1}",
                kind="generator",
                pos_m=b.centre,
                sigma_m=SIGMA_SHACK,
                weight=W_SHACK,
                stability="anchored",
                anchor="S",
                source=f"Published layout ({layout_src}); wiki Killer_Shack: the shack may hold a generator",
                source_url="https://deadbydaylight.wiki.gg/wiki/Killer_Shack",
            )
    for j, b in enumerate(by_kind.get("m", [])):
        add(
            id=f"gen_tile_{j + 1:02d}",
            kind="generator",
            pos_m=b.centre,
            sigma_m=max(SIGMA_TILE, b.spread + SIGMA_FLOOR_PAD),
            weight=W_TILE,
            stability="tile",
            anchor="m",
            source=f"Published layout ({layout_src}); wiki Maze_Tiles: most maze tiles can hold a generator, "
            "tile contents and rotation are random per trial",
            source_url="https://deadbydaylight.wiki.gg/wiki/Maze_Tiles",
        )
    if "landmark" not in stated:
        for j, b in enumerate(by_kind.get("L", [])):
            add(
                id=f"gen_landmark_{j + 1}",
                kind="generator",
                pos_m=b.centre,
                sigma_m=max(SIGMA_TILE, b.spread + SIGMA_FLOOR_PAD),
                weight=W_LANDMARK,
                stability="tile",
                anchor="L",
                source=f"Published layout ({layout_src}); other landmark square - guess",
            )
    # 3. exit gates
    for j, h in enumerate(m.exit_gate_hints):
        add(
            id=f"gate_{j + 1}",
            kind="exit_gate",
            pos_m=h.pos_m,
            floor=h.floor,
            sigma_m=max(SIGMA_GATE, h.sigma_m),
            weight=W_GATE,
            stability="unknown",
            anchor=h.id,
            source="BHVR layout diagram (wiki AltMapOutline), green exit bar (tools/extract_layout.py); patch 8.1.0 "
            "'updated the placement of the Exit Gates' - the diagram may predate it",
            note=h.note,
        )
    if not spots and not entry and not realm:
        return None
    facts = [
        LayoutFact.model_validate(f)
        for f in [*pub.get("general_facts", []), *realm.get("facts", []), *entry.get("facts", [])]
    ]
    general = dict(pub.get("general_fixity", {}))
    have = {b.kind for b in layout_boxes(m)[0]}
    for part, ch in (("main_building", "M"), ("killer_shack", "S")):
        if ch not in have:  # a general guide sentence says nothing about a building this map may not have
            general.pop(part, None)
    fix = {**general, **realm.get("fixity", {}), **entry.get("fixity", {})}
    return ExpectedLayout(
        spots=spots,
        main_building=fix.get("main_building", "unknown"),
        killer_shack=fix.get("killer_shack", "unknown"),
        tile_slots=fix.get("tile_slots", "unknown"),
        exit_gates=fix.get("exit_gates", "unknown"),
        mirrored_or_rotated=fix.get("mirrored_or_rotated", "unknown"),
        facts=facts,
        imported=today,
    )


# =========================================================================== the check
def merge_stops(stops: list[tuple[float, float]], merge_m: float = MERGE_M) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for x, y in stops:
        for o in out:
            if math.hypot(o[0] / o[2] - x, o[1] / o[2] - y) < merge_m:
                o[0] += x
                o[1] += y
                o[2] += 1
                break
        else:
            out.append([x, y, 1])
    return [(o[0] / o[2], o[1] / o[2]) for o in out]


def check_spots(
    poly: list[tuple[float, float]],
    spots: list[tuple[float, float]],
    stops: list[tuple[float, float]],
    *,
    trials: int,
    kind: str = "generator",
    draws: int = MC_DRAWS,
    seed: int = SEED,
    today: str | None = None,
) -> SpotCheck:
    """Placed stops vs uniform random points in the outline: median nearest distance and hits within HIT_M."""
    n = len(stops)
    if n < MIN_STOPS or not spots:
        return SpotCheck(kind=kind, trials=trials, stops=n, verdict="too_few_stops", hit_m=HIT_M, checked=today)
    P = np.asarray(poly, float)
    S = np.asarray(spots, float)
    d = nearest_dist(np.asarray(stops, float), S)
    med, hit = float(np.median(d)), float(np.mean(d <= HIT_M))
    rng = np.random.default_rng(seed)
    R = random_in_polygon(P, draws * n, rng)
    dr = nearest_dist(R, S).reshape(draws, n)
    meds = np.median(dr, axis=1)
    p = float((np.sum(meds <= med) + 1) / (draws + 1))
    return SpotCheck(
        kind=kind,
        trials=trials,
        stops=n,
        median_m=round(med, 1),
        chance_median_m=round(float(np.median(dr)), 1),
        hit_rate=round(hit, 2),
        chance_hit_rate=round(float(np.mean(dr <= HIT_M)), 2),
        hit_m=HIT_M,
        p_value=round(p, 4),
        verdict="better_than_chance" if p < P_BETTER else "no_better_than_chance",
        checked=today,
    )


def cross_trial(
    poly: list[tuple[float, float]], rows: list[dict[str, Any]], *, draws: int = 500, seed: int = SEED
) -> tuple[float, float, float, float, int] | None:
    """The control: do the owner's placed trials of ONE map agree with each other? Every stop of trial i -> the
    nearest stop of trial j (all ordered pairs), against random points. (median, chance median, hit, chance hit,
    pairs); None with fewer than two trials that have stops. A reference that does not beat chance against itself
    cannot judge published spots either."""
    trials = [np.asarray(r["generator"], float) for r in rows if len(r["generator"]) >= 2]
    if len(trials) < 2:
        return None
    rng = np.random.default_rng(seed)
    P = np.asarray(poly, float)
    obs, rnd = [], []
    pairs = 0
    for i, A in enumerate(trials):
        for j, B in enumerate(trials):
            if i == j:
                continue
            pairs += 1
            obs.append(nearest_dist(A, B))
            rnd.append(nearest_dist(random_in_polygon(P, draws * len(A), rng), B))
    o, r = np.concatenate(obs), np.concatenate(rnd)
    return float(np.median(o)), float(np.median(r)), float(np.mean(o <= HIT_M)), float(np.mean(r <= HIT_M)), pairs


def pooled_check(
    items: list[tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]],
    *,
    draws: int = MC_DRAWS,
    seed: int = SEED,
) -> tuple[int, int, float, float]:
    """All maps at once: (stops, hits within HIT_M, expected hits by chance, one-sided p of that many hits)."""
    rng = np.random.default_rng(seed)
    n_all, hits, sims = 0, 0, np.zeros(draws)
    for poly, spots, stops in items:
        if not stops or not spots:
            continue
        S = np.asarray(spots, float)
        hits += int(np.sum(nearest_dist(np.asarray(stops, float), S) <= HIT_M))
        n = len(stops)
        n_all += n
        R = random_in_polygon(np.asarray(poly, float), draws * n, rng)
        sims += (nearest_dist(R, S) <= HIT_M).reshape(draws, n).sum(axis=1)
    p = float((np.sum(sims >= hits) + 1) / (draws + 1))
    return n_all, hits, float(sims.mean()), p


def placed_stops(knowledge: Path, maps: dict[str, MapData]) -> dict[str, list[dict[str, Any]]]:
    """map id -> [{trial, generator: [(x, y)], exit_gate: [(x, y)]}] from the owner's manual placements."""
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.localization import layout_learning

    store = KnowledgeStore(knowledge)
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in sorted(store.section("map_layout").get("by_map", {})):
        if mid not in maps:
            continue
        for td in layout_learning.map_trials(store, mid):
            if td.manual is None:
                continue
            x0, y0, psi, dpc = td.manual
            al = layout_learning.Alignment(x0, y0, psi, 1.0, "manual", dpc, td.manual_scale)
            pts = layout_learning._placed_points(td, al)
            row: dict[str, Any] = {"trial": td.key}
            for kind in ("generator", "exit_gate"):
                row[kind] = merge_stops([(x, y) for k, x, y, _w, _key in pts if k == kind])
            out.setdefault(mid, []).append(row)
    return out


def apply_check(exp: ExpectedLayout, checks: list[SpotCheck]) -> ExpectedLayout:
    """Lower the generator weights of a map whose spots did no better than chance; record the checks."""
    gen = next((c for c in checks if c.kind == "generator"), None)
    spots = exp.spots
    if gen is not None and gen.verdict == "no_better_than_chance":
        spots = [
            s.model_copy(update={"weight": round(max(0.01, s.weight * NO_BETTER_FACTOR), 3)})
            if s.kind == "generator"
            else s
            for s in spots
        ]
    return exp.model_copy(update={"spots": spots, "checks": checks})


# =========================================================================== main
def load_maps() -> dict[str, tuple[Path, dict[str, Any], MapData]]:
    out = {}
    for path in sorted(MAPS_DIR.rglob("*.json")):
        if path.name.startswith("_") or "_test" in path.parts:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        out[data["id"]] = (path, data, MapData.model_validate(data))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, help="a COPY of the knowledge folder with the owner's placed routes")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--write", action="store_true", help="update data/maps/**.json (only the 'expected' block)")
    ap.add_argument("--only", help="one map id")
    ap.add_argument("--json", type=Path, help="write the per-map table as JSON here")
    a = ap.parse_args(argv)
    today = dt.date.today().isoformat()
    maps = load_maps()
    if a.only:
        maps = {k: v for k, v in maps.items() if k == a.only}
    pub = _published()
    stops = placed_stops(a.check, {k: v[2] for k, v in maps.items()}) if a.check else {}
    table = []
    pooled: dict[str, list] = {"all": [], "text": [], "tile": []}
    controls = []
    for mid, (path, data, m) in maps.items():
        exp = build_expected(m, pub, today)
        if exp is None:
            continue
        checks: list[SpotCheck] = []
        rows = stops.get(mid, [])
        if a.check and m.bounds_polygon_m:
            gen_spots = [s.pos_m for s in exp.spots if s.kind == "generator"]
            g = [p for r in rows for p in r["generator"]]
            ck = check_spots(m.bounds_polygon_m, gen_spots, g, trials=len(rows), today=today)
            ctl = cross_trial(m.bounds_polygon_m, rows)
            if ctl is not None:
                controls.append((mid, ctl))
                ck = ck.model_copy(
                    update={
                        "note": f"control: the placed trials against each other ({ctl[4]} pairs): median "
                        f"{ctl[0]:.1f} m vs chance {ctl[1]:.1f} m, within {HIT_M:.0f} m {ctl[2]:.2f} vs {ctl[3]:.2f}"
                    }
                )
            elif ck.verdict != "too_few_stops":
                ck = ck.model_copy(update={"note": "control: one placed trial only - the reference is unchecked"})
            checks.append(ck)
            pooled["all"].append((m.bounds_polygon_m, gen_spots, g))
            pooled["text"].append((m.bounds_polygon_m, [s.pos_m for s in exp.spots if s.id.startswith("gen_text")], g))
            pooled["tile"].append((m.bounds_polygon_m, [s.pos_m for s in exp.spots if s.stability == "tile"], g))
            gates = [p for r in rows for p in r["exit_gate"]]
            gate_spots = [s.pos_m for s in exp.spots if s.kind == "exit_gate"]
            if gates and gate_spots:
                checks.append(
                    check_spots(m.bounds_polygon_m, gate_spots, gates, trials=len(rows), kind="exit_gate", today=today)
                )
        elif m.expected is not None:
            checks = list(m.expected.checks)  # keep the last check when not re-run
        exp = apply_check(exp, checks)
        n_gen = sum(s.kind == "generator" for s in exp.spots)
        n_gate = sum(s.kind == "exit_gate" for s in exp.spots)
        gc = next((c for c in checks if c.kind == "generator"), None)
        table.append(
            {
                "map": mid,
                "gens": n_gen,
                "gates": n_gate,
                "text": sum(s.id.startswith("gen_text") for s in exp.spots),
                "check": gc.model_dump(mode="json") if gc else None,
            }
        )
        if a.write:
            data["expected"] = json.loads(exp.model_dump_json(exclude_none=True))
            MapData.model_validate(data)
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if a.report or not a.write:
        print(f"{'map':48s} gens gates text  stops  med  chance  hit  chance   p      verdict")
        for t in table:
            c = t["check"] or {}
            print(
                f"{t['map']:48s} {t['gens']:4d} {t['gates']:5d} {t['text']:4d}  {c.get('stops', 0):5d} "
                f"{c.get('median_m') or 0:5.1f} {c.get('chance_median_m') or 0:6.1f}  "
                f"{c.get('hit_rate') or 0:4.2f} {c.get('chance_hit_rate') or 0:5.2f}  {c.get('p_value') or 0:6.4f} "
                f"{c.get('verdict', '-')}"
            )
        if a.check:
            print(f"\npooled over all checked maps (hits within {HIT_M:.0f} m of a spot of that group):")
            for name, items in pooled.items():
                n, hits, exp_hits, p = pooled_check(items)
                print(f"  {name:5s} stops {n:4d}  hits {hits:4d}  chance {exp_hits:6.1f}  p {p:.4f}")
            print("\ncontrol - the owner's placed trials of one map against each other:")
            for mid, (med, cmed, hit, chit, pairs) in controls:
                print(
                    f"  {mid:48s} pairs {pairs}  median {med:5.1f} vs chance {cmed:5.1f}  hit {hit:.2f} vs {chit:.2f}"
                )
    if a.json:
        a.json.write_text(json.dumps(table, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
