"""Observability study: how many bits each evidence source gives, and how fast a pose becomes unique.

    uv run python tools/study_observability.py --maps thompson_house --seeds 100 --out <scratch>/obs.json
    uv run python tools/study_observability.py --list                       # the rows (evidence combinations)
    uv run python tools/study_observability.py --symmetry                   # outline self-similarity per map
    uv run python tools/study_observability.py --rows R0,R7 --seeds 5       # a quick look

Research tool (docs/research/2026-12-16/observability.md). It does NOT run the app's localizer: it runs an
IDEAL OBSERVER - an exact (discretised) Bayes filter over the pose (x, y, psi) on a REAL map outline from
data/maps, with the evidence models written below - so a row says what the evidence CAN give, an upper bound
for any estimator that uses the same evidence. Nothing here reads game data: outlines are the repo's own map
files; generator spot lists, spawn spots, clutter and routes are drawn by this file from its seed.

State: psi = map heading - odometry heading (deg, 0 = map up, clockwise), position in 2 m cells, psi in 4 deg
bins. Prior: uniform over the walkable outline and psi (or a spawn prior for the row that has one).
Per 1 s step: the odometry step moves each psi slice by its own rotated displacement (exact sub-cell residuals
per slice), position and heading diffuse by the filter's process model, the outline costs every hypothesis
outside the wall (the repo's 1.2 nats/m beyond 1 m, capped at 4 nats per 2 m walked), and evidence events
multiply in.

Truth model (per seed, shared by every row = paired comparison): spawn, a wander, then generators repaired one
after another (nearest of two / three, 30-70 s each), heading error e(t) per the row's heading condition,
"today" realism (all from docs/LOCALIZATION.md): heading random walk + jumps N(0, 15 deg) once per 40 s, a
per-trial turn-rate offset N(0, 5 %) on the net counted yaw (the camera spins 360 deg once per 30 s of running
and looks around during repairs), speed N(1, 4 %), haste 1.5 x for 3 s once per 60 s, and pushes against
obstacles (0.6-1.5 s, once per 60 s of walking) that the odometry counts as movement unless the row has
"blocked knowledge". Clutter (boxes not in the map: tile walls, rocks) is drawn per trial; rays and sightings
see it, the filter's map does not (except the full-map row).

Output per row (over seeds): median time to a UNIQUE pose (posterior mass >= 0.9 inside a 5 m disc), how
often the first unique pose is WRONG (disc centre > 10 m from the truth), runs ever unique-and-wrong, correct
unique by 90 s, bits gained (prior entropy - posterior entropy of the xy marginal, 2 m cells) at 30 / 60 / 90 s.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.core.geometry import points_in_polygon  # noqa: E402

RES = 2.0  # m per filter cell
NPSI = 90  # psi bins (4 deg)
PSI_STEP = 360.0 / NPSI
PAD = 3  # cells of padding around the outline (mass that leaves the map lands here and pays)
FINE = 0.25  # m per cell of the truth's world raster (clutter, raycasts)
DT = 1.0  # s per filter step
RMAX = 25.0  # m, rays: beyond this nothing is returned (fog / depth range)
UNIQUE_MASS = 0.9
UNIQUE_R = 5.0
WRONG_M = 10.0
N_CAND = 14  # listed generator spots (7 spawn per trial; docs/research/2026-12-14/5: "more locations than generators")
N_SPAWNED = 7
CAND_SEP = 14.0  # ASSUMPTION: generators stand >= ~12-16 m apart (unverified in every source read)
STANDOFF = 1.0  # m, the player's root next to the generator
OUT_COST = 1.2  # nats per m outside, beyond OUT_FREE (repo: global_match OUTSIDE_COST_PER_M)
OUT_FREE = 1.0
OUT_CAP = 4.0
EPS_FLOOR = 1e-4  # per step mixture with uniform (sensor resetting); keeps a wrongly penalised truth alive

MAP_FILES = {
    "thompson_house": "coldwind_farm/thompson_house.json",
    "mothers_dwelling": "red_forest/mothers_dwelling.json",
    "azarovs_resting_place": "autohaven_wreckers/azarovs_resting_place.json",
    "badham_preschool": "springwood/badham_preschool.json",
    "shelter_woods": "macmillan_estate/shelter_woods.json",
    "coal_tower": "macmillan_estate/coal_tower.json",
    "ormond_lake_mine": "ormond/ormond_lake_mine.json",
    "wreckers_yard": "autohaven_wreckers/wreckers_yard.json",
    "garden_of_joy": "withered_isle/garden_of_joy.json",
}


# ---------------------------------------------------------------------------------------------- rows
@dataclass(frozen=True)
class Row:
    name: str
    label: str
    heading: str = "today"  # "today" (realistic, jumps + turn offset), or "rw1" / "rw5" / "rw15" (matched random walk)
    spots_sigma: float | None = None  # listed generator spots, per-axis sigma (m); None = no list
    spots_moved: float = 0.0  # share of spawned generators that stand 16 m away from their listed spot (layout moved)
    spots_published: bool = (
        False  # a PUBLISHED-quality list: 4 of the 14 real places (sigma spots_sigma) + 4 false spots
    )
    list_trust: float = 0.95  # share of repairs the filter believes happen at a listed spot (rest: anywhere)
    blocked: bool = False  # the stuck gate knows when the keys push but the player does not move
    rays_sigma: float | None = None  # 10-ray free-space profile, noise (m); None = no rays
    rays_full_map: bool = False  # rays matched against the TRUE interior (an upper bound: no such maps exist)
    sightings: bool = False  # generator sightings, 10 deg bearing / 20 % range, against the spot list
    spawn_prior: bool = False  # learned spawn spots (6 per map, 70 % right)
    perfect_speed: bool = False  # no speed / haste / push errors at all (symmetry floor rows)
    rays_see_through: float = 0.3  # ASSUMPTION: share of depth readings that go past the outer wall
    compass: int = (
        0  # absolute heading at the start: 0 = none, 90 = known modulo 90 deg (walls on the tile lattice), 360
    )
    landmarks: float | None = None  # 2 UNIQUE fixed landmarks (main building, shack) sighted; listed sigma (m)
    landmarks_off: float = 0.0  # MIS-SPECIFIED: the listed landmark stands this far from the truth (m)
    corners: int = 0  # the player walks to the outer wall and presses F8 at this many outline corners
    corner_sigma: float = 1.5  # m: where the player stands at a pressed corner, as the filter believes it
    corner_hug: bool = False  # the legs between presses follow the outer wall (evidence: near the outline)
    corner_false: float = 0.0  # share of presses NOT at an outline corner (an inner wall taken for the outer one)
    outline_err: bool = False  # the filter's outline is wrong by one 8 m wall segment (an 8 x 8 m notch)
    turn_off: float = 0.0  # the turn rate is off by this share (replaces the per-trial N(0, 5 %) offset)


def _rows() -> list[Row]:
    r = Row
    return [
        r("R0", "outline only, heading today (jumps + 5 % turn offset)"),
        r("R1", "outline only, heading 15 deg/min (matched)", heading="rw15"),
        r("R2", "outline only, heading 5 deg/min", heading="rw5"),
        r("R3", "outline only, heading 1 deg/min, perfect speed (symmetry floor)", heading="rw1", perfect_speed=True),
        r("R4", "outline + blocked knowledge, heading today", blocked=True),
        r("R5", "outline + spots sigma 10 m, heading today", spots_sigma=10.0),
        r("R6", "outline + spots sigma 5 m, heading today", spots_sigma=5.0),
        r("R7", "outline + spots sigma 2 m, heading today", spots_sigma=2.0),
        r("R8", "outline + rays 2 m noise, heading today", rays_sigma=2.0),
        r("R9", "outline + rays 1 m noise, heading today", rays_sigma=1.0),
        r("R10", "outline + rays 0.5 m noise, heading today", rays_sigma=0.5),
        r(
            "R11",
            "outline + rays 1 m vs FULL interior map (upper bound)",
            rays_sigma=1.0,
            rays_full_map=True,
            rays_see_through=0.05,
        ),
        r("R14", "outline + rays 1 m, OPAQUE walls (see-through 0.05)", rays_sigma=1.0, rays_see_through=0.05),
        r("R12", "outline + spots 5 m + sightings, heading today", spots_sigma=5.0, sightings=True),
        r("R13", "outline + spawn prior, heading today", spawn_prior=True),
        r("C1", "heading 5 + spots 5 m", heading="rw5", spots_sigma=5.0),
        r("C2", "heading 5 + spots 2 m", heading="rw5", spots_sigma=2.0),
        r(
            "C3",
            "heading 5 + spots 5 m + blocked + sightings",
            heading="rw5",
            spots_sigma=5.0,
            blocked=True,
            sightings=True,
        ),
        r(
            "C4",
            "heading 5 + spots 2 m + blocked + sightings + rays 1 m",
            heading="rw5",
            spots_sigma=2.0,
            blocked=True,
            sightings=True,
            rays_sigma=1.0,
        ),
        r("C5", "heading today + spots 2 m + sightings", spots_sigma=2.0, sightings=True),
        r("C6", "heading 5 + spots 2 m + spawn prior", heading="rw5", spots_sigma=2.0, spawn_prior=True),
        r("C7", "heading today + spots 2 m + blocked", spots_sigma=2.0, blocked=True),
        r(
            "M1",
            "MIS-SPECIFIED: heading 5 + spots 2 m, 30 % of generators 16 m off their spot",
            heading="rw5",
            spots_sigma=2.0,
            spots_moved=0.3,
        ),
        r("M2", "MIS-SPECIFIED: heading today + spots 2 m, 30 % moved 16 m", spots_sigma=2.0, spots_moved=0.3),
        r(
            "C8",
            "heading 5 + spots 2 m + rays 1 m (C4 without blocked / sightings)",
            heading="rw5",
            spots_sigma=2.0,
            rays_sigma=1.0,
        ),
        r("C9", "heading today + spots 2 m + rays 1 m", spots_sigma=2.0, rays_sigma=1.0),
        r("C10", "heading 5 + spots 5 m + rays 1 m", heading="rw5", spots_sigma=5.0, rays_sigma=1.0),
        r(
            "M3",
            "MIS-SPECIFIED: C8 with 30 % of generators 16 m off their spot",
            heading="rw5",
            spots_sigma=2.0,
            rays_sigma=1.0,
            spots_moved=0.3,
        ),
        r(
            "H8",
            "compass mod 90 + heading 1 + spots 2 m + rays 1 m",
            heading="rw1",
            compass=90,
            spots_sigma=2.0,
            rays_sigma=1.0,
        ),
        r(
            "P1",
            "PUBLISHED-quality list (4 true of 14 places, sigma 10 m, + 4 false), honest trust 0.3, heading today",
            spots_sigma=10.0,
            spots_published=True,
            list_trust=0.3,
        ),
        r(
            "P2",
            "PUBLISHED-quality list, TRUSTED like a real list (0.95), heading 5",
            heading="rw5",
            spots_sigma=10.0,
            spots_published=True,
        ),
        r(
            "P3",
            "PUBLISHED-quality list, honest trust 0.3, compass 90 + heading 1 + spawn prior",
            heading="rw1",
            compass=90,
            spawn_prior=True,
            spots_sigma=10.0,
            spots_published=True,
            list_trust=0.3,
        ),
        r("K1", "outline + 2 unique landmarks sighted (sigma 3 m), heading today", landmarks=3.0),
        r("K2", "heading 5 + landmarks 3 m + spots 5 m (slot-level)", heading="rw5", landmarks=3.0, spots_sigma=5.0),
        r(
            "K3",
            "heading today + landmarks 3 m + spots 5 m + spawn prior",
            landmarks=3.0,
            spots_sigma=5.0,
            spawn_prior=True,
        ),
        r(
            "K4",
            "compass mod 90 + heading 1 + landmarks 3 m + spots 5 m",
            heading="rw1",
            compass=90,
            landmarks=3.0,
            spots_sigma=5.0,
        ),
        r(
            "K5",
            "heading 5 + landmarks 3 m + spots 5 m + blocked + sightings + rays 1 m",
            heading="rw5",
            landmarks=3.0,
            spots_sigma=5.0,
            blocked=True,
            sightings=True,
            rays_sigma=1.0,
        ),
        r(
            "K6",
            "MIS-SPECIFIED: K2 with each landmark 10 m from its listed place (believed 3 m)",
            heading="rw5",
            landmarks=3.0,
            landmarks_off=10.0,
            spots_sigma=5.0,
        ),
        r("Q1", "1 corner press, heading today", corners=1),
        r("Q2", "2 corner presses, heading today", corners=2),
        r("Q3", "3 corner presses, heading today", corners=3),
        r("Q4", "4 corner presses, heading today", corners=4),
        r("Q4w", "4 corner presses, sigma 3 m, heading today", corners=4, corner_sigma=3.0),
        r("Q2h", "2 corner presses, heading 5", corners=2, heading="rw5"),
        r("Q4h", "4 corner presses, heading 5", corners=4, heading="rw5"),
        r("QH2", "2 corners + legs along the wall, heading today", corners=2, corner_hug=True),
        r("QH4", "4 corners + legs along the wall, heading today", corners=4, corner_hug=True),
        r("QH4h", "4 corners + legs along the wall, heading 5", corners=4, corner_hug=True, heading="rw5"),
        r("QL2", "2 corners + wall legs + landmarks 3 m, heading today", corners=2, corner_hug=True, landmarks=3.0),
        r("QL4", "4 corners + wall legs + landmarks 3 m, heading today", corners=4, corner_hug=True, landmarks=3.0),
        r("E1", "QH4 + 10 % of presses not at a corner", corners=4, corner_hug=True, corner_false=0.1),
        r("E2", "QH4 + outline wrong by one 8 m segment", corners=4, corner_hug=True, outline_err=True),
        r("E3", "QH4 + turn rate off by 10 %", corners=4, corner_hug=True, turn_off=0.1),
        r(
            "E4",
            "QH4 + all three errors (false presses, outline, turn rate)",
            corners=4,
            corner_hug=True,
            corner_false=0.1,
            outline_err=True,
            turn_off=0.1,
        ),
        r("H1", "compass mod 90 + heading 1 deg/min, outline only", heading="rw1", compass=90),
        r("H2", "compass mod 90 + heading 1 + spots 2 m", heading="rw1", compass=90, spots_sigma=2.0),
        r("H3", "compass mod 90 + heading 1 + spots 5 m", heading="rw1", compass=90, spots_sigma=5.0),
        r(
            "H4",
            "compass mod 90 + heading 1 + spots 2 m + spawn prior",
            heading="rw1",
            compass=90,
            spots_sigma=2.0,
            spawn_prior=True,
        ),
        r("H5", "compass mod 90 + heading 1 + rays 1 m", heading="rw1", compass=90, rays_sigma=1.0),
        r(
            "H6",
            "MIS-SPECIFIED: compass 90 + spots 2 m, 30 % moved 16 m",
            heading="rw1",
            compass=90,
            spots_sigma=2.0,
            spots_moved=0.3,
        ),
        r("H7", "compass 360 (absolute) + heading 1 + spots 5 m", heading="rw1", compass=360, spots_sigma=5.0),
    ]


ROWS = {r.name: r for r in _rows()}


# ---------------------------------------------------------------------------------------------- map
@dataclass
class MapGeo:
    map_id: str
    poly: list[list[float]]
    w_m: float
    h_m: float
    walk: np.ndarray  # (H, W) bool, filter cells (padded)
    out_ll: np.ndarray  # (H, W) log-lik per 2 m walked
    fine: np.ndarray  # (Hf, Wf) bool, inside the outline at FINE resolution (unpadded)
    d_out: np.ndarray  # (NPSI, H, W) float32: distance along psi-bin direction to the outer wall (<= RMAX)
    wall_ahead: np.ndarray  # (NPSI, H, W) bool: outer wall within 2 m ahead

    @property
    def shape(self) -> tuple[int, int]:
        return self.walk.shape  # type: ignore[return-value]


def load_map(map_id: str, poly_override: list[list[float]] | None = None) -> MapGeo:
    d = json.loads((ROOT / "data" / "maps" / MAP_FILES[map_id]).read_text(encoding="utf-8"))
    poly = d["bounds_polygon_m"]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    w_m, h_m = max(xs), max(ys)
    if poly_override is not None:  # same frame and size as the real map, another outline (the filter's wrong one)
        poly = poly_override
    W = math.ceil(w_m / RES) + 2 * PAD
    H = math.ceil(h_m / RES) + 2 * PAD
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    cx = (jj - PAD + 0.5) * RES
    cy = (ii - PAD + 0.5) * RES
    walk = points_in_polygon(cx.astype(float), cy.astype(float), poly)
    # outline cost: distance outside (m) via a distance transform on the inside mask at 0.5 m
    sub = 4
    Wf, Hf = W * sub, H * sub
    fj, fi = np.meshgrid(np.arange(Wf), np.arange(Hf))
    fx = (fj / sub - PAD + 0.5 / sub) * RES
    fy = (fi / sub - PAD + 0.5 / sub) * RES
    inside_f = points_in_polygon(fx.astype(float), fy.astype(float), poly)
    dist_out = cv2.distanceTransform((~inside_f).astype(np.uint8), cv2.DIST_L2, 5) * (RES / sub)
    dist_out = cv2.resize(dist_out, (W, H), interpolation=cv2.INTER_AREA)
    out_ll = -np.minimum(OUT_CAP, OUT_COST * np.maximum(0.0, dist_out - OUT_FREE))
    out_ll[walk] = 0.0
    # truth raster (unpadded) at FINE m
    wf = math.ceil(w_m / FINE)
    hf = math.ceil(h_m / FINE)
    gj, gi = np.meshgrid(np.arange(wf), np.arange(hf))
    fine = points_in_polygon(((gj + 0.5) * FINE).astype(float), ((gi + 0.5) * FINE).astype(float), poly)
    d_out = ray_table(walk_lookup=lambda x, y: _inside(fine, x, y), H=H, W=W)
    wall_ahead = d_out <= 2.0
    return MapGeo(map_id, poly, w_m, h_m, walk, out_ll.astype(np.float64), fine, d_out, wall_ahead)


def _inside(fine: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ix = np.floor(x / FINE).astype(np.int64)
    iy = np.floor(y / FINE).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0) & (ix < fine.shape[1]) & (iy < fine.shape[0])
    out = np.zeros(np.shape(x), dtype=bool)
    out[ok] = fine[iy[ok], ix[ok]]
    return out


def ray_table(walk_lookup, H: int, W: int) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Distance (m) from each filter cell centre along each psi-bin direction to the first blocked point."""
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    cx = ((jj - PAD + 0.5) * RES).astype(float)
    cy = ((ii - PAD + 0.5) * RES).astype(float)
    out = np.full((NPSI, H, W), RMAX, dtype=np.float32)
    steps = np.arange(0.5, RMAX + 0.01, 0.5)
    start_ok = walk_lookup(cx, cy)
    for b in range(NPSI):
        th = math.radians(b * PSI_STEP)
        sx, sy = math.sin(th), -math.cos(th)
        hit = np.full((H, W), RMAX, dtype=np.float32)
        alive = start_ok.copy()
        for s in steps:
            ok = walk_lookup(cx + s * sx, cy + s * sy)
            newly = alive & ~ok
            hit[newly] = s
            alive &= ok
            if not alive.any():
                break
        hit[~start_ok] = 0.0
        out[b] = hit
    return out


# ---------------------------------------------------------------------------------------------- truth
@dataclass
class Truth:
    t: np.ndarray  # (T,)
    pos: np.ndarray  # (T, 2) world m
    cam_w: np.ndarray  # (T,) world camera heading, deg (unwrapped)
    moving: np.ndarray  # (T,) bool: keys push forward this step
    step_true: np.ndarray  # (T, 2) true displacement this step (world)
    step_nominal: np.ndarray  # (T,) m the odometry believes (nominal gait speed x dt) - 0 when not pushing
    blocked: np.ndarray  # (T,) bool: pushing, not moving
    repair_start: list[tuple[int, int]]  # (step, generator index into cands)
    cands: np.ndarray  # (N_CAND, 2) true spot positions
    spawned: np.ndarray  # (N_SPAWNED,) indices
    clutter: np.ndarray  # (Hf, Wf) bool: unmapped obstacles
    spawn_spots: np.ndarray  # (6, 2)
    spawn_from_prior: bool
    list_noise: np.ndarray  # (N_CAND, 2) standard normal: listed = true + sigma * noise
    moved_dir: np.ndarray  # (N_CAND, 2) unit vectors for the "layout moved" rows
    moved_draw: np.ndarray  # (N_CAND,) uniform
    e_rand: dict[str, np.ndarray]  # per heading condition: e(t) in deg
    speed_scale: float
    rng_seed: int
    net_yaw: np.ndarray | None = None  # (T,) counted camera yaw since the start (deg)
    k_off: float = 0.0  # the per-trial turn-rate offset inside e_rand["today"]
    presses: list[tuple[int, int]] | None = None  # (step, vertex index) of the corner presses
    hugging: np.ndarray | None = None  # (T,) bool: walking along the outer wall between presses


def _sample_points(
    rng: np.random.Generator, geo: MapGeo, n: int, min_sep: float, wall_clear: float, tries: int = 4000
) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    dist_in = cv2.distanceTransform(geo.fine.astype(np.uint8), cv2.DIST_L2, 5) * FINE
    for _ in range(tries):
        if len(pts) >= n:
            break
        x = rng.uniform(0, geo.w_m)
        y = rng.uniform(0, geo.h_m)
        ix, iy = int(x / FINE), int(y / FINE)
        if iy >= dist_in.shape[0] or ix >= dist_in.shape[1] or dist_in[iy, ix] < wall_clear:
            continue
        if all(math.hypot(x - a, y - b) >= min_sep for a, b in pts):
            pts.append((x, y))
    while len(pts) < n:  # small maps: relax the separation
        x, y = rng.uniform(0, geo.w_m), rng.uniform(0, geo.h_m)
        if _inside(geo.fine, np.array([x]), np.array([y]))[0]:
            pts.append((x, y))
    return np.array(pts, dtype=float)


class Planner:
    """Geodesic paths on a 1 m grid inside the outline (BFS + string pulling)."""

    def __init__(self, geo: MapGeo) -> None:
        self.res = 1.0
        self.W = math.ceil(geo.w_m / self.res)
        self.H = math.ceil(geo.h_m / self.res)
        jj, ii = np.meshgrid(np.arange(self.W), np.arange(self.H))
        free = _inside(geo.fine, (jj + 0.5) * self.res, (ii + 0.5) * self.res)
        # keep 1 m off the outer wall
        dist = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 3) * self.res
        self.free = free & (dist >= 1.5)
        self.geo = geo

    def _cell(self, p: np.ndarray) -> tuple[int, int]:
        ix = int(np.clip(p[0] / self.res, 0, self.W - 1))
        iy = int(np.clip(p[1] / self.res, 0, self.H - 1))
        if not self.free[iy, ix]:
            ys, xs = np.nonzero(self.free)
            k = int(np.argmin((xs - ix) ** 2 + (ys - iy) ** 2))
            ix, iy = int(xs[k]), int(ys[k])
        return iy, ix

    def path(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sa, sb = self._cell(a), self._cell(b)
        dist = np.full(self.free.shape, -1, dtype=np.int32)
        dist[sb] = 0
        q = deque([sb])
        while q:
            cy, cx = q.popleft()
            if (cy, cx) == sa:
                break
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < self.H and 0 <= nx < self.W and self.free[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = dist[cy, cx] + 1
                    q.append((ny, nx))
        if dist[sa] < 0:
            return np.array([a, b])
        cells = [sa]
        cur = sa
        while cur != sb:
            cy, cx = cur
            best = None
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                ny, nx = cy + dy, cx + dx
                ok = 0 <= ny < self.H and 0 <= nx < self.W and 0 <= dist[ny, nx] < dist[cy, cx]
                if ok and (best is None or dist[ny, nx] < dist[best]):
                    best = (ny, nx)
            if best is None:
                break
            cur = best
            cells.append(cur)
        pts = np.array([[(c[1] + 0.5) * self.res, (c[0] + 0.5) * self.res] for c in cells])
        # string pulling
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._los(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        out[0] = np.asarray(a, dtype=float)
        out[-1] = np.asarray(b, dtype=float)
        return np.array(out)

    def _los(self, p: np.ndarray, q: np.ndarray) -> bool:
        n = int(max(2, math.hypot(*(q - p)) / 0.5))
        xs = np.linspace(p[0], q[0], n)
        ys = np.linspace(p[1], q[1], n)
        ix = np.clip((xs / self.res).astype(int), 0, self.W - 1)
        iy = np.clip((ys / self.res).astype(int), 0, self.H - 1)
        return bool(self.free[iy, ix].all())

    def geodesic_len(self, a: np.ndarray, b: np.ndarray) -> float:
        p = self.path(a, b)
        return float(np.sum(np.hypot(*np.diff(p, axis=0).T)))


def _heading_of(v: np.ndarray) -> float:
    return math.degrees(math.atan2(v[0], -v[1]))


def corner_stands(poly: list[list[float]], inset: float = 1.5) -> np.ndarray:
    """Where a player stands IN each outline corner: the vertex moved inside so it is ``inset`` m from both walls."""
    P = np.asarray(poly, dtype=float)
    n = len(P)
    area2 = float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    sgn = 1.0 if area2 > 0 else -1.0  # orientation: inside normal = sgn * (-dy, dx) in +y-down coordinates
    out = np.zeros_like(P)
    for i in range(n):
        a, v, b = P[i - 1], P[i], P[(i + 1) % n]
        e1 = (v - a) / max(1e-9, float(np.hypot(*(v - a))))
        e2 = (b - v) / max(1e-9, float(np.hypot(*(b - v))))
        n1 = sgn * np.array([-e1[1], e1[0]])
        n2 = sgn * np.array([-e2[1], e2[0]])
        denom = 1.0 + float(n1 @ n2)
        out[i] = v + inset * (n1 + n2) / max(denom, 0.2)
    return out


def notch_polygon(poly: list[list[float]], rng: np.random.Generator, depth: float = 8.0) -> list[list[float]]:
    """The outline wrong by one 8 m wall segment: an 8 x 8 m notch pushed INTO the map at a random long edge."""
    P = np.asarray(poly, dtype=float)
    n = len(P)
    area2 = float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    sgn = 1.0 if area2 > 0 else -1.0
    long_edges = [i for i in range(n) if np.hypot(*(P[(i + 1) % n] - P[i])) >= 16.0]
    for _ in range(50):
        i = int(rng.choice(long_edges))
        a, b = P[i], P[(i + 1) % n]
        L = float(np.hypot(*(b - a)))
        e = (b - a) / L
        t0 = float(rng.uniform(4.0, L - 12.0))
        nn = sgn * np.array([-e[1], e[0]])
        p1, p2 = a + e * t0, a + e * (t0 + 8.0)
        q1, q2 = p1 + depth * nn, p2 + depth * nn
        mid = (q1 + q2) / 2
        if points_in_polygon(np.array([mid[0]]), np.array([mid[1]]), poly)[0]:
            new = [list(map(float, x)) for x in P[: i + 1]] + [list(map(float, x)) for x in (p1, q1, q2, p2)]
            return new + [list(map(float, x)) for x in P[i + 1 :]]
    return [list(map(float, x)) for x in P]


def make_truth(geo: MapGeo, planner: Planner, seed: int, duration: float, corners: int = 0) -> Truth:
    rng = np.random.default_rng(seed)
    cands = _sample_points(rng, geo, N_CAND, CAND_SEP, 4.0)
    spawned = rng.choice(N_CAND, N_SPAWNED, replace=False)
    spawn_spots = _sample_points(rng, geo, 6, 20.0, 4.0)
    spawn_from_prior = bool(rng.uniform() < 0.7)
    if spawn_from_prior:
        s = spawn_spots[rng.integers(6)] + rng.normal(0, 3.0, 2)
        if not _inside(geo.fine, np.array([s[0]]), np.array([s[1]]))[0]:
            s = spawn_spots[0].copy()
    else:
        s = _sample_points(rng, geo, 1, 0.0, 3.0)[0]
    speed_scale = float(np.exp(rng.normal(0, 0.04)))
    # --- the route, planned leg by leg from where the player really is: a wander, then generators
    T = int(duration / DT)
    p = s.copy()
    pos_l: list[np.ndarray] = []
    cam_l: list[float] = []
    mov_l: list[bool] = []
    nom_l: list[float] = []
    blk_l: list[bool] = []
    repair_start: list[tuple[int, int]] = []
    cam = float(rng.uniform(0, 360))
    haste_until = -1
    block_left = 0.0

    def walk(path: np.ndarray, max_s: float) -> None:
        nonlocal p, cam, haste_until, block_left
        seg = 1
        t_leg = 0.0
        while seg < len(path) and len(pos_l) < T and t_leg < max_s:
            t = len(pos_l)
            haste = 1.5 if t <= haste_until else 1.0
            if t > haste_until and rng.uniform() < DT / 60.0:
                haste_until = t + 3
            if block_left <= 0 and rng.uniform() < DT / 60.0:
                block_left = float(rng.uniform(0.6, 1.5))
            frac_block = min(1.0, max(0.0, block_left) / DT)
            block_left -= DT
            budget = 4.0 * speed_scale * haste * DT * (1.0 - frac_block)
            start = p.copy()
            while budget > 1e-9 and seg < len(path):
                v = path[seg] - p
                d = float(np.hypot(*v))
                if d <= budget:
                    p = path[seg].copy()
                    budget -= d
                    seg += 1
                else:
                    p = p + v / d * budget
                    budget = 0.0
            step = p - start
            moved = float(np.hypot(*step))
            if moved > 1e-6:
                hdg = _heading_of(step)
                cam = cam + math.remainder(hdg - cam, 360.0)
            if rng.uniform() < DT / 30.0:  # a 360 deg look-around while running: counted yaw, no travel
                cam += 360.0 * (1 if rng.uniform() < 0.5 else -1)
            pos_l.append(p.copy())
            cam_l.append(cam)
            mov_l.append(True)
            # the odometry: what the keys say (nominal speed), i.e. the true distance without the speed
            # scale / haste, plus the pushed time that went nowhere
            nom_l.append(moved / (speed_scale * haste) + 4.0 * DT * frac_block)
            blk_l.append(frac_block > 0.5)
            t_leg += DT

    def stand(seconds: float) -> None:
        look = 0.0
        for _ in range(int(seconds / DT)):
            if len(pos_l) >= T:
                return
            look = float(np.clip(look + rng.normal(0, 25), -170, 170))  # looking around while repairing
            pos_l.append(p.copy())
            cam_l.append(cam + look)
            mov_l.append(False)
            nom_l.append(0.0)
            blk_l.append(False)

    presses: list[tuple[int, int]] = []
    hug_steps: list[int] = []
    if corners > 0:
        # the corner protocol: to the nearest outer wall, then along it, F8 in each corner reached
        S = corner_stands(geo.poly)
        P = np.asarray(geo.poly, dtype=float)
        nv = len(P)
        best = (1e9, 0, None)
        for i in range(nv):
            a, b = S[i], S[(i + 1) % nv]
            ab = b - a
            tt_ = float(np.clip(np.dot(p - a, ab) / max(1e-9, float(ab @ ab)), 0.0, 1.0))
            q = a + tt_ * ab
            dq = float(np.hypot(*(q - p)))
            if dq < best[0]:
                best = (dq, i, q)
        _, i_edge, q = best
        walk(planner.path(p, q), 1e9)  # type: ignore[arg-type]
        direction = 1 if rng.uniform() < 0.5 else -1
        k = (i_edge + 1) % nv if direction == 1 else i_edge
        while len(presses) < corners and len(pos_l) < T:
            t_a = len(pos_l)
            walk(np.array([p, S[k]]), 1e9)
            hug_steps.extend(range(t_a, len(pos_l)))
            if len(pos_l) < T:
                presses.append((len(pos_l), int(k)))
                stand(1.0)
            k = (k + direction) % nv
    if corners == 0:
        tgt = p + rng.normal(0, 1, 2) * 15
        tgt = np.clip(tgt, 2, [geo.w_m - 2, geo.h_m - 2])
        walk(planner.path(p, tgt), float(rng.uniform(5, 35)))
    todo = list(int(k) for k in spawned)
    while todo and len(pos_l) < T:
        d = sorted(todo, key=lambda k: planner.geodesic_len(p, cands[k]))
        k = d[int(rng.integers(min(len(d), 2 if len(todo) == N_SPAWNED else 3)))]
        todo.remove(k)
        ang = rng.uniform(0, 2 * math.pi)
        goal = cands[k] + STANDOFF * np.array([math.cos(ang), math.sin(ang)])
        walk(planner.path(p, goal), 1e9)
        if len(pos_l) < T:
            repair_start.append((len(pos_l), k))
            stand(float(rng.uniform(30, 70)))
    stand(duration + 10)
    pos_a = np.array(pos_l[:T])
    cam_a = np.array(cam_l[:T], dtype=float)
    st_a = np.zeros((T, 2))
    st_a[0] = pos_a[0] - s
    st_a[1:] = np.diff(pos_a, axis=0)
    # --- heading error processes (deg), one per condition, same random stream per seed
    tt = np.arange(T) * DT
    z = rng.normal(0, 1, T)
    e_rand = {
        "rw1": np.cumsum(z) * 1.0 * math.sqrt(DT / 60.0),
        "rw5": np.cumsum(z) * 5.0 * math.sqrt(DT / 60.0),
        "rw15": np.cumsum(z) * 15.0 * math.sqrt(DT / 60.0),
    }
    jumps = (rng.uniform(size=T) < DT / 40.0) * rng.normal(0, 15.0, T)
    k_off = rng.normal(0, 0.05)
    net_yaw = cam_a - cam_a[0]
    e_rand["today"] = np.cumsum(z) * 5.0 * math.sqrt(DT / 60.0) + np.cumsum(jumps) + k_off * net_yaw
    # --- clutter: boxes not in the map, kept off the route and the generators
    clutter = np.zeros_like(geo.fine)
    area = float(geo.fine.sum()) * FINE * FINE
    n_box = int(area / 120.0)
    keep_off = np.vstack([pos_a[:: max(1, T // 400)], cands])
    hf, wf = clutter.shape
    for _ in range(n_box):
        bw, bh = rng.uniform(2, 8), rng.uniform(1, 4)
        if rng.uniform() < 0.5:
            bw, bh = bh, bw
        x0, y0 = rng.uniform(0, geo.w_m - bw), rng.uniform(0, geo.h_m - bh)
        cxb, cyb = x0 + bw / 2, y0 + bh / 2
        dx = np.maximum(np.abs(keep_off[:, 0] - cxb) - bw / 2, 0)
        dy = np.maximum(np.abs(keep_off[:, 1] - cyb) - bh / 2, 0)
        if np.min(np.hypot(dx, dy)) < 1.5:
            continue
        clutter[int(y0 / FINE) : min(hf, int((y0 + bh) / FINE)), int(x0 / FINE) : min(wf, int((x0 + bw) / FINE))] = True
    md = rng.normal(0, 1, (N_CAND, 2))
    md /= np.linalg.norm(md, axis=1, keepdims=True)
    return Truth(
        t=tt,
        pos=pos_a,
        cam_w=cam_a,
        moving=np.array(mov_l[:T]),
        step_true=st_a,
        step_nominal=np.array(nom_l[:T]),
        blocked=np.array(blk_l[:T]),
        repair_start=repair_start,
        cands=cands,
        spawned=spawned,
        clutter=clutter & geo.fine,
        spawn_spots=spawn_spots,
        spawn_from_prior=spawn_from_prior,
        list_noise=rng.normal(0, 1, (N_CAND, 2)),
        moved_dir=md,
        moved_draw=rng.uniform(size=N_CAND),
        e_rand=e_rand,
        speed_scale=speed_scale,
        rng_seed=seed,
        net_yaw=net_yaw,
        k_off=float(k_off),
        presses=presses,
        hugging=np.isin(np.arange(T), np.array(hug_steps, dtype=int)),
    )


def truth_ray(geo: MapGeo, clutter: np.ndarray, p: np.ndarray, hdg: float) -> float:
    th = math.radians(hdg)
    sx, sy = math.sin(th), -math.cos(th)
    s = np.arange(0.25, RMAX + 0.01, 0.25)
    xs, ys = p[0] + s * sx, p[1] + s * sy
    ok = _inside(geo.fine & ~clutter, xs, ys)
    bad = np.flatnonzero(~ok)
    return float(s[bad[0]]) if bad.size else RMAX


# ---------------------------------------------------------------------------------------------- filter
def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def _psi_kernel_fft(sigma_deg: float, jump_p: float, jump_sigma: float) -> np.ndarray:
    d = _wrap(np.arange(NPSI) * PSI_STEP)
    d = np.asarray(d, dtype=float)

    def g(s: float) -> np.ndarray:
        s = max(s, 0.35 * PSI_STEP)
        k = np.exp(-0.5 * (d / s) ** 2)
        return k / k.sum()

    k = (1 - jump_p) * g(sigma_deg) + jump_p * g(math.hypot(sigma_deg, jump_sigma))
    return np.fft.rfft(k)


def _psi_blur(B: np.ndarray, sigma_deg: float) -> np.ndarray:
    """Circular Gaussian blur along psi (axis 0) with a truncated kernel (cheaper than an FFT on a strided axis)."""
    s = max(sigma_deg, 0.35 * PSI_STEP) / PSI_STEP
    hw = int(math.ceil(3 * s))
    ks = np.arange(-hw, hw + 1)
    w = np.exp(-0.5 * (ks / s) ** 2)
    w = (w / w.sum()).astype(B.dtype)
    out = w[hw] * B
    for k, wk in zip(ks, w, strict=True):
        if k != 0:
            out += wk * np.roll(B, int(k), axis=0)
    return out


@dataclass
class RunResult:
    row: str
    map_id: str
    seed: int
    t_unique: float | None
    err_at_unique: float | None
    ever_wrong_unique: bool
    wrong_unique_s: float
    unique_s: float
    correct_by_90: bool
    bits: dict[str, float]
    truth_mass_90: float
    err_end: float
    unique_end: bool
    n_repairs_90: int
    n_sightings: int
    n_raysets: int
    n_blocks: int
    ms_per_step: float
    status_at: dict[str, str] | None = None  # "c" correct unique / "w" wrong unique / "-" at 60, 90, 120 s
    t_last_press: float | None = None
    t_correct: float | None = None  # first time unique AND correct


def _dist_inside(geo: MapGeo) -> np.ndarray:
    """(H, W) distance (m) from each filter cell centre to the outline, 0 outside."""
    H, W = geo.shape
    sub = 4
    fj, fi = np.meshgrid(np.arange(W * sub), np.arange(H * sub))
    fx = (fj / sub - PAD + 0.5 / sub) * RES
    fy = (fi / sub - PAD + 0.5 / sub) * RES
    inside_f = points_in_polygon(fx.astype(float), fy.astype(float), geo.poly)
    d = cv2.distanceTransform(inside_f.astype(np.uint8), cv2.DIST_L2, 5) * (RES / sub)
    return cv2.resize(d, (W, H), interpolation=cv2.INTER_AREA)


_FILTER_GEO: dict[tuple[str, int], MapGeo] = {}


def run(geo: MapGeo, truth: Truth, row: Row, duration: float) -> RunResult:
    H, W = geo.shape
    T = int(duration / DT)
    geo_t = geo  # the truth's world (rays, sightings, landmarks are drawn from it)
    if row.outline_err:  # the filter believes an outline that is wrong by one 8 m wall segment
        key = (geo.map_id, truth.rng_seed)
        if key not in _FILTER_GEO:
            _FILTER_GEO.clear()
            npoly = notch_polygon(geo.poly, np.random.default_rng(truth.rng_seed + 4242))
            _FILTER_GEO[key] = load_map(geo.map_id, poly_override=npoly)
        geo = _FILTER_GEO[key]
    walk = geo.walk
    nwalk = int(walk.sum())
    phis = np.arange(NPSI) * PSI_STEP
    cphi = np.cos(np.radians(phis))
    sphi = np.sin(np.radians(phis))
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    cx = (jj - PAD + 0.5) * RES
    cy = (ii - PAD + 0.5) * RES
    # prior
    if row.spawn_prior:
        prior = np.zeros((H, W))
        for sp in truth.spawn_spots:
            prior += np.exp(-0.5 * ((cx - sp[0]) ** 2 + (cy - sp[1]) ** 2) / 4.0**2)
        prior = prior * walk
        prior = 0.7 * prior / prior.sum() + 0.3 * walk / nwalk
    else:
        prior = walk / nwalk
    B = np.repeat(prior[None, :, :] / NPSI, NPSI, axis=0).astype(np.float32)
    psi0 = float(np.random.default_rng(truth.rng_seed + 17).uniform(0, 360))
    if row.compass:
        # the true start offset is known modulo `compass` degrees, to 4 deg (sigma)
        d = np.asarray(_wrap(np.arange(NPSI) * PSI_STEP - (psi0 + truth.e_rand[row.heading][0])), dtype=float)
        d = (d + row.compass / 2) % row.compass - row.compass / 2
        wpsi = np.exp(-0.5 * (d / 4.0) ** 2)
        B *= (wpsi / wpsi.sum() * NPSI).astype(np.float32)[:, None, None]
    uni = np.repeat((walk / nwalk)[None] / NPSI, NPSI, axis=0).astype(np.float32)
    out_w = geo.out_ll.astype(np.float32)
    resid = np.zeros((NPSI, 2))
    pos_var = 0.0
    psi_var = 0.0
    # heading condition: true e(t), filter's process model
    e = truth.e_rand[row.heading]
    if row.turn_off and truth.net_yaw is not None:  # the turn rate off by turn_off (sign drawn per trial)
        sgn = 1.0 if np.random.default_rng(truth.rng_seed + 31).uniform() < 0.5 else -1.0
        base = e - (truth.k_off * truth.net_yaw if row.heading == "today" else 0.0)
        e = base + sgn * row.turn_off * truth.net_yaw
    if row.heading == "today":
        rw_rate, jump_rate = 15.0, 1 / 40.0  # filter: 15 deg/min random walk + jump mixture N(0, 15)
    else:
        rw_rate, jump_rate = {"rw1": 1.0, "rw5": 5.0, "rw15": 15.0}[row.heading], 0.0
    perfect = row.perfect_speed
    psi_true = psi0 + e
    # speed noise the filter assumes (per metre): 4 % scale + haste / pushes
    speed_rel = 0.02 if perfect else 0.08
    # spot list
    listed = None
    actual = truth.cands  # where the generators really stand (the route goes there)
    if row.spots_sigma is not None:
        listed = truth.cands + row.spots_sigma * truth.list_noise
        if row.spots_moved > 0:  # the list describes another layout for these generators: 16 m = one tile
            moved = truth.moved_draw < row.spots_moved
            listed = listed + 16.0 * truth.moved_dir * moved[:, None]
        if row.spots_published:
            prng = np.random.default_rng(truth.rng_seed + 333)
            true_k = prng.choice(N_CAND, 4, replace=False)
            false_pts = _sample_points(prng, geo, 4, 0.0, 2.0)
            listed = np.vstack([truth.cands[true_k] + row.spots_sigma * prng.normal(0, 1, (4, 2)), false_pts])
    disc_r = UNIQUE_R / RES
    kr = int(math.ceil(disc_r))
    kk = np.mgrid[-kr : kr + 1, -kr : kr + 1]
    disc = ((kk[0] ** 2 + kk[1] ** 2) <= disc_r**2).astype(np.float32)
    H0 = math.log2(nwalk)
    t_unique = None
    err_at_unique = None
    ever_wrong = False
    wrong_s = 0.0
    uniq_s = 0.0
    correct90 = False
    bits: dict[str, float] = {}
    truth_mass_90 = float("nan")
    n_sight = n_rays = n_blocks = 0
    repair_steps = {s: k for s, k in truth.repair_start}
    srng = np.random.default_rng(truth.rng_seed + 1000)
    last_seen: dict[int, float] = {}
    full_d = None
    if row.rays_full_map:
        clut = truth.clutter
        full_d = ray_table(lambda x, y: _inside(geo_t.fine & ~clut, x, y), H=H, W=W)
    cand_r: list[np.ndarray] = []
    cand_b: list[np.ndarray] = []
    if listed is not None:
        for j in range(len(listed)):
            dxj = (listed[j, 0] - cx).ravel()
            dyj = (listed[j, 1] - cy).ravel()
            cand_r.append(np.hypot(dxj, dyj).astype(np.float32))
            cand_b.append(np.degrees(np.arctan2(dxj, -dyj)).astype(np.float32))  # world bearing to the spot
    # unique landmarks (main building, shack): own random streams, so every other row's draws stay as they were
    lm_true = lm_list = None
    lm_r: list[np.ndarray] = []
    lm_b: list[np.ndarray] = []
    lm_last: dict[int, int] = {}
    lm_rng = np.random.default_rng(truth.rng_seed + 777)
    if row.landmarks is not None:
        lrng = np.random.default_rng(truth.rng_seed + 555)
        lm_true = _sample_points(lrng, geo_t, 2, 25.0, 4.0)
        lm_list = lm_true + row.landmarks * lrng.normal(0, 1, (2, 2))
        if row.landmarks_off > 0:
            ang = lrng.uniform(0, 2 * math.pi, 2)
            lm_list = lm_list + row.landmarks_off * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        for j in range(2):
            dxj = (lm_list[j, 0] - cx).ravel()
            dyj = (lm_list[j, 1] - cy).ravel()
            lm_r.append(np.hypot(dxj, dyj).astype(np.float32))
            lm_b.append(np.degrees(np.arctan2(dxj, -dyj)).astype(np.float32))
    # corner presses: the filter's corner list (from ITS outline), the presses (some of them false), wall legs
    press_at: dict[int, bool] = {}
    corner_lik = None
    d_in = None
    t_last_press = None
    if row.corners and truth.presses:
        S = corner_stands(geo.poly)
        sc2 = row.corner_sigma**2
        dens = np.zeros((H, W))
        for sp in S:
            dens += np.exp(-0.5 * ((cx - sp[0]) ** 2 + (cy - sp[1]) ** 2) / sc2) / (2 * math.pi * sc2)
        dens /= len(S)
        area = nwalk * RES * RES
        corner_lik = (0.9 * dens + 0.1 / area).astype(np.float32)  # the filter allows 10 % false presses
        frng = np.random.default_rng(truth.rng_seed + 999)
        S_true = corner_stands(geo_t.poly)
        last = truth.presses[-1][0]
        for step, _k in truth.presses:
            if frng.uniform() < row.corner_false:
                # a press NOT at an outline corner: somewhere on the way, >= 5 m from every real corner
                far = [
                    t_
                    for t_ in range(0, last + 1)
                    if np.min(np.hypot(*(S_true - truth.pos[t_]).T)) >= 5.0 and t_ not in press_at
                ]
                if far:
                    press_at[int(frng.choice(far))] = True
                    continue
            press_at[int(step)] = True
        t_last_press = float(max(press_at) * DT) if press_at else None
        if row.corner_hug:
            d_in = _dist_inside(geo)
            hug_lik = (0.8 * np.exp(-0.5 * (np.maximum(d_in - 1.5, 0.0) / 1.5) ** 2) + 0.2).astype(np.float32)
    status_at: dict[str, str] = {}
    t_correct = None
    t0 = time.perf_counter()
    err = float("nan")
    uniq = False
    for t in range(T):
        p_true = truth.pos[t]
        cam_odo = truth.cam_w[t] - psi_true[t]
        # ---------------- motion
        moving = bool(truth.moving[t])
        if moving:
            blocked_now = bool(truth.blocked[t])
            if perfect:
                # odometry = the true displacement, in the odometry frame
                stp = truth.step_true[t]
                L = float(np.hypot(*stp))
                hd = _heading_of(stp) - psi_true[t] if L > 0 else cam_odo
            else:
                L = float(truth.step_nominal[t])
                if row.blocked and blocked_now:
                    L = 0.0
                hd = cam_odo
            if L > 0:
                h = math.radians(hd)
                ox, oy = L * math.sin(h), -L * math.cos(h)
                # rotate by psi bins: world = odo heading + psi
                wx = ox * cphi - oy * sphi
                wy = ox * sphi + oy * cphi
                resid[:, 0] += wx / RES
                resid[:, 1] += wy / RES
                sh = np.trunc(resid).astype(int)
                resid -= sh
                newB = np.zeros_like(B)
                for b in range(NPSI):
                    dx, dy = int(sh[b, 0]), int(sh[b, 1])
                    if dx == 0 and dy == 0:
                        newB[b] = B[b]
                        continue
                    ys0, ys1 = max(0, dy), min(H, H + dy)
                    xs0, xs1 = max(0, dx), min(W, W + dx)
                    newB[b, ys0:ys1, xs0:xs1] = B[b, ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
                B = newB
                pos_var += (speed_rel * L) ** 2 + (0.0 if perfect else 0.05 * L)
                B *= np.exp(out_w * np.float32(L / 2.0))[None]
            if row.blocked and blocked_now:
                n_blocks += 1
                # pushing against something: the outer wall ahead (q) or something not in the map (1 - q)
                cb = int(round((cam_odo % 360.0) / PSI_STEP)) % NPSI
                idx = (np.arange(NPSI) + cb) % NPSI
                wa = geo.wall_ahead[idx]
                q = 0.3
                B *= np.where(wa, np.float32(1.0), np.float32(1.0 - q))
        psi_var += rw_rate**2 * DT / 60.0
        # ---------------- diffusion
        if pos_var > (0.6 * RES) ** 2:
            s = math.sqrt(pos_var) / RES
            for b in range(NPSI):
                B[b] = cv2.GaussianBlur(B[b], (0, 0), s, borderType=cv2.BORDER_CONSTANT)
            pos_var = 0.0
        if jump_rate > 0 and t % 8 == 7:
            # heavy tail: a heading jump N(0, 15 deg) at jump_rate, mixed in every 8 s
            jp = 1 - math.exp(-jump_rate * 8 * DT)
            K = _psi_kernel_fft(math.sqrt(psi_var), jp, 15.0)
            B = np.fft.irfft(np.fft.rfft(B, axis=0) * K[:, None, None], n=NPSI, axis=0).astype(np.float32)
            np.maximum(B, 0.0, out=B)
            psi_var = 0.0
        elif psi_var > 2.0**2:
            B = _psi_blur(B, math.sqrt(psi_var))
            psi_var = 0.0
        # ---------------- evidence: repair at a listed spot
        if t in repair_steps and listed is not None:
            k = repair_steps[t]
            se2 = row.spots_sigma**2 + STANDOFF**2  # type: ignore[operator]
            dens = np.zeros((H, W))
            for j in range(len(listed)):
                dens += np.exp(-0.5 * ((cx - listed[j, 0]) ** 2 + (cy - listed[j, 1]) ** 2) / se2) / (2 * math.pi * se2)
            dens /= len(listed)
            area = nwalk * RES * RES
            lik = row.list_trust * dens + (1 - row.list_trust) / area
            B *= lik[None].astype(np.float32)
            _ = k
        # ---------------- evidence: rays (every 3 s while moving)
        if row.rays_sigma is not None and moving and t % 3 == 0:
            n_rays += 1
            sig = row.rays_sigma
            lik = np.zeros((NPSI, H, W), dtype=np.float32)
            table = full_d if full_d is not None else geo.d_out
            for off in np.linspace(-45, 45, 10):
                r_t = truth_ray(geo_t, truth.clutter, p_true, truth.cam_w[t] + off)
                r_m = r_t + srng.normal(0, sig)
                cb = int(round(((cam_odo + off) % 360.0) / PSI_STEP)) % NPSI
                D = table[(np.arange(NPSI) + cb) % NPSI]
                if r_t >= RMAX - 1e-6:
                    # nothing within range: a wall inside range on this hypothesis contradicts it
                    p = np.where(RMAX - 2 * sig - 0.5 <= D, 1.0, row.rays_see_through)
                elif full_d is not None:
                    p = (
                        0.85 * np.exp(-0.5 * ((r_m - D) / sig) ** 2) / (sig * 2.5066)
                        + 0.1 / RMAX
                        + 0.05 * (r_m < D) / np.maximum(D, 1.0)
                    )
                else:
                    # outline only: shorter than the wall = clutter (fine), at the wall = hit,
                    # beyond the wall = contradiction
                    hit = np.exp(-0.5 * ((r_m - D) / sig) ** 2) / (sig * 2.5066)
                    short = (r_m < D) / np.maximum(D, 1.0)
                    # a depth reading BEYOND this hypothesis' wall: the network saw past the wall (fence, gap,
                    # scenery outside) with probability rays_see_through
                    p = (1 - row.rays_see_through) * (0.3 * hit + 0.7 * short) + row.rays_see_through / RMAX
                lik += np.log(np.maximum(p, 1e-12))
            B *= np.exp(
                np.float32(0.5) * (lik - lik.max())
            )  # half weight: overlapping views of one place are not independent
        # ---------------- evidence: sightings of generators (spot list needed)
        if row.sightings and listed is not None:
            for gi in truth.spawned:
                gpos = actual[gi]
                v = gpos - p_true
                rng_m = float(np.hypot(*v))
                if rng_m > 30.0 or rng_m < 2.0:
                    continue
                rel = float(_wrap(_heading_of(v) - truth.cam_w[t]))
                if abs(rel) > 45.0:
                    continue
                blocked_view = truth_ray(geo_t, truth.clutter, p_true, _heading_of(v)) < rng_m - 1.0
                if blocked_view and srng.uniform() < 0.5:  # a mast / lamp often shows over a low obstacle
                    continue
                if t - last_seen.get(int(gi), -99) < 5 or srng.uniform() > 0.3:
                    continue
                last_seen[int(gi)] = t
                n_sight += 1
                b_m = rel + srng.normal(0, 10.0)
                r_m = rng_m * math.exp(srng.normal(0, 0.2))
                acc = np.zeros((NPSI, H * W), dtype=np.float32)
                sig_b = math.hypot(10.0, math.degrees(math.atan2(row.spots_sigma, max(r_m, 1.0))))  # type: ignore[arg-type]
                head = (cam_odo + phis + b_m)[:, None]
                for j in range(len(listed)):
                    lr = np.exp(-0.5 * ((np.log(np.maximum(cand_r[j], 0.5)) - math.log(r_m)) / 0.25) ** 2)
                    sel = np.flatnonzero(lr > 1e-3)  # only cells at a plausible range from this spot
                    if sel.size == 0:
                        continue
                    d = (cand_b[j][sel][None, :] - head + 180.0) % 360.0 - 180.0
                    acc[:, sel] += np.exp(-0.5 * (d / sig_b) ** 2) * lr[sel][None, :]
                acc = acc.reshape(NPSI, H, W)
                # densities in (bearing deg, ln range): a true sighting of candidate j, or a false one
                # (uniform over the 90 deg view and ln 2 .. ln 30 m); 80 % / 20 %
                peak = 1.0 / (2 * math.pi * sig_b * 0.25)
                lik = 0.8 * peak * acc / len(listed) + 0.2 / (90.0 * math.log(15.0))
                B *= lik.astype(np.float32)
        # ---------------- evidence: an F8 press "I stand in a corner of the outline", wall legs
        if corner_lik is not None and t in press_at:
            B *= corner_lik[None]
        if d_in is not None and truth.hugging is not None and truth.hugging[t] and t % 2 == 0:
            B *= hug_lik[None]
        # ---------------- evidence: a UNIQUE landmark seen (identity known: no association ambiguity)
        if lm_true is not None:
            for li in range(len(lm_true)):
                v = lm_true[li] - p_true
                rng_m = float(np.hypot(*v))
                if rng_m > 40.0 or rng_m < 3.0:
                    continue
                rel = float(_wrap(_heading_of(v) - truth.cam_w[t]))
                if abs(rel) > 45.0:
                    continue
                if truth_ray(geo_t, truth.clutter, p_true, _heading_of(v)) < rng_m - 3.0 and lm_rng.uniform() < 0.3:
                    continue  # a building is tall: a low obstacle hides it only sometimes
                if t - lm_last.get(li, -99) < 5 or lm_rng.uniform() > 0.3:
                    continue
                lm_last[li] = t
                n_sight += 1
                b_m = rel + lm_rng.normal(0, 10.0)
                r_m = rng_m * math.exp(lm_rng.normal(0, 0.2))
                sig_b = math.hypot(10.0, math.degrees(math.atan2(row.landmarks, max(r_m, 1.0))))  # type: ignore[arg-type]
                head = (cam_odo + phis + b_m)[:, None]
                lr = np.exp(-0.5 * ((np.log(np.maximum(lm_r[li], 0.5)) - math.log(r_m)) / 0.25) ** 2)
                d = (lm_b[li][None, :] - head + 180.0) % 360.0 - 180.0
                acc = (np.exp(-0.5 * (d / sig_b) ** 2) * lr[None, :]).reshape(NPSI, H, W)
                peak = 1.0 / (2 * math.pi * sig_b * 0.25)
                lik = 0.9 * peak * acc + 0.1 / (90.0 * math.log(40.0 / 3.0))
                B *= lik.astype(np.float32)
        # ---------------- normalise, floor
        s = float(B.sum(dtype=np.float64))
        if not np.isfinite(s) or s <= 0:
            B = uni.copy()
        else:
            B *= np.float32((1 - EPS_FLOOR) / s)
            B += np.float32(EPS_FLOOR) * uni
        # ---------------- read out
        xy = B.sum(axis=0).astype(np.float32)
        dm = cv2.filter2D(xy, -1, disc, borderType=cv2.BORDER_CONSTANT)
        k = int(np.argmax(dm))
        my, mx = divmod(k, W)
        mass = float(dm[my, mx])
        ex = (mx - PAD + 0.5) * RES
        ey = (my - PAD + 0.5) * RES
        err = float(math.hypot(ex - p_true[0], ey - p_true[1]))
        uniq = mass >= UNIQUE_MASS
        if uniq:
            uniq_s += DT
            if t_unique is None:
                t_unique = t * DT
                err_at_unique = err
            if err > WRONG_M:
                ever_wrong = True
                wrong_s += DT
            else:
                if t_correct is None:
                    t_correct = t * DT
                if t * DT <= 90.0:
                    correct90 = True
        if t * DT in (59.0, 89.0, 119.0):
            status_at[str(int(t * DT + DT))] = ("w" if err > WRONG_M else "c") if uniq else "-"
        for tag in (30, 60, 90, 180, 240):
            if t * DT == tag - DT:
                pz = xy[xy > 0].astype(np.float64)
                pz = pz / pz.sum()
                bits[str(tag)] = float(H0 + np.sum(pz * np.log2(pz)))
                if tag == 90:
                    tx = int(p_true[0] / RES) + PAD
                    ty = int(p_true[1] / RES) + PAD
                    truth_mass_90 = float(dm[ty, tx]) if 0 <= ty < H and 0 <= tx < W else 0.0
    ms = (time.perf_counter() - t0) * 1000.0 / T
    n_rep90 = sum(1 for s, _ in truth.repair_start if s * DT <= 90.0)
    return RunResult(
        row=row.name,
        map_id=geo.map_id,
        seed=truth.rng_seed,
        t_unique=t_unique,
        err_at_unique=err_at_unique,
        ever_wrong_unique=ever_wrong,
        wrong_unique_s=wrong_s,
        unique_s=uniq_s,
        correct_by_90=correct90,
        bits=bits,
        truth_mass_90=truth_mass_90,
        err_end=err,
        unique_end=uniq,
        n_repairs_90=n_rep90,
        n_sightings=n_sight,
        n_raysets=n_rays,
        n_blocks=n_blocks,
        ms_per_step=ms,
        status_at=status_at,
        t_last_press=t_last_press,
        t_correct=t_correct,
    )


# ---------------------------------------------------------------------------------------------- symmetry
def symmetry(geo: MapGeo) -> dict[str, float]:
    """Best overlap (IoU) of the outline with itself rotated by 90 / 180 / 270 deg (any shift)."""
    m = geo.fine[::4, ::4].astype(np.float32)  # 1 m
    out: dict[str, float] = {}
    for k in (1, 2, 3):
        r = np.rot90(m, k)
        Hh, Ww = m.shape[0] + r.shape[0], m.shape[1] + r.shape[1]
        fa = np.fft.rfft2(m, (Hh, Ww))
        fb = np.fft.rfft2(r[::-1, ::-1], (Hh, Ww))
        inter = np.fft.irfft2(fa * fb, (Hh, Ww)).max()
        out[str(90 * k)] = float(inter / (m.sum() + r.sum() - inter))
    return out


# ------------------------------------------------------------------------------- learning spots from play
def learn_spots_study(
    geo: MapGeo,
    n_places: int,
    p_wrong: float,
    mode: str,
    trials: int,
    reps: int,
    seed0: int,
    repairs_per_trial: int = 4,
    stop_sigma: float = 3.0,
) -> dict[str, list[float]]:
    """Spots learned from PLACED trials: generators drawn 7 of ``n_places`` per trial, ``repairs_per_trial`` of them
    repaired, the trial placed wrongly with probability ``p_wrong`` (``mode`` "random": an arbitrary rotation +
    shift; "twin": the outline's own 180 deg twin about the map centre - a systematic error). A spot = stops of >= 2
    trials within 5 m. Score: expected log2 likelihood ratio AT THE TRUTH of one repair against the learned list
    (honest mixture with p_unknown = 1 - spots / places, clipped 0.1..0.9) - negative when the list misleads - and
    the same score at the truth's 180 deg twin (equal scores = the list cannot break that symmetry)."""
    H, W = geo.shape
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    cx = ((jj - PAD + 0.5) * RES)[geo.walk]
    cy = ((ii - PAD + 0.5) * RES)[geo.walk]
    area = cx.size * RES * RES
    ctr = np.array([geo.w_m / 2, geo.h_m / 2])
    se2 = stop_sigma**2 + STANDOFF**2
    out: dict[str, list[float]] = {
        "bits": [0.0] * trials,
        "bits_twin": [0.0] * trials,
        "spots": [0.0] * trials,
        "false": [0.0] * trials,
    }
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        places = _sample_points(rng, geo, n_places, 12.0, 4.0)
        stops: list[tuple[int, np.ndarray]] = []
        for t in range(trials):
            rep = rng.choice(rng.choice(n_places, N_SPAWNED, replace=False), repairs_per_trial, replace=False)
            pts = places[rep] + rng.normal(0, stop_sigma, (repairs_per_trial, 2))
            if rng.uniform() < p_wrong:
                if mode == "twin":
                    pts = 2 * ctr - pts
                else:
                    a = math.radians(rng.uniform(30, 330))
                    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                    pts = (pts - ctr) @ R.T + ctr + rng.normal(0, 15, 2)
            stops += [(t, p) for p in pts]
            # cluster: greedy, 5 m, >= 2 distinct trials
            P = np.array([p for _, p in stops])
            T_ = np.array([k for k, _ in stops])
            used = np.zeros(len(P), dtype=bool)
            spots = []
            for i in range(len(P)):
                if used[i]:
                    continue
                near = (~used) & (np.hypot(*(P - P[i]).T) <= 5.0)
                if len(set(T_[near])) >= 2:
                    spots.append(P[near].mean(axis=0))
                    used |= near
            L = np.array(spots).reshape(-1, 2)
            u = float(np.clip(1 - len(L) / n_places, 0.1, 0.9)) if len(L) else 1.0

            def score(g: np.ndarray, L: np.ndarray = L, u: float = u) -> float:
                if len(L) == 0:
                    return 0.0
                dens = np.mean(
                    np.exp(-0.5 * ((g[0] - L[:, 0]) ** 2 + (g[1] - L[:, 1]) ** 2) / se2) / (2 * math.pi * se2)
                )
                cell = np.mean(
                    np.exp(-0.5 * ((cx[:, None] - L[None, :, 0]) ** 2 + (cy[:, None] - L[None, :, 1]) ** 2) / se2),
                    axis=1,
                ) / (2 * math.pi * se2)
                norm = (1 - u) * float(cell.sum()) * RES * RES / area + u  # mass inside the outline / area
                return math.log2(((1 - u) * dens * area + u) / norm)

            out["bits"][t] += float(np.mean([score(g) for g in places])) / reps
            out["bits_twin"][t] += float(np.mean([score(2 * ctr - g) for g in places])) / reps
            out["spots"][t] += len(L) / reps
            d_true = [np.min(np.hypot(*(places - q).T)) for q in L]
            out["false"][t] += (sum(1 for d in d_true if d > 5.0) / max(1, len(L))) / reps
    return out


def revisit_opportunities(truth: Truth, horizon: float) -> int:
    """Times the truth comes back within 2.5 m of where it was >= 30 s and >= 30 m of route earlier."""
    T = int(horizon / DT)
    pos = truth.pos[:T]
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pos, axis=0).T))])
    n = 0
    last = -99
    for t in range(T):
        if not truth.moving[t] or t - last < 10:
            continue
        early = np.arange(0, max(0, t - 30))
        if early.size == 0:
            continue
        ok = (cum[t] - cum[early] >= 30.0) & (np.hypot(*(pos[early] - pos[t]).T) <= 2.5)
        if ok.any():
            n += 1
            last = t
    return n


# ---------------------------------------------------------------------------------------------- summary
def summarize(results: list[RunResult]) -> dict:  # type: ignore[type-arg]
    n = len(results)
    tu = np.array([r.t_unique if r.t_unique is not None else np.inf for r in results])
    first_wrong = sum(1 for r in results if r.t_unique is not None and (r.err_at_unique or 0) > WRONG_M)
    n_unique = int(np.isfinite(tu).sum())
    med = float(np.median(tu)) if n else float("nan")
    p90 = {k: float(np.median([r.bits.get(k, np.nan) for r in results])) for k in ("30", "60", "90", "180")}
    return {
        "n": n,
        "unique_runs": n_unique,
        "median_t_unique": med,
        "p25_t_unique": float(np.percentile(tu, 25)) if n else float("nan"),
        "first_unique_wrong": first_wrong,
        "ever_wrong_unique": sum(r.ever_wrong_unique for r in results),
        "correct_by_90": sum(r.correct_by_90 for r in results),
        "unique_by_90": int(np.sum(tu <= 90.0)),
        "bits_median": p90,
        "truth_mass_90_median": float(np.nanmedian([r.truth_mass_90 for r in results])),
        "wrong_share_of_unique_time": float(
            sum(r.wrong_unique_s for r in results) / max(1.0, sum(r.unique_s for r in results))
        ),
        "ms_per_step": float(np.mean([r.ms_per_step for r in results])),
        "correct_at": {k: sum(1 for r in results if (r.status_at or {}).get(k) == "c") for k in ("60", "90", "120")},
        "reached_correct_by": {
            k: sum(1 for r in results if r.t_correct is not None and r.t_correct < float(k))
            for k in ("60", "90", "120")
        },
        "wrong_at": {k: sum(1 for r in results if (r.status_at or {}).get(k) == "w") for k in ("60", "90", "120")},
        "median_t_last_press": float(
            np.median([r.t_last_press for r in results if r.t_last_press is not None])
            if any(r.t_last_press is not None for r in results)
            else float("nan")
        ),
    }


def _fmt_t(v: float) -> str:
    return "never" if not np.isfinite(v) else f"{v:.0f} s"


def print_table(summary: dict, rows: list[str]) -> None:  # type: ignore[type-arg]
    for map_id, per_row in summary.items():
        print(f"\n== {map_id}")
        print(
            f"{'row':5} {'median t_unique':>15} {'unique<=90s':>11} {'correct<=90s':>12} {'1st unique wrong':>16}"
            f" {'ever wrong':>10} {'bits 30/60/90/180':>22}  label"
        )
        for rn in rows:
            if rn not in per_row:
                continue
            s = per_row[rn]
            b = s["bits_median"]
            print(
                f"{rn:5} {_fmt_t(s['median_t_unique']):>15} {s['unique_by_90']:>5}/{s['n']:<5}"
                f" {s['correct_by_90']:>6}/{s['n']:<5}"
                f" {s['first_unique_wrong']:>6}/{s['unique_runs']:<9} {s['ever_wrong_unique']:>10}"
                f" {b['30']:5.1f}/{b['60']:4.1f}/{b['90']:4.1f}/{b['180']:4.1f}  {ROWS[rn].label}"
            )


def _below_normal() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", default="thompson_house,azarovs_resting_place,badham_preschool")
    ap.add_argument("--rows", default="all")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=20000)
    ap.add_argument("--duration", type=float, default=240.0)
    ap.add_argument("--out", type=Path, default=None, help="JSON with every run and the summary (written as it goes)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--symmetry", action="store_true")
    ap.add_argument("--revisits", action="store_true", help="count revisit opportunities in the truth routes")
    ap.add_argument("--learn-spots", action="store_true", help="spots learned from placed trials (section 2.5)")
    a = ap.parse_args(argv)
    if a.list:
        for r in ROWS.values():
            print(f"{r.name:4} {r.label}")
        return 0
    _below_normal()
    maps = [m.strip() for m in a.maps.split(",") if m.strip()]
    if a.learn_spots:
        for m in maps:
            geo = load_map(m)
            for n_places in (14, 24):
                for mode in ("random", "twin"):
                    for pw in (0.0, 0.3, 0.5, 0.7):
                        res = learn_spots_study(geo, n_places, pw, mode, 20, a.seeds, a.seed0)
                        pick = (0, 1, 2, 4, 9, 19)
                        cells = " ".join(
                            f"T{t + 1}:{res['bits'][t]:+.2f}/{res['bits_twin'][t]:+.2f}"
                            f"({res['spots'][t]:.0f},{res['false'][t]:.0%})"
                            for t in pick
                        )
                        print(f"{m} N={n_places} {mode:6} p={pw:.1f}  {cells}", flush=True)
        return 0
    if a.symmetry:
        for m in maps:
            geo = load_map(m)
            print(
                m, {k: round(v, 3) for k, v in symmetry(geo).items()}, f"walkable {geo.walk.sum() * RES * RES:.0f} m2"
            )
        return 0
    rows = list(ROWS) if a.rows == "all" else [r.strip() for r in a.rows.split(",")]
    allres: list[dict] = []  # type: ignore[type-arg]
    summary: dict = {}  # type: ignore[type-arg]
    for m in maps:
        geo = load_map(m)
        planner = Planner(geo)
        per_row: dict[str, list[RunResult]] = {r: [] for r in rows}
        rev90 = rev240 = 0
        t_start = time.time()
        for i in range(a.seeds):
            seed = a.seed0 + i
            truths: dict[int, Truth] = {}
            truth = make_truth(geo, planner, seed, a.duration)
            truths[0] = truth
            if a.revisits:
                rev90 += revisit_opportunities(truth, 90.0)
                rev240 += revisit_opportunities(truth, a.duration)
            for rn in rows:
                kc = ROWS[rn].corners
                if kc not in truths:
                    truths[kc] = make_truth(geo, planner, seed, a.duration, corners=kc)
                res = run(geo, truths[kc], ROWS[rn], a.duration)
                per_row[rn].append(res)
                allres.append(asdict(res))
            if (i + 1) % 10 == 0 or i + 1 == a.seeds:
                summary[m] = {rn: summarize(v) for rn, v in per_row.items() if v}
                if a.revisits:
                    summary[m]["_revisits"] = {"per_run_90s": rev90 / (i + 1), "per_run_full": rev240 / (i + 1)}
                el = time.time() - t_start
                print(f"[{m}] {i + 1}/{a.seeds} seeds, {el:.0f} s", flush=True)
                if a.out:
                    a.out.parent.mkdir(parents=True, exist_ok=True)
                    a.out.write_text(
                        json.dumps(
                            {"args": {k: str(v) for k, v in vars(a).items()}, "summary": summary, "runs": allres},
                            indent=1,
                        )
                    )
        print_table({m: summary[m]}, rows)
        if a.revisits:
            print(
                f"revisit opportunities per run: {rev90 / a.seeds:.2f} within 90 s,"
                f" {rev240 / a.seeds:.2f} within {a.duration:.0f} s"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
