"""Learning a map's landmarks (generator / exit-gate spots) from many trials' routes.

Each trial's route lives in its own trial frame (unknown start position and heading offset). We:
  1. align every trial to the map with the start-pose grid (global_match.align_route): the outline and
     solid structures, and from the 2nd iteration on also the candidates learned so far (stops must
     land on them) - or take the player's explicit alignment label when there is one;
  2. move each confidently aligned trial's interaction stops into the map frame;
  3. cluster the stops across trials (weighted by alignment confidence) into candidates with a visit
     count, a trial count and a sigma.
Alignment improves as candidates appear, candidates improve as more trials align: more play ->
more and tighter landmarks -> faster lock on the next trial (tools/bench_learning.py measures it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..world.map_model import ExitGateCandidate, MapData, SpawnCandidate
from .global_match import BASE_TOL_M, DRIFT_FRAC, align_route, outside_distance
from .measurements import EXIT_GATE_STANDOFF_M, GENERATOR_STANDOFF_M
from .occupancy import Occupancy
from .path_matcher import LandmarkSet

F64 = NDArray[np.float64]

ALIGN_MAX_LEN_M = 260.0  # beyond this the anchored route has drifted too far to constrain the start
ALIGN_MIN_CONF = 0.75  # best-mode mass needed to use a trial's stops (0.45 let wrong alignments form spots)
CLUSTER_RADIUS_M = 5.0
COREG_TOL_M = 3.0  # stops of two trials at the same spawn spot agree within this after registration
COREG_MIN_INLIERS = 3  # two points always fit a rigid transform; three shared spots are evidence
MIN_SIGMA_M = 1.5
KINDS = ("generator", "exit_gate")


@dataclass
class TrackInput:
    """One trial: relative route + its stops (relative position, path length at the stop, kind)."""

    key: str  # stable id, e.g. "<session>#<trial>"
    xy: F64  # (N, 2) relative route samples
    length: F64  # (N,) cumulative path length
    stops: list[tuple[tuple[float, float], float, str, float]]  # (rel xy, path len, kind, confidence)
    alignment: tuple[float, float, float] | None = None  # manual (x0, y0, psi_deg): map = (x0,y0) + R(psi) rel


@dataclass
class Alignment:
    x0: float
    y0: float
    psi: float
    conf: float
    source: str  # "outline" | "outline+landmarks" | "manual"

    def apply(self, rel: tuple[float, float]) -> tuple[float, float]:
        r = math.radians(self.psi)
        c, s = math.cos(r), math.sin(r)
        return self.x0 + c * rel[0] - s * rel[1], self.y0 + s * rel[0] + c * rel[1]


@dataclass
class Candidate:
    kind: str
    x: float
    y: float
    sigma: float
    visits: int
    trials: int
    weight: float
    members: list[str] = field(default_factory=list)


@dataclass
class LayoutResult:
    candidates: list[Candidate]
    alignments: dict[str, Alignment]


def _landmarks(cands: list[Candidate], kind: str) -> LandmarkSet | None:
    sel = [c for c in cands if c.kind == kind]
    if not sel:
        return None
    standoff = GENERATOR_STANDOFF_M if kind == "generator" else EXIT_GATE_STANDOFF_M
    return LandmarkSet(
        np.array([[c.x, c.y] for c in sel]), np.array([max(c.sigma, MIN_SIGMA_M) for c in sel]), standoff
    )


def align_track(
    occ: Occupancy, outside: NDArray[np.float32], tr: TrackInput, cands: list[Candidate] | None
) -> Alignment | None:
    if tr.alignment is not None:
        x0, y0, psi = tr.alignment
        return Alignment(x0, y0, psi, 1.0, "manual")
    if len(tr.xy) < 2:
        return None
    # anchor at the first sample
    rel0 = (float(tr.xy[0, 0]), float(tr.xy[0, 1]))
    stops = []
    if cands:
        for rel, plen, kind, _conf in tr.stops:
            lm = _landmarks(cands, kind)
            if lm is not None and plen <= ALIGN_MAX_LEN_M:
                stops.append(((rel[0], rel[1]), plen, lm))
    # the grid is anchored at the trial-frame origin = the route's first sample (integrate() starts at 0, 0)
    g = align_route(occ, tr.xy, tr.length, stops=stops, max_len_m=ALIGN_MAX_LEN_M, outside=outside)
    modes = g.modes(rel0, n=2, radius_m=6.0)
    if not modes:
        return None
    best = modes[0]
    x0, y0, psi, _ = g.best()
    return Alignment(x0, y0, psi, best.mass, "outline+landmarks" if stops else "outline")


def cluster_stops(
    points: list[tuple[str, float, float, float, str]], radius_m: float = CLUSTER_RADIUS_M
) -> list[Candidate]:
    """points: (kind, x, y, weight, trial key). Greedy weighted clustering per kind."""
    out: list[Candidate] = []
    for kind in KINDS:
        pts = [p for p in points if p[0] == kind]
        if not pts:
            continue
        xy = np.array([[p[1], p[2]] for p in pts])
        w = np.array([p[3] for p in pts])
        keys = [p[4] for p in pts]
        alive = np.ones(len(pts), dtype=bool)
        while alive.any():
            # seed at the point with the most weighted neighbours
            d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
            nb = ((d2 <= radius_m**2) & alive[None, :] & alive[:, None]) * w[None, :]
            score = np.where(alive, nb.sum(1), -1.0)
            i = int(np.argmax(score))
            members = alive & (d2[i] <= radius_m**2)
            for _ in range(3):
                c = np.average(xy[members], axis=0, weights=w[members])
                members = alive & (((xy - c) ** 2).sum(1) <= radius_m**2)
            ww = w[members]
            c = np.average(xy[members], axis=0, weights=ww)
            spread = (
                math.sqrt(float(np.average(((xy[members] - c) ** 2).sum(1), weights=ww)) / 2.0)
                if members.sum() > 1
                else 3.0
            )
            trials = {keys[j] for j in np.flatnonzero(members)}
            out.append(
                Candidate(
                    kind,
                    float(c[0]),
                    float(c[1]),
                    max(spread, MIN_SIGMA_M),
                    int(members.sum()),
                    len(trials),
                    float(ww.sum()),
                    sorted(trials),
                )
            )
            alive &= ~members
    return out


# --------------------------------------------------------------------------- trial-to-trial registration
Rigid = tuple[float, float, float]  # (theta_deg, tx, ty): p' = R(theta) p + t, R = [[c, -s], [s, c]]


def _apply(T: Rigid, p: F64) -> F64:
    r = math.radians(T[0])
    c, s = math.cos(r), math.sin(r)
    return np.stack([c * p[..., 0] - s * p[..., 1] + T[1], s * p[..., 0] + c * p[..., 1] + T[2]], axis=-1)


def _compose(outer: Rigid, inner: Rigid) -> Rigid:
    """outer o inner."""
    t = _apply(outer, np.array([inner[1], inner[2]]))
    return ((outer[0] + inner[0]) % 360.0, float(t[0]), float(t[1]))


def _stop_points(tr: TrackInput, kind: str = "generator", merge_m: float = 2.5) -> F64:
    """Distinct stop positions of one kind (repeat repairs of one spot merged)."""
    pts: list[tuple[float, float]] = []
    for rel, _plen, k, conf in tr.stops:
        if k != kind or conf < 0.5:
            continue
        if all(math.hypot(rel[0] - q[0], rel[1] - q[1]) > merge_m for q in pts):
            pts.append(rel)
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def register_pair(a: F64, b: F64, *, tol_m: float = COREG_TOL_M) -> tuple[Rigid, int, float] | None:
    """RANSAC-style rigid registration of stop constellation ``b`` onto ``a`` (exhaustive over pairs:
    constellations are a handful of points). Returns (transform b->a, inliers, rms) of the best."""
    if len(a) < 2 or len(b) < 2:
        return None
    best: tuple[Rigid, int, float] | None = None
    for i in range(len(a)):
        for j in range(len(a)):
            if i == j:
                continue
            va = a[j] - a[i]
            la = float(np.hypot(*va))
            for k in range(len(b)):
                for m in range(len(b)):
                    if k == m:
                        continue
                    vb = b[m] - b[k]
                    if abs(float(np.hypot(*vb)) - la) > tol_m:
                        continue
                    th = math.degrees(math.atan2(va[1], va[0]) - math.atan2(vb[1], vb[0]))
                    r = math.radians(th)
                    t = a[i] - np.array(
                        [math.cos(r) * b[k, 0] - math.sin(r) * b[k, 1], math.sin(r) * b[k, 0] + math.cos(r) * b[k, 1]]
                    )
                    T: Rigid = (th % 360.0, float(t[0]), float(t[1]))
                    bb = _apply(T, b)
                    d = np.min(np.hypot(bb[:, None, 0] - a[None, :, 0], bb[:, None, 1] - a[None, :, 1]), axis=1)
                    inl = d < tol_m
                    n_in = int(inl.sum())
                    rms = float(np.sqrt(np.mean(d[inl] ** 2))) if n_in else 1e9
                    if best is None or n_in > best[1] or (n_in == best[1] and rms < best[2]):
                        best = (T, n_in, rms)
    return best


def co_register(tracks: list[TrackInput], *, min_inliers: int = COREG_MIN_INLIERS) -> list[dict[str, Rigid]]:
    """Groups of trials registered into a common frame (one dict trial key -> transform into the
    group's root frame per group; singletons are omitted)."""
    pts = {t.key: _stop_points(t) for t in tracks}
    keys = [t.key for t in tracks if len(pts[t.key]) >= min_inliers]
    edges: dict[str, dict[str, Rigid]] = {k: {} for k in keys}
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            got = register_pair(pts[ka], pts[kb])
            if got is None or got[1] < min_inliers or got[2] > 0.6 * COREG_TOL_M:
                continue
            T = got[0]  # kb -> ka
            r = math.radians(-T[0])  # inverse: ka -> kb
            c, s = math.cos(r), math.sin(r)
            inv: Rigid = ((-T[0]) % 360.0, -(c * T[1] - s * T[2]), -(s * T[1] + c * T[2]))
            edges[ka][kb] = T
            edges[kb][ka] = inv
    groups: list[dict[str, Rigid]] = []
    seen: set[str] = set()
    for root in sorted(keys, key=lambda k: -len(edges[k])):
        if root in seen or not edges[root]:
            continue
        frame: dict[str, Rigid] = {root: (0.0, 0.0, 0.0)}
        queue = [root]
        seen.add(root)
        while queue:
            u = queue.pop(0)
            for v, T_uv in edges[u].items():  # T_uv maps v's frame into u's frame
                if v in seen:
                    continue
                frame[v] = _compose(frame[u], T_uv)
                seen.add(v)
                queue.append(v)
        groups.append(frame)
    return groups


def align_group(
    occ: Occupancy,
    outside: NDArray[np.float32],
    tracks: dict[str, TrackInput],
    frame: dict[str, Rigid],
    *,
    step_m: float = 2.0,
) -> dict[str, Alignment]:
    """Align a registered group to the map in one go: every member's route (in the group frame)
    must stay walkable. Tolerance per point grows with the distance along the route from the
    member's nearest stop (registration is anchored at the stops)."""
    from .global_match import StartPoseGrid

    g = StartPoseGrid(occ, outside=outside)
    tol0 = BASE_TOL_M + 0.5 * g.pos_step
    for key, T in frame.items():
        tr = tracks[key]
        stop_len = np.array([plen for _rel, plen, k, conf in tr.stops if k == "generator" and conf >= 0.5])
        q = _apply(T, tr.xy)
        nxt = 0.0
        for i in range(len(tr.xy)):
            L = float(tr.length[i])
            if nxt > L:
                continue
            nxt = L + step_m
            from_stop = float(np.min(np.abs(stop_len - L))) if stop_len.size else L
            g.add_point((float(q[i, 0]), float(q[i, 1])), 0.0, tol_m=min(tol0 + DRIFT_FRAC * from_stop, 8.0))
    modes = g.modes((0.0, 0.0), n=2, radius_m=6.0)
    if not modes:
        return {}
    x0, y0, psi, _ = g.best()
    to_map: Rigid = (psi, x0, y0)
    out: dict[str, Alignment] = {}
    for key, T in frame.items():
        th, tx, ty = _compose(to_map, T)
        out[key] = Alignment(tx, ty, th, modes[0].mass, f"outline, {len(frame)} trials co-registered")
    return out


def learn_layout(
    m: MapData, tracks: list[TrackInput], *, iterations: int = 3, coregister: bool = False
) -> LayoutResult:
    """``coregister`` (off by default): on the Test Arena, chance 3-stop matches between trials chained
    into a confidently WRONG group alignment (conf 0.89, every member misaligned) - it needs
    loop-consistency checks before it may run unattended."""
    occ = Occupancy.from_map(m)
    if occ is None:
        return LayoutResult([], {})
    outside = outside_distance(occ)
    by_key = {t.key: t for t in tracks}
    group_al: dict[str, Alignment] = {}
    if coregister:
        for frame in co_register([t for t in tracks if t.alignment is None]):
            group_al.update(align_group(occ, outside, by_key, frame))
    cands: list[Candidate] = []
    aligns: dict[str, Alignment] = {}
    for it in range(iterations):
        aligns = {}
        pts: list[tuple[str, float, float, float, str]] = []
        for tr in tracks:
            al = align_track(occ, outside, tr, cands if it > 0 else None)
            ga = group_al.get(tr.key)
            if ga is not None and (al is None or ga.conf >= al.conf):
                al = ga
            if al is None:
                continue
            aligns[tr.key] = al
            if al.conf < ALIGN_MIN_CONF:
                continue
            for rel, _plen, kind, conf in tr.stops:
                if kind in KINDS:
                    x, y = al.apply(rel)
                    pts.append((kind, x, y, al.conf * conf, tr.key))
        new = cluster_stops(pts)
        # a spot seen in one trial only is kept (it may be real) but weighs little as a landmark
        if new == cands:
            break
        cands = new
    return LayoutResult(cands, aligns)


def candidates_to_json(cands: list[Candidate]) -> list[dict[str, object]]:
    return [
        {
            "kind": c.kind,
            "x": round(c.x, 2),
            "y": round(c.y, 2),
            "sigma": round(c.sigma, 2),
            "visits": c.visits,
            "trials": c.trials,
            "weight": round(c.weight, 3),
        }
        for c in cands
    ]


def merge_learned(
    m: MapData, learned: list[dict[str, object]], *, min_trials: int = 2, min_separation_m: float = 4.0
) -> MapData:
    """MapData with learned candidates added (authored ones win; learned spots near them are dropped).

    Only spots seen in at least ``min_trials`` different trials are used by default: a single visit
    may be a misaligned trial, and a wrong candidate costs more than a missing one."""
    gens = list(m.generators)
    gates = list(m.exit_gates)
    for i, c in enumerate(learned):
        if int(c.get("trials", 0)) < min_trials:
            continue
        x, y = float(c["x"]), float(c["y"])  # type: ignore[arg-type]
        sigma = max(float(c.get("sigma", 3.0)), MIN_SIGMA_M)  # type: ignore[arg-type]
        existing = gens if c.get("kind") == "generator" else gates
        if any(math.hypot(e.pos_m[0] - x, e.pos_m[1] - y) < min_separation_m for e in existing):
            continue
        note = f"learned from {c.get('trials')} trials ({c.get('visits')} visits)"
        if c.get("kind") == "generator":
            gens.append(SpawnCandidate(id=f"learned_g{i}", pos_m=(x, y), sigma_m=sigma, note=note))
        elif c.get("kind") == "exit_gate":
            gates.append(ExitGateCandidate(id=f"learned_e{i}", pos_m=(x, y), sigma_m=sigma, note=note))
    return m.model_copy(update={"generators": gens, "exit_gates": gates})
