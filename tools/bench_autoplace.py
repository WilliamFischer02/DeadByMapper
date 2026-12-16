"""Benchmark: automatic placement of a finished route (localization/route_autoplace.py, M16 lane placer).

    uv run python tools/bench_autoplace.py sim --seed0 5000 --seeds 30 --out <scratch>/tune.jsonl      # tuning seeds
    uv run python tools/bench_autoplace.py sim --seed0 7000 --seeds 60 --out <scratch>/fresh.jsonl     # scored once
    uv run python tools/bench_autoplace.py report <scratch>/fresh.jsonl [--calib <scratch>/tune.jsonl]
    uv run python tools/bench_autoplace.py real --knowledge <copy of the knowledge folder>
    uv run python tools/bench_autoplace.py cost --seeds 10

``sim`` - simulated trials on real outlines (all realism switches + the measured camera: the heading is lost across a
carry and a hook), a down -> carry -> hook in 70 % of trials, an escape through a gate in half of them, and in the
``+gap`` rows one more synthetic carry (the route frozen for 8 s, then turned by a random angle - a third piece). 14
synthetic generator places (Poisson disc, >= 12 m apart, NOT game data), 7 spawn. Lists the app is told:
  none      no list
  pool      the 14 places, sigma 2 m
  miss25    25 % of the 14 dropped (true places MISSING - where autofit was confidently wrong)
  wrong     the 14 places, 30 % of them moved 8-16 m (a tile off) and believed at sigma 2 m
  shuffled  CONTROL: 14 uniform random points (a list that knows nothing)
  wrongmap  CONTROL: the route placed on another map's outline (no list)
Methods: ``today`` (layout_learning.batch_trial: one rigid start pose, the list as landmarks), ``autofit`` (m14/autofit
propose_start's best start pose, rigid; only with --autofit and the branch available), ``mine`` (route_autoplace).
Ablation: every evidence term off, one at a time (list miss25). Anchors: k = 1..3 of the player's points (true position
at a generator stop or a random moment, +-1.5 m) with lists none / miss25.

Right: per piece (the parts between carries), the median distance of the placed samples from the truth <= 8 m and the
turn between placed and true piece <= 20 deg (pieces shorter than 15 m: distance only). "first" = the first piece,
"all" = every piece; "top3" = one of the first three proposals is right on all pieces.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

cv2.setNumThreads(2)

from deadbymapper.localization import route_autoplace as ap  # noqa: E402
from deadbymapper.localization.layout_learning import Candidate, batch_trial  # noqa: E402
from deadbymapper.localization.occupancy import Occupancy  # noqa: E402
from deadbymapper.localization.route_edit import Anchor, Gap, RouteEdit, RouteInput, gaps_from  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario  # noqa: E402
from deadbymapper.world.map_model import ExitGateCandidate, MapData, SpawnCandidate  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DPC = 0.05
REAL_TERMS = ap.DEFAULT_TERMS  # the real-trial rows (--baseline: round 1)
KEPT_SIGMA_DEG = 14.0  # route_edit.KEPT_HEADING_SIGMA_DEG (lane carry)
KEPT_OUTLIER = 0.1  # the kept worlds: a carry loses the heading this often
SPEED_ERR = 0.04  # the route's size: uniform +-4 % per trial (haste 3-10 %, hindered, walk/crouch misread)
YAW_ERR = 0.05  # mis-calibrated turn rate, uniform +-5 % per trial (the owner's learned sigma is about 7 %)
RIGHT_M = 8.0
RIGHT_DEG = 20.0
ANGLE_MIN_M = 15.0
MAPS = (
    "coldwind_farm.thompson_house",
    "crotus_prenn_asylum.disturbed_ward",
    "autohaven_wreckers.blood_lodge",
    "macmillan_estate.coal_tower",
    "red_forest.mothers_dwelling",
    "ormond.ormond_lake_mine",
)
WRONG_MAP = {  # a different outline of similar size
    "coldwind_farm.thompson_house": "coldwind_farm.torment_creek",
    "crotus_prenn_asylum.disturbed_ward": "macmillan_estate.shelter_woods",
    "autohaven_wreckers.blood_lodge": "backwater_swamp.pale_rose",
    "macmillan_estate.coal_tower": "withered_isle.fallen_refuge",
    "red_forest.mothers_dwelling": "forsaken_boneyard.eyrie_of_crows",
    "ormond.ormond_lake_mine": "decimated_borgo.shattered_square",
}
ABLATE = ("outline", "gates", "escape", "learned", "published", "links", "gens_apart", "two_gates", "gap_heading")
# module constants switched for a row: "rigid" = whole pieces (no segments), "scale1" = no size bank
CONST_ROWS: dict[str, dict[str, Any]] = {"rigid": {"SEG_M": 0.0}, "bank3": {"SCALE_BANK": (0.94, 1.0, 1.06)},
                                         "seg120": {"SEG_M": 120.0}, "seg50": {"SEG_M": 50.0},
                                         "trust1": {"LIST_TRUST": 1.0}}  # fmt: skip


# ============================================================================ worlds and trials
def poisson(occ: Occupancy, n: int, rng: np.random.Generator, gap: float = 12.0) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    tries = 0
    while len(out) < n:
        x, y = occ.sample_uniform(1, rng)
        p = (float(x[0]), float(y[0]))
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= gap for q in out):
            out.append(p)
        tries += 1
        if tries > 4000:
            gap, tries = gap * 0.85, 0
    return out


def outline_gates(m: MapData, occ: Occupancy, rng: np.random.Generator) -> list[tuple[float, float]]:
    poly = np.array(m.bounds_polygon_m or [], float)
    seg = np.roll(poly, -1, axis=0) - poly
    ln = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    out = []
    for u in (rng.uniform(0, 1) + np.arange(2) / 2) % 1.0:
        d = u * cum[-1]
        i = int(np.searchsorted(cum, d, side="right") - 1)
        p = poly[i] + (d - cum[i]) / max(ln[i], 1e-9) * seg[i]
        nrm = np.array([seg[i][1], -seg[i][0]]) / max(ln[i], 1e-9)
        for sgn in (1.0, -1.0):
            q = p + sgn * 1.5 * nrm
            if occ.is_walkable_pt(float(q[0]), float(q[1])):
                out.append((float(q[0]), float(q[1])))
                break
    return out


@dataclass
class Trial:
    seed: int
    map_id: str
    base: MapData  # outline only (what the app knows)
    occ: Occupancy
    places: list[tuple[float, float]]
    td: Any  # TrialData
    inp: RouteInput
    exit_t: float | None
    escaped: bool
    tx: np.ndarray  # truth per input sample
    ty: np.ndarray
    extra_gap: bool


def route_input(td: Any, dpc: float | None = None) -> RouteInput:
    """A stored / simulated trial -> RouteInput: lane solver's ``route_solve.route_input_from`` when merged (THE one
    builder), else the same fields made here (bench only)."""
    escaped = any(st == "escaped" for _t, st in td.statuses)
    try:
        from deadbymapper.localization.route_solve import route_input_from  # type: ignore[import-not-found]
    except ImportError:
        route_input_from = None
    if route_input_from is not None:
        inp = route_input_from(td, dpc)
        return replace(inp, exit_t=td.exit_t, escaped=escaped) if inp.exit_t is None and not inp.escaped else inp
    r = td.route(td.aligned_dpc if dpc is None else dpc)
    end = float(r.t_s[-1]) if len(r.t_s) else 0.0
    stops = tuple(
        (float(s.get("t0_s", 0.0)), float(s.get("t1_s", s.get("t0_s", 0.0))), str(s.get("what", "")))
        for s in td.stops
        if s.get("what") in ("generator", "exit_gate")
    )
    return RouteInput(
        np.asarray(r.t_s, float), np.asarray(r.x, float), np.asarray(r.y, float), np.asarray(r.length, float),
        tuple(gaps_from(td.statuses, end)), stops, counter=tuple((float(t), int(n)) for t, n in td.counter),
        marks=tuple((float(t), "exit_gate") for t, k in td.cues if k == "mark_exit_gate"),
        exit_t=td.exit_t, escaped=escaped,
    )  # fmt: skip


def kept_turn(rng: np.random.Generator) -> float:
    """The heading error a carry + hook leaves in the "kept" worlds: N(0, 14 deg), an outlier (anywhere) in 10 %."""
    if rng.random() < KEPT_OUTLIER:
        return float(rng.uniform(-180.0, 180.0))
    return float(rng.normal(0.0, KEPT_SIGMA_DEG))


def make_trial(seed: int, reg: MapRegistry, *, extra_gap: bool, world: str = "free") -> Trial:
    """``world``: "free" - the carried camera is the killer's and the unhook a new view (heading lost, the round-1
    simulator); "kept" - the counted heading survives carry + hook (N(0, 14 deg), 10 % outliers; lane carry);
    "kept10" - kept, with the believed turn rate 10 % off. Every gap claims the kept heading (Gap.heading_sigma)."""
    wrng = np.random.default_rng(seed + 777)  # world draws apart: map, places and plan are the same in every world
    map_id = MAPS[seed % len(MAPS)]
    m = reg.get(map_id)
    base = m.model_copy(
        update={"structures": [], "generators": [], "exit_gates": [], "hatches": [], "floors": [], "expected": None}
    )
    occ = Occupancy.from_map(base, res_m=0.5)
    assert occ is not None
    rng = np.random.default_rng(seed)
    places = poisson(occ, 14, rng)
    gates = outline_gates(base, occ, rng)
    truth = base.model_copy(
        update={
            "generators": [SpawnCandidate(id=f"g{i}", pos_m=p) for i, p in enumerate(places)],
            "exit_gates": [ExitGateCandidate(id=f"e{i}", pos_m=p) for i, p in enumerate(gates)],
        }
    )
    carry = float(rng.uniform(80, 200)) if rng.random() < 0.7 else None
    escape = bool(rng.random() < 0.5)
    plan = TrialPlan(
        duration_s=float(rng.uniform(260, 420)), carry_at_s=carry, end_at_gate=escape,
        escape_m=10.0 if escape else None, power_cue=escape, counter=True,
    )  # fmt: skip
    if world == "free":
        rz = replace(Realism.from_names([]), measured_camera=True, carry_turn=True)
    else:
        rz = replace(Realism.from_names([]), measured_camera=False, carry_turn=True, carry_turn_deg=kept_turn(wrng))
    speed = 4.0 * float(1.0 + rng.uniform(-SPEED_ERR, SPEED_ERR))  # true speed; every solver assumes 4.0 m/s
    res = run_trial_scenario(
        truth, seed=seed, plan=plan, deg_per_count_true=DPC, emit_preamble=False, realism=rz, run_speed=speed
    )
    dpc = DPC * float(1.0 + rng.uniform(-YAW_ERR, YAW_ERR))  # the turn rate the app believes: off by up to YAW_ERR
    if world == "kept10":
        dpc = DPC * (1.1 if wrng.random() < 0.5 else 0.9)
    td = track_from_sim(res, dpc, f"sim#{seed}", k_sigma=0.05).data
    inp = route_input(td, dpc)
    exit_t, escaped = inp.exit_t, inp.escaped
    tt = np.array([p[0] for p in res.truth])
    t_rel = tt - tt[0]
    tx = np.interp(inp.t, t_rel, np.array([p[1] for p in res.truth]))
    ty = np.interp(inp.t, t_rel, np.array([p[2] for p in res.truth]))
    if extra_gap:
        inp = add_gap(inp, np.random.default_rng(seed + 991), turn=None if world == "free" else kept_turn(wrng))
    return Trial(seed, map_id, base, occ, places, td, inp, exit_t, escaped, tx, ty, extra_gap)


def add_gap(inp: RouteInput, rng: np.random.Generator, dur: float = 8.0, turn: float | None = None) -> RouteInput:
    """One more carry: the route frozen for ``dur`` s at a moment the player walks (inside no gap), the rest turned by a
    random angle about the freeze point. The truth walks on (<= 4 m/s), so the limit is 4 m/s x dur."""
    t, x, y = inp.t, inp.x.copy(), inp.y.copy()
    busy = np.zeros(len(t), bool)
    for g in inp.gaps:
        busy |= (t >= g.t0 - 20) & (t <= g.t1 + 20)
    ok = np.flatnonzero(~busy & (t > 30) & (t < t[-1] - 40))
    if not len(ok):
        return inp
    for _ in range(50):
        i0 = int(rng.choice(ok))
        i1 = int(np.searchsorted(t, t[i0] + dur))
        if i1 < len(t) - 1 and not busy[i0:i1].any() and inp.length[i1] - inp.length[i0] > 0.6 * 4.0 * dur:
            break
    else:
        return inp
    a = math.radians(float(rng.uniform(30, 330)) if turn is None else turn)
    c, s = math.cos(a), math.sin(a)
    dx, dy = x[i1:] - x[i1], y[i1:] - y[i1]
    x[i1:], y[i1:] = x[i0] + c * dx - s * dy, y[i0] + s * dx + c * dy
    x[i0:i1], y[i0:i1] = x[i0], y[i0]
    g = Gap(float(t[i0]), float(t[i1]), "carry", 4.0 * dur, 0.8 * 4.0 * dur, KEPT_SIGMA_DEG)
    gaps = tuple(sorted((*inp.gaps, g), key=lambda gp: gp.t0))
    return replace(inp, x=x, y=y, gaps=gaps)


def app_list(tr: Trial, kind: str, rng: np.random.Generator) -> list[Candidate]:
    if kind in {"none", "wrongmap"}:
        return []
    pts = list(tr.places)
    sig = 2.0
    if kind == "miss25":
        keep = rng.permutation(len(pts))[: int(round(0.75 * len(pts)))]
        pts = [pts[i] for i in sorted(keep)]
    elif kind == "wrong":
        moved = set(rng.permutation(len(pts))[: int(round(0.3 * len(pts)))].tolist())
        out = []
        for i, (x, y) in enumerate(pts):
            a, r = (rng.uniform(0, 2 * math.pi), rng.uniform(8, 16)) if i in moved else (0.0, 0.0)
            out.append((x + r * math.cos(a), y + r * math.sin(a)))
        pts = out
    elif kind == "shuffled":
        xs, ys = tr.occ.sample_uniform(len(pts), rng)
        pts = list(zip(xs.tolist(), ys.tolist(), strict=True))
    out = []
    for x, y in pts:
        nx, ny = rng.normal(0, sig, 2) if kind != "shuffled" else (0.0, 0.0)
        out.append(Candidate("generator", float(x + nx), float(y + ny), sig, 3, 3, 1.0))
    return out


def anchors_for(tr: Trial, k: int, rng: np.random.Generator) -> RouteEdit | None:
    if k <= 0:
        return None
    inp = tr.inp
    moments = [s[0] + 0.5 for s in inp.stops]
    rng.shuffle(moments)
    while len(moments) < k:
        moments.append(float(rng.uniform(inp.t[0] + 5, inp.t[-1] - 5)))
    moments = sorted(moments[:k])
    out = []
    for t in moments:
        i = int(np.clip(np.searchsorted(inp.t, t), 0, len(inp.t) - 1))
        if any(g.t0 <= inp.t[i] <= g.t1 for g in inp.gaps):
            continue
        nx, ny = rng.normal(0, 1.5, 2)
        kind = next((s[2] for s in inp.stops if abs(s[0] + 0.5 - t) < 1e-6), "point")
        out.append(Anchor(float(inp.t[i]), kind, float(tr.tx[i] + nx), float(tr.ty[i] + ny), 2.0))
    return RouteEdit(anchors=tuple(out))


# ============================================================================ scoring
def _rot_deg(p: np.ndarray, q: np.ndarray) -> float:
    a, b = p - p.mean(0), q - q.mean(0)
    c = float((a * b).sum())
    s = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
    return math.degrees(math.atan2(s, c))


def piece_right(inp: RouteInput, x: np.ndarray, y: np.ndarray, tx: np.ndarray, ty: np.ndarray) -> list[bool]:
    out = []
    for i0, i1 in inp.pieces:
        d = float(np.median(np.hypot(x[i0:i1] - tx[i0:i1], y[i0:i1] - ty[i0:i1])))
        ok = d <= RIGHT_M
        if ok and inp.length[i1 - 1] - inp.length[i0] >= ANGLE_MIN_M:
            p = np.stack([x[i0:i1], y[i0:i1]], 1)
            q = np.stack([tx[i0:i1], ty[i0:i1]], 1)
            ok = abs(_rot_deg(p, q)) <= RIGHT_DEG
        out.append(ok)
    return out


def rigid_xy(tr: Trial, dpc: float, x0: float, y0: float, psi: float) -> tuple[np.ndarray, np.ndarray]:
    r = tr.td.route(dpc)
    rx = np.interp(tr.inp.t, r.t_s, r.x)
    ry = np.interp(tr.inp.t, r.t_s, r.y)
    c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
    return x0 + c * rx - s * ry, y0 + s * rx + c * ry


def load_autofit() -> Any | None:
    try:
        from deadbymapper.localization import autofit  # type: ignore[attr-defined]

        return autofit
    except ImportError:
        pass
    try:
        src = subprocess.run(
            ["git", "show", "m14/autofit:src/deadbymapper/localization/autofit.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None
    spec = importlib.util.spec_from_loader("deadbymapper.localization.autofit", loader=None)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(src, "autofit.py(m14/autofit)", "exec"), mod.__dict__)
    return mod


# ============================================================================ sim
def run_mine(tr: Trial, m: MapData, learned: list, edit: RouteEdit | None, terms: ap.Terms) -> dict[str, Any]:
    t0 = time.perf_counter()
    pl = ap.propose_placed(tr.inp, m, learned, edit, 5, terms=terms)
    ms = 1000.0 * (time.perf_counter() - t0)
    if not pl:
        return {"ms": ms, "share": 0.0, "first": False, "all": False, "top3": False, "n": 0}
    rights = [piece_right(tr.inp, p.x, p.y, tr.tx, tr.ty) for p in pl]
    turn_ok, err = [], []
    for i0, i1 in tr.inp.pieces:  # the best proposal's turn alone (whatever its place) and its median miss, per piece
        b = pl[0]
        q = np.stack([tr.tx[i0:i1], tr.ty[i0:i1]], 1)
        turn_ok.append(abs(_rot_deg(np.stack([b.x[i0:i1], b.y[i0:i1]], 1), q)) <= RIGHT_DEG)
        err.append(round(float(np.median(np.hypot(b.x[i0:i1] - tr.tx[i0:i1], b.y[i0:i1] - tr.ty[i0:i1]))), 1))
    return {
        "turn_ok": turn_ok,
        "err": err,
        "ms": round(ms, 1),
        "share": pl[0].proposal.share,
        "shares": [p.proposal.share for p in pl],
        "piece_share": [round(v, 4) for v in pl[0].piece_share],
        "first": rights[0][0],
        "all": all(rights[0]),
        "pieces_right": rights[0],
        "top3": any(all(r) for r in rights[:3]),
        "n": len(pl),
    }


class const:  # noqa: N801
    """Switch module constants of route_autoplace for one row."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values, self.old = values, {}

    def __enter__(self) -> None:
        for k, v in self.values.items():
            self.old[k] = getattr(ap, k)
            setattr(ap, k, v)

    def __exit__(self, *exc: object) -> None:
        for k, v in self.old.items():
            setattr(ap, k, v)


def sim(args: argparse.Namespace) -> int:
    reg = MapRegistry.load()
    af = load_autofit() if args.autofit else None
    out = open(args.out, "a", encoding="utf-8")  # noqa: SIM115
    for seed in range(args.seed0, args.seed0 + args.seeds):
        extra = bool(seed % 3 == 2) if args.gaps else False
        t_start = time.perf_counter()
        tr = make_trial(seed, reg, extra_gap=extra, world=args.world)
        rec: dict[str, Any] = {
            "world": args.world, "seed": seed, "map": tr.map_id, "pieces": len(tr.inp.pieces), "extra_gap": extra,
            "escaped": tr.escaped,
            "gens": sum(1 for s in tr.inp.stops if s[2] == "generator"), "dur": float(tr.inp.t[-1]),
        }  # fmt: skip
        rng = np.random.default_rng(seed + 31337)
        lists = {k: app_list(tr, k, rng) for k in ("none", "pool", "miss25", "wrong", "shuffled")}
        rows: dict[str, Any] = {}
        for k in ("none", "pool", "miss25", "wrong", "shuffled"):
            rows[f"mine/{k}"] = run_mine(tr, tr.base, lists[k], None, ap.DEFAULT_TERMS)
        other = reg.get(WRONG_MAP[tr.map_id]).model_copy(update={"expected": None})
        wm = run_mine(tr, other, [], None, ap.DEFAULT_TERMS)
        rows["mine/wrongmap"] = {"share": wm["share"], "ms": wm["ms"]}
        if args.baseline:  # round 1: a gap is a free turn, flat up to the hard limit
            with const({"SOFT_RADIAL": False}):
                fr = replace(ap.DEFAULT_TERMS, gap_heading=0.0)
                for k in ("none", "pool", "miss25", "shuffled"):
                    rows[f"free/{k}"] = run_mine(tr, tr.base, lists[k], None, fr)
                for lk in ("none", "miss25"):
                    edit = anchors_for(tr, 3, np.random.default_rng(seed * 10 + 3))
                    rows[f"free-anchors3/{lk}"] = run_mine(tr, tr.base, lists[lk], edit, fr)
        if args.ablate:
            for term in ABLATE:
                terms = replace(ap.DEFAULT_TERMS, **{term: 0.0})
                rows[f"ablate/{term}"] = run_mine(tr, tr.base, lists["miss25"], None, terms)
            for name, consts in CONST_ROWS.items():
                with const(consts):
                    rows[f"ablate/{name}"] = run_mine(tr, tr.base, lists["miss25"], None, ap.DEFAULT_TERMS)
                    if name == "trust1":  # the list believed whole: the controls again
                        for lk in ("shuffled", "wrong", "pool"):
                            rows[f"ablate/trust1-{lk}"] = run_mine(tr, tr.base, lists[lk], None, ap.DEFAULT_TERMS)
        if args.anchors:
            for lk in ("none", "miss25"):
                for k in (int(v) for v in args.anchor_k.split(",")):
                    edit = anchors_for(tr, k, np.random.default_rng(seed * 10 + k))
                    rows[f"anchors{k}/{lk}"] = run_mine(tr, tr.base, lists[lk], edit, ap.DEFAULT_TERMS)
        if args.today:
            t0 = time.perf_counter()
            for lk in ("none", "pool", "miss25"):
                got = batch_trial(tr.occ, tr.td, lists[lk] or None)
                if got is None:
                    rows[f"today/{lk}"] = {"first": False, "all": False}
                    continue
                it = got[0]
                x, y = rigid_xy(tr, float(it["dpc"]), float(it["x0"]), float(it["y0"]), float(it["psi"]))
                r = piece_right(tr.inp, x, y, tr.tx, tr.ty)
                rows[f"today/{lk}"] = {"first": r[0], "all": all(r), "conf": float(it.get("conf", 0.0))}
            rec["today_ms"] = round(1000 * (time.perf_counter() - t0) / 3, 1)
        if af is not None:
            from deadbymapper.localization.autofit import Spot  # type: ignore[import-not-found]

            for lk in ("pool", "miss25"):
                spots = [Spot(c.x, c.y, c.sigma) for c in lists[lk]]
                fit = af.AutoFit(tr.occ, spots)
                cps = [af.Checkpoint(float(s[0]), s[2]) for s in tr.inp.stops]
                prop = af.propose_start(fit, lambda k, td=tr.td: td.route(DPC * k), cps, k_sigma=0.05, exit_t=tr.exit_t)
                x, y = rigid_xy(tr, DPC * prop.k, prop.x0, prop.y0, prop.psi)
                r = piece_right(tr.inp, x, y, tr.tx, tr.ty)
                rows[f"autofit/{lk}"] = {"first": r[0], "all": all(r), "ratio": float(min(prop.ratio, 1e6))}
        rec["rows"] = rows
        rec["sec"] = round(time.perf_counter() - t_start, 1)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        best = rows["mine/miss25"]
        print(f"seed {seed} {tr.map_id} pieces {rec['pieces']} gens {rec['gens']}: miss25 all={best['all']} "
              f"share={best['share']:.2f} ms={best['ms']:.0f}  ({rec['sec']:.0f} s)", flush=True)  # fmt: skip
    return 0


# ============================================================================ report
def _pct(a: int, n: int) -> str:
    return f"{100.0 * a / n:.0f}" if n else "-"


def calibration(recs: list[dict], rows: list[str]) -> list[tuple[float, float, int, int]]:
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    out = []
    for lo, hi in bins:
        sh, ok, n = 0.0, 0, 0
        for r in recs:
            for name in rows:
                v = r["rows"].get(name)
                if not v or "all" not in v:
                    continue
                if lo <= v["share"] < hi:
                    sh += v["share"]
                    ok += bool(v["all"])
                    n += 1
        out.append((lo, hi, n, ok) if n == 0 else (sh / n, ok / n, n, ok))
    return out


def report(args: argparse.Namespace) -> int:
    recs = [json.loads(line) for line in Path(args.jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(recs)
    carries, esc = sum(r["pieces"] > 1 for r in recs), sum(r["escaped"] for r in recs)
    avg = sum(r["pieces"] for r in recs) / max(n, 1)
    print(f"{n} trials, {avg:.1f} pieces on average, {carries} with a carry, {esc} escaped\n")
    names = sorted({k for r in recs for k in r["rows"]})
    print("| row | n | first right % | all right % | top-3 all right % | share >= 0.5: n / right % | mean share | ms "
          "p50 / p90 |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for name in names:
        vs = [r["rows"][name] for r in recs if name in r["rows"]]
        if name == "mine/wrongmap":
            sh = [v["share"] for v in vs]
            print(f"| {name} (CONTROL) | {len(vs)} | - | - | - | {sum(s >= 0.5 for s in sh)} / - | "
                  f"{np.mean(sh):.2f} | |")  # fmt: skip
            continue
        first = sum(bool(v.get("first")) for v in vs)
        al = sum(bool(v.get("all")) for v in vs)
        top3 = sum(bool(v.get("top3")) for v in vs) if "top3" in vs[0] else None
        sure = [v for v in vs if v.get("share", 0.0) >= 0.5]
        ms = [v["ms"] for v in vs if "ms" in v]
        msc = f"{np.percentile(ms, 50):.0f} / {np.percentile(ms, 90):.0f}" if ms else ""
        mean_sh = f"{np.mean([v['share'] for v in vs]):.2f}" if "share" in vs[0] else "-"
        print(f"| {name} | {len(vs)} | {_pct(first, len(vs))} | {_pct(al, len(vs))} | "
              f"{_pct(top3, len(vs)) if top3 is not None else '-'} | "
              f"{len(sure)} / {_pct(sum(bool(v.get('all')) for v in sure), len(sure))} | "
              f"{mean_sh} | {msc} |")  # fmt: skip
    rows = [k for k in names if k.startswith("mine/") and k != "mine/wrongmap"]
    print("\nCalibration (mine, all lists incl. the shuffled control; right = all pieces):")
    print("| share bin | n | mean share | right % |")
    print("|---|---|---|---|")
    for (lo, hi), (msh, frac, cnt, _ok) in zip(
        [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)], calibration(recs, rows), strict=True
    ):
        print(
            f"| {lo:.1f}-{hi:.1f} | {cnt} | {msh:.2f} | {100 * frac:.0f} |" if cnt else f"| {lo:.1f}-{hi:.1f} | 0 | | |"
        )
    for extra in ("anchors", "ablate"):
        rws = [k for k in names if k.startswith(extra)]
        if rws:
            c = calibration(recs, rws)
            print(f"\nCalibration ({extra} rows): " + "; ".join(
                f"{cnt} at {msh:.2f} -> {100 * frac:.0f} %" for msh, frac, cnt, _ in c if cnt))  # fmt: skip
    return 0


# ============================================================================ questions
STRATEGIES = ("rule", "fixed", "random", "gens")


def _allowed(tr: Trial, t: float, anchors: list[Anchor]) -> bool:
    return not any(g.t0 - 0.5 <= t <= g.t1 + 0.5 for g in tr.inp.gaps) and not any(abs(a.t - t) < 3.0 for a in anchors)


def next_moment(strategy: str, tr: Trial, lst: list, anchors: list[Anchor], rng: np.random.Generator) -> float | None:
    inp = tr.inp
    if strategy == "rule":
        q = ap.ask_next(inp, tr.base, lst, RouteEdit(anchors=tuple(anchors)) if anchors else None)
        return None if q is None else q.t
    ts = np.arange(float(inp.t[0]) + 1.0, float(inp.t[-1]) - 0.5, 2.0)
    free = [float(t) for t in ts if _allowed(tr, float(t), anchors)]
    if not free:
        return None
    if strategy == "random":
        return float(rng.choice(free))
    if strategy == "gens":
        gens = [s[0] + 1.0 for s in inp.stops if s[2] == "generator" and _allowed(tr, s[0] + 1.0, anchors)]
        return gens[0] if gens else float(rng.choice(free))
    # "fixed": first, last, middle of the longest piece without two points, then the next piece
    order = sorted(inp.pieces, key=lambda p: -(inp.length[p[1] - 1] - inp.length[p[0]]))
    for i0, i1 in order:
        t0, t1 = float(inp.t[i0]), float(inp.t[i1 - 1])
        mine = [a for a in anchors if t0 <= a.t <= t1]
        if len(mine) >= 3:
            continue
        inside = [t for t in free if t0 <= t <= t1]
        if not inside:
            continue
        for t in (inside[0], inside[-1], inside[len(inside) // 2]):
            if _allowed(tr, t, anchors):
                return t
    return float(rng.choice(free))


def ask(args: argparse.Namespace) -> int:
    reg = MapRegistry.load()
    out = open(args.out, "a", encoding="utf-8")  # noqa: SIM115
    for seed in range(args.seed0, args.seed0 + args.seeds):
        tr = make_trial(seed, reg, extra_gap=bool(seed % 3 == 2))
        lst: list = []
        rec: dict[str, Any] = {"seed": seed, "map": tr.map_id, "pieces": len(tr.inp.pieces), "runs": {}}
        for noise in (2.0, 4.0):
            for strat in STRATEGIES:
                rng = np.random.default_rng(seed * 7 + int(noise))
                anchors: list[Anchor] = []
                n_needed = None
                for step in range(args.max + 1):
                    edit = RouteEdit(anchors=tuple(anchors)) if anchors else None
                    pl = ap.propose_placed(tr.inp, tr.base, lst, edit, 5)
                    if pl and all(piece_right(tr.inp, pl[0].x, pl[0].y, tr.tx, tr.ty)):
                        n_needed = step
                        break
                    if step == args.max:
                        break
                    t = next_moment(strat, tr, lst, anchors, rng)
                    if t is None:
                        break
                    i = int(np.clip(np.searchsorted(tr.inp.t, t), 0, len(tr.inp.t) - 1))
                    if rng.random() < 0.1:  # one wrong answer in ten: anywhere on the map
                        wx, wy = tr.occ.sample_uniform(1, rng)
                        ax, ay = float(wx[0]), float(wy[0])
                    else:
                        nx, ny = rng.normal(0, noise / math.sqrt(2), 2)
                        ax, ay = float(tr.tx[i] + nx), float(tr.ty[i] + ny)
                    anchors.append(Anchor(float(tr.inp.t[i]), "point", ax, ay, noise))
                rec["runs"][f"{strat}/{noise:.0f}m"] = n_needed
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(seed, tr.map_id, rec["pieces"], rec["runs"], flush=True)
    return 0


def ask_report(args: argparse.Namespace) -> int:
    recs = [json.loads(line) for line in Path(args.jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    names = sorted({k for r in recs for k in r["runs"]})
    print(f"{len(recs)} trials. Answers until every piece is right (8 m / 20 deg); failures count as {args.max + 1}.")
    print("| order / answer noise | median | mean | done with <= 1 / 2 / 3 answers % | never (> max) |")
    print("|---|---|---|---|---|")
    for nm in names:
        v = [r["runs"][nm] for r in recs if nm in r["runs"]]
        c = np.array([args.max + 1 if x is None else x for x in v], float)
        print(f"| {nm} | {np.median(c):.0f} | {c.mean():.2f} | "
              + " / ".join(f"{100 * np.mean(c <= k):.0f}" for k in (1, 2, 3))
              + f" | {sum(x is None for x in v)} |")  # fmt: skip
    return 0


# ============================================================================ cost
def cost(args: argparse.Namespace) -> int:
    reg = MapRegistry.load()
    ms = []
    for seed in range(args.seed0, args.seed0 + args.seeds):
        tr = make_trial(seed, reg, extra_gap=bool(seed % 3 == 2))
        lst = app_list(tr, "miss25", np.random.default_rng(seed))
        ap._FIELDS.clear()
        t0 = time.perf_counter()
        ap.propose(tr.inp, tr.base, lst, None, 5)
        ms.append(1000 * (time.perf_counter() - t0))
        print(f"seed {seed}: {tr.inp.t[-1]:.0f} s trial, {len(tr.inp.pieces)} pieces, {ms[-1]:.0f} ms", flush=True)
    print(f"p50 {np.percentile(ms, 50):.0f} ms, p90 {np.percentile(ms, 90):.0f} ms, max {max(ms):.0f} ms")
    return 0


# ============================================================================ real trials
def real(args: argparse.Namespace) -> int:
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.localization.layout_learning import Alignment, map_trials

    store = KnowledgeStore(Path(args.knowledge))
    reg = MapRegistry.load()
    section = store.section("map_layout").get("by_map", {})
    n_sure = n_all = 0
    rows = []
    for map_id in sorted(section):
        if map_id not in reg or not reg.get(map_id).has_geometry:
            continue
        m = reg.get(map_id)
        for td in map_trials(store, map_id):
            inp = route_input(td)
            t0 = time.perf_counter()
            spots = ap.learned_places(section.get(map_id, {}), exclude=td.key) or []
            props = ap.propose_placed(inp, m, spots, None, 5, terms=REAL_TERMS)
            ms = 1000 * (time.perf_counter() - t0)
            if m.is_multi_floor:
                props = ()
            n_all += 1
            share = props[0].proposal.share if props else 0.0
            n_sure += share >= 0.5
            agree = "-"
            if td.manual is not None and props:
                al = Alignment(*td.manual[:3], 1.0, "manual", td.manual[3], td.manual_scale)
                p = props[0]
                i0, i1 = inp.pieces[0]
                ox, oy = np.zeros(i1 - i0), np.zeros(i1 - i0)
                for j, i in enumerate(range(i0, i1)):
                    ox[j], oy[j] = al.apply((float(inp.x[i]), float(inp.y[i])))
                d = float(np.median(np.hypot(p.x[i0:i1] - ox, p.y[i0:i1] - oy)))
                agree = f"{d:.0f} m"
            rows.append((td.key, map_id, len(inp.pieces), share, agree, ms, len(td.pins)))
    print("| trial | map | pieces | share | best vs owner's rigid placement, first piece (median) | ms | pins |")
    print("|---|---|---|---|---|---|---|")
    for key, mid, npc, sh, ag, ms, pins in rows:
        print(f"| {key} | {mid.split('.')[-1]} | {npc} | {sh:.2f} | {ag} | {ms:.0f} | {pins} |")
    print(f"\n{n_sure} of {n_all} real trials get a share >= 0.5")
    return pinned(store, reg, args)


def _misses(p: Any, pins: list[Anchor], hidden: list[int], inp: RouteInput) -> list[float]:
    return [
        math.hypot(
            float(np.interp(pins[i].t, inp.t, p.x)) - pins[i].x, float(np.interp(pins[i].t, inp.t, p.y)) - pins[i].y
        )
        for i in hidden
    ]


def pinned(store: Any, reg: MapRegistry, args: argparse.Namespace) -> int:
    """The owner's pinned trial: hide k of its anchors and see whether the proposal finds them."""
    from itertools import combinations

    from deadbymapper.localization.layout_learning import map_trials

    key = args.pinned
    for map_id in store.section("map_layout").get("by_map", {}):
        if map_id not in reg:
            continue
        td = next((t for t in map_trials(store, map_id) if t.key == key), None)
        if td is None:
            continue
        m = reg.get(map_id)
        inp = route_input(td)
        pins = [Anchor(p.t, p.what if p.what in ("generator", "exit_gate") else "point", p.x, p.y, 2.0)
                for p in td.pins]  # fmt: skip
        section = store.section("map_layout").get("by_map", {}).get(map_id, {})
        learned = ap.learned_places(section, exclude=key) or []
        print(f"\nPinned trial {key} ({map_id}), {len(pins)} pins, pieces {inp.pieces}")
        print("| shown | hidden | found within 8 m (best proposal) | in top 3 | share | misses (m) |")
        print("|---|---|---|---|---|---|")
        for k_shown in range(0, len(pins)):
            for shown in combinations(range(len(pins)), k_shown):
                hidden = [i for i in range(len(pins)) if i not in shown]
                edit = RouteEdit(anchors=tuple(pins[i] for i in shown)) if shown else None
                pl = ap.propose_placed(inp, m, learned, edit, 5, terms=REAL_TERMS)
                if not pl:
                    continue

                mb = _misses(pl[0], pins, hidden, inp)
                found = sum(d <= RIGHT_M for d in mb)
                top3 = max(sum(d <= RIGHT_M for d in _misses(p, pins, hidden, inp)) for p in pl[:3])
                print(f"| {[round(pins[i].t) for i in shown]} | {len(hidden)} | {found} | {top3} | "
                      f"{pl[0].proposal.share:.2f} | {[round(d) for d in mb]} |")  # fmt: skip
        return 0
    print(f"pinned trial {key} not found")
    return 0


def _below_normal() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def main() -> int:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--seed0", type=int, default=5000)
    s.add_argument("--seeds", type=int, default=30)
    s.add_argument("--out", required=True)
    s.add_argument("--no-ablate", dest="ablate", action="store_false")
    s.add_argument("--no-anchors", dest="anchors", action="store_false")
    s.add_argument("--no-today", dest="today", action="store_false")
    s.add_argument("--no-gaps", dest="gaps", action="store_false")
    s.add_argument("--autofit", action="store_true")
    s.add_argument("--world", choices=("free", "kept", "kept10"), default="free")
    s.add_argument("--baseline", action="store_true")
    s.add_argument("--anchor-k", default="1,2,3")
    r = sub.add_parser("report")
    r.add_argument("jsonl")
    c = sub.add_parser("cost")
    c.add_argument("--seed0", type=int, default=9000)
    c.add_argument("--seeds", type=int, default=10)
    a = sub.add_parser("ask")
    a.add_argument("--seed0", type=int, default=5000)
    a.add_argument("--seeds", type=int, default=20)
    a.add_argument("--max", type=int, default=6)
    a.add_argument("--out", required=True)
    ar = sub.add_parser("ask-report")
    ar.add_argument("jsonl")
    ar.add_argument("--max", type=int, default=6)
    q = sub.add_parser("real")
    q.add_argument("--knowledge", required=True)
    q.add_argument("--pinned", default="2026-12-15_221311#0")
    for sub_p in (s, q):
        sub_p.add_argument("--heading", action="store_true", help="the kept heading across gaps + the soft radial term")
    args = ap_.parse_args()
    _below_normal()
    if getattr(args, "heading", False):  # round 2's kept heading (off by default): every "mine" / real row with it
        global REAL_TERMS  # noqa: PLW0603 - a bench switch
        ap.DEFAULT_TERMS = REAL_TERMS = replace(ap.DEFAULT_TERMS, gap_heading=1.0)
        ap.SOFT_RADIAL = True
    cmds = {"sim": sim, "report": report, "cost": cost, "real": real, "ask": ask, "ask-report": ask_report}
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
