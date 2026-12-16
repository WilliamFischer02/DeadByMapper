"""Route solver benchmark (localization/route_solve.py): how close does a placed route come to where the player was?

    uv run python tools/bench_route_solve.py                       # tuning seeds 1000-1049
    uv run python tools/bench_route_solve.py --first-seed 2000     # the FRESH set (score once)
    uv run python tools/bench_route_solve.py --latency             # p50 / p95 of one solve, 20 min trials, 30 anchors

Simulated survivor trials (sim.simulator.run_trial_scenario, test arena, every realism switch: heading jumps, the killer
turning the camera in a carry, a per-trial turn-rate offset, late counts, obstacles, haste), a down -> carry -> hook at
60-110 s, the route counted with a turn rate that is off by N(0, 7.4 %). The player's whole-route placement is the true
start pose +- 2 m / 5 deg; then they put anchors where they really were, off by 2 m rms:

    stops   k generator / gate stops of the trial (route_bend's only kind of point)
    any     k moments per PIECE (keyframes)

Methods: ``placed`` = the whole-route placement only; ``rigid`` = route_edit.solve_rigid (each piece rigid on its
anchors, the first reference); ``bend`` = the old route_bend (stops mode only; it knows no pieces); ``solve`` = the new
solver (default law), and with ``--laws`` its three heading laws (by counted turn / time / distance).

Columns: median and p90 of the error over every walked sample (m), runs; ``worse`` = pieces whose median error under
``solve`` is more than 1 m above ``rigid`` (must be near zero). ``wrong``: one of 5 anchors per piece moved 20-40 m:
error, and how often the solver names THAT anchor in an ``anchor_conflict``. ``laws``: leave-one-anchor-out error at
the hidden anchor (k = 5 per piece) - the outlook's experiment (4.3), with its control (turn scales swapped between
trials) and its stop rule (by-turn must beat by-time in 2/3 of the trials, at least 10).
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.localization import route_edit as re_  # noqa: E402
from deadbymapper.localization import route_solve as rs  # noqa: E402
from deadbymapper.localization.route_bend import Bend, Pin  # noqa: E402
from deadbymapper.localization.route_edit import Anchor, RouteEdit  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

ARENA = "test_realm.test_arena"
DPC_TRUE = 0.05
KS = (1, 2, 3, 5)


WORLDS = ("", "kept", "free", "scale")


def make_run(m, seed: int, duration: float = 420.0, world: str = "") -> dict | None:
    """One simulated trial. ``world`` "": round 1 (every realism switch: the killer turns the camera in the carry,
    which walks straight at 3.68 m/s). The carry worlds (lane m16/carry) carry as measured (TrialPlan.carry_model)
    and turn the camera over the carry by: "kept" N(0, 14 deg), 10 % of carries U(-180, 180); "free" U(-180, 180)
    (the kept-heading assumption is false); "scale" as "kept", with the turn rate 10 % off (either sign)."""
    rng = np.random.default_rng(seed)
    plan = TrialPlan(duration_s=duration, carry_at_s=float(rng.uniform(60, 110)),
                     carry_model="measured" if world else "")  # fmt: skip
    rz = Realism.from_names([])
    if world:
        wr = np.random.default_rng([seed, 99])
        turn = float(wr.normal(0.0, 14.0)) if wr.random() > 0.1 else float(wr.uniform(-180.0, 180.0))
        if world == "free":
            turn = float(wr.uniform(-180.0, 180.0))
        rz = replace(rz, carry_turn=True, carry_turn_deg=turn)
    res = run_trial_scenario(m, seed=seed, plan=plan, deg_per_count_true=DPC_TRUE, realism=rz)
    eps = float(rng.normal(0.0, rs.TURN_SCALE_SIGMA))
    if world == "scale":
        eps = 0.10 if rng.random() < 0.5 else -0.10
    believed = (res.dpc_true or DPC_TRUE) / (1.0 + eps)
    td = track_from_sim(res, believed, f"s{seed}").data
    if td is None:
        return None
    inp = rs.route_input_from(td, believed)
    if len(inp.t) < 200:
        return None
    tt = np.array([v[0] for v in res.truth])
    tx = np.interp(inp.t, tt, [v[1] for v in res.truth])
    ty = np.interp(inp.t, tt, [v[2] for v in res.truth])
    _t0, x0, y0, cam0 = res.truth[0]
    edit = RouteEdit(x0 + float(rng.normal(0, 2)), y0 + float(rng.normal(0, 2)), cam0 + float(rng.normal(0, 5)), 1.0)
    walked = np.zeros(len(inp.t), bool)
    for i0, i1 in inp.pieces:
        walked[i0:i1] = True
    return {"seed": seed, "inp": inp, "tx": tx, "ty": ty, "edit": edit, "walked": walked, "rng": rng, "eps": eps}


def noisy(run: dict, i: int, rng: np.random.Generator, off: tuple[float, float] = (0.0, 0.0)) -> Anchor:
    s = 2.0 / math.sqrt(2.0)
    t = float(run["inp"].t[i])
    return Anchor(
        t, "point", float(run["tx"][i] + rng.normal(0, s) + off[0]), float(run["ty"][i] + rng.normal(0, s) + off[1])
    )


def pick_any(run: dict, k: int, rng: np.random.Generator) -> list[int]:
    out: list[int] = []
    for i0, i1 in run["inp"].pieces:
        if i1 - i0 < 10:
            continue
        out += sorted(rng.choice(np.arange(i0, i1), size=min(k, i1 - i0), replace=False).tolist())
    return out


def pick_stops(run: dict, k: int, rng: np.random.Generator) -> list[int]:
    inp = run["inp"]
    ts = [s[0] for s in inp.stops if not any(g.t0 <= s[0] <= g.t1 for g in inp.gaps)]
    if not ts:
        return []
    chosen = sorted(rng.choice(ts, size=min(k, len(ts)), replace=False).tolist())
    return [int(np.clip(np.searchsorted(inp.t, v), 0, len(inp.t) - 1)) for v in chosen]


def errors(run: dict, x, y) -> np.ndarray:
    w = run["walked"]
    return np.hypot(np.asarray(x)[w] - run["tx"][w], np.asarray(y)[w] - run["ty"][w])


def piece_medians(run: dict, x, y) -> list[float]:
    return [float(np.median(np.hypot(x[i0:i1] - run["tx"][i0:i1], y[i0:i1] - run["ty"][i0:i1])))
            for i0, i1 in run["inp"].pieces]  # fmt: skip


def bend_xy(run: dict, anchors: list[Anchor]):
    inp, e = run["inp"], run["edit"]
    stops = [(s[0], s[2]) for s in inp.stops]
    pins = [Pin(a.t, next(w for t, w in stops if abs(t - a.t) < 1e-6), a.x, a.y) for a in anchors]
    b = Bend(inp.t, inp.x, inp.y, inp.length, stops, (e.x0, e.y0, e.psi, e.scale), pins)
    xy = b.points(np.stack([inp.x, inp.y], 1), inp.length)
    return xy[:, 0], xy[:, 1]


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100.0 * a / b:.0f} %)" if b else "-"


def main_table(runs: list[dict]) -> None:
    print("| anchors | method | runs | median m | p90 m | pieces worse than rigid by > 1 m / > 5 m |")
    print("|---|---|---|---|---|---|")
    for mode in ("any", "stops"):
        for k in KS:
            acc: dict[str, list[np.ndarray]] = {"placed": [], "rigid": [], "bend": [], "solve": []}
            worse, worse5, pieces = 0, 0, 0
            for r in runs:
                rng = np.random.default_rng(r["seed"] * 7 + k + (100 if mode == "stops" else 0))
                idx = pick_any(r, k, rng) if mode == "any" else pick_stops(r, k, rng)
                if not idx:
                    continue
                an = [noisy(r, i, rng) for i in idx]
                ed = replace(r["edit"], anchors=tuple(an))
                acc["placed"].append(errors(r, *_placed(r)))
                rg = re_.solve_rigid(r["inp"], ed)
                sv = re_.solve(r["inp"], ed)
                acc["rigid"].append(errors(r, rg.x, rg.y))
                acc["solve"].append(errors(r, sv.x, sv.y))
                if mode == "stops":
                    acc["bend"].append(errors(r, *bend_xy(r, an)))
                for a_, b_ in zip(piece_medians(r, sv.x, sv.y), piece_medians(r, rg.x, rg.y), strict=True):
                    pieces += 1
                    worse += a_ > b_ + 1.0
                    worse5 += a_ > b_ + 5.0
            for name, v in acc.items():
                if not v:
                    continue
                e = np.concatenate(v)
                med = np.median([np.median(x) for x in v])
                extra = f"{pct(worse, pieces)} / {pct(worse5, pieces)}" if name == "solve" else ""
                print(f"| {mode} k={k} | {name} | {len(v)} | {med:.1f} | {np.percentile(e, 90):.1f} | {extra} |")


def _round1(inp):
    """The route as round 1 saw it: gaps without the kept heading and the soft limit."""
    return replace(inp, gaps=tuple(replace(g, heading_sigma=None, soft_limit_m=None) for g in inp.gaps))


def _kept(inp, ed):
    """The solver with the kept-heading prior switched on (``route_solve.KEPT_HEADING_ON``, off by default)."""
    was = rs.KEPT_HEADING_ON
    rs.KEPT_HEADING_ON = True
    try:
        return re_.solve(inp, ed)
    finally:
        rs.KEPT_HEADING_ON = was


def worlds_table(m, seeds: list[int]) -> None:
    """rigid / the gaps as round 1 saw them / the default / with the kept-heading prior, in the three carry worlds."""
    print("| world | anchors | rigid median | old gaps median | default median | kept median | "
          "worse than rigid >5 m: old gaps / default / kept |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    for world in WORLDS[1:]:
        runs = [r for s in seeds if (r := make_run(m, s, world=world)) is not None]
        for mode in ("any", "stops"):
            for k in KS:
                med: dict[str, list[float]] = {"rigid": [], "r1": [], "prior": [], "kept": []}
                w5 = {"r1": 0, "prior": 0, "kept": 0}
                pieces = 0
                for r in runs:
                    rng = np.random.default_rng(r["seed"] * 7 + k + (100 if mode == "stops" else 0))
                    idx = pick_any(r, k, rng) if mode == "any" else pick_stops(r, k, rng)
                    if not idx:
                        continue
                    an = [noisy(r, i, rng) for i in idx]
                    ed = replace(r["edit"], anchors=tuple(an))
                    rg = re_.solve_rigid(r["inp"], ed)
                    out = {"r1": re_.solve(_round1(r["inp"]), ed), "prior": re_.solve(r["inp"], ed),
                           "kept": _kept(r["inp"], ed)}  # fmt: skip
                    med["rigid"].append(float(np.median(errors(r, rg.x, rg.y))))
                    rgm = piece_medians(r, rg.x, rg.y)
                    pieces += len(rgm)
                    for name, sv in out.items():
                        med[name].append(float(np.median(errors(r, sv.x, sv.y))))
                        pm = piece_medians(r, sv.x, sv.y)
                        w5[name] += sum(a_ > b_ + 5.0 for a_, b_ in zip(pm, rgm, strict=True))
                if not med["rigid"]:
                    continue
                print(f"| {world} | {mode} k={k} | {np.median(med['rigid']):.1f} | {np.median(med['r1']):.1f} | "
                      f"{np.median(med['prior']):.1f} | {np.median(med['kept']):.1f} | {pct(w5['r1'], pieces)} / "
                      f"{pct(w5['prior'], pieces)} / {pct(w5['kept'], pieces)} |", flush=True)  # fmt: skip


def _placed(r: dict):
    e, inp = r["edit"], r["inp"]
    c, s = math.cos(math.radians(e.psi)), math.sin(math.radians(e.psi))
    return c * inp.x - s * inp.y + e.x0, s * inp.x + c * inp.y + e.y0


def wrong_table(runs: list[dict]) -> None:
    print("\n| one of 5 anchors per piece 20-40 m wrong | runs | median m (clean -> wrong) | rigid median (wrong) | "
          "wrong anchor named | other anchors named |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    clean, bad, rbad, named, n, other, n_other = [], [], [], 0, 0, 0, 0
    for r in runs:
        rng = np.random.default_rng(r["seed"] * 13 + 5)
        idx = pick_any(r, 5, rng)
        an = [noisy(r, i, rng) for i in idx]
        sv = re_.solve(r["inp"], replace(r["edit"], anchors=tuple(an)))
        j = int(rng.integers(len(an)))
        d, ang = float(rng.uniform(20, 40)), float(rng.uniform(0, 2 * math.pi))
        an[j] = Anchor(an[j].t, "point", an[j].x + d * math.cos(ang), an[j].y + d * math.sin(ang))
        ed = replace(r["edit"], anchors=tuple(an))
        sw, rw = re_.solve(r["inp"], ed), re_.solve_rigid(r["inp"], ed)
        clean.append(np.median(errors(r, sv.x, sv.y)))
        bad.append(np.median(errors(r, sw.x, sw.y)))
        rbad.append(np.median(errors(r, rw.x, rw.y)))
        n += 1
        flagged = {i.t for i in sw.issues if i.kind == "anchor_conflict"}
        named += an[j].t in flagged
        n_other += len(an) - 1
        other += len(flagged - {an[j].t})
    print(f"| any | {n} | {np.median(clean):.1f} -> {np.median(bad):.1f} | {np.median(rbad):.1f} | {pct(named, n)} | "
          f"{pct(other, n_other)} |")  # fmt: skip


def laws_table(runs: list[dict]) -> None:
    print("\n| law (leave one anchor out, k=5 per piece) | hidden-anchor error median | p90 | by-turn beats it |")
    print("|---|---|---|---|")
    per_law: dict[str, list[float]] = {}
    trial_med: dict[str, list[float]] = {}
    scales = []
    for r in runs:
        rng = np.random.default_rng(r["seed"] * 17 + 3)
        idx = pick_any(r, 5, rng)
        an = [noisy(r, i, rng) for i in idx]
        for law in rs.HEADING_LAWS:
            errs = []
            for h in range(len(an)):
                keep = tuple(a for q, a in enumerate(an) if q != h)
                s = rs.solve_route(r["inp"], replace(r["edit"], anchors=keep), law=law)
                hx, hy = s.at(an[h].t, r["inp"].t)
                i = idx[h]
                errs.append(math.hypot(hx - r["tx"][i], hy - r["ty"][i]))
            per_law.setdefault(law, []).extend(errs)
            trial_med.setdefault(law, []).append(float(np.median(errs)))
        s = rs.solve_route(r["inp"], replace(r["edit"], anchors=tuple(an)), law="turn")
        scales.append((s.scales.get("turn"), r["eps"]))
    for law, v in per_law.items():
        wins = sum(a < b for a, b in zip(trial_med["turn"], trial_med[law], strict=True))
        print(f"| {law} | {np.median(v):.2f} | {np.percentile(v, 90):.1f} | "
              f"{'-' if law == 'turn' else pct(wins, len(trial_med[law]))} |")  # fmt: skip
    got = [(k, e) for k, e in scales if k is not None]
    if got:
        k = np.array([g[0] for g in got])
        e = np.array([g[1] for g in got])
        corr = float(np.corrcoef(k, e)[0, 1]) if len(k) > 2 else float("nan")
        print(f"\nturn scale fitted (by turn, all anchors) vs the injected turn-rate error: corr {corr:.2f}; "
              f"median |k - eps| {np.median(np.abs(k - e)):.3f}; control (eps of another trial): "
              f"median |k - eps'| {np.median(np.abs(k - np.roll(e, 1))):.3f}")  # fmt: skip


def latency(m, seeds: list[int]) -> None:
    ts: list[float] = []
    for seed in seeds:
        r = make_run(m, seed, duration=1200.0)
        if r is None:
            continue
        rng = np.random.default_rng(seed)
        n = len(r["inp"].t)
        idx = sorted(rng.choice(np.arange(n), size=30, replace=False).tolist())
        an = [noisy(r, i, rng) for i in idx]
        for step in range(20):  # a drag: one anchor moves 0.2 m per frame
            b = list(an)
            b[5] = Anchor(an[5].t, "point", an[5].x + 0.2 * step, an[5].y)
            ed = replace(r["edit"], anchors=tuple(b))
            a0 = time.perf_counter()
            re_.solve(r["inp"], ed)
            ts.append((time.perf_counter() - a0) * 1000.0)
        print(f"seed {seed}: {n} samples, {r['inp'].t[-1]:.0f} s, {len(r['inp'].pieces)} pieces")
    print(
        f"solve, 30 anchors: p50 {np.percentile(ts, 50):.1f} ms, p95 {np.percentile(ts, 95):.1f} ms ({len(ts)} solves)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--laws", action="store_true")
    ap.add_argument("--worlds", action="store_true", help="the carry worlds: rigid / round 1 / kept-heading prior")
    ap.add_argument("--world", default="", choices=WORLDS, help="the main table in one carry world")
    args = ap.parse_args()
    m = MapRegistry.load().get(ARENA)
    if args.worlds:
        worlds_table(m, list(range(args.first_seed, args.first_seed + args.seeds)))
        return
    if args.latency:
        latency(m, list(range(args.first_seed, args.first_seed + 5)))
        return
    t0 = time.time()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    runs = [r for s in seeds if (r := make_run(m, s, world=args.world)) is not None]
    print(f"{len(runs)} trials, seeds {args.first_seed}-{args.first_seed + args.seeds - 1}, "
          f"{np.mean([len(r['inp'].pieces) for r in runs]):.1f} pieces each, law {rs.HEADING_LAW}\n")  # fmt: skip
    main_table(runs)
    wrong_table(runs)
    if args.laws:
        laws_table(runs)
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
