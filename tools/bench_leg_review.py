"""Leg review benchmark: are the causes it names the true ones? (localization/leg_review.py)

    uv run python tools/bench_leg_review.py                      # 50 seeds per case, seeds 9000-9049
    uv run python tools/bench_leg_review.py --first-seed 9100    # the FRESH set (score once)

Simulated survivor trials (sim.simulator.run_trial_scenario, test arena) with KNOWN, injected errors; the player
moves EVERY generator stop to where it really was, sloppy by N(0, U(2, 4) m) per axis, and placed the whole route
at the true start pose within ~1 m / 3 deg. Cases:

    clean   nothing wrong but the pins' own noise
    turn    the turn rate the route is counted with is off by 4-10 % (sign random)
    carry   downed -> carried (the killer turns the camera, realism carry_turn) -> hooked at 110 s
    jumps   heading jumps without counts (realism heading-jumps, ~1 per 40 s, N(0, 15 deg)): NO evidence exists
    haste   speed bursts the route does not know (realism speed-bursts): NO evidence exists
    all     every realism switch + a carry at 110 s + a 4-10 % turn-rate error

Truth per stretch: the same review with NOISE-FREE pins (true turn / stretch); "bad" = own turn change > TURN_OK_DEG
or length off > STRETCH_OK. Columns:

    false err   stretches with no true error that got a cause (anything but ok / inherited / too short; a small
                error named turn_rate in a trial whose turn rate IS off does not count)
    named prec  of the stretches given a NAMED cause (carried / hooked / downed / turn_rate), how many were right
                (a carry in its window for the first three; a turn-rate error >= 2 % and no carry / jump for turn_rate)
    carry rec   stretches with a carry in their window and a true error, named carried / hooked / downed
    rate rec    stretches of trials with a >= 4 % turn-rate error, no carry / jump in the window and a true turn
                error: named turn_rate
    misnamed    stretches whose true error has NO evidence (jumps, haste, pin noise; turn rate < 2 %), given a
                named cause anyway - must stay ~0
    sig cov     sure stretches whose reported turn is within 2 sigma of the true one (pins' noise only)
    fit         trials with a turn-rate fit: |eps - true| <= 2 sigma; "false sig" = significant with |true| < 1 %;
                "found" = significant with |true| >= 4 %

Counts are stretches unless "runs". Thread pools capped; run it at low priority next to the game.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.localization import leg_review as lr  # noqa: E402
from deadbymapper.localization.old_labels import Pin  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DPC_TRUE = 0.05
NAMED = ("carried", "hooked", "downed", "turn_rate")
QUIET = ("ok", "inherited", "too_short")
CASES = ("clean", "turn", "carry", "jumps", "haste", "all")


def case_setup(case: str, rng: np.random.Generator) -> tuple[Realism, float, float | None]:
    """(realism, eps_true, carry_at_s): the route is counted at DPC_TRUE / (1 + eps_true)."""
    eps = float(rng.uniform(0.04, 0.10)) * (1 if rng.random() < 0.5 else -1)
    if case == "clean":
        return Realism(), 0.0, None
    if case == "turn":
        return Realism(), eps, None
    if case == "carry":
        return Realism(carry_turn=True), 0.0, 110.0
    if case == "jumps":
        return Realism(heading_jump_every_s=40.0), 0.0, None
    if case == "haste":
        return Realism(speed_burst_every_s=40.0), 0.0, None
    if case == "all":
        return Realism.from_names([]), eps, 110.0
    raise ValueError(case)


def one_run(m, case: str, seed: int) -> dict:
    rng = np.random.default_rng(seed * 31 + CASES.index(case))
    realism, eps, carry_at = case_setup(case, rng)
    plan = TrialPlan(duration_s=240.0, carry_at_s=carry_at)
    res = run_trial_scenario(m, seed=seed, plan=plan, deg_per_count_true=DPC_TRUE, realism=realism)
    eps_true = (res.dpc_true or DPC_TRUE) * (1.0 + eps) / DPC_TRUE - 1.0
    believed = DPC_TRUE / (1.0 + eps)
    td = track_from_sim(res, believed, f"s{seed}").data
    assert td is not None
    route = td.route(believed)
    tt = np.array([t for t, _x, _y, _c in res.truth])
    tx = np.array([x for _t, x, _y, _c in res.truth])
    ty = np.array([y for _t, _x, y, _c in res.truth])
    stops = [(float(s["t0_s"]), str(s["what"])) for s in td.stops]
    gens = [(t, w) for t, w in stops if w in ("generator", "exit_gate")]
    sig_pin = float(rng.uniform(2.0, 4.0))
    clean_pins, pins = [], []
    for t, w in gens:
        x, y = float(np.interp(t, tt, tx)), float(np.interp(t, tt, ty))
        clean_pins.append(Pin(t, w, x, y))
        pins.append(Pin(t, w, x + float(rng.normal(0, sig_pin)), y + float(rng.normal(0, sig_pin))))
    _t0, x0, y0, cam0 = res.truth[0]
    placement = (x0 + float(rng.normal(0, 1.0)), y0 + float(rng.normal(0, 1.0)), cam0 + float(rng.normal(0, 3.0)), 1.0)
    ctx = lr.LegContext(statuses=td.statuses)
    t_a = time.perf_counter()
    rv = lr.review_trial(route, td.samples, believed, stops, pins, placement, ctx)
    cost = time.perf_counter() - t_a
    truth = lr.review_trial(route, td.samples, believed, stops, clean_pins, placement, ctx)  # (turn vs THE placement)
    carries = [(a, b) for a, b, k in lr.labelled_foreign(td.statuses, float(route.t_s[-1])) if k in lr.FOREIGN_DIST]
    jumps = [e[1] for e in res.realism_log if e[0] == "heading_jump"]
    bursts = [(e[1], e[2]) for e in res.realism_log if e[0] == "speed_burst"]
    carry_turns = [e[3] for e in res.realism_log if e[0] == "carry"]
    return {"case": case, "seed": seed, "eps_true": eps_true, "legs": rv.legs, "truth": truth.legs,
            "fit": rv.turn_rate, "carries": carries, "jumps": jumps, "bursts": bursts, "cost": cost,
            "speed": rv.speed_scale, "gaps": rv.gap_turns, "carry_turns": carry_turns}  # fmt: skip


def score(runs: list[dict]) -> dict:
    c = {k: 0 for k in ("legs", "clean_n", "false_err", "named_n", "named_ok", "carry_n", "carry_hit", "rate_n",
                        "rate_hit", "noev_n", "misnamed", "sure_n", "sure_cov", "stretch_cov", "fit_n", "fit_cov",
                        "fit_null", "fit_false", "fit_big", "fit_found", "runs_misnamed", "runs_false")}  # fmt: skip
    for r in runs:
        mis_run = false_run = False
        for k, (lg, tr) in enumerate(zip(r["legs"], r["truth"], strict=True)):
            c["legs"] += 1
            w0 = 0.0 if k == 0 else max(0.0, lg.t0 - lr.PRE_S)
            w1 = lg.t1
            has_carry = any(min(w1, b) > max(w0, a) for a, b in r["carries"])
            has_jump = any(w0 <= t <= w1 for t in r["jumps"]) or any(min(w1, b) > max(w0, a) for a, b in r["bursts"])
            own = tr.turn_prev_deg if tr.turn_prev_deg is not None else tr.turn_deg
            t_bad = own is not None and abs(own) > lr.TURN_OK_DEG
            s_bad = tr.stretch is not None and abs(math.log(tr.stretch)) > math.log1p(lr.STRETCH_OK)
            inh = tr.turn_deg is not None and abs(tr.turn_deg) > lr.TURN_OK_DEG
            rate_real = lg.cause == "turn_rate" and abs(r["eps_true"]) >= 0.02  # small, but a real rate error
            if not (t_bad or s_bad or inh) and tr.turn_deg is not None:
                c["clean_n"] += 1
                if lg.cause not in QUIET and not rate_real:
                    c["false_err"] += 1
                    false_run = True
            if lg.cause in NAMED:
                c["named_n"] += 1
                if lg.cause == "turn_rate":
                    c["named_ok"] += abs(r["eps_true"]) >= 0.02 and not has_carry
                else:
                    c["named_ok"] += has_carry
            if lg.turn_deg is None:
                continue  # too short: says nothing by design (not in any recall, misnaming or coverage)
            if has_carry and (t_bad or s_bad):
                c["carry_n"] += 1
                c["carry_hit"] += lg.cause in ("carried", "hooked", "downed")
            if abs(r["eps_true"]) >= 0.04 and not has_carry and not has_jump and (t_bad or inh):
                c["rate_n"] += 1
                c["rate_hit"] += lg.cause == "turn_rate"
            if (t_bad or s_bad) and not has_carry and abs(r["eps_true"]) < 0.02:
                c["noev_n"] += 1
                if lg.cause in NAMED:
                    c["misnamed"] += 1
                    mis_run = True
            if lg.sure and lg.turn_deg is not None and tr.turn_deg is not None:
                c["sure_n"] += 1
                c["sure_cov"] += abs(lr.wrap180(lg.turn_deg - tr.turn_deg)) <= 2.0 * lg.sigma_turn_deg
                if lg.stretch and tr.stretch:
                    c["stretch_cov"] += abs(math.log(lg.stretch / tr.stretch)) <= 2.0 * lg.sigma_log_stretch
        c["runs_misnamed"] += mis_run
        c["runs_false"] += false_run
        f = r["fit"]
        if f is not None:
            c["fit_n"] += 1
            c["fit_cov"] += abs(f.eps - r["eps_true"]) <= 2.0 * f.sigma
            if abs(r["eps_true"]) < 0.01:
                c["fit_null"] += 1
                c["fit_false"] += f.significant
            if abs(r["eps_true"]) >= 0.04:
                c["fit_big"] += 1
                c["fit_found"] += f.significant
    return c


def learning(runs: list[dict]) -> None:
    """What the stored numbers would teach (leg_review learner, all USE_* switches OFF): are they right?"""
    print("\nlearned numbers (per trial):")
    print("| number | cases | trials | median sigma | median abs error | within 2 sigma | false significant |")
    print("|---|---|---|---|---|---|---|")
    fits = [(r["fit"], r["eps_true"]) for r in runs if r["fit"] is not None]
    if fits:
        err = [abs(f.eps - e) for f, e in fits]
        null = [f for f, e in fits if abs(e) < 0.01]
        print(f"| turn-rate error eps | all | {len(fits)} | {np.median([f.sigma for f, _e in fits]):.3f} | "
              f"{np.median(err):.3f} | {pct(sum(abs(f.eps - e) <= 2 * f.sigma for f, e in fits), len(fits))} | "
              f"{pct(sum(f.significant for f in null), len(null))} |")  # fmt: skip
    sp = [r["speed"] for r in runs if r["speed"] is not None and r["case"] in ("clean", "turn", "jumps", "carry")]
    if sp:
        print(f"| walking-speed scale (truth 1.0) | clean / turn / jumps / carry | {len(sp)} | "
              f"{np.median([s[1] for s in sp]):.3f} (log) | {np.median([abs(math.log(s[0])) for s in sp]):.3f} (log) | "
              f"{pct(sum(abs(math.log(s[0])) <= 2 * s[1] for s in sp), len(sp))} | - |")  # fmt: skip
    gp = []
    for r in runs:
        if len(r["carry_turns"]) == 1 and len(r["gaps"]) == 1:
            g = r["gaps"][0]
            gp.append((abs(lr.wrap180(g["turn_deg"] - r["carry_turns"][0])), g["sigma_deg"]))
    if gp:
        print(
            f"| heading lost per carry (deg) | carry / all | {len(gp)} | {np.median([s for _e, s in gp]):.1f} | "
            f"{np.median([e for e, _s in gp]):.1f} | {pct(sum(e <= 2 * s for e, s in gp), len(gp))} | - |"
        )


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100.0 * a / b:.0f} %)" if b else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--first-seed", type=int, default=9000)
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=CASES)
    ap.add_argument("--map", default="test_realm.test_arena")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="override a leg_review constant")
    args = ap.parse_args()
    for kv in args.set:
        name, val = kv.split("=", 1)
        if not hasattr(lr, name):
            raise SystemExit(f"leg_review has no {name}")
        setattr(lr, name, type(getattr(lr, name))(float(val)))
    m = MapRegistry.load().get(args.map)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(
        f"leg review bench: {args.map}, seeds {seeds.start}-{seeds.stop - 1}, PIN_SIGMA_M {lr.PIN_SIGMA_M}"
        f" SIG_K {lr.SIG_K} HEADING_WALK_DEG2_PER_S {lr.HEADING_WALK_DEG2_PER_S} {' '.join(args.set)}"
    )
    head = ("case", "stretches", "false err (runs)", "named prec", "carry rec", "rate rec", "misnamed (runs)",
            "sig cov turn / len", "fit cov", "fit false sig", "fit found", "ms/trial")  # fmt: skip
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    every: list[dict] = []
    for case in args.cases:
        t0 = time.perf_counter()
        runs = [one_run(m, case, s) for s in seeds]
        every += runs
        c = score(runs)
        cost = 1000.0 * float(np.mean([r["cost"] for r in runs]))
        row = (case, str(c["legs"]), f"{pct(c['false_err'], c['clean_n'])} ({c['runs_false']})",
               pct(c["named_ok"], c["named_n"]), pct(c["carry_hit"], c["carry_n"]), pct(c["rate_hit"], c["rate_n"]),
               f"{pct(c['misnamed'], c['noev_n'])} ({c['runs_misnamed']})",
               f"{pct(c['sure_cov'], c['sure_n'])} / {pct(c['stretch_cov'], c['sure_n'])}",
               pct(c["fit_cov"], c["fit_n"]), pct(c["fit_false"], c["fit_null"]), pct(c["fit_found"], c["fit_big"]),
               f"{cost:.1f}")  # fmt: skip
        print("| " + " | ".join(row) + " |", flush=True)
        print(f"  ({case}: {time.perf_counter() - t0:.0f} s)", file=sys.stderr, flush=True)
    learning(every)
    causes: dict[str, int] = {}
    for r in every:
        for lg in r["legs"]:
            causes[lg.cause] = causes.get(lg.cause, 0) + 1
    print("causes over all cases:", dict(sorted(causes.items(), key=lambda kv: -kv[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
