"""Benchmark: AUTOMATIC placement of a finished trial - how often is a trial placed, and how often WRONGLY?

    uv run python tools/bench_placement.py                  # 3 outline maps x 20 seeds, whole trials, all realism
    uv run python tools/bench_placement.py --seeds 5 --maps azarov_like_structures

Round 6 (docs/LOCALIZATION.md). Each seed plays one whole simulated trial (generators, a carry at --carry-at,
an exit gate at the end, every realism switch unless --clean) on a map whose outline (+ structures) is all the
app knows, with a turn rate off by N(0, --turn-sigma) that the app is told about. The trial is batch-aligned
like the map_layout learner does and judged by two rules:
  * old: the learner's self-placement since round 2 (layout_learning: batch conf >= ALIGN_MIN_CONF);
  * strict: layout_learning.auto_place (AUTO_PLACE, built and OFF) - top start-pose family >= AUTO_MIN_MASS
    and >= AUTO_MIN_RATIO x the runner-up under the learned AND a wide turn-rate prior, the same family under
    both, placed generator stops consistent with what generators are.
A placement is FALSE when its start pose is > 10 m or > 30 deg from the truth. A false placement makes wrong
spots - the evidence path to a wrong LOCKED on the next trials - so it must stay ~0."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from bench_global import DPC, app_map, truth_maps  # noqa: E402
from deadbymapper.localization.layout_learning import ALIGN_MIN_CONF, auto_place  # noqa: E402
from deadbymapper.localization.occupancy import Occupancy  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario  # noqa: E402

FALSE_M = 10.0
FALSE_DEG = 30.0


def wrong(x0: float, y0: float, psi: float, truth0: tuple[float, float, float, float]) -> bool:
    _t, x, y, h = truth0
    return math.hypot(x0 - x, y0 - y) > FALSE_M or abs((psi - h + 180.0) % 360.0 - 180.0) > FALSE_DEG


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--carry-at", type=float, default=120.0)
    ap.add_argument("--turn-sigma", type=float, default=0.07, help="believed deg/count off by N(0, s), told s")
    ap.add_argument("--clean", action="store_true", help="no simulator realism switches")
    args = ap.parse_args()
    truths = truth_maps()
    names = args.maps or list(truths)
    realism = None if args.clean else Realism.from_names([])
    print(
        f"seeds={args.seeds} duration={args.duration:.0f}s carry_at={args.carry_at} turn N(0,{args.turn_sigma:.0%}) "
        f"told, realism={'off' if args.clean else 'all'}; FALSE = start pose > {FALSE_M:.0f} m or > {FALSE_DEG:.0f} deg"
    )
    print(
        "| map | old rule (conf >= 0.75): placed / FALSE | strict rule: placed / FALSE | strict: why not (top 3) "
        "| s / trial |"
    )
    print("|---|---|---|---|---|")
    for name in names:
        truth = truths[name]
        m = app_map(truth, 0)
        occ = Occupancy.from_map(m)
        assert occ is not None
        old_n = old_bad = new_n = new_bad = 0
        why: dict[str, int] = {}
        t0 = time.perf_counter()
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            s = args.turn_sigma
            e_yaw = float(np.clip(np.random.default_rng(seed + 77).normal(0.0, s), -2.5 * s, 2.5 * s))
            plan = TrialPlan(duration_s=args.duration, carry_at_s=args.carry_at, end_at_gate=True)
            kw = {"realism": realism} if realism is not None else {}
            res = run_trial_scenario(truth, seed=seed, plan=plan, deg_per_count_true=DPC, emit_preamble=False, **kw)
            tr = track_from_sim(res, DPC * (1 + e_yaw), f"sim#{seed}", k_sigma=s)
            assert tr.data is not None
            v = auto_place(occ, tr.data)
            if v.learned is not None and v.learned[3] >= ALIGN_MIN_CONF:
                old_n += 1
                old_bad += wrong(v.learned[0], v.learned[1], v.learned[2], res.truth[0])
            if v.placed:
                new_n += 1
                new_bad += wrong(v.x0, v.y0, v.psi, res.truth[0])
            else:
                key = v.reason.split(":")[0] + (": " + v.reason.split(":")[1].split()[0] if ":" in v.reason else "")
                why[key] = why.get(key, 0) + 1
        dt = (time.perf_counter() - t0) / max(args.seeds, 1)
        top = ", ".join(f"{k} {n}" for k, n in sorted(why.items(), key=lambda kv: -kv[1])[:3])
        print(
            f"| {name} | {old_n}/{args.seeds} / **{old_bad}** | {new_n}/{args.seeds} / **{new_bad}** | {top} "
            f"| {dt:.0f} |",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
