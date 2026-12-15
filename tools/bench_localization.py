"""Localization benchmark over many simulator seeds - THE yardstick for localizer changes.

    uv run python tools/bench_localization.py                 # 50 seeds, 4 generator visits
    uv run python tools/bench_localization.py --seeds 60 --visits 5 --dpc-error 0.03

Reports, per landmark fix k: success rate (error < 3 m at the moment of fix k), plus final-error
median/p90, time-to-first-LOCKED, FALSE-LOCKED rate (status LOCKED while error > 5 m - must stay
~0: a confidently wrong dot is the worst failure for a glance UI) and ms per tick.
Paste the before/after table into your report whenever you touch localization/.

Round 4: what the pane SHOWED (bench_global.display_metrics): display jumps per run, "dot shown while > 20 m
wrong", AREA covers truth, first DOT; ``--realism [switch ...]`` adds the simulator's realism switches
(heading jumps, turn-rate offset, count bursts, obstacles, speed bursts; this scenario has no carry).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.core.bus import EventBus  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import InteractionObserved, PoseEstimate, PoseStatus, Tick  # noqa: E402
from deadbymapper.localization.localizer import Localizer  # noqa: E402
from deadbymapper.sim.simulator import REALISM_SWITCHES, Realism, run_gen_scenario  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from bench_global import apply_gov_overrides, display_metrics  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402


def binom_ci(k: int, n: int, alpha: float = 0.05) -> str:
    """Exact (Clopper-Pearson) interval of a rate of RUNS (samples of one run are not independent)."""
    if n == 0:
        return "-"

    def tail(p: float, ge: bool) -> float:
        rng = range(k, n + 1) if ge else range(k + 1)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in rng)

    lo, hi = 0.0, 1.0
    if k > 0:
        a, b = 0.0, k / n
        for _ in range(50):
            m = (a + b) / 2
            a, b = (a, m) if tail(m, True) > alpha / 2 else (m, b)
        lo = a
    if k < n:
        a, b = k / n, 1.0
        for _ in range(50):
            m = (a + b) / 2
            a, b = (m, b) if tail(m, False) > alpha / 2 else (a, m)
        hi = b
    return f"{100 * lo:.1f}-{100 * hi:.1f} %"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="test_realm.test_arena")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--visits", type=int, default=4)
    ap.add_argument("--particles", type=int, default=5000)
    ap.add_argument("--dpc-error", type=float, default=0.015, help="relative mouse-calibration error")
    ap.add_argument("--realism", nargs="*", default=None, choices=sorted(REALISM_SWITCHES))
    ap.add_argument("--gov", nargs="*", default=[], metavar="NAME=VALUE", help="see bench_global.py --gov")
    args = ap.parse_args()
    apply_gov_overrides(args.gov)
    realism = Realism.from_names(args.realism) if args.realism is not None else None

    reg = MapRegistry.load()
    m = reg.get(args.map)
    dpc = 0.05
    ok = np.zeros(args.visits)
    seen = np.zeros(args.visits)
    finals: list[float] = []
    lock_times: list[float] = []
    ticks = false_locked = locked_samples = 0
    runs_locked = runs_wrong_locked = 0
    t_cost = 0.0
    disp = []
    pub_ms: list[float] = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        res = run_gen_scenario(m, n_visits=args.visits, seed=seed, deg_per_count_true=dpc, realism=realism)
        clock = ManualClock()
        bus = EventBus(synchronous=True)
        loc = Localizer(clock, reg, deg_per_count=dpc * (1 + args.dpc_error), n_particles=args.particles, seed=seed)
        loc.attach(bus)
        truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
        poses: list[PoseEstimate] = []
        bus.subscribe(PoseEstimate, poses.append)
        fix = 0
        t0 = time.perf_counter()
        for e in res.events:
            clock.set_ns(max(clock.now_ns(), e.ts_ns))
            bus.publish(e)
            if isinstance(e, Tick):
                ticks += 1
            if isinstance(e, InteractionObserved) and e.active:
                p = loc.current_pose()
                tx, ty = truth[round(clock.now_ns() / 1e9 * 60)]
                if fix < args.visits:
                    seen[fix] += 1
                    ok[fix] += math.hypot(p.x - tx, p.y - ty) < 3.0
                fix += 1
        t_cost += time.perf_counter() - t0
        first_lock = None
        run_wrong = False
        for p in poses:
            key = round(p.ts_ns / 1e9 * 60)
            if key not in truth:
                continue
            err = math.hypot(p.x - truth[key][0], p.y - truth[key][1])
            if p.status == PoseStatus.LOCKED:
                locked_samples += 1
                false_locked += err > 5.0
                run_wrong |= err > 5.0
                if first_lock is None:
                    first_lock = p.ts_ns / 1e9
        if first_lock is not None:
            lock_times.append(first_lock)
            runs_locked += 1
            runs_wrong_locked += run_wrong
        first_gen = res.interaction_times[0] if res.interaction_times else None
        disp.append(display_metrics(poses, truth, first_gen_t=first_gen, loc=loc, realism_log=res.realism_log))
        pub_ms += list(getattr(loc, "publish_ms", []) or [])
        last = poses[-1]
        tx, ty = res.truth[-1][1], res.truth[-1][2]
        finals.append(math.hypot(last.x - tx, last.y - ty))

    print(
        f"map={args.map} seeds={args.seeds} visits={args.visits} particles={args.particles} "
        f"dpc_error={args.dpc_error:+.1%} realism={realism}"
    )
    for k in range(args.visits):
        print(f"  after fix {k + 1}: {ok[k] / max(seen[k], 1):6.1%} within 3 m  (n={int(seen[k])})")
    f = np.array(finals)
    print(f"  final error: median {np.median(f):.2f} m, p90 {np.percentile(f, 90):.2f} m, max {f.max():.2f} m")
    if lock_times:
        print(f"  first LOCKED at: median {np.median(lock_times):.0f} s ({len(lock_times)}/{args.seeds} runs locked)")
    print(
        f"  FALSE-LOCKED: {false_locked / max(locked_samples, 1):.2%} of LOCKED samples had error > 5 m; RUNS: "
        f"{runs_wrong_locked}/{runs_locked} locked runs ever > 5 m wrong while LOCKED "
        f"(95 % {binom_ci(runs_wrong_locked, runs_locked)})"
    )
    print(f"  cost: {1000 * t_cost / max(ticks, 1):.2f} ms per 60 Hz tick")
    dot_n = sum(d.dot_n for d in disp)
    wrong = sum(d.dot_wrong20 for d in disp)
    area_n = sum(d.area_n for d in disp)
    cover = sum(d.area_cover for d in disp)
    jumps = [d.jumps for d in disp]
    t_dot = [d.t_dot for d in disp if d.t_dot is not None]
    dot_runs = sum(1 for d in disp if d.dot_n)
    wrong_runs = sum(1 for d in disp if d.dot_wrong20)
    print(
        f"  dot RUNS: {dot_runs}/{args.seeds} runs showed a dot; {wrong_runs}/{dot_runs} of them a dot > 20 m wrong "
        f"(95 % {binom_ci(wrong_runs, dot_runs)})"
    )
    print(
        f"  display: jumps/run {np.mean(jumps):.2f} (max {max(jumps)}), dot shown while > 20 m wrong "
        f"{100 * wrong / max(dot_n, 1):.2f} % ({wrong}/{dot_n}), AREA covers truth "
        f"{f'{100 * cover / area_n:.0f} %' if area_n else '-'} ({area_n} samples), first DOT median "
        f"{np.median(t_dot) if t_dot else float('nan'):.0f} s ({len(t_dot)}/{args.seeds})"
    )
    gr = [d.granted for d in disp if d.granted is not None]
    if gr:
        print(f"  switches granted / withheld: {sum(gr)} / {sum(d.withheld or 0 for d in disp)}")
    if pub_ms:
        a = np.array(pub_ms)
        print(f"  governor: {a.mean():.3f} ms mean / {np.percentile(a, 99):.2f} ms p99 per publish")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
