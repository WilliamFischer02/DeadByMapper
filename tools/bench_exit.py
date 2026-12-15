"""Benchmark: the EXIT TAIL (round 7) - an escape walks through the outer wall.

    uv run python tools/bench_exit.py                       # 3 outline maps x 20 seeds (7000..), escape + false case
    uv run python tools/bench_exit.py --seeds 5 --maps test_arena_nolm --no-offline

Each seed plays two simulated trials on a map whose outline (+ structures) is all the app knows (every realism
switch, the owner's marks only, a carry at --carry-at), each replayed with the exit tail ON and OFF
(``exit_tail.EXIT_TAIL_ON``; the same events):
  * escape: the gates get power when the last generator is done, the player opens the nearest gate and runs
    --escape metres OUT through the outer wall, then ESCAPED;
  * false: the gates get power at --power-at s (long before the end), there is NO escape - the route never leaves
    the map, so every placement whose route does is wrong, and the tail lets it off the hook;
  * back: like escape, but after --escape metres out the player turns round and walks back in (no escape);
  * f10: an F10 at a gate switch at --power-at s while the HUD counter still reads generators to do, and the
    gates never get power, no escape: the F10 must not open the outer wall (the row must equal the tail OFF).
Counts are per RUN next to the samples (samples of one run are not independent).
Live rows (the localizer): FALSE-LOCKED samples (> 5 m), dot samples > 20 m wrong, the pose published while the
truth is past the wall (held at the wall / dropped), the error of the LAST published pose. Errors are measured
against the truth held to the map (the nearest walkable point within EXIT_TAIL_M): past the wall the honest dot
is AT the wall.
Offline rows (the map_layout learner's batch alignment, ``layout_learning.batch_trial``): is the top placement
the true one (start pose within 10 m / 30 deg), and how often a placement is CONFIDENT (conf >= ALIGN_MIN_CONF)
and wrong - the evidence path to wrong learned spots."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from bench_global import DPC, _preamble_for, app_map, truth_maps  # noqa: E402
from deadbymapper.core.bus import EventBus  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import PoseEstimate, PoseStatus  # noqa: E402
from deadbymapper.localization import exit_tail  # noqa: E402
from deadbymapper.localization.layout_learning import ALIGN_MIN_CONF, batch_trial  # noqa: E402
from deadbymapper.localization.localizer import Localizer  # noqa: E402
from deadbymapper.localization.occupancy import Occupancy  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

FALSE_M = 10.0
FALSE_DEG = 30.0


def wrong_start(x0: float, y0: float, psi: float, truth0: tuple[float, float, float, float]) -> bool:
    _t, x, y, h = truth0
    return math.hypot(x0 - x, y0 - y) > FALSE_M or abs((psi - h + 180.0) % 360.0 - 180.0) > FALSE_DEG


def live(m, res, seed: int, occ: Occupancy, e_yaw: float) -> dict[str, float]:
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=DPC * (1 + e_yaw), n_particles=5000, seed=seed)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    t0 = time.perf_counter()
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        bus.publish(e)
    wall_s = time.perf_counter() - t0
    truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
    held: dict[int, tuple[float, float, bool]] = {}  # truth held to the map; past the wall?

    def on_map(key: int) -> tuple[float, float, bool] | None:
        if key not in truth:
            return None
        if key not in held:
            x, y = truth[key]
            if occ.is_walkable_pt(x, y):
                held[key] = (x, y, False)
            else:
                spot = occ.nearest_walkable(x, y, exit_tail.EXIT_TAIL_M + 1.0)
                past = spot is not None and occ.nearest_walkable(x, y, 1.5) is None
                held[key] = (spot[0], spot[1], past) if spot is not None else (x, y, past)
        return held[key]

    out = {"false_locked": 0, "locked": 0, "dot": 0, "dot20": 0, "tail_pub": 0, "tail_held": 0, "tail_drop": 0}
    last_err = float("nan")
    for p in poses:
        q = on_map(round(p.ts_ns / 1e9 * 60))
        if q is None:
            continue
        if q[2]:  # the truth is past the outer wall
            if p.relative:
                out["tail_drop"] += 1
            else:
                out["tail_pub"] += 1
                out["tail_held"] += occ.is_walkable_pt(p.x, p.y)
        if p.relative:
            continue
        err = math.hypot(p.x - q[0], p.y - q[1])
        last_err = err
        if p.status == PoseStatus.LOCKED:
            out["locked"] += 1
            out["false_locked"] += err > 5.0
        if (p.display or "dot") == "dot":
            out["dot"] += 1
            out["dot20"] += err > 20.0
    out["last_err"] = last_err
    out["bus_errors"] = bus.error_count
    out["ms_tick"] = 1000.0 * wall_s / max(1, sum(1 for e in res.events if type(e).__name__ == "Tick"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=7000)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--duration", type=float, default=240.0)
    ap.add_argument("--carry-at", type=float, default=160.0)
    ap.add_argument("--escape", type=float, default=15.0, help="metres run past the outer wall")
    ap.add_argument("--power-at", type=float, default=60.0, help="false case: the gates get power this early")
    ap.add_argument("--turn-sigma", type=float, default=0.03)
    ap.add_argument("--cases", nargs="*", default=["escape", "false", "back"])
    ap.add_argument("--no-offline", action="store_true")
    args = ap.parse_args()
    truths = truth_maps()
    names = args.maps or list(truths)
    realism = Realism.from_names([])
    print(
        f"seeds={args.first_seed}..{args.first_seed + args.seeds - 1} duration={args.duration:.0f}s "
        f"carry_at={args.carry_at} escape={args.escape} m power_at(false)={args.power_at} s "
        f"EXIT_TAIL_M={exit_tail.EXIT_TAIL_M} (ASSUMPTION)"
    )
    print(
        "| map | case | tail | FALSE-LOCKED / LOCKED samples | dot > 20 m wrong / dot samples | truth past the wall: "
        "published (at the wall) / dropped | last pose error median [p90] | offline: top placement true | offline: "
        "confident & FALSE | ms/tick |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        truth = truths[name]
        m = app_map(truth, 0)
        occ = Occupancy.from_map(m)
        assert occ is not None
        for case in args.cases:
            rows: dict[bool, list[dict[str, float]]] = {True: [], False: []}
            for seed in range(args.first_seed, args.first_seed + args.seeds):
                rng = np.random.default_rng(seed + 77)
                e_yaw = float(np.clip(rng.normal(0.0, args.turn_sigma), -2.5 * args.turn_sigma, 2.5 * args.turn_sigma))
                plan = TrialPlan(
                    duration_s=args.duration, carry_at_s=args.carry_at, end_at_gate=True, marks=True, perceive=False,
                    power_cue=case in ("escape", "back"), power_at_s=args.power_at if case == "false" else None,
                    escape_m=args.escape if case in ("escape", "back") else None, escape_back=case == "back",
                    counter=case == "f10", counter_zero=case != "f10",
                    gate_at_s=args.power_at if case == "f10" else None,
                )  # fmt: skip
                if case in ("false", "f10"):
                    plan.end_at_gate = False
                res = run_trial_scenario(
                    truth, seed=seed, plan=plan, deg_per_count_true=DPC, emit_preamble=False, realism=realism
                )
                res.events[:0] = _preamble_for(m)
                tr = None if args.no_offline else track_from_sim(res, DPC * (1 + e_yaw), f"sim#{seed}", k_sigma=0.05)
                for on in (True, False):
                    exit_tail.EXIT_TAIL_ON = on
                    r = live(m, res, seed, occ, e_yaw)
                    if tr is not None and tr.data is not None:
                        out = batch_trial(occ, tr.data)
                        if out is not None:
                            item, _ = out
                            bad = wrong_start(item["x0"], item["y0"], item["psi"], res.truth[0])
                            r["off_true"] = float(not bad)
                            r["off_conf_false"] = float(bad and item["conf"] >= ALIGN_MIN_CONF)
                    rows[on].append(r)
            exit_tail.EXIT_TAIL_ON = True
            for on in (True, False):
                rs = rows[on]
                s = {k: sum(r.get(k, 0.0) for r in rs) for k in rs[0]}
                runs_fl = f"{sum(1 for r in rs if r['false_locked'])}/{sum(1 for r in rs if r['locked'])}"
                runs_d20 = f"{sum(1 for r in rs if r['dot20'])}/{sum(1 for r in rs if r['dot'])}"
                runs_drop = sum(1 for r in rs if r["tail_drop"])
                errs = np.array([r["last_err"] for r in rs if not math.isnan(r["last_err"])])
                med = f"{np.median(errs):.1f} [{np.percentile(errs, 90):.1f}] m" if errs.size else "-"
                off = "-" if args.no_offline else f"{int(sum(r.get('off_true', 0) for r in rs))}/{len(rs)}"
                offf = "-" if args.no_offline else f"**{int(sum(r.get('off_conf_false', 0) for r in rs))}**"
                print(
                    f"| {name} | {case} | {'on' if on else 'off'} | **{int(s['false_locked'])}** / {int(s['locked'])} "
                    f"(runs **{runs_fl}**) | {int(s['dot20'])} / {int(s['dot'])} (runs {runs_d20}) "
                    f"| {int(s['tail_pub'])} ({int(s['tail_held'])}) / {int(s['tail_drop'])} (runs {runs_drop}) "
                    f"| {med} | {off} | {offf} | {s['ms_tick'] / len(rs):.2f} |",
                    flush=True,
                )
                if s["bus_errors"]:
                    print(f"  !! {int(s['bus_errors'])} bus handler errors", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
