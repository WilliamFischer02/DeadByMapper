"""Benchmark: learning a map's generator spots from play, then locating faster because of it.

    uv run python tools/bench_learning.py                  # Test Arena, N = 0 1 2 4 8 16 learning trials
    uv run python tools/bench_learning.py --ns 0 4 16 --eval-seeds 20

The app starts with the Test Arena's OUTLINE and solid structures only (generators unknown).
N simulated trials (each: spawn, visit 4 generators, repair, with yaw / speed error) are turned into
track evidence exactly like recordings, aligned to the map and clustered (localization/
layout_learning.py). The first ``--placed`` trials carry an alignment label (the player dragged the
finished route onto the map once, outside the match); the others are aligned automatically against
the outline and the spots learned so far. Reported per N:
  * learned spots (seen in >= 2 trials) that match a true generator within 4 m, wrong spots, error;
  * on held-out fresh trials with the learned spots merged into the map: time to within 5 m, time to
    LOCKED, FALSE-LOCKED. N = 0 is the outline-only (global) path.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from bench_global import RunMetrics, replay  # noqa: E402
from deadbymapper.core.events import MapIdentified, MapSource, MatchState, MatchStateChanged, Role  # noqa: E402
from deadbymapper.localization.layout_learning import candidates_to_json, learn_layout, merge_learned  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.maps import strip_landmarks  # noqa: E402
from deadbymapper.sim.simulator import run_gen_scenario  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DPC = 0.05


def learn(truth_map, app_map, n: int, first_seed: int, err: float, placed: int):
    tracks = []
    for i, seed in enumerate(range(first_seed, first_seed + n)):
        rng = np.random.default_rng(seed)
        e_yaw, e_speed = rng.uniform(-err, err, 2)
        res = run_gen_scenario(truth_map, n_visits=4, seed=seed, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed))
        tracks.append(
            track_from_sim(res, DPC * (1 + e_yaw), f"sim#{seed}", placed_by_player=rng if i < placed else None)
        )
    return learn_layout(app_map, tracks)


def score(cands, truth_map, min_trials: int = 2) -> tuple[int, int, float]:
    true = np.array([g.pos_m for g in truth_map.generators])
    good = bad = 0
    errs = []
    matched: set[int] = set()
    for c in cands:
        if c.kind != "generator" or c.trials < min_trials:
            continue
        d = np.hypot(true[:, 0] - c.x, true[:, 1] - c.y)
        j = int(np.argmin(d))
        if d[j] <= 4.0 and j not in matched:
            good += 1
            matched.add(j)
            errs.append(float(d[j]))
        else:
            bad += 1
    return good, bad, float(np.median(errs)) if errs else float("nan")


def evaluate(truth_map, eval_map, seeds: range, err: float) -> list[RunMetrics]:
    runs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        e_yaw, e_speed = rng.uniform(-err, err, 2)
        res = run_gen_scenario(
            truth_map, n_visits=4, seed=seed, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed), emit_preamble=False
        )
        # the preamble must name the APP's map (with learned spots), not the truth map
        res.events[:0] = [
            MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
            MapIdentified(ts_ns=0, map_id=eval_map.id, confidence=1.0, source=MapSource.DEMO),
        ]
        runs.append(replay(eval_map, res, seed=seed, dpc_believed=DPC * (1 + e_yaw)))
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="*", default=[0, 1, 2, 4, 8, 16])
    ap.add_argument("--eval-seeds", type=int, default=15)
    ap.add_argument("--err", type=float, default=0.01, help="yaw/speed error (0.01 = settled mouse calibration)")
    ap.add_argument("--placed", type=int, default=2, help="trials the player placed on the map afterwards")
    args = ap.parse_args()
    truth = MapRegistry.load().get("test_realm.test_arena")
    app_map = strip_landmarks(truth)
    eval_seeds = range(9000, 9000 + args.eval_seeds)
    print(
        f"Test Arena, generators unknown to the app; first {args.placed} learning trials placed on the map by the "
        f"player, the rest automatic; {args.eval_seeds} held-out trials; dr error <= +-{args.err:.1%}"
    )
    print(
        "| learning trials N | learned spots (>= 2 trials): correct / wrong (of 13) | median spot error "
        "| settled within 5 m | LOCKED | median time to LOCKED | FALSE-LOCKED |"
    )
    print("|---|---|---|---|---|---|---|")
    for n in args.ns:
        if n == 0:
            eval_map, good, bad, err_m = app_map, 0, 0, float("nan")
        else:
            res = learn(truth, app_map, n, 5000, args.err, args.placed)
            good, bad, err_m = score(res.candidates, truth)
            learned = merge_learned(app_map, candidates_to_json(res.candidates))
            eval_map = learned.model_copy(update={"id": f"{app_map.id}_n{n}"})
        runs = evaluate(truth, eval_map, eval_seeds, args.err)
        ts = [r.t_settled for r in runs if r.t_settled is not None]
        tl = [r.t_lock for r in runs if r.t_lock is not None]
        locked = sum(r.locked_samples for r in runs)
        false = sum(r.false_locked for r in runs)
        k = len(runs)
        err_s = "-" if math.isnan(err_m) else f"{err_m:.1f} m"
        settle = f"{len(ts)}/{k} (median {np.median(ts):.0f} s)" if ts else f"0/{k}"
        lock_t = f"{np.median(tl):.0f} s" if tl else "-"
        print(
            f"| {n} | {good} / {bad} | {err_s} | {settle} | {len(tl)}/{k} | {lock_t} | {false / max(locked, 1):.2%} |",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
