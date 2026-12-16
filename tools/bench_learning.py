"""Benchmark: learning a map's generator spots from play, then locating faster because of it.

    uv run python tools/bench_learning.py                          # placed 0 / 1 / 2, N = 0 3 6 10 16
    uv run python tools/bench_learning.py --placed 0 --ns 0 6 16 --eval-seeds 20

The app starts with the Test Arena's OUTLINE and solid structures only (generators unknown).
N simulated trials (each: spawn, visit 4 of the 7 spawned generators, repair, +-1 % yaw / speed error)
are turned into track evidence exactly like recordings and learned with the same engine as the live
``map_layout`` learner (localization/layout_learning.py: whole-trial batch alignment, leave-one-out
spots, spot confirmation, loop-checked joint alignment). The first ``placed`` trials carry the
player's after-trial alignment label (dragged onto the map once, outside the match); the others are
aligned AUTOMATICALLY (``--placed 0`` = no manual step at all). Reported per (placed, N):
  * trials placed automatically (conf >= 0.75) and how many of those are right (< 5 m, < 10 deg);
  * learned spots (seen in >= 2 trials) that match a true generator within 4 m / wrong ones / error;
  * with ``--pins``: every generator stop of a placed trial was moved to where the player thinks it was
    (the truth + N(0, 3 m) per axis), and ``--wrong-pins`` of them per placed trial to a spot 12-30 m off;
  * on held-out fresh trials with the learned spots merged into the map: settled within 5 m, LOCKED,
    FALSE-LOCKED. N = 0 is the outline-only (global) path.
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
from deadbymapper.localization.layout_learning import (  # noqa: E402
    ALIGN_MIN_CONF,
    candidates_to_json,
    learn_layout,
    merge_learned,
)
from deadbymapper.localization.route_bend import Pin  # noqa: E402
from deadbymapper.sim.learning_sim import track_from_sim  # noqa: E402
from deadbymapper.sim.maps import strip_landmarks  # noqa: E402
from deadbymapper.sim.simulator import run_gen_scenario  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DPC = 0.05


def make_tracks(truth_map, n: int, first_seed: int, err: float):
    out = []
    for seed in range(first_seed, first_seed + n):
        rng = np.random.default_rng(seed)
        e_yaw, e_speed = rng.uniform(-err, err, 2)
        res = run_gen_scenario(truth_map, n_visits=4, seed=seed, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed))
        out.append((res, rng, e_yaw))
    return out


def moved_generators(tr, res, rng, wrong: int) -> tuple[Pin, ...]:
    """The player's word for each generator stop of a placed trial: near the truth, ``wrong`` of them far off."""
    truth = np.asarray(res.truth, dtype=float)
    t = (truth[:, 0] - truth[0, 0]) / (1e9 if truth[-1, 0] > 1e6 else 1.0)
    gens = [float(s["t0_s"]) for s in tr.data.stops if s["what"] == "generator"]
    off = set(rng.permutation(len(gens))[:wrong].tolist())
    out = []
    for k, t0 in enumerate(gens):
        x, y = float(np.interp(t0, t, truth[:, 1])), float(np.interp(t0, t, truth[:, 2]))
        if k in off:
            a, d = rng.uniform(0, 2 * math.pi), rng.uniform(12.0, 30.0)
            x, y = x + d * math.cos(a), y + d * math.sin(a)
        else:
            x, y = x + rng.normal(0, 3.0), y + rng.normal(0, 3.0)
        out.append(Pin(t0, "generator", float(x), float(y)))
    return tuple(out)


def learn(app_map, sims, placed: int, pins: bool = False, wrong: int = 0):
    tracks = []
    truths = {}
    for i, (res, _rng, e_yaw) in enumerate(sims):
        key = f"sim#{i}"
        tr = track_from_sim(
            res, DPC * (1 + e_yaw), key, placed_by_player=np.random.default_rng(i) if i < placed else None, k_sigma=0.03
        )
        if pins and i < placed:
            tr.data.pins = moved_generators(tr, res, np.random.default_rng(700 + i), wrong)
        tracks.append(tr)
        truths[key] = res.truth[0]
    return learn_layout(app_map, tracks), truths


def auto_quality(res, truths, placed: int) -> tuple[int, int]:
    n = good = 0
    for key, al in res.alignments.items():
        if al.source == "manual" or al.conf < ALIGN_MIN_CONF:
            continue
        n += 1
        _t, x, y, h = truths[key]
        if math.hypot(al.x0 - x, al.y0 - y) < 5.0 and abs((al.psi - h + 180.0) % 360.0 - 180.0) < 10.0:
            good += 1
    return n, good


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
    ap.add_argument("--ns", type=int, nargs="*", default=[0, 3, 6, 10, 16])
    ap.add_argument("--eval-seeds", type=int, default=10)
    ap.add_argument("--err", type=float, default=0.01, help="yaw/speed error (0.01 = settled mouse calibration)")
    ap.add_argument("--placed", type=int, nargs="*", default=[0, 1, 2], help="trials the player placed afterwards")
    ap.add_argument("--pins", action="store_true", help="placed trials have every generator moved by hand")
    ap.add_argument("--wrong-pins", type=int, default=0, help="... this many of them per trial far off")
    ap.add_argument("--eval-from", type=int, default=9000, help="first seed of the held-out trials")
    args = ap.parse_args()
    truth = MapRegistry.load().get("test_realm.test_arena")
    app_map = strip_landmarks(truth)
    eval_seeds = range(args.eval_from, args.eval_from + args.eval_seeds)
    print(f"Test Arena, generators unknown to the app; {args.eval_seeds} held-out trials; dr error <= +-{args.err:.1%}")
    print(
        "| placed by the player | learning trials N | placed automatically (right) "
        "| learned spots (>= 2 trials): correct / wrong (of 13) | median spot error "
        "| settled within 5 m | LOCKED | median time to LOCKED | FALSE-LOCKED |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    sims_all = make_tracks(truth, max(args.ns), 5000, args.err)
    base_runs: list[RunMetrics] | None = None
    for placed in args.placed:
        for n in args.ns:
            if n == 0:
                if base_runs is None:
                    base_runs = evaluate(truth, app_map, eval_seeds, args.err)
                runs, good, bad, err_m, auto, auto_ok = base_runs, 0, 0, float("nan"), 0, 0
            else:
                res, truths = learn(app_map, sims_all[:n], min(placed, n), args.pins, args.wrong_pins)
                good, bad, err_m = score(res.candidates, truth)
                auto, auto_ok = auto_quality(res, truths, placed)
                learned = merge_learned(app_map, candidates_to_json(res.candidates))
                eval_map = learned.model_copy(update={"id": f"{app_map.id}_p{placed}_n{n}"})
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
                f"| {min(placed, n)} | {n} | {auto} ({auto_ok}) | {good} / {bad} | {err_s} | {settle} | {len(tl)}/{k} "
                f"| {lock_t} | {false / max(locked, 1):.2%} |",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
