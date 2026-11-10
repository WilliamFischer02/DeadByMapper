"""Benchmark: global localization from the map OUTLINE alone (no generator / gate knowledge).

    uv run python tools/bench_global.py                       # 3 maps x 20 seeds, 180 s roaming each
    uv run python tools/bench_global.py --seeds 50 --maps azarov_like_structures

Per map: how long (time and metres walked) until the dot is within 5 m of the truth, until LOCKED,
the FALSE-LOCKED rate (LOCKED samples with error > 5 m - must stay ~0; a symmetric outline must
NEVER lock), and cost per 60 Hz tick (mean and p99: the outline grid adds a few ms every 2 m walked).
Realistic dead-reckoning error: deg/count off by up to +-3 %, true speed off by up to +-3 % per seed.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.core.bus import EventBus  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import PoseEstimate, PoseStatus, Tick  # noqa: E402
from deadbymapper.localization.localizer import Localizer  # noqa: E402
from deadbymapper.sim.maps import azarov_like, strip_landmarks  # noqa: E402
from deadbymapper.sim.simulator import SimResult, run_wander_scenario  # noqa: E402
from deadbymapper.world.map_model import MapData  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DPC = 0.05


@dataclass
class RunMetrics:
    t_within5: float | None
    d_within5: float | None
    t_lock: float | None
    d_lock: float | None
    locked_samples: int
    false_locked: int
    final_err: float
    tick_ms: list[float]
    t_settled: float | None = None


def sim_maps() -> dict[str, MapData]:
    reg = MapRegistry.load()
    return {
        "test_arena_nolm": strip_landmarks(reg.get("test_realm.test_arena")),
        "azarov_like": azarov_like(),
        "azarov_like_structures": azarov_like(with_structures=True),
    }


def replay(m: MapData, res: SimResult, *, seed: int, dpc_believed: float, n_particles: int = 5000) -> RunMetrics:
    reg = MapRegistry({m.id: m})
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, reg, deg_per_count=dpc_believed, n_particles=n_particles, seed=seed)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    tick_ms: list[float] = []
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        if isinstance(e, Tick):
            t0 = time.perf_counter()
            bus.publish(e)
            tick_ms.append(1000 * (time.perf_counter() - t0))
        else:
            bus.publish(e)
    truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
    walked = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff([r[1] for r in res.truth]), np.diff([r[2] for r in res.truth])))]
    )
    walked_at = {round(r[0] * 60): w for r, w in zip(res.truth, walked, strict=True)}
    t5 = d5 = tl = dl = None
    locked = false = 0
    err = float("inf")
    ok_t: list[tuple[float, bool]] = []
    for p in poses:
        key = round(p.ts_ns / 1e9 * 60)
        if key not in truth:
            continue
        t = p.ts_ns / 1e9
        if p.relative:  # no map-frame estimate at all
            err = float("inf")
            ok_t.append((t, False))
            continue
        err = math.hypot(p.x - truth[key][0], p.y - truth[key][1])
        ok_t.append((t, err < 5.0))
        if t5 is None and err < 5.0:
            t5, d5 = t, walked_at[key]
        if p.status == PoseStatus.LOCKED:
            locked += 1
            false += err > 5.0
            if tl is None:
                tl, dl = t, walked_at[key]
    return RunMetrics(t5, d5, tl, dl, locked, false, err, tick_ms, _settled(ok_t))


def _settled(ok_t: list[tuple[float, bool]], frac: float = 0.8, min_span_s: float = 10.0) -> float | None:
    """Earliest time from which >= ``frac`` of all later samples are within 5 m (over >= min_span_s)."""
    if not ok_t:
        return None
    oks = np.array([o for _, o in ok_t], dtype=float)
    ts = np.array([t for t, _ in ok_t])
    suffix = np.cumsum(oks[::-1])[::-1] / np.arange(len(oks), 0, -1)
    good = np.flatnonzero((suffix >= frac) & (ts[-1] - ts >= min_span_s) & (oks > 0))
    return float(ts[good[0]]) if good.size else None


def summarize(name: str, runs: list[RunMetrics], seeds: int) -> list[str]:
    def med(v: list[float]) -> str:
        return f"{np.median(v):.0f}" if v else "-"

    t5 = [r.t_within5 for r in runs if r.t_within5 is not None]
    d5 = [r.d_within5 for r in runs if r.d_within5 is not None]
    tl = [r.t_lock for r in runs if r.t_lock is not None]
    dl = [r.d_lock for r in runs if r.d_lock is not None]
    ts = [r.t_settled for r in runs if r.t_settled is not None]
    locked = sum(r.locked_samples for r in runs)
    false = sum(r.false_locked for r in runs)
    ticks = np.concatenate([r.tick_ms for r in runs])
    fin = sum(1 for r in runs if r.final_err < 5.0)
    cost = f"{ticks.mean():.2f} / {np.percentile(ticks, 99):.1f} ms"
    return [
        f"| {name} | {len(t5)}/{seeds}: {med(t5)} s / {med(d5)} m | {len(ts)}/{seeds}: {med(ts)} s "
        f"| {len(tl)}/{seeds}: {med(tl)} s / {med(dl)} m | {false / max(locked, 1):.2%} ({false}/{locked}) "
        f"| {fin}/{seeds} | {cost} |"
    ]


HEADER = [
    "| map | first within 5 m (median t / walked) | settled within 5 m | LOCKED (median t / walked) "
    "| FALSE-LOCKED | within 5 m at the end | ms/tick mean / p99 |",
    "|---|---|---|---|---|---|---|",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--particles", type=int, default=5000)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--err", type=float, default=0.03, help="max |relative| yaw-scale and speed error per seed")
    args = ap.parse_args()
    maps = sim_maps()
    names = args.maps or list(maps)
    print(f"seeds={args.seeds} duration={args.duration:.0f}s particles={args.particles} dr_error<=+-{args.err:.0%}")
    lines = list(HEADER)
    for name in names:
        m = maps[name]
        runs = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            rng = np.random.default_rng(seed)
            e_yaw, e_speed = rng.uniform(-args.err, args.err, 2)
            res = run_wander_scenario(
                m, duration_s=args.duration, seed=seed, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed)
            )
            runs.append(replay(m, res, seed=seed, dpc_believed=DPC * (1 + e_yaw), n_particles=args.particles))
        lines += summarize(name, runs, args.seeds)
        print(lines[-1], flush=True)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
