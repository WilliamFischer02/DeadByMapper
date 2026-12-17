"""Offline: confirmed generator spots per placed route WITH POINTS (keyframes), by simulation - the numbers behind
``learning/forecast.py`` ``POINTS_PACE_*`` (docs/LEARNING.md "Forecast").

Per trial 7 generators stand on 7 of a pool of N places (100 x 100 m, places >= 12 m apart); the player visits
``--visits`` of them; each visit is placed with a radial error drawn log-normally (median 5 m, p90 12 or 20 m - the
truth ledger, docs/research/2026-12-16/truth.md). The REAL learner clustering (``layout_learning.cluster_stops``,
radius 5 m) groups the stops; a spot counts as readiness does (2 trials: 0.6, 3+: 1.0). A spot is RIGHT when its
centre lies within 5 m of a true place not already claimed by a heavier spot; the rest is WRONG.

    uv run python tools/forecast_pace.py [--seeds 60] [--visits 4]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402

import numpy as np  # noqa: E402

from deadbymapper.learning.readiness import spot_weight  # noqa: E402
from deadbymapper.localization.layout_learning import CLUSTER_RADIUS_M, cluster_stops  # noqa: E402

KS = (1, 2, 3, 5, 8, 12)


def places(rng: np.random.Generator, n: int, size: float = 100.0, gap: float = 12.0) -> np.ndarray:
    out: list[tuple[float, float]] = []
    while len(out) < n:
        p = rng.uniform(0, size, 2)
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= gap * gap for q in out):
            out.append((float(p[0]), float(p[1])))
    return np.array(out)


def run(n_pool: int, p90: float, seeds: int, visits: int) -> dict[int, tuple[float, float]]:
    sig = np.log(p90 / 5.0) / 1.2816
    right = {k: [] for k in KS}
    wrong = {k: [] for k in KS}
    for s in range(seeds):
        rng = np.random.default_rng(10_000 * n_pool + int(p90) * 100 + s)
        pool = places(rng, n_pool)
        pts: list[tuple[str, float, float, float, str]] = []
        for t in range(1, max(KS) + 1):
            present = rng.choice(n_pool, 7, replace=False)
            for i in rng.choice(present, visits, replace=False):
                r = 5.0 * np.exp(sig * rng.standard_normal())
                a = rng.uniform(0, 2 * np.pi)
                pts.append(("generator", pool[i, 0] + r * np.cos(a), pool[i, 1] + r * np.sin(a), 1.0, f"t{t}"))
            if t in KS:
                cands = sorted(cluster_stops(pts, CLUSTER_RADIUS_M), key=lambda c: -c.weight)
                claimed: set[int] = set()
                rr = ww = 0.0
                for c in cands:
                    w = spot_weight(int(c.trials))  # trials whose stop is sure: what map_layout stores
                    if w <= 0:
                        continue
                    d = np.hypot(pool[:, 0] - c.x, pool[:, 1] - c.y)
                    j = int(np.argmin(d))
                    if d[j] <= 5.0 and j not in claimed:
                        claimed.add(j)
                        rr += w
                    else:
                        ww += w
                right[t].append(rr)
                wrong[t].append(ww)
    return {k: (float(np.mean(right[k])), float(np.mean(wrong[k]))) for k in KS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--visits", type=int, default=4)
    a = ap.parse_args()
    head = " | ".join(f"k {k}: right / wrong" for k in KS)
    print(f"| pool | p90 | {head} | right per route after the first (k 8) |")
    for n in (14, 24, 40):
        for p90 in (12.0, 20.0):
            res = run(n, p90, a.seeds, a.visits)
            cells = " | ".join(f"{res[k][0]:.1f} / {res[k][1]:.1f}" for k in KS)
            print(f"| {n} | {p90:.0f} m | {cells} | {res[8][0] / 7:.2f} |")


if __name__ == "__main__":
    main()
