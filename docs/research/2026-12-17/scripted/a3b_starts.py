"""A3b: do trials of one map start at the same place? The owner's placed trials give the start in metres (MEASURED).

    uv run python a3b_starts.py

The start = the solved route's first sample (the character stands still through the intro). For maps with >= 2 placed
trials: the distance between every two starts; CONTROL: a start against a point drawn uniformly inside the same outline
(2000 draws). Also the rigid placement's start (the player's (x0, y0)), to see how much the keyframe solve moves it.
"""

from __future__ import annotations

import itertools
import sys

import common
import cv2
import numpy as np
import placed


def main() -> int:
    pt = placed.placed_trials()
    by: dict[str, list] = {}
    for p in pt.values():
        by.setdefault(p.map_id, []).append(p)
    rows, same, ctrl = [], [], []
    rng = np.random.default_rng(0)
    for mid, ps in sorted(by.items()):
        for p in ps:
            rows.append([p.key, mid[:30], round(float(p.x[0]), 1), round(float(p.y[0]), 1),
                         round(float(p.rigid[0]), 1), round(float(p.rigid[1]), 1), len(p.anchors)])  # fmt: skip
        if len(ps) < 2:
            continue
        poly = ps[0].outline
        lo, hi = poly.min(0), poly.max(0)
        pts = rng.uniform(lo, hi, (20000, 2))
        cnt = poly.astype(np.float32).reshape(-1, 1, 2)
        inside = np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0 for x, y in pts])
        pts = pts[inside][:2000]
        for a, b in itertools.combinations(ps, 2):
            d = float(np.hypot(a.x[0] - b.x[0], a.y[0] - b.y[0]))
            same.append((mid, a.key, b.key, d))
        for p in ps:
            ctrl.extend(np.hypot(pts[:, 0] - p.x[0], pts[:, 1] - p.y[0]).tolist())
    print(common.md_table(["trial", "map", "start x", "start y", "rigid x0", "rigid y0", "player points"], rows))
    print()
    print(
        common.md_table(
            ["map", "trial A", "trial B", "start distance m"], [[m[:30], a, b, round(d, 1)] for m, a, b, d in same]
        )
    )
    ds = np.array([d for *_, d in same])
    c = np.array(ctrl)
    if len(ds):
        print(f"\nsame-map start pairs: n {len(ds)}, median {np.median(ds):.1f} m, within 10 m {np.mean(ds < 10):.2f}, "
              f"within 20 m {np.mean(ds < 20):.2f}; CONTROL uniform in outline: median {np.median(c):.1f} m, "
              f"within 10 m {np.mean(c < 10):.3f}, within 20 m {np.mean(c < 20):.3f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
