"""Bench: how the learned mouse turn rate (learning/learners/mouse_yaw.py) behaves on the owner's real
evidence and on synthetic trials. Paste the table in reports (docs/LOCALIZATION.md "Turn rate truth").

Rows
- real: the owner's absolute measurements of 2026-11-09..11 (numbers embedded below, no user folder
  needed): v3 evidence through the v3 combination (weighted median) and through the v4 one, and the v4
  evidence (closures with own camera only, starved route dropped).
- leave-one-out / add-one: the largest change of the learned value when one measurement is removed, or
  when one closure claiming 0.5 % is added ANYWHERE in 0.05..0.20 deg/count.
- synthetic: trials whose closures scatter by `--scatter` around a known truth while claiming 0.5 %:
  how often the truth lies within 1 / 2 sigma (an honest sigma covers ~68 / 95 %), and the worst
  add-one shift.
- carry: a full turn with the killer turning the camera 40 deg in the middle (drawn views): the
  deg/count a closure across the carry reads, and whether v4 (carry excluded) still accepts one.

Usage: uv run python tools/bench_turn_rate.py [--draws 300] [--scatter 0.04]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deadbymapper.learning.learners import mouse_yaw as my
from deadbymapper.localization import yaw_calibration as yc

KEY = "k"
# v3 evidence as stored on 2026-11-11 19:46 (session#trial: closure, closure sigma)
V3_CLOSURES = {
    "2026-11-09_225642#0": (0.10172, 0.007983),  # median of 0.10776 (healthy) and 0.09562 (while hooked)
    "2026-11-10_165507#0": (0.104335, 0.000603),
    "2026-11-11_174648#0": (0.116116, 0.000671),
}
V3_FLOWS = [  # flow-only trials (flow deg/count, sigma): divided by the parallax factor in v3
    (0.078546, 0.010382), (0.078991, 0.01378), (0.088008, 0.01519), (0.072519, 0.013094),
    (0.082226, 0.019657), (0.085708, 0.007982), (0.097673, 0.007538), (0.079957, 0.011322),
    (0.064225, 0.004316), (0.066536, 0.016822),
]  # fmt: skip
V3_PARALLAX = 0.7257569799449469
TOBA_ROUTE = (0.1132963545957175, 1.5 * 0.0206 * 0.1132963545957175)  # starved recording (3-6 fps)
# v4: closures re-measured with the own-camera rule (scratch closure audit, 2026-11-11)
V4_CLOSURES = {
    "2026-11-09_225642#0": (0.107756, 0.0),  # 2760.6 -> 2770.8 s, healthy, 2 pairs
    "2026-11-10_165507#0": (0.104324, 0.0),  # 662.1 -> 673.2 s, healthy, 3 pairs
    "2026-11-11_174648#0": (0.116141, 0.0),  # 602.1 -> 610.4 s, healthy, 1 pair
}


def v3_combine(vals: list[float], sigs: list[float]) -> tuple[float, float]:
    """The v3 combination: robust_measurements + weighted median (kept in the code for flow-only)."""
    v, s, _ = my.robust_measurements(list(vals), list(sigs))
    got = yc.combine_estimates(v, s)
    assert got is not None
    return got


def v4_combine(vals: list[float], sigs: list[float]) -> tuple[float, float]:
    got = my.combine_trials(list(vals), list(sigs))
    assert got is not None
    return got["value"], got["sigma"]


def v3_inputs() -> tuple[list[float], list[float]]:
    vals = [v for v, _ in V3_CLOSURES.values()] + [v / V3_PARALLAX for v, _ in V3_FLOWS] + [TOBA_ROUTE[0]]
    sigs = [s for _, s in V3_CLOSURES.values()]
    sigs += [math.hypot(s / V3_PARALLAX, 0.02 * v / V3_PARALLAX) for v, s in V3_FLOWS] + [TOBA_ROUTE[1]]
    return vals, sigs


def sensitivity(combine, vals: list[float], sigs: list[float], n_abs: int) -> tuple[float, float]:
    """(largest leave-one-out change over the first n_abs inputs, largest add-one change)."""
    base = combine(vals, sigs)[0]
    loo = max(abs(combine(vals[:i] + vals[i + 1 :], sigs[:i] + sigs[i + 1 :])[0] / base - 1) for i in range(n_abs))
    add = max(
        abs(combine([*vals, float(v)], [*sigs, 0.005 * float(v)])[0] / base - 1) for v in np.geomspace(0.05, 0.2, 121)
    )
    return loo, add


def synthetic(draws: int, scatter: float, n_trials: int, seed: int = 7) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    truth = 0.105
    in1 = in2 = new1 = new2 = 0
    worst_add = 0.0
    for d in range(draws):
        vals = list(truth * np.exp(rng.normal(0.0, scatter, n_trials)))
        sigs = [0.005 * v for v in vals]
        got = my.combine_trials(vals, sigs)
        assert got is not None
        val = got["value"]
        z = abs(math.log(val / truth)) / got["mean_rel_sigma"]  # the mean vs its own sd
        in1 += z <= 1.0
        in2 += z <= 2.0
        nxt = truth * math.exp(rng.normal(0.0, scatter))  # the NEXT trial vs the predictive sd
        zn = abs(math.log(val / nxt)) / got["rel_sigma"]
        new1 += zn <= 1.0
        new2 += zn <= 2.0
        if d < 20:
            for v in np.geomspace(0.05, 0.2, 31):
                worst_add = max(worst_add, abs(v4_combine([*vals, float(v)], [*sigs, 0.005 * float(v)])[0] / val - 1))
    return in1 / draws, in2 / draws, new1 / draws, new2 / draws, worst_add


def carry_row() -> tuple[float, int, int]:
    from deadbymapper.sim.camera_views import CylinderScene

    dpc = 0.1
    steps = [2.0] * 90 + [40.0 / 45] * 45 + [2.0] * 110
    cnt_steps = [2.0 / dpc] * 90 + [0.0] * 45 + [2.0 / dpc] * 110
    yaw = np.concatenate([[0.0], np.cumsum(steps)])
    counts = np.concatenate([[0.0], np.cumsum(cnt_steps)])
    fts = (np.arange(len(yaw)) * (1_000_000_000 // 15)).astype(np.int64)
    scene = CylinderScene(seed=5, pano_w=2048, pano_h=512)
    f = yc.focal_from_hfov(95.0, yc.WORK_WIDTH)
    cyl = []
    maps = None
    for y in yaw:
        g = yc.prepare_gray(scene.render(float(y), hfov_deg=95.0, width=640, height=360))
        maps = maps or yc.cylindrical_maps(float(f), g.shape[1], g.shape[0])
        cyl.append(yc.to_cylinder(g, maps))

    def run(own: np.ndarray) -> list[dict]:
        thumbs = [yc.closure_descriptor(c) if o else None for c, o in zip(cyl, own, strict=True)]
        bands = {i: c.astype(np.float16) for i, c in enumerate(cyl) if own[i]}
        found = my.find_closures(my.true_runs(own), thumbs, bands, counts, fts, 360.0 / dpc, f, maps.phi)
        return [c for c in found if c["accepted"]]

    naive = run(np.ones(len(yaw), bool))
    own = ~my.inside_any(fts, [(int(fts[91]), int(fts[135]))])
    v4 = run(own)
    return (naive[0]["dpc"] / dpc - 1 if naive else float("nan")), len(naive), len(v4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--scatter", type=float, default=0.04, help="true between-trial scatter (log sd)")
    args = ap.parse_args()
    t0 = time.perf_counter()
    print("| evidence | combination | deg/count | rel sigma | largest leave-one-out | largest add-one |")
    print("|---|---|---|---|---|---|")
    vals, sigs = v3_inputs()
    for name, comb, use_vals, use_sigs, n_abs in (
        ("v3 (3 closures + 10 flow + Toba route)", v3_combine, vals, sigs, 3),
        ("v3 (3 closures + 10 flow + Toba route)", v4_combine, vals, sigs, 3),
        ("v3 absolute only (3 closures + Toba route)", v4_combine, vals[:3] + vals[-1:], sigs[:3] + sigs[-1:], 4),
        ("v4 (3 own-camera closures)", v4_combine, [v for v, _ in V4_CLOSURES.values()],
         [max(s, 1e-9) for _, s in V4_CLOSURES.values()], 3),
    ):  # fmt: skip
        v, s = comb(use_vals, use_sigs)
        loo, add = sensitivity(comb, use_vals, use_sigs, n_abs)
        label = "v3 weighted median" if comb is v3_combine else "v4 posterior mean"
        print(f"| {name} | {label} | {v:.5f} | {s / v:.1%} | {loo:.1%} | {add:.1%} |")
    print()
    print(f"synthetic: closures scatter {args.scatter:.0%} (log sd) around the truth, each claiming 0.5 %")
    print("| trials | mean within 1 / 2 mean-sd | next trial within 1 / 2 rel_sigma (live) | worst add-one shift |")
    print("|---|---|---|---|")
    for n in (1, 2, 3, 5, 8):
        c1, c2, n1, n2, add = synthetic(args.draws, args.scatter, n)
        print(f"| {n} | {c1:.0%} / {c2:.0%} | {n1:.0%} / {n2:.0%} | {add:.1%} |")
    print()
    bias, n_naive, n_v4 = carry_row()
    print("| full turn, killer turns the camera 40 deg mid-turn | closures accepted | deg/count error |")
    print("|---|---|---|")
    print(f"| v3 (no status gating) | {n_naive} | {bias:+.1%} |")
    print(f"| v4 (carry excluded) | {n_v4} | - |")
    print(f"\n({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
