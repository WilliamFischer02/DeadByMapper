# ruff: noqa: E501  (research script: long report lines)
"""Q3 (gaps): does the picture's uncounted turn across a carry / hook predict the heading jump the player's points imply?"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, F_STRAFE, load_trials, md_table, slope0

base = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
trials = {tr.session: tr for tr in load_trials()}
rows = []
pred, truth, cnts = [], [], []
for s, b in base.items():
    tr = trials.get(s)
    if tr is None:
        continue
    z = tr.z
    dpc = float(b["dpc"])
    y, c = z["yaw_deg"], z["counts"] * dpc
    t = z["t_ms"] / 1000.0
    own = tr.own() & np.isfinite(y) & ((z["flags"] & (F_STRAFE | F_MOVE)) == 0) & (np.abs(c) > 2) & (np.abs(c) < 25)
    g, _ = slope0(y[own], c[own])
    if not np.isfinite(g):
        continue
    for t0, t1, _why, jump, both, _move in b["jumps"]:
        m = (t >= t0) & (t <= t1)
        fin = m & np.isfinite(y)
        cov = float(fin.sum() / max(m.sum(), 1))
        car = m & (z["status"] == 3)
        hk = m & (z["status"] == 4)
        e_all = float(np.sum(y[fin]) / g - np.sum(c[fin]))
        e_car = float(np.sum(y[car & fin]) / g - np.sum(c[car & fin]))
        e_hk = float(np.sum(y[hk & fin]) / g - np.sum(c[hk & fin]))
        cnt = float(np.sum(c[m]))
        rows.append([s, round(t0), round(t1), "yes" if both else "no", jump, round(cov, 2), round(g, 3), cnt, e_all, e_car,
                     e_hk, abs(jump), abs(((jump - e_all) + 180) % 360 - 180)])  # fmt: skip
        if both and np.isfinite(e_all):
            pred.append(e_all)
            truth.append(jump)
            cnts.append(cnt)
out = [md_table(["trial", "t0", "t1", "both pieces pinned", "pinned jump", "picture coverage", "picture gain", "counted",
                 "picture-counted (all)", "... carried", "... hooked", "|jump| (kept heading)",
                 "|jump - picture|"], rows)]  # fmt: skip
P, T, C = np.array(pred), np.array(truth), np.array(cnts)
if len(P) >= 3:
    w = lambda a: (a + 180) % 360 - 180  # noqa: E731
    out.append(f"\nPinned on both sides: n {len(P)}; r(picture-counted, jump) = {np.corrcoef(P, T)[0, 1]:.2f}; "
               f"median |jump| {np.median(np.abs(T)):.1f} (kept heading), median |jump - picture| "
               f"{np.median(np.abs(w(T - P))):.1f}; |jump - counted turn in the gap| {np.median(np.abs(w(T - C))):.1f}; "
               f"r(counted in gap, jump) = {np.corrcoef(C, T)[0, 1]:.2f}")  # fmt: skip
    rng = np.random.default_rng(0)
    ctrl = [np.median(np.abs(w(T - rng.permutation(P)))) for _ in range(2000)]
    out.append(f"Control (picture values shuffled between gaps, 2000 draws): median |jump - picture| "
               f"{np.median(ctrl):.1f}, p5 {np.percentile(ctrl, 5):.1f}; share of draws at or below the real value "
               f"{np.mean(np.array(ctrl) <= np.median(np.abs(w(T - P)))):.3f}")  # fmt: skip
text = "\n".join(out) + "\n"
if sys.argv[2:]:
    Path(sys.argv[2]).write_text(text, encoding="utf-8")
print(text)
