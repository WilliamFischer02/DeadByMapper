# ruff: noqa: E501  (research script: long report lines)
"""Q2c: lag structure (impulse response of picture yaw on counts) and whole turn episodes by peak speed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, F_STRAFE, load_trials, md_table

REF = {"desktop": 0.1089, "laptop": 0.1324}
LAGS = list(range(-2, 5))  # picture pair i explained by counts of pair i - k (k > 0: the picture lags)
out = []
irs: dict[str, list] = {"desktop": [], "laptop": []}
eps: dict[str, list] = {"desktop": [], "laptop": []}
for tr in load_trials():
    z = tr.z
    y, cnt = z["yaw_deg"], z["counts"]
    own = tr.own() & ((z["flags"] & (F_STRAFE | F_MOVE)) == 0)
    n = len(y)
    # impulse response: y_i = sum_k h_k c_{i-k}, over rows where all lagged pairs are own & finite & contiguous
    X, Y = [], []
    dt = z["dt_ms"]
    ok = own & np.isfinite(y) & (dt < 130)
    for i in range(4, n - 2):
        if not ok[i - 4 : i + 3].all():
            continue
        X.append([cnt[i - k] for k in LAGS])
        Y.append(y[i])
    if len(Y) > 300:
        X, Y = np.array(X), np.array(Y)
        h, *_ = np.linalg.lstsq(X, Y, rcond=None)
        irs[tr.machine].append(h / h.sum())
    # turn episodes: maximal runs of own, finite, no-key pairs with counts != 0, bounded by >= 2 still pairs
    moving = cnt != 0
    i = 0
    while i < n:
        if not moving[i]:
            i += 1
            continue
        j = i
        while j < n and (moving[j] or (j + 1 < n and moving[j + 1])):
            j += 1
        a, b = i, min(j + 2, n)  # two trailing pairs catch a camera that settles late
        seg = slice(max(a - 1, 0), b)
        if (own[seg]).all() and np.isfinite(y[seg]).all() and (dt[seg] < 130).all():
            c = cnt[seg].sum() * REF[tr.machine]
            if abs(c) >= 15:
                peak = float(np.max(np.abs(cnt[seg]) * REF[tr.machine] / (dt[seg] / 1000.0)))
                eps[tr.machine].append((tr.name, c, float(y[seg].sum()), peak))
        i = b
for mach in ("laptop", "desktop"):
    H = np.array(irs[mach])
    if len(H):
        out.append(f"- {mach}: impulse response (share of the picture turn per lag of whole pairs, ~85 ms; k > 0 = "
                   f"picture after the counts), median over {len(H)} trials: "
                   + ", ".join(f"k={k}: {np.median(H[:, j]):.3f}" for j, k in enumerate(LAGS)))  # fmt: skip
    E = eps[mach]
    if E:
        rows = []
        peaks = np.array([e[3] for e in E])
        for lo, hi in ((0, 150), (150, 300), (300, 600), (600, 1200), (1200, 1e9)):
            m = (peaks >= lo) & (peaks < hi)
            if m.sum() < 5:
                continue
            ratio = np.array([E[k][2] / E[k][1] for k in np.flatnonzero(m)])
            per_trial: dict[str, list] = {}
            for k in np.flatnonzero(m):
                per_trial.setdefault(E[k][0], []).append(E[k][2] / E[k][1])
            rows.append([mach, f"{lo}-{hi if hi < 1e9 else 'inf'}", int(m.sum()), len(per_trial),
                         float(np.median(ratio)), float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))])  # fmt: skip
        out.append(md_table(["pc", "peak deg/s", "episodes", "trials", "picture/counted median", "p25", "p75"], rows))
        # within trial: fast vs slow episodes ratio (scenery shared)
        by: dict[str, dict[str, list]] = {}
        for name, c, yy, pk in E:
            by.setdefault(name, {"slow": [], "fast": []})["slow" if pk < 300 else "fast"].append(yy / c)
        rr = [
            np.median(v["fast"]) / np.median(v["slow"])
            for v in by.values()
            if len(v["fast"]) >= 5 and len(v["slow"]) >= 5
        ]
        if rr:
            rr = np.array(rr)
            out.append(f"- {mach}: within-trial fast (>= 300 deg/s peak) / slow episode ratio: median {np.median(rr):.3f}, "
                       f"IQR {np.percentile(rr, 25):.3f}-{np.percentile(rr, 75):.3f}, below 1 in {(rr < 1).sum()}/{len(rr)}")  # fmt: skip
text = "\n".join(out) + "\n"
if sys.argv[1:]:
    Path(sys.argv[1]).write_text(text, encoding="utf-8")
print(text)
