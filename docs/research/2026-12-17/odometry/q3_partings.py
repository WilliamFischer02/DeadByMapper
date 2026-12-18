# ruff: noqa: E501  (research script: long report lines)
"""Q3: where do the picture's turn and the counted turn part? Windows of 3 s, classified by kind and context."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, F_STRAFE, load_trials, md_table, slope0

WIN_S, STEP_S, PART_DEG = 3.0, 1.0, 10.0
KINDS = ("counts, no picture turn", "picture turn, no counts", "both, disagree", "picture blind")
ctx_names = ["intro (< 10 s)", "carried", "hooked", "downed", "status change +-3 s", "interaction start/end +-2 s",
             "interacting", "own, running, no flick", "own, standing, no flick", "own, flick (> 300 deg/s)"]  # fmt: skip
count = {c: dict.fromkeys(KINDS, 0) for c in ctx_names}
minutes = dict.fromkeys(ctx_names, 0.0)
sizes = {c: [] for c in ctx_names}
for tr in load_trials():
    z = tr.z
    dpc = float(tr.ctx.get("dpc_used") or 0.13)
    y, c = z["yaw_deg"], z["counts"] * dpc
    t = z["t_ms"] / 1000.0
    dt = z["dt_ms"] / 1000.0
    fin = np.isfinite(y)
    own = tr.own()
    still = (z["flags"] & (F_STRAFE | F_MOVE)) == 0
    m = own & fin & still & (np.abs(c) > 2) & (np.abs(c) < 25)
    g, _ = slope0(y[m], c[m])
    if not np.isfinite(g) or g <= 0.2:
        continue
    yp = np.where(fin, y / g, 0.0)
    st_t = np.array([s[0] / 1e9 for s in tr.ctx["statuses"]] or [-1e9])
    it_t = np.array([v / 1e9 for a, b, _ in tr.ctx["interactions"] for v in (a, b)] or [-1e9])
    spd = np.abs(c) / np.maximum(dt, 1e-3)
    for w0 in np.arange(0.0, t[-1] - WIN_S, STEP_S):
        sel = (t >= w0) & (t < w0 + WIN_S)
        if sel.sum() < 15:
            continue
        cov = float(fin[sel].mean())
        sc, sp = float(c[sel].sum()), float(yp[sel & fin].sum() + c[sel & ~fin].sum())  # blind pairs: counts assumed
        resid = sp - sc
        stat = np.bincount(z["status"][sel], minlength=10).argmax()
        mid = w0 + WIN_S / 2
        if mid < 10:
            ctx = ctx_names[0]
        elif stat == 3:
            ctx = ctx_names[1]
        elif stat == 4:
            ctx = ctx_names[2]
        elif stat == 2:
            ctx = ctx_names[3]
        elif np.min(np.abs(st_t - mid)) < 3:
            ctx = ctx_names[4]
        elif np.min(np.abs(it_t - mid)) < 2:
            ctx = ctx_names[5]
        elif z["interacting"][sel].mean() > 0.5:
            ctx = ctx_names[6]
        elif spd[sel].max() > 300:
            ctx = ctx_names[9]
        elif ((z["flags"][sel] & F_MOVE) != 0).mean() > 0.5:
            ctx = ctx_names[7]
        else:
            ctx = ctx_names[8]
        minutes[ctx] += STEP_S / 60.0
        if cov < 0.7:
            if abs(sc) >= PART_DEG:
                count[ctx][KINDS[3]] += 1
            continue
        if abs(resid) < PART_DEG:
            continue
        sizes[ctx].append(abs(resid))
        if abs(sc) >= PART_DEG and abs(sp) < 0.3 * abs(sc):
            count[ctx][KINDS[0]] += 1
        elif abs(sc) < 3:
            count[ctx][KINDS[1]] += 1
        else:
            count[ctx][KINDS[2]] += 1
rows = []
for cn in ctx_names:
    mn = max(minutes[cn], 1e-9)
    tot = sum(count[cn][k] for k in KINDS[:3])
    rows.append([cn, round(minutes[cn], 1), *[round(count[cn][k] / mn, 2) for k in KINDS], round(tot / mn, 2),
                 float(np.median(sizes[cn])) if sizes[cn] else float("nan")])  # fmt: skip
text = ("Partings per minute of context (3-s windows, 1-s step; |picture/gain - counted| >= 10 deg; 'blind' = < 70 % of the "
        "pairs have a picture turn while >= 10 deg were counted)\n\n"
        + md_table(["context", "minutes", *KINDS, "all partings / min", "median |parting| deg"], rows) + "\n")  # fmt: skip
if sys.argv[1:]:
    Path(sys.argv[1]).write_text(text, encoding="utf-8")
print(text)
