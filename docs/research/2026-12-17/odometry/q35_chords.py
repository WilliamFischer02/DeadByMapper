# ruff: noqa: E501  (research script: long report lines)
"""Q3 (in-piece) and Q5: between the player's consecutive points, does the picture say how the counted heading erred
(turn change between chords) and whether dead reckoning over-counted the length (chord length ratio)?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, F_STRAFE, load_trials, slope0
from truth_base import DEV, TRUTH, load, store

from deadbymapper.localization import truth_ledger as tl
from deadbymapper.perception.body_motion import FlowFeatures, translating_logit

st = store()
trials = {tr.session: tr for tr in load_trials()}
dturn, dpred, ratio_log, blocked, speedp, trial_of = [], [], [], [], [], []
rows = []
for s in TRUTH:
    v = load(st, s)
    if v is None or s not in trials:
        continue
    td, inp, edit = v
    tr = trials[s]
    z = tr.z
    dpc = float(td.aligned_dpc)
    y, c = z["yaw_deg"], z["counts"] * dpc
    t = z["t_ms"] / 1000.0
    fin = np.isfinite(y)
    keys = (z["flags"] & (F_MOVE | F_STRAFE)) != 0
    own = tr.own()
    base = own & fin & ~keys & (np.abs(c) > 2) & (np.abs(c) < 25)
    g, _ = slope0(y[base], c[base])
    if not np.isfinite(g):
        continue
    u = np.where(fin & own, y / g - c, 0.0)
    e = np.cumsum(u)
    # translating logit per pair from the stored features (the shipped body_motion weights), turn from the counts
    dt = z["dt_ms"] / 1000.0
    lg = np.array([
        translating_logit(FlowFeatures(float(dt[i]), float(y[i]), float(z["yaw_resp"][i]), float(z["resid"][i]),
                                       float(z["expansion"][i]), float(z["ground_down"][i]), float(z["ground_mag"][i]),
                                       float(z["side_mag"][i]), float(z["texture"][i]), float(z["vdiv"][i]),
                                       float(z["resid_v"][i]), float(z["resid_h"][i])), abs(c[i]) / max(dt[i], 1e-3))
        for i in range(len(t))
    ])  # fmt: skip
    cs = tl.chords(inp, edit)
    turns = tl.unwrap_turns(cs)
    ebar = []
    for ch in cs:
        m = (t >= ch.t0) & (t <= ch.t1)
        ebar.append(float(np.mean(e[m])) if m.any() else np.nan)
        km = m & keys & own
        if km.sum() >= 10 and ch.route_m >= tl.LONG_CHORD_M:
            ratio_log.append(np.log(ch.map_m / (edit.scale * ch.route_m)))
            blocked.append(float((lg[km] < np.log(0.35 / 0.65)).mean()))
            speedp.append(float(np.median(np.maximum(z["vdiv"][km].astype(float), 0))))
            trial_of.append(s)
    for k in range(1, len(cs)):
        if cs[k].piece != cs[k - 1].piece or not (np.isfinite(ebar[k]) and np.isfinite(ebar[k - 1])):
            continue
        dturn.append(float(turns[k] - turns[k - 1]))
        dpred.append(ebar[k] - ebar[k - 1])
    rows.append([s, "dev" if s in DEV else "held", len(cs)])
D, P = np.array(dturn), np.array(dpred)
out = [f"Q3 in-piece: consecutive chords {len(D)}; r(picture predicted turn change, pinned turn change) = "
       f"{np.corrcoef(D, P)[0, 1]:.2f}; median |pinned change| {np.median(np.abs(D)):.1f} deg; median |pinned - picture| "
       f"{np.median(np.abs(D - P)):.1f} deg; median |picture predicted| {np.median(np.abs(P)):.1f}"]  # fmt: skip
rng = np.random.default_rng(0)
ctrl = [np.median(np.abs(D - rng.permutation(P))) for _ in range(2000)]
out.append(f"  control (shuffled): median |pinned - picture| {np.median(ctrl):.1f} (p5 {np.percentile(ctrl, 5):.1f})")
R, B, V = np.array(ratio_log), np.array(blocked), np.array(speedp)
out.append(f"Q5: chords >= {tl.LONG_CHORD_M:.0f} m with keys held: {len(R)}; map/route length median {np.exp(np.median(R)):.3f}; "
           f"r(log ratio, share of keys-held pairs the picture calls not translating) = {np.corrcoef(R, B)[0, 1]:.2f} "
           f"(share median {np.median(B):.3f}); r(log ratio, picture forward-speed proxy vdiv) = {np.corrcoef(R, V)[0, 1]:.2f}")  # fmt: skip
text = "\n".join(out) + "\n"
if sys.argv[1:]:
    Path(sys.argv[1]).write_text(text, encoding="utf-8")
print(text)
