# ruff: noqa: E501  (research script: long report lines)
"""Q2d: is the per-trial picture gain (picture deg/count / closure deg/count) explained by scenery statistics?"""

import numpy as np
from common import F_MOVE, F_STRAFE, closures, load_trials, slope0

cl = closures()
rows = []
lost = {"desktop": [], "laptop": []}
for tr in load_trials():
    z = tr.z
    lost[tr.machine].append(float((z["dt_ms"] > 150).mean()))
    if tr.session not in cl:
        continue
    y, cnt = z["yaw_deg"], z["counts"]
    dt = z["dt_ms"] / 1000
    keys = (z["flags"] & (F_MOVE | F_STRAFE)) != 0
    base = tr.own() & np.isfinite(y) & ~keys & (np.abs(cnt * 0.13) > 2) & (np.abs(cnt * 0.13) < 25)
    g, _ = slope0(y[base], cnt[base])
    ratio = g / np.mean(cl[tr.session])
    par = np.median(z["resid_h"][base].astype(float) / (np.abs(y[base]) / dt[base]))  # parallax px/s per deg/s of turn
    tex = np.median(z["texture"][base].astype(float))
    rows.append((tr.name, tr.machine, ratio, par, tex))
for mach in ("laptop", "desktop"):
    R = [r for r in rows if r[1] == mach and all(np.isfinite(r[2:]))]
    if len(R) >= 4:
        a = np.array([r[2] for r in R])
        p = np.array([r[3] for r in R])
        t = np.array([r[4] for r in R])
        print(
            f"{mach}: n {len(R)}; picture/closure gain {np.median(a):.3f} (CV {a.std() / a.mean():.3f}); r(gain, turn parallax) = "
            f"{np.corrcoef(a, p)[0, 1]:.2f}; r(gain, texture) = {np.corrcoef(a, t)[0, 1]:.2f}"
        )
    v = np.array(lost[mach])
    print(f"{mach}: share of pairs > 150 ms apart: median {np.median(v):.4f}, max {v.max():.4f}, n {len(v)}")
# leave-one-out: predict each laptop trial's gain from its turn parallax (line fitted on the others), then its rate
R = [r for r in rows if r[1] == "laptop" and all(np.isfinite(r[2:]))]
a = np.array([r[2] for r in R])
p = np.array([r[3] for r in R])
res = []
for i in range(len(R)):
    m = np.arange(len(R)) != i
    b1, b0 = np.polyfit(p[m], a[m], 1)
    res.append(a[i] / (b0 + b1 * p[i]))  # = (picture rate / predicted gain) / closure rate
res = np.array(res)
print(
    f"laptop LOO: rate from the picture corrected by its parallax / closure rate: CV {res.std() / res.mean():.3f}, "
    f"range {res.min():.3f}-{res.max():.3f}; " + ", ".join(f"{R[i][0][5:17]}:{res[i]:.3f}" for i in range(len(R)))
)
