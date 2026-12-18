"""Q2: turn rate from the picture against the counts."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, F_STRAFE, closures, load_trials, md_table, mouse_yaw_items, slope0

REF = {"desktop": 0.1089, "laptop": 0.1324}  # deg/count used only to put counts on a deg/s axis for binning
BINS = [(10, 50), (50, 150), (150, 300), (300, 600)]

cl = closures()
my = mouse_yaw_items()
trials = load_trials()
rows, speed_rows, dir_rows = [], [], []
per = []
for tr in trials:
    z = tr.z
    ref = REF[tr.machine]
    y, cnt, dt = z["yaw_deg"], z["counts"], z["dt_ms"] / 1000.0
    deg = cnt * ref
    spd = np.abs(deg) / np.maximum(dt, 1e-3)
    own = tr.own() & np.isfinite(y) & ((z["flags"] & F_STRAFE) == 0)
    still = own & ((z["flags"] & F_MOVE) == 0)
    base = own & (np.abs(deg) > 2) & (np.abs(deg) < 25) & (spd < 300)
    g_all, n_all = slope0(y[base], cnt[base])
    g_still, n_still = slope0(y[base & still], cnt[base & still])
    g_bins = []
    for lo, hi in BINS:
        m = own & (spd >= lo) & (spd < hi) & (np.abs(deg) > 1)
        g, n = slope0(y[m], cnt[m])
        g_bins.append(g if n >= 40 else float("nan"))
    seen_bins = []
    for lo, hi in BINS:
        m0 = tr.own() & (spd >= lo) & (spd < hi)
        seen_bins.append(float(np.isfinite(z["yaw_deg"][m0]).mean()) if m0.sum() > 20 else float("nan"))
    gl, _ = slope0(y[base & (cnt < 0)], cnt[base & (cnt < 0)])
    gr, _ = slope0(y[base & (cnt > 0)], cnt[base & (cnt > 0)])
    t = z["t_ms"] / 1000.0
    mins = []
    for k in range(int(t[-1] // 60) + 1):
        m = base & (t >= 60 * k) & (t < 60 * (k + 1))
        g, n = slope0(y[m], cnt[m])
        if n >= 60:
            mins.append(g)
    mins = np.array(mins)
    pc = z["pitch_cum"].astype(float)
    med = np.median(pc[base]) if base.any() else 0.0
    g_lo, _ = slope0(y[base & (pc < med)], cnt[base & (pc < med)])
    g_hi, _ = slope0(y[base & (pc >= med)], cnt[base & (pc >= med)])
    lost = float((z["dt_ms"] > 150).mean())
    c = cl.get(tr.session)
    item = my.get(tr.name, {})
    clos = float(np.mean(c)) if c else float("nan")
    rows.append([tr.name, tr.machine, tr.ctx["map_id"].split(".")[-1][:18], g_all, n_all, g_still, clos,
                 g_all / clos if c else float("nan"), item.get("flow_deg_per_count") or float("nan"),
                 float(mins.std() / mins.mean()) if len(mins) >= 3 else float("nan"), len(mins), lost,
                 gl / gr if gr else float("nan"), g_lo / g_hi if g_hi else float("nan")])  # fmt: skip
    speed_rows.append([tr.name, tr.machine, *[g / g_all if np.isfinite(g) else g for g in g_bins], *seen_bins])
    per.append({"name": tr.name, "machine": tr.machine, "day": tr.day, "g": g_all, "g_still": g_still, "clos": clos,
                "bins": g_bins, "lr": gl / gr if gr else float("nan"), "pitch": g_lo / g_hi if g_hi else float("nan"),
                "map": tr.ctx["map_id"], "min_cv": rows[-1][9]})  # fmt: skip

out = []
out.append("### Q2a per trial (picture deg/count = robust slope of picture yaw on counts, 2-25 deg, < 300 deg/s)\n")
out.append(md_table(["trial", "pc", "map", "picture deg/count", "n", "standing only", "closure deg/count",
                     "picture / closure", "mouse_yaw flow dpc", "per-minute CV", "minutes", "pairs > 150 ms",
                     "left/right", "pitch low/high"], rows))  # fmt: skip
out.append(
    "\n### Q2b speed bins: slope per counted-speed bin / the trial's slope; share of pairs with a picture turn\n"
)
out.append(md_table(["trial", "pc", *[f"g {a}-{b}" for a, b in BINS], *[f"seen {a}-{b}" for a, b in BINS]],
                    speed_rows))  # fmt: skip
summ = ["\n### Summaries"]
for mach in ("laptop", "desktop"):
    P = [p for p in per if p["machine"] == mach]
    W = [p for p in P if np.isfinite(p["clos"]) and np.isfinite(p["g"])]
    if len(W) >= 3:
        a = np.array([p["clos"] for p in W])
        b = np.array([p["g"] for p in W])
        r = float(np.corrcoef(a, b)[0, 1])
        ratio = b / a
        summ.append(f"- {mach}: {len(W)} trials with a closure: r(closure, picture) = {r:.2f}; closure CV "
                    f"{a.std() / a.mean():.3f}; picture/closure CV {ratio.std() / ratio.mean():.3f}; picture CV "
                    f"{b.std() / b.mean():.3f}")  # fmt: skip
    g = np.array([p["g"] for p in P if np.isfinite(p["g"])])
    summ.append(
        f"- {mach}: picture deg/count over {len(g)} trials: median {np.median(g):.4f}, CV {g.std() / g.mean():.3f}"
    )
    for j, (lo, hi) in enumerate(BINS):
        v = np.array([p["bins"][j] / p["g"] for p in P if np.isfinite(p["bins"][j])])
        if len(v):
            k = int((v < 1).sum())
            summ.append(f"  - bin {lo}-{hi} deg/s: ratio to trial slope median {np.median(v):.3f} IQR "
                        f"{np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}; below 1 in {k}/{len(v)}")  # fmt: skip
    lr = np.array([p["lr"] for p in P if np.isfinite(p["lr"])])
    summ.append(f"  - left/right slope ratio: median {np.median(lr):.3f}, IQR {np.percentile(lr, 25):.3f}-"
                f"{np.percentile(lr, 75):.3f}, n {len(lr)}")  # fmt: skip
    pt = np.array([p["pitch"] for p in P if np.isfinite(p["pitch"])])
    summ.append(f"  - pitch low/high half slope ratio: median {np.median(pt):.3f}, IQR {np.percentile(pt, 25):.3f}-"
                f"{np.percentile(pt, 75):.3f}")  # fmt: skip
    cv = np.array([p["min_cv"] for p in P if np.isfinite(p["min_cv"])])
    summ.append(f"  - per-minute CV of the slope within a trial: median {np.median(cv):.3f}")
    if mach == "desktop":
        days = sorted({p["day"] for p in P})
        for d in days:
            v = np.array([p["g"] for p in P if p["day"] == d and np.isfinite(p["g"])])
            if len(v):
                se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
                summ.append(f"  - desktop day {d}: n {len(v)}, picture deg/count mean {v.mean():.4f} SE {se:.4f}; "
                            f"{[round(x, 4) for x in v]}")  # fmt: skip
    # same-map pairs: picture scatter on one map
    maps: dict[str, list] = {}
    for p in P:
        if np.isfinite(p["g"]):
            maps.setdefault(p["map"], []).append(p)
    for m, ps in maps.items():
        if len(ps) >= 2:
            v = [round(p["g"], 4) for p in ps]
            cc = [round(p["clos"], 4) if np.isfinite(p["clos"]) else None for p in ps]
            summ.append(f"  - same map {m.split('.')[-1]}: picture {v}, closures {cc}")
text = "\n".join(out + summ) + "\n"
if sys.argv[1:]:
    Path(sys.argv[1]).write_text(text, encoding="utf-8")
print(text)
