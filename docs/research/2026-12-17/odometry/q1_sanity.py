"""Q1: sanity of the camera_motion yaw per trial."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, load_trials, md_table, slope0

rows = []
allt = load_trials(skip_starved=False)
agg: dict[str, list] = {k: [] for k in ("rest", "runnc", "flick_fin", "flick_g", "slow_g", "carry_dps", "carry_net")}
for tr in allt:
    z, c = tr.z, tr.ctx
    dpc = float(c.get("dpc_used") or 0.13)
    y, n, dt = z["yaw_deg"], z["counts"] * dpc, z["dt_ms"] / 1000.0
    t = z["t_ms"] / 1000.0
    own = tr.own()
    fin = np.isfinite(y)
    keys = (z["flags"] & F_MOVE) != 0
    rest = own & fin & ~keys & (z["counts"] == 0)
    runnc = own & fin & keys & (z["counts"] == 0)
    spd = np.abs(n) / np.maximum(dt, 1e-3)
    flick = own & (spd > 300)
    slow = own & fin & (np.abs(n) > 2) & (np.abs(n) < 25) & (spd < 300)
    g_slow, _ = slope0(y[slow], n[slow])
    g_flick = float(np.median(y[flick & fin] / n[flick & fin])) if (flick & fin).sum() > 5 else float("nan")
    intro = (t < 10) & fin
    car = (z["status"] == 3) & fin
    car_s = float(dt[z["status"] == 3].sum())
    hk = (z["status"] == 4) & fin & (np.abs(n) > 2)
    g_hook, nh = slope0(y[hk], n[hk])
    fps = len(t) / max(float(dt.sum()), 1e-3)
    row = [
        tr.name,
        tr.machine,
        c["map_id"].split(".")[-1][:18],
        round(float(dt.sum()) / 60, 1),
        round(float(c.get("starved_frac") or 0), 2),
        round(fps, 1),
        round(float(own.mean()), 2),
        round(float(fin[own].mean()), 2) if own.any() else float("nan"),
        float(np.percentile(np.abs(y[rest]), 50)) if rest.sum() > 20 else float("nan"),
        float(np.percentile(np.abs(y[rest]), 95)) if rest.sum() > 20 else float("nan"),
        float(np.sum(y[rest]) / max(dt[rest].sum(), 1e-3)) if rest.sum() > 20 else float("nan"),
        float(np.percentile(np.abs(y[runnc]), 95)) if runnc.sum() > 20 else float("nan"),
        float(np.sum(y[runnc]) / max(dt[runnc].sum(), 1e-3)) if runnc.sum() > 20 else float("nan"),
        g_slow,
        round(float(fin[flick].mean()), 2) if flick.sum() > 5 else float("nan"),
        g_flick,
        int(flick.sum()),
        float(np.abs(y[intro]).sum()),
        float(np.abs(n[t < 10]).sum()),
        round(car_s, 1),
        float(np.abs(y[car]).sum() / car_s) if car_s > 1 else float("nan"),
        float(np.sum(y[car]) - np.sum(n[car])) if car_s > 1 else float("nan"),
        g_hook,
    ]
    rows.append(row)
    if float(c.get("starved_frac") or 0) <= 0.1:
        for k, v in zip(
            ("rest", "runnc", "flick_fin", "flick_g", "slow_g", "carry_dps"),
            (row[9], row[11], row[14], row[15], row[13], row[20]),
            strict=True,
        ):
            agg[k].append(v)

head = ["trial", "pc", "map", "min", "starved", "pairs/s", "own", "turn seen (own)", "rest |yaw| p50", "rest p95",
        "rest bias deg/s", "keys-no-counts p95", "keys-no-counts bias deg/s", "gain slow", "flick seen",
        "flick gain med", "flick n", "intro |pic| deg", "intro |cnt| deg", "carried s", "carried |pic| deg/s",
        "carried net pic-cnt", "hooked gain"]  # fmt: skip
out = md_table(head, rows)
summ = ["", "Medians over non-starved trials:"]
for k, v in agg.items():
    a = np.array([x for x in v if isinstance(x, float) and np.isfinite(x)])
    if len(a):
        summ.append(
            f"- {k}: median {np.median(a):.3f}, IQR {np.percentile(a, 25):.3f}-{np.percentile(a, 75):.3f}, n {len(a)}"
        )
text = out + "\n" + "\n".join(summ) + "\n"
(sys.argv[1:] and Path(sys.argv[1]).write_text(text, encoding="utf-8"))
print(text)
