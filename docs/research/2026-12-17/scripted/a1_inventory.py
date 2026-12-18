"""A1 inventory: the opening swing as the camera_motion record sees it, per trial (MEASURED, no video).

    uv run python a1_inventory.py > <scratch>/a1_inventory.md

Per trial: the intro / in_match times of the timeline (seconds since the trial start), the picture's yaw per frame pair
over the first 14 s, the counted mouse turn there, and a first segmentation of the swing (pairs whose |yaw| exceeds the
trial's own rest noise). The picture's yaw is the band phase correlation (gain < 1 near scenery: odometry.md).
"""

from __future__ import annotations

import json

import common
import numpy as np

REST_P95 = 0.15  # deg per pair at rest (odometry.md Q1)
MOVE = 0.4  # deg per pair: clearly turning


def main() -> None:
    rows = []
    out = []
    for p in sorted(common.ODO_PAIRS.glob("*_t??.json")):
        ctx = json.loads(p.read_text(encoding="utf-8"))
        s, tr = ctx["session"], int(ctx["trial"])
        z = common.odo_pairs(s, tr)
        if z is None:
            continue
        a = int(ctx["start_ns"])
        tl = common.timeline_in(s, a - 5_000_000_000, a + 30_000_000_000)
        states = [(round((int(i["t_ns"]) - a) / 1e9, 2), i["state"]) for i in tl if i["kind"] == "state"]
        intro = next((t for t, st in states if st == "intro"), None)
        inm = next((t for t, st in states if st == "in_match"), None)
        t = z["t_ms"].astype(float) / 1e3
        y = z["yaw_deg"].astype(float)
        c = z["counts"].astype(float)
        fl = z["flags"].astype(int)
        m = t < 14.0
        tt, yy, cc = t[m], y[m], c[m]
        moving = np.abs(np.nan_to_num(yy)) > MOVE
        first = float(tt[moving][0]) if moving.any() else float("nan")
        # the swing: the first run of turning pairs (gaps of up to 0.5 s allowed) that starts before in_match
        end = first
        if moving.any():
            k = int(np.argmax(moving))
            last = k
            for j in range(k + 1, len(tt)):
                if moving[j]:
                    if tt[j] - tt[last] > 0.5:
                        break
                    last = j
            end = float(tt[last])
        sw = (tt >= first) & (tt <= end)
        ang = float(np.nansum(yy[sw]))
        nan_share = float(np.mean(~np.isfinite(yy[sw]))) if sw.any() else float("nan")
        cnt = float(np.sum(np.abs(cc[sw]))) if sw.any() else float("nan")
        noctl = float(np.mean((fl[m][sw] & 64) > 0)) if sw.any() else float("nan")
        hfov = float(ctx.get("hfov") or 0)
        rows.append(
            [
                f"{s}#{tr}",
                "desk" if hfov >= 94 else "lap",
                ctx.get("map_id", "")[:28],
                intro,
                inm,
                round(float(tt[0]), 2),
                round(first, 2),
                round(end, 2),
                round(end - first, 2),
                round(ang, 1),
                round(nan_share, 2),
                round(cnt),
                round(noctl, 2),
            ]
        )
    head = [
        "trial",
        "pc",
        "map",
        "intro",
        "in_match",
        "first pair",
        "swing from",
        "to",
        "dur",
        "picture deg",
        "nan share",
        "|counts| in swing",
        "no-control share",
    ]
    out.append(common.md_table(head, rows))
    print("\n".join(out))


if __name__ == "__main__":
    main()
