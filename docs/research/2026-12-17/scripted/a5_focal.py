"""A2: the picture's real field of view from the swing (MEASURED).

    uv run python a5_focal.py <out json> [session#trial ...]

A camera that turns about its vertical axis maps far scenery by the homography H = K R_y K^-1. With the principal point
at the centre, H[0,2] = f sin(t) and H[2,0] = -sin(t) / f, so f = sqrt(-H[0,2] / H[2,0]) whatever the angle - the focal
length (hence the horizontal field of view of the 16:9 trial picture) without knowing the turn. The orbit's parallax
biases H toward the dominant depth; frame pairs 3, 5 and 8 frames apart (about 8-30 deg) are pooled, median over pairs.
The essential matrix CANNOT do this (its epipolar residual is flat in the focal: checked, 70-115 deg within 5 %).
Window: 0.8-5.8 s after the trial start (inside the swing on every trial measured), and as a CONTROL the same estimator
on a later stretch of the trial in which the player turned the mouse (no movement key), when one exists.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import a2_swing_frames as a2
import common
import cv2
import numpy as np

from deadbymapper.learning.session import SessionData

GAPS = (3, 5, 8)


def focal_pairs(sd: SessionData, a: int, b: int, sift, bf) -> tuple[list[float], tuple[int, int]]:
    feats = []
    shape = (0, 0)
    for _ts, img in sd.iter_frames(a, b):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        r0, r1 = a2.box_rows(*g.shape)
        g = g[r0:r1]
        shape = g.shape
        feats.append(sift.detectAndCompute(g, a2.make_mask(g)))
    h, w = shape
    c = np.array([(w - 1) / 2.0, (h - 1) / 2.0], np.float32)
    fs: list[float] = []
    for gap in GAPS:
        for i in range(len(feats) - gap):
            (k0, d0), (k1, d1) = feats[i], feats[i + gap]
            if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
                continue
            mm = bf.knnMatch(d0, d1, k=2)
            good = [x for x, y in (m for m in mm if len(m) == 2) if x.distance < 0.7 * y.distance]
            if len(good) < 30:
                continue
            p0 = np.float32([k0[q.queryIdx].pt for q in good]) - c
            p1 = np.float32([k1[q.trainIdx].pt for q in good]) - c
            H, m = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
            if H is None or m.sum() < 20 or abs(H[2, 2]) < 1e-9:
                continue
            H = H / H[2, 2]
            if H[2, 0] != 0 and -H[0, 2] / H[2, 0] > 0 and abs(H[0, 2]) > 60:  # a turn of >= ~5 deg
                fs.append(math.sqrt(-H[0, 2] / H[2, 0]))
    return fs, shape


def fov_of(f: float, w: int) -> float:
    return 2 * math.degrees(math.atan(w / 2.0 / f))


def mouse_window(s: str, tr: int) -> tuple[float, float] | None:
    """A later 5 s of the trial: own camera, no movement key, the mouse turning (odometry lane's columns)."""
    z = common.odo_pairs(s, tr)
    if z is None:
        return None
    t = z["t_ms"].astype(float) / 1e3
    ok = (z["foreign"] == 0) & ((z["flags"] & 0x0F) == 0) & (z["starved"] == 0)
    turn = ok & (np.abs(z["counts"]) > 15)
    best = None
    for k in range(len(t)):
        if t[k] < 30 or not turn[k]:
            continue
        sel = (t >= t[k]) & (t <= t[k] + 5)
        if ok[sel].all() and turn[sel].mean() > 0.5:
            best = (float(t[k]), float(t[k] + 5))
            break
    return best


def main() -> int:
    out = Path(sys.argv[1])
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    only = set(sys.argv[2:])
    common.below_normal()
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(nfeatures=2000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for p in sorted(common.ODO_PAIRS.glob("*_t??.json")):
        ctx = json.loads(p.read_text(encoding="utf-8"))
        s, tr = ctx["session"], int(ctx["trial"])
        key = f"{s}#{tr}"
        if (only and key not in only and s not in only) or key in res or not common.has_video(s):
            continue
        if common.game_running():
            print("game running: stop", flush=True)
            break
        a = int(ctx["start_ns"])
        sd = SessionData(common.RECS / s)
        try:
            fs, (_h, w) = focal_pairs(sd, a + int(0.8e9), a + int(5.8e9), sift, bf)
            row = {"hfov_set": ctx.get("hfov"), "n": len(fs), "w": w}
            if fs:
                f = float(np.median(fs))
                q25, q75 = (float(v) for v in np.percentile(fs, [25, 75]))
                row.update(f=f, fov=fov_of(f, w), f_q25=q25, f_q75=q75)
            mw = mouse_window(s, tr)
            if mw is not None:
                fm, _ = focal_pairs(sd, a + int(mw[0] * 1e9), a + int(mw[1] * 1e9), sift, bf)
                if fm:
                    row.update(mouse_t=mw, mouse_n=len(fm), mouse_fov=fov_of(float(np.median(fm)), w))
        finally:
            sd.close()
        res[key] = row
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        sw, mo = row.get("fov", float("nan")), row.get("mouse_fov", float("nan"))
        print(key, row.get("hfov_set"), f"swing FOV {sw:.1f}", "n", row["n"], f"mouse FOV {mo:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
