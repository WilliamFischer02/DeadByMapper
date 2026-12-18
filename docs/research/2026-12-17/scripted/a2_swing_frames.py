"""A2: the opening swing measured from the stored frames (MEASURED; research, nothing is stored but numbers).

    uv run python a2_swing_frames.py <out dir> [session#trial ...]

Per trial: every recorded frame from 2 s before to 10 s after the trial start is decoded; per consecutive frame the
mean absolute grey difference (to find the cut from the loading screen) and, between frames ``GAP`` apart, the camera's
rotation from the essential matrix (SIFT, ratio test, RANSAC, known focal from the session's FieldOfView, horizontal,
over the 16:9 trial picture). The rotation of the essential matrix does not depend on how far the scenery is - unlike
the band phase correlation of ``camera_motion`` - as long as the matched points are static.
Masked out of the matching: the own character (centre column), the stored video's name-column mask (pure black), the
map title (bottom-left), the top-right corner, the HUD's corners, the letterbox. Other players and the own character
can still move: RANSAC rejects what does not fit one rigid motion.
Also a CONTROL window per trial: the same length of standing still later (no movement key, no counts, own camera).
Writes <out>/<session>_tNN.json. Skips trials already done. Stops if the game starts.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import common
import cv2
import numpy as np

from deadbymapper.learning.session import SessionData

GAP = 3  # frames between the two views of one rotation (~0.26 s at the stored ~11.5 fps)
E_PX = 1.5  # essential-matrix inlier threshold, px at 1280
STILL_PX = 1.0  # median horizontal flow below this = the camera did not move (the essential matrix is degenerate then)
PRE_S, POST_S = float(os.environ.get("A2_PRE_S", 2.0)), float(os.environ.get("A2_POST_S", 10.0))
# A2_HFOV_16_10: field of view to ASSUME on the laptop's 16:10 sessions instead of the ini's (A2 measured ~95 there)
HFOV_16_10 = float(os.environ.get("A2_HFOV_16_10", 0) or 0)
NO_CONTROL = bool(os.environ.get("A2_NO_CONTROL"))
CTRL_S = 6.0
N_FEAT = 1500
CHAR_BOX = (0.36, 0.12, 0.64, 1.0)
TITLE_BOX = (0.0, 0.72, 0.45, 1.0)
CORNERS = ((0.78, 0.0, 1.0, 0.12), (0.0, 0.0, 0.14, 1.0), (0.80, 0.72, 1.0, 1.0))


def box_rows(h: int, w: int) -> tuple[int, int]:
    if w / h >= 16 / 9 - 0.02:
        return 0, h
    hh = round(w * 9 / 16)
    r0 = (h - hh) // 2
    return r0, r0 + hh


def make_mask(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in (CHAR_BOX, TITLE_BOX, *CORNERS):
        m[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = 0
    black = (gray <= 2).astype(np.uint8)
    black = cv2.dilate(black, np.ones((15, 15), np.uint8))
    m[black > 0] = 0
    return m


def rotation(kp0, d0, kp1, d1, K: np.ndarray, matcher) -> dict | None:
    if d0 is None or d1 is None or len(kp0) < 20 or len(kp1) < 20:
        return None
    mm = matcher.knnMatch(d0, d1, k=2)
    good = [a for a, b in (m for m in mm if len(m) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 25:
        return None
    p0 = np.float32([kp0[g.queryIdx].pt for g in good])
    p1 = np.float32([kp1[g.trainIdx].pt for g in good])
    out: dict = {"n": int(len(good))}
    # pure-rotation fallback / comparison: R = K^-1 H K of the RANSAC homography, made orthonormal
    H, hin = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
    if H is not None:
        M = np.linalg.inv(K) @ H @ K
        u, _s, vt = np.linalg.svd(M)
        Rh = u @ vt
        if np.linalg.det(Rh) < 0:
            Rh = -Rh
        rvh, _ = cv2.Rodrigues(Rh)
        out["yaw_h"] = float(math.degrees(rvh[1, 0]))
        out["inl_h"] = int(hin.sum())
        sel = hin.ravel() > 0
        out["flow_px"] = float(np.median(np.abs(p1[sel, 0] - p0[sel, 0])))
    if out.get("flow_px", 99.0) < STILL_PX:
        out.update(yaw=0.0, pitch=0.0, roll=0.0, still=True)
        return out
    E, inl = cv2.findEssentialMat(p0, p1, K, method=cv2.USAC_MAGSAC, prob=0.999, threshold=E_PX)
    if E is None or E.shape[1] != 3:
        return out
    best = None
    for k in range(E.shape[0] // 3):
        n_in, R, t, _m = cv2.recoverPose(E[3 * k : 3 * k + 3], p0, p1, K, mask=inl.copy())
        if best is None or n_in > best[0]:
            best = (n_in, R, t)
    n_in, R, t = best
    if n_in < 15:
        return out
    rv, _ = cv2.Rodrigues(R)
    out.update(
        yaw=float(math.degrees(rv[1, 0])),
        pitch=float(math.degrees(rv[0, 0])),
        roll=float(math.degrees(rv[2, 0])),
        t=[float(v) for v in t.ravel()],
        inl=int(n_in),
    )
    return out


def measure(sd: SessionData, a: int, b: int, hfov: float, sift, matcher, want_diff: bool) -> dict:
    times, diffs, feats = [], [], []
    prev_small = None
    K = None
    for ts, img in sd.iter_frames(a, b):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        r0, r1 = box_rows(*g.shape)
        g = g[r0:r1]
        if K is None:
            h, w = g.shape
            f = w / 2.0 / math.tan(math.radians(hfov) / 2.0)
            K = np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1]], np.float64)
        small = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        diffs.append(float(np.mean(np.abs(small - prev_small))) if prev_small is not None else 0.0)
        prev_small = small
        times.append(ts)
        kp, d = sift.detectAndCompute(g, make_mask(g))
        feats.append((kp, d))
    rots = []
    for i in range(len(times) - GAP):
        r = rotation(*feats[i], *feats[i + GAP], K, matcher)
        rots.append({"i": i, "t0": times[i], "t1": times[i + GAP], **(r or {})})
    return {
        "times": times,
        "diff": diffs if want_diff else [],
        "rots": rots,
        "focal": float(K[0, 0]) if K is not None else 0,
    }


def control_window(z: dict, dur: float) -> tuple[float, float] | None:
    """First window of ``dur`` s after 20 s: own camera, no movement key, zero counts (the odometry lane's columns)."""
    t = z["t_ms"].astype(float) / 1e3
    still = (z["foreign"] == 0) & ((z["flags"] & 0x0F) == 0) & (z["counts"] == 0) & (z["starved"] == 0)
    run0 = None
    for k in range(len(t)):
        if t[k] < 20 or not still[k]:
            run0 = None
            continue
        if run0 is None:
            run0 = t[k]
        elif t[k] - run0 >= dur:
            return run0, t[k]
    return None


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[2:])
    common.below_normal()
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(nfeatures=N_FEAT)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for p in sorted(common.ODO_PAIRS.glob("*_t??.json")):
        ctx = json.loads(p.read_text(encoding="utf-8"))
        s, tr = ctx["session"], int(ctx["trial"])
        key = f"{s}#{tr}"
        if only and key not in only and s not in only:
            continue
        dst = out / f"{s}_t{tr:02d}.json"
        if dst.exists() or not common.has_video(s):
            continue
        if common.game_running():
            print("game running: stop", flush=True)
            return 2
        a = int(ctx["start_ns"])
        hfov = float(ctx.get("hfov") or 0) or 87.0
        if HFOV_16_10 and hfov < 94:
            hfov = HFOV_16_10
        sd = SessionData(common.RECS / s)
        res = {"session": s, "trial": tr, "start_ns": a, "hfov": hfov, "map_id": ctx.get("map_id", "")}
        try:
            res["swing"] = measure(sd, a - int(PRE_S * 1e9), a + int(POST_S * 1e9), hfov, sift, matcher, True)
            z = common.odo_pairs(s, tr)
            cw = control_window(z, CTRL_S) if z is not None and not NO_CONTROL else None
            if cw is not None:
                res["control_t"] = cw
                res["control"] = measure(sd, a + int(cw[0] * 1e9), a + int(cw[1] * 1e9), hfov, sift, matcher, False)
        finally:
            sd.close()
        dst.write_text(json.dumps(res), encoding="utf-8")
        sw = res["swing"]["rots"]
        print(key, len(res["swing"]["times"]), "frames", sum(1 for r in sw if "yaw" in r), "rotations", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
