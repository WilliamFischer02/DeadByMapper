"""A3: the panorama strip of the opening swing (research output; strips stay in scratch, never in git).

    uv run python a4_strips.py <a2 dir> <out dir> <session#trial> [...]

The frames of the swing (onset to end, A3 table) are put on a cylinder at the camera yaw integrated from the essential
matrix rotations, and blended with a weight that is ZERO on the own character's box, the HUD corners, the map title, the
letterbox and the stored video's name-column mask (pure black, dilated) - those pixels never enter the strip; other frames
fill the scenery behind them. Far scenery lines up; near things ghost (the camera orbits). One single frame from the middle
of the swing is written next to it for the eye comparison.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import a2_swing_frames as a2
import a3_swing_table as a3
import common
import cv2
import numpy as np

from deadbymapper.learning.session import SessionData

W = 640
SHARP = 8.0  # weight power: 1 = average every frame (blurs the parallax), large = the best frame per column


def weight_map(gray: np.ndarray) -> np.ndarray:
    m = a2.make_mask(gray).astype(np.uint8)
    dist = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
    w = np.clip(dist / 25.0, 0, 1)
    h, ww = gray.shape
    central = 1.0 - np.abs(np.arange(ww) - (ww - 1) / 2.0) / (ww / 2.0)  # prefer columns near the middle ...
    return ((w * np.clip(central, 0, 1)[None, :]) ** SHARP).astype(np.float32)  # ... nearly one frame per column


def strip(a2json: Path, out: Path) -> str:
    d = json.loads(a2json.read_text(encoding="utf-8"))
    r = a3.analyse(d)
    if not r or not np.isfinite(r.get("onset", float("nan"))):
        return "no swing"
    a = d["start_ns"]
    tm, rate, _src = a3.rate_series(d["swing"]["rots"], a, "E")
    rate = a3.despike(tm, rate)
    ok = np.isfinite(rate)
    lo, hi = r["onset"] - 0.3, r["end"] + 0.1
    grid = np.arange(lo, hi + 0.01, 0.01)
    cum = np.cumsum(np.interp(grid, tm[ok], rate[ok], left=0, right=0)) * 0.01  # deg, E sign (+ = camera turns left)
    hfov = d["hfov"]
    f = W / 2.0 / math.tan(math.radians(hfov) / 2.0)
    total = abs(cum[-1])
    Wc = int(math.radians(total + hfov + 10) * f)
    sd = SessionData(common.RECS / d["session"])
    geo = None
    acc = wsum = None
    mid = None
    tmid = (lo + hi) / 2
    try:
        for ts, img in sd.iter_frames(a + int(lo * 1e9), a + int(hi * 1e9)):
            t = (ts - a) / 1e9
            r0, r1 = a2.box_rows(*img.shape[:2])
            img = img[r0:r1]
            img = cv2.resize(img, (W, round(img.shape[0] * W / img.shape[1])), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if geo is None:
                from deadbymapper.perception.body_motion import FlowGeometry

                geo = FlowGeometry(gray.shape[0], gray.shape[1], hfov)
                Hc, wc = gray.shape[0], geo.mapx.shape[1]
                acc = np.zeros((Hc, Wc, 3), np.float32)
                wsum = np.zeros((Hc, Wc), np.float32)
            wm = weight_map(gray)
            cyl = cv2.remap(img, geo.mapx, geo.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            wcyl = cv2.remap(wm, geo.mapx, geo.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            psi = float(np.interp(t, grid, cum))  # camera turned LEFT by psi: scenery moves right in the picture
            x0 = int(round(-math.radians(psi) * f)) + (Wc - wc) // 2 + int(math.radians(cum[-1] / 2) * f)
            xa, xb = max(0, x0), min(Wc, x0 + wc)
            if xb <= xa:
                continue
            acc[:, xa:xb] += cyl[:, xa - x0 : xb - x0].astype(np.float32) * wcyl[:, xa - x0 : xb - x0, None]
            wsum[:, xa:xb] += wcyl[:, xa - x0 : xb - x0]
            if mid is None and t >= tmid:
                mid = img.copy()
                mm = a2.make_mask(gray) == 0
                mid[mm] = (mid[mm] * 0.25).astype(np.uint8)  # what the strip leaves out, darkened
    finally:
        sd.close()
    pano = (acc / np.maximum(wsum, 1e-3)[..., None]).clip(0, 255).astype(np.uint8)
    pano[wsum < 1e-6] = 0
    cols = np.flatnonzero(wsum.max(0) > 1e-6)
    if len(cols):
        pano = pano[:, cols[0] : cols[-1] + 1]
    key = f"{d['session']}_t{d['trial']:02d}"
    cv2.imwrite(str(out / f"{key}_strip.jpg"), pano, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if mid is not None:
        cv2.imwrite(str(out / f"{key}_mid.jpg"), mid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return f"{key}: {total:.0f} deg, strip {pano.shape[1]} px"


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if common.game_running():
        print("game running")
        return 2
    common.below_normal()
    cv2.setNumThreads(2)
    for k in sys.argv[3:]:
        s, tr = k.split("#")
        p = src / f"{s}_t{int(tr):02d}.json"
        print(strip(p, out) if p.exists() else f"{k}: no A2 file", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
