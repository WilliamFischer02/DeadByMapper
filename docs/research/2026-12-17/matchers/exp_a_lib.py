# ruff: noqa
import numpy as np, cv2
GRID = (8, 4)
def spread_c(pts, w=640, h=360):
    cx = np.clip((pts[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1); cy = np.clip((pts[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
    return int(np.minimum(np.bincount(cx * GRID[1] + cy, minlength=32), 3).sum())
def geo_full(p1, p2):
    if len(p1) < 12: return 0, 0, np.zeros(len(p1), bool)
    F, m = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.5, 0.999, 2000)
    if F is None or m is None: return 0, 0, np.zeros(len(p1), bool)
    m = m.ravel().astype(bool); moved = np.hypot(*(p1[m] - p2[m]).T) > 3.0
    return int(m.sum()), spread_c(p1[m][moved]), m
