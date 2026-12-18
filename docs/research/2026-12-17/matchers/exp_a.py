# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; reads only the lane's scratch frames.
"""Experiment A: same-place returns within a trial (the m14/odometry bench, 'places_match.py' scoring copied unchanged):
per stop pair the best frame pair (<= ~6 x 6 frames per stop) of MAGSAC fundamental-matrix inliers (1.5 px) and their 'spread'
(8x4 grid cells, at most 3 inliers per cell, only inliers that moved > 3 px). Accept above the highest different-place score.
Methods: ORB (the old bench, re-run here on the rebuilt frames, grey + place_mask blacked out as before) as a faithfulness check;
LoMa-B (commercial weights) on the colour frame with the name column blacked out only, keypoints in place_mask dropped before the
matcher; MegaLoc cosine (plain / masked) as a ranking only. Out: A/scores.json"""
from mcommon import *
import numpy as np, cv2, torch
cv2.setNumThreads(2); torch.set_num_threads(2)
from deadbymapper.perception.place import place_mask
import lomalib, megalib
GRID = (8, 4)
def spread_c(pts, w=640, h=360):
    cx = np.clip((pts[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1)
    cy = np.clip((pts[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
    return int(np.minimum(np.bincount(cx * GRID[1] + cy, minlength=32), 3).sum())
def geo_score(p1, p2):
    if len(p1) < 12: return 0, 0
    F, m = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.5, 0.999, 2000)
    if F is None or m is None: return 0, 0
    m = m.ravel().astype(bool)
    moved = np.hypot(*(p1[m] - p2[m]).T) > 3.0
    return int(m.sum()), spread_c(p1[m][moved])
PM = place_mask(H, W)
orb = cv2.ORB_create(nfeatures=1024, fastThreshold=10, edgeThreshold=15, patchSize=15)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
meta = [s for s in json.loads((OUT / "A" / "meta.json").read_text()) if s["n"] > 0]
lm, rep = lomalib.load(); mg = megalib.load()
print("loma load", {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}, flush=True)
feats = {}
for s in meta:
    guard()
    xs, os_, imgs = [], [], []
    for i in range(s["n"]):
        p = OUT / "A" / "frames" / f"{s['sid']}_{s['k']:02d}_{i:02d}.jpg"
        img = cv2.imread(str(p)); imgs.append(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); g[PM == 0] = 0
        kp, d = orb.detectAndCompute(g, (g > 0).astype(np.uint8) * 255)
        os_.append((np.array([q.pt for q in kp], np.float32) if kp else np.zeros((0, 2), np.float32), d))
        x, de, _ = lomalib.features(lm, p)
        k = PM[np.clip(x[:, 1].astype(int), 0, H - 1), np.clip(x[:, 0].astype(int), 0, W - 1)] > 0
        xs.append((x[k], de[k]))
    gp, gm = megalib.describe(mg, imgs)
    feats[(s["sid"], s["k"])] = (xs, os_, s["pid"], float(s["a"]), gp.astype(np.float32), gm.astype(np.float32))
print(len(feats), "stops,", sum(len(v[0]) for v in feats.values()), "frames", flush=True)
def sub(n): return list(range(0, n, max(1, n // 6)))
rows = []
keys = list(feats)
for x in range(len(keys)):
    for y in range(x + 1, len(keys)):
        ka, kb = keys[x], keys[y]
        if ka[0] != kb[0]: continue
        pa, pb = feats[ka][2], feats[kb][2]
        if (pa and pa.endswith("~")) or (pb and pb.endswith("~")):
            if pa and pb and pa.rstrip("~") == pb.rstrip("~"): continue
        same = bool(pa) and pa == pb and not pa.endswith("~")
        gap = abs(feats[kb][3] - feats[ka][3])
        A, B = feats[ka], feats[kb]
        ia, ib = sub(len(A[0])), sub(len(B[0]))
        so, sl = (0, 0), (0, 0)
        jobs = []
        for i in ia:
            for j in ib:
                (k1, d1), (k2, d2) = A[1][i], B[1][j]
                if d1 is not None and d2 is not None and len(k1) >= 12 and len(k2) >= 12:
                    mm = [p[0] for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance and p[0].distance <= 64]
                    s_ = geo_score(np.float32([k1[q.queryIdx] for q in mm]).reshape(-1, 2), np.float32([k2[q.trainIdx] for q in mm]).reshape(-1, 2))
                    if s_[1] > so[1]: so = s_
                jobs.append((i, j))
        res = []
        for c in range(0, len(jobs), 16):
            res += lomalib.match_batch(lm, [(A[0][i][0], A[0][i][1], B[0][j][0], B[0][j][1]) for i, j in jobs[c:c + 16]])
        for (i, j), (mi, mj) in zip(jobs, res):
            s_ = geo_score(A[0][i][0][mi].astype(np.float32), B[0][j][0][mj].astype(np.float32))
            if s_[1] > sl[1] or (s_[1] == sl[1] and s_[0] > sl[0]): sl = s_
        cp = float((A[4] @ B[4].T).max()); cm = float((A[5] @ B[5].T).max())
        rows.append({"sid": ka[0], "a": ka[1], "b": kb[1], "same": same, "gap": round(gap, 1), "orb": so, "loma": sl, "mega_plain": cp, "mega_masked": cm})
        print(f"{ka[0][-6:]} {ka[1]:2d}-{kb[1]:2d} same={int(same)} gap={gap:6.1f}  orb {so[1]:2d} ({so[0]:3d})  loma {sl[1]:2d} ({sl[0]:4d})  mega {cp:.3f}/{cm:.3f}", flush=True)
(OUT / "A" / "scores.json").write_text(json.dumps(rows))
