"""A3: do swing strips of the same map show the same place? (MEASURED). Research only.

uv run python a6_strip_match.py <strips dir>

For every pair of strips: geometric matches (SIFT, ratio 0.75, fundamental matrix by USAC_MAGSAC, inliers) and a
colour-only score (HSV histogram correlation). Pairs are grouped as same map / same realm, other map / other realm.
If the starts repeated, same-map pairs would carry many more verified matches than same-realm pairs; if the colour score
alone separates them as well, the "match" is the realm's palette, not a place. Nothing is stored.
"""

from __future__ import annotations

import itertools
import statistics as st
import sys
from pathlib import Path

import common
import cv2
import numpy as np

MIN_INLIERS = 25  # GUESS, written before the run: a pair "matches" with at least this many verified inliers


def load(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    im = cv2.imread(str(p))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    mask = (cv2.erode((g > 6).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255).astype(np.uint8)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], mask, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(h, h)
    return g, mask, h


def main() -> int:
    d = Path(sys.argv[1])
    paths = sorted(d.glob("*_strip.jpg"))
    sift = cv2.SIFT_create(4000)
    feats = {}
    maps = {}
    for p in paths:
        key = p.name.replace("_strip.jpg", "")
        s, t = key.rsplit("_t", 1)
        tl = [x for x in common.trials(s)]
        maps[key] = (tl[int(t)].get("map_id") or common.meta(s).get("map_id") or "?") if tl else "?"
        g, m, h = load(p)
        kp, de = sift.detectAndCompute(g, m)
        feats[key] = (kp, de, h)
    bf = cv2.BFMatcher()
    rows = {"same map": [], "same realm": [], "other realm": []}
    detail = []
    for a, b in itertools.combinations(sorted(feats), 2):
        ma, mb = maps[a], maps[b]
        if "?" in (ma, mb):
            continue
        cls = "same map" if ma == mb else ("same realm" if ma.split(".")[0] == mb.split(".")[0] else "other realm")
        ka, da, ha = feats[a]
        kb, db, hb = feats[b]
        inl = 0
        if da is not None and db is not None and len(da) > 10 and len(db) > 10:
            good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
            if len(good) >= 8:
                pa = np.float32([ka[m.queryIdx].pt for m in good])
                pb = np.float32([kb[m.trainIdx].pt for m in good])
                _F, msk = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 1.5, 0.999)
                inl = int(msk.sum()) if msk is not None else 0
        col = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
        rows[cls].append((inl, col))
        if cls != "other realm" or inl >= MIN_INLIERS:
            detail.append((cls, a, b, ma + " / " + mb if ma != mb else ma, inl, col))
    for cls, v in rows.items():
        if not v:
            continue
        i = [x[0] for x in v]
        c = [x[1] for x in v]
        print(
            f"{cls:12s} pairs {len(v):3d}  inliers median {st.median(i):5.1f} max {max(i):4d}  "
            f">= {MIN_INLIERS}: {sum(x >= MIN_INLIERS for x in i)}  colour corr median {st.median(c):.2f}"
        )
    print()
    for r in sorted(detail):
        cls, a, b, m, inl, col = r
        print(f"{cls:10s} {a} {b} {m:36s} inliers {inl:4d} colour {col:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
