# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# EYE check (scratch only): per map, the 12 held-out pictures the realm classifier gives their own map with the highest probability.
from lcommon import *
import cv2, pickle, warnings, zipfile
warnings.filterwarnings("ignore")
from sheets import picture, label
kind = sys.argv[1]; C = pickle.load(open(L / f"cache_{kind}.pkl", "rb")); out = L / "sheets"; out.mkdir(exist_ok=True)
for realm, c in C.items():
    if len(c["maps"]) < 2: continue
    for M in c["maps"]:
        cand = []
        for X, p in c["outer"].items():
            if p is None or c["labels"][X] != M: continue
            t = np.load(FEAT / f"{fk(X)}.npz")["t"]; y = c["maps"].index(M)
            for i in np.argsort(-p[:, y])[:6]: cand.append((float(p[i, y]), X, int(i), float(t[i])))
        cand = sorted(cand, reverse=True)[:12]
        if not cand: continue
        tiles = [label(picture(X, i), f"{X[5:16]} t{t:.0f} p{pp:.2f}") for pp, X, i, t in cand]
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"conf_{kind}_{M.split('.')[1]}.jpg"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(M, [round(x[0], 2) for x in cand[:6]])
