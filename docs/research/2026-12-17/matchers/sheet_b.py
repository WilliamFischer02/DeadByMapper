# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): contact sheets (scratch only, never in git) of the strongest verified matches.
"""usage: sheet_b.py <method name from ana_b.METHODS> <kind: same_map|null> <n> <tag>
Strongest frame pairs by verified inliers, at most one per (trial pair, 20 s of the first trial); inlier lines redrawn.
Out: B/sheets/<tag>_<k>.jpg (8 tiles each) and B/sheets/<tag>.json (the list, for the eye count)."""
from blib import *
import ana_b, torch
meth, kind, N, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cands = []
for ka, kb, k, fold, m in ana_b.P:
    if (kind == "same_map") != (k == "same_map"): continue
    rows, s = ana_b.frame_scores(m, meth)
    for r, v in zip(rows, s):
        if v > 0: cands.append((float(v), ka, kb, k, int(r[0]), int(r[1])))
cands.sort(reverse=True)
pick = []
for c in cands:
    if any(p[1] == c[1] and p[2] == c[2] and abs(CAT[c[1]]["frames"][c[4]]["t"] - CAT[p[1]]["frames"][p[4]]["t"]) < 20 for p in pick): continue
    pick.append(c)
    if len(pick) >= N: break
use_loma = meth.startswith("LoMa")
if use_loma:
    import lomalib
    lm, _ = lomalib.load(); del lm._descriptor, lm._detector
SD = OUT / "B" / "sheets"; SD.mkdir(exist_ok=True)
def inl_mask(pa, pb, ha, hb):
    ka_, kb_ = k_matrix(ha, 640), k_matrix(hb, 640)
    an = (np.float64(pa) - ka_[:2, 2]) / ka_[0, 0]; bn = (np.float64(pb) - kb_[:2, 2]) / kb_[0, 0]
    thr = RANSAC_PX / (0.5 * (ka_[0, 0] + kb_[0, 0]))
    E, inl = cv2.findEssentialMat(an, bn, np.eye(3), cv2.USAC_MAGSAC, 0.999, thr)
    return inl.ravel().astype(bool) if inl is not None else np.zeros(len(pa), bool)
tiles, info = [], []
for n, (v, ka, kb, k, i, j) in enumerate(pick):
    ta, tb = CAT[ka], CAT[kb]
    if use_loma:
        A, B = loma(ka)[i], loma(kb)[j]
        (mi, mj), = lomalib.match_batch(lm, [(A[0], A[1], B[0], B[1])]); pa, pb = A[0][mi], B[0][mj]
    else:
        import match_b
        fa, _ = sift(ka); fa = list(fa); fb, _ = sift(kb); fb = list(fb)
        mi, mj = match_b.ratio_match_gpu(fa[i][1], fb[j][1]); pa, pb = fa[i][0][mi], fb[j][0][mj]
    msk = inl_mask(pa, pb, ta["hfov"], tb["hfov"])
    t = np.hstack([cv2.imread(ta["frames"][i]["path"]), cv2.imread(tb["frames"][j]["path"])])
    for (x1, y1), (x2, y2) in list(zip(pa[msk], pb[msk]))[::max(1, int(msk.sum()) // 40)]:
        cv2.line(t, (int(x1), int(y1)), (int(x2) + 640, int(y2)), (0, 255, 255), 1)
    lab = f"#{n} {ta['map'].split('.')[1][:18]} {ka[11:17]} t{ta['frames'][i]['t']:.0f} | {tb['map'].split('.')[1][:18]} {kb[11:17]} t{tb['frames'][j]['t']:.0f} | inl {int(v)}"
    cv2.rectangle(t, (0, 0), (1280, 26), (0, 0, 0), -1); cv2.putText(t, lab, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    tiles.append(cv2.resize(t, (960, 270))); info.append({"n": n, "score": v, "a": ka, "b": kb, "kind": k, "ta": ta["frames"][i]["t"], "tb": tb["frames"][j]["t"], "map_a": ta["map"], "map_b": tb["map"]})
for s in range(0, len(tiles), 6):
    cv2.imwrite(str(SD / f"{tag}_{s // 6}.jpg"), np.vstack(tiles[s:s + 6]), [cv2.IMWRITE_JPEG_QUALITY, 80])
(SD / f"{tag}.json").write_text(json.dumps(info, indent=1))
print(len(pick), "tiles")
