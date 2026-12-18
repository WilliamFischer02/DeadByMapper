# ruff: noqa
# Research helpers of lane m18/matchers (2026-12-17), experiment B: per-trial features, shortlists, the geometric check.
from mcommon import *
import numpy as np, cv2, math
from deadbymapper.perception.cross_trial_links import two_view, k_matrix, rootsift, RANSAC_PX
CAT = {t["key"]: t for t in json.loads((OUT / "B" / "catalogue.json").read_text())}
FD = OUT / "B" / "feat"
_vm = np.load(LM / "vlad_model.npz"); CEN, MU, P = _vm["centers"], _vm["mu"], _vm["P"]
def fk(key): return key.replace("#", "-")
def vlad(desc):  # m17 xl.py / m15 recipe, unchanged
    v = np.zeros_like(CEN)
    if len(desc):
        d2 = (desc**2).sum(1)[:, None] - 2*desc@CEN.T + (CEN**2).sum(1)[None]; a = np.argmin(d2, axis=1)
        for c in np.unique(a): v[c] = (desc[a == c] - CEN[c]).sum(0)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); v = v.ravel(); v = np.sign(v)*np.sqrt(np.abs(v)); v /= max(np.linalg.norm(v), 1e-9)
    g = (v - MU) @ P.T; return (g / max(np.linalg.norm(g), 1e-9)).astype(np.float32)
_sc = {}
def sift(key):
    """-> list per catalogue frame of (pts px, RootSIFT) with the mask applied, and VLAD matrix (cached)."""
    if key in _sc: return _sc[key]
    t = CAT[key]; z = np.load(t["sift"]); ids, n, kp, de = z["ids"], z["n"], z["kp"].astype(np.float32), z["desc"]
    f = {}; off = 0
    for i, k in zip(ids, n):
        a, d = kp[off:off + k, :2], de[off:off + k]; off += k
        keep = keep_xy(a); f[int(i)] = (a[keep].copy(), rootsift(d[keep]))
    fr = [f.get(int(x["id"]), (np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))) for x in t["frames"]]
    vp = FD / f"{fk(key)}.vlad.npy"
    if vp.exists(): G = np.load(vp)
    else: G = np.stack([vlad(r) for _, r in fr]); np.save(vp, G)
    _sc.clear(); _sc[key] = (fr, G)  # keep memory small: one trial cached (callers hold their own refs)
    return fr, G
def mega(key):
    z = np.load(FD / f"{fk(key)}.mega.npz"); return z["plain"].astype(np.float32), z["masked"].astype(np.float32)
def loma(key):
    z = np.load(FD / f"{fk(key)}.loma.npz"); n = z["n"]; off = np.concatenate([[0], np.cumsum(n)])
    kp, de = z["kp"], z["desc"]
    return [(kp[off[i]:off[i + 1]], de[off[i]:off[i + 1]]) for i in range(len(n))]
def ready(key): return (FD / f"{fk(key)}.loma.npz").exists() and (FD / f"{fk(key)}.mega.npz").exists()
def topk(sim, K):
    """candidate (i, j) -> rank (0-based) of the better of the two directions, for top-K both ways."""
    c = {}
    if sim.size == 0: return c
    K = min(K, sim.shape[1]); ra = np.argsort(-sim, axis=1)[:, :K]
    for i in range(sim.shape[0]):
        for r, j in enumerate(ra[i]): c[(i, int(j))] = min(c.get((i, int(j)), 99), r)
    K2 = min(K, sim.shape[0]); rb = np.argsort(-sim, axis=0)[:K2]
    for j in range(sim.shape[1]):
        for r, i in enumerate(rb[:, j]): c[(int(i), j)] = min(c.get((int(i), j), 99), r)
    return c
def essential_check(pa, pb, hfov_a, hfov_b, width=640):
    """two_view's geometric check (cross_trial_links._essential, after its descriptor matching) on given correspondences
    -> (inliers, x-spread of the inliers in a)."""
    if len(pa) < 12: return 0, 0.0
    ka, kb = k_matrix(hfov_a, width), k_matrix(hfov_b, width)
    an = (np.float64(pa) - ka[:2, 2]) / ka[0, 0]; bn = (np.float64(pb) - kb[:2, 2]) / kb[0, 0]
    thr = RANSAC_PX * (width / 640.0) / (0.5 * (ka[0, 0] + kb[0, 0]))
    try:
        E, inl = cv2.findEssentialMat(an, bn, np.eye(3), cv2.USAC_MAGSAC, 0.999, thr)
        if E is None or inl is None or E.shape != (3, 3): return 0, 0.0
        cv2.recoverPose(E, an, bn, np.eye(3), mask=inl.copy())
    except cv2.error:
        return 0, 0.0
    ok = inl.ravel().astype(bool)
    if not ok.any(): return 0, 0.0
    xs = np.float64(pa)[ok, 0]
    return int(ok.sum()), float((np.percentile(xs, 90) - np.percentile(xs, 10)) / width)
