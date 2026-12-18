# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): cost per picture / per pair, GPU and two CPU threads. Run alone (nothing else on the GPU).
"""usage: cost_d.py gpu|cpu  ->  ms per picture (LoMa features at the published recipe; MegaLoc 322x322), ms per pair (LoMa matcher,
single and batches of 16; RootSIFT + two_view), peak GPU memory, process peak commit."""
from mcommon import *
import numpy as np, torch, cv2, psutil, glob
dev = sys.argv[1]
torch.set_num_threads(2); cv2.setNumThreads(2)
paths = sorted(glob.glob(str(OUT / "A" / "frames" / "2026-11-10_165507_*.jpg")))
import lomalib, megalib
if dev == "cpu":
    import loma.loma as LM
lm, _ = lomalib.load("cuda" if dev == "gpu" else "cpu"); mg = megalib.load("cuda" if dev == "gpu" else "cpu")
def sync():
    if dev == "gpu": torch.cuda.synchronize()
n_pic = 12 if dev == "gpu" else 4
lomalib.features(lm, paths[0]); sync()
t = time.perf_counter(); F = []
for p in paths[1:1 + n_pic]:
    x, d, _ = lomalib.features(lm, p); k = keep_xy(x); F.append((x[k], d[k]))
sync(); t_feat = (time.perf_counter() - t) / n_pic
imgs = [cv2.imread(p) for p in paths[:n_pic]]
megalib.describe(mg, imgs[:1], "cuda" if dev == "gpu" else "cpu"); sync()
t = time.perf_counter()
for im in imgs: megalib.describe(mg, [im], "cuda" if dev == "gpu" else "cpu")
sync(); t_mega = (time.perf_counter() - t) / len(imgs)
pairs = [(F[i][0], F[i][1], F[j][0], F[j][1]) for i in range(len(F)) for j in range(len(F)) if i != j][: (32 if dev == "gpu" else 8)]
lomalib.match_batch(lm, pairs[:1]); sync()
t = time.perf_counter()
for p in pairs: lomalib.match_batch(lm, [p])
sync(); t_m1 = (time.perf_counter() - t) / len(pairs)
t_m16 = None
if dev == "gpu":
    t = time.perf_counter()
    for c in range(0, len(pairs), 16): lomalib.match_batch(lm, pairs[c:c + 16])
    sync(); t_m16 = (time.perf_counter() - t) / len(pairs)
# essential check (CPU) on LoMa matches
import blib
mi, mj = lomalib.match_batch(lm, pairs[:1])[0]
t = time.perf_counter()
for _ in range(20): blib.essential_check(pairs[0][0][mi], pairs[0][2][mj], 95, 95)
t_ess = (time.perf_counter() - t) / 20
# RootSIFT + two_view (today), CPU only
sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=0.02); clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
mask = np.full((H, W), 255, np.uint8)
for x0, y0, x1, y1 in MASK_RECTS: mask[int(y0*H):int(np.ceil(y1*H)), int(x0*W):int(np.ceil(x1*W))] = 0
t = time.perf_counter(); S_ = []
for im in imgs:
    kp, de = sift.detectAndCompute(clahe.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)), mask)
    S_.append((np.float32([q.pt for q in kp]), blib.rootsift(de)))
t_sift = (time.perf_counter() - t) / len(imgs)
t = time.perf_counter(); n = 0
for i in range(len(S_)):
    for j in range(len(S_)):
        if i != j: blib.two_view(S_[i][0], S_[i][1], 95, S_[j][0], S_[j][1], 95); n += 1
t_tv = (time.perf_counter() - t) / n
pm = psutil.Process().memory_info()
print(json.dumps({"device": dev, "loma_feat_ms_per_pic": round(1000 * t_feat), "megaloc_ms_per_pic": round(1000 * t_mega, 1),
    "loma_match_ms_per_pair_single": round(1000 * t_m1, 1), "loma_match_ms_per_pair_batch16": None if t_m16 is None else round(1000 * t_m16, 1),
    "essential_check_ms": round(1000 * t_ess, 2), "rootsift_ms_per_pic_cpu": round(1000 * t_sift, 1), "two_view_ms_per_pair_cpu": round(1000 * t_tv, 2),
    "kp_after_mask_median": int(np.median([len(f[0]) for f in F])),
    "gpu_peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "gpu" else None,
    "process_private_GB": round(pm.private / 1e9, 2), "process_peak_wset_GB": round(pm.peak_wset / 1e9, 2)}))
