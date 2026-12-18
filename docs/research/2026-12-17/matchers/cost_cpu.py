# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): CPU cost, two threads, printed step by step (CUDA hidden).
from mcommon import *
import numpy as np, torch, cv2, glob, psutil
torch.set_num_threads(2); cv2.setNumThreads(2)
import lomalib, megalib
paths = sorted(glob.glob(str(OUT / "A" / "frames" / "2026-11-10_165507_*.jpg")))
mg = megalib.load("cpu")
imgs = [cv2.imread(p) for p in paths[:4]]
megalib.describe(mg, imgs[:1], "cpu")
t = time.perf_counter()
for im in imgs[1:4]: megalib.describe(mg, [im], "cpu")
print("megaloc cpu ms/pic", round(1000 * (time.perf_counter() - t) / 3), flush=True)
lm, _ = lomalib.load("cpu")
F = []
for p in paths[:2]:
    t = time.perf_counter(); x, d, _ = lomalib.features(lm, p); k = keep_xy(x); F.append((x[k], d[k]))
    print("loma features cpu s/pic", round(time.perf_counter() - t, 1), flush=True)
for _ in range(3):
    t = time.perf_counter(); lomalib.match_batch(lm, [(F[0][0], F[0][1], F[1][0], F[1][1])])
    print("loma matcher cpu ms/pair", round(1000 * (time.perf_counter() - t)), flush=True)
print("private GB", round(psutil.Process().memory_info().private / 1e9, 2), "peak wset GB", round(psutil.Process().memory_info().peak_wset / 1e9, 2), flush=True)
