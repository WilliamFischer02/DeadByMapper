# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): LoMa CPU cost, two threads, fp32 (published CPU path uses bf16 autocast).
from mcommon import *
import sys, numpy as np, torch, glob, psutil
torch.set_num_threads(2)
import lomalib
import loma.loma as LM
paths = sorted(glob.glob(str(OUT / "A" / "frames" / "2026-11-10_165507_*.jpg")))
t = time.perf_counter(); lm, _ = lomalib.load("cpu"); print("load s", round(time.perf_counter() - t), flush=True)
if sys.argv[1:] == ["fp32"]:
    LM.amp_dtype = torch.float32; lm.cfg.mp = False
    for mod in list(sys.modules.values()):
        if mod and getattr(mod, "__name__", "").startswith("loma") and hasattr(mod, "amp_dtype"): mod.amp_dtype = torch.float32
F = []
for p in paths[:2]:
    t = time.perf_counter(); x, d, _ = lomalib.features(lm, p); k = keep_xy(x); F.append((x[k], d[k]))
    print("loma features cpu s/pic", round(time.perf_counter() - t, 1), len(x), flush=True)
for _ in range(3):
    t = time.perf_counter(); lomalib.match_batch(lm, [(F[0][0], F[0][1], F[1][0], F[1][1])])
    print("loma matcher cpu ms/pair", round(1000 * (time.perf_counter() - t)), flush=True)
mi = psutil.Process().memory_info(); print("private GB", round(mi.private / 1e9, 2), "peak wset GB", round(mi.peak_wset / 1e9, 2), flush=True)
