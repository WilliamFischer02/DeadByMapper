# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; writes to the lane's scratch only.
from mcommon import *
import time, numpy as np, torch, lomalib, glob
m, rep = lomalib.load()
print({k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()})
fs = sorted(glob.glob(str(OUT / "A" / "frames" / "2026-11-10_165507_07_*.jpg")))[:2] + sorted(glob.glob(str(OUT / "A" / "frames" / "2026-11-10_165507_08_*.jpg")))[:1]
F = []
for p in fs:
    t = time.perf_counter(); F.append(lomalib.features(m, p)); torch.cuda.synchronize(); print("feat", round((time.perf_counter()-t)*1000), "ms", F[-1][0].shape, F[-1][2])
for i, j in ((0, 1), (0, 2)):
    xa, da, _ = F[i]; xb, db, _ = F[j]
    ka, kb = keep_xy(xa), keep_xy(xb)
    t = time.perf_counter(); ia, ib = lomalib.match(m, xa[ka], da[ka], xb[kb], db[kb]); torch.cuda.synchronize(); print("match", round((time.perf_counter()-t)*1000), "ms", ka.sum(), kb.sum(), len(ia))
for _ in range(3):
    t = time.perf_counter(); ia, ib = lomalib.match(m, xa[ka], da[ka], xb[kb], db[kb]); torch.cuda.synchronize(); print("match", round((time.perf_counter()-t)*1000), "ms")
    t = time.perf_counter(); lomalib.features(m, fs[0]); torch.cuda.synchronize(); print("feat", round((time.perf_counter()-t)*1000), "ms")
print("gpu max MB", torch.cuda.max_memory_allocated() / 1e6)
