# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; writes to the lane's scratch only.
from mcommon import *
import time, numpy as np, torch, lomalib, glob
m, rep = lomalib.load()
fs = sorted(glob.glob(str(OUT / "A" / "frames" / "2026-11-10_165507_*.jpg")))[:40]
F = []
for p in fs:
    x, d, _ = lomalib.features(m, p); k = keep_xy(x); F.append((x[k], d[k]))
pairs = [(F[i][0], F[i][1], F[j][0], F[j][1]) for i in range(0, 40, 2) for j in (i + 1, (i + 7) % 40)]
t = time.perf_counter(); single = [lomalib.match(m, *p) for p in pairs]; torch.cuda.synchronize(); ts = time.perf_counter() - t
for bs in (8, 16, 32):
    torch.cuda.synchronize(); t = time.perf_counter(); bat = []
    for i in range(0, len(pairs), bs): bat += lomalib.match_batch(m, pairs[i:i + bs])
    torch.cuda.synchronize(); tb = time.perf_counter() - t
    agree = [len(set(zip(a[0].tolist(), a[1].tolist())) & set(zip(b[0].tolist(), b[1].tolist()))) / max(1, len(set(zip(a[0].tolist(), a[1].tolist())) | set(zip(b[0].tolist(), b[1].tolist())))) for a, b in zip(single, bat)]
    print(f"bs {bs}: single {1000*ts/len(pairs):.1f} ms/pair, batched {1000*tb/len(pairs):.1f} ms/pair; match-set IoU min {min(agree):.3f} mean {np.mean(agree):.3f}; n single {[len(a[0]) for a in single[:6]]} batched {[len(b[0]) for b in bat[:6]]}")
print("gpu max MB", torch.cuda.max_memory_allocated() / 1e6)
