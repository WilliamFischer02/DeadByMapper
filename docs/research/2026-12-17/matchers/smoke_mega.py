# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; writes to the lane's scratch only.
from mcommon import *
import time, numpy as np, torch, cv2, glob, megalib
m = megalib.load()
fs = sorted(glob.glob(str(OUT / "A" / "frames" / "*.jpg")))[:64]
imgs = [cv2.imread(p) for p in fs]
# check plain path == published forward
x = torch.from_numpy(np.stack([b[:, :, ::-1].copy() for b in imgs[:4]])).permute(0, 3, 1, 2).float().div(255)
import torch.nn.functional as F
x = F.interpolate(x, size=(322, 322), mode="bilinear", antialias=True, align_corners=False)
x = ((x - megalib.MEAN) / megalib.STD).cuda()
with torch.inference_mode(): ref = m(x).cpu().numpy()
pl, ms = megalib.describe(m, imgs[:4])
print("plain vs published max abs diff", float(np.abs(ref - pl.astype(np.float32)).max()), "plain.masked cos", (pl.astype(np.float32) * ms.astype(np.float32)).sum(1))
for bs in (1, 16, 32):
    torch.cuda.synchronize(); t = time.perf_counter()
    for i in range(0, 64, bs): megalib.describe(m, imgs[i:i + bs])
    torch.cuda.synchronize(); print("bs", bs, round((time.perf_counter() - t) * 1000 / 64, 1), "ms/picture")
print("gpu max MB", torch.cuda.max_memory_allocated() / 1e6)
