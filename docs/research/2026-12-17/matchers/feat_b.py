# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): per trial LoMa-B keypoints/descriptors (commercial weights) and MegaLoc descriptors.
"""LoMa: the published path recipe (detector on the picture resized to 1024 px long side, descriptor on 784x784) in batches; keypoints in
the HUD / name / own-character mask (mcommon.MASK_RECTS) are dropped after detection. MegaLoc: plain + token-masked, 322x322.
Out: B/feat/<key>.loma.npz (n, kp px float32, desc float16), B/feat/<key>.mega.npz (plain, masked float16). Resumable per trial."""
from mcommon import *
import numpy as np, torch, cv2
from PIL import Image
cv2.setNumThreads(2); torch.set_num_threads(2)
import lomalib, megalib
D = OUT / "B" / "feat"; D.mkdir(parents=True, exist_ok=True)
cat = json.loads((OUT / "B" / "catalogue.json").read_text())
torch.cuda.set_per_process_memory_fraction(0.80)
lm, rep = lomalib.load(); mg = megalib.load()
print("loma weights:", {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}, flush=True)
import loma.loma as LM
dev = LM.device
def load_pair(p):
    im = Image.open(p).convert("RGB"); w0, h0 = im.size
    s = 1024 / max(w0, h0); Wd, Hd = int((s * w0) // 8 * 8), int((s * h0) // 8 * 8)
    a = torch.from_numpy(np.array(im.resize((Wd, Hd))) / 255.0).permute(2, 0, 1).float()
    b = torch.from_numpy(np.array(im.resize((784, 784))) / 255.0).permute(2, 0, 1).float()
    return a, b, (h0, w0)
@torch.inference_mode()
def loma_batch(paths, nk=2048):
    A, Bs, sz = zip(*[load_pair(p) for p in paths])
    kp = lm._detector.detect(torch.stack(A).to(dev), num_keypoints=nk)["keypoints"]
    de = lm._descriptor.describe_keypoints(torch.stack(Bs).to(dev), kp)["descriptions"]
    out = []
    for i, (h, w) in enumerate(sz):
        xy = LM.to_pixel_coords(kp[i], h, w).float().cpu().numpy(); d = de[i].half().cpu().numpy()
        k = keep_xy(xy, w, h); out.append((xy[k], d[k]))
    return out
if __name__ == "__main__":
    # equivalence check of the batched recipe against the published single-picture call
    p0 = cat[0]["frames"][0]["path"]
    x1, d1, _ = lomalib.features(lm, p0); k1 = keep_xy(x1)
    (x2, d2), = loma_batch([p0])
    print("batched vs path: kp", len(x2), int(k1.sum()), "max kp diff px", float(np.abs(x2 - x1[k1]).max()) if len(x2) == k1.sum() else "n differs", flush=True)
    pr = json.loads((OUT / "B" / "pairs.json").read_text())["order"]
    need = []
    for ka, kb, *_ in pr:
        for k in (ka, kb):
            if k not in need: need.append(k)
    cat = sorted(cat, key=lambda t: need.index(t["key"]) if t["key"] in need else 999)  # trials of the positive pairs first
    t_l = t_m = 0.0; nf = 0
    for t in cat:
        dst = D / f"{t['key'].replace('#', '-')}.loma.npz"
        if dst.exists() and (D / f"{t['key'].replace('#', '-')}.mega.npz").exists(): continue
        guard()
        paths = [f["path"] for f in t["frames"]]
        L, P, Q = [], [], []
        for c in range(0, len(paths), 2):
            guard()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            L += loma_batch(paths[c:c + 2])
            torch.cuda.synchronize(); t1 = time.perf_counter()
            pl, ms = megalib.describe(mg, [cv2.imread(p) for p in paths[c:c + 2]])
            torch.cuda.synchronize(); t2 = time.perf_counter()
            P.append(pl); Q.append(ms); t_l += t1 - t0; t_m += t2 - t1; nf += len(paths[c:c + 2])
        n = np.array([len(x) for x, _ in L], np.int32)
        np.savez(dst, n=n, kp=np.concatenate([x for x, _ in L]).astype(np.float32), desc=np.concatenate([d for _, d in L]))
        np.savez(D / f"{t['key'].replace('#', '-')}.mega.npz", plain=np.concatenate(P), masked=np.concatenate(Q))
        print(t["key"], t["map"].split(".")[1], len(paths), "frames, kp median", int(np.median(n)), f"| loma {1000*t_l/nf:.0f} ms/pic, mega {1000*t_m/nf:.0f} ms/pic, gpu max {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
