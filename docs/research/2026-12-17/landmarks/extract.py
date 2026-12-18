# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# MegaLoc (MIT; github.com/gmberton/MegaLoc 5fe0dd6, weights gberton/MegaLoc) global descriptors of every kept picture, 3 variants of the
# aggregation (tokens get no weight where masked; the backbone sees the whole picture): masked = HUD / own character, bands = masked +
# sky band + ground band. Plus a colour-only descriptor (the light control). Resumable, one npz per trial.
from lcommon import *
import torch, torch.nn.functional as F, cv2
torch.set_num_threads(2); cv2.setNumThreads(2)
sys.path.insert(0, str(M18 / "dl" / "MegaLoc"))
from megaloc_model import MegaLoc, get_matching_probs
SIDE = 322
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def keep(rects, n=SIDE // 14):
    c = (np.arange(n) + 0.5) / n; xx, yy = np.meshgrid(c, c); k = np.ones((n, n), bool)
    for x0, y0, x1, y1 in rects: k &= ~((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1))
    return torch.from_numpy(k.ravel()).float()
def colour(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = np.ones(img.shape[:2], np.uint8)
    h, w = m.shape
    for x0, y0, x1, y1 in MASK_RECTS: m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    hh = cv2.calcHist([hsv], [0, 1, 2], m, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel(); hh /= max(hh.sum(), 1)
    px = hsv[m > 0].astype(np.float32)
    bands = [hsv[int(a * h):int(b * h)][..., 2].mean() / 255 for a, b in ((0, .3), (.3, .6), (.6, 1))]
    return np.concatenate([np.sqrt(hh), px.mean(0) / 255, px.std(0) / 255, bands]).astype(np.float32)
@torch.inference_mode()
def describe(m, imgs, keeps):
    x = torch.from_numpy(np.stack([b[:, :, ::-1].copy() for b in imgs])).permute(0, 3, 1, 2).float().div(255)
    x = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", antialias=True, align_corners=False)
    x = ((x - MEAN) / STD).cuda()
    feats, tok = m.backbone(x); agg = m.aggregator.agg
    f = agg.cluster_features(feats).flatten(2); p = agg.score(feats).flatten(2); t = agg.token_features(tok)
    p = torch.exp(get_matching_probs(p, agg.dust_bin, 3))[:, :-1, :]
    out = []
    for k in keeps:
        pp = p * k.cuda()[None, None, :]
        g = torch.cat([F.normalize(t, p=2, dim=-1), F.normalize(torch.einsum("bdn,bkn->bdk", f, pp), p=2, dim=1).flatten(1)], dim=-1)
        g = F.normalize(m.aggregator.linear(F.normalize(g, p=2, dim=-1)), p=2, dim=-1)
        out.append(g.half().cpu().numpy())
    return out
if __name__ == "__main__":
    from safetensors.torch import load_file
    guard()
    m = MegaLoc(); m.load_state_dict(load_file(str(SCR / "models" / "megaloc" / "model.safetensors")), strict=True); m = m.eval().cuda()
    keeps = [keep(MASK_RECTS), keep(MASK_RECTS + BANDS)]
    t0 = time.time(); done = 0
    for r in INV:
        dst = FEAT / f"{fk(r['key'])}.npz"
        if dst.exists(): continue
        guard()
        ts, A, B, C, buf = [], [], [], [], []
        for t, img in pictures(r["key"]):
            ts.append(t); buf.append(img); C.append(colour(img))
            if len(buf) == 32:
                a, b = describe(m, buf, keeps); A.append(a); B.append(b); buf = []; guard()
        if buf:
            a, b = describe(m, buf, keeps); A.append(a); B.append(b)
        np.savez(dst, t=np.array(ts), masked=np.concatenate(A), bands=np.concatenate(B), colour=np.stack(C))
        done += len(ts); print(r["key"], len(ts), f"{done / (time.time() - t0):.1f} pic/s", flush=True)
    print("done", done, f"{time.time() - t0:.0f} s")
