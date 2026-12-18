# ruff: noqa
# Research helper of lane m18/matchers (2026-12-17): MegaLoc (github.com/gmberton/MegaLoc, MIT; weights gberton/MegaLoc on Hugging Face, MIT tag),
# loaded from the local model.safetensors with a strict state-dict check. Two descriptors per picture: "plain" (the published model, 322x322)
# and "masked" (the same forward, but tokens whose centre lies in the HUD / own-character mask get no weight in the aggregation).
import sys, torch, numpy as np
import torch.nn.functional as F
from mcommon import MODELS, OUT, MASK_RECTS
sys.path.insert(0, str(OUT / "dl" / "MegaLoc"))
from megaloc_model import MegaLoc, get_matching_probs  # noqa: E402
SIDE = 322
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def load(device="cuda"):
    from safetensors.torch import load_file
    m = MegaLoc()
    sd = load_file(str(MODELS / "megaloc" / "model.safetensors"))
    m.load_state_dict(sd, strict=True)  # raises on any missing / unexpected key
    return m.eval().to(device)
def token_keep(n=SIDE // 14):
    c = (np.arange(n) + 0.5) / n
    xx, yy = np.meshgrid(c, c)
    k = np.ones((n, n), bool)
    for x0, y0, x1, y1 in MASK_RECTS:
        k &= ~((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1))
    return torch.from_numpy(k.ravel())
@torch.inference_mode()
def describe(m, bgr_list, device="cuda"):
    """list of BGR uint8 pictures (any size, 16:9) -> (plain [B,8448], masked [B,8448]) float16 numpy."""
    x = torch.from_numpy(np.stack([b[:, :, ::-1].copy() for b in bgr_list])).permute(0, 3, 1, 2).float().div(255)
    x = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", antialias=True, align_corners=False)
    x = ((x - MEAN) / STD).to(device)
    feats, tok = m.backbone(x)
    agg = m.aggregator.agg
    f = agg.cluster_features(feats).flatten(2); p = agg.score(feats).flatten(2); t = agg.token_features(tok)
    p = torch.exp(get_matching_probs(p, agg.dust_bin, 3))[:, :-1, :]
    keep = token_keep().to(device).float()
    out = []
    for pp in (p, p * keep[None, None, :]):
        g = torch.cat([F.normalize(t, p=2, dim=-1), F.normalize(torch.einsum("bdn,bkn->bdk", f, pp), p=2, dim=1).flatten(1)], dim=-1)
        g = F.normalize(g, p=2, dim=-1)
        g = F.normalize(m.aggregator.linear(g), p=2, dim=-1)
        out.append(g.half().cpu().numpy())
    return out[0], out[1]
