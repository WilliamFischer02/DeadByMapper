# ruff: noqa
# Research helper of lane m18/matchers (2026-12-17): loads LoMa-B with the COMMERCIAL weights only (no other weight file is downloaded or used).
"""LoMa-B (github.com/davnords/LoMa, MIT) with commercial_loma_B.pt (davnords/storage release 'loma', repo MIT; README: trained on
commercially licensed datasets only). The constructor of LoMa would auto-download dad.pth, DINOv2-L and loma_B.pt: torch.hub's
loader is replaced so that NOTHING is downloaded - the detector and DINOv2 parts are filled from the commercial file itself, then the
whole commercial state dict is loaded and checked: no missing key, no unexpected key, every tensor identical to the file."""
import torch, numpy as np
from mcommon import MODELS
CKPT = MODELS / "loma" / "commercial_loma_B.pt"
_SD = {}
def _sd():
    if not _SD:
        _SD.update(torch.load(CKPT, map_location="cpu", weights_only=True))
    return _SD
def _fake_hub(url, *a, **k):
    sd = _sd()
    if "dad.pth" in url:
        return {k[len("_detector."):]: v for k, v in sd.items() if k.startswith("_detector.")}
    if "dinov2_vitl14" in url:
        p = "_descriptor.encoder.frozen_dinov2.dinov2_vitl14."
        return {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
    if url.endswith("loma_B.pt"):
        return sd
    raise RuntimeError(f"refusing to download {url}")
def load(device="cuda"):
    import loma.loma as LM, loma.device as LD
    if device == "cpu":
        LD.device = torch.device("cpu"); LM.device = torch.device("cpu")
        import loma.detector.dad as DD, loma.descriptor.dedode as DE
        DD.device = torch.device("cpu"); DE.device = torch.device("cpu")
    orig = torch.hub.load_state_dict_from_url
    torch.hub.load_state_dict_from_url = _fake_hub
    try:
        from loma import LoMa, LoMaB
        model = LoMa(LoMaB())
    finally:
        torch.hub.load_state_dict_from_url = orig
    sd = _sd()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    msd = model.state_dict()
    diff = [k for k in sd if k in msd and not torch.equal(msd[k].float().cpu(), sd[k].float().cpu())]
    report = {"missing": list(missing), "unexpected": list(unexpected), "n_keys": len(sd), "n_model": len(msd), "differ": diff[:5], "n_differ": len(diff)}
    assert not missing and not unexpected and not diff, report
    model.eval()
    return model, report
@torch.inference_mode()
def features(model, path, num_keypoints=2048):
    """-> keypoints px (N,2) float32 in the image's own size, descriptors (N,256) float16, (h, w)."""
    from loma.loma import to_pixel_coords
    k, d, h, w = model.detect_and_describe(str(path), num_keypoints)
    xy = to_pixel_coords(k[0], h, w).float().cpu().numpy()
    return xy, d[0].half().cpu().numpy(), (h, w)
@torch.inference_mode()
def match(model, xa, da, xb, db, size=(360, 640), th=None):
    """Matcher only, on precomputed (possibly masked) keypoints. -> index arrays (ia, ib)."""
    from loma.loma import filter_matches
    import loma.loma as LM
    h, w = size
    dev = LM.device
    def norm(x):
        x = torch.from_numpy(np.asarray(x, np.float32)).to(dev)
        return torch.stack((2 * x[:, 0] / w, 2 * x[:, 1] / h), -1)[None] - 1
    if len(xa) < 8 or len(xb) < 8:
        return np.zeros(0, int), np.zeros(0, int)
    out = model(norm(xa), norm(xb), torch.from_numpy(np.asarray(da)).to(dev)[None].float(), torch.from_numpy(np.asarray(db)).to(dev)[None].float())
    m0, *_ = filter_matches(out["scores"].float(), model.cfg.filter_threshold if th is None else th)
    valid = m0[0] > -1
    return torch.where(valid)[0].cpu().numpy(), m0[0][valid].cpu().numpy()
def _sdpa_self(blk, x, enc, kmask):
    import torch.nn.functional as F
    from loma.loma import apply_cached_rotary_emb
    qkv = blk.Wqkv(x).unflatten(-1, (blk.num_heads, -1, 3)).transpose(1, 2)
    q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2].contiguous()
    q = apply_cached_rotary_emb(enc, q); k = apply_cached_rotary_emb(enc, k)
    ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=kmask)
    return x + blk.ffn(torch.cat([x, blk.out_proj(ctx.transpose(1, 2).flatten(start_dim=-2))], -1))
def _sdpa_cross(blk, x0, x1, km0, km1):
    import torch.nn.functional as F
    qk0, qk1 = blk.to_qk(x0), blk.to_qk(x1); v0, v1 = blk.to_v(x0), blk.to_v(x1)
    qk0, qk1, v0, v1 = (t.unflatten(-1, (blk.heads, -1)).transpose(1, 2) for t in (qk0, qk1, v0, v1))
    m0 = F.scaled_dot_product_attention(qk0, qk1, v1, attn_mask=km1)
    m1 = F.scaled_dot_product_attention(qk1, qk0, v0, attn_mask=km0)
    m0, m1 = (blk.to_out(t.transpose(1, 2).flatten(start_dim=-2)) for t in (m0, m1))
    return x0 + blk.ffn(torch.cat([x0, m0], -1)), x1 + blk.ffn(torch.cat([x1, m1], -1))
@torch.inference_mode()
def match_batch(model, pairs, size=(360, 640), th=None):
    """pairs: list of (xa, da, xb, db) (masked keypoints px, fp16 descs). Same maths as LoMa.forward + filter_matches, with padding
    masked out of every attention and of the dual softmax. -> list of (ia, ib)."""
    import loma.loma as LM
    import torch.nn.functional as F
    dev = LM.device; h, w = size
    th = model.cfg.filter_threshold if th is None else th
    B = len(pairs); NA = max(8, max(len(p[0]) for p in pairs)); NB = max(8, max(len(p[2]) for p in pairs))
    ka = torch.zeros(B, NA, 2); kb = torch.zeros(B, NB, 2); da = torch.zeros(B, NA, 256); db = torch.zeros(B, NB, 256)
    va = torch.zeros(B, NA, dtype=torch.bool); vb = torch.zeros(B, NB, dtype=torch.bool)
    for i, (xa, a, xb, b) in enumerate(pairs):
        na, nb = len(xa), len(xb)
        ka[i, :na] = torch.from_numpy(np.asarray(xa, np.float32)); kb[i, :nb] = torch.from_numpy(np.asarray(xb, np.float32))
        da[i, :na] = torch.from_numpy(np.asarray(a, np.float32)); db[i, :nb] = torch.from_numpy(np.asarray(b, np.float32))
        va[i, :na] = True; vb[i, :nb] = True
    sc = torch.tensor([w, h], dtype=torch.float32)
    ka = (2 * ka / sc - 1).to(dev); kb = (2 * kb / sc - 1).to(dev); da = da.to(dev); db = db.to(dev); va = va.to(dev); vb = vb.to(dev)
    km0 = va[:, None, None, :]; km1 = vb[:, None, None, :]
    with torch.autocast(enabled=model.cfg.mp, dtype=LM.amp_dtype, device_type=dev.type):
        d0 = model.input_proj(da); d1 = model.input_proj(db)
        e0 = model.posenc(ka); e1 = model.posenc(kb)
        for i in range(model.cfg.n_layers):
            L = model.transformers[i]
            d0 = _sdpa_self(L.self_attn, d0, e0, km0); d1 = _sdpa_self(L.self_attn, d1, e1, km1)
            d0, d1 = _sdpa_cross(L.cross_attn, d0, d1, km0, km1)
        A = model.log_assignment[model.cfg.n_layers - 1]
        m0, m1 = A.final_proj(d0), A.final_proj(d1)
        dd = m0.shape[-1]
        sim = torch.einsum("bmd,bnd->bmn", m0 / dd**0.25, m1 / dd**0.25).float()
    neg = torch.finfo(sim.dtype).min
    pm = va[:, :, None] & vb[:, None, :]
    s = sim.masked_fill(~pm, neg)
    scores = (F.softmax(s, dim=2) * F.softmax(s, dim=1)).masked_fill(~pm, 0)
    mm, *_ = LM.filter_matches(scores, th)
    res = []
    for i, (xa, _a, xb, _b) in enumerate(pairs):
        v = mm[i, :len(xa)] > -1
        res.append((torch.where(v)[0].cpu().numpy(), mm[i, :len(xa)][v].cpu().numpy()))
    return res
