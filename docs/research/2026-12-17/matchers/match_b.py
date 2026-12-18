# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): experiment B matching. Not shipped, not wired; reads only the lane's scratch.
"""Per trial pair (B/pairs.json order; resumable): shortlists VLAD (today's, m14 codebook) and MegaLoc (token-masked) top-K both ways,
then
  * RootSIFT + two_view (today's check) on VLAD-8 U MegaLoc-3: the descriptor matching of two_view (ratio 0.85, one-to-one) is done
    on the GPU with the same rule, the essential-matrix check is cross_trial_links' own (blib.essential_check); `--verify` compares it
    with two_view itself;
  * LoMa-B (commercial weights) on VLAD-3 U MegaLoc-3, keypoints already masked, then the SAME essential-matrix check.
Out: B/m/<A>__<B>.npz rows: i, j, vlad_rank, mega_rank, sift_inl, sift_spread, loma_n, loma_inl, loma_spread, s_vlad, s_mega, s_megaplain
(rank 99 = not in that shortlist; -1 = not computed)."""
from blib import *
import torch, multiprocessing as mp
torch.set_num_threads(2)
D = OUT / "B" / "m"; D.mkdir(parents=True, exist_ok=True)
SIFT_FLOOR, LOMA_FLOOR = 20, 30  # fewer raw matches cannot reach a 0-false threshold (checked after: every threshold is above these)
def ratio_match_gpu(ra, rb, ratio=0.85):
    """two_view's descriptor matching: kNN-2 L2, ratio test, then drop train points claimed more than once."""
    if len(ra) < 12 or len(rb) < 12: return np.zeros(0, int), np.zeros(0, int)
    a = torch.from_numpy(ra).cuda(); b = torch.from_numpy(rb).cuda()
    d = torch.cdist(a, b); v, ix = d.topk(2, dim=1, largest=False)
    good = (v[:, 0] < ratio * v[:, 1]).cpu().numpy(); ia = np.nonzero(good)[0]; ib = ix[:, 0].cpu().numpy()[ia]
    u, c = np.unique(ib, return_counts=True); once = np.isin(ib, u[c == 1])
    return ia[once], ib[once]
def _ess(args):
    pa, pb, ha, hb = args
    return essential_check(pa, pb, ha, hb)
def run(ka, kb, pool, lm, full=True):
    import lomalib
    dst = D / f"{fk(ka)}__{fk(kb)}.npz"
    if dst.exists(): return None
    ta, tb = CAT[ka], CAT[kb]; ha, hb = ta["hfov"], tb["hfov"]
    fa, Ga = sift(ka); fa = list(fa); fb, Gb = sift(kb); fb = list(fb)
    pa_, ma = mega(ka); pb_, mb = mega(kb)
    sv, sm, sp = Ga @ Gb.T, ma @ mb.T, pa_ @ pb_.T
    v8, m8 = topk(sv, 3), topk(sm, 3)
    cs = cl = sorted(set(v8) | set(m8))
    T = [time.perf_counter()]
    La, Lb = loma(ka), loma(kb)
    T.append(time.perf_counter())
    rows = {k: [k[0], k[1], v8.get(k, 99), m8.get(k, 99), -1, -1, -1, -1, -1, sv[k], sm[k], sp[k]] for k in set(cs) | set(cl)}
    jobs = []
    for n, (i, j) in enumerate(cs):
        if n % 500 == 0: guard()
        ia, ib = ratio_match_gpu(fa[i][1], fb[j][1])
        if len(ia) >= SIFT_FLOOR: jobs.append(((i, j), "s", (fa[i][0][ia], fb[j][0][ib], ha, hb)))
        else: rows[(i, j)][4:6] = [0, 0.0]
    T.append(time.perf_counter())
    for c in range(0, len(cl), 16):
        if c % 512 == 0: guard()
        chunk = cl[c:c + 16]
        res = lomalib.match_batch(lm, [(La[i][0], La[i][1], Lb[j][0], Lb[j][1]) for i, j in chunk])
        for (i, j), (mi, mj) in zip(chunk, res):
            rows[(i, j)][6] = len(mi)
            if len(mi) >= LOMA_FLOOR: jobs.append(((i, j), "l", (La[i][0][mi], Lb[j][0][mj], ha, hb)))
            else: rows[(i, j)][7:9] = [0, 0.0]
    T.append(time.perf_counter())
    if full:  # same-map pairs: every candidate is checked (time to first needs them all)
        out = pool.map(_ess, [j[2] for j in jobs], chunksize=64)
        for (k, kind, _), (inl, spr) in zip(jobs, out):
            if kind == "s": rows[k][4:6] = [inl, spr]
            else: rows[k][7:9] = [inl, spr]
    else:  # different-map pairs: only their MAXIMUM matters - check in falling order of raw matches, stop when raw <= best score (exact)
        for kind, cols in (("s", (4, 5)), ("l", (7, 8))):
            js = sorted([j for j in jobs if j[1] == kind], key=lambda j: -len(j[2][0])); best = 0
            for c in range(0, len(js), 32):
                if len(js[c][2][0]) <= best:
                    for k, _, _ in js[c:]: rows[k][cols[0]] = -2  # not checked: cannot beat the best (inliers <= raw matches)
                    break
                for (k, _, _), (inl, spr) in zip(js[c:c + 32], pool.map(_ess, [j[2] for j in js[c:c + 32]], chunksize=4)):
                    rows[k][cols[0]], rows[k][cols[1]] = inl, spr
                    if spr >= 0.15: best = max(best, inl)
    T.append(time.perf_counter()); print("  stages s: load %.1f sift %.1f loma %.1f ess %.1f (jobs %d)" % (T[1]-T[0], T[2]-T[1], T[3]-T[2], T[4]-T[3], len(jobs)), flush=True)
    arr = np.array(sorted(rows.values()), np.float32).reshape(-1, 12)
    np.savez_compressed(dst, m=arr, na=len(fa), nb=len(fb))
    return len(cs), len(cl)
def verify(n=300):
    """our GPU ratio matching + essential_check vs two_view itself, on random pairs of the first ready trial pair."""
    import random
    pr = json.loads((OUT / "B" / "pairs.json").read_text())["order"]
    ka, kb = pr[0][0], pr[0][1]
    fa, Ga = sift(ka); fa = list(fa); fb, Gb = sift(kb); fb = list(fb)
    cand = sorted(topk(Ga @ Gb.T, 1)); rng = random.Random(1); d = []
    for i, j in rng.sample(cand, min(n, len(cand))):
        tv = two_view(fa[i][0], fa[i][1], CAT[ka]["hfov"], fb[j][0], fb[j][1], CAT[kb]["hfov"])
        ia, ib = ratio_match_gpu(fa[i][1], fb[j][1])
        mine = essential_check(fa[i][0][ia], fb[j][0][ib], CAT[ka]["hfov"], CAT[kb]["hfov"]) if len(ia) >= 12 else (0, 0.0)
        d.append((tv.inliers, mine[0], tv.spread, mine[1]))
    d = np.array(d); print("verify: two_view vs ours on", n, "frame pairs: inliers equal", int((d[:, 0] == d[:, 1]).sum()), "| max |diff|", float(np.abs(d[:, 0] - d[:, 1]).max()),
                           "| pairs with >= 15 inliers (tv / ours)", int((d[:, 0] >= 15).sum()), int((d[:, 1] >= 15).sum()), flush=True)
if __name__ == "__main__":
    mp.set_start_method("spawn")
    if "--verify" in sys.argv: verify(); sys.exit(0)
    import lomalib
    torch.cuda.set_per_process_memory_fraction(0.30)
    lm, rep = lomalib.load()
    del lm._descriptor, lm._detector; torch.cuda.empty_cache()  # matcher only from here on
    pr = json.loads((OUT / "B" / "pairs.json").read_text())
    order = pr["order"][: int(sys.argv[1]) if len(sys.argv) > 1 else pr["n_core"]]
    with mp.Pool(2) as pool:
        while True:
            todo = [p for p in order if not (D / f"{fk(p[0])}__{fk(p[1])}.npz").exists()]
            if not todo: break
            go = [p for p in todo if ready(p[0]) and ready(p[1])]
            if not go: guard(); time.sleep(30); continue
            ka, kb, kind, fold = go[0]
            t0 = time.perf_counter(); r = run(ka, kb, pool, lm, full=(kind == "same_map"))
            print(ka, kb, kind, fold, "cands sift/loma", r, f"{time.perf_counter()-t0:.0f} s; left {len(todo)-1}", flush=True)
