# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): MegaLoc ALONE (no geometric check) on every trial pair of the two folds.
"""Score of a trial pair = its highest frame-pair cosine (token-masked and plain descriptors). Thresholds from one fold's different-map
pairs, scored on the other. Also: the same on ALL different-map pairs of both folds, and the time to the first frame above threshold."""
from blib import *
import itertools, collections
import pairs_b
pos, realm, pick, rest, cat = pairs_b.build()
allp = pos + realm + pick + rest
M = {}
def g(k, which):
    if (k, which) not in M:
        p, m = mega(k); M[(k, "plain")] = p; M[(k, "masked")] = m
    return M[(k, which)]
for which in ("masked", "plain"):
    sc = []
    for ka, kb, kind, fold in allp:
        if not (ready(ka) and ready(kb)): continue
        s = g(ka, which) @ g(kb, which).T
        sc.append((ka, kb, kind, fold, float(s.max()), s))
    out = [f"MegaLoc {which}: pairs {collections.Counter(k for _, _, k, _, _, _ in sc)}"]
    for tune, test in ((1, 2), (2, 1)):
        thr = max(v for _, _, k, f, v, _ in sc if f == tune and k != "same_map") + 1e-4
        p_ = [v for _, _, k, f, v, _ in sc if f == test and k == "same_map"]
        fr = [v for _, _, k, f, v, _ in sc if f == test and k == "same_realm"]; fo = [v for _, _, k, f, v, _ in sc if f == test and k == "other"]
        out.append(f"  tune f{tune} thr {thr:.3f} -> f{test}: same-map {sum(v >= thr for v in p_)}/{len(p_)}, false same-realm {sum(v >= thr for v in fr)}/{len(fr)}, other {sum(v >= thr for v in fo)}/{len(fo)}")
    nul = [v for _, _, k, f, v, _ in sc if k != "same_map"]; pp = [v for _, _, k, f, v, _ in sc if k == "same_map"]
    a = np.array(pp)[:, None]; b = np.array(nul)[None]
    thr = max(nul) + 1e-4
    out.append(f"  pooled in-sample: 0-false thr {thr:.3f}: {sum(v >= thr for v in pp)}/{len(pp)}; AUC {float(((a > b).sum() + .5 * (a == b).sum()) / (a.size * b.size)):.3f}; "
               f"top same-realm {sorted(v for _, _, k, f, v, _ in sc if k == 'same_realm')[-3:]} top other {sorted(v for _, _, k, f, v, _ in sc if k == 'other')[-3:]}")
    out.append(f"  same-map scores {sorted(round(v, 3) for v in pp)}")
    # time to first above the pooled threshold, per direction
    ft = []
    for ka, kb, kind, fold, v, s in sc:
        if kind != "same_map": continue
        for new, ax in ((ka, 1), (kb, 0)):
            ok = np.nonzero((s >= thr).any(axis=ax))[0]
            fr_ = CAT[new]["frames"]; ft.append(fr_[int(ok[0])]["t"] - fr_[0]["t"] if len(ok) else np.inf)
    ft = np.array(ft); out.append(f"  first above pooled thr (one known trial, {len(ft)} directions): <=90 s {np.mean(ft <= 90):.2f}, <=3 min {np.mean(ft <= 180):.2f}, ever {np.mean(np.isfinite(ft)):.2f}")
    print("\n".join(out), flush=True)
