# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): experiment B scoring. Reads B/m/*.npz only.
"""Per method: trial-pair score = the best verified frame pair (essential-matrix inliers, x-spread >= 0.15) inside the method's
shortlist. Threshold = 1 + the highest score among the TUNING fold's different-map pairs (0 false there); scored once on the other
fold (and the other way round). Also: MegaLoc cosine alone, and time to the first verified match."""
from blib import CAT, fk, OUT, json, np, Path
import itertools, collections
pr = json.loads((OUT / "B" / "pairs.json").read_text())["order"]
D = OUT / "B" / "m"
P = []
for ka, kb, kind, fold in pr:
    f = D / f"{fk(ka)}__{fk(kb)}.npz"
    if f.exists(): P.append((ka, kb, kind, fold, np.load(f)["m"]))
# columns: 0 i, 1 j, 2 vlad_rank, 3 mega_rank, 4 sift_inl, 5 sift_spread, 6 loma_n, 7 loma_inl, 8 loma_spread, 9 s_vlad, 10 s_mega, 11 s_megaplain
SPREAD = 0.15
METHODS = {
    "RootSIFT | VLAD-3": (lambda m: m[:, 2] < 3, 4, 5),
    "RootSIFT | MegaLoc-3": (lambda m: m[:, 3] < 3, 4, 5),
    "LoMa | VLAD-3": (lambda m: m[:, 2] < 3, 7, 8),
    "LoMa | MegaLoc-3": (lambda m: m[:, 3] < 3, 7, 8),
    "LoMa | VLAD-3 U MegaLoc-3": (lambda m: (m[:, 2] < 3) | (m[:, 3] < 3), 7, 8),
}
def frame_scores(m, meth):
    sel, ci, cs = METHODS[meth]
    k = sel(m) & (m[:, ci] >= 0)
    s = np.where(m[k, cs] >= SPREAD, m[k, ci], 0)
    return m[k], s
def pair_score(m, meth):
    if meth == "MegaLoc cosine alone": return float(m[:, 10].max()) if len(m) else 0.0
    _, s = frame_scores(m, meth); return float(s.max()) if len(s) else 0.0
def summary(meth, out):
    sc = [(ka, kb, kind, fold, pair_score(m, meth)) for ka, kb, kind, fold, m in P]
    res = {}
    line = [f"{meth:28s}"]
    for tune, test in ((1, 2), (2, 1)):
        nul = [s for _, _, k, f, s in sc if f == tune and k != "same_map"]
        thr = (max(nul) + (1 if meth != "MegaLoc cosine alone" else 1e-3)) if nul else np.inf
        pos = [s for _, _, k, f, s in sc if f == test and k == "same_map"]
        tn = [(k, s) for _, _, k, f, s in sc if f == test and k != "same_map"]
        fr = sum(s >= thr for k, s in tn if k == "same_realm"); nr = sum(k == "same_realm" for k, s in tn)
        fo = sum(s >= thr for k, s in tn if k == "other"); no = sum(k == "other" for k, s in tn)
        res[test] = (thr, sum(s >= thr for s in pos), len(pos), fr, nr, fo, no)
        line.append(f"| tune f{tune} thr {thr:.3g} -> f{test}: same-map {sum(s >= thr for s in pos)}/{len(pos)}, false same-realm {fr}/{nr}, other {fo}/{no}")
    # the brief's view: threshold where OTHER-realm different-map pairs of the tuning fold give 0; same-realm false rate separately
    for tune, test in ((1, 2), (2, 1)):
        nul = [s for _, _, k, f, s in sc if f == tune and k == "other"]
        thr = (max(nul) + (1 if meth != "MegaLoc cosine alone" else 1e-3)) if nul else np.inf
        pos = [s for _, _, k, f, s in sc if f == test and k == "same_map"]
        sr = [s for _, _, k, f, s in sc if k == "same_realm"]; ot = [s for _, _, k, f, s in sc if f == test and k == "other"]
        line.append(f"\n      [other-realm nulls only] tune f{tune} thr {thr:.3g} -> f{test}: same-map {sum(s >= thr for s in pos)}/{len(pos)}, other false {sum(s >= thr for s in ot)}/{len(ot)}, same-realm (both folds) false {sum(s >= thr for s in sr)}/{len(sr)}")
    # pooled, in-sample: 0 false over all nulls
    nul = [s for _, _, k, f, s in sc if k != "same_map"]; pos = [s for _, _, k, f, s in sc if k == "same_map"]
    thr = max(nul) + (1 if meth != "MegaLoc cosine alone" else 1e-3)
    sr = sorted([s for _, _, k, f, s in sc if k == "same_realm"])[-3:]; ot = sorted([s for _, _, k, f, s in sc if k == "other"])[-3:]
    a = np.array(pos)[:, None]; b = np.array(nul)[None]
    auc = float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))
    line.append(f"| pooled in-sample 0-false thr {thr:.3g}: {sum(s >= thr for s in pos)}/{len(pos)}; AUC {auc:.3f}; top same-realm {['%.3g' % x for x in sr]} top other {['%.3g' % x for x in ot]}")
    print(" ".join(line), flush=True)
    return res, sc
def first_time(meth, thr):
    """per positive pair and direction: time (s since the new trial's first usable frame) of its first frame verified against the known trial."""
    out = {}
    for ka, kb, kind, fold, m in P:
        if kind != "same_map": continue
        rows, s = frame_scores(m, meth); ok = rows[s >= thr]
        for new, col, known in ((ka, 0, kb), (kb, 1, ka)):
            fr = CAT[new]["frames"]; t0 = fr[0]["t"]
            ts = [fr[int(r[col])]["t"] - t0 for r in ok]
            out[(new, known)] = min(ts) if ts else np.inf
    return out
def early_table(meth, thr):
    ft = first_time(meth, thr)
    bymap = collections.defaultdict(set)
    for (n, k) in ft: bymap[CAT[n]["map"]].add(n)
    tab = collections.defaultdict(list)
    for mp, ks in bymap.items():
        for t in ks:
            others = sorted(u for u in ks if u != t and (t, u) in ft)
            for kk in range(1, len(others) + 1):
                for sub in itertools.combinations(others, kk):
                    tab[kk].append(min(ft[(t, u)] for u in sub))
    rows = []
    for kk in sorted(tab):
        e = np.array(tab[kk]); rows.append((kk, len(e), float(np.mean(e <= 90)), float(np.mean(e <= 180)), float(np.mean(np.isfinite(e)))))
    return rows, ft
if __name__ == "__main__":
    kinds = collections.Counter((k, f) for _, _, k, f, _ in P)
    print("trial pairs scored:", dict(kinds))
    allres = {}
    for meth in list(METHODS) + ["MegaLoc cosine alone"]:
        allres[meth] = summary(meth, None)
    print("\nTime to first verified match (pooled in-sample 0-false threshold per method; leave-one-out over known-trial subsets):")
    for meth in METHODS:
        sc = allres[meth][1]; thr = max(s for _, _, k, f, s in sc if k != "same_map") + 1
        rows, _ = early_table(meth, thr)
        print(f"  {meth:28s} thr {thr:.0f}: " + "; ".join(f"{kk} known: n={n} <=90s {a:.2f} <=3min {b:.2f} ever {c:.2f}" for kk, n, a, b, c in rows))
    json.dump({m: [(ka, kb, k, f, s) for ka, kb, k, f, s in allres[m][1]] for m in allres}, open(OUT / "B" / "pair_scores.json", "w"))
