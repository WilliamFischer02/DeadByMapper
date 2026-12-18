# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Step 1 (frame level): a shared-asset filter from free negatives. A frame of trial X is "shared" when it has a verified match
# (inliers >= f, x-spread >= 0.15) to a frame of a trial of ANOTHER map of X's realm - never one of the two trials of the pair under
# test. Shared frames do not count for the pair score. Filter level f and the pair threshold are chosen on one fold (0 false there,
# max same-map found) and scored once on the other. Reads m18's B/m rows read-only.
from lcommon import *
import collections
B = M18 / "B"
PR = json.loads((B / "pairs.json").read_text())["order"]
P = []
for ka, kb, kind, fold in PR:
    f = B / "m" / f"{fk(ka)}__{fk(kb)}.npz"
    if f.exists(): P.append((ka, kb, kind, fold, np.load(f)["m"]))
SPREAD = 0.15
COLS = {"RootSIFT": (4, 5), "LoMa": (7, 8)}
SHORT = {"VLAD-3": lambda m: m[:, 2] < 3, "MegaLoc-3": lambda m: m[:, 3] < 3}
def verified(m, meth, short):
    ci, cs = COLS[meth]; k = SHORT[short](m) & (m[:, ci] >= 0)
    return m[k], np.where(m[k, cs] >= SPREAD, m[k, ci], 0)
# shared[meth][X][Y] = {frame of X: best verified inliers against any frame of Y}  (Y = other map, same realm)
def shared_tables(meth):
    sh = collections.defaultdict(lambda: collections.defaultdict(dict))
    for ka, kb, kind, fold, m in P:
        if kind != "same_realm": continue
        ci, cs = COLS[meth]; k = (m[:, ci] >= 0); s = np.where(m[k, cs] >= SPREAD, m[k, ci], 0); r = m[k]
        for col, X, Y in ((0, ka, kb), (1, kb, ka)):
            d = sh[X][Y]
            for fi, v in zip(r[:, col].astype(int), s):
                if v > d.get(fi, 0): d[fi] = v
    return sh
def pair_score(ka, kb, m, meth, short, sh, f):
    r, s = verified(m, meth, short)
    if f is None or not len(r): return float(s.max()) if len(s) else 0.0
    def bad(X, excl, frames):
        out = np.zeros(len(frames), bool)
        for Y, d in sh.get(X, {}).items():
            if Y in excl: continue
            out |= np.array([d.get(int(i), 0) >= f for i in frames])
        return out
    ok = ~bad(ka, {kb}, r[:, 0]) & ~bad(kb, {ka}, r[:, 1])
    s = s[ok]
    return float(s.max()) if len(s) else 0.0
def evaluate(meth, short, grid):
    sh = shared_tables(meth)
    sc = {f: [(ka, kb, kind, fold, pair_score(ka, kb, m, meth, short, sh, f)) for ka, kb, kind, fold, m in P] for f in grid}
    out = []
    for tune, test in ((1, 2), (2, 1)):
        best = None
        for f in grid:
            nul = [s for _, _, k, fo, s in sc[f] if fo == tune and k != "same_map"]
            thr = max(nul) + 1
            pos = sum(s >= thr for _, _, k, fo, s in sc[f] if fo == tune and k == "same_map")
            if best is None or pos > best[0] or (pos == best[0] and (f or 1e9) > (best[1] or 1e9)): best = (pos, f, thr)
        _, f, thr = best
        tp = sum(s >= thr for _, _, k, fo, s in sc[f] if fo == test and k == "same_map")
        npos = sum(1 for _, _, k, fo, s in sc[f] if fo == test and k == "same_map")
        fr = sum(s >= thr for _, _, k, fo, s in sc[f] if fo == test and k == "same_realm")
        fo_ = sum(s >= thr for _, _, k, fo, s in sc[f] if fo == test and k == "other")
        out.append((tune, test, f, thr, tp, npos, fr, fo_, best[0]))
    # in-sample, every f: 0-false count over all nulls (optimistic ceiling)
    ceil = {}
    for f in grid:
        nul = [s for _, _, k, fo, s in sc[f] if k != "same_map"]; thr = max(nul) + 1
        ceil[f] = (sum(s >= thr for _, _, k, fo, s in sc[f] if k == "same_map"), thr,
                   sorted([round(s) for _, _, k, fo, s in sc[f] if k == "same_realm"])[-3:])
    return out, ceil
if __name__ == "__main__":
    for meth, grid in (("RootSIFT", [None, 200, 100, 60, 40, 30, 25, 20, 15]), ("LoMa", [None, 600, 400, 300, 200, 150, 100, 70, 50])):
        for short in SHORT:
            out, ceil = evaluate(meth, short, grid)
            print(f"== {meth} | {short}")
            for tune, test, f, thr, tp, npos, fr, fo_, tpos in out:
                print(f"   tune f{tune} (found there {tpos}) -> filter f={f} thr {thr:.0f} on f{test}: same-map {tp}/{npos}, false same-realm {fr}, other {fo_}")
            print("   in-sample ceiling per filter: " + "; ".join(f"f={f}: {c[0]}/31 (thr {c[1]:.0f}, top same-realm {c[2]})" for f, c in ceil.items()))
