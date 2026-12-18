# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Step 1b: the shared-asset filter with a full bank. A catalogue frame of trial X (m18's B set) is "shared" when its MegaLoc (masked)
# cosine to ANY kept picture of a trial of another map of X's realm (78 kept trials, never one of the pair's two trials) is >= tau.
# Shared frames do not count for the pair score; tau and the threshold are chosen on one fold, scored once on the other.
from lcommon import *
import step1_frames as s1
CATK = {t["key"]: t for t in json.loads((M18 / "B" / "catalogue.json").read_text())}
def cat_mega(key):
    z = np.load(M18 / "B" / "feat" / f"{fk(key)}.mega.npz"); return z["masked"].astype(np.float32)
SH = {}  # X -> {Y: maxcos per catalogue frame of X}
def shared_for(X):
    if X not in SH:
        A = cat_mega(X); realm, mp = CATK[X]["realm"], CATK[X]["map"]; d = {}
        for r in INV:
            if r["realm"] == realm and r["map"] != mp:
                d[r["key"]] = (A @ load_feat(r["key"])[1].T).max(1)
        SH[X] = d
    return SH[X]
def pair_score(ka, kb, m, meth, short, tau):
    r, s = s1.verified(m, meth, short)
    if tau is None or not len(r): return float(s.max()) if len(s) else 0.0
    def bad(X, excl, frames):
        out = np.zeros(len(frames), bool)
        for Y, v in shared_for(X).items():
            if Y in excl: continue
            out |= v[frames.astype(int)] >= tau
        return out
    ok = ~bad(ka, {ka, kb}, r[:, 0]) & ~bad(kb, {ka, kb}, r[:, 1]); s = s[ok]
    return float(s.max()) if len(s) else 0.0
if __name__ == "__main__":
    grid = [None, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35]
    for meth in ("RootSIFT", "LoMa"):
        for short in ("VLAD-3", "MegaLoc-3"):
            guard()
            sc = {f: [(ka, kb, kind, fold, pair_score(ka, kb, m, meth, short, f)) for ka, kb, kind, fold, m in s1.P] for f in grid}
            print(f"== {meth} | {short}")
            for tune, test in ((1, 2), (2, 1)):
                best = None
                for f in grid:
                    nul = [s for _, _, k, fo, s in sc[f] if fo == tune and k != "same_map"]; thr = max(nul) + 1
                    pos = sum(s >= thr for _, _, k, fo, s in sc[f] if fo == tune and k == "same_map")
                    if best is None or pos > best[0]: best = (pos, f, thr)
                pos, f, thr = best
                g = [(k, s) for _, _, k, fo, s in sc[f] if fo == test]
                print(f"   tune f{tune} (there {pos}) tau={f} thr {thr:.0f} -> f{test}: same-map {sum(s >= thr for k, s in g if k == 'same_map')}/{sum(k == 'same_map' for k, s in g)}, "
                      f"false same-realm {sum(s >= thr for k, s in g if k == 'same_realm')}/{sum(k == 'same_realm' for k, s in g)}, other {sum(s >= thr for k, s in g if k == 'other')}/{sum(k == 'other' for k, s in g)}")
            for f in grid:
                nul = [s for _, _, k, fo, s in sc[f] if k != "same_map"]; thr = max(nul) + 1
                pos = [s for _, _, k, fo, s in sc[f] if k == "same_map"]
                a = np.array(pos)[:, None]; b = np.array(nul)[None]; auc = float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))
                print(f"   in-sample tau={f}: {sum(s >= thr for s in pos)}/31 at 0 false (thr {thr:.0f}), AUC {auc:.3f}, top same-realm "
                      f"{sorted(round(s) for _, _, k, fo, s in sc[f] if k == 'same_realm')[-3:]}, same-map left >0: {sum(s > 0 for s in pos)}")
