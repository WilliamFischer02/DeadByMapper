# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Step 2, variant B (no classifier): a landmark picture of map M is a kept picture of one of M's trials that (pos) comes back in ANOTHER
# trial of M within cosine >= s and (distinct) is at least `margin` closer to that return than to any picture of any OTHER map of the realm
# (the free negatives). Everything without the held-out trial X. A sighting: k pictures of X within 20 s with cosine >= s2 to a landmark
# picture. Thresholds on one realm fold, scored once on the other (same folds, controls and scoring as step2_eval).
from lcommon import *
import itertools, collections, pickle, warnings
warnings.filterwarnings("ignore")
import step2_eval as ev
GRID = dict(s=[0.35, 0.4, 0.45, 0.5, 0.6], margin=[0.0, 0.05, 0.1, 0.15, 0.2], s2=[0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7], k=[1, 2, 3])
class KD(ev.Data):
    def rows_of(self, key):
        a, b = self.rows[key]; return np.arange(a, b)
    def landmarks_knn(self, realm, X, M, s, margin):
        c = self.C[realm]; keys = [k for k in c["keys"] if k != X]
        mine = [k for k in keys if c["labels"][k] == M]
        if len(mine) < 2: return np.zeros(0, int), []
        sib = np.concatenate([self.rows_of(k) for k in keys if c["labels"][k] != M]) if any(c["labels"][k] != M for k in keys) else None
        cols = {k: self.cols(k) for k in mine}; E, own = [], []
        for U in mine:
            other = np.concatenate([cols[k] for k in mine if k != U])
            Gu = np.asarray(self.G[self.rows_of(U)][:, np.sort(other)], np.float32)
            pos = Gu.max(1)
            neg = np.asarray(self.G[sib][:, cols[U]], np.float32).max(0) if sib is not None else np.full(len(pos), -1.0)
            ok = (pos >= s) & (pos - neg >= margin)
            E.append(cols[U][ok]); own += [U] * int(ok.sum())
        E = np.concatenate(E)
        return (E, own) if len(set(own)) >= 2 else (np.zeros(0, int), [])
def precompute(D, realms, s, margin):
    within, cross = [], []
    for realm in realms:
        c = D.C[realm]
        if len(c["maps"]) < 2: continue
        for X in c["keys"]:
            for M in c["maps"]:
                E, own = D.landmarks_knn(realm, X, M, s, margin)
                if len(E): within.append((realm, X, M, c["labels"][X] == M, D.t[X], D.maxcos(X, E), np.ones(len(D.t[X])), len(set(own))))
        for M in c["maps"]:
            E, own = D.landmarks_knn(realm, None, M, s, margin)
            if not len(E): continue
            for X in D.rows:
                if BYKEY[X]["realm"] != realm: cross.append((realm, X, M, D.t[X], D.maxcos(X, E), np.ones(len(D.t[X]))))
    return within, cross
def run(D, log=print):
    for tune, test in (("A", "B"), ("B", "A")):
        best = None; front = {}
        el = ev.eligible_of(D, ev.FOLDS[tune])
        for s, mg in itertools.product(GRID["s"], GRID["margin"]):
            guard(); w, x = precompute(D, ev.FOLDS[tune], s, mg)
            for s2, k in itertools.product(GRID["s2"], GRID["k"]):
                r = ev.score(w, x, el, s2, 0.0, k); f = r["ctrl_false"] + r["cross_false"]
                if r["hits"] > front.get(f, (-1,))[0]: front[f] = (r["hits"], (s, mg, s2, k))
                if f: continue
                key = (r["hits"], s2, k, mg, s)
                if best is None or key > best[0]: best = (key, (s, mg, s2, k), r)
        m = -1; fr = []
        for f in sorted(front):
            if front[f][0] > m: m = front[f][0]; fr.append(f"{f} false: {front[f][0]} {front[f][1]}")
        log(f"fold {tune} frontier (in-sample, eligible {len(el)}): " + " | ".join(fr[:8]))
        _, (s, mg, s2, k), rt = best
        w, x = precompute(D, ev.FOLDS[test], s, mg); r = ev.score(w, x, ev.eligible_of(D, ev.FOLDS[test]), s2, 0.0, k)
        log(f"tune {tune}: s {s} margin {mg} s2 {s2} k {k} -> there {rt['hits']}/{rt['eligible']} at 0 false of {rt['ctrl']} same-realm (trial,map) / {rt['cross']} cross trials")
        log(f"  TEST {test}: hits {r['hits']}/{r['eligible']}; same-realm false {r['ctrl_false']}/{r['ctrl']} (trial, map), trials {r['ctrl_trials_false']}/{r['ctrl_trials']}; cross-realm false {r['cross_false']}/{r['cross']}")
        log("    first sighting (s): " + ", ".join(f"{X}:{'-' if v is None else round(v)}" for X, v in r["times"].items()))
if __name__ == "__main__":
    run(KD(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
