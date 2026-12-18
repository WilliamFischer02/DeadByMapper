# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Step 2/3 scoring from the cache (step2_cache.py) and the gram matrix (gram.py). Thresholds are chosen on one fold of REALMS and
# scored once on the other. A landmark of map M (built without the held-out trial X): pictures of M's other trials whose own-map
# probability (inner model, without that trial and without X) is >= th, that have a picture of ANOTHER trial of M within cosine >= s.
# A sighting of M in X: k pictures within 20 s whose best cosine to M's landmark pictures is >= s2 and whose outer probability of M is >= th2.
from lcommon import *
import collections, itertools, pickle
FOLDS = {"A": {"crotus_prenn_asylum", "coldwind_farm", "dvarka_deepwood", "forsaken_boneyard"},
         "B": {"autohaven_wreckers", "backwater_swamp", "macmillan_estate", "withered_isle", "ormond", "raccoon_city", "yamaoka_estate"}}
GRID = dict(th=[0.5, 0.7, 0.8, 0.9, 0.95], s=[0.35, 0.4, 0.45, 0.5, 0.6], s2=[0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7], th2=[0.0, 0.5, 0.8, 0.9, 0.95], k=[1, 2, 3])
class Data:
    def __init__(self, kind, cache_name=None):
        self.kind = kind
        self.C = pickle.load(open(L / (cache_name or f"cache_{kind}.pkl"), "rb"))
        meta = json.loads((L / f"gram_{kind}.json").read_text())
        self.G = np.load(L / f"gram_{kind}.npy", mmap_mode="r")
        self.rows = {k: (a, b) for k, a, b in meta["rows"]}
        pool = np.array(meta["pool"]); self.pcol = {int(g): c for c, g in enumerate(pool)}  # global row -> pool column
        self.t = {k: np.load(FEAT / f"{fk(k)}.npz")["t"] for k in self.rows}
        self._full = {}
    def cols(self, key):
        a, b = self.rows[key]; return np.array([self.pcol[g] for g in range(a, b)])
    def landmarks(self, realm, X, M, th, s):
        """-> pool columns of M's landmark pictures, built without trial X (X None = all trials), and their trial keys."""
        c = self.C[realm]; cand, owner = [], []
        for (x, U), p in c["inner"].items():
            if x != X or p is None or c["labels"][U] != M: continue
            cc = self.cols(U)[p >= th]; cand.append(cc); owner += [U] * len(cc)
        if not cand: return np.zeros(0, int), []
        cand = np.concatenate(cand); owner = np.array(owner)
        if len(set(owner)) < 2: return np.zeros(0, int), []
        rows = np.array([self.rows_of_col[cc] for cc in cand])
        S = np.asarray(self.G[np.sort(rows)][:, cand], np.float32)[np.argsort(np.argsort(rows))]
        other = owner[:, None] != owner[None, :]
        keep = ((S >= s) & other).any(1)
        return cand[keep], list(owner[keep])
    @property
    def rows_of_col(self):
        if not hasattr(self, "_roc"):
            meta = json.loads((L / f"gram_{self.kind}.json").read_text()); self._roc = {c: int(g) for c, g in enumerate(meta["pool"])}
        return self._roc
    def maxcos(self, X, E):
        a, b = self.rows[X]
        return np.asarray(self.G[a:b][:, np.sort(E)], np.float32).max(1) if len(E) else np.full(b - a, -1.0, np.float32)
def sighted(t, mc, pr, s2, th2, k):
    ok = np.nonzero((mc >= s2) & (pr >= th2))[0]
    if len(ok) < k: return None
    tt = t[ok]
    for i in range(len(tt) - k + 1):
        if tt[i + k - 1] - tt[i] <= 20.0: return float(tt[i + k - 1])
    return None
def full_probs(D, realm, X):
    key = (realm, X)
    if key not in D._full:
        c = D.C[realm]; pca, lr = c["full"]; F = load_feat(X, D.kind)[1]
        p = np.zeros((len(F), len(c["maps"])), np.float32); p[:, lr.classes_] = lr.predict_proba(pca.transform(F)); D._full[key] = p
    return D._full[key]
def precompute(D, realms, th, s):
    """per realm: held-out rows (X, M, eligible/own, t, maxcos, prob) and cross-realm rows (realm table vs foreign X)."""
    within, cross = [], []
    for realm in realms:
        c = D.C[realm]
        if len(c["maps"]) < 2: continue
        for X in c["keys"]:
            for M in c["maps"]:
                E, own = D.landmarks(realm, X, M, th, s)
                if not len(E): continue
                own_map = c["labels"][X] == M
                within.append((realm, X, M, own_map, D.t[X], D.maxcos(X, E), c["outer"][X][:, c["maps"].index(M)], len(set(own))))
        for M in c["maps"]:
            E, own = D.landmarks(realm, None, M, th, s)
            if not len(E): continue
            for X in D.rows:
                if BYKEY[X]["realm"] == realm: continue
                cross.append((realm, X, M, D.t[X], D.maxcos(X, E), full_probs(D, realm, X)[:, c["maps"].index(M)]))
    return within, cross
def score(within, cross, eligible, s2, th2, k):
    hits = {}; ctrl = {}; ctrl_trials = collections.defaultdict(bool); xfalse = collections.defaultdict(bool)
    for realm, X, M, own_map, t, mc, pr, ntr in within:
        r = sighted(t, mc, pr, s2, th2, k)
        if own_map: hits[X] = r
        else: ctrl[(X, M)] = r is not None; ctrl_trials[X] |= r is not None
    for realm, X, M, t, mc, pr in cross:
        xfalse[X] |= sighted(t, mc, pr, s2, th2, k) is not None
    h = {X: hits.get(X) for X in eligible}
    return dict(eligible=len(eligible), hits=sum(v is not None for v in h.values()), times=h, ctrl=len(ctrl), ctrl_false=sum(ctrl.values()),
                ctrl_trials=len(ctrl_trials), ctrl_trials_false=sum(ctrl_trials.values()), cross=len(xfalse), cross_false=sum(xfalse.values()))
def eligible_of(D, realms):
    out = []
    for realm in realms:
        c = D.C[realm]; cnt = collections.Counter(c["labels"].values())
        if len(c["maps"]) >= 2: out += [X for X in c["keys"] if cnt[c["labels"][X]] >= 3]
    return out
def tune_and_test(D, log=print, fixed=None):
    res = {}
    for tune, test in (("A", "B"), ("B", "A")):
        if fixed is None:
            best = None
            for th, s in itertools.product(GRID["th"], GRID["s"]):
                guard(); w, x = precompute(D, FOLDS[tune], th, s); el = eligible_of(D, FOLDS[tune])
                for s2, th2, k in itertools.product(GRID["s2"], GRID["th2"], GRID["k"]):
                    r = score(w, x, el, s2, th2, k)
                    if r["ctrl_false"] or r["cross_false"]: continue
                    key = (r["hits"], s2, th2, k, th, s)
                    if best is None or key > best[0]: best = (key, (th, s, s2, th2, k), r)
            (_, pars, rt) = best
        else:
            pars = fixed[test]; rt = None
        th, s, s2, th2, k = pars
        w, x = precompute(D, FOLDS[test], th, s); r = score(w, x, eligible_of(D, FOLDS[test]), s2, th2, k)
        res[test] = (pars, r)
        if rt: log(f"tune {tune}: th {th} s {s} s2 {s2} th2 {th2} k {k} -> there {rt['hits']}/{rt['eligible']} hits, 0 false of {rt['ctrl']} same-realm (trial, map) / {rt['cross']} cross-realm trials")
        log(f"  TEST {test}: hits {r['hits']}/{r['eligible']}; same-realm false {r['ctrl_false']}/{r['ctrl']} (trial, map), trials {r['ctrl_trials_false']}/{r['ctrl_trials']}; cross-realm false trials {r['cross_false']}/{r['cross']}")
        log("    first sighting (s into the trial): " + ", ".join(f"{X}:{'-' if v is None else round(v)}" for X, v in r["times"].items()))
    return res
if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "masked"
    D = Data(kind, sys.argv[2] if len(sys.argv) > 2 else None)
    res = tune_and_test(D)
    pickle.dump({k: v[0] for k, v in res.items()}, open(L / f"chosen_{kind}.pkl", "wb"))
