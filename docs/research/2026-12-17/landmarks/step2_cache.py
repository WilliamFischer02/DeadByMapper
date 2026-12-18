# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Step 2: per REALM, a classifier "which map of this realm is this picture from" on MegaLoc descriptors (PCA + logistic regression,
# every trial weighted alike), split by TRIAL. For every held-out trial X of a realm (nested, nothing fit on X):
#   inner: for every other trial U whose map has >= 2 trials left, a model without X and U scores U's pictures -> p(own map) per picture
#   outer: a model without X scores X's pictures -> p(map) for every map of the realm
# Cached to disk; thresholds are applied later (step2_eval.py). Labels can be shuffled between the realm's trials (control).
from lcommon import *
import collections, pickle
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
NPC = 128
def realm_trials():
    r = collections.defaultdict(list)
    for t in INV: r[t["realm"]].append(t["key"])
    return r
_F = {}
def feat(key, kind):
    if (key, kind) not in _F: _F[(key, kind)] = load_feat(key, kind)
    return _F[(key, kind)]
def fit(keys, labels, kind, maps):
    X = np.concatenate([feat(k, kind)[1] for k in keys]); y = np.concatenate([[maps.index(labels[k])] * len(feat(k, kind)[1]) for k in keys])
    w = np.concatenate([[1.0 / len(feat(k, kind)[1])] * len(feat(k, kind)[1]) for k in keys]); w *= len(w) / w.sum()
    pca = PCA(NPC if kind != "colour" else min(NPC, X.shape[1]), random_state=0).fit(X)
    present = sorted(set(y.tolist()))
    if len(present) < 2: return None
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(pca.transform(X), y, sample_weight=w)
    return pca, lr
def predict(model, key, kind, nmaps):
    pca, lr = model; p = np.zeros((len(feat(key, kind)[1]), nmaps), np.float32)
    p[:, lr.classes_] = lr.predict_proba(pca.transform(feat(key, kind)[1])); return p
def run_realm(keys, labels, kind):
    maps = sorted(set(labels[k] for k in keys)); out = {"maps": maps, "keys": keys, "labels": dict(labels), "outer": {}, "inner": {}}
    if len(maps) < 2: return out
    for X in keys:
        guard(); T = [k for k in keys if k != X]
        m = fit(T, labels, kind, maps)
        out["outer"][X] = predict(m, X, kind, len(maps)) if m else None
        cnt = collections.Counter(labels[k] for k in T)
        for U in T:
            if cnt[labels[U]] < 2: continue
            mu = fit([k for k in T if k != U], labels, kind, maps)
            out["inner"][(X, U)] = predict(mu, U, kind, len(maps))[:, maps.index(labels[U])] if mu else None
    # tables for cross-realm controls: everything of the realm
    m = fit(keys, labels, kind, maps); out["full"] = m
    cnt = collections.Counter(labels[k] for k in keys)
    for U in keys:
        if cnt[labels[U]] < 2: continue
        mu = fit([k for k in keys if k != U], labels, kind, maps)
        out["inner"][(None, U)] = predict(mu, U, kind, len(maps))[:, maps.index(labels[U])] if mu else None
    return out
if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "masked"; shuffle = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    rng = np.random.default_rng(max(shuffle, 0))
    res = {}
    t0 = time.time()
    for realm, keys in sorted(realm_trials().items()):
        labels = {k: BYKEY[k]["map"] for k in keys}
        if shuffle >= 0:
            v = [labels[k] for k in keys]; rng.shuffle(v); labels = dict(zip(keys, v))
        res[realm] = run_realm(keys, labels, kind)
        print(realm, len(keys), len(set(labels.values())), f"{time.time() - t0:.0f} s", flush=True)
        _F.clear()
    name = f"cache_{kind}" + (f"_shuf{shuffle}" if shuffle >= 0 else "") + ".pkl"
    pickle.dump(res, open(L / name, "wb")); print("saved", name)
