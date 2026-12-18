# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# The trade-off behind step2_eval's choice: per fold, the most held-out hits reachable at each number of false trials (same-realm
# (trial, map) controls + cross-realm trials), over the whole grid. In-sample per fold - an optimistic ceiling, not a score.
from lcommon import *
import itertools, warnings
warnings.filterwarnings("ignore")
import step2_eval as ev
kind = sys.argv[1]; cache = sys.argv[2] if len(sys.argv) > 2 else None
D = ev.Data(kind, cache)
for fold in ("A", "B"):
    best = {}
    el = ev.eligible_of(D, ev.FOLDS[fold])
    for th, s in itertools.product(ev.GRID["th"], ev.GRID["s"]):
        guard(); w, x = ev.precompute(D, ev.FOLDS[fold], th, s)
        for s2, th2, k in itertools.product(ev.GRID["s2"], ev.GRID["th2"], ev.GRID["k"]):
            r = ev.score(w, x, el, s2, th2, k); f = r["ctrl_false"] + r["cross_false"]
            if r["hits"] > best.get(f, (-1,))[0]: best[f] = (r["hits"], (th, s, s2, th2, k), r["ctrl_false"], r["ctrl"], r["cross_false"], r["cross"])
    print(f"fold {fold}: eligible {len(el)}")
    m = -1
    for f in sorted(best):
        if best[f][0] > m:
            m = best[f][0]; h, p, cf, cn, xf, xn = best[f]
            print(f"   false {f:3d} (same-realm {cf}/{cn}, cross {xf}/{xn}): hits {h}  pars th,s,s2,th2,k={p}")
