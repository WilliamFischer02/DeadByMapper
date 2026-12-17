# ruff: noqa
# Research script of lane m17/fixed (2026-12-16): not shipped, not wired; reads recordings read-only, writes to the lane's scratch only.
"""Step 3: per trial, earliest trial time with a verified match (>= THR inliers) to another trial of the same map; leave-one-out over subsets.
Same stat on different-map pairs (control). Uses m15 xm (old pairs) + my xm (new pairs)."""
from fcommon import *
import numpy as np, itertools, glob
OLD = {t["key"]: t for t in json.loads((LK/"trials.json").read_text())}
OID = {f["id"]: (k, f["t"]) for k, t in OLD.items() for f in t["frames"]}
import xl
xl.vlad = lambda d: np.zeros(P_DIM, np.float32)
P_DIM = xl.P.shape[0]
_tc = {}
def tl(key):
    if key not in _tc:
        _tc[key] = [v.t_s for v in xl.trial(key)["views"]]
    return _tc[key]
def mapof(key):
    if key in OLD: return OLD[key]["map"]
    return json.loads((OUT/"tr"/f"{key.replace('#','-')}.json").read_text())["map"]
E = {}  # (ka, kb) -> list of (tA, tB, inl)
for p in glob.glob(str(LK/"xm"/"*.npz")):
    n = Path(p).stem
    if "partial" in n: continue
    a, b = n.split("__"); ka, kb = a[:-2] + "#" + a[-1], b[:-2] + "#" + b[-1]
    if ka == kb: continue
    m = np.load(p)["m"]
    E[(ka, kb)] = [(OID[int(r[0])][1], OID[int(r[1])][1], int(r[2])) for r in m if r[7] >= 0.15]
for p in glob.glob(str(OUT/"xm"/"*.npz")):
    a, b = Path(p).stem.split("__"); ka, kb = a[:-2] + "#" + a[-1], b[:-2] + "#" + b[-1]
    m = np.load(p)["m"]; ta, tb = tl(ka), tl(kb)
    E[(ka, kb)] = [(ta[int(r[0])], tb[int(r[1])], int(r[2])) for r in m if r[7] >= 0.15]
def earliest(t, u, thr):
    best = np.inf
    for (ka, kb), ms in E.items():
        if (ka, kb) == (t, u): best = min([best] + [x[0] for x in ms if x[2] >= thr])
        if (ka, kb) == (u, t): best = min([best] + [x[1] for x in ms if x[2] >= thr])
    return best
keys = sorted({k for p in E for k in p})
maps = {}
for k in keys: maps.setdefault(mapof(k), []).append(k)
for thr in (40, 60):
    print(f"== THR {thr}")
    ctrl = [(a, b) for (a, b) in E if mapof(a) != mapof(b)]
    ce = [min(earliest(a, b, thr), earliest(b, a, thr)) for a, b in ctrl]
    print("controls (different maps):", len(ctrl), "pairs; with any match:", sum(np.isfinite(ce)), "; within 90s:", sum(np.array(ce) <= 90), "; within 180s:", sum(np.array(ce) <= 180))
    tab = {}
    for mp, ks in maps.items():
        if len(ks) < 2: continue
        for t in ks:
            others = [u for u in ks if u != t and ((t, u) in E or (u, t) in E)]
            for kk in range(1, len(others) + 1):
                for sub in itertools.combinations(others, kk):
                    e = min(earliest(t, u, thr) for u in sub)
                    tab.setdefault(kk, []).append((mp.split(".")[-1], e))
        print(mp.split(".")[-1], {t[:17]: [round(earliest(t, u, thr)) if np.isfinite(earliest(t, u, thr)) else None for u in ks if u != t] for t in ks})
    for kk, v in sorted(tab.items()):
        e = np.array([x[1] for x in v])
        print(f"known trials {kk}: n={len(e)}  P(match <=90s)={np.mean(e <= 90):.2f}  P(<=180s)={np.mean(e <= 180):.2f}  P(any)={np.mean(np.isfinite(e)):.2f}")
