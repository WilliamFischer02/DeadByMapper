# ruff: noqa
"""Experiment A summary, plus the faithfulness check against the old m14/odometry log (ORB per pair)."""
from mcommon import *
import numpy as np, re
rows = json.loads((OUT / "A" / "scores.json").read_text())
old = {}
for ln in (SCR / "m14" / "odometry" / "places_match.log").read_text().splitlines():
    m = re.match(r"(\d{6})\s+(\d+)-\s*(\d+) same=(\d) gap=\s*([\d.]+)s\s+xfeat spread\s+(\d+).*orb spread\s+(\d+)", ln)
    if m: old[(m[1], int(m[2]), int(m[3]))] = (int(m[4]), int(m[6]), int(m[7]))
print("old pairs", len(old), "old same", sum(v[0] for v in old.values()))
both = [(r, old.get((r["sid"][-6:], r["a"], r["b"]))) for r in rows]
mt = [(r, o) for r, o in both if o is not None]
print("pairs now", len(rows), "same now", sum(r["same"] for r in rows), "; found in old log", len(mt), "; label agreement", all(bool(o[0]) == r["same"] for r, o in mt))
d = np.array([r["orb"][1] - o[2] for r, o in mt]); print("ORB spread now - old: mean %.2f, |diff|<=2 in %d of %d, corr %.3f" % (d.mean(), (np.abs(d) <= 2).sum(), len(d), np.corrcoef([r["orb"][1] for r, o in mt], [o[2] for r, o in mt])[0, 1]))
def auc(s, d):
    s, d = np.asarray(s, float), np.asarray(d, float)
    return float(((s[:, None] > d[None]).sum() + 0.5 * (s[:, None] == d[None]).sum()) / (len(s) * len(d)))
def report(name, f, rows=rows):
    s = [f(r) for r in rows if r["same"]]; d = [f(r) for r in rows if not r["same"]]
    thr = max(d); acc = sum(x > thr for x in s); lg = [f(r) for r in rows if r["same"] and r["gap"] > 60]
    top = sorted(d)[-3:]
    print(f"{name:12s} same {len(s)} diff {len(d)}: accepted at 0 false {acc}/{len(s)}, long (>60 s) {sum(x > thr for x in lg)}/{len(lg)}, AUC {auc(s, d):.3f}, diff max {thr:.3f} (top3 {top}), same scores {sorted(s)}")
report("orb spread", lambda r: r["orb"][1])
report("loma spread", lambda r: r["loma"][1])
report("loma inl", lambda r: r["loma"][0])
report("mega plain", lambda r: r["mega_plain"])
report("mega masked", lambda r: r["mega_masked"])
print("old log restricted to the same pairs:")
ol = [(o[0], o[1], o[2]) for r, o in mt]
for nm, k in (("xfeat old", 1), ("orb old", 2)):
    s = [x[k] for x in ol if x[0]]; dd = [x[k] for x in ol if not x[0]]; print(f"{nm}: accepted at 0 false {sum(x > max(dd) for x in s)}/{len(s)}, AUC {auc(s, dd):.3f}")
# strongest different-place pairs for LoMa
for r in sorted([r for r in rows if not r["same"]], key=lambda r: -r["loma"][1])[:6]: print("  top diff", r["sid"][-6:], r["a"], r["b"], r["gap"], r["loma"])
for r in sorted([r for r in rows if r["same"]], key=lambda r: -r["loma"][1]): print("  same", r["sid"][-6:], r["a"], r["b"], r["gap"], "loma", r["loma"], "orb", r["orb"])
