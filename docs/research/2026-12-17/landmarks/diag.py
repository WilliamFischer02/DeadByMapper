# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# How well does the per-realm classifier tell the maps of a realm apart on held-out TRIALS? Per realm: picture accuracy, trial accuracy
# (mean probability), share of pictures with p(own) >= 0.9 and with p(wrong map) >= 0.9; chance = 1 / maps.
import sys, pickle, collections, warnings
warnings.filterwarnings("ignore")
import numpy as np
from lcommon import L
for name in sys.argv[1:]:
    C = pickle.load(open(L / name, "rb")); tot = collections.Counter()
    print("==", name)
    for realm, c in sorted(C.items()):
        if len(c["maps"]) < 2: continue
        pa = []; ta = []; conf_ok = conf_bad = n = 0
        if not any(p is not None and sum(v == c["labels"][X] for v in c["labels"].values()) >= 2 for X, p in c["outer"].items()): continue
        for X, p in c["outer"].items():
            if p is None or sum(v == c["labels"][X] for v in c["labels"].values()) < 2: continue
            y = c["maps"].index(c["labels"][X]); pa.append((p.argmax(1) == y).mean()); ta.append(p.mean(0).argmax() == y)
            conf_ok += int((p[:, y] >= 0.9).sum()); conf_bad += int(((p >= 0.9).any(1) & (p.argmax(1) != y)).sum()); n += len(p)
        tot["n"] += n; tot["ok"] += conf_ok; tot["bad"] += conf_bad; tot["tr"] += len(ta); tot["trok"] += sum(ta)
        print(f"  {realm:28s} maps {len(c['maps'])} trials {len(ta):2d}: picture acc {np.mean(pa):.2f} (chance {1/len(c['maps']):.2f}), trial acc {sum(ta)}/{len(ta)}, "
              f"p>=0.9 own {conf_ok/n:.3f} wrong {conf_bad/n:.3f}")
    print(f"  ALL: trial acc {tot['trok']}/{tot['tr']}, pictures p>=0.9 own {tot['ok']/tot['n']:.3f}, wrong {tot['bad']/tot['n']:.3f}")
