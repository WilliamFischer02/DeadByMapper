# ruff: noqa
"""Evaluation control: the REAL detector's published cues matched against labels moved by U(20,60) s (random sign)."""

import json
import random
import sys
from pathlib import Path

SPECS = {
    "generator_completed": ((-4.0, 3.0), 1.0),
    "exit_gates_powered": ((-4.0, 3.0), 1.5),
    "exit_gate_opened": ((-4.0, 3.0), 1.0),
    "survivor_hooked": ((-0.8, 0.2), 2.0),
    "survivor_sacrificed": ((-14.0, -7.0), 2.0),
}
res = json.load(open(sys.argv[1]))
tdir = Path(sys.argv[2])
maxbr = float(sys.argv[3]) if len(sys.argv) > 3 else 0
meta = {}
for p in tdir.glob("*.json"):
    d = json.load(open(p))
    for tr in d.get("trials", []):
        meta[(d["sid"], tr["k"])] = tr
for seed in (1, 2, 3):
    rnd = random.Random(seed)
    tot = {c: [0, 0] for c in SPECS}
    for r in res:
        tr = meta[(r["sid"], r["trial"])]
        pub = r["rows"]["_pub"]
        used = set()
        for c, (s, p) in SPECS.items():
            for m in tr["moments"]:
                if m["cue"] != c:
                    continue
                t = m["t_ns"] + int(rnd.choice((-1, 1)) * rnd.uniform(20, 60) * 1e9)
                if not (tr["s0"] <= t <= tr["end"]):
                    continue
                lo = t + int((s[0] - 0.5) * 1e9)
                hi = t + int((s[1] + p + 1.5) * 1e9)
                cand = [i for i, e in enumerate(pub) if e[0] == c and lo <= e[1] <= hi and i not in used]
                tot[c][0] += 1
                if cand:
                    used.add(cand[0])
                    tot[c][1] += 1
    print("seed", seed, {c: f"{h}/{n} = {h / n if n else 0:.0%}" for c, (n, h) in tot.items()})
