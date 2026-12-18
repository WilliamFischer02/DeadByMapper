# ruff: noqa
"""Re-score generator / gates-powered cues against the HUD's BRACKET: a counter drop seen at reading t_l happened between the previous
reading t_p (higher count) and t_l. A cue inside [t_p + search0 - 0.5, t_l + search1 + pattern + 1.5] matches that drop."""

import json
import sys
from pathlib import Path

bench, kdir = sys.argv[1], sys.argv[2]
shift = (
    len(sys.argv) > 3 and sys.argv[3] == "--shift"
)  # evaluation control: every bracket moved by U(20,60) s, random sign
import random

rnd = random.Random(11)
SP = {"generator_completed": ((-4.0, 3.0), 1.0), "exit_gates_powered": ((-4.0, 3.0), 1.5)}
res = json.load(open(bench))
tlc = {}


def counter(sid):
    if sid not in tlc:
        p = Path(kdir) / "evidence" / "trial_timeline" / f"{sid}.json"
        items = json.load(open(p)).get("items", []) if p.exists() else []
        tlc[sid] = sorted(
            [
                (int(i["t_ns"]), int(i["remaining"]))
                for i in items
                if i.get("kind") == "gen_counter" and i.get("source") != "manual" and "remaining" in i
            ]
        )
    return tlc[sid]


meta = {}
for p in Path(sys.argv[2]).parent.parent.joinpath("bench", "trials").glob("*.json"):
    d = json.load(open(p))
    for tr in d.get("trials", []):
        meta[(d["sid"], tr["k"])] = tr
tot = {}
for m in ("desktop", "laptop", "both"):
    tot[m] = {c: [0, 0, 0, 0] for c in SP}
hours = {"desktop": 0.0, "laptop": 0.0, "both": 0.0}
for r in res:
    seq = counter(r["sid"])
    pub = r["rows"]["_pub"]
    hours[r["machine"]] += r["hours"]
    hours["both"] += r["hours"]
    for cue, (search, pat) in SP.items():
        labels = []
        prev = None
        tr = meta[(r["sid"], r["trial"])]
        for t, rem in seq:
            if not (tr["s0"] <= t <= tr["end"]):
                prev = None
                continue
            if prev is not None and rem < prev[1]:
                if cue == "generator_completed" or rem == 0:
                    if shift:
                        d = int(rnd.choice((-1, 1)) * rnd.uniform(20, 60) * 1e9)
                        if tr["s0"] <= prev[0] + d and t + d <= tr["end"]:
                            labels.append((prev[0] + d, t + d))
                    else:
                        labels.append((prev[0], t))
            prev = (t, rem)
        # keep the labels the bench counted (inside this trial): same count as the bench's moments
        bl = r["rows"][cue]["labels"]
        cand = [i for i, e in enumerate(pub) if e[0] == cue]
        used = set()
        hits = 0
        t0 = min((e[1] for e in pub), default=0)
        for tp, tl in labels:
            lo = tp + int((search[0] - 0.5) * 1e9)
            hi = tl + int((search[1] + pat + 1.5) * 1e9)
            c = [i for i in cand if lo <= pub[i][1] <= hi and i not in used]
            if c:
                used.add(c[0])
                hits += 1
        n_lab = len(labels)
        fa = len([i for i in cand if i not in used])
        for m in (r["machine"], "both"):
            t = tot[m][cue]
            t[0] += n_lab
            t[1] += hits
            t[2] += fa
            t[3] += bl
for m in tot:
    h = hours[m]
    print(f"\n{m}: {h:.2f} trial-h")
    for c, (L, H, F, BL) in tot[m].items():
        det = H / L if L else 0
        ev = L / h
        tp = det * ev
        hi = (F + 3) / h
        print(
            f"  {c:<22} bracket labels {L} (bench {BL}) hits {H} det {det:.0%} FA {F} ({F / h:.1f}/h) plain prec {H / (H + F) if H + F else 0:.0%} prec-est {tp / (tp + hi):.0%}"
        )
