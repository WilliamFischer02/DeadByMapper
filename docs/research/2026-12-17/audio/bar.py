# ruff: noqa
"""Whole-trial results against the publishing bar: det >= 50 %, precision >= 80 % with the rule-of-three upper FA bound."""

import json
import sys

CUES = ["generator_completed", "exit_gates_powered", "exit_gate_opened", "survivor_hooked", "survivor_sacrificed"]
res = json.load(open(sys.argv[1]))
groups = {}
for r in res:
    key = r["plan"] if not r["plan"].startswith("fold") else "folds"
    groups.setdefault((key, r["machine"]), []).append(r)
    groups.setdefault((key, "both"), []).append(r)
for (plan, m), rows in sorted(groups.items()):
    h = sum(r["hours"] for r in rows)
    print(f"\n{plan} test={m}: {len(rows)} trials, {h:.2f} trial-h")
    print("cue                    hits/labels  det   FA  FA/h  FA-trials  plain-prec  FA-upper/h  prec-est  bar")
    for c in CUES:
        L = sum(r["rows"][c]["labels"] for r in rows)
        H = sum(r["rows"][c]["hits"] for r in rows)
        F = sum(r["rows"][c]["false"] for r in rows)
        ft = sum(1 for r in rows if r["rows"][c]["false"])
        det = H / L if L else 0.0
        ev_h = L / h
        tp = det * ev_h
        fa_hi = (F + 3) / h
        pe = tp / (tp + fa_hi) if tp + fa_hi else 0.0
        ok = "PASS" if det >= 0.5 and pe >= 0.8 and L >= 3 else "fail"
        pp = H / (H + F) if H + F else float("nan")
        print(
            f"{c:<22} {H:4d}/{L:<4d}     {det:4.0%} {F:4d} {F / h:5.1f}  {ft:3d}/{len(rows):<3d}    {pp:5.0%}      {fa_hi:6.2f}     {pe:5.0%}   {ok}"
        )
