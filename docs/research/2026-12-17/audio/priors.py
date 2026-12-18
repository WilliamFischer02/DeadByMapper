# ruff: noqa
"""Post-hoc game-rule priors on the whole-trial bench output (causal: only HUD readings before the sound)."""

import json
import sys
from pathlib import Path

bench, kdir, trials_dir = sys.argv[1], sys.argv[2], sys.argv[3]
SPECS = {  # search window, pattern (s) as in cues.CUE_SPECS
    "generator_completed": ((-4.0, 3.0), 1.0),
    "exit_gates_powered": ((-4.0, 3.0), 1.5),
    "exit_gate_opened": ((-4.0, 3.0), 1.0),
    "survivor_hooked": ((-0.8, 0.2), 2.0),
    "survivor_sacrificed": ((-14.0, -7.0), 2.0),
}
res = json.load(open(bench))
tl_cache = {}


def timeline(sid):
    if sid not in tl_cache:
        p = Path(kdir) / "evidence" / "trial_timeline" / f"{sid}.json"
        items = json.load(open(p)).get("items", []) if p.exists() else []
        lp = Path(kdir) / "labels" / f"{sid}.json"
        if lp.exists():
            d = json.load(open(lp))
            items += d.get("items", d) if isinstance(d, dict) else d
        tl_cache[sid] = items
    return tl_cache[sid]


def remaining_at(items, t):
    best = None
    for it in items:
        if it.get("kind") == "gen_counter" and int(it["t_ns"]) <= t and "remaining" in it:
            if best is None or int(it["t_ns"]) >= best[0]:
                best = (int(it["t_ns"]), int(it["remaining"]))
    return None if best is None else best[1]


def zero_since(items, t):
    """time the HUD first showed 0 generators left, if before t"""
    ts = [
        int(it["t_ns"])
        for it in items
        if it.get("kind") == "gen_counter" and it.get("remaining") == 0 and int(it["t_ns"]) <= t
    ]
    return min(ts) if ts else None


def keep(cue, t, items, moments):
    if cue == "exit_gates_powered":
        r = remaining_at(items, t)
        return r is not None and r <= 1
    if cue == "exit_gate_opened":
        z = zero_since(items, t)
        return z is not None and t - z >= 15e9
    if cue == "survivor_sacrificed":
        return any(m["cue"] == "survivor_hooked" and m["t_ns"] <= t for m in moments)
    if cue == "generator_completed":
        r = remaining_at(items, t)
        return r is None or r >= 1
    return True


def match(pub, moments):
    used, rows = set(), {}
    for cue, (search, pat) in SPECS.items():
        ms = [m for m in moments if m["cue"] == cue]
        hits = 0
        for m in ms:
            lo = m["t_ns"] + int((search[0] - 0.5) * 1e9)
            hi = m["t_ns"] + int((search[1] + pat + 1.5) * 1e9)
            cand = [i for i, e in enumerate(pub) if e[0] == cue and lo <= e[1] <= hi and i not in used]
            if cand:
                used.add(cand[0])
                hits += 1
        rows[cue] = (len(ms), hits, sum(1 for i, e in enumerate(pub) if e[0] == cue and i not in used))
    return rows


meta = {}
for p in Path(trials_dir).glob("*.json"):
    d = json.load(open(p))
    for tr in d.get("trials", []):
        meta[(d["sid"], tr["k"])] = tr
tot = {k: {c: [0, 0, 0] for c in SPECS} for k in ("raw", "prior")}
hours = {"desktop": 0.0, "laptop": 0.0}
by_m = {m: {k: {c: [0, 0, 0] for c in SPECS} for k in ("raw", "prior")} for m in hours}
for r in res:
    tr = meta[(r["sid"], r["trial"])]
    pub = r["rows"]["_pub"]
    items = timeline(r["sid"])
    moments = tr["moments"]
    hours[r["machine"]] += r["hours"]
    for kind, pp in (("raw", pub), ("prior", [e for e in pub if keep(e[0], e[1], items, moments)])):
        for c, (L, H, F) in match(pp, moments).items():
            for tgt in (tot[kind][c], by_m[r["machine"]][kind][c]):
                tgt[0] += L
                tgt[1] += H
                tgt[2] += F
H = sum(hours.values())
for name, table, h in [("all", tot, H)] + [(m, by_m[m], hours[m]) for m in hours]:
    print(f"\n{name}: {h:.2f} trial-h")
    for c in SPECS:
        out = []
        for kind in ("raw", "prior"):
            L, Hh, F = table[kind][c]
            out.append(
                f"{kind}: {Hh}/{L} det {Hh / L if L else 0:.0%} FA {F} ({F / h if h else 0:.1f}/h) prec {Hh / (Hh + F) if Hh + F else 0:.0%}"
            )
        print(f"  {c:<22} " + " | ".join(out))
