# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Inventory of the copied trial_pictures evidence: one row per trial (session, trial, map, realm, n, hfov, date).
import json, zipfile, collections, sys, os
from pathlib import Path
L = Path(os.environ["DBM_SCRATCH"]) / "m20" / "landmarks"
E = L / "knowledge" / "evidence" / "trial_pictures"
rows = []
for j in sorted(E.glob("*.json")):
    d = json.loads(j.read_text())
    for it in d["items"]:
        if it.get("kind") != "pictures" or not it.get("n") or not it.get("file"):
            continue
        z = E / d["session"] / it["file"]
        if not z.exists():
            continue
        names = sorted(zipfile.ZipFile(z).namelist())
        mp = it["map_id"]
        rows.append(dict(key=f"{d['session']}#{it['trial']}", sid=d["session"], trial=it["trial"], map=mp,
                         realm=mp.split(".")[0] if mp else "", n=len(names), hfov=it.get("hfov"), zip=str(z),
                         t_last=int(names[-1].split(".")[0]) / 1000 if names else 0))
json.dump(rows, open(L / "inventory.json", "w"), indent=0)
bym = collections.defaultdict(list)
for r in rows: bym[(r["realm"], r["map"])].append(r)
print("trials", len(rows), "pictures", sum(r["n"] for r in rows), "maps", len(bym))
byr = collections.defaultdict(set)
for (rl, m) in bym: byr[rl].add(m)
for (rl, m), rs in sorted(bym.items()):
    print(f"{len(rs)} {sum(r['n'] for r in rs):5d} {m:55s} realm_maps={len(byr[rl])} days={sorted(set(r['sid'][:10] for r in rs))} hfov={sorted(set(r['hfov'] or 0 for r in rs))}")
