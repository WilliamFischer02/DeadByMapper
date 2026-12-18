# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; writes to the lane's scratch only.
import json
from blib import CAT
from mcommon import OUT
d = json.load(open(OUT / "B" / "pair_scores.json"))
for m in ("RootSIFT | VLAD-3", "LoMa | MegaLoc-3", "MegaLoc cosine alone"):
    rows = sorted([r for r in d[m] if r[2] != "same_map"], key=lambda r: -r[4])[:5]
    print(m); [print("   ", r[2], r[3], CAT[r[0]]["map"].split(".")[1], "|", CAT[r[1]]["map"].split(".")[1], round(r[4], 3)) for r in rows]
    pos = sorted([r for r in d[m] if r[2] == "same_map"], key=lambda r: -r[4])
    print("    same-map by map:", {CAT[r[0]]["map"].split(".")[1][:12]: round(r[4], 2) for r in pos[::-1]})
