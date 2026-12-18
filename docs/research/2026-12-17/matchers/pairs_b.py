# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): the trial pairs of experiment B and their two folds.
"""Two folds split by REALM (so a same-realm pair is never split): thresholds are chosen on one fold's different-map pairs and scored
once on the other fold. Positives: every same-map pair on the 8 maps with >= 3 trials. Nulls: different-map pairs inside a fold - all
same-realm ones, then a seeded random sample of the rest. Same-map pairs of maps with 2 trials are not used. Out: B/pairs.json"""
from mcommon import *
import random, itertools
FOLD1 = {"crotus_prenn_asylum", "hawkins_national_laboratory", "autohaven_wreckers", "ormond", "grave_of_glenvale", "silent_hill", "macmillan_estate"}
def build(n_other=60, seed=7):
    cat = json.loads((OUT / "B" / "catalogue.json").read_text())
    import collections
    nmap = collections.Counter(t["map"] for t in cat)
    for t in cat: t["fold"] = 1 if t["realm"] in FOLD1 else 2
    pos, realm, other = [], [], []
    for a, b in itertools.combinations(cat, 2):
        if a["fold"] != b["fold"]: continue
        if a["map"] == b["map"]:
            if nmap[a["map"]] >= 3: pos.append((a["key"], b["key"], "same_map", a["fold"]))
            continue
        (realm if a["realm"] == b["realm"] else other).append((a["key"], b["key"], "same_realm" if a["realm"] == b["realm"] else "other", a["fold"]))
    rng = random.Random(seed); rng.shuffle(other)
    f1 = [q for q in other if q[3] == 1][:n_other]; f2 = [q for q in other if q[3] == 2][:n_other]
    pick = [p for ab in zip(f1, f2) for p in ab]  # interleaved, so a partial run stays balanced
    rest = [p for p in other if p not in pick]
    return pos, realm, pick, rest, cat
if __name__ == "__main__":
    pos, realm, pick, rest, cat = build()
    print("folds:", {f: sum(t["fold"] == f for t in cat) for f in (1, 2)}, "trials")
    for name, L in (("same-map", pos), ("same-realm null", realm), ("other null (sample)", pick), ("other null (rest)", rest)):
        print(name, len(L), {f: sum(p[3] == f for p in L) for f in (1, 2)})
    (OUT / "B" / "pairs.json").write_text(json.dumps({"order": pos + realm + pick + rest, "n_core": len(pos) + len(realm) + len(pick)}))
