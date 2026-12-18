# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Step 4 (basis): what is a picture match between two PLACED trials of one map worth in metres? For every picture of trial A its best
# MegaLoc match in trial B; the distance between where the owner's placement puts the player at the two times, by cosine bin.
# Control that knows nothing: the same pictures paired with a random picture of B (same counts). Positions: positions.json
# (route_solve with the owner's keyframes; trials without keyframes are the old rigid hand placements - weaker, reported apart).
from lcommon import *
import collections, itertools
P = json.loads((L / "positions.json").read_text())
def pos(key, t):
    p = P[key]; tt = np.array(p["t"]); return np.interp(t, tt, p["x"]), np.interp(t, tt, p["y"]), (t >= tt[0]) & (t <= tt[-1])
bymap = collections.defaultdict(list)
for k, v in P.items():
    if k in BYKEY: bymap[v["map"]].append(k)
rng = np.random.default_rng(0); rows = []
for mp, ks in sorted(bymap.items()):
    for a, b in itertools.combinations(sorted(ks), 2):
        ta, A = load_feat(a); tb, B = load_feat(b); S = A @ B.T
        j = S.argmax(1); c = S.max(1)
        xa, ya, oka = pos(a, ta); xb, yb, okb = pos(b, tb[j]); d = np.hypot(xa - xb, ya - yb)
        jr = rng.integers(0, len(tb), len(ta)); xr, yr, okr = pos(b, tb[jr]); dr = np.hypot(xa - xr, ya - yr)
        kf = min(P[a]["player_groups"], P[b]["player_groups"]) >= 5
        ok = oka & okb & okr
        rows.append((mp, a, b, kf, c[ok], d[ok], dr[ok]))
        print(f"{mp.split('.')[1]:28s} {a[:17]} x {b[:17]} keyframes both: {kf}  n {ok.sum():4d}  best cos p99 {np.percentile(c[ok], 99):.2f}  "
              f"dist top-5% cos {np.median(d[ok][c[ok] >= np.percentile(c[ok], 95)]):.0f} m vs all {np.median(d[ok]):.0f} vs random {np.median(dr[ok]):.0f} m")
for label, sel in (("keyframed pairs", lambda r: r[3]), ("all placed pairs", lambda r: True)):
    R = [r for r in rows if sel(r)]
    if not R: continue
    c = np.concatenate([r[4] for r in R]); d = np.concatenate([r[5] for r in R]); dr = np.concatenate([r[6] for r in R])
    print(f"== {label}: {len(R)} trial pairs, {len(c)} pictures")
    for lo, hi in ((0, .3), (.3, .4), (.4, .45), (.45, .5), (.5, .55), (.55, .6), (.6, 1)):
        k = (c >= lo) & (c < hi)
        if k.sum():
            print(f"   cos {lo:.2f}-{hi:.2f}: n {k.sum():5d}  median distance {np.median(d[k]):5.1f} m  p25 {np.percentile(d[k], 25):5.1f}  share < 10 m {np.mean(d[k] < 10):.2f}   (random pairing: median {np.median(dr[k]):5.1f}, < 10 m {np.mean(dr[k] < 10):.2f})")
