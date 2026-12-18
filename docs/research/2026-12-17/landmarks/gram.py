# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Cosine of every kept picture with every picture of the POOL (trials of maps that have >= 2 trials in a realm with >= 2 maps):
# G[all, pool] fp16, memory-mapped by step2_eval. One per descriptor kind.
from lcommon import *
import collections
def index():
    rows, off = [], 0
    for r in INV:
        n = r["n_feat"] if "n_feat" in r else len(np.load(FEAT / f"{fk(r['key'])}.npz")["t"])
        rows.append((r["key"], off, off + n)); off += n
    return rows, off
def pool_keys():
    maps_of = collections.defaultdict(set); trials_of = collections.Counter()
    for r in INV: maps_of[r["realm"]].add(r["map"]); trials_of[r["map"]] += 1
    return [r["key"] for r in INV if len(maps_of[r["realm"]]) >= 2]  # every trial of a realm with >= 2 maps (shuffled labels need them all)
if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "masked"
    rows, n = index(); pk = set(pool_keys())
    A = np.zeros((n, 8448), np.float16)
    for k, a, b in rows: A[a:b] = load_feat(k, kind)[1].astype(np.float16)
    pidx = np.concatenate([np.arange(a, b) for k, a, b in rows if k in pk])
    P = A[pidx].astype(np.float32)
    G = np.lib.format.open_memmap(L / f"gram_{kind}.npy", mode="w+", dtype=np.float16, shape=(n, len(pidx)))
    for s in range(0, n, 2048):
        guard(); G[s:s + 2048] = (A[s:s + 2048].astype(np.float32) @ P.T).astype(np.float16)
    G.flush()
    json.dump({"rows": rows, "pool": pidx.tolist(), "pool_keys": sorted(pk)}, open(L / f"gram_{kind}.json", "w"))
    print("gram", n, len(pidx))
