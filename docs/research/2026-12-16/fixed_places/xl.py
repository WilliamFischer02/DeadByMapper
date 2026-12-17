# ruff: noqa
# Research script of lane m17/fixed (2026-12-16): not shipped, not wired; reads recordings read-only, writes to the lane's scratch only.
"""Match pairs (m15 xmatch recipe: VLAD top-8 both ways, two_view) and run find_links (frozen LinkParams), with shuffled / reversed controls.
usage: xl.py A_key B_key [...pairs]; out: xm/<A>__<B>.npz and res/<A>__<B>.json"""
from fcommon import *
import numpy as np, random
from deadbymapper.perception.cross_trial_links import two_view, CrossMatch, View, LinkParams, find_links
K = 8
EXTRA = [(0.78, 0.0, 1.0, 0.17)]
W, H = 640, 360
vm = np.load(LM/"vlad_model.npz"); CEN, MU, P = vm["centers"], vm["mu"], vm["P"]
OLD = {t["key"]: t for t in json.loads((LK/"trials.json").read_text())}
def rs(d):
    f = d.astype(np.float32); f /= f.sum(axis=1, keepdims=True) + 1e-7; return np.sqrt(f)
def vlad(desc):
    v = np.zeros_like(CEN)
    if len(desc):
        d2 = (desc**2).sum(1)[:, None] - 2*desc@CEN.T + (CEN**2).sum(1)[None]; a = np.argmin(d2, axis=1)
        for c in np.unique(a): v[c] = (desc[a == c] - CEN[c]).sum(0)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); v = v.ravel(); v = np.sign(v)*np.sqrt(np.abs(v)); v /= max(np.linalg.norm(v), 1e-9)
    g = (v - MU) @ P.T; return (g / max(np.linalg.norm(g), 1e-9)).astype(np.float32)
def trial(key):
    if key in OLD:
        tr = OLD[key]; z = np.load(LM/"feats"/f"{tr['sid']}.npz"); extra = True
    else:
        tr = json.loads((OUT/"tr"/f"{key.replace('#','-')}.json").read_text()); z = np.load(OUT/"feats"/f"{tr['sid']}.npz"); extra = False
    ids, n, kp, de = z["ids"], z["n"], z["kp"].astype(np.float32), z["desc"]
    f = {}; off = 0
    for i, k in zip(ids, n):
        a, d = kp[off:off+k, :2], de[off:off+k]; off += k
        keep = np.ones(len(a), bool)
        if extra:
            for x0, y0, x1, y1 in EXTRA:
                keep &= ~((a[:, 0] >= x0*W) & (a[:, 0] <= x1*W) & (a[:, 1] >= y0*H) & (a[:, 1] <= y1*H))
        f[int(i)] = (a[keep].copy(), d[keep].copy())
    fr = [x for x in tr["frames"] if x["id"] in f]
    views = [View(key, x["t"], x["x"], x["y"], x["h"], x["w"], x["seg"], x.get("rate", 0.0)) for x in fr]
    pts = [f[x["id"]][0] for x in fr]; R = [rs(f[x["id"]][1]) for x in fr]
    return {"views": views, "ids": [x["id"] for x in fr], "pts": pts, "rs": R, "G": np.stack([vlad(d) for d in R]), "hfov": tr["hfov"], "map": tr["map"], "sid": tr["sid"]}
def run(ka, kb):
    name = f"{ka.replace('#','-')}__{kb.replace('#','-')}"
    (OUT/"xm").mkdir(exist_ok=True); (OUT/"res").mkdir(exist_ok=True)
    A, B = trial(ka), trial(kb)
    dst = OUT/"xm"/f"{name}.npz"
    if dst.exists():
        rows = [tuple(r) for r in np.load(dst)["m"]]
    else:
        sim = A["G"] @ B["G"].T; cand = set()
        for i in range(sim.shape[0]):
            for j in np.argsort(-sim[i])[:K]: cand.add((i, int(j)))
        for j in range(sim.shape[1]):
            for i in np.argsort(-sim[:, j])[:K]: cand.add((int(i), j))
        rows = []
        for n, (i, j) in enumerate(sorted(cand)):
            if n % 300 == 0 and game_running(): print("GAME"); sys.exit(75)
            tv = two_view(A["pts"][i], A["rs"][i], A["hfov"], B["pts"][j], B["rs"][j], B["hfov"])
            if tv.inliers >= 15 and tv.yaw_deg is not None:
                td = tv.t_dir or (np.nan, np.nan, np.nan)
                rows.append((i, j, tv.inliers, tv.yaw_deg, *td, tv.spread))
        np.savez_compressed(dst, m=np.array(rows, np.float64).reshape(-1, 8), checked=len(cand))
    ms = []
    for r in rows:
        td = None if np.isnan(r[4]) else (float(r[4]), float(r[5]), float(r[6]))
        ms.append(CrossMatch(A["views"][int(r[0])], B["views"][int(r[1])], int(r[2]), float(r[3]), td, float(r[7])))
    p = LinkParams()
    links = find_links(ms, p)
    shuf = []
    for s in range(5):
        rng = random.Random(s); bs = [m.b for m in ms]; rng.shuffle(bs)
        shuf.append(len(find_links([CrossMatch(m.a, b, m.inliers, m.yaw_deg, m.t_dir, m.spread) for m, b in zip(ms, bs)], p)))
    vb = B["views"]; ix = {id(v): k for k, v in enumerate(vb)}
    rev = len(find_links([CrossMatch(m.a, vb[len(vb)-1-ix[id(m.b)]], m.inliers, m.yaw_deg, m.t_dir, m.spread) for m in ms], p))
    n25 = sum(m.inliers >= 25 for m in ms)
    # top matches for eye check: (a_frame_id, b_frame_id, inliers)
    top = sorted(rows, key=lambda r: -r[2])[:12]
    out = {"a": ka, "b": kb, "map_a": A["map"], "map_b": B["map"], "n25": n25, "links": [lk.to_record() for lk in links], "shuf": shuf, "rev": rev,
           "top": [(A["sid"], A["ids"][int(r[0])], round(A["views"][int(r[0])].t_s, 1), B["sid"], B["ids"][int(r[1])], round(B["views"][int(r[1])].t_s, 1), int(r[2])) for r in top]}
    (OUT/"res"/f"{name}.json").write_text(json.dumps(out))
    print(ka, kb, A["map"].split(".")[-1], B["map"].split(".")[-1], "n25", n25, "links", [lk.places for lk in links], "shuf", shuf, "rev", rev, flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2): run(a[i], a[i+1])
