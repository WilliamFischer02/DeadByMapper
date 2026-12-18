# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): lists the frames earlier lanes already cut (m14 landmarks, m17 fixed), no new frame is read.
"""Out: B/catalogue.json: per trial key, sid, map, realm, hfov, frames [{id, t, path}], RootSIFT feature file."""
from mcommon import *
cat = []
for t in json.loads((LK / "trials.json").read_text()):
    fr = [{"id": f["id"], "t": f["t"], "path": str(LM / "frames" / f"{f['id']}.jpg")} for f in t["frames"]]
    cat.append({"key": t["key"], "sid": t["sid"], "map": t["map"], "realm": t["map"].split(".")[0], "hfov": t["hfov"], "frames": fr,
                "sift": str(LM / "feats" / f"{t['sid']}.npz"), "src": "m14"})
for p in sorted((FX / "tr").glob("*.json")):
    if p.stat().st_size < 10: continue
    t = json.loads(p.read_text())
    fr = [{"id": f["id"], "t": f["t"], "path": str(FX / "frames" / f"{t['sid']}_{f['id']}.jpg")} for f in t["frames"]]
    cat.append({"key": t["key"], "sid": t["sid"], "map": t["map"], "realm": t["map"].split(".")[0], "hfov": t["hfov"], "frames": fr,
                "sift": str(FX / "feats" / f"{t['sid']}.npz"), "src": "m17"})
missing = [f["path"] for t in cat for f in t["frames"] if not Path(f["path"]).exists()]
(OUT / "B").mkdir(exist_ok=True)
(OUT / "B" / "catalogue.json").write_text(json.dumps(cat))
import collections
c = collections.Counter(t["map"] for t in cat)
print(len(cat), "trials", sum(len(t["frames"]) for t in cat), "frames; missing", len(missing))
print({k.split(".")[1]: v for k, v in c.items() if v >= 3})
