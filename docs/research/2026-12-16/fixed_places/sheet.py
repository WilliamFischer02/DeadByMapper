# ruff: noqa
# Research script of lane m17/fixed (2026-12-16): not shipped, not wired; reads recordings read-only, writes to the lane's scratch only.
"""Contact sheet for a res file: each link member (A | B side by side), then the top matches. Scratch only."""
from fcommon import *
import numpy as np
OLD = {t["key"]: t for t in json.loads((LK/"trials.json").read_text())}
def frames(key):
    if key in OLD: return OLD[key]["frames"], lambda i: LM/"frames"/f"{i}.jpg"
    tr = json.loads((OUT/"tr"/f"{key.replace('#','-')}.json").read_text()); sid = tr["sid"]
    return tr["frames"], lambda i: OUT/"frames"/f"{sid}_{i}.jpg"
def img_at(key, t):
    fr, path = frames(key); f = min(fr, key=lambda x: abs(x["t"]-t))
    im = cv2.imread(str(path(f["id"])))
    im = cv2.resize(im, (320, 180)) if im is not None else np.zeros((180, 320, 3), np.uint8)
    cv2.putText(im, f"{t:.0f}s", (4, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return im
r = json.loads(Path(sys.argv[1]).read_text())
rows = []
for k, lk in enumerate(r["links"]):
    for m in lk["members"]:
        row = np.hstack([img_at(r["a"], m[0]), img_at(r["b"], m[1])]); cv2.putText(row, f"L{k} inl {m[2]}", (330, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1); rows.append(row)
for t in r["top"][: int(sys.argv[3]) if len(sys.argv) > 3 else 6]:
    row = np.hstack([img_at(r["a"], t[2]), img_at(r["b"], t[5])]); cv2.putText(row, f"top inl {t[6]}", (330, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1); rows.append(row)
cv2.imwrite(sys.argv[2], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
