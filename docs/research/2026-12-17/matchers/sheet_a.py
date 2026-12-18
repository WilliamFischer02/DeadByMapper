# ruff: noqa
"""Contact sheet (scratch only) of the best LoMa frame pair for chosen stop pairs of experiment A, inlier lines drawn."""
from mcommon import *
import numpy as np, cv2, torch
from deadbymapper.perception.place import place_mask
import lomalib
from exp_a_lib import geo_full
PM = place_mask(H, W)
lm, _ = lomalib.load()
meta = {(s["sid"][-6:], s["k"]): s for s in json.loads((OUT / "A" / "meta.json").read_text())}
want = [tuple(x.split(":")) for x in sys.argv[2:]]
tiles = []
for sid6, a, b in want:
    sa, sb = meta[(sid6, int(a))], meta[(sid6, int(b))]
    def fr(s):
        out = []
        for i in range(0, s["n"], max(1, s["n"] // 6)):
            p = OUT / "A" / "frames" / f"{s['sid']}_{s['k']:02d}_{i:02d}.jpg"
            x, d, _ = lomalib.features(lm, p); k = PM[np.clip(x[:, 1].astype(int), 0, H - 1), np.clip(x[:, 0].astype(int), 0, W - 1)] > 0
            out.append((p, x[k], d[k], s["t"][i]))
        return out
    A, B = fr(sa), fr(sb)
    best = None
    for pa, xa, da, ta in A:
        for pb, xb, db, tb in B:
            (ia, ib), = lomalib.match_batch(lm, [(xa, da, xb, db)])
            inl, sp, m = geo_full(xa[ia].astype(np.float32), xb[ib].astype(np.float32))
            if best is None or (sp, inl) > best[0]: best = ((sp, inl), pa, pb, xa[ia][m], xb[ib][m], ta, tb)
    (sp, inl), pa, pb, qa, qb, ta, tb = best
    ia_, ib_ = cv2.imread(str(pa)), cv2.imread(str(pb))
    t = np.hstack([ia_, ib_])
    for (x1, y1), (x2, y2) in list(zip(qa, qb))[::max(1, len(qa) // 60)]:
        cv2.line(t, (int(x1), int(y1)), (int(x2) + W, int(y2)), (0, 255, 255), 1)
    cv2.putText(t, f"{sid6} stop {a} ({ta:.0f}s) vs {b} ({tb:.0f}s): {sa['pid'] or '-'} / {sb['pid'] or '-'}  inl {inl} spread {sp}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    tiles.append(t)
cv2.imwrite(str(OUT / "A" / sys.argv[1]), cv2.resize(np.vstack(tiles), None, fx=0.75, fy=0.75), [cv2.IMWRITE_JPEG_QUALITY, 85])
