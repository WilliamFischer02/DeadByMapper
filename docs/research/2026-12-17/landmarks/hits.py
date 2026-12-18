# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# The held-out sightings at the chosen thresholds (method A): per hit trial, its sighting pictures and the landmark picture each matched,
# for an EYE check (scratch sheet), and the sighting times for step 4.
from lcommon import *
import cv2, warnings
warnings.filterwarnings("ignore")
import step2_eval as ev
from sheets import picture, label
CHOSEN = {"B": (0.5, 0.35, 0.4, 0.95, 1), "A": (0.7, 0.35, 0.4, 0.95, 1)}  # fold scored -> params tuned on the other fold
D = ev.Data("masked"); out = {}
roc = D.rows_of_col
def key_of(g): return next(k for k, (a, b) in D.rows.items() if a <= g < b)
tiles = []
for fold, (th, s, s2, th2, k) in CHOSEN.items():
    for realm in ev.FOLDS[fold]:
        c = D.C[realm]
        if len(c["maps"]) < 2: continue
        for X in c["keys"]:
            for M in c["maps"]:
                E, own = D.landmarks(realm, X, M, th, s)
                if not len(E): continue
                a, b = D.rows[X]; Es = np.sort(E); S = np.asarray(D.G[a:b][:, Es], np.float32)
                pr = c["outer"][X][:, c["maps"].index(M)]
                hit = np.nonzero((S.max(1) >= s2) & (pr >= th2))[0]
                for i in hit:
                    g = roc[int(Es[S[i].argmax()])]; kk = key_of(g); j = g - D.rows[kk][0]
                    own_map = c["labels"][X] == M
                    out.setdefault(X, []).append(dict(map=M, own=own_map, t=float(D.t[X][i]), cos=float(S[i].max()), p=float(pr[i]), lm_key=kk, lm_t=float(D.t[kk][j])))
                    tiles.append(np.hstack([label(picture(X, int(i)), f"{'HIT' if own_map else 'FALSE'} {X[5:16]} t{D.t[X][i]:.0f} c{S[i].max():.2f}"),
                                            label(picture(kk, int(j)), f"landmark {kk[5:16]} t{D.t[kk][j]:.0f}")]))
json.dump(out, open(L / "hits.json", "w"), indent=1)
for X, v in out.items(): print(X, [(r["map"].split(".")[1], r["own"], round(r["t"]), round(r["cos"], 2), r["lm_key"], round(r["lm_t"])) for r in v])
if tiles: cv2.imwrite(str(L / "sheets" / "hits_masked.jpg"), np.vstack(tiles[:16]), [cv2.IMWRITE_JPEG_QUALITY, 85])
