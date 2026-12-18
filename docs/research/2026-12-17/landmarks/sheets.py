# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Contact sheets (scratch only): per map, the landmark pictures built from ALL its trials at the chosen thresholds, grouped in connected
# components (cross-trial edges); and the sightings in held-out trials. Never in git.
from lcommon import *
import cv2, pickle, collections
import step2_eval as ev
def picture(key, idx):
    import zipfile
    with zipfile.ZipFile(BYKEY[key]["zip"]) as z:
        names = sorted(z.namelist()); img = cv2.imdecode(np.frombuffer(z.read(names[idx]), np.uint8), 1)
    return cv2.resize(trial_box(img), (240, 135))
def label(img, txt):
    img = img.copy(); cv2.rectangle(img, (0, 0), (240, 14), (0, 0, 0), -1); cv2.putText(img, txt, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1); return img
def components(D, E, own):
    rows = np.array([D.rows_of_col[c] for c in E]); order = np.argsort(rows)
    S = np.asarray(D.G[rows[order]][:, E], np.float32)[np.argsort(order)]
    return S
if __name__ == "__main__":
    kind = sys.argv[1]; th, s = float(sys.argv[2]), float(sys.argv[3]); out = L / "sheets"; out.mkdir(exist_ok=True)
    D = ev.Data(kind)
    for realm, c in D.C.items():
        if len(c["maps"]) < 2: continue
        for M in c["maps"]:
            E, own = D.landmarks(realm, None, M, th, s)
            if not len(E): continue
            S = components(D, E, own); own = np.array(own)
            # union-find on cross-trial edges
            par = list(range(len(E)))
            def f(i):
                while par[i] != i: par[i] = par[par[i]]; i = par[i]
                return i
            ii, jj = np.nonzero((S >= s) & (own[:, None] != own[None, :]))
            for i, j in zip(ii, jj): par[f(i)] = f(j)
            comp = collections.defaultdict(list)
            for i in range(len(E)): comp[f(i)].append(i)
            comps = sorted(comp.values(), key=lambda v: -len(set(own[v])) * 1000 - len(v))[:8]
            tiles = []
            for v in comps:
                row = []
                for i in v[:6]:
                    g = D.rows_of_col[E[i]]; key = next(k for k, (a, b) in D.rows.items() if a <= g < b); idx = g - D.rows[key][0]
                    row.append(label(picture(key, idx), f"{key[5:16]} t{D.t[key][idx]:.0f} n{len(v)} tr{len(set(own[v]))}"))
                while len(row) < 6: row.append(np.zeros((135, 240, 3), np.uint8))
                tiles.append(np.hstack(row))
            cv2.imwrite(str(out / f"{kind}_{M.split('.')[1]}.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
            print(M, "landmark pictures", len(E), "components", len(comp), "multi-trial comps", sum(len(set(own[v])) >= 2 for v in comp.values()))
