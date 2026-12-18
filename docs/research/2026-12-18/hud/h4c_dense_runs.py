# ruff: noqa
# Research script of lane m21/hud (2026-12-18). NOT app code.
"""Dense strips (40 reads) of runs longer than 60 s, for EYE labelling (scratch only, no reader output).

uv run python h4c_dense_runs.py dev|held <run id,run id,...> <tag>
"""

import sys, cv2, numpy as np, common, sheet

cv2.setNumThreads(2)
half = sys.argv[1]
ids = [int(x) for x in sys.argv[2].split(",")]
tag = sys.argv[3]
K = {k["id"]: k for k in common.read_json(common.OUT / f"runs_{half}_keys.json")}
rows = []
for rid in ids:
    k = K[rid]
    ts, crops = sheet.trial_crops(k["trial"])
    idx = np.flatnonzero((ts >= k["t0"] - 2e9) & (ts <= k["t1"] + 2e9))
    idx = idx[np.linspace(0, len(idx) - 1, min(40, len(idx))).round().astype(int)]
    tiles = [sheet.label(sheet.tile(crops[k["slot"]][i], 60), f"{rid}:{(ts[i] - k['t0']) / 1e9:.0f}") for i in idx]
    while len(tiles) % 20:
        tiles.append(np.zeros_like(tiles[0]))
    rows.append(sheet.grid(tiles, 20))
img = np.vstack([np.pad(r, ((0, 6), (0, 0), (0, 0))) for r in rows])
cv2.imwrite(str(common.SCRATCH / "sheets" / f"dense_{half}_{tag}.png"), img)
print(img.shape)
