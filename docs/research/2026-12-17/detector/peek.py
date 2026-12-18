# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Contact sheet of random pictures (with the GUESS ignore rects drawn) to look at."""

import random
import sys

from common import D, ignore_rects, index, load

import cv2
import numpy as np


def main() -> int:
    seed, n, want = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
    rows = [r for r in index() if (want in r["weak"]) or not want]
    rng = random.Random(seed)
    pick = rng.sample(rows, n)
    tiles = []
    for r in pick:
        img = load(r["id"])
        for x0, y0, x1, y1 in ignore_rects(r["w"], r["h"]):
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 255), 1)
        img = cv2.resize(img, (480, round(480 * r["h"] / r["w"])))
        canvas = np.zeros((300, 480, 3), np.uint8)
        canvas[: img.shape[0]] = img[:300]
        cv2.putText(canvas, f"{r['map'][-18:]} {r['t']:.0f} {','.join(r['weak'])}", (4, 296), 0, 0.45, (0, 255, 255), 1)
        tiles.append(canvas)
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    out = D / "sheets" / f"peek_{seed}_{want or 'any'}.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
