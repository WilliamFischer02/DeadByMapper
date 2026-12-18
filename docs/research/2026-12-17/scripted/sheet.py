"""Contact sheet of a recorded trial's frames at given trial-relative times (research; output stays in scratch).

uv run python sheet.py <session> <trial> <out.jpg> <t0> <t1> <step> [width]
"""

from __future__ import annotations

import sys

import common
import cv2
import numpy as np

from deadbymapper.learning.session import SessionData


def main() -> int:
    s, tr, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    t0, t1, step = (float(v) for v in sys.argv[4:7])
    w = int(sys.argv[7]) if len(sys.argv) > 7 else 320
    if common.game_running():
        print("game running")
        return 2
    common.below_normal()
    cv2.setNumThreads(2)
    a = int(common.trials(s)[tr]["start_ns"])
    sd = SessionData(common.RECS / s)
    tiles = []
    t = t0
    while t <= t1 + 1e-9:
        r = sd.frame_at(a + int(t * 1e9))
        if r is not None:
            img = r[1]
            h = int(img.shape[0] * w / img.shape[1])
            im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{t:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(im)
        t += step
    sd.close()
    cols = 6
    h = max(i.shape[0] for i in tiles)
    tiles = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 0, cv2.BORDER_CONSTANT) for i in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return 0


if __name__ == "__main__":
    sys.exit(main())
