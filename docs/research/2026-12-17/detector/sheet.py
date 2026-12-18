# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Contact sheets for EYE checks.

crops <boxes.jsonl> <class> <thr> <n> <seed> : n crops of one class (box drawn in context), numbered, from many sessions.
frames <boxes.jsonl> <thr> <n> <seed> [ids.txt]  : whole pictures with every box (class + score), numbered."""

import json
import random
import sys

from common import CLASSES, D, load

import cv2
import numpy as np

COL = [
    (0, 255, 255),
    (0, 0, 255),
    (0, 165, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 0),
    (255, 128, 0),
    (128, 128, 255),
]


def read(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def crops(path, cls, thr, n, seed):
    ci = int(cls) if cls.isdigit() else CLASSES.index(cls)
    rows = read(path)
    cands = [(r, b) for r in rows for b in r["boxes"] if b[5] == ci and b[4] >= thr]
    rng = random.Random(seed)
    # spread over sessions: round-robin by session
    by = {}
    for r, b in cands:
        by.setdefault(r["id"].split("/")[0], []).append((r, b))
    for v in by.values():
        rng.shuffle(v)
    pick, keys = [], sorted(by)
    rng.shuffle(keys)
    while len(pick) < n and any(by.values()):
        for k in keys:
            if by[k] and len(pick) < n:
                pick.append(by[k].pop())
    tiles = []
    for k, (r, b) in enumerate(pick):
        img = load(r["id"])
        h, w = img.shape[:2]
        x0, y0, x1, y1 = [int(v) for v in b[:4]]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = max(x1 - x0, y1 - y0) * 1.6 + 40
        a0, a1 = int(max(0, cx - s / 2)), int(min(w, cx + s / 2))
        b0, b1 = int(max(0, cy - s / 2)), int(min(h, cy + s / 2))
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
        c = cv2.resize(img[b0:b1, a0:a1], (200, 200))
        cv2.putText(c, f"{k} {b[4]:.2f}", (3, 16), 0, 0.5, (0, 0, 0), 3)
        cv2.putText(c, f"{k} {b[4]:.2f}", (3, 16), 0, 0.5, (255, 255, 255), 1)
        tiles.append(c)
    return grid(tiles, 8), pick


def frames(path, thr, n, seed, ids=None):
    rows = read(path)
    if ids:
        want = [line.strip() for line in open(ids) if line.strip()]
        by = {r["id"]: r for r in rows}
        rows = [by[i] for i in want if i in by]
    else:
        rows = random.Random(seed).sample(rows, min(n, len(rows)))
    rows = rows[:n]
    tiles = []
    for k, r in enumerate(rows):
        img = load(r["id"])
        for b in r["boxes"]:
            if b[4] < thr:
                continue
            x0, y0, x1, y1 = [int(v) for v in b[:4]]
            cv2.rectangle(img, (x0, y0), (x1, y1), COL[b[5]], 2)
            cv2.putText(img, f"{CLASSES[b[5]][:4]} {b[4]:.2f}", (x0 + 2, y0 + 13), 0, 0.42, COL[b[5]], 1)
        cv2.putText(img, str(k), (300, 30), 0, 0.9, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (480, round(480 * img.shape[0] / img.shape[1]))))
    hmax = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((hmax - t.shape[0], t.shape[1], 3), np.uint8)]) for t in tiles]
    return grid(tiles, 3), rows


def grid(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


def main() -> int:
    mode = sys.argv[1]
    out_dir = D / "sheets"
    out_dir.mkdir(exist_ok=True)
    if mode == "crops":
        path, cls, thr, n, seed = sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        img, pick = crops(path, cls, thr, n, seed)
        tag = f"crops_{cls}_{seed}_{D.joinpath(path).stem}"
    else:
        path, thr, n, seed = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        img, pick = frames(path, thr, n, seed, sys.argv[6] if len(sys.argv) > 6 else None)
        tag = f"frames_{seed}_{D.joinpath(path).stem}"
    out = out_dir / f"{tag}.jpg"
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out_dir / f"{tag}.json").write_text(json.dumps(pick))
    print(out, len(pick))
    return 0


if __name__ == "__main__":
    sys.exit(main())
