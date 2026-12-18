# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Second opinion from the timeline: inside a REPAIR the generator is close and in the middle of the picture.

usage: weak_check.py <boxes.jsonl> <thr> [--furniture-col]
Prints, per score threshold, the share of REPAIR pictures with a generator box touching the middle (x 0.3-0.7 of the
picture, box at least 12 % of the width), and the share of pictures OUTSIDE any interaction with such a box (not an error
- a generator can be in view - but the background rate the REPAIR share must beat)."""

import json
import sys

from common import index


def main() -> int:
    path = sys.argv[1]
    thrs = [float(x) for x in sys.argv[2].split(",")]
    meta = {r["id"]: r for r in index()}
    rows = [json.loads(line) for line in open(path) if line.strip()]
    for thr in thrs:
        hit = {"rep": [0, 0], "none": [0, 0]}
        for r in rows:
            m = meta[r["id"]]
            kind = "rep" if "generator" in m["weak"] else ("none" if not m["weak"] else None)
            if kind is None:
                continue
            w = r["w"]
            ok = any(
                b[5] == 0
                and b[4] >= thr
                and not (len(b) > 6 and b[6])
                and b[0] < 0.7 * w
                and b[2] > 0.3 * w
                and (b[2] - b[0]) >= 0.12 * w
                for b in r["boxes"]
            )
            hit[kind][0] += ok
            hit[kind][1] += 1
        rep, none = hit["rep"], hit["none"]
        print(
            f"thr {thr:.2f}: REPAIR {rep[0]}/{rep[1]} = {rep[0] / max(1, rep[1]):.1%}   "
            f"no interaction {none[0]}/{none[1]} = {none[0] / max(1, none[1]):.1%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
