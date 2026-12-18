# ruff: noqa
# Research script of lane m21/hud (2026-12-18). NOT app code.
"""Extra event-truth runs: runs of another variant's glyph reads that no labelled run covers yet (scratch only).

    uv run python h4b_extra_runs.py dev|held <variant>

The first run set came from v6 reads only; a new reader's event where v6 saw no glyph would be scored against no
truth (counted FALSE by construction). Runs of ``variant`` (glyph = downed / carried / hooked / dead / escaped) that are not covered by an existing run window (+- 2 s); the uncovered PIECES are APPENDED to ``out/runs_<half>_keys.json`` with new ids and rendered blind to
``sheets/runs_<half>_x<variant>_NN.png``. Afterwards every event of every scored variant must lie inside some run window
(checked here, printed).
"""

from __future__ import annotations

import random
import sys

import cv2
import numpy as np

import common
import sheet
from h4_runs import GAP_NS, MIN_NS

GLYPHS = ("downed", "carried", "hooked", "dead", "escaped")


def runs_of(reads, slot):
    out = []
    for rd in reads:
        if rd["raw"][slot] in GLYPHS:
            t = rd["t"]
            if out and t - out[-1][1] < GAP_NS:
                out[-1][1] = t
            else:
                out.append([t, t])
    return [(a, b) for a, b in out if b - a >= MIN_NS]


PAD_NS = 2_000_000_000  # a labelled window reaches 2 s past its run (the strip's before / after tiles)


def uncovered(a: int, b: int, cov: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pieces of [a, b] outside every covered interval, kept when they span >= 1 s."""
    out, x = [], a
    for c0, c1 in cov:
        if c1 < x or c0 > b:
            continue
        if c0 > x:
            out.append((x, c0))
        x = max(x, c1)
    if x < b:
        out.append((x, b))
    return [(p, q) for p, q in out if q - p >= MIN_NS]


def main() -> int:
    half, variant = sys.argv[1], sys.argv[2]
    keys = common.read_json(common.OUT / f"runs_{half}_keys.json")
    have = {}
    for k in keys:
        have.setdefault((k["trial"], k["slot"]), []).append((k["t0"], k["t1"]))
    trials = sorted(
        {k["trial"] for k in keys}
        | {
            p.stem
            for p in (common.OUT / f"replay_{variant}").glob("*.json")
            if p.stem.rsplit("_t", 1)[0] in set(common.read_json(common.OUT / "split.json")[half])
        }
    )
    new = []
    for n in trials:
        r = common.read_json(common.OUT / f"replay_{variant}" / f"{n}.json")
        for s in range(4):
            cov = sorted((x - PAD_NS, y + PAD_NS) for x, y in have.get((n, s), []))
            for a, b in runs_of(r["reads"], s):
                for x, y in uncovered(a, b, cov):
                    new.append({"trial": n, "slot": s, "t0": x, "t1": y})
    random.Random(hash(variant) % 1000 + {"dev": 21, "held": 22}[half]).shuffle(new)
    base = max(k["id"] for k in keys) + 1
    for i, k in enumerate(new):
        k["id"] = base + i
        k["from"] = variant
    keys += new
    common.write_json(common.OUT / f"runs_{half}_keys.json", keys)
    rows = []
    for k in new:
        ts, crops = sheet.trial_crops(k["trial"])
        inside = np.flatnonzero((ts >= k["t0"]) & (ts <= k["t1"]))
        pick = inside[np.linspace(0, len(inside) - 1, min(14, len(inside))).round().astype(int)]
        before = int(np.argmin(np.abs(ts - (k["t0"] - 2_000_000_000))))
        after = int(np.argmin(np.abs(ts - (k["t1"] + 2_000_000_000))))
        tiles = [sheet.tile(crops[k["slot"]][before], 56)] + [sheet.tile(crops[k["slot"]][i], 56) for i in pick]
        tiles += [sheet.tile(crops[k["slot"]][after], 56)]
        sep = np.full((56, 4, 3), (0, 200, 255), np.uint8)
        rows.append(
            sheet.label(
                np.hstack([tiles[0], sep, *tiles[1:-1], sep, tiles[-1]]),
                f"#{k['id']}  {(k['t1'] - k['t0']) / 1e9:.0f}s",
            )
        )
    for j in range(0, len(rows), 22):
        cv2.imwrite(
            str(common.SCRATCH / "sheets" / f"runs_{half}_x{variant}_{j // 22:02d}.png"),
            sheet.grid(rows[j : j + 22], 1, pad=6),
        )
    print(half, variant, "extra runs", len(new), "ids", base, "-", base + len(new) - 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
