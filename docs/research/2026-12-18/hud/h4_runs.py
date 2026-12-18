# ruff: noqa
# Research script of lane m21/hud (2026-12-18). NOT app code.
"""Event truth: RUNS of non-face reads per trial and slot, rendered as blind strips for EYE judgement (scratch only).

    uv run python h4_runs.py dev|held [variant ...]

A run: reads whose RAW colour class (of any listed replay variant; default v6) is a glyph (downed / carried / hooked /
dead), merged across gaps < 3 s, kept when it spans >= 1 s. Strip: 2 s before, up to 14 evenly spaced reads inside,
2 s after; no reader output on the sheet. Keys in scratch ``out/runs_<half>_keys.json``.
"""

from __future__ import annotations

import random
import sys

import cv2
import numpy as np

import common
import sheet

GLYPHS = ("downed", "carried", "hooked", "dead")
GAP_NS = 3_000_000_000
MIN_NS = 1_000_000_000


def runs_of(reads: list[dict], slot: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for rd in reads:
        if rd["raw"][slot] in GLYPHS:
            t = rd["t"]
            if out and t - out[-1][1] < GAP_NS:
                out[-1][1] = t
            else:
                out.append([t, t])
    return [(a, b) for a, b in out if b - a >= MIN_NS]


def main() -> int:
    half = sys.argv[1]
    variants = sys.argv[2:] or ["v6"]
    sp = common.read_json(common.OUT / "split.json")
    want = set(sp[half])
    trials = sorted(p.stem for p in (common.OUT / "replay_v6").glob("*.json") if p.stem.rsplit("_t", 1)[0] in want)
    keys = []
    for n in trials:
        per_slot: dict[int, list[tuple[int, int]]] = {}
        for v in variants:
            r = common.read_json(common.OUT / f"replay_{v}" / f"{n}.json")
            for s in range(4):
                per_slot.setdefault(s, []).extend(runs_of(r["reads"], s))
        for s, rr in per_slot.items():
            rr.sort()
            merged: list[list[int]] = []
            for a, b in rr:
                if merged and a - merged[-1][1] < GAP_NS:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            for a, b in merged:
                keys.append({"trial": n, "slot": s, "t0": a, "t1": b})
    random.Random({"dev": 11, "held": 12}[half]).shuffle(keys)
    for i, k in enumerate(keys):
        k["id"] = i
    common.write_json(common.OUT / f"runs_{half}_keys.json", keys)
    rows = []
    for k in keys:
        ts, crops = sheet.trial_crops(k["trial"])
        inside = np.flatnonzero((ts >= k["t0"]) & (ts <= k["t1"]))
        pick = inside[np.linspace(0, len(inside) - 1, min(14, len(inside))).round().astype(int)]
        before = int(np.argmin(np.abs(ts - (k["t0"] - 2_000_000_000))))
        after = int(np.argmin(np.abs(ts - (k["t1"] + 2_000_000_000))))
        tiles = [sheet.tile(crops[k["slot"]][before], 56)]
        tiles += [sheet.tile(crops[k["slot"]][i], 56) for i in pick]
        tiles += [sheet.tile(crops[k["slot"]][after], 56)]
        sep = np.full((56, 4, 3), (0, 200, 255), np.uint8)
        row = np.hstack([tiles[0], sep, *tiles[1:-1], sep, tiles[-1]])
        dur = (k["t1"] - k["t0"]) / 1e9
        rows.append(sheet.label(row, f"#{k['id']}  {dur:.0f}s"))
    out = common.SCRATCH / "sheets"
    out.mkdir(exist_ok=True)
    for j in range(0, len(rows), 22):
        cv2.imwrite(str(out / f"runs_{half}_{j // 22:02d}.png"), sheet.grid(rows[j : j + 22], 1, pad=6))
    print(half, len(keys), "runs,", (len(rows) + 21) // 22, "sheets", "own", sum(k["slot"] == 0 for k in keys))
    return 0


if __name__ == "__main__":
    sys.exit(main())
