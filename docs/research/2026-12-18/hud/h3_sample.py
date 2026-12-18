# ruff: noqa
# Research script of lane m21/hud (2026-12-18). NOT app code.
"""Draw the EYE truth-set moments of one half and render blind strips (scratch only).

    uv run python h3_sample.py dev|held

Sources (hud.md "Truth set"): U uniform reads; S reads stratified by today's RAW colour class (downed / carried /
hooked / dead x own / teammate); C today's debounced state changes and the timeline's progress-label own statuses; X own
slot debounced healthy / injured while its raw class is a glyph (lead b). Moments within 2 s of another in the same
trial are dropped; the rest is shuffled and numbered. Sheets: per moment the four portraits at t-1 s, t, t+1 s, no
reader output. Keys (moment id -> trial, time, source) in scratch ``out/truth_<half>_keys.json``.
"""

from __future__ import annotations

import random
import sys

import cv2
import numpy as np

import common
import sheet

QUOTA = {"U": 48, "S": 10, "C": 40, "F": 10, "X": 10, "N": 40}
SEED = {"dev": 1, "held": 2}
GLYPHS = ("downed", "carried", "hooked", "dead")


def main() -> int:
    half = sys.argv[1]
    rng = random.Random(SEED[half])
    sp = common.read_json(common.OUT / "split.json")
    want = set(sp[half])
    trials = sorted(p.stem for p in (common.OUT / "replay_v6").glob("*.json") if p.stem.rsplit("_t", 1)[0] in want)
    allreads, strata, changes, forces, own_x = [], {}, [], [], []
    for n in trials:
        r = common.read_json(common.OUT / "replay_v6" / f"{n}.json")
        meta = common.read_json(common.OUT / "crops" / f"{n}.json")
        prev = None
        for rd in r["reads"]:
            t = rd["t"]
            allreads.append((n, t))
            for s in range(4):
                raw = rd["raw"][s]
                if raw in GLYPHS:
                    strata.setdefault((raw, s == 0), []).append((n, t))
            if prev is not None and rd["state"] != prev:
                changes.append((n, t))
            prev = rd["state"]
            if rd["state"][0] in ("healthy", "injured") and rd["raw"][0] in GLYPHS:
                own_x.append((n, t))
        for t, st, c in meta["statuses"]:
            if abs(c - 0.85) < 1e-6 and common.in_windows(meta["windows"], t):
                forces.append((n, t))
    new_changes = []  # N: the NEW reader's debounced state changes (added for the held half, before its labels)
    if (common.OUT / "replay_new").exists() and half == "held":
        for n in trials:
            p = common.OUT / "replay_new" / f"{n}.json"
            if not p.exists():
                continue
            prev = None
            for rd in common.read_json(p)["reads"]:
                if prev is not None and rd["state"] != prev:
                    new_changes.append((n, rd["t"]))
                prev = rd["state"]
    picks: list[tuple[str, int, str]] = []
    picks += [(n, t, "U") for n, t in rng.sample(allreads, min(QUOTA["U"], len(allreads)))]
    for key in sorted(strata):
        pool = strata[key]
        picks += [
            (n, t, f"S:{key[0]}:{'own' if key[1] else 'mate'}") for n, t in rng.sample(pool, min(QUOTA["S"], len(pool)))
        ]
    picks += [(n, t, "C") for n, t in rng.sample(changes, min(QUOTA["C"], len(changes)))]
    picks += [(n, t, "F") for n, t in rng.sample(forces, min(QUOTA["F"], len(forces)))]
    picks += [(n, t, "X") for n, t in rng.sample(own_x, min(QUOTA["X"], len(own_x)))]
    picks += [(n, t, "N") for n, t in rng.sample(new_changes, min(QUOTA["N"], len(new_changes)))]
    kept: list[tuple[str, int, str]] = []
    for n, t, src in picks:
        if any(n == m and abs(t - u) < 2e9 for m, u, _s in kept):
            continue
        kept.append((n, t, src))
    rng.shuffle(kept)
    keys = [{"id": i, "trial": n, "t": t, "src": src} for i, (n, t, src) in enumerate(kept)]
    common.write_json(common.OUT / f"truth_{half}_keys.json", keys)
    # sheets: 24 moments per sheet, each the 4 slots x (t-1, t, t+1) at 64 px
    blocks = []
    for k in keys:
        cols = [sheet.column(k["trial"], k["t"] + d, 64) for d in (-1_000_000_000, 0, 1_000_000_000)]
        cols[1] = cv2.copyMakeBorder(cols[1], 0, 0, 2, 2, cv2.BORDER_CONSTANT, value=(0, 200, 255))
        blocks.append(sheet.label(np.hstack(cols), f"#{k['id']}"))
    out = common.SCRATCH / "sheets"
    out.mkdir(exist_ok=True)
    for j in range(0, len(blocks), 24):
        cv2.imwrite(str(out / f"truth_{half}_{j // 24:02d}.png"), sheet.grid(blocks[j : j + 24], 8, pad=10))
    print(half, len(keys), "moments,", (len(blocks) + 23) // 24, "sheets")
    from collections import Counter

    print(Counter(k["src"].split(":")[0] for k in keys))
    return 0


if __name__ == "__main__":
    sys.exit(main())
