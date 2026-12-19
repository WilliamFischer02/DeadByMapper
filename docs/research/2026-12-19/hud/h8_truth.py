# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""Blind truth sheets of the fresh set (scratch only; no reader output on any sheet).

    uv run python h8_truth.py moments <group>      truth moments (hud.md 2026-12-18 sources U S C F X N, seed 4)
    uv run python h8_truth.py runs <group>         hook runs from BOTH readers' glyph reads (legacy + new) in one go
    uv run python h8_truth.py dense <group> <ids>  dense strips (40 reads) of the given run ids

Only reads inside the safe windows (``safe`` per read) are sampled or rendered. Moments: the four portraits at t-1 s,
t, t+1 s, ENLARGED (96 px tiles; 2026-12-18 found the small tiles misleading). Runs: a run is a stretch of glyph reads
(downed / carried / hooked / dead / escaped) of either reader on one slot, merged across gaps < 3 s, >= 1 s; strip = the
safe read 2 s before, up to 14 evenly spaced inside, 2 s after (72 px). Keys: ``out/truth_<group>_keys.json``,
``out/runs_<group>_keys.json``.
"""

from __future__ import annotations

import random
import sys
from collections import Counter

import cv2
import numpy as np

import common
import sheet

QUOTA = {"U": 48, "S": 10, "C": 40, "F": 10, "X": 10, "N": 40}
GLYPHS = ("downed", "carried", "hooked", "dead")
RUN_GLYPHS = ("downed", "carried", "hooked", "dead", "escaped")
GAP_NS = 3_000_000_000
MIN_NS = 1_000_000_000


def trials_of(group: str) -> list[str]:
    want = common.group_sessions(group)
    return sorted(p.stem for p in (common.OUT / "replay_legacy").glob("*.json") if p.stem.rsplit("_t", 1)[0] in want)


def moments(group: str) -> None:
    rng = random.Random(4)
    allreads, strata, changes, forces, own_x, new_changes = [], {}, [], [], [], []
    for n in trials_of(group):
        r = common.read_json(common.OUT / "replay_legacy" / f"{n}.json")
        meta = common.read_json(common.OUT / "crops" / f"{n}.json")
        prev = None
        for rd in r["reads"]:
            t = rd["t"]
            if rd["safe"]:
                allreads.append((n, t))
                for s in range(4):
                    if rd["raw"][s] in GLYPHS:
                        strata.setdefault((rd["raw"][s], s == 0), []).append((n, t))
                if prev is not None and rd["state"] != prev:
                    changes.append((n, t))
                if rd["state"][0] in ("healthy", "injured") and rd["raw"][0] in GLYPHS:
                    own_x.append((n, t))
            prev = rd["state"]
        for t, st, c in meta["statuses"]:
            if abs(c - 0.85) < 1e-6 and common.in_windows(meta["windows"], t):
                forces.append((n, t))
        prev = None
        for rd in common.read_json(common.OUT / "replay_new" / f"{n}.json")["reads"]:
            if rd["safe"] and prev is not None and rd["state"] != prev:
                new_changes.append((n, rd["t"]))
            prev = rd["state"]
    picks = [(n, t, "U") for n, t in rng.sample(allreads, min(QUOTA["U"], len(allreads)))]
    for key in sorted(strata):
        pool = strata[key]
        picks += [
            (n, t, f"S:{key[0]}:{'own' if key[1] else 'mate'}") for n, t in rng.sample(pool, min(QUOTA["S"], len(pool)))
        ]
    picks += [(n, t, "C") for n, t in rng.sample(changes, min(QUOTA["C"], len(changes)))]
    picks += [(n, t, "F") for n, t in rng.sample(forces, min(QUOTA["F"], len(forces)))]
    picks += [(n, t, "X") for n, t in rng.sample(own_x, min(QUOTA["X"], len(own_x)))]
    picks += [(n, t, "N") for n, t in rng.sample(new_changes, min(QUOTA["N"], len(new_changes)))]
    kept = []
    for n, t, src in picks:
        if any(n == m and abs(t - u) < 2e9 for m, u, _s in kept):
            continue
        kept.append((n, t, src))
    rng.shuffle(kept)
    keys = [{"id": i, "trial": n, "t": t, "src": src} for i, (n, t, src) in enumerate(kept)]
    common.write_json(common.OUT / f"truth_{group}_keys.json", keys)
    blocks = []
    for k in keys:
        cols = [column_safe(k["trial"], k["t"] + d, 96) for d in (-1_000_000_000, 0, 1_000_000_000)]
        cols[1] = cv2.copyMakeBorder(cols[1], 0, 0, 3, 3, cv2.BORDER_CONSTANT, value=(0, 200, 255))
        blocks.append(sheet.label(np.hstack(cols), f"#{k['id']}"))
    out = common.SCRATCH / "sheets"
    out.mkdir(exist_ok=True)
    for j in range(0, len(blocks), 12):
        cv2.imwrite(str(out / f"truth_{group}_{j // 12:02d}.png"), sheet.grid(blocks[j : j + 12], 6, pad=12))
    print(
        group,
        len(keys),
        "moments,",
        (len(blocks) + 11) // 12,
        "sheets",
        dict(Counter(k["src"].split(":")[0] for k in keys)),
    )


def column_safe(name: str, t_ns: int, size: int) -> np.ndarray:
    """The four portraits of the SAFE read nearest to t (never a read outside the safe windows)."""
    ts, crops = sheet.trial_crops(name)
    safe = np.load(common.OUT / "crops" / f"{name}.npz")["safe"]
    idx = np.flatnonzero(safe)
    i = int(idx[np.argmin(np.abs(ts[idx] - t_ns))])
    return np.vstack([sheet.tile(crops[s][i], size) for s in range(4)])


def runs_of(reads: list[dict], slot: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for rd in reads:
        if rd["safe"] and rd["raw"][slot] in RUN_GLYPHS:
            t = rd["t"]
            if out and t - out[-1][1] < GAP_NS:
                out[-1][1] = t
            else:
                out.append([t, t])
    return [(a, b) for a, b in out if b - a >= MIN_NS]


def runs(group: str) -> None:
    keys = []
    for n in trials_of(group):
        per_slot: dict[int, list[tuple[int, int]]] = {}
        for v in ("legacy", "new"):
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
            keys += [{"trial": n, "slot": s, "t0": a, "t1": b} for a, b in merged]
    random.Random(14).shuffle(keys)
    for i, k in enumerate(keys):
        k["id"] = i
    rows = []
    for k in keys:
        ts, crops = sheet.trial_crops(k["trial"])
        safe = np.load(common.OUT / "crops" / f"{k['trial']}.npz")["safe"]
        sidx = np.flatnonzero(safe)
        inside = sidx[(ts[sidx] >= k["t0"]) & (ts[sidx] <= k["t1"])]
        pick = inside[np.linspace(0, len(inside) - 1, min(14, len(inside))).round().astype(int)]
        before = int(sidx[np.argmin(np.abs(ts[sidx] - (k["t0"] - 2_000_000_000)))])
        after = int(sidx[np.argmin(np.abs(ts[sidx] - (k["t1"] + 2_000_000_000)))])
        k["tile_ts"] = [int(ts[before])] + [int(ts[i]) for i in pick] + [int(ts[after])]  # one per code of its label
        tiles = [sheet.tile(crops[k["slot"]][before], 72)] + [sheet.tile(crops[k["slot"]][i], 72) for i in pick]
        tiles += [sheet.tile(crops[k["slot"]][after], 72)]
        sep = np.full((72, 4, 3), (0, 200, 255), np.uint8)
        rows.append(
            sheet.label(
                np.hstack([tiles[0], sep, *tiles[1:-1], sep, tiles[-1]]),
                f"#{k['id']}  {(k['t1'] - k['t0']) / 1e9:.0f}s",
            )
        )
    common.write_json(common.OUT / f"runs_{group}_keys.json", keys)
    out = common.SCRATCH / "sheets"
    out.mkdir(exist_ok=True)
    for j in range(0, len(rows), 16):
        cv2.imwrite(str(out / f"runs_{group}_{j // 16:02d}.png"), sheet.grid(rows[j : j + 16], 1, pad=6))
    long = [k["id"] for k in keys if k["t1"] - k["t0"] > 60e9]
    print(
        group,
        len(keys),
        "runs,",
        (len(rows) + 15) // 16,
        "sheets; own",
        sum(k["slot"] == 0 for k in keys),
        "; longer than 60 s:",
        long,
    )


def dense(group: str, ids: list[int], tag: str) -> None:
    K = {k["id"]: k for k in common.read_json(common.OUT / f"runs_{group}_keys.json")}
    rows = []
    for rid in ids:
        k = K[rid]
        ts, crops = sheet.trial_crops(k["trial"])
        safe = np.load(common.OUT / "crops" / f"{k['trial']}.npz")["safe"]
        idx = np.flatnonzero((ts >= k["t0"] - 2e9) & (ts <= k["t1"] + 2e9) & safe)
        n_tiles = max(40, int((k["t1"] - k["t0"]) / 2.5e9))  # m22: one tile per ~2.5 s, at least 40
        idx = idx[np.linspace(0, len(idx) - 1, min(n_tiles, len(idx))).round().astype(int)]
        tiles = [sheet.label(sheet.tile(crops[k["slot"]][i], 64), f"{rid}:{(ts[i] - k['t0']) / 1e9:.0f}") for i in idx]
        while len(tiles) % 20:
            tiles.append(np.zeros_like(tiles[0]))
        rows.append(sheet.grid(tiles, 20))
    img = np.vstack([np.pad(r, ((0, 6), (0, 0), (0, 0))) for r in rows])
    cv2.imwrite(str(common.SCRATCH / "sheets" / f"dense_{group}_{tag}.png"), img)
    print(img.shape)


def main() -> int:
    cmd, group = sys.argv[1], sys.argv[2]
    if cmd == "moments":
        moments(group)
    elif cmd == "runs":
        runs(group)
    elif cmd == "dense":
        dense(group, [int(x) for x in sys.argv[3].split(",")], sys.argv[4])
    return 0


if __name__ == "__main__":
    sys.exit(main())
