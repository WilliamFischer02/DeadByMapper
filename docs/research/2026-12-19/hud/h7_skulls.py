# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""C2 on development data: every teammate SKULL streak of a replay variant, what follows it, and blind strips.

    uv run python h7_skulls.py <variant> [dev|new|...] [--sheets]

A streak is counted the way PortraitTracker counts agreement: consecutive "dead" reads of a slot (the read's final
class), "empty" reads do not break it, anything else does. Per streak: its length, what ended it (the next non-empty
read class, or "END" = the trial's reads ran out), how many empty reads came between the last skull and that, whether
the variant emitted SURVIVOR_SACRIFICED for the slot (and when), and whether the read times are inside the safe windows
(only those may be rendered). ``--sheets`` renders, for every streak that did NOT already produce the slot's cue,
a blind strip of that slot (2 s before the streak to 6 s after its end, at most 18 tiles, safe reads only; no reader
output) to scratch ``sheets/skulls_<group>_NN.png``; keys in ``out/skulls_<group>_keys.json``.
"""

from __future__ import annotations

import sys
from collections import Counter

import cv2
import numpy as np

import common
import sheet


def streaks(reads: list[dict], slot: int) -> list[dict]:
    out, cur = [], None
    for i, rd in enumerate(reads):
        c = rd["read"][slot]
        if c is None:
            continue
        if c == "empty":
            if cur is not None:
                cur["empties"] += 1
            continue
        if c == "dead":
            if cur is None:
                cur = {"i0": i, "i1": i, "n": 0, "empties": 0}
            cur["n"] += 1
            cur["i1"] = i
            cur["empties"] = 0
            continue
        if cur is not None:
            cur["next"] = c
            out.append(cur)
            cur = None
    if cur is not None:
        cur["next"] = "END"
        out.append(cur)
    return out


def main() -> int:
    variant = sys.argv[1]
    group = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "dev"
    want = common.group_sessions(group)
    rows = []
    for p in sorted((common.OUT / f"replay_{variant}").glob("*.json")):
        name = p.stem
        if name.rsplit("_t", 1)[0] not in want:
            continue
        r = common.read_json(p)
        d = np.load(common.OUT / "crops" / f"{name}.npz")
        safe = d["safe"] if "safe" in d else np.ones(len(r["reads"]), bool)
        ts = [rd["t"] for rd in r["reads"]]
        for s in (1, 2, 3):
            cues = [
                e["t"]
                for e in r["events"]
                if e["kind"] == "cue" and e["value"] == "survivor_sacrificed" and e["slot"] == s
            ]
            for k in streaks(r["reads"], s):
                rows.append(
                    {
                        "trial": name,
                        "slot": s,
                        "t0": ts[k["i0"]],
                        "t1": ts[k["i1"]],
                        "n": k["n"],
                        "next": k["next"],
                        "empties": k["empties"],
                        "cue_t": cues[0] if cues else None,
                        "cued_here": bool(cues) and ts[k["i0"]] <= cues[0] <= ts[k["i1"]],
                        "after_cue": bool(cues) and ts[k["i0"]] > cues[0],
                        "safe": bool(safe[k["i0"] : k["i1"] + 1].all()),
                        "trial_end": ts[-1],
                    }
                )
    print(f"[{variant}] {group}: teammate skull streaks {len(rows)}")
    tab = Counter()
    for x in rows:
        if x["after_cue"]:
            key = "after the slot's cue"
        elif x["cued_here"]:
            key = "produced the cue"
        else:
            key = f"no cue: next={x['next'] if x['next'] in ('END', 'empty') else 'other:' + x['next']}"
        tab[(key, min(x["n"], 6))] += 1
    for (key, n), c in sorted(tab.items()):
        print(f"  {key:34s} n={n}{'+' if n == 6 else ' '} : {c}")
    pend = [x for x in rows if not x["after_cue"] and not x["cued_here"]]
    print("\nstreaks without the slot's cue (no cue yet for the slot):")
    for x in pend:
        print(
            f"  {x['trial']} slot {x['slot']} t={(x['t0'] - x['trial_end']) / 1e9:+7.1f}s before end  n={x['n']} next={x['next']} "
            f"empties={x['empties']} slot_cue={'later' if x['cue_t'] else 'never'} safe={x['safe']}"
        )
    if "--sheets" in sys.argv:
        keys, blocks = [], []
        for i, x in enumerate(sorted(pend, key=lambda x: hash((x["trial"], x["t0"])) % 9973)):
            ts, crops = sheet.trial_crops(x["trial"])
            d = np.load(common.OUT / "crops" / f"{x['trial']}.npz")
            safe = d["safe"]
            idx = np.flatnonzero((ts >= x["t0"] - 2e9) & (ts <= x["t1"] + 6e9) & safe)
            if len(idx) == 0:
                continue
            idx = idx[np.linspace(0, len(idx) - 1, min(18, len(idx))).round().astype(int)]
            tiles = [sheet.tile(crops[x["slot"]][j], 56) for j in idx]
            keys.append({"id": len(keys), **x})
            blocks.append(sheet.label(np.hstack(tiles), f"#{keys[-1]['id']}"))
        common.write_json(common.OUT / f"skulls_{group}_keys.json", keys)
        out = common.SCRATCH / "sheets"
        out.mkdir(exist_ok=True)
        for j in range(0, len(blocks), 16):
            cv2.imwrite(str(out / f"skulls_{group}_{j // 16:02d}.png"), sheet.grid(blocks[j : j + 16], 1, pad=6))
        print("sheets:", (len(blocks) + 15) // 16, "strips", len(blocks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
