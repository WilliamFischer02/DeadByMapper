"""B2: when does the reader fire, relative to "gates powered"? (MEASURED)

uv run python b2_summary.py <scan dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import common

BINS = ((-62, -2), (-2, 0), (0, 2), (2, 6), (6, 10), (10, 14), (14, 22))


def main() -> int:
    rows = []
    for p in sorted(Path(sys.argv[1]).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        P = d["power_s"]
        row = [f"{d['session']}#{d['trial']}", (d["map_id"] or "")[:22]]
        if P is None:
            n = sum(1 for f in d["frames"] for c in f["c"] if c["ok"])
            fr = sum(1 for f in d["frames"] if any(c["ok"] for c in f["c"]))
            rows.append(
                [*row, f"no power: {fr} frames / {n} icons in {len(d['frames'])} frames"] + [""] * (len(BINS) - 1)
            )
            continue
        for lo, hi in BINS:
            fs = [f for f in d["frames"] if lo <= f["t"] - P < hi]
            k = sum(1 for f in fs if any(c["ok"] for c in f["c"]))
            row.append(f"{k}/{len(fs)}")
        rows.append(row)
    print(common.md_table(["trial", "map", *[f"{lo}..{hi} s" for lo, hi in BINS]], rows))
    print("\ncells: frames with >= 1 accepted icon / frames in the bin (time relative to the HUD's 'gates powered')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
