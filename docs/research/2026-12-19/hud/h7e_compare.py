# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""Every event that differs between two replay variants (development data: m21 before / after the C2 rule).

    uv run python h7e_compare.py <variant a> <variant b> [dev|new]
"""
from __future__ import annotations

import sys
from collections import Counter

import common


def main() -> int:
    va, vb = sys.argv[1], sys.argv[2]
    group = sys.argv[3] if len(sys.argv) > 3 else "dev"
    want = common.group_sessions(group)
    tot = Counter()
    for p in sorted((common.OUT / f"replay_{vb}").glob("*.json")):
        if p.stem.rsplit("_t", 1)[0] not in want:
            continue
        a = common.read_json(common.OUT / f"replay_{va}" / p.name)
        b = common.read_json(p)
        t0 = b["reads"][0]["t"]
        ka = Counter((e["t"], e["kind"], e["value"], e["slot"]) for e in a["events"])
        kb = Counter((e["t"], e["kind"], e["value"], e["slot"]) for e in b["events"])
        for k in sorted((ka - kb).elements()):
            tot["only " + va] += 1
            print(f"{p.stem} only {va}: {(k[0] - t0) / 1e9:.1f}s {k[2]} slot {k[3]}")
        for k in sorted((kb - ka).elements()):
            tot["only " + vb] += 1
            print(f"{p.stem} only {vb}: {(k[0] - t0) / 1e9:.1f}s {k[2]} slot {k[3]}")
        tot["trials"] += 1
    print(dict(tot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
