# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""C2 diagnosis on development data: the m21 tracker fed ONLY the safe-window reads (the 2026-12-18 replay) against the
same tracker fed every read (what the live pipeline and the learner do). Prints the teammate slots whose
survivor_sacrificed differs, with the slot's read classes around the safe reads' last skull. No pictures.

    uv run python h7b_safeonly.py [dev|new]
"""

from __future__ import annotations

import sys

import numpy as np

import common
import h2_replay


def cues(events):
    out = {}
    for e in events:
        if e["kind"] == "cue" and e["value"] == "survivor_sacrificed":
            out.setdefault(e["slot"], e["t"])
    return out


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 else "dev"
    want = common.group_sessions(group)
    orig_load = h2_replay.load_trial
    for p in sorted((common.OUT / "replay_new").glob("*.json")):
        name = p.stem
        if name.rsplit("_t", 1)[0] not in want:
            continue
        full = common.read_json(p)

        def load_safe(n):
            ts, crops, meta = orig_load(n)
            m = np.asarray(meta["_safe"], bool)
            meta["_safe"] = [True] * int(m.sum())
            return ts[m], [c[m] for c in crops], meta

        h2_replay.load_trial = load_safe
        try:
            res = h2_replay.replay(name, "new")  # writes replay_new/<name>.json: restored below
        finally:
            h2_replay.load_trial = orig_load
            common.write_json(p, full)
        a, b = cues(full["events"]), cues(res["events"])
        for s in (1, 2, 3):
            if (s in a) != (s in b):
                rd = full["reads"]
                t0 = rd[0]["t"]
                safe_t = [x["t"] for x in rd if x["safe"]]
                seq = "".join(
                    {
                        "dead": "x",
                        "empty": "-",
                        "unknown": "?",
                        "healthy": "h",
                        "injured": "i",
                        "carried": "c",
                        "hooked": "k",
                        "downed": "d",
                        "escaped": "e",
                    }.get(x["read"][s], "*")
                    + ("" if x["safe"] else "'")
                    for x in rd
                    if a.get(s, b.get(s, 0)) - 20e9 <= x["t"] <= a.get(s, b.get(s, 0)) + 10e9
                )
                print(
                    f"{name} slot {s}: all-reads cue {((a[s] - t0) / 1e9) if s in a else None}  safe-only cue {((b[s] - t0) / 1e9) if s in b else None}"
                    f"  last safe read {(max(safe_t) - t0) / 1e9:.1f}s  reads -20..+10 s (' = outside safe): {seq}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
