# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""C2 on development data: teammate slots where v6 (legacy) and m21 (new) disagree about survivor_sacrificed, and slots
with >= 2 skull reads of either reader but no m21 cue. Read classes around the moment, no pictures.

    uv run python h7c_deathdiff.py [dev|new]
"""

from __future__ import annotations

import sys

import common

VAR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--var=")), "m21pre")  # the m21 replay WITHOUT C2

CODE = {
    "dead": "x",
    "empty": "-",
    "unknown": "?",
    "healthy": "h",
    "injured": "i",
    "carried": "c",
    "hooked": "k",
    "downed": "d",
    "escaped": "e",
}


def cues(events):
    out = {}
    for e in events:
        if e["kind"] == "cue" and e["value"] == "survivor_sacrificed":
            out.setdefault(e["slot"], e["t"])
    return out


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "dev"
    want = common.group_sessions(group)
    for p in sorted((common.OUT / f"replay_{VAR}").glob("*.json")):
        name = p.stem
        if name.rsplit("_t", 1)[0] not in want:
            continue
        new = common.read_json(p)
        old = common.read_json(common.OUT / "replay_legacy" / p.name)
        a, b = cues(old["events"]), cues(new["events"])
        t0 = new["reads"][0]["t"]
        end = new["reads"][-1]["t"]
        for s in (1, 2, 3):
            nx_new = sum(rd["read"][s] == "dead" for rd in new["reads"])
            nx_old = sum(rd["read"][s] == "dead" for rd in old["reads"])
            if (s in a) == (s in b) and not (s not in b and max(nx_new, nx_old) >= 2):
                continue
            tc = a.get(s) or b.get(s)
            if tc is None:
                xs = [rd["t"] for rd in new["reads"] if rd["read"][s] == "dead"] or [
                    rd["t"] for rd in old["reads"] if rd["read"][s] == "dead"
                ]
                tc = xs[0]
            seq_n = "".join(
                CODE.get(rd["read"][s], "*") + ("" if rd["safe"] else "'")
                for rd in new["reads"]
                if tc - 15e9 <= rd["t"] <= tc + 10e9
            )
            seq_o = "".join(
                CODE.get(rd["read"][s], "*") + ("" if rd["safe"] else "'")
                for rd in old["reads"]
                if tc - 15e9 <= rd["t"] <= tc + 10e9
            )
            f = lambda d, s: None if s not in d else round((d[s] - t0) / 1e9, 1)
            print(
                f"{name} slot {s}: v6 cue {f(a, s)}  m21 cue {f(b, s)}  skull reads v6 {nx_old} m21 {nx_new}  end {(end - t0) / 1e9:.0f}s"
            )
            print(f"     v6 : {seq_o}")
            print(f"     m21: {seq_n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
