# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""C2 rule candidates simulated on the m21 replay's per-read classes (development data only).

    uv run python h7d_rules.py [dev] [--k 2,3,4] [--mw 5/7,5/9,4/7]

For each teammate slot: the m21 cue (DEAD_AGREE consecutive skulls); E(k): a skull streak of >= k reads followed by
an empty read (the HUD / the slot went away); F(k): the trial's reads END on a streak of >= k skulls (the flush at the
end of the trial); W(m/w): >= m skulls among the slot's last w non-empty reads with no escape-door read among them.
Prints every slot where a candidate gives a cue the m21 rule does not (or earlier by > 2 s), with the reads.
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


def first_cue(reads, s, rule, k=0, m=0, w=0):
    n, last = 0, []
    for i, rd in enumerate(reads):
        c = rd["read"][s]
        if rule == "E" and c == "empty":
            if n >= k:
                return rd["t"]
            continue
        if c == "empty":
            continue
        last.append(c)
        if w:
            del last[:-w]
        n = n + 1 if c == "dead" else 0
        if (
            rule == "W"
            and len(last) == w
            and sum(x == "dead" for x in last) >= m
            and "escaped" not in last
            and c == "dead"
        ):
            return rd["t"]
    if rule == "F" and n >= k:
        return reads[-1]["t"]
    return None


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "dev"
    ks = [int(x) for x in (sys.argv[sys.argv.index("--k") + 1] if "--k" in sys.argv else "1,2,3,4").split(",")]
    mws = [
        tuple(int(y) for y in x.split("/"))
        for x in (sys.argv[sys.argv.index("--mw") + 1] if "--mw" in sys.argv else "5/7,5/9,4/7,4/6").split(",")
    ]
    want = common.group_sessions(group)
    cands = [("E", k, 0, 0) for k in ks] + [("F", k, 0, 0) for k in ks] + [("W", 0, m, w) for m, w in mws]
    added = {c: [] for c in cands}
    n_slots = n_dead = 0
    for p in sorted((common.OUT / f"replay_{VAR}").glob("*.json")):
        if p.stem.rsplit("_t", 1)[0] not in want:
            continue
        r = common.read_json(p)
        t0 = r["reads"][0]["t"]
        base = {}
        for e in r["events"]:
            if e["kind"] == "cue" and e["value"] == "survivor_sacrificed":
                base.setdefault(e["slot"], e["t"])
        for s in (1, 2, 3):
            n_slots += 1
            n_dead += s in base
            for c in cands:
                t = first_cue(r["reads"], s, c[0], k=c[1], m=c[2], w=c[3])
                if t is None:
                    continue
                if s not in base or t < base[s] - 2e9:
                    seq = "".join(
                        CODE.get(rd["read"][s], "*") + ("" if rd["safe"] else "'")
                        for rd in r["reads"]
                        if t - 12e9 <= rd["t"] <= t + 6e9
                    )
                    added[c].append(
                        f"{p.stem} slot {s} at {(t - t0) / 1e9:.1f}s (m21 cue {'none' if s not in base else f'{(base[s] - t0) / 1e9:.1f}s'}): {seq}"
                    )
    print(f"{group}: {n_slots} teammate slots, {n_dead} with an m21 death cue")
    for c in cands:
        name = f"{c[0]}({c[1]})" if c[0] != "W" else f"W({c[2]}/{c[3]})"
        print(f"\n{name}: adds {len(added[c])}")
        for line in added[c]:
            print("   ", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
