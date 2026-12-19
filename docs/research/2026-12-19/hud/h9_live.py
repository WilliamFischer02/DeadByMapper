# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""C4, first look: the portrait events the LIVE app published (the session's events.jsonl, v6 reader) against the v6
replay of the stored video (h2_replay ``legacy``) and against the digested timeline (the installed worker's v6).

    uv run python h9_live.py [new|<session>] [--tol 1.5]

Portrait events: ``TrialCueObserved`` with source "hud" and cue survivor_hooked / survivor_sacrificed (slot from the
detail), ``PlayerStatusObserved`` with confidence 0.7 (the portrait's own-status events; the progress label publishes
0.85, the result screen 0.95). Inside the trial span (+30 s for the end). Matched by (kind, value, slot) within +-tol s.
Prints counts per trial and every unmatched event (time relative to the trial start); no pictures.
"""

from __future__ import annotations

import json
import sys

import common

TOL = float(sys.argv[sys.argv.index("--tol") + 1]) * 1e9 if "--tol" in sys.argv else 1.5e9


def live_events(session: str, a: int, b: int) -> list[dict]:
    out = []
    with open(common.RECS / session / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if '"TrialCueObserved"' not in line and '"PlayerStatusObserved"' not in line:
                continue
            e = json.loads(line)
            t = int(e["ts_ns"])
            if not (a <= t <= b + 30e9):
                continue
            if (
                e["type"] == "TrialCueObserved"
                and e.get("source") == "hud"
                and e.get("cue") in ("survivor_hooked", "survivor_sacrificed")
            ):
                out.append(
                    {"t": t, "kind": "cue", "value": e["cue"], "slot": int(str(e.get("detail", "")).split()[-1])}
                )
            elif e["type"] == "PlayerStatusObserved" and abs(float(e.get("confidence", 0)) - 0.7) < 1e-6:
                out.append({"t": t, "kind": "status", "value": e["status"], "slot": 0})
    return out


def match(xs: list[dict], ys: list[dict]) -> tuple[list, list, list]:
    used, pairs, only_x = set(), [], []
    for x in xs:
        best = None
        for j, y in enumerate(ys):
            if j in used or (x["kind"], x["value"], x["slot"]) != (y["kind"], y["value"], y["slot"]):
                continue
            d = abs(x["t"] - y["t"])
            if d <= TOL and (best is None or d < best[1]):
                best = (j, d)
        if best is None:
            only_x.append(x)
        else:
            used.add(best[0])
            pairs.append((x, ys[best[0]]))
    only_y = [y for j, y in enumerate(ys) if j not in used]
    return pairs, only_x, only_y


def fmt(e: dict, a: int) -> str:
    return f"{(e['t'] - a) / 1e9:7.1f}s {e['kind']}:{e['value']} slot {e['slot']}"


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "new"
    want = common.group_sessions(group)
    tot = {"live": 0, "replay": 0, "timeline": 0, "lr": 0, "lt": 0}
    for p in sorted((common.OUT / "replay_legacy").glob("*.json")):
        name = p.stem
        s = name.rsplit("_t", 1)[0]
        if s not in want:
            continue
        meta = common.read_json(common.OUT / "crops" / f"{name}.json")
        a, b = meta["start_ns"], meta["end_ns"]
        live = live_events(s, a, b)
        rep = common.read_json(p)["events"]
        tl = []
        for t, st, c in meta["statuses"]:
            if abs(c - 0.7) < 1e-6 and a <= t <= b + 30e9:
                tl.append({"t": t, "kind": "status", "value": st, "slot": 0})
        for t, cue, d in meta["cues"]:
            if cue in ("survivor_hooked", "survivor_sacrificed") and d.startswith("slot"):
                tl.append({"t": t, "kind": "cue", "value": cue, "slot": int(d.split()[-1])})
        pr, lo, ro = match(live, rep)
        pt, lo2, to = match(live, tl)
        tot["live"] += len(live)
        tot["replay"] += len(rep)
        tot["timeline"] += len(tl)
        tot["lr"] += len(pr)
        tot["lt"] += len(pt)
        print(
            f"\n{name}: live {len(live)}  replay(v6) {len(rep)} matched {len(pr)}  timeline {len(tl)} matched {len(pt)}"
        )
        for e in lo:
            print("   live only (not in replay):  ", fmt(e, a))
        for e in ro:
            print("   replay only (not live):     ", fmt(e, a))
        for e in lo2:
            print("   live only (not in timeline):", fmt(e, a))
        for e in to:
            print("   timeline only (not live):   ", fmt(e, a))
    print("\nTOTAL", tot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
