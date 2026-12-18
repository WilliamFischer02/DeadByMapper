# ruff: noqa
# Research script of lane m21/compass (2026-12-18). NOT app code.
"""Step 0: hook spans of a teammate, read from the HUD's portrait column of the stored video, and the split.

    uv run python c0_spans.py split              # the split by session (seed in common.SPLIT_SEED), printed + saved
    uv run python c0_spans.py scan [dev|held|all] # slot states at 2 Hz from each teammate hook cue, in safe windows only

A SPAN of slot k: from the timeline's ``survivor_hooked`` cue of slot k (the trial_timeline v4+ rule: a hook needs a down /
carry of that slot before it, at most three per slot) until the slot reads anything but "hooked" twice in a row. Each
2 Hz read inside the span also records whether it is USABLE: own status healthy / injured (timeline AND the own slot's
raw read), no OTHER teammate slot reads hooked / carried / downed, inside the safe video windows. Kept per read: time,
the four slot states, usable flag. Nothing of the picture.
"""

from __future__ import annotations

import sys

import common
import numpy as np

from deadbymapper.learning.session import SessionData
from deadbymapper.perception.hud_reader import PortraitTracker

MAX_SPAN_S = 135.0  # two hook stages are 2 x 60 s; a little slack
READ_S = 0.5


def split() -> dict:
    T = [t for t in common.trial_list() if t["video"] and t["windows"] and not t["starved"] and t["hooks"]]
    sess = sorted({t["session"] for t in T})
    keyed = set(common.KEYED_DEV + common.KEYED_HELD)
    rest = [s for s in sess if s not in keyed]
    perm = np.random.default_rng(common.SPLIT_SEED).permutation(len(rest))
    half = (len(rest) + 1) // 2
    dev = sorted([rest[i] for i in perm[:half]] + [s for s in common.KEYED_DEV if s in sess])
    held = sorted([rest[i] for i in perm[half:]] + [s for s in common.KEYED_HELD if s in sess])
    res = {"seed": common.SPLIT_SEED, "dev": dev, "held": held}
    common.write_json(common.OUT / "split.json", res)
    return res


def scan(group: str) -> None:
    common.below_normal()
    sp = common.read_json(common.OUT / "split.json")
    want = set(sp["dev"] if group == "dev" else sp["held"] if group == "held" else sp["dev"] + sp["held"])
    for t in common.trial_list():
        if t["session"] not in want or not t["hooks"] or t["starved"] or not t["windows"]:
            continue
        dst = common.OUT / "spans" / f"{t['session']}_t{t['trial']:02d}.json"
        if dst.exists():
            continue
        common.gate()
        hud = common.hud_scale_of(t["session"])
        sd = SessionData(common.RECS / t["session"])
        tracker = PortraitTracker(hud_scale=hud, learn_refs=True)
        a = t["start_ns"]
        try:
            # portraits learned at the real trial start (the tracker's own rule: first 45 s), at 2 Hz
            for ts, img in sd.iter_frames(a, a + int(45e9), every_s=READ_S):
                if common.in_windows(t["windows"], ts):
                    tracker.update(common.box16x9(img), ts)
            spans = []
            for h in t["hooks"]:
                if h["slot"] is None:
                    continue
                reads, off, end_reason = [], 0, "max"
                for ts, img in sd.iter_frames(h["t_ns"], h["t_ns"] + int(MAX_SPAN_S * 1e9), every_s=READ_S):
                    if not common.in_windows(t["windows"], ts):
                        reads.append({"t": round((ts - a) / 1e9, 2), "ok": False, "why": "window"})
                        continue
                    box = common.box16x9(img)
                    st = [tracker.read_slot(box, k, ts).state for k in range(4)]
                    own = common.own_status_at(t["statuses"], ts)
                    others = [st[k] for k in (1, 2, 3) if k != h["slot"]]
                    ok = (
                        own in common.OWN
                        and st[0] in common.OWN
                        and st[h["slot"]] == "hooked"
                        and not any(o in ("hooked", "carried", "downed") for o in others)
                    )
                    why = (
                        ""
                        if ok
                        else (
                            "own"
                            if (own not in common.OWN or st[0] not in common.OWN)
                            else "slot"
                            if st[h["slot"]] != "hooked"
                            else "other"
                        )
                    )
                    reads.append({"t": round((ts - a) / 1e9, 2), "s": st, "own": own, "ok": ok, "why": why})
                    off = off + 1 if st[h["slot"]] != "hooked" else 0
                    if off >= 2:
                        end_reason = st[h["slot"]]
                        break
                t1 = reads[-1]["t"] if reads else None
                spans.append(
                    {
                        "slot": h["slot"],
                        "t0": round((h["t_ns"] - a) / 1e9, 2),
                        "t1": t1,
                        "end": end_reason,
                        "reads": reads,
                    }
                )
        finally:
            sd.close()
        res = {k: t[k] for k in ("session", "trial", "map_id", "start_ns", "end_ns")}
        res["windows"] = t["windows"]
        res["hud"] = hud
        res["inter"] = t["inter"]
        res["statuses"] = t["statuses"]
        res["spans"] = spans
        common.write_json(dst, res)
        nu = sum(r["ok"] for s in spans for r in s["reads"])
        print(
            t["session"],
            t["trial"],
            len(spans),
            "spans",
            nu * READ_S,
            "usable s",
            [s["end"] for s in spans],
            flush=True,
        )


def main() -> int:
    if sys.argv[1] == "split":
        r = split()
        print("seed", r["seed"])
        print("dev", len(r["dev"]), r["dev"])
        print("held", len(r["held"]), r["held"])
    elif sys.argv[1] == "scan":
        scan(sys.argv[2] if len(sys.argv) > 2 else "all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
