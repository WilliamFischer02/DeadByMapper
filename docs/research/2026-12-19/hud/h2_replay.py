# ruff: noqa
# Research script of lane m22/hud (2026-12-19), from lane m21/hud (docs/research/2026-12-18/hud/). NOT app code.
"""Replay a PortraitTracker over the stored portrait crops of each trial, exactly as PerceptionPipeline drives it.

    uv run python h2_replay.py <variant> [dev|held|all] [--check]

variants: ``v6`` - the frozen copy of today's reader (hud_reader_v6.py); ``new`` - src/ PortraitTracker as it is now;
``legacy`` - src/ PortraitTracker with ``legacy=True`` (must equal v6).
Per trial: ``reset(learn_refs=real_start)`` before the first read, the timeline's progress-label own statuses
(confidence 0.85) as ``force_own`` before the next read, ``update`` on each stored read. Output per trial (scratch
``out/replay_<variant>/``): per read the raw colour class, the face score, the read's final class and the debounced
states of the four slots; the events. ``--check`` compares the events with the timeline's own stored portrait events
(inside the safe windows, +-1.5 s): the faithfulness check of the method.
"""

from __future__ import annotations

import importlib
import sys

import common
import numpy as np


def tracker_module(variant: str):
    if variant == "v6":
        return importlib.import_module("hud_reader_v6")
    return importlib.import_module("deadbymapper.perception.hud_reader")


def make_tracker(mod, variant: str, layout):
    # m22: the switch (PORTRAITS_M21_LIVE) is OFF since 2026-12-18, so "new" must ask for the m21 reader explicitly -
    # without it the tracker follows the switch and "new" silently replays v6
    kw = {"legacy": True} if variant == "legacy" else {"legacy": False} if variant in ("new", "m21pre") else {}
    if variant == "m21pre":  # the m21 reader WITHOUT the C2 rules (development comparison only)
        mod.DEAD_THEN_EMPTY = 10**9
        mod.DEAD_OF_RECENT = (10**9, mod.DEAD_OF_RECENT[1])
    tr = mod.PortraitTracker(hud_scale=layout, **kw)
    return tr


def load_trial(name: str):
    d = np.load(common.OUT / "crops" / f"{name}.npz")
    meta = common.read_json(common.OUT / "crops" / f"{name}.json")
    crops = [d[f"slot{s}"] for s in range(4)]
    meta["_safe"] = d["safe"].tolist() if "safe" in d else [True] * len(d["ts"])
    return d["ts"], crops, meta


def replay(name: str, variant: str) -> dict:
    from deadbymapper.capture.regions import HudLayout, as_layout
    from deadbymapper.core.events import PlayerStatusObserved, TrialCueObserved

    mod = tracker_module(variant)
    mod.slot_crop = lambda img, slot, lay: img[slot]  # the stored crop IS slot_crop of the recorded frame
    ts, crops, meta = load_trial(name)
    model, aspect, hud = meta["layout"]
    lay = as_layout(hud) if meta["model"] == "16:9" else HudLayout.for_aspect(model, aspect, hud)
    tr = make_tracker(mod, variant, lay)
    tr.reset(learn_refs=bool(meta["real_start"]))
    forces = [(t, st) for t, st, c in meta["statuses"] if abs(c - 0.85) < 1e-6 and st in ("downed", "carried")]
    fi = 0
    reads, events = [], []
    orig_read = tr.read_slot
    cur: dict = {}

    def read_slot(image, slot, t):
        r = orig_read(image, slot, t)
        raw = (
            mod.classify_slot(image[slot], legacy=True)
            if variant == "legacy"
            else mod.classify_slot(image[slot], legacy=False)
            if variant in ("new", "m21pre")
            else mod.classify_slot(image[slot])
        ).state
        ref = tr.refs[slot]
        face = None
        if ref is not None:
            g = mod.disc_structure(image[slot])
            face = None if g is None else round(mod.ncc(g, ref), 3)
        cur[slot] = (raw, face, r.state)
        return r

    tr.read_slot = read_slot
    for i, t in enumerate(ts.tolist()):
        while fi < len(forces) and forces[fi][0] <= t:
            if tr.states[0] != forces[fi][1]:
                tr.force_own(forces[fi][1])
            fi += 1
        cur.clear()
        img = [c[i] for c in crops]
        for e in tr.update(img, t):
            if isinstance(e, PlayerStatusObserved):
                events.append({"t": int(e.ts_ns), "kind": "status", "value": e.status.value, "slot": 0})
            elif isinstance(e, TrialCueObserved):
                events.append(
                    {"t": int(e.ts_ns), "kind": "cue", "value": e.cue.value, "slot": int(str(e.detail).split()[-1])}
                )
        reads.append(
            {
                "t": t,
                "raw": [cur.get(s, (None, None, None))[0] for s in range(4)],
                "face": [cur.get(s, (None, None, None))[1] for s in range(4)],
                "read": [cur.get(s, (None, None, None))[2] for s in range(4)],
                "state": list(tr.states),
                "ref": [r is not None for r in tr.refs],
                "safe": bool(meta["_safe"][i]),
            }
        )
    # m22: the pipeline's end of trial (``_end_trial``) settles the portraits: ``finish`` (m21 only; v6 returns nothing)
    if len(ts) and hasattr(tr, "finish"):
        for e in tr.finish(int(ts[-1])):
            events.append({"t": int(e.ts_ns), "kind": "cue", "value": e.cue.value, "slot": int(str(e.detail).split()[-1])})
    assert variant not in ("legacy", "new", "m21pre") or tr.legacy is (variant == "legacy"), "wrong reader replayed"
    res = {"name": name, "variant": variant, "reads": reads, "events": events, "machine": meta["machine"]}
    common.write_json(common.OUT / f"replay_{variant}" / f"{name}.json", res)
    return res


def timeline_events(meta: dict) -> list[dict]:
    ev = []
    for t, st, c in meta["statuses"]:
        if abs(c - 0.7) < 1e-6 and st in ("healthy", "injured", "downed", "carried", "hooked", "dead"):
            ev.append({"t": t, "kind": "status", "value": st, "slot": 0})
    for t, cue, d in meta["cues"]:
        if cue in ("survivor_hooked", "survivor_sacrificed") and d.startswith("slot"):
            ev.append({"t": t, "kind": "cue", "value": cue, "slot": int(d.split()[-1])})
    return [e for e in ev if common.in_windows(meta["windows"], e["t"])]


def check(res: dict, meta: dict) -> tuple[int, int, int]:
    tl = timeline_events(meta)
    rp = [e for e in res["events"] if common.in_windows(meta["windows"], e["t"])]
    used = set()
    m = 0
    for e in tl:
        for j, f in enumerate(rp):
            if j in used:
                continue
            if (f["kind"], f["value"], f["slot"]) == (e["kind"], e["value"], e["slot"]) and abs(
                f["t"] - e["t"]
            ) <= 1.5e9:
                used.add(j)
                m += 1
                break
    return len(tl), len(rp), m


def main() -> int:
    variant = sys.argv[1]
    group = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "all"
    want = common.group_sessions(group)
    tot = np.zeros(3, int)
    for p in sorted((common.OUT / "crops").glob("*.npz")):
        name = p.stem
        if name.rsplit("_t", 1)[0] not in want:
            continue
        res = replay(name, variant)
        if "--check" in sys.argv:
            meta = common.read_json(p.with_suffix(".json"))
            n_t, n_r, m = check(res, meta)
            tot += (n_t, n_r, m)
            flag = "" if m == n_t == n_r else "  <-- differs"
            print(f"{name} {res['machine']:7s} timeline {n_t:3d} replay {n_r:3d} matched {m:3d}{flag}", flush=True)
    if "--check" in sys.argv:
        print("TOTAL timeline", tot[0], "replay", tot[1], "matched", tot[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
