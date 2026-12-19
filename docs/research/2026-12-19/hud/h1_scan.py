# ruff: noqa
# Research script of lane m22/hud (2026-12-19), from lane m21/hud (docs/research/2026-12-18/hud/). NOT app code.
"""Decode each trial ONCE at the pipeline's portrait cadence and keep the four portrait crops per read (scratch only).

    uv run python h1_scan.py [dev|new|all|<session>] [--limit N]

Read times follow pipeline.py: a portrait read on an ``in_match`` frame at least 0.5 s after the previous read (the
timeline's ``state`` items stand in for the per-frame label). m22: EVERY read of the trial span is decoded (the tracker
is driven over all of them, as the live pipeline and the learner do), with a ``safe`` flag per read: only reads inside
``safe_video_windows`` are ever rendered for a person to look at or scored. The crops are exactly ``hud_reader.slot_crop`` of the recorded frame under the trial HUD layout of the recording
(16:9: the HUD scale; 16:10: the decided "box" model of the copied calibration) - they stop left of the name column.
Nothing is classified here (no reader output).
"""

from __future__ import annotations

import sys
import time
from bisect import bisect_left, bisect_right

import common
import numpy as np


def trial_layout(session: str, width: int, height: int):
    from deadbymapper.capture.regions import CalibrationStore, HudLayout, as_layout, calibration_file
    from deadbymapper.gamelink.game_config import hud_scale

    gs = common.session_settings(session)
    hud = float(hud_scale(gs) or 1.0)
    if abs(width / height - 16 / 9) < 0.02:
        return as_layout(hud), hud, "16:9"
    client = (int(gs["ResolutionSizeX"]), int(gs["ResolutionSizeY"]))
    store = CalibrationStore(calibration_file(common.USER / "calibration", *client, hud), readonly=True)
    rec = store.layout("trial") or {}
    model = rec.get("model") if rec.get("decided") else None
    if model is None:
        raise SystemExit(f"{session}: no decided trial layout in the copied calibration")
    return HudLayout.for_aspect(model, width / height, hud), hud, model


def real_start(t: dict) -> bool:
    """pipeline.py: the trial began with the intro, or within 60 s after a loading screen."""
    a = t["start_ns"]
    before = [st for ts, st in t["states"] if a - int(60e9) <= ts <= a + int(2e9)]
    return "intro" in before or "loading" in before


def scan_trial(t: dict) -> dict | None:
    from deadbymapper.learning.session import SessionData
    from deadbymapper.perception.hud_reader import SLOT_YS, slot_crop

    sd = SessionData(common.RECS / t["session"])
    try:
        ts_all = sd._frame_ts
        lo, hi = bisect_left(ts_all, t["start_ns"]), bisect_right(ts_all, t["end_ns"])
        reads, last = [], -(10**18)
        for k in range(lo, hi):
            ts = ts_all[k]
            if common.state_at(t["states"], ts) != "in_match" or ts - last < 500_000_000:
                continue
            last = ts
            reads.append(k)
        if not reads:
            return None
        first = sd.read_frame(reads[0])
        h, w = first.shape[:2]
        lay, hud, model = trial_layout(t["session"], w, h)
        crops = [[] for _ in SLOT_YS]
        tss, safe = [], []
        for k in reads:
            img = sd.read_frame(k)
            if img is None:
                continue
            tss.append(ts_all[k])
            safe.append(common.in_windows(t["windows"], ts_all[k]))
            for s in range(len(SLOT_YS)):
                crops[s].append(slot_crop(img, s, lay).copy())
        arrs = {f"slot{s}": np.stack(c) for s, c in enumerate(crops)}
        return {
            "ts": np.asarray(tss, dtype=np.int64),
            "safe": np.asarray(safe, dtype=bool),
            **arrs,
            "meta": {
                "width": w,
                "height": h,
                "hud": hud,
                "model": model,
                "layout": [lay.model, lay.aspect, lay.hud_scale],
                "real_start": real_start(t),
            },
        }
    finally:
        sd.close()


def main() -> int:
    common.below_normal()
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 10**9
    want = common.group_sessions(group)
    done = 0
    for t in common.trial_list():
        if t["session"] not in want or t["starved"] or not t["windows"] or not t["video"]:
            continue
        name = f"{t['session']}_t{t['trial']:02d}"
        dst = common.OUT / "crops" / f"{name}.npz"
        if dst.exists():
            continue
        if done >= limit:
            break
        common.gate()  # between trials too: the owner may start the game at any time
        t0 = time.perf_counter()
        res = scan_trial(t)
        if res is None:
            print(name, "no reads", flush=True)
            continue
        meta = res.pop("meta")
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **res)
        common.write_json(dst.with_suffix(".json"), {**meta, **{k: t[k] for k in t if k not in ("video",)}})
        done += 1
        print(name, len(res["ts"]), "reads", meta["model"], f"{time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
