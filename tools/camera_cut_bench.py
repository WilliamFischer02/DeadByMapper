"""Camera-cut detector on recorded trials (read only): hits next to the player's own status changes.

    uv run python tools/camera_cut_bench.py <session dir> [<session dir> ...] [--knowledge <dir>]

For each trial of each learn session it runs ``perception.camera_cut.CameraCutDetector`` over every stored
frame, with the counted mouse turn of each frame pair and the HUD's camera owner (carried / hooked = not the
player's), and prints every cut with the nearest status change, then per transition class how many changes
have a cut in the class's window (docs/research/2026-12-15/1_camera_and_falls.md). Statuses come from the
digested ``trial_timeline`` evidence when ``--knowledge`` is given (fuller), else from the live events.
Nothing is written. Thread pools are capped: it can run next to the game.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

FOREIGN = {"carried", "hooked"}
OWN = {"healthy", "injured", "unknown"}
# (from, to, window start s, window end s) relative to the HUD reading of the change
WINDOWS = {
    "own->downed": (-2.5, 1.0),
    "downed->carried": (-1.0, 3.5),
    "carried->hooked": (-2.5, 0.5),
    "hooked->own": (-2.5, 1.0),
}
DEG_PER_COUNT = {"2560": 0.1324}  # the laptop; anything else: the desktop's 0.1087 (CLAUDE.md, turn rate)


def _statuses(sd, knowledge: Path | None) -> list[tuple[int, str]]:
    from deadbymapper.core.events import PlayerStatusObserved

    live = sorted((e.ts_ns, str(e.status)) for e in sd.events_of(PlayerStatusObserved))
    if knowledge is None:
        return live
    f = knowledge / "evidence" / "trial_timeline" / f"{sd.id}.json"
    if not f.exists():
        return live
    items = json.loads(f.read_text(encoding="utf-8"))["items"]
    ev = sorted((int(i["t_ns"]), str(i["status"])) for i in items if i["kind"] == "status")
    return ev if len(ev) >= len(live) else live


def _changes(sts: list[tuple[int, str]]) -> list[tuple[int, str]]:
    out, prev = [], None
    for t, s in sts:
        g = "own" if s in OWN else s
        if prev is not None and g != prev:
            out.append((t, f"{prev}->{g}"))
        prev = g
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--knowledge", type=Path, default=None)
    args = ap.parse_args(argv)
    import cv2

    cv2.setNumThreads(2)
    from deadbymapper.learning.session import SessionData
    from deadbymapper.localization.input_trace import InputTrace
    from deadbymapper.perception.camera_cut import CameraCutDetector

    totals = {k: [0, 0] for k in WINDOWS}
    for path in args.sessions:
        sd = SessionData(path)
        if not sd.has_video:
            print(f"{path.name}: no video")
            continue
        tr = InputTrace.from_events(sd.events)
        res = str((sd.meta.get("game_settings") or {}).get("ResolutionSizeX"))
        dpc = DEG_PER_COUNT.get(res, 0.1087)
        sts = _statuses(sd, args.knowledge)
        st_t = np.array([t for t, _ in sts], np.int64)
        t0 = sd.events[0].ts_ns
        changes = _changes(sts)
        for a, b in [(t.start_ns, t.end_ns) for t in sd.trials if t.end_ns - t.start_ns > 60e9]:
            det = CameraCutDetector()
            prev_yaw = None
            cuts = []
            for ts, img in sd.iter_frames(a, b):
                j = int(np.searchsorted(tr.ts, ts - 25_000_000, side="right")) - 1
                yaw = float(tr.yaw[j]) * dpc if j >= 0 else 0.0
                turn = None if prev_yaw is None else yaw - prev_yaw
                prev_yaw = yaw
                q = int(np.searchsorted(st_t, ts, side="right")) - 1
                status = sts[q][1] if q >= 0 else "unknown"
                c = det.update(img, ts, turn, status not in FOREIGN)
                if c is not None:
                    cuts.append(c.ts_ns)
            print(f"{path.name} trial at {(a - t0) / 1e9:.0f} s: {len(cuts)} cuts in {(b - a) / 6e10:.1f} min")
            for c in cuts:
                near = min(changes, key=lambda x: abs(x[0] - c), default=None)
                rel = "" if near is None else f"  {(c - near[0]) / 1e9:+6.2f} s from {near[1]}"
                print(f"    {(c - t0) / 1e9:8.2f} s{rel}")
            for t, klass in changes:
                if klass in WINDOWS and a <= t <= b:
                    lo, hi = WINDOWS[klass]
                    totals[klass][0] += 1
                    totals[klass][1] += any(lo <= (c - t) / 1e9 <= hi for c in cuts)
        sd.close()
    for klass, (n, w) in totals.items():
        lo, hi = WINDOWS[klass]
        print(f"{klass:16s} [{lo:+.1f}, {hi:+.1f}] s: {w}/{n} with a cut")
    return 0


if __name__ == "__main__":
    sys.exit(main())
