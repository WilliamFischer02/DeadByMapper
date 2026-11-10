"""Measure mouse deg/count from a learn-mode recording (normal play, no calibration ritual).

    uv run python tools/yaw_from_recording.py <session dir> [--out <scratch dir>]

Prints the per-trial estimate (method, uncertainty, focal length / FOV axis, latency, linearity bins)
and, with --out, writes a scatter plot of measured yaw per frame vs. mouse counts (PNG). Plots are
debug output: keep them OUT of git (they are derived from game frames only as numbers, but still).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.learning.learners.mouse_yaw import analyze_trial_yaw, trial_windows  # noqa: E402
from deadbymapper.learning.session import SessionData  # noqa: E402
from deadbymapper.localization.input_trace import InputTrace  # noqa: E402


def scatter_png(path: Path, x: np.ndarray, y: np.ndarray, slope: float, title: str) -> None:
    import cv2

    w, h, m = 900, 700, 60
    img = np.full((h, w, 3), 255, np.uint8)
    xl = float(np.percentile(np.abs(x), 99.5)) or 1.0
    yl = float(np.percentile(np.abs(y), 99.5)) or 1.0

    def px(a: float, b: float) -> tuple[int, int]:
        return int(m + (a + xl) / (2 * xl) * (w - 2 * m)), int(h - m - (b + yl) / (2 * yl) * (h - 2 * m))

    cv2.line(img, px(-xl, 0), px(xl, 0), (200, 200, 200), 1)
    cv2.line(img, px(0, -yl), px(0, yl), (200, 200, 200), 1)
    for a, b in zip(x, y, strict=True):
        if abs(a) <= xl and abs(b) <= yl:
            cv2.circle(img, px(float(a), float(b)), 2, (180, 90, 30), -1)
    cv2.line(img, px(-xl, -xl * slope), px(xl, xl * slope), (30, 30, 220), 2)
    cv2.putText(img, title, (m, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        img,
        "x: mouse counts per frame   y: measured camera yaw per frame (deg)",
        (m, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    s = SessionData(args.session)
    trace = InputTrace.from_events(s.events)
    fov = float(s.game_settings.get("FieldOfView", "nan"))
    t0 = time.perf_counter()
    for index, start, end in trial_windows(s, None):
        print(f"trial {index}: {(start - s.start_ns) / 1e9:.1f} .. {(end - s.start_ns) / 1e9:.1f} s")
        cal, series = analyze_trial_yaw(
            s, start, end, trace, fov_setting=fov, progress=lambda m: print("   ", m, flush=True)
        )
        print(json.dumps(cal.to_item(), indent=1))
        if args.out and series and cal.deg_per_count:
            args.out.mkdir(parents=True, exist_ok=True)
            u = series["use"]
            scatter_png(
                args.out / f"yaw_scatter_trial{index}.png",
                series["dc"][u],
                series["d_deg"][u],
                float(cal.flow_deg_per_count or cal.deg_per_count),
                f"trial {index}: flow {cal.flow_deg_per_count:.5f} deg/count, n={int(u.sum())}",
            )
    s.close()
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
