"""Measuring a stretch of stored trial video: keyframes and picture shifts for ``localization/leg_picture.py``.

PRIVACY: frames are read only inside ``ui.playback.safe_video_windows`` (the player's own trial picture: no
scoreboard, no spectating, nothing after the own death / escape), the HUD's name column is blacked out again
(``ui.playback.name_mask_rects`` at the session's recorded HUD scale) BEFORE anything looks at a frame, and the
keypoint mask removes the HUD, the own character and the left column on top. Nothing but numbers leaves this
module: angles, counts, times. No frame, crop or descriptor is stored.

No mask, no look: without rectangles to black out, ``measure`` refuses (playback shows nothing in that case either).

Bounded: every call works on a ``Budget`` - seconds of WORK, tested per batch of frames, where the digest worker also
pauses while a trial runs (a pause costs no budget) and stops when asked.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..localization.leg_picture import (
    KF_MIN_POINTS,
    KF_N,
    Keyframe,
    PairShift,
    counted_heading_at,
    pair_plan,
    want_keyframe,
)

BATCH = 30  # frames between two checkpoints


class OutOfTimeError(Exception):
    """The session's footage budget is spent (or what was asked for has changed meanwhile)."""


class Budget:
    """``seconds`` of work. ``checkpoint`` may block for a whole trial: that time is not work (review 12b - one trial
    played during the check used to eat the budget, and the cut-off result stood for good). ``changed``: the player
    moved another generator, the answer would be thrown away - stop."""

    def __init__(
        self,
        seconds: float,
        checkpoint: Callable[[], None] | None = None,
        changed: Callable[[], bool] | None = None,
    ) -> None:
        self.seconds, self.checkpoint, self.changed = seconds, checkpoint, changed
        self.paused = 0.0
        self._t0 = time.monotonic()

    @property
    def worked(self) -> float:
        return time.monotonic() - self._t0 - self.paused

    def check(self) -> None:
        if self.checkpoint is not None:
            t = time.monotonic()
            self.checkpoint()
            self.paused += time.monotonic() - t
        if self.worked > self.seconds or (self.changed is not None and self.changed()):
            raise OutOfTimeError


@dataclass
class Footage:
    """Keyframes (trial seconds) of the windows measured so far, their keypoints and the pair shifts."""

    kfs: list[Keyframe] = field(default_factory=list)
    kps: list[Any] = field(default_factory=list)
    shifts: list[PairShift] = field(default_factory=list)
    seconds: float = 0.0  # work spent
    frames_read: int = 0
    covered: list[tuple[float, float]] = field(default_factory=list)  # trial-second spans already measured


def mask_frame(img: np.ndarray, rects: Sequence[tuple[float, float, float, float]]) -> np.ndarray:
    """Black out (x, y, w, h) client fractions - the name column - in a copy of the frame."""
    out = img.copy()
    h, w = out.shape[:2]
    for x, y, rw, rh in rects:
        out[int(y * h) : int(np.ceil((y + rh) * h)), int(x * w) : int(np.ceil((x + rw) * w))] = 0
    return out


def match_pair(a: Any, b: Any, i: int, j: int, same_spot: bool) -> PairShift | None:
    from ..perception.place import knn_ratio
    from ..perception.view_shift import shift_clusters, view_shift

    ia, ib = knn_ratio(a.desc, b.desc)
    if len(ia) < 12:
        return None
    dth = a.theta[ia] - b.theta[ib]
    dph = a.phi[ia] - b.phi[ib]
    cl = view_shift(shift_clusters(dth, a.theta[ia], a.phi[ia]), same_spot=same_spot, min_n=12, min_span_deg=10.0)
    shift = cl.shift_deg if cl is not None else float(np.median(dth))
    par = float(np.median(np.hypot(dth - shift, dph)))
    return PairShift(i, j, float(shift), int(cl.n) if cl is not None else 0, par, len(ia))


def measure(
    session: Any,
    foot: Footage,
    start_ns: int,
    t0_s: float,
    t1_s: float,
    *,
    samples: Any,
    dpc: float,
    path_at: Callable[[float], float],
    carry_at: Callable[[float], int],
    keys_at: Callable[[float], bool],
    windows_ns: Sequence[tuple[int, int]],
    mask_rects: Sequence[tuple[float, float, float, float]],
    budget: Budget,
    kf_n: int = KF_N,
) -> None:
    """Add the keyframes of [t0_s, t1_s] (trial seconds) that are not measured yet, then match the new pairs.
    Raises ``OutOfTimeError`` when ``budget`` is spent (what was measured stays in ``foot``, in time order; a span
    counts as covered only once its pairs are matched too)."""
    from ..perception.place import balanced, frame_keypoints
    from ..perception.view_shift import SAME_SPOT_M

    if not mask_rects:
        raise ValueError("no name mask for these frames: they are not looked at")
    w_before = budget.worked
    try:
        spans = uncovered(foot.covered, t0_s, t1_s)
        t_ms = np.asarray(samples.t_ms, np.float64)
        yaw = np.asarray(samples.yaw, np.float64)
        for a_s, b_s in spans:
            for w0, w1 in windows_ns:
                lo, hi = max(w0, start_ns + int(a_s * 1e9)), min(w1, start_ns + int(b_s * 1e9))
                if hi <= lo:
                    continue
                last = -1e9
                n = 0
                for ts, img in session.iter_frames(lo, hi):
                    n += 1
                    foot.frames_read += 1
                    if n % BATCH == 0:
                        budget.check()
                    t = (ts - start_ns) / 1e9
                    h = counted_heading_at(t_ms, yaw, dpc, [t - 0.05, t + 0.05])
                    if not want_keyframe(t, last, abs(float(h[1] - h[0])) / 0.1):
                        continue
                    kp = frame_keypoints(mask_frame(img, mask_rects))
                    if len(kp) < KF_MIN_POINTS:
                        continue
                    last = t
                    foot.kfs.append(Keyframe(t, float(path_at(t)), int(carry_at(t)), bool(keys_at(t))))
                    foot.kps.append(kp.take(balanced(kp.cell, kp.response, kf_n)))
        session.close()
        _order(foot)
        have = {(p.i, p.j) for p in foot.shifts}
        for k, (i, j) in enumerate(pair_plan(foot.kfs)):
            if (i, j) in have:
                continue
            if k % 200 == 0:
                budget.check()
            same = abs(foot.kfs[i].path_m - foot.kfs[j].path_m) < SAME_SPOT_M
            ps = match_pair(foot.kps[i], foot.kps[j], i, j, same)
            if ps is not None:
                foot.shifts.append(ps)
        foot.covered += spans
    finally:
        session.close()
        _order(foot)
        foot.seconds += budget.worked - w_before


def uncovered(covered: list[tuple[float, float]], a: float, b: float) -> list[tuple[float, float]]:
    """The parts of [a, b] none of the measured spans covers (together, not one by one)."""
    out = [(a, b)]
    for c0, c1 in covered:
        nxt = []
        for x0, x1 in out:
            if c1 <= x0 or c0 >= x1:
                nxt.append((x0, x1))
                continue
            if x0 < c0:
                nxt.append((x0, c0))
            if c1 < x1:
                nxt.append((c1, x1))
        out = nxt
    return [(x0, x1) for x0, x1 in out if x1 - x0 > 0.2]


def _order(foot: Footage) -> None:
    """Keep keyframes in time order; pair indices follow."""
    order = sorted(range(len(foot.kfs)), key=lambda k: foot.kfs[k].t_s)
    if order == list(range(len(order))):
        return
    new = {old: n for n, old in enumerate(order)}
    foot.kfs = [foot.kfs[k] for k in order]
    foot.kps = [foot.kps[k] for k in order]
    foot.shifts = [
        PairShift(min(new[p.i], new[p.j]), max(new[p.i], new[p.j]),
                  p.shift_deg if new[p.i] < new[p.j] else -p.shift_deg, p.n, p.parallax_deg, p.matches)
        for p in foot.shifts
    ]  # fmt: skip
