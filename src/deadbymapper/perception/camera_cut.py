"""Hard camera cuts in the trial picture: the view jumps to an unrelated place between two frames.

    CameraCutDetector.update(gray, ts_ns, counted_turn_deg=None, camera_is_players=True) -> CameraCut | None

NOT wired into the app (study lane m12/camera). What it is for, measured on the owner's recorded trials
(docs/research/2026-12-15/1_camera_and_falls.md):
- a hook puts a hard cut 1.0-1.7 s BEFORE the HUD shows "hooked" (15 of 15 held-out hooks cut, 14 timed by
  eye, median -1.34 s); the struggle phase of a hook cuts again, twice ~3 s apart;
- an unhook moves the camera ~1.4-1.8 s before the HUD shows the player free, often a second time near the
  read (when control returns);
- a pickup is NOT a cut: the camera holds during the lift and then swings behind the killer (+1 to +2.5 s
  after the HUD shows "carried"), a fast continuous move;
- a down is NOT a cut either (0 of 18 held-out downs fire);
- in the player's own states a cut-like jump is mostly the camera boom hitting a wall, a tree or a doorway,
  with the heading kept. A cut is therefore NOT a heading reset by itself: the consumer combines it with the
  HUD status (study, section C).
Held-out accuracy of this rule (fixed on the development sessions first): 7 of 14 hook cuts found within
0.2 s, 25 hits per trial-hour in the player's own states more than 10 s from any status change.

Method (cheap: one 160-px grey crop and one phase correlation per frame, plus two for a candidate):
1. The analysis grey is area-resized to ``WORK_W`` px and cropped to ``CROP`` (HUD edges out: portraits,
   perks, the top bar; the own character stays - it moves with a cut too).
2. Per consecutive pair: phase correlation (translation + peak response) and the normalised
   cross-correlation of the overlap after that translation (``aligned_ncc``). A turn, a pitch, a step keep
   the aligned NCC high; a cut leaves nothing to align.
3. A cut between frames i-1 and i needs: the pair unexplained (aligned NCC < ``CUT_NCC``, peak <
   ``CUT_RESP``); both pairs that SPAN it unexplained too (i-2 -> i and i-1 -> i+1 < ``CUT_SKIP_NCC``: a single
   odd frame, a flash, is not a cut); each side of it explained by at least one of its two pairs (the
   better of i-3 -> i-2 / i-2 -> i-1, and of i -> i+1 / i+1 -> i+2, >= ``SIDE_NCC``: one moving frame on a side
   is allowed, a chase is not); and the cut pair at least ``CONTRAST`` below the weaker side. Hence two
   frames of latency.
4. A mouse flick looks like a cut at 10-15 fps (motion blur, > 40 % of the width per frame). While the camera
   is the player's (``camera_is_players``: healthy / injured / downed / unknown), a counted turn of
   ``FLICK_DEG`` or more on the cut pair vetoes it. While carried or hooked the mouse does not drive the
   camera (measured: the picture follows 5 % / 18 % of the counts there), so no veto.
5. No decision across a recording / analysis gap (``MAX_DT_S``), none within ``REFRACTORY_S`` of the last cut.

Fair play: the player's own screen only; nothing but a few numbers per frame is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WORK_W = 160
CROP = (0.13, 0.07, 0.80, 0.92)  # x0, y0, x1, y1 as fractions of the frame
CUT_NCC = 0.45
CUT_RESP = 0.25
CUT_SKIP_NCC = 0.40
SIDE_NCC = 0.45
CONTRAST = 0.35
FLICK_DEG = 5.0
MAX_DT_S = 0.3
REFRACTORY_S = 0.3


@dataclass(frozen=True, slots=True)
class PairStats:
    """One consecutive frame pair."""

    ts_ns: int  # time of the later frame
    dt_s: float
    ncc: float  # aligned normalised cross-correlation of the overlap
    response: float  # phase-correlation peak (0..1)
    dx: float
    dy: float
    counted_turn_deg: float | None = None
    camera_is_players: bool = True


@dataclass(frozen=True, slots=True)
class CameraCut:
    """A hard cut: the first frame of the new view is at ``ts_ns``; the last of the old one at ``prev_ts_ns``."""

    ts_ns: int
    prev_ts_ns: int
    ncc: float
    response: float
    skip_ncc: float  # the larger of the two pairs spanning the cut
    before: float  # the better of the two pairs before the cut
    after: float  # ... and after it


def crop_gray(gray: np.ndarray, width: int = WORK_W) -> np.ndarray:
    """The detector's working image: area-resized to ``width`` px, cropped to ``CROP``, float32."""
    import cv2

    g = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    h0, w0 = g.shape[:2]
    if w0 != width:
        h = max(8, round(h0 * width / w0))
        g = cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA)
    h, w = g.shape[:2]
    x0, y0, x1, y1 = CROP
    return np.ascontiguousarray(g[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)], dtype=np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - float(a.mean())
    b = b.ravel() - float(b.mean())
    d = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / d if d > 1e-6 else 0.0


_WIN: dict[tuple[int, int], np.ndarray] = {}


def aligned_ncc(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """(ncc, response, dx, dy): phase correlation of two crops, then the NCC of their overlap after the
    integer translation (b(x + dx, y + dy) ~ a(x, y)). Shifts beyond 60 % of a side count as no overlap."""
    import cv2

    h, w = a.shape
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    ix, iy = int(round(dx)), int(round(dy))
    if abs(ix) > 0.6 * w or abs(iy) > 0.6 * h:
        return 0.0, float(resp), float(dx), float(dy)
    pa = a[max(0, -iy) : h - max(0, iy), max(0, -ix) : w - max(0, ix)]
    pb = b[max(0, iy) : h - max(0, -iy), max(0, ix) : w - max(0, -ix)]
    return _ncc(pa, pb), float(resp), float(dx), float(dy)


def is_cut(before: float, pair: PairStats, skip_ncc: float, after: float, *, after_dt_s: float = 0.0) -> bool:
    """The rule (module docstring, steps 3-5) on measured numbers. ``before`` / ``after``: the better of the two
    pairs on each side; ``skip_ncc``: the larger of the two pairs spanning the cut."""
    if pair.dt_s > MAX_DT_S or after_dt_s > MAX_DT_S:
        return False
    if pair.camera_is_players and pair.counted_turn_deg is not None and abs(pair.counted_turn_deg) >= FLICK_DEG:
        return False
    side = min(before, after)
    return (
        pair.ncc < CUT_NCC
        and pair.response < CUT_RESP
        and skip_ncc < CUT_SKIP_NCC
        and side >= SIDE_NCC
        and side - pair.ncc >= CONTRAST
    )


class CameraCutDetector:
    """Feed every analysed in-trial frame in order; returns a ``CameraCut`` two frames after it happened."""

    def __init__(self, *, width: int = WORK_W) -> None:
        self.width = int(width)
        self.reset()

    def reset(self) -> None:
        self._crops: list[tuple[int, np.ndarray]] = []  # last six (ts_ns, crop): frames i-3 .. i+2
        self._pairs: list[PairStats] = []  # last five pairs: (i-3,i-2) .. (i+1,i+2)
        self._last_cut_ns: int | None = None
        self.last_pair: PairStats | None = None

    def update(
        self,
        gray: np.ndarray,
        ts_ns: int,
        counted_turn_deg: float | None = None,
        camera_is_players: bool = True,
    ) -> CameraCut | None:
        """``counted_turn_deg``: the counted mouse turn between the previous frame and this one, if known;
        ``camera_is_players``: False while the HUD shows the player carried or hooked."""
        c = crop_gray(gray, self.width)
        if self._crops and self._crops[-1][1].shape != c.shape:
            self.reset()
        if self._crops:
            pts, prev = self._crops[-1]
            ncc, resp, dx, dy = aligned_ncc(prev, c)
            pair = PairStats(
                int(ts_ns), (ts_ns - pts) / 1e9, ncc, resp, dx, dy, counted_turn_deg, bool(camera_is_players)
            )
            self.last_pair = pair
            self._pairs = [*self._pairs[-4:], pair]
        self._crops = [*self._crops[-5:], (int(ts_ns), c)]
        if len(self._pairs) < 5:
            return None
        p = self._pairs  # p[2] is the candidate (frames i-1 -> i)
        cand = p[2]
        before, after = max(p[0].ncc, p[1].ncc), max(p[3].ncc, p[4].ncc)
        side = min(before, after)
        if cand.ncc >= CUT_NCC or cand.response >= CUT_RESP or side < SIDE_NCC or side - cand.ncc < CONTRAST:
            return None  # the cheap tests first: the spanning pairs are correlated only for candidates
        if self._last_cut_ns is not None and cand.ts_ns - self._last_cut_ns <= REFRACTORY_S * 1e9:
            return None
        f = self._crops  # f[1] = i-2, f[2] = i-1 (last of the old view), f[3] = i (first new), f[4] = i+1
        s1 = aligned_ncc(f[1][1], f[3][1])[0]
        s2 = aligned_ncc(f[2][1], f[4][1])[0] if s1 < CUT_SKIP_NCC else 1.0
        skip = max(s1, s2)
        if not is_cut(before, cand, skip, after, after_dt_s=p[3].dt_s):
            return None
        self._last_cut_ns = cand.ts_ns
        return CameraCut(
            ts_ns=cand.ts_ns,
            prev_ts_ns=f[2][0],
            ncc=round(cand.ncc, 3),
            response=round(cand.response, 3),
            skip_ncc=round(skip, 3),
            before=round(before, 3),
            after=round(after, 3),
        )
