"""Visual Terror Radius heart reader (DBD accessibility option "Terror Radius Visual Feedback").

With the option on, the game draws a glowing red heart on the survivor's back whenever the killer's
terror radius reaches the player. It is the game's own on-screen indicator: we read presence, its beat
(the heart swells with every heartbeat) and its glow - a distance BAND at most, never a direction.

Measured on the user's learn recording 2026-11-09_222643 (1280x720 video of a 1920x1080 game):
  * the heart is the largest blob of saturated bright red (H <= 8 or >= 172, S >= 150, V >= 150) in the
    ``heart_search`` region around the third-person character, ~150-800 px at half resolution;
  * its area pulses with the heartbeat: e.g. 395-398 s peaks every ~0.55 s (~110 bpm);
  * per-window presence matched the frames where the heart is visible (300-334 s, 380-414 s, 455-497 s,
    525-560 s, 655-733 s) and was ~0 elsewhere, including the red-lit chase and hook scenes.

Tier: the footage does not show distinct intensity levels that could be mapped to terror-radius thirds
with any confidence, so the reader publishes ``tier=1`` (inside the terror radius) with LOW confidence
plus the measured ``bpm`` - consumers should treat it as presence + beat rate. ``level`` (0..1, mean glow
brightness) is reported in the offline timeline for later calibration against the audio heartbeat.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..capture.regions import Region
from ..core.events import TerrorRadiusObserved, TrSource

HEART_SCALE_H = 360  # analysis height of the search region (half of a 720p frame)
MIN_AREA = 60  # px at HEART_SCALE_H (smallest measured heart ~150 px)
MAX_AREA = 2500


@dataclass(frozen=True, slots=True)
class HeartSample:
    ts_ns: int
    present: bool
    area: float  # px at HEART_SCALE_H
    glow: float  # mean V of the blob / 255
    centre: tuple[float, float] | None  # normalised to the client area


def heart_sample(image_bgr: np.ndarray, region: Region, ts_ns: int) -> HeartSample:
    import cv2

    h, w = image_bgr.shape[:2]
    x, y, cw, ch = region.to_pixels(w, h)
    roi = image_bgr[y : y + ch, x : x + cw]
    s = HEART_SCALE_H / h
    if s < 1.0:
        roi = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((hh <= 8) | (hh >= 172)) & (ss >= 150) & (vv >= 150)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return HeartSample(ts_ns, False, 0.0, 0.0, None)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    area = float(st[k, cv2.CC_STAT_AREA]) * (1.0 if s < 1.0 else (s * s))
    bw, bh = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
    fill = st[k, cv2.CC_STAT_AREA] / max(bw * bh, 1)
    present = MIN_AREA <= area <= MAX_AREA and fill >= 0.25 and 0.4 <= bw / max(bh, 1) <= 2.5
    glow = float(vv[lab == k].mean()) / 255.0 if present else 0.0
    sx = 1.0 / s if s < 1.0 else 1.0
    cx = (x + cen[k][0] * sx) / w
    cy = (y + cen[k][1] * sx) / h
    return HeartSample(ts_ns, present, area if present else 0.0, glow, (cx, cy) if present else None)


def beat_rate_bpm(ts_ns: np.ndarray, area: np.ndarray, *, lo_bpm: float = 45.0, hi_bpm: float = 180.0) -> float | None:
    """Dominant pulse rate of the heart area series (autocorrelation on a uniform resample)."""
    if len(ts_ns) < 12:
        return None
    t = (ts_ns - ts_ns[0]) / 1e9
    span = float(t[-1])
    if span < 2.0:
        return None
    fs = 15.0
    grid = np.arange(0.0, span, 1.0 / fs)
    a = np.interp(grid, t, area)
    a = a - np.convolve(a, np.ones(9) / 9, mode="same")  # remove slow drift (camera distance)
    a = a[4:-4]
    if len(a) < 20 or float(a.std()) < 1e-6:
        return None
    a = (a - a.mean()) / a.std()
    ac = np.correlate(a, a, mode="full")[len(a) - 1 :] / len(a)
    lag_lo = int(fs * 60.0 / hi_bpm)
    lag_hi = min(int(fs * 60.0 / lo_bpm), len(ac) - 1)
    if lag_hi <= lag_lo:
        return None
    k = lag_lo + int(np.argmax(ac[lag_lo : lag_hi + 1]))
    if ac[k] < 0.3:
        return None
    # parabolic refinement of the peak lag
    if 0 < k < len(ac) - 1:
        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
        den = y0 - 2 * y1 + y2
        k = k + (0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0)
    return float(60.0 * fs / k)


class VisualHeartReader:
    """Heart samples -> TerrorRadiusObserved on presence change (+ every ``period_s`` while present)."""

    def __init__(self, region: Region, *, window_s: float = 5.0, period_s: float = 1.0, on_frac: float = 0.5) -> None:
        self.region = region
        self.window_ns = int(window_s * 1e9)
        self.period_ns = int(period_s * 1e9)
        self.on_frac = on_frac
        self._hist: deque[HeartSample] = deque()
        self.present = False
        self.bpm: float | None = None
        self.level = 0.0
        self._last_pub = -(10**18)

    def reset(self) -> None:
        self._hist.clear()
        self.present, self.bpm, self.level = False, None, 0.0

    def update(self, image_bgr: np.ndarray, ts_ns: int) -> tuple[HeartSample, list[TerrorRadiusObserved]]:
        smp = heart_sample(image_bgr, self.region, ts_ns)
        self._hist.append(smp)
        while self._hist and ts_ns - self._hist[0].ts_ns > self.window_ns:
            self._hist.popleft()
        recent = [x for x in self._hist if ts_ns - x.ts_ns <= 1_000_000_000]
        frac = sum(x.present for x in recent) / max(len(recent), 1)
        # hysteresis: on above on_frac, off below on_frac / 2 (the heart shrinks between beats)
        now = frac >= self.on_frac if not self.present else frac >= self.on_frac / 2
        out: list[TerrorRadiusObserved] = []
        pres = [x for x in self._hist if x.present]
        if now and len(pres) >= 12:
            ts = np.array([x.ts_ns for x in self._hist], dtype=np.float64)
            area = np.array([x.area for x in self._hist], dtype=np.float64)
            self.bpm = beat_rate_bpm(ts, area)
            self.level = float(np.mean([x.glow for x in pres]))
        elif not now:
            self.bpm, self.level = None, 0.0
        changed = now != self.present
        self.present = now
        if changed or (now and ts_ns - self._last_pub >= self.period_ns):
            self._last_pub = ts_ns
            out.append(
                TerrorRadiusObserved(
                    ts_ns=ts_ns,
                    tier=1 if now else 0,
                    bpm=round(self.bpm, 1) if (now and self.bpm) else None,
                    confidence=0.35 if now else 0.3,
                    source=TrSource.VISUAL_HEART,
                )
            )
        return smp, out
