"""Mouse poll-rate and stall diagnostics from the published ``MouseDelta`` stream (timing and counts of
reports only - never what was typed, never coordinates).

Raw Input has no sequence numbers, so a lost report can never be proven; what CAN be seen is late
delivery. A mouse in motion reports at its poll rate (125-8000 Hz). When our listener thread is held up
(the interpreter lock, a busy core), reports queue in the OS and arrive together: a long gap followed
by a batch carrying about ``poll rate x gap`` reports. A player who stops and restarts the mouse makes a
gap too, but the batch after it holds only a few reports. That difference is the stall signature:

    gap >= STALL_S, previous delta part of continuous motion, and
    reports after the gap >= max(STALL_MIN_REPORTS, STALL_FILL x poll_rate x gap)

A turn-rate measurement that spans a stall is fine for the SUM of counts (they arrive late, not lost)
but wrong for anything that pairs counts with frame times; the learner drops those stretches
(``mouse_yaw.input_stall_intervals``, from the ``input.raw`` health detail).
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

CONTINUOUS_S = 0.02  # deltas closer than this are one continuous motion
MAX_GAP_S = 1.0  # a longer pause is the player resting the mouse (or alt-tab), never a stall
STALL_S = 0.1  # a late-delivery gap this long is a stall
STALL_DEGRADED_S = 0.25  # ... and this long puts the input service in "degraded" for that interval
STALL_FILL = 0.25  # the batch after the gap carries at least this share of poll_rate x gap
STALL_MIN_REPORTS = 8
RATE_MIN_REPORTS = 50  # an interval needs this many continuous reports before its rate counts
RATE_HISTORY = 30  # intervals the poll-rate estimate remembers (its maximum over them)
NOMINAL_HZ = (125, 250, 500, 1000, 2000, 4000, 8000)


def nominal_rate(hz: float) -> int:
    """A measured report rate snapped to the usual USB poll rates (within 25 %), else rounded."""
    if hz <= 0:
        return 0
    best = min(NOMINAL_HZ, key=lambda n: abs(n - hz) / n)
    return best if abs(best - hz) / best <= 0.25 else int(round(hz))


@dataclass(frozen=True, slots=True)
class PollSummary:
    reports: int  # mouse reports published in the interval
    rate_hz: float  # reports per second inside continuous motion this interval (0: too little motion)
    poll_hz: int  # best estimate of the mouse's poll rate (max over recent busy intervals, snapped)
    longest_gap_s: float  # the longest gap inside motion that did not stop (0: none)
    stalls: tuple[tuple[int, float], ...]  # (ts_ns at delivery, gap seconds) of late-delivery stalls

    @property
    def worst_stall_s(self) -> float:
        return max((g for _t, g in self.stalls), default=0.0)


class MousePollStats:
    """Fed from the listener thread with every published MouseDelta; ``take()`` once per health tick
    returns the interval's summary and starts a new interval. Not thread-safe (one thread does both)."""

    def __init__(self) -> None:
        self._last_ts: int | None = None
        self._prev_continuous = False
        self._history: deque[float] = deque(maxlen=RATE_HISTORY)
        self._reset()

    def _reset(self) -> None:
        self._reports = 0
        self._cont_reports = 0
        self._cont_rates: list[float] = []
        self._longest = 0.0
        self._stalls: list[tuple[int, float]] = []

    @property
    def poll_hz(self) -> int:
        return nominal_rate(max(self._history, default=0.0))

    def add(self, ts_ns: int, reports: int) -> None:
        self._reports += reports
        last, self._last_ts = self._last_ts, ts_ns
        if last is None:
            self._prev_continuous = False
            return
        gap = (ts_ns - last) / 1e9
        if gap <= 0.0:  # same drain (a button split the run): one batch
            return
        if gap <= CONTINUOUS_S:
            self._cont_reports += reports
            self._cont_rates.append(reports / gap)
            self._longest = max(self._longest, gap)
            self._prev_continuous = True
            return
        if self._prev_continuous and gap <= MAX_GAP_S:
            rate = max(self._history, default=0.0)
            need = max(STALL_MIN_REPORTS, STALL_FILL * rate * gap) if rate > 0 else STALL_MIN_REPORTS
            if reports >= need:  # the motion went on: these reports waited in the queue
                self._longest = max(self._longest, gap)
                if gap >= STALL_S:
                    self._stalls.append((ts_ns, gap))
        self._prev_continuous = False

    def take(self) -> PollSummary:
        # the median of per-batch rates: a burst delivered after a stall (thousands of reports a few
        # microseconds after the previous drain) cannot inflate it
        rate = statistics.median(self._cont_rates) if self._cont_rates else 0.0
        if self._cont_reports >= RATE_MIN_REPORTS and rate > 0:
            self._history.append(rate)
        out = PollSummary(self._reports, rate, self.poll_hz, self._longest, tuple(self._stalls))
        self._reset()
        return out


def health_note(s: PollSummary) -> str:
    """The input.raw health detail fragment, stable from second to second (values are snapped) so the
    change-only health publisher does not fire every tick. Empty while the mouse is not moving."""
    parts: list[str] = []
    if s.poll_hz:
        parts.append(f"mouse ~{s.poll_hz} Hz")
    if s.stalls:
        parts.append(f"input stall {round(s.worst_stall_s * 1000)} ms")
    elif s.longest_gap_s >= 0.05:
        parts.append(f"longest gap {int(round(s.longest_gap_s * 100)) * 10} ms")
    return ", ".join(parts)
