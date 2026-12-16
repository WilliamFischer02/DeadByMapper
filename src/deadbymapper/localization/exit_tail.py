"""The exit tail: an escape walks THROUGH the outer wall (round 7, the owner, 2026-12-15).

When a survivor escapes, the end of the route lies past the map's outer wall - the exit gate's passage and the
walk out of it. Without this the localizer refuses such a pose (``OFFMAP_SNAP_M``), and the outline term treats
the outer wall as a hard wall for the whole route, so at the end the TRUE placement pays for the escape and a
wrong one that keeps the end inside the map wins.

Rules (``exit_open_t``; ``ui/playback.py`` ``exit_from`` is to switch over to it - the lead's review of c9e4ddd):
- leaving is allowed from the first moment the exit gates had power (a cue, the HUD generator counter at 0) or a
  gate was opened. The player AT a gate (a perceived exit-gate interaction / stop, an F10) opens it only when
  nothing contradicts it: the counter was never read before it, or last read 0 - the owner presses F10 at every
  switch he passes, minutes before the gates have power, and no gate opens without power. Offline (the whole
  trial known) such a mark counts only in a trial that has no power / opened moment at all;
- never in a trial the player died in (``PlayerStatus.DEAD``: there is no way out then);
- only through the OUTER wall (past the bounds polygon, not into a building), at most ``EXIT_TAIL_M`` from it;
- offline only the TRAILING stretch counts: route points after that moment and within the last
  ``EXIT_TAIL_M`` of route length (``exit_index``). Live the end is not known yet, so the allowance holds for
  every point after the moment (the false-case bench row measures what that costs).

Everything here is pure (no bus, no Qt): the localizer, the batch alignment and the Routes page can share it.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .occupancy import Occupancy

EXIT_TAIL_ON = True  # the switch (bench rows in docs/LOCALIZATION.md "Round 7"; tests pin it)
EXIT_TAIL_M = 25.0  # ASSUMPTION (not measured): how far past the outer wall an escape can be walked (= playback)
# Moments from which an escape may begin (the Routes page's tick kinds, ``playback.exit_from``)
EXIT_TICK_KINDS = ("gates_powered", "gate_opened", "stop_exit_gate", "mark_exit_gate")
POWER_KINDS = ("gates_powered", "gate_opened")  # open the tail by themselves
AT_GATE_KINDS = ("stop_exit_gate", "mark_exit_gate")  # only when the generator counter does not contradict them


# =========================================================================== when
def counter_readings(counter: Iterable[tuple[float, int]]) -> list[tuple[float, int]]:
    """The counter readings in time order with every MISREAD 0 taken back: the count never goes up, so a 0
    followed by any later reading > 0 was not 0 - it stands for that later value (review 11: one 0 at 40 s and
    a 4 at 41 s opened the wall for the rest of the trial)."""
    cs = sorted(((float(t), int(r)) for t, r in counter), key=lambda c: c[0])  # stable: ties keep arrival order
    nxt: int | None = None
    out: list[tuple[float, int]] = []
    for t, read in reversed(cs):
        r = nxt if read == 0 and nxt is not None else read  # a later reading says a generator was still left
        if read > 0:
            nxt = read
        out.append((t, r))
    out.reverse()
    return out


def exit_open_t(
    moments: Iterable[tuple[float, str]],
    counter: Iterable[tuple[float, int]] = (),
    *,
    died: bool = False,
    complete: bool = True,
) -> float | None:
    """THE rule (localizer, batch alignment, Routes page): from when may the route leave through the outer wall?

    ``moments``: (t_s, kind) with kind in ``EXIT_TICK_KINDS``; ``counter``: (t_s, remaining) HUD generator-counter
    readings of the same trial; ``complete``: the whole trial is known (offline) - then an at-gate moment counts
    only when the trial has no power / opened moment at all. None = not (yet) allowed."""
    if died:
        return None
    ms = sorted((float(t), str(k)) for t, k in moments if k in EXIT_TICK_KINDS)
    cs = counter_readings(counter)  # a 0 that a later reading contradicts is no power (and vetoes an F10)
    ct = [t for t, _r in cs]
    cr = [r for _t, r in cs]
    best: float | None = None
    power = [t for t, k in ms if k in POWER_KINDS] + [t for t, r in cs if r == 0]  # the counter at 0 = power
    if power:
        best = min(power)
    if best is not None and complete:
        return best
    for t, _k in ((t, k) for t, k in ms if k in AT_GATE_KINDS):
        i = bisect.bisect_right(ct, t) - 1  # the last counter reading at or before t
        if i < 0 or cr[i] == 0:
            best = t if best is None else min(best, t)
    return best


def exit_from_t(times: Iterable[float], died: bool) -> float | None:
    """The first moment an escape may begin, from the times of the exit moments (gates powered, a gate
    opened, the player at a gate); None = never (none of them, or the player died in this trial)."""
    if died:
        return None
    ts = [float(t) for t in times]
    return min(ts) if ts else None


def exit_from_ticks(
    ticks: Iterable[dict[str, Any]],
    statuses: Iterable[tuple[float, str]],
    counter: Iterable[tuple[float, int]] = (),
) -> float | None:
    """``exit_open_t`` over the Routes page's inputs: tick dicts (``t``, ``kind``), (t, status) pairs and the
    trial's generator-counter readings (t, remaining); the whole trial is known."""
    died = any(str(st) == "dead" for _t, st in statuses)
    moments = [(float(k["t"]), str(k.get("kind"))) for k in ticks if k.get("kind") in EXIT_TICK_KINDS]
    return exit_open_t(moments, counter, died=died, complete=True)


def exit_index(t_s: Sequence[float] | NDArray[np.float64], length_m: Sequence[float] | NDArray[np.float64],
               exit_t: float | None, tail_m: float = EXIT_TAIL_M) -> int:  # fmt: skip
    """Offline: the first route sample whose outline term the exit tail softens - at or after ``exit_t`` AND
    within the last ``tail_m`` of route length. ``len(route)`` = none."""
    n = len(t_s)
    if exit_t is None or n == 0:
        return n
    i_t = bisect.bisect_left(list(t_s), float(exit_t))
    total = float(length_m[-1])
    i_len = int(np.searchsorted(np.asarray(length_m, dtype=np.float64), total - tail_m, side="left"))
    return max(i_t, i_len)


def trailing_exit(outside: NDArray[np.bool_], wall_d: NDArray[np.floating], leave_from: int,
                  tail_m: float = EXIT_TAIL_M) -> int:  # fmt: skip
    """The Routes page's test, on one placement: ``outside`` (route point past the outer wall) and its
    distance from the wall per route point. Returns the index where the route's TRAILING run outside begins
    when that run starts at or after ``leave_from`` and stays within ``tail_m`` of the wall, else -1."""
    n = len(outside)
    tail = n
    while tail > 0 and bool(outside[tail - 1]):
        tail -= 1
    if 0 <= leave_from <= tail < n and tail > 0 and float(np.max(wall_d[tail:])) <= tail_m:
        return tail
    return -1


@dataclass
class ExitWatch:
    """Live: when may the player leave through the outer wall? Fed by the localizer's bus handlers; decides with
    ``exit_open_t(complete=False)`` (only what has been seen so far)."""

    allowed_t: float | None = None
    died: bool = False
    why: str = ""
    moments: list[tuple[float, str]] = field(default_factory=list)
    counter: list[tuple[float, int]] = field(default_factory=list)

    def note(self, t_s: float, why: str) -> None:
        """An exit moment (``EXIT_TICK_KINDS``) at trial time ``t_s``."""
        self.moments.append((float(t_s), why))
        self._decide()

    def note_counter(self, t_s: float, remaining: int) -> None:
        """A HUD generator-counter reading; 0 = the gates have power."""
        self.counter.append((float(t_s), int(remaining)))
        self._decide()

    def note_died(self) -> None:
        self.died = True

    def note_alive(self) -> None:
        """A living own status after a DEAD reading: the DEAD was a misread (it happens), the tail may reopen."""
        self.died = False

    def _decide(self) -> None:
        """Re-decided on every input: a counter reading > 0 after a 0 takes the 0 back (``counter_readings``),
        so a tail opened by a misread 0 closes again unless something else showed power."""
        t = exit_open_t(self.moments, self.counter, complete=False)
        self.allowed_t = t
        self.why = "" if t is None else next((k for tt, k in sorted(self.moments) if tt == t), "gen_counter_0")

    def allowed(self, t_s: float) -> bool:
        return not self.died and self.allowed_t is not None and t_s >= self.allowed_t

    def reset(self) -> None:
        self.allowed_t, self.died, self.why = None, False, ""
        self.moments.clear()
        self.counter.clear()


# =========================================================================== where
def exterior_mask(occ: Occupancy, pad: int) -> NDArray[np.bool_]:
    """Cells of the occupancy grid padded by ``pad`` that lie OUTSIDE the map: blocked cells connected to the
    padded border (4-connectivity). Blocked cells enclosed by walkable space are structures inside the map."""
    import cv2

    blocked = np.ones((occ.rows + 2 * pad, occ.cols + 2 * pad), dtype=np.uint8)
    blocked[pad : pad + occ.rows, pad : pad + occ.cols] = ~occ.walkable
    _n, labels = cv2.connectedComponents(blocked, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border > 0]
    return np.isin(labels, border) & (blocked > 0)


_EXIT_CACHE: list[tuple[Occupancy, int, float, NDArray[np.float32]]] = []


def exit_outside_field(occ: Occupancy, pad: int, out_flat: NDArray[np.float32],
                       tail_m: float = EXIT_TAIL_M) -> NDArray[np.float32]:  # fmt: skip
    """The padded distance-outside field (``global_match._padded_outside``) as the exit tail sees it: past the
    OUTER wall the first ``tail_m`` are free (cost starts beyond them); inside structures nothing changes."""
    for o, p, tm, f in _EXIT_CACHE:
        if o is occ and p == pad and tm == tail_m:
            return f
    ext = exterior_mask(occ, pad).ravel()
    f = np.where(ext, np.maximum(out_flat - np.float32(tail_m), np.float32(0.0)), out_flat).astype(np.float32)
    _EXIT_CACHE.insert(0, (occ, pad, tail_m, f))
    del _EXIT_CACHE[4:]
    return f


class ExitOccupancy:
    """Live: the walkable test with the exit tail - walkable cells, plus cells past the outer wall within
    ``tail_m`` of the walkable area (the escape). Covers the map grid padded by ``tail_m``."""

    def __init__(self, occ: Occupancy, tail_m: float = EXIT_TAIL_M) -> None:
        import cv2

        self.occ = occ
        self.res = occ.res
        self.pad = int(np.ceil(tail_m / occ.res)) + 1
        ext = exterior_mask(occ, self.pad)
        blocked = np.ones((occ.rows + 2 * self.pad, occ.cols + 2 * self.pad), dtype=np.uint8)
        blocked[self.pad : self.pad + occ.rows, self.pad : self.pad + occ.cols] = ~occ.walkable
        d = cv2.distanceTransform(blocked, cv2.DIST_L2, 5).astype(np.float32) * np.float32(occ.res)
        self.free = (blocked == 0) | (ext & (d <= np.float32(tail_m)))
        self.ext = ext
        self.d_out = d

    def _idx(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64],
                                                                            NDArray[np.bool_]]:  # fmt: skip
        ix = np.floor(x / self.res).astype(np.int64) + self.pad
        iy = np.floor(y / self.res).astype(np.int64) + self.pad
        valid = (ix >= 0) & (iy >= 0) & (ix < self.free.shape[1]) & (iy < self.free.shape[0])
        return ix, iy, valid

    def is_walkable(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.bool_]:
        ix, iy, valid = self._idx(x, y)
        out = np.zeros(np.shape(x), dtype=bool)
        out[valid] = self.free[iy[valid], ix[valid]]
        return out

    def outside_by(self, x: float, y: float) -> float | None:
        """Metres past the OUTER wall of a point (None: inside the map or inside a structure; inf: off the
        padded grid)."""
        ix, iy, valid = self._idx(np.array([x]), np.array([y]))
        if not bool(valid[0]):
            return float("inf")
        if not bool(self.ext[iy[0], ix[0]]):
            return None
        return float(self.d_out[iy[0], ix[0]])
