"""The exit tail: an escape walks THROUGH the outer wall (round 7, the owner, 2026-12-15).

When a survivor escapes, the end of the route lies past the map's outer wall - the exit gate's passage and the
walk out of it. Without this the localizer refuses such a pose (``OFFMAP_SNAP_M``), and the outline term treats
the outer wall as a hard wall for the whole route, so at the end the TRUE placement pays for the escape and a
wrong one that keeps the end inside the map wins.

Rules (the same semantics as ``ui/playback.py`` ``exit_from`` / ``placement_check(leave_from=)``):
- leaving is allowed only from the first moment the exit gates had power, an exit gate was opened, or the
  player was at an exit gate (a perceived exit-gate interaction / stop, an F10) - never in a trial the player
  died in (``PlayerStatus.DEAD``: there is no way out then);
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


# =========================================================================== when
def exit_from_t(times: Iterable[float], died: bool) -> float | None:
    """The first moment an escape may begin, from the times of the exit moments (gates powered, a gate
    opened, the player at a gate); None = never (none of them, or the player died in this trial)."""
    if died:
        return None
    ts = [float(t) for t in times]
    return min(ts) if ts else None


def exit_from_ticks(ticks: Iterable[dict[str, Any]], statuses: Iterable[tuple[float, str]]) -> float | None:
    """``exit_from_t`` over the Routes page's inputs: tick dicts (``t``, ``kind``) and (t, status) pairs."""
    died = any(str(st) == "dead" for _t, st in statuses)
    return exit_from_t((float(k["t"]) for k in ticks if k.get("kind") in EXIT_TICK_KINDS), died)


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
    """Live: when may the player leave through the outer wall? Fed by the localizer's bus handlers."""

    allowed_t: float | None = None
    died: bool = False
    why: str = ""
    _seen: list[str] = field(default_factory=list)

    def note(self, t_s: float, why: str) -> None:
        """An exit moment (``EXIT_TICK_KINDS`` or the generator counter at 0) at trial time ``t_s``."""
        if why not in self._seen:
            self._seen.append(why)
        if self.allowed_t is None or t_s < self.allowed_t:
            self.allowed_t, self.why = float(t_s), why

    def note_died(self) -> None:
        self.died = True

    def allowed(self, t_s: float) -> bool:
        return not self.died and self.allowed_t is not None and t_s >= self.allowed_t

    def reset(self) -> None:
        self.allowed_t, self.died, self.why = None, False, ""
        self._seen.clear()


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
