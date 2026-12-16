"""Whose camera is it? Mouse counts that are NOT a heading (round 7, measured by lane m12/camera).

docs/research/2026-12-15/1_camera_and_falls.md A1: while HOOKED the camera is clamped - the picture follows the
mouse with a median ratio 0.10 (healthy 0.84), and single hooks counted 100-400 deg of turn with 1-100 deg of
picture turn in no consistent direction. So the counts made while hooked are dropped from the heading, live AND
offline, through ``drop_clamped`` (the one rule; ``CameraCounts`` is its incremental form, ``camera_counts`` the
vectorised one; a test pins that they agree). Downed: the player's camera (ratio 0.80) - counts stay. Carried:
the killer's camera - the heading is lost there anyway (``CARRY_LOSES_HEADING``), the counts are kept.

The carry radius: the camera holds still ~2 s after the carried reading (the lift; 4-5 pickups, an ASSUMPTION),
and the hook cut comes 1.34 s (1.0-1.7, 14 held-out hooks) before the hooked reading. The killer walks only in
between: ``carry_radius``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..core.events import PlayerStatus

CLAMPED_STATUSES = frozenset({PlayerStatus.HOOKED})  # counts made in these are not a heading
# The switches (docs/LOCALIZATION.md "Round 7"): live (Localizer._snap) and offline (track.integrate: route_m, the
# batch alignment, the Routes page) are decided separately - live a wrong count can earn a wrong dot, offline it
# only turns the rest of the route.
DROP_CLAMPED_LIVE = False
DROP_CLAMPED_OFFLINE = False
MEASURED_CARRY_RADIUS = False  # carry radius without the lift / hook animation (``carry_radius``)
CARRY_LIFT_S = 2.0  # ASSUMPTION (n = 4-5 pickups): the killer stands still this long after the carried reading
HOOK_CUT_S = 1.34  # measured (14 held-out hooks, 1.0-1.7 s): the hook animation starts this long before the reading


def drop_clamped(prev_raw: int, raw: int, prev_eff: int, clamped: bool) -> int:
    """One step of the rule: the counts that arrived since the previous sample are added to the heading
    counts unless the camera was clamped over that step."""
    return prev_eff if clamped else prev_eff + (raw - prev_raw)


def camera_counts(raw: NDArray[np.integer] | NDArray[np.floating], clamped: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Vectorised ``drop_clamped``: cumulative heading counts from cumulative raw counts. The step from sample
    i-1 to i is charged to the status AT ITS END, ``clamped[i]`` - as the live form must (``Localizer._snap``
    knows only the status of the moment it reads the counts); review 11 found the two one step apart."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.size < 2:
        return raw.copy()
    inc = np.diff(raw)
    inc = np.where(np.asarray(clamped, dtype=bool)[1 : inc.size + 1], 0.0, inc)
    return np.concatenate([[raw[0]], raw[0] + np.cumsum(inc)])


class CameraCounts:
    """Live form: feed the raw cumulative counts and whether the camera is clamped NOW; returns heading counts."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, raw: int = 0) -> None:
        self._raw = int(raw)
        self._eff = int(raw)
        self.dropped = 0  # counts dropped so far this trial (diagnostics)

    def update(self, raw: int, clamped: bool) -> int:
        eff = drop_clamped(self._raw, int(raw), self._eff, clamped)
        if clamped:
            self.dropped += abs(int(raw) - self._raw)
        self._raw, self._eff = int(raw), eff
        return eff


def is_clamped(status: PlayerStatus | str | None) -> bool:
    """Is the camera clamped in this status (the counts made in it are no heading)? Pure: the callers check the
    switch of their side (``DROP_CLAMPED_LIVE`` / ``DROP_CLAMPED_OFFLINE``)."""
    if status is None:
        return False
    try:
        return PlayerStatus(status) in CLAMPED_STATUSES
    except ValueError:
        return False


def lift_s() -> float:
    """Seconds after the carried reading in which the killer has not walked yet (0 with the switch off)."""
    return CARRY_LIFT_S if MEASURED_CARRY_RADIUS else 0.0


def carry_radius(carried_mps: float, seconds: float, *, ended_on_hook: bool) -> float:
    """How far the killer can have walked with the player: not during the lift (``CARRY_LIFT_S``), nor in the
    hook animation before the hooked reading (``HOOK_CUT_S``, only when the carry ended on a hook)."""
    still = lift_s() + (HOOK_CUT_S if ended_on_hook and MEASURED_CARRY_RADIUS else 0.0)
    return float(carried_mps) * max(0.0, float(seconds) - still)
