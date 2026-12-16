"""How far, and which way, did the killer carry the player? (lane m16/carry, docs/research/2026-12-16/carry.md)

MEASURED on the owner's recordings (101 carries in 40 sessions, both machines) with two-view geometry of the stored
picture (RootSIFT, essential matrix with the game's FOV as intrinsics; the centre column where the own character
and the carrier stand is never looked at - nothing about the killer is detected, stored or reported):

* The HEADING is not lost in a carry. The game keeps the camera's direction from the player's mouse counts - also
  while carried and while hooked, when the view itself is scripted or clamped - and the view returns to it after the
  unhook: across carry + hook + unhook the picture's turn equals the SUM OF ALL COUNTS (mod 360) within 1.5 deg
  (median, 9 of 10 well-matched cases within 4 deg; 11 of 19 cases with >= 20 deg counted while hooked within 10 deg,
  0 of 19 when the hooked counts are dropped). So dead reckoning must keep integrating the hooked counts
  (``camera_owner.DROP_CLAMPED_* = False``) and a carry keeps the counted heading, with ``HEADING_SIGMA_DEG``.
* What a carry loses is POSITION: the killer walks and the route stands still. The picture reads the walk: the
  direction of travel relative to the camera at every frame pair in which the camera translates; with the killer's
  carry speed for that time it is the carry vector in the counted heading's frame. On 6 trials with a picture-
  confirmed revisit across a carry it shrank the revisit error in 5 (32 -> 8, 18 -> 14, 61 -> 51, 84 -> 32,
  21 -> 1 m; one 24 -> 44 m).
* Without the picture only the time is known: the straight distance is 1.5 m/s x the walkable time (median), 2.9
  m/s at the 95th percentile, in a nearly free direction.

Frames: the displacement is in the frame of the player's dead-reckoned camera heading at the pickup: +x to the right
of it, -y ahead (a map turned so that the heading points up; route conventions, +y down). ``dheading`` is the turn
to add to the counted heading after the carry (0: the counts are kept).

Pure functions, no I/O. NOT wired (``CARRY_MOTION_ENABLED``): the solver / localizer lanes decide.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CARRY_MOTION_ENABLED = False  # nothing in the app calls this yet (lead: needs a bench row before it steers anything)

# READ: deadbydaylight.wiki.gg/wiki/Movement_Speeds (2026-12-16): "Whenever any Killer is in the Carrying state, their
# Movement Speed is set to a new value of 3.68 m/s" (92 %); no killer differs. Agitation tier III: 4.3424 m/s.
CARRIED_MPS = 3.68
CARRIED_MPS_MAX = 4.3424  # Agitation III - the fastest documented carry: the hard bound
# MEASURED (this lane): after a DOWN the killer lifts the player first - the camera starts to translate 1.53 s after
# the carried reading (median, IQR 0.80-1.84, n 85); after a GRAB (healthy / injured -> carried) at once (n 16).
LIFT_S = 1.5
# MEASURED (m12/camera, by eye, 14 held-out hooks): the hook animation starts 1.34 s (1.0-1.7) before the hooked
# reading. (This lane's cruder cut rule: -2.47 s median, IQR -2.95..-1.08, n 71 of 81.)
HOOK_CUT_S = 1.34
# MEASURED: straight distance pickup -> end per walkable second (101 carries; development half: median 1.64, p95
# 2.91 m/s; held-out half: 2.91 m/s covers 98 %, the median 63 %).
TYPICAL_MPS = 1.5
P95_MPS = 2.9
# MEASURED: the camera translates in 77 % of the walkable time (IQR 66-87 %); straight / path 0.60 (IQR 0.42-0.74).
PATH_SHARE = 0.77
# MEASURED: uncounted camera turn over a carry body, |net| median 8.9 deg (IQR 2.9-18.5, p90 30): as a robust sigma
# 13 deg (median / 0.6745); the hook part adds ~4 deg (well-matched cases). Real or the estimate's error in carry views
# (own camera, no counts: 1.3 deg per window) - kept as uncertainty, never applied.
HEADING_SIGMA_DEG = 14.0
TRAVEL_SIGMA_DEG = 6.0  # direction of travel per frame pair (own camera, W held: IQR -4.9..+4.1 deg, n 5119)
SPEED_REL_SIGMA = 0.10  # Agitation (+6..18 %), killer slowing at a door / pallet, the moving test
SIGMA_FLOOR_M = 2.0  # position sigma that no carry goes below
MIN_MEASURED_SHARE = 0.6  # less of the carry than this seen in the picture: no picture estimate


@dataclass(frozen=True, slots=True)
class CarryPair:
    """One frame pair inside the carry, as the picture saw it."""

    dt: float  # seconds
    counted_deg: float = 0.0  # counted mouse turn over the pair (deg per count x counts), + = right
    yaw_deg: float | None = None  # picture yaw of the camera over the pair (None: not measured)
    travel_deg: float | None = None  # direction of travel relative to the camera (0 = ahead, + = right)
    moving: bool | None = None  # the camera translates (None: not measured)


@dataclass(frozen=True, slots=True)
class CarryEstimate:
    dx: float  # metres, to the right of the pickup heading
    dy: float  # metres, + = behind (route frame: -y is ahead)
    dheading: float  # degrees to add to the counted heading after the carry (always 0: the counts are kept)
    cov: tuple[tuple[float, float, float], ...]  # 3x3 over (dx, dy, dheading) in m, m, deg
    limit_m: float  # farthest the killer can have walked (Agitation III speed x walkable time)
    soft_limit_m: float  # 95 % of carries end within this straight distance
    path_m: float  # estimated path length
    measured: float  # share of the carry the picture measured (0 = time only)
    uncounted_deg: float  # diagnostics: camera turn the picture saw beyond the counts (not applied)
    source: str  # "picture" | "time"


def walkable_s(carried_s: float, *, ended_on_hook: bool, after_down: bool = True) -> float:
    """Seconds in which the killer can walk: not the lift (after a down), not the hook animation."""
    lift = LIFT_S if after_down else 0.0
    return max(0.0, float(carried_s) - lift - (HOOK_CUT_S if ended_on_hook else 0.0))


def limit_m(
    carried_s: float, *, ended_on_hook: bool, after_down: bool = True, speed_mps: float = CARRIED_MPS_MAX
) -> float:
    """The hard bound: no carry ends farther from its pickup (straight line) than this."""
    return float(speed_mps) * walkable_s(carried_s, ended_on_hook=ended_on_hook, after_down=after_down)


def soft_limit_m(carried_s: float, *, ended_on_hook: bool, after_down: bool = True) -> float:
    """95 % of the measured carries end within this straight distance of their pickup."""
    return P95_MPS * walkable_s(carried_s, ended_on_hook=ended_on_hook, after_down=after_down)


def _free(carried_s: float, ended_on_hook: bool, after_down: bool) -> CarryEstimate:
    """Time only: a ring of the typical straight distance in a free direction, as a centred Gaussian."""
    w = walkable_s(carried_s, ended_on_hook=ended_on_hook, after_down=after_down)
    r = TYPICAL_MPS * w
    var = 0.5 * r * r + SIGMA_FLOOR_M**2  # held out: 1 sigma covers 45 %, 2 sigma 100 % (Gaussian 39 / 86 %)
    cov = ((var, 0.0, 0.0), (0.0, var, 0.0), (0.0, 0.0, HEADING_SIGMA_DEG**2))
    return CarryEstimate(
        0.0, 0.0, 0.0, cov,
        limit_m(carried_s, ended_on_hook=ended_on_hook, after_down=after_down),
        soft_limit_m(carried_s, ended_on_hook=ended_on_hook, after_down=after_down),
        CARRIED_MPS * PATH_SHARE * w, 0.0, 0.0, "time",
    )  # fmt: skip


def carry_estimate(
    pairs: Sequence[CarryPair] | None,
    *,
    carried_s: float,
    ended_on_hook: bool,
    after_down: bool = True,
    speed_mps: float = CARRIED_MPS,
) -> CarryEstimate:
    """The carry vector in the frame of the counted camera heading at the pickup, its covariance and the limits.

    ``pairs``: the frame pairs from the carried reading to the end of the walk (the hook cut, ``HOOK_CUT_S`` before
    the hooked reading, or the end reading), in order. The camera's direction is the COUNTED one (the picture's own
    yaw is reported, not used: on the revisits the counted heading was as good or better). With less than
    ``MIN_MEASURED_SHARE`` of the time measured the answer is the time-only one."""
    if not pairs:
        return _free(carried_s, ended_on_hook, after_down)
    total = sum(max(0.0, p.dt) for p in pairs)
    seen = sum(max(0.0, p.dt) for p in pairs if p.yaw_deg is not None and p.moving is not None)
    if total <= 0.0 or seen / total < MIN_MEASURED_SHARE:
        return _free(carried_s, ended_on_hook, after_down)
    psi = 0.0  # counted camera heading relative to the pickup heading
    x = y = path = var_x = var_y = uncounted = 0.0
    for p in pairs:
        dt = max(0.0, p.dt)
        if p.yaw_deg is not None:
            uncounted += p.yaw_deg - p.counted_deg
        psi += p.counted_deg
        if p.moving and p.travel_deg is not None:
            d = speed_mps * dt
            a = math.radians(psi + p.travel_deg)
            x += d * math.sin(a)
            y -= d * math.cos(a)
            path += d
            s2 = (d * math.radians(TRAVEL_SIGMA_DEG)) ** 2  # across the step
            var_x += s2 * math.cos(a) ** 2
            var_y += s2 * math.sin(a) ** 2
    missing = (total - seen) * (path / max(seen, 1e-9))  # unseen time walks like the seen time, direction unknown
    lim = limit_m(carried_s, ended_on_hook=ended_on_hook, after_down=after_down)
    straight = math.hypot(x, y)
    if straight > lim:  # never beyond the hard bound
        x, y = (x * lim / straight, y * lim / straight) if straight > 0.0 else (0.0, 0.0)
    # speed scales the vector along itself; a heading error turns it (sigma across ~ |v| * sigma / sqrt(3): the
    # error grows over the walk)
    turn = math.radians(HEADING_SIGMA_DEG) / math.sqrt(3.0)
    vx = var_x + (SPEED_REL_SIGMA * x) ** 2 + (turn * y) ** 2 + 0.5 * missing**2 + SIGMA_FLOOR_M**2
    vy = var_y + (SPEED_REL_SIGMA * y) ** 2 + (turn * x) ** 2 + 0.5 * missing**2 + SIGMA_FLOOR_M**2
    cxy = (SPEED_REL_SIGMA**2 - turn**2) * x * y
    cov = ((vx, cxy, 0.0), (cxy, vy, 0.0), (0.0, 0.0, HEADING_SIGMA_DEG**2))
    return CarryEstimate(
        x, y, 0.0, cov, lim, soft_limit_m(carried_s, ended_on_hook=ended_on_hook, after_down=after_down),
        path + missing, seen / total, uncounted, "picture",
    )  # fmt: skip


def to_route_frame(est: CarryEstimate, heading_deg: float) -> tuple[float, float, np.ndarray]:
    """The carry vector and its 2x2 position covariance in route / map metres, given the dead-reckoned camera
    heading at the pickup (degrees clockwise from up)."""
    h = math.radians(heading_deg)
    c, s = math.cos(h), math.sin(h)
    rot = np.array([[c, -s], [s, c]])
    v = rot @ np.array([est.dx, est.dy])
    cov = np.array([[est.cov[0][0], est.cov[0][1]], [est.cov[1][0], est.cov[1][1]]])
    return float(v[0]), float(v[1]), rot @ cov @ rot.T
