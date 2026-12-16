"""Durable, re-integrable routes: the raw material for learning maps from play.

A trial's route is stored as INPUT, not as positions: sampled cumulative yaw counts and a key
bitmask at a fixed rate. Positions are a function of the calibration (deg/count, speeds), so when
the mouse-yaw learner improves, every stored trial is simply re-integrated (``integrate``) - nothing
has to be re-recorded. Integration uses exactly the localizer's motion model (motion_model.py).

Trial frame: origin = where the player stood at the trial start, heading 0 = the camera direction at
the trial start (yaw counts are relative to the start), +x right, +y down, clockwise headings.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..core.events import PlayerStatus
from . import camera_owner
from .camera_owner import camera_counts, carry_radius, is_clamped
from .input_trace import InputTrace
from .motion_model import SurvivorSpeeds

I64 = NDArray[np.int64]
F64 = NDArray[np.float64]

K_FWD, K_BACK, K_LEFT, K_RIGHT, K_SPRINT, K_CROUCH, K_M1, K_CONTROL = (1 << i for i in range(8))
TRACK_HZ = 20.0
STOP_MIN_S = 2.0
STUCK_GATE = 0.35  # particle_filter.MOVING_GATE: below this translating probability nobody moves
INTERACT_M1_FRAC = 0.6  # a stop with interact held most of the time looks like an interaction


@dataclass
class TrackSamples:
    t_ms: I64  # ms since the trial start
    yaw: I64  # cumulative yaw counts since the trial start
    keys: I64  # bitmask (K_*)
    # recorded optical-flow translating probability x 100 (uint8), None when the session had none
    tp: NDArray[np.uint8] | None = None

    def to_json(self) -> dict[str, str]:
        """Compact form: base64 little-endian int32 columns (t_ms and yaw delta-encoded), uint8 keys
        (and uint8 ``tp`` when present)."""

        def b64(a: NDArray[np.generic]) -> str:
            return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")

        out = {
            "enc": "b64-delta-v1",
            "t_ms": b64(np.diff(self.t_ms, prepend=0).astype("<i4")),
            "yaw": b64(np.diff(self.yaw, prepend=0).astype("<i4")),
            "keys": b64(self.keys.astype(np.uint8)),
        }
        if self.tp is not None:
            out["tp"] = b64(np.asarray(self.tp, dtype=np.uint8))
        return out

    @classmethod
    def from_json(cls, d: dict[str, object]) -> TrackSamples:
        if d.get("enc") == "b64-delta-v1":

            def unb64(s: object, dt: str) -> NDArray[np.generic]:
                return np.frombuffer(base64.b64decode(str(s)), dtype=dt)

            return cls(
                np.cumsum(unb64(d["t_ms"], "<i4").astype(np.int64)),
                np.cumsum(unb64(d["yaw"], "<i4").astype(np.int64)),
                unb64(d["keys"], "u1").astype(np.int64),
                unb64(d["tp"], "u1").copy() if d.get("tp") else None,
            )
        return cls(
            np.asarray(d["t_ms"], np.int64), np.asarray(d["yaw"], np.int64), np.asarray(d["keys"], np.int64)
        )  # plain lists


def sample_trace(trace: InputTrace, start_ns: int, end_ns: int, hz: float = TRACK_HZ) -> TrackSamples:
    """Sample-and-hold the input state at ``hz`` over [start, end]; yaw relative to the start."""
    step = int(1e9 / hz)
    ts = np.arange(start_ns, end_ns + 1, step, dtype=np.int64)
    i = trace.index_at(ts)
    ok = i >= 0
    ii = np.clip(i, 0, None)

    def col(a: NDArray[np.bool_]) -> I64:
        return np.where(ok, a[ii], False).astype(np.int64)

    keys = (
        col(trace.forward) * K_FWD
        | col(trace.back) * K_BACK
        | col(trace.left) * K_LEFT
        | col(trace.right) * K_RIGHT
        | col(trace.sprint) * K_SPRINT
        | col(trace.crouch) * K_CROUCH
        | col(trace.m1) * K_M1
        | np.where(ok, trace.control[ii], True).astype(np.int64) * K_CONTROL
    )
    y0 = float(trace.yaw_at(np.array([start_ns]))[0])
    yaw = (trace.yaw_at(ts) - y0).astype(np.int64)
    return TrackSamples(((ts - start_ns) // 1_000_000).astype(np.int64), yaw, keys)


@dataclass
class Carry:
    """The killer carried the player: the route frame does not follow (direction unknown)."""

    i0: int  # first sample of the carry
    i1: int  # first sample after it (the player is on their own feet / on a hook again)
    seconds: float
    on_hook: bool = False  # the carry ended on a hook (the hook animation does not move the player either)

    def radius_m(self, speeds: SurvivorSpeeds | None = None) -> float:
        """Farthest the carry can have moved the player: killer carry speed x the time the killer walked
        (``camera_owner.carry_radius``: not the lift, not the hook animation)."""
        return carry_radius((speeds or SurvivorSpeeds()).carried, self.seconds, ended_on_hook=self.on_hook)


@dataclass
class HeadingBreak:
    """Round 6: the camera was NOT the player's over samples [i0, i1) (downed / carried / hooked: the killer
    turns the camera while the counts are zero - the heading audit's +139 / +165 deg across Azarov's carries).
    The dead-reckoned heading after the break has no known relation to the one before: the route is two
    pieces joined by a FREE rotation, and the position moved by up to ``radius_m`` more than the route says
    (route motion inside the break went in an unknown direction). A carry inside the break keeps its own
    ``Carry`` diffusion; ``radius_m`` is only the route length walked / crawled inside the break."""

    i0: int
    i1: int
    radius_m: float = 0.0


@dataclass
class Route:
    t_s: F64
    x: F64
    y: F64
    length: F64  # cumulative path length (m)
    moving: NDArray[np.bool_]
    gait: list[str]
    carries: list[Carry] = field(default_factory=list)
    breaks: list[HeadingBreak] = field(default_factory=list)


def heading_breaks(t_s: F64, length: F64, foreign: list[tuple[float, float]] | None) -> list[HeadingBreak]:
    """``foreign``: trial-time intervals (s) in which the camera may not be the player's (e.g.
    ``mouse_yaw.foreign_camera_intervals``, converted to trial seconds). Intervals that overlap are merged;
    an interval that ends before the first sample or starts after the last is dropped, and one that covers
    the first sample breaks nothing (the start heading is free anyway)."""
    n = len(t_s)
    out: list[HeadingBreak] = []
    if not foreign or n < 2:
        return out
    for a, b in sorted((float(a), float(b)) for a, b in foreign if b > a):
        i0 = int(np.searchsorted(t_s, a, side="left"))
        i1 = int(np.searchsorted(t_s, b, side="right"))
        i0, i1 = max(i0, 0), min(i1, n - 1)
        if i0 <= 0 or i1 <= i0:
            continue  # before the route starts, or covering its start: psi is unknown there anyway
        if out and i0 <= out[-1].i1:
            i0 = out[-1].i0
            out.pop()
        out.append(HeadingBreak(i0, i1, float(length[i1] - length[i0])))
    return out


# status codes per sample (vectorised integrate)
ST_FREE, ST_LOCKED, ST_CARRIED, ST_DOWNED = 0, 1, 2, 3
_STATUS_CODE = {
    PlayerStatus.HOOKED: ST_LOCKED,
    PlayerStatus.IN_LOCKER: ST_LOCKED,
    PlayerStatus.DEAD: ST_LOCKED,
    PlayerStatus.ESCAPED: ST_LOCKED,
    PlayerStatus.CARRIED: ST_CARRIED,
    PlayerStatus.DOWNED: ST_DOWNED,
}


def status_series(t_s: F64, changes: list[tuple[float, str]] | None) -> NDArray[np.int8]:
    """Per-sample status code from status changes ``[(t_s, status value), ...]`` (sample-and-hold;
    unknown values count as free). Same mapping as motion_model.command_from_input."""
    out = np.zeros(len(t_s), dtype=np.int8)
    if not changes:
        return out
    ch = sorted((float(t), str(s)) for t, s in changes)
    times = np.array([t for t, _ in ch])
    codes = np.array([_STATUS_CODE.get(_status(s), ST_FREE) for _, s in ch], dtype=np.int8)
    idx = np.searchsorted(times, t_s, side="right") - 1
    ok = idx >= 0
    out[ok] = codes[idx[ok]]
    return out


def hooked_series(t_s: F64, changes: list[tuple[float, str]] | None) -> NDArray[np.bool_]:
    """Per sample: is the camera clamped (``camera_owner.CLAMPED_STATUSES``), sample-and-hold like
    ``status_series``."""
    out = np.zeros(len(t_s), dtype=bool)
    if not changes:
        return out
    ch = sorted((float(t), str(s)) for t, s in changes)
    times = np.array([t for t, _ in ch])
    flags = np.array([is_clamped(_status(s)) for _, s in ch], dtype=bool)
    idx = np.searchsorted(times, t_s, side="right") - 1
    ok = idx >= 0
    out[ok] = flags[idx[ok]]
    return out


def _status(value: str) -> PlayerStatus:
    try:
        return PlayerStatus(value)
    except ValueError:
        return PlayerStatus.UNKNOWN


def integrate(
    tr: TrackSamples,
    deg_per_count: float,
    speeds: SurvivorSpeeds | None = None,
    *,
    locked: NDArray[np.bool_] | None = None,
    speed_scale: float = 1.0,
    statuses: list[tuple[float, str]] | None = None,
    foreign: list[tuple[float, float]] | None = None,
) -> Route:
    """Dead-reckon the route (same model as the live localizer, vectorised). ``locked`` marks samples
    where the character cannot move (interacting ...); ``statuses`` are the player's own HUD status
    changes ``[(t_s, "carried"|"hooked"|"downed"|...)]``: hooked/dead lock, downed crawls, carried
    moves the player by an unknown amount (no route motion; reported in ``Route.carries``).
    ``foreign``: trial-time intervals (s) in which the camera was not the player's -> ``Route.breaks``
    (consumers that know them, batch_align, join the pieces with a free rotation)."""
    sp = speeds or SurvivorSpeeds()
    n = len(tr.t_ms)
    t_s = tr.t_ms / 1000.0
    if n < 2:
        z = np.zeros(n)
        return Route(t_s, z, z.copy(), z.copy(), np.zeros(n, dtype=bool), ["idle"] * n)
    k = tr.keys[:-1]
    dt = np.clip(np.diff(tr.t_ms) / 1000.0, 0.0, 0.25)
    ctl = (k & K_CONTROL) != 0
    fy = ((k & K_FWD) != 0).astype(np.float64) - ((k & K_BACK) != 0)
    rx = ((k & K_RIGHT) != 0).astype(np.float64) - ((k & K_LEFT) != 0)
    has_intent = ctl & ((fy != 0.0) | (rx != 0.0))
    intent = np.degrees(np.arctan2(rx, fy)) % 360.0
    st = status_series(t_s[:-1], statuses)
    lock = st == ST_LOCKED
    if locked is not None:
        lock = lock | np.asarray(locked[:-1], dtype=bool)
    carried = (st == ST_CARRIED) & ~lock
    crouch = (k & K_CROUCH) != 0
    sprint = (k & K_SPRINT) != 0
    speed = np.where(crouch, sp.crouch, np.where(sprint, sp.run, sp.walk))
    speed = np.where(st == ST_DOWNED, 0.5 * (sp.crawl + sp.crawl_eventual), speed)
    moving = has_intent & ~lock & ~carried
    if tr.tp is not None and len(tr.tp) == n:  # the picture said "not translating": stuck, no motion
        moving &= tr.tp[:-1] >= int(round(100 * STUCK_GATE))
    hooked = hooked_series(t_s, statuses)
    clamp = hooked if camera_owner.DROP_CLAMPED_OFFLINE else np.zeros_like(hooked)
    yaw = camera_counts(tr.yaw, clamp) if clamp.any() else tr.yaw  # counts made while hooked are no heading
    h = np.radians(yaw[:-1] * deg_per_count + intent)
    d = np.where(moving, speed * speed_scale * dt, 0.0)
    x = np.concatenate([[0.0], np.cumsum(np.sin(h) * d)])
    y = np.concatenate([[0.0], -np.cumsum(np.cos(h) * d)])
    length = np.concatenate([[0.0], np.cumsum(d)])
    gait_code = np.where(
        lock,
        "locked",
        np.where(
            carried,
            "carried",
            np.where(
                ~has_intent,
                "idle",
                np.where(st == ST_DOWNED, "crawl", np.where(crouch, "crouch", np.where(sprint, "run", "walk"))),
            ),
        ),
    )
    gait = [*gait_code.tolist(), "idle"]
    carries: list[Carry] = []
    c = np.concatenate([[False], carried, [False]]).astype(np.int8)
    edges = np.diff(c)
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        carries.append(Carry(int(a), int(b), float(t_s[min(b, n - 1)] - t_s[a]), bool(hooked[min(b, n - 1)])))
    breaks = heading_breaks(t_s, length, foreign)
    return Route(t_s, x, y, length, np.concatenate([moving, [False]]), gait, carries, breaks)


def thin_route(xy: F64, min_step_m: float = 1.0, max_points: int = 800) -> F64:
    """Display polyline: drop samples closer than ``min_step_m`` to the last kept one (keeps the
    endpoints), then decimate evenly to ``max_points``."""
    if len(xy) <= 2:
        return xy.copy()
    keep = [0]
    last = xy[0]
    for i in range(1, len(xy) - 1):
        if math.hypot(xy[i, 0] - last[0], xy[i, 1] - last[1]) >= min_step_m:
            keep.append(i)
            last = xy[i]
    keep.append(len(xy) - 1)
    out = xy[keep]
    if len(out) > max_points:
        out = out[np.unique(np.linspace(0, len(out) - 1, max_points).round().astype(int))]
    return out


@dataclass(frozen=True, slots=True)
class Stop:
    t0_s: float
    t1_s: float
    m1_frac: float  # fraction of the stop with interact held
    i0: int  # sample index where the stop starts

    @property
    def duration_s(self) -> float:
        return self.t1_s - self.t0_s

    @property
    def looks_like_interaction(self) -> bool:
        return self.m1_frac >= INTERACT_M1_FRAC


def find_stops(tr: TrackSamples, min_s: float = STOP_MIN_S) -> list[Stop]:
    """Periods of at least ``min_s`` with no movement key held (input-only evidence)."""
    mv = (tr.keys & (K_FWD | K_BACK | K_LEFT | K_RIGHT)) != 0
    ctl = (tr.keys & K_CONTROL) != 0
    still = ~mv & ctl
    m1 = (tr.keys & K_M1) != 0
    out: list[Stop] = []
    n = len(still)
    i = 0
    while i < n:
        if not still[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and still[j + 1]:
            j += 1
        t0, t1 = tr.t_ms[i] / 1000.0, tr.t_ms[j] / 1000.0
        if t1 - t0 >= min_s:
            out.append(Stop(float(t0), float(t1), float(np.mean(m1[i : j + 1])), int(i)))
        i = j + 1
    return out
