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
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.events import PlayerStatus
from ..input.input_state import InputSnapshot
from .input_trace import InputTrace
from .motion_model import Gait, SurvivorSpeeds, command_from_input

I64 = NDArray[np.int64]
F64 = NDArray[np.float64]

K_FWD, K_BACK, K_LEFT, K_RIGHT, K_SPRINT, K_CROUCH, K_M1, K_CONTROL = (1 << i for i in range(8))
TRACK_HZ = 20.0
STOP_MIN_S = 2.0
INTERACT_M1_FRAC = 0.6  # a stop with interact held most of the time looks like an interaction


@dataclass
class TrackSamples:
    t_ms: I64  # ms since the trial start
    yaw: I64  # cumulative yaw counts since the trial start
    keys: I64  # bitmask (K_*)

    def to_json(self) -> dict[str, str]:
        """Compact form: base64 little-endian int32 columns (t_ms and yaw delta-encoded), uint8 keys."""

        def b64(a: NDArray[np.generic]) -> str:
            return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")

        return {
            "enc": "b64-delta-v1",
            "t_ms": b64(np.diff(self.t_ms, prepend=0).astype("<i4")),
            "yaw": b64(np.diff(self.yaw, prepend=0).astype("<i4")),
            "keys": b64(self.keys.astype(np.uint8)),
        }

    @classmethod
    def from_json(cls, d: dict[str, object]) -> TrackSamples:
        if d.get("enc") == "b64-delta-v1":

            def unb64(s: object, dt: str) -> NDArray[np.generic]:
                return np.frombuffer(base64.b64decode(str(s)), dtype=dt)

            return cls(
                np.cumsum(unb64(d["t_ms"], "<i4").astype(np.int64)),
                np.cumsum(unb64(d["yaw"], "<i4").astype(np.int64)),
                unb64(d["keys"], "u1").astype(np.int64),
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
class Route:
    t_s: F64
    x: F64
    y: F64
    length: F64  # cumulative path length (m)
    moving: NDArray[np.bool_]
    gait: list[str]


def integrate(
    tr: TrackSamples,
    deg_per_count: float,
    speeds: SurvivorSpeeds | None = None,
    *,
    locked: NDArray[np.bool_] | None = None,
    speed_scale: float = 1.0,
) -> Route:
    """Dead-reckon the route (same model as the live localizer). ``locked`` marks samples where the
    character cannot move (interacting, hooked ...) when evidence for that exists."""
    sp = speeds or SurvivorSpeeds()
    n = len(tr.t_ms)
    x = np.zeros(n)
    y = np.zeros(n)
    length = np.zeros(n)
    moving = np.zeros(n, dtype=bool)
    gait = ["idle"] * n
    cx = cy = cl = 0.0
    for i in range(1, n):
        k = int(tr.keys[i - 1])
        dt = min(max((tr.t_ms[i] - tr.t_ms[i - 1]) / 1000.0, 0.0), 0.25)
        snap = InputSnapshot(
            forward=bool(k & K_FWD), back=bool(k & K_BACK), left=bool(k & K_LEFT), right=bool(k & K_RIGHT),
            sprint=bool(k & K_SPRINT), crouch=bool(k & K_CROUCH), yaw_counts=int(tr.yaw[i - 1]),
            camera_control=bool(k & K_CONTROL),
        )  # fmt: skip
        is_locked = bool(locked[i - 1]) if locked is not None else False
        cmd = command_from_input(
            snap, dt, status=PlayerStatus.HEALTHY, interacting=is_locked, translating_prob=1.0, speeds=sp
        )
        gait[i - 1] = cmd.gait.value
        if cmd.intent_deg is not None and cmd.gait not in (Gait.IDLE, Gait.LOCKED, Gait.CARRIED):
            h = math.radians(snap.yaw_counts * deg_per_count + cmd.intent_deg)
            d = cmd.speed_mps * speed_scale * dt
            cx += math.sin(h) * d
            cy -= math.cos(h) * d
            cl += d
            moving[i - 1] = True
        x[i], y[i], length[i] = cx, cy, cl
    return Route(tr.t_ms / 1000.0, x, y, length, moving, gait)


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
