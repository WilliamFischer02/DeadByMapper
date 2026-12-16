"""Scripted survivor that *plays* a map through synthetic raw input.

The truth kinematics reproduce the game's survivor control model (camera-relative WASD at the
wiki speeds, wall sliding), and the controller steers only through mouse counts and keys - so the
localizer receives exactly what Raw Input would deliver in a real trial, plus the observations the
perception layer would emit (interactions, optical-flow motion, gen counter, terror radius).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.clock import s_to_ns
from ..core.events import (
    Event,
    GenCounterObserved,
    HeadingAnchorObserved,
    InteractionKind,
    InteractionObserved,
    KeyEvent,
    KillerTerrorRadiusSet,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    MotionObserved,
    MouseDelta,
    Role,
    TerrorRadiusObserved,
    Tick,
    TrialCue,
    TrialCueObserved,
    TrSource,
    UserMark,
)
from ..core.geometry import angle_diff_deg, heading_of, wrap_deg
from ..input.keymap import VK
from ..localization.carry_motion import HOOK_CUT_S as _HOOK_CUT_S
from ..localization.carry_motion import LIFT_S as _LIFT_S
from ..localization.carry_motion import PATH_SHARE as _PATH_SHARE
from ..localization.occupancy import Occupancy
from ..world.map_model import MapData

Point = tuple[float, float]


# =========================================================================== path planning
class PathPlanner:
    """A* on a coarse, obstacle-inflated copy of the occupancy grid + line-of-sight smoothing."""

    def __init__(self, occ: Occupancy, *, res_m: float = 0.5, clearance_m: float = 0.7) -> None:
        f = max(1, round(res_m / occ.res))
        rows, cols = occ.rows // f, occ.cols // f
        fine = occ.walkable[: rows * f, : cols * f].reshape(rows, f, cols, f)
        free = fine.all(axis=(1, 3))
        blocked = ~free
        r = math.ceil(clearance_m / (occ.res * f))
        for _ in range(r):  # dilate blocked cells (8-neighbourhood)
            b = blocked.copy()
            b[1:, :] |= blocked[:-1, :]
            b[:-1, :] |= blocked[1:, :]
            b[:, 1:] |= blocked[:, :-1]
            b[:, :-1] |= blocked[:, 1:]
            blocked = b
        self.free = ~blocked
        self.res = occ.res * f
        self.rows, self.cols = rows, cols

    def _cell(self, p: Point) -> tuple[int, int]:
        return (min(max(int(p[1] / self.res), 0), self.rows - 1), min(max(int(p[0] / self.res), 0), self.cols - 1))

    def _center(self, c: tuple[int, int]) -> Point:
        return ((c[1] + 0.5) * self.res, (c[0] + 0.5) * self.res)

    def los(self, a: Point, b: Point) -> bool:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(2, int(d / (self.res * 0.5)))
        for i in range(n + 1):
            t = i / n
            c = self._cell((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            if not self.free[c]:
                return False
        return True

    def nearest_free(self, p: Point) -> Point:
        c = self._cell(p)
        if self.free[c]:
            return p
        best, best_d = None, 1e18
        r0, c0 = c
        for rad in range(1, 40):
            for dr in range(-rad, rad + 1):
                for dc in (-rad, rad) if abs(dr) != rad else range(-rad, rad + 1):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < self.rows and 0 <= cc < self.cols and self.free[rr, cc]:
                        d = dr * dr + dc * dc
                        if d < best_d:
                            best, best_d = (rr, cc), d
            if best is not None:
                return self._center(best)
        return p

    def plan(self, start: Point, goal: Point) -> list[Point]:
        start, goal = self.nearest_free(start), self.nearest_free(goal)
        if self.los(start, goal):
            return [start, goal]
        s, g = self._cell(start), self._cell(goal)
        openq: list[tuple[float, tuple[int, int]]] = [(0.0, s)]
        came: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {s: 0.0}
        nbrs = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 1.4142),
            (-1, 1, 1.4142),
            (1, -1, 1.4142),
            (1, 1, 1.4142),
        ]
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                break
            for dr, dc, w in nbrs:
                nr, nc = cur[0] + dr, cur[1] + dc
                if not (0 <= nr < self.rows and 0 <= nc < self.cols) or not self.free[nr, nc]:
                    continue
                nxt = (nr, nc)
                c2 = cost[cur] + w
                if c2 < cost.get(nxt, 1e18):
                    cost[nxt] = c2
                    came[nxt] = cur
                    h = math.hypot(nr - g[0], nc - g[1])
                    heapq.heappush(openq, (c2 + h, nxt))
        if g not in came and g != s:
            return [start, goal]  # unreachable: walk straight and let collisions sort it out
        cells = [g]
        while cells[-1] != s:
            cells.append(came[cells[-1]])
        pts = [start] + [self._center(c) for c in reversed(cells[1:-1])] + [goal]
        smooth = [pts[0]]  # string pulling
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.los(pts[i], pts[j]):
                j -= 1
            smooth.append(pts[j])
            i = j
        return smooth


# =========================================================================== truth survivor
@dataclass
class TruthState:
    x: float
    y: float
    cam_heading: float  # absolute camera heading (deg); the localizer never sees this
    t: float = 0.0


@dataclass(frozen=True)
class Realism:
    """What real trials do that the clean simulator does not (round 4, docs/LOCALIZATION.md). Every switch
    is OFF by default, so existing benches and tests keep their numbers; each draws from its own random
    stream. Measured / assumed sizes:

    * ``heading_jump_every_s``: the camera heading jumps away from the counted one without mouse counts
      (heading audit: 10-25 deg within a minute, alternating at generator stops) - Poisson, one per this
      many seconds, N(0, ``heading_jump_sigma_deg``). ASSUMPTION for rate and size (fitted to the audit's
      order of magnitude, not to its curves).
    * ``carry_turn``: the killer's walk while carrying turns the camera while the counts are zero (+139 /
      +165 deg on Azarov). The killer changes direction every ~1.5 s by U(-60, 60) deg and the camera
      follows; ``carry_turn_deg`` instead turns it by exactly that much over the carry (tests).
    * ``turn_offset_sigma``: the trial's true deg/count = the configured one x exp(N(0, sigma)) - the
      per-trial offset of the learned turn rate (closures 0.1043 / 0.1078 / 0.1161: ~5 %).
    * ``burst_frac``: in this share of seconds the mouse counts arrive late, as ONE burst up to
      ``burst_max_s`` later (starved recordings: p99 silences 560-860 ms).
    * ``obstacle_every_s``: while walking, something the map does not have (a tree, a teammate) stops the
      player for 0.6-1.5 s; the keys still push, optical flow says "still".
    * ``speed_burst_every_s``: haste for ``speed_burst_s`` at ``speed_burst_factor`` x speed (perks after an
      unhook, Sprint Burst). The localizer is not told.
    * ``measured_camera`` (round 7, lane m12/camera, docs/research/2026-12-15/1_camera_and_falls.md A1-A3): the
      carried camera is the killer's (``carry_turn``), the HOOKED camera is clamped - the player's look-around
      still sends counts, the camera does not follow - and after the unhook the heading is UNIFORM (unknown
      across carry + hook + unhook). Opt-in: not part of "all switches" (the realism rows stay comparable)."""

    heading_jump_every_s: float = 0.0
    heading_jump_sigma_deg: float = 15.0
    carry_turn: bool = False
    carry_turn_deg: float | None = None
    turn_offset_sigma: float = 0.0
    burst_frac: float = 0.0
    burst_max_s: float = 0.9
    obstacle_every_s: float = 0.0
    speed_burst_every_s: float = 0.0
    speed_burst_factor: float = 1.5
    speed_burst_s: float = 3.0
    measured_camera: bool = False
    # ``flow_model`` (m14/odometry): MotionObserved imitates a MEASURED optical-flow gate instead of the ideal
    # 0.93 / 0.1 / 0.05. "old" = the two-feature live model, "new" = BodyMotion (smoothed, tau 0.4 s). Logit =
    # class mean (lagged for "new") + AR(1) noise, calibrated to the held-out per-sample rates at the 0.35 gate
    # (17 recorded trials): old misses 6.1 % of moving samples and passes 28.9 % of still ones; new 0.8 % / 44.5 %.
    flow_model: str = ""

    @property
    def any(self) -> bool:
        return self != Realism()

    @classmethod
    def from_names(cls, names: list[str] | tuple[str, ...]) -> Realism:
        """The bench's ``--realism`` switches: no names = all of them."""
        chosen = set(names) if names else set(REALISM_SWITCHES) - REALISM_OPT_IN
        unknown = chosen - set(REALISM_SWITCHES)
        if unknown:
            raise ValueError(f"unknown realism switch(es): {sorted(unknown)}")
        kw: dict[str, object] = {}
        for n in chosen:
            kw.update(REALISM_SWITCHES[n])
        return cls(**kw)  # type: ignore[arg-type]


REALISM_SWITCHES: dict[str, dict[str, object]] = {
    "heading-jumps": {"heading_jump_every_s": 40.0},
    "carry-turn": {"carry_turn": True},
    "turn-offset": {"turn_offset_sigma": 0.05},
    "count-bursts": {"burst_frac": 0.05},
    "obstacles": {"obstacle_every_s": 60.0},
    "speed-bursts": {"speed_burst_every_s": 60.0},
    "measured-camera": {"measured_camera": True, "carry_turn": True},
    "flow-old": {"flow_model": "old"},
    "flow-new": {"flow_model": "new"},
}
REALISM_OPT_IN = frozenset({"measured-camera", "flow-old", "flow-new"})  # only when named (round 7, m14)

# flow_model: (logit mean moving, logit mean still, noise sigma, noise correlation time s, lag tau s). The gate is
# logit(0.35) = -0.619; sigma 1.5: mean = gate + sigma * z(1 - miss) / gate - sigma * z(1 - false).
FLOW_MODELS: dict[str, tuple[float, float, float, float, float]] = {
    "old": (-0.619 + 1.5 * 1.546, -0.619 - 1.5 * 0.556, 1.5, 0.2, 0.0),  # miss 0.061, false 0.289
    "new": (-0.619 + 1.5 * 2.409, -0.619 - 1.5 * 0.138, 1.5, 0.45, 0.4),  # miss 0.008, false 0.445
}


class FlowImitation:
    """MotionObserved.translating_prob as a measured gate produces it: a class mean (moving / still, lagged by
    ``tau``) plus slowly varying noise (misses and false passes come in runs, ~0.2-0.5 s)."""

    def __init__(self, model: str, rng: np.random.Generator) -> None:
        self.mu_m, self.mu_s, self.sigma, self.corr_s, self.tau = FLOW_MODELS[model]
        self.rng = rng
        self._n = float(rng.normal())
        self._mean: float | None = None

    def step(self, moving: bool, dt: float) -> float:
        a = math.exp(-dt / self.corr_s)
        self._n = a * self._n + math.sqrt(1.0 - a * a) * float(self.rng.normal())
        target = self.mu_m if moving else self.mu_s
        if self._mean is None or self.tau <= 0.0:
            self._mean = target
        else:
            self._mean += (1.0 - math.exp(-dt / self.tau)) * (target - self._mean)
        z = self._mean + self.sigma * self._n
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass
class SimConfig:
    tick_hz: float = 60.0
    flow_hz: float = 15.0
    deg_per_count_true: float = 0.05
    run_speed: float = 4.0
    max_turn_dps: float = 420.0
    repair_s: tuple[float, float] = (4.0, 7.0)
    look_around_while_repairing: bool = True
    seed: int = 7
    # A virtual heading anchor (moon / sun): a fixed world azimuth, reported while inside the field of view
    # as HeadingAnchorObserved (bearing + N(0, anchor_noise_deg)). None = the map has none.
    anchor_azimuth_deg: float | None = None
    anchor_hz: float = 2.0
    anchor_noise_deg: float = 1.5
    hfov_deg: float = 95.0
    realism: Realism = field(default_factory=Realism)


@dataclass
class SimResult:
    events: list[Event]
    truth: list[tuple[float, float, float, float]]  # (t, x, y, cam_heading) per tick
    spawned_gens: list[str]
    visited_gens: list[str]
    interaction_times: list[float] = field(default_factory=list)
    dpc_true: float | None = None  # the deg/count the counts were made with (realism: per-trial offset)
    # what realism did, for benches and tests: "heading_jump" (t, deg), "carry" (t0, t1, camera turn deg),
    # "obstacle" (t0, t1), "speed_burst" (t0, t1), "count_burst" (t_made, t_sent, counts)
    realism_log: list[tuple] = field(default_factory=list)


class SurvivorSim:
    def __init__(self, m: MapData, cfg: SimConfig | None = None) -> None:
        self.map = m
        self.cfg = cfg or SimConfig()
        occ = Occupancy.from_map(m)
        if occ is None:
            raise ValueError("simulator needs a map with geometry")
        self.occ = occ
        self.planner = PathPlanner(occ)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.events: list[Event] = []
        self.truth: list[tuple[float, float, float, float]] = []
        self.t = 0.0
        self._count_residual = 0.0
        self._keys_down: set[int] = set()
        self._next_flow_t = 0.0
        self._next_anchor_t = 0.0
        self._anchor_rng = np.random.default_rng(self.cfg.seed + 991)  # own stream: same route with or without
        self._moved_frac = 1.0
        # realism (all off by default; own random stream so the clean simulator is bit-for-bit unchanged)
        rz = self.cfg.realism
        self.rz = rz
        self._rz_on = rz.any
        self._rz_rng = np.random.default_rng(self.cfg.seed + 7331)
        self.dpc_true = self.cfg.deg_per_count_true
        if rz.turn_offset_sigma > 0.0:
            self.dpc_true *= math.exp(float(self._rz_rng.normal(0.0, rz.turn_offset_sigma)))
        self.realism_log: list[tuple] = []
        self._burst_sec = -1  # the whole second whose burst decision was drawn last
        self._burst_release_t: float | None = None  # counts made before this time are held back
        self._held_counts = 0
        self._held_t0 = 0.0
        self._blocked_until = -1.0
        self._haste_until = -1.0
        self._ghost = False  # the truth walks through walls (an escape through the exit gate's passage)
        self._clamped = False  # the camera ignores the counts (hooked, realism measured_camera)
        flow_rng = np.random.default_rng(self.cfg.seed + 5511)  # own stream: routes unchanged with or without
        self._flow = FlowImitation(rz.flow_model, flow_rng) if rz.flow_model else None

    # ------------------------------------------------------------------ primitives
    def _ts(self) -> int:
        return s_to_ns(self.t)

    def emit(self, e: Event) -> None:
        self.events.append(e)

    def _set_keys(self, wanted: set[int]) -> None:
        for vk in sorted(self._keys_down - wanted):
            self.emit(KeyEvent(ts_ns=self._ts(), vk=vk, down=False))
        for vk in sorted(wanted - self._keys_down):
            self.emit(KeyEvent(ts_ns=self._ts(), vk=vk, down=True))
        self._keys_down = set(wanted)

    def _turn(self, st: TruthState, delta_deg: float) -> None:
        counts_f = delta_deg / self.dpc_true + self._count_residual
        counts = int(round(counts_f))
        self._count_residual = counts_f - counts
        if counts:
            self._send_counts(counts)
            if not self._clamped:  # realism measured_camera: the hooked camera does not follow the counts
                st.cam_heading = wrap_deg(st.cam_heading + counts * self.dpc_true)

    def _send_counts(self, counts: int) -> None:
        """Mouse counts to the localizer - or held back for a late burst (realism ``burst_frac``)."""
        rz = self.rz
        if rz.burst_frac > 0.0:
            sec = int(self.t)
            if sec != self._burst_sec:
                self._burst_sec = sec
                if self._burst_release_t is None and float(self._rz_rng.random()) < rz.burst_frac:
                    self._burst_release_t = self.t + float(self._rz_rng.uniform(0.2, rz.burst_max_s))
                    self._held_t0 = self.t
            if self._burst_release_t is not None and self.t < self._burst_release_t:
                self._held_counts += counts
                return
        self.emit(MouseDelta(ts_ns=self._ts(), dx=counts, dy=0))

    def _release_burst(self) -> None:
        if self._burst_release_t is None or self.t < self._burst_release_t:
            return
        if self._held_counts:
            self.emit(MouseDelta(ts_ns=self._ts(), dx=self._held_counts, dy=0))
            self.realism_log.append(("count_burst", self._held_t0, self.t, self._held_counts))
        self._held_counts = 0
        self._burst_release_t = None

    def _realism_tick(self, st: TruthState, moving: bool, speed: float, blocked: bool) -> tuple[float, bool]:
        """Heading jumps, unmapped obstacles and speed bursts for one tick -> (speed, blocked)."""
        rz, rng, dt = self.rz, self._rz_rng, 1.0 / self.cfg.tick_hz
        if rz.heading_jump_every_s > 0.0 and float(rng.random()) < dt / rz.heading_jump_every_s:
            jump = float(rng.normal(0.0, rz.heading_jump_sigma_deg))
            st.cam_heading = wrap_deg(st.cam_heading + jump)  # the camera turned, the counts did not
            self.realism_log.append(("heading_jump", self.t, jump))
        if moving and rz.obstacle_every_s > 0.0:
            if self.t >= self._blocked_until and float(rng.random()) < dt / rz.obstacle_every_s:
                self._blocked_until = self.t + float(rng.uniform(0.6, 1.5))
                self.realism_log.append(("obstacle", self.t, self._blocked_until))
            blocked = blocked or self.t < self._blocked_until
        if moving and rz.speed_burst_every_s > 0.0:
            if self.t >= self._haste_until and float(rng.random()) < dt / rz.speed_burst_every_s:
                self._haste_until = self.t + rz.speed_burst_s
                self.realism_log.append(("speed_burst", self.t, self._haste_until))
            if self.t < self._haste_until:
                speed *= rz.speed_burst_factor
        return speed, blocked

    def _step(self, st: TruthState, moving: bool, speed: float, *, blocked: bool = False) -> None:
        """One tick. ``blocked``: the keys push but something not in the map (a tree, a rock) stops the
        player - the truth stands still and the optical flow says so."""
        dt = 1.0 / self.cfg.tick_hz
        if self._rz_on:
            speed, blocked = self._realism_tick(st, moving, speed, blocked)
        if moving and blocked:
            self._moved_frac = 0.0
        elif moving:
            h = math.radians(st.cam_heading)  # W held -> intent 0 -> move along camera
            dx, dy = math.sin(h) * speed * dt, -math.cos(h) * speed * dt
            nx, ny = st.x + dx, st.y + dy
            if self._ghost or self.occ.is_walkable_pt(nx, ny):
                st.x, st.y = nx, ny
                self._moved_frac = 1.0
            elif self.occ.is_walkable_pt(st.x + dx, st.y) and abs(dx) >= abs(dy):
                st.x += dx
                self._moved_frac = abs(dx) / (speed * dt)
            elif self.occ.is_walkable_pt(st.x, st.y + dy):
                st.y += dy
                self._moved_frac = abs(dy) / (speed * dt)
            else:
                self._moved_frac = 0.0
        self.t += dt
        st.t = self.t
        if self._burst_release_t is not None:
            self._release_burst()
        self.emit(Tick(ts_ns=self._ts(), hz=self.cfg.tick_hz))
        self.truth.append((self.t, st.x, st.y, st.cam_heading))
        if self.t >= self._next_flow_t:
            self._next_flow_t = self.t + 1.0 / self.cfg.flow_hz
            if self._flow is not None:
                p = round(self._flow.step(moving and self._moved_frac > 0.5, 1.0 / self.cfg.flow_hz), 4)
            else:
                p = (0.93 if self._moved_frac > 0.5 else 0.1) if moving else 0.05
            self.emit(MotionObserved(ts_ns=self._ts(), translating_prob=p))
        az = self.cfg.anchor_azimuth_deg
        if az is not None and self.t >= self._next_anchor_t:
            self._next_anchor_t = self.t + 1.0 / self.cfg.anchor_hz
            bearing = angle_diff_deg(az, st.cam_heading)
            if abs(bearing) < 0.5 * self.cfg.hfov_deg:
                noisy = bearing + float(self._anchor_rng.normal(0.0, self.cfg.anchor_noise_deg))
                self.emit(HeadingAnchorObserved(ts_ns=self._ts(), anchor="moon", bearing_deg=noisy, confidence=0.8))

    def push(self, st: TruthState, seconds: float, *, blocked: bool = False) -> None:
        """Hold W for ``seconds`` without turning (into a wall: the map stops the player; ``blocked``:
        something the map does not have stops him)."""
        self._set_keys({VK["W"]})
        for _ in range(int(seconds * self.cfg.tick_hz)):
            self._step(st, True, 2.26, blocked=blocked)
        self._set_keys(set())

    def face(self, st: TruthState, heading_deg: float) -> None:
        """Turn the camera to a heading at the controller's turn rate (standing)."""
        for _ in range(240):
            err = angle_diff_deg(heading_deg, st.cam_heading)
            if abs(err) < 1.0:
                return
            step = self.cfg.max_turn_dps / self.cfg.tick_hz
            self._turn(st, max(-step, min(step, err)))
            self._step(st, False, 0.0)

    # ------------------------------------------------------------------ behaviours
    def walk_to(self, st: TruthState, goal: Point, *, arrive_m: float = 0.5, timeout_s: float = 90.0) -> None:
        path = self.planner.plan((st.x, st.y), goal)
        t_end = self.t + timeout_s
        for wp in path[1:]:
            while math.hypot(wp[0] - st.x, wp[1] - st.y) > arrive_m and self.t < t_end:
                want = heading_of(wp[0] - st.x, wp[1] - st.y)
                err = angle_diff_deg(want, st.cam_heading)
                max_step = self.cfg.max_turn_dps / self.cfg.tick_hz
                self._turn(st, max(-max_step, min(max_step, err)))
                go = abs(err) < 60.0
                self._set_keys({VK["W"], VK["LSHIFT"]} if go else set())
                self._step(st, go, self.cfg.run_speed)
        self._set_keys(set())

    def idle(self, st: TruthState, seconds: float, *, look_around: bool = False) -> None:
        n = int(seconds * self.cfg.tick_hz)
        target = st.cam_heading
        for i in range(n):
            if look_around and i % 45 == 0:
                target = wrap_deg(st.cam_heading + float(self.rng.uniform(-120, 120)))
            if look_around:
                err = angle_diff_deg(target, st.cam_heading)
                self._turn(st, max(-4.0, min(4.0, err)))
            self._step(st, False, 0.0)

    def repair(self, st: TruthState, seconds: float, *, perceive: bool = True, mark: bool = False) -> None:
        if mark:  # the owner presses F9 as he starts (a second or so in)
            self.idle(st, 0.8)
            self.emit(UserMark(ts_ns=self._ts(), kind="generator"))
        if perceive:
            self.emit(InteractionObserved(ts_ns=self._ts(), kind=InteractionKind.GENERATOR, active=True))
        self.idle(st, seconds, look_around=self.cfg.look_around_while_repairing)
        if perceive:
            self.emit(InteractionObserved(ts_ns=self._ts(), kind=InteractionKind.GENERATOR, active=False))


def gen_standoff_point(sim: SurvivorSim, gen_xy: Point, from_xy: Point, standoff: float = 1.0) -> Point:
    """Where a survivor stands to repair: on the approach side, ~1 m from the gen centre."""
    dx, dy = from_xy[0] - gen_xy[0], from_xy[1] - gen_xy[1]
    d = math.hypot(dx, dy) or 1.0
    base = math.atan2(dy, dx)
    for k in range(8):
        a = base + (k * math.pi / 4) * (1 if k % 2 else -1)
        p = (gen_xy[0] + math.cos(a) * standoff, gen_xy[1] + math.sin(a) * standoff)
        if sim.occ.is_walkable_pt(*p):
            return p
    return (gen_xy[0] + dx / d * standoff, gen_xy[1] + dy / d * standoff)


def run_gen_scenario(
    m: MapData,
    *,
    n_visits: int = 3,
    seed: int = 7,
    deg_per_count_true: float = 0.05,
    spawn_index: int | None = None,
    pre_wander_s: float = 3.0,
    emit_preamble: bool = True,
    gens_needed: int = 5,
    run_speed: float = 4.0,
    gen_ids: list[str] | None = None,
    realism: Realism | None = None,
) -> SimResult:
    """Spawn -> wander briefly -> visit ``n_visits`` spawned generators (repairing each).

    ``run_speed`` is the TRUE speed (the localizer assumes 4.0 m/s): != 4.0 emulates haste/hindered or
    speed-model error. ``gen_ids`` overrides which generators spawned (else a random draw)."""
    cfg = SimConfig(seed=seed, deg_per_count_true=deg_per_count_true, run_speed=run_speed)
    if realism is not None:
        cfg.realism = realism
    sim = SurvivorSim(m, cfg)
    rng = sim.rng
    n_spawn = 7 if len(m.generators) >= 7 else len(m.generators)
    fixed = [g.id for g in m.generators if g.fixed]
    others = [g.id for g in m.generators if not g.fixed]
    rng.shuffle(others)
    spawned = gen_ids if gen_ids is not None else (fixed + others)[:n_spawn]
    gens = {g.id: g for g in m.generators}
    st = _spawn(sim, m, spawn_index)
    _preamble(sim, m, emit_preamble, gens_needed)

    if pre_wander_s > 0:  # short wander before heading to the first gen (exercises breadcrumb back-projection)
        ang = float(rng.uniform(0, 360))
        reach = 4.0 * pre_wander_s
        goal = (st.x + math.sin(math.radians(ang)) * reach, st.y - math.cos(math.radians(ang)) * reach)
        goal = (min(max(goal[0], 4), (m.width_m or 96) - 4), min(max(goal[1], 4), (m.height_m or 96) - 4))
        sim.walk_to(st, goal)

    visited: list[str] = []
    times: list[float] = []
    remaining = gens_needed
    order = sorted(spawned, key=lambda gid: math.hypot(gens[gid].pos_m[0] - st.x, gens[gid].pos_m[1] - st.y))
    for gid in order[:n_visits]:
        g = gens[gid]
        target = gen_standoff_point(sim, g.pos_m, (st.x, st.y))
        sim.walk_to(st, target, arrive_m=0.35)
        times.append(sim.t)
        sim.repair(st, float(rng.uniform(*cfg.repair_s)))
        remaining = max(0, remaining - 1)
        sim.emit(GenCounterObserved(ts_ns=sim._ts(), remaining=remaining))
        visited.append(gid)
    return _result(sim, spawned, visited, times)


def _result(sim: SurvivorSim, spawned: list[str], visited: list[str], times: list[float]) -> SimResult:
    sim._burst_release_t = sim.t if sim._burst_release_t is not None else None
    sim._release_burst()  # counts still held at the end are delivered
    return SimResult(sim.events, sim.truth, spawned, visited, times, sim.dpc_true, sim.realism_log)


def _spawn(sim: SurvivorSim, m: MapData, spawn_index: int | None) -> TruthState:
    rng = sim.rng
    spawns = m.survivor_spawns
    if spawns:
        sp = spawns[spawn_index if spawn_index is not None else int(rng.integers(len(spawns)))]
        start = (sp.pos_m[0] + float(rng.normal(0, 1.0)), sp.pos_m[1] + float(rng.normal(0, 1.0)))
    else:
        x, y = sim.occ.sample_uniform(1, rng)
        start = (float(x[0]), float(y[0]))
    start = sim.planner.nearest_free(start)
    return TruthState(start[0], start[1], float(rng.uniform(0, 360)))


def _preamble(sim: SurvivorSim, m: MapData, emit_preamble: bool, gens_needed: int) -> None:
    if emit_preamble:
        sim.emit(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        sim.emit(MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO))
        sim.emit(GenCounterObserved(ts_ns=0, remaining=gens_needed))
        sim.emit(KillerTerrorRadiusSet(ts_ns=0, radius_m=32.0))
    sim.emit(Tick(ts_ns=0, hz=sim.cfg.tick_hz))


def run_wander_scenario(
    m: MapData,
    *,
    duration_s: float = 120.0,
    seed: int = 7,
    deg_per_count_true: float = 0.05,
    run_speed: float = 4.0,
    spawn_index: int | None = None,
    pause_prob: float = 0.25,
    anchor_azimuth_deg: float | None = None,
    realism: Realism | None = None,
) -> SimResult:
    """Spawn, then roam between random walkable goals (sometimes pausing to look around) - the
    'searching for generators' part of a trial, with no landmark interactions at all."""
    cfg = SimConfig(
        seed=seed, deg_per_count_true=deg_per_count_true, run_speed=run_speed, anchor_azimuth_deg=anchor_azimuth_deg
    )
    if realism is not None:
        cfg.realism = realism
    sim = SurvivorSim(m, cfg)
    rng = sim.rng
    st = _spawn(sim, m, spawn_index)
    _preamble(sim, m, True, 5)
    while sim.t < duration_s:
        for _ in range(20):
            gx, gy = sim.occ.sample_uniform(1, rng)
            goal = (float(gx[0]), float(gy[0]))
            d = math.hypot(goal[0] - st.x, goal[1] - st.y)
            if 15.0 <= d <= 45.0:
                break
        sim.walk_to(st, goal, timeout_s=max(5.0, duration_s - sim.t))
        if sim.t < duration_s and rng.random() < pause_prob:
            sim.idle(st, float(rng.uniform(1.0, 4.0)), look_around=True)
    return _result(sim, [], [], [])


@dataclass
class TrialPlan:
    """Behaviour knobs of ``run_trial_scenario`` (defaults: a typical survivor trial)."""

    duration_s: float = 240.0
    repair_s: tuple[float, float] = (8.0, 20.0)
    interrupt_prob: float = 0.35  # a repair is abandoned (chase) and the player runs off ...
    return_prob: float = 0.6  # ... and later comes back to the SAME generator (a loop closure)
    flee_s: tuple[float, float] = (12.0, 30.0)
    carry_at_s: float | None = None  # downed + carried + hooked at this time (None: never)
    carry_s: tuple[float, float] = (6.0, 14.0)
    # "": the killer walks straight at 3.68 m/s the whole carry (old benches). "measured": as measured on the owner's
    # recordings (docs/research/2026-12-16/carry.md): still in the lift (carry_motion.LIFT_S) and the hook animation
    # (HOOK_CUT_S), walking in PATH_SHARE of the rest, turning +-75 deg every 1.5 s (straight / path ~0.6).
    carry_model: str = ""
    hooked_s: float = 15.0
    end_at_gate: bool = False  # finish by opening an exit gate (gate sightings while approaching)
    sight_range_m: float = 24.0
    sight_hz: float = 2.0
    # How the trial starts: "" straight to the generators; "wall": the owner's habit - walk to the nearest
    # OUTER wall, bump into it, follow it ~25 m toward the first generator; "tree": bump into something the
    # map does not have (a tree) in the middle of the map instead.
    start: str = ""
    # Round 5 - the owner's hotkey marks (2026-12-14 trial 2: F9 at every generator, F10 at a gate, no HUD read):
    marks: bool = False  # UserMark("generator") at every repair start, UserMark("exit_gate") at a gate switch
    perceive: bool = True  # emit InteractionObserved for repairs / the gate (False: marks are all the app gets)
    gate_at_s: float | None = None  # mid-trial: walk to the nearest exit gate, stand at its switch 3 s, go on
    # a FALSE F10 (pressed by mistake) at the first moment after this time when the player is >= 15 m inside
    # the outline - the evidence path's own false-LOCKED row
    wrong_gate_mark_at_s: float | None = None
    # Round 6: a FALSE F9 (the owner presses it next to a chest / totem / a teammate's generator by mistake) at
    # the first moment after this time when the player is WRONG_GEN_MARK_FROM_VISIT_M (+-2 m) from an earlier
    # repair spot and >= WRONG_GEN_MARK_CLEAR_M from every generator: the worst case for the loop closures
    # (closer than "different generators stand apart", so it reads as a return with a slightly wrong turn rate)
    wrong_gen_mark_at_s: float | None = None
    # Round 7 - the exit tail. ``power_cue``: TrialCueObserved(EXIT_GATES_POWERED) when the last generator is
    # done (what the HUD counter at 0 tells); ``power_at_s``: at this time instead (the FALSE case: the gates have
    # power long before the end, so every placement may "leave" the map); ``escape_m``: after opening the gate
    # at the end (``end_at_gate``), walk this far OUT through the outer wall, then PlayerStatus.ESCAPED. None of
    # them draws from the random stream.
    power_cue: bool = False
    power_at_s: float | None = None
    escape_m: float | None = None
    escape_back: bool = False  # ... and then walk back in the same way (stepped out, came back: no escape)
    # ``counter``: the HUD generator counter is read (GenCounterObserved) at the start and after every repair -
    # generators still to do; ``counter_zero`` False: never down to 0 (the gates never get power in this trial)
    counter: bool = False
    counter_zero: bool = True


WRONG_MARK_MIN_IN_M = 15.0
WRONG_GEN_MARK_FROM_VISIT_M = 10.0
WRONG_GEN_MARK_CLEAR_M = 8.0


def nearest_on_outline(m: MapData, x: float, y: float) -> tuple[Point, float, float]:
    """Nearest point of the bounds polygon to (x, y), the heading from (x, y) to it (outward from
    inside) and the distance."""
    poly = m.bounds_polygon_m or []
    best: tuple[Point, float, float] = ((x, y), 0.0, float("inf"))
    for i in range(len(poly)):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % len(poly)]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = 0.0 if L2 <= 0 else min(max(((x - ax) * vx + (y - ay) * vy) / L2, 0.0), 1.0)
        qx, qy = ax + t * vx, ay + t * vy
        d = math.hypot(qx - x, qy - y)
        if d < best[2]:
            best = ((qx, qy), heading_of(qx - x, qy - y), d)
    return best


def _start_at_wall(sim: SurvivorSim, st: TruthState, toward: Point) -> None:
    """Walk to the nearest outer wall, bump into it, follow it ~25 m in the direction of ``toward``."""
    m = sim.map
    q, h_out, _d = nearest_on_outline(m, st.x, st.y)
    ux, uy = math.sin(math.radians(h_out)), -math.cos(math.radians(h_out))
    sim.walk_to(st, sim.planner.nearest_free((q[0] - 1.2 * ux, q[1] - 1.2 * uy)), arrive_m=0.4, timeout_s=40.0)
    sim.face(st, h_out)
    sim.push(st, 1.6)
    tangents = (wrap_deg(h_out + 90.0), wrap_deg(h_out - 90.0))
    want = heading_of(toward[0] - st.x, toward[1] - st.y)
    along = min(tangents, key=lambda h: abs(angle_diff_deg(h, want)))
    tx, ty = math.sin(math.radians(along)), -math.cos(math.radians(along))
    goal = (q[0] + 25.0 * tx - 1.5 * ux, q[1] + 25.0 * ty - 1.5 * uy)
    sim.walk_to(st, sim.planner.nearest_free(goal), timeout_s=20.0)


def _start_at_tree(sim: SurvivorSim, st: TruthState) -> None:
    """Walk to a spot well inside the map and bump into something the map does not have."""
    rng = np.random.default_rng(sim.cfg.seed + 4242)
    goal = (st.x, st.y)
    for _ in range(200):
        gx, gy = sim.occ.sample_uniform(1, rng)
        cand = (float(gx[0]), float(gy[0]))
        if nearest_on_outline(sim.map, *cand)[2] >= 12.0 and 8.0 <= math.hypot(cand[0] - st.x, cand[1] - st.y) <= 35.0:
            goal = cand
            break
    sim.walk_to(st, sim.planner.nearest_free(goal), timeout_s=30.0)
    sim.push(st, 1.6, blocked=True)


def run_trial_scenario(
    m: MapData,
    *,
    seed: int = 7,
    plan: TrialPlan | None = None,
    deg_per_count_true: float = 0.05,
    run_speed: float = 4.0,
    spawn_index: int | None = None,
    emit_preamble: bool = True,
    anchor_azimuth_deg: float | None = None,
    realism: Realism | None = None,
) -> SimResult:
    """A whole survivor trial: generators (7 of the map's spots spawn) repaired one after another,
    some repairs interrupted by a chase and resumed later (same generator = a loop closure), an
    optional down -> carry -> hook (the killer moves the player while the keys wiggle), and an optional
    exit gate at the end. Emits what perception would: InteractionObserved, PlayerStatusObserved,
    MotionObserved, ObjectSighted(exit_gate) while a gate is in view, HeadingAnchorObserved while a
    virtual anchor (``anchor_azimuth_deg``) is in the field of view."""
    from ..core.events import ObjectSighted, PlayerStatus, PlayerStatusObserved

    plan = plan or TrialPlan()
    cfg = SimConfig(
        seed=seed, deg_per_count_true=deg_per_count_true, run_speed=run_speed, anchor_azimuth_deg=anchor_azimuth_deg
    )
    if realism is not None:
        cfg.realism = realism
    sim = SurvivorSim(m, cfg)
    rng = sim.rng
    ids = [g.id for g in m.generators]
    rng.shuffle(ids)
    gens = {g.id: g for g in m.generators}
    todo = ids[: min(7, len(ids))]
    st = _spawn(sim, m, spawn_index)
    _preamble(sim, m, emit_preamble, 5)
    visited: list[str] = []
    times: list[float] = []
    carried = plan.carry_at_s is None
    gates = list(m.exit_gates)
    next_sight = 0.0

    def status(s: PlayerStatus) -> None:
        sim.emit(PlayerStatusObserved(ts_ns=sim._ts(), status=s))

    def sight() -> None:
        nonlocal next_sight
        if sim.t < next_sight or not gates:
            return
        next_sight = sim.t + 1.0 / plan.sight_hz
        for g in gates:
            dx, dy = g.pos_m[0] - st.x, g.pos_m[1] - st.y
            rng_m = math.hypot(dx, dy)
            bearing = angle_diff_deg(heading_of(dx, dy), st.cam_heading)
            if 3.0 < rng_m <= plan.sight_range_m and abs(bearing) < 40.0:
                sim.emit(
                    ObjectSighted(
                        ts_ns=sim._ts(),
                        kind="exit_gate",
                        bearing_deg=bearing + float(rng.normal(0, 2.0)),
                        range_m=rng_m * float(np.exp(rng.normal(0, 0.12))),
                        confidence=0.8,
                    )
                )

    def carry_event() -> None:
        """Downed, crawl a little, carried by the killer toward a hook, hooked, rescued."""
        status(PlayerStatus.INJURED)
        sim.idle(st, 1.0)
        status(PlayerStatus.DOWNED)
        sim._set_keys({VK["W"]})
        for _ in range(int(3.0 * cfg.tick_hz)):
            sim._step(st, True, 0.875)
        sim._set_keys(set())
        status(PlayerStatus.CARRIED)
        secs = float(rng.uniform(*plan.carry_s))
        ang = math.radians(float(rng.uniform(0, 360)))
        n = int(secs * cfg.tick_hz)
        rz, rzr = sim.rz, sim._rz_rng
        t0, cam0 = sim.t, st.cam_heading
        crng = np.random.default_rng([seed, 4711])  # its own stream: the measured carry leaves the others' draws alone
        turn_left = 0.0  # realism carry_turn: camera turn still to apply (follows the killer's path)
        for i in range(n):  # the killer walks; the player wiggles A/D (route frame must NOT follow)
            sim._set_keys({VK["A"]} if (i // 18) % 2 == 0 else {VK["D"]})
            if rz.carry_turn and rz.carry_turn_deg is None and i % 90 == 89:
                d = float(rzr.uniform(-60.0, 60.0))  # the killer changes direction, the camera follows
                ang += math.radians(d)
                turn_left += d
            v = 3.68
            if plan.carry_model == "measured":
                tc = i / cfg.tick_hz
                if tc < _LIFT_S or tc > secs - _HOOK_CUT_S or crng.random() > _PATH_SHARE:
                    v = 0.0
                elif i % int(1.5 * cfg.tick_hz) == 0:
                    ang += math.radians(float(crng.uniform(-75.0, 75.0)))
            dx, dy = math.sin(ang) * v / cfg.tick_hz, -math.cos(ang) * v / cfg.tick_hz
            if v == 0.0:
                pass
            elif sim.occ.is_walkable_pt(st.x + dx, st.y + dy):
                st.x, st.y = st.x + dx, st.y + dy
            else:
                d = float(rng.uniform(60, 180))
                ang += math.radians(d)
                if rz.carry_turn and rz.carry_turn_deg is None:
                    turn_left += d
            if rz.carry_turn:
                if rz.carry_turn_deg is not None:
                    st.cam_heading = wrap_deg(st.cam_heading + rz.carry_turn_deg / n)
                    ang += math.radians(rz.carry_turn_deg / n)
                elif turn_left:
                    step = max(-6.0, min(6.0, turn_left))  # the camera swings round over a few ticks
                    st.cam_heading = wrap_deg(st.cam_heading + step)
                    turn_left -= step
            sim._step(st, False, 0.0)
        sim._set_keys(set())
        if rz.carry_turn:
            sim.realism_log.append(("carry", t0, sim.t, angle_diff_deg(st.cam_heading, cam0)))
        status(PlayerStatus.HOOKED)
        sim._clamped = rz.measured_camera
        sim.idle(st, plan.hooked_s, look_around=True)
        sim._clamped = False
        if rz.measured_camera:  # the unhook: a new view, the heading across carry + hook + unhook unknown
            before = st.cam_heading
            st.cam_heading = float(rzr.uniform(0.0, 360.0))
            sim.realism_log.append(("unhook_heading", sim.t, angle_diff_deg(st.cam_heading, before)))
        status(PlayerStatus.INJURED)

    def flee(seconds: float) -> None:
        t_end = sim.t + seconds
        while sim.t < t_end:
            for _ in range(20):
                gx, gy = sim.occ.sample_uniform(1, rng)
                goal = (float(gx[0]), float(gy[0]))
                if 12.0 <= math.hypot(goal[0] - st.x, goal[1] - st.y) <= 35.0:
                    break
            sim.walk_to(st, goal, timeout_s=max(2.0, t_end - sim.t))

    def repair_at(gid: str, seconds: float) -> None:
        g = gens[gid]
        target = gen_standoff_point(sim, g.pos_m, (st.x, st.y))
        sim.walk_to(st, target, arrive_m=0.35, timeout_s=60.0)
        times.append(sim.t)
        visited.append(gid)
        repair_spots.append((st.x, st.y))
        sim.repair(st, seconds, perceive=plan.perceive, mark=plan.marks)

    def at_gate(opened: bool) -> None:
        """Walk to the nearest exit gate's switch; F10 there (marks), open it (perceived, ``opened``)."""
        g = min(gates, key=lambda c: math.hypot(c.pos_m[0] - st.x, c.pos_m[1] - st.y))
        sim.walk_to(st, sim.planner.nearest_free(g.pos_m), arrive_m=1.0, timeout_s=90.0)
        sim.realism_log.append(("gate", sim.t, st.x, st.y))
        if plan.marks:
            sim.idle(st, 0.6)
            sim.emit(UserMark(ts_ns=sim._ts(), kind="exit_gate"))
        if opened and plan.perceive:
            sim.emit(InteractionObserved(ts_ns=sim._ts(), kind=InteractionKind.EXIT_GATE, active=True))
        sim.idle(st, 4.0 if opened else 3.0)
        if opened and plan.perceive:
            sim.emit(InteractionObserved(ts_ns=sim._ts(), kind=InteractionKind.EXIT_GATE, active=False))

    wrong_due = plan.wrong_gate_mark_at_s
    wrong_gen_due = plan.wrong_gen_mark_at_s
    repair_spots: list[Point] = []
    gen_xy = [g.pos_m for g in m.generators]

    # walk_to drives _step; sightings (and a false F10 / F9) hook into it through this wrapper. Neither false
    # mark draws from the simulator's random stream: with and without it the trial is the same (paired benches)
    orig_step = sim._step

    power_due = plan.power_at_s

    def power() -> None:
        nonlocal power_due
        power_due = None
        sim.emit(TrialCueObserved(ts_ns=sim._ts(), cue=TrialCue.EXIT_GATES_POWERED, source="sim"))
        sim.realism_log.append(("gates_powered", sim.t, st.x, st.y))

    def step_and_sight(s: TruthState, moving: bool, speed: float, *, blocked: bool = False) -> None:
        nonlocal wrong_due, wrong_gen_due
        orig_step(s, moving, speed, blocked=blocked)
        sight()
        if power_due is not None and sim.t >= power_due:
            power()
        if wrong_gen_due is not None and sim.t >= wrong_gen_due and repair_spots:
            near_visit = any(
                abs(math.hypot(s.x - x, s.y - y) - WRONG_GEN_MARK_FROM_VISIT_M) <= 2.0 for x, y in repair_spots
            )
            clear = all(math.hypot(s.x - gx, s.y - gy) >= WRONG_GEN_MARK_CLEAR_M for gx, gy in gen_xy)
            if near_visit and clear and sim.occ.is_walkable_pt(s.x, s.y):
                sim.emit(UserMark(ts_ns=sim._ts(), kind="generator"))
                sim.realism_log.append(("wrong_gen_mark", sim.t, s.x, s.y))
                wrong_gen_due = None
        if wrong_due is not None and sim.t >= wrong_due:
            q = nearest_on_outline(m, s.x, s.y)
            inside = sim.occ.is_walkable_pt(s.x, s.y)
            if inside and q[2] >= WRONG_MARK_MIN_IN_M:
                sim.emit(UserMark(ts_ns=sim._ts(), kind="exit_gate"))
                sim.realism_log.append(("wrong_gate_mark", sim.t, s.x, s.y))
                wrong_due = None

    sim._step = step_and_sight  # type: ignore[method-assign]
    if plan.start == "wall" and todo:
        first = min(todo, key=lambda i: math.hypot(gens[i].pos_m[0] - st.x, gens[i].pos_m[1] - st.y))
        _start_at_wall(sim, st, gens[first].pos_m)
    elif plan.start == "tree":
        _start_at_tree(sim, st)
    pending_return: str | None = None
    gate_visited = plan.gate_at_s is None or not gates

    def counter(left: int) -> None:
        if plan.counter and (left > 0 or plan.counter_zero):
            sim.emit(GenCounterObserved(ts_ns=sim._ts(), remaining=left))

    counter(len(todo))
    while sim.t < plan.duration_s and (todo or pending_return):
        if not carried and plan.carry_at_s is not None and sim.t >= plan.carry_at_s:
            carried = True
            carry_event()
            continue
        if not gate_visited and plan.gate_at_s is not None and sim.t >= plan.gate_at_s:
            gate_visited = True
            at_gate(opened=False)
            continue
        if pending_return is not None and rng.random() < 0.8:
            gid, pending_return = pending_return, None
        elif not todo:
            gid, pending_return = pending_return, None  # type: ignore[assignment]
        else:
            todo.sort(key=lambda i: math.hypot(gens[i].pos_m[0] - st.x, gens[i].pos_m[1] - st.y))
            gid = todo.pop(int(rng.integers(0, min(2, len(todo)))))
        assert gid is not None
        if rng.random() < plan.interrupt_prob and pending_return is None:
            repair_at(gid, float(rng.uniform(2.0, 5.0)))
            flee(float(rng.uniform(*plan.flee_s)))
            if rng.random() < plan.return_prob:
                pending_return = gid
        else:
            repair_at(gid, float(rng.uniform(*plan.repair_s)))
        counter(len(todo) + (1 if pending_return else 0))
    if plan.power_cue and plan.power_at_s is None:
        power()
    if plan.end_at_gate and gates:
        if not plan.marks and plan.perceive:  # the round-2..4 event stream, kept bit-for-bit
            g = min(gates, key=lambda c: math.hypot(c.pos_m[0] - st.x, c.pos_m[1] - st.y))
            sim.walk_to(st, sim.planner.nearest_free(g.pos_m), arrive_m=1.0, timeout_s=90.0)
            sim.emit(InteractionObserved(ts_ns=sim._ts(), kind=InteractionKind.EXIT_GATE, active=True))
            sim.idle(st, 4.0)
            sim.emit(InteractionObserved(ts_ns=sim._ts(), kind=InteractionKind.EXIT_GATE, active=False))
        else:
            at_gate(opened=True)
        if plan.escape_m:
            _escape(sim, st, plan.escape_m, back=plan.escape_back)
    sim._step = orig_step  # type: ignore[method-assign]
    return _result(sim, ids[:7], visited, times)


def _escape(sim: SurvivorSim, st: TruthState, dist_m: float, *, back: bool = False) -> None:
    """Out through the exit gate: face the nearest point of the outer wall and run ``dist_m`` past it (the
    truth goes through the wall), then the player has escaped - or, ``back``, turns round and walks back in
    the same way (no escape)."""
    from ..core.events import PlayerStatus, PlayerStatusObserved
    from ..localization.motion_model import SurvivorSpeeds

    _p, heading, d_wall = nearest_on_outline(sim.map, st.x, st.y)
    sim.face(st, heading)
    sim._ghost = True
    sim._set_keys({VK["W"], VK["LSHIFT"]})
    goal = d_wall + dist_m
    x0, y0 = st.x, st.y
    for _ in range(int(4 * goal / max(sim.cfg.run_speed, 0.5) * sim.cfg.tick_hz) + 1):
        if math.hypot(st.x - x0, st.y - y0) >= goal:
            break
        sim._step(st, True, sim.cfg.run_speed)
    sim._set_keys(set())
    if back:
        sim.realism_log.append(("stepped_out", sim.t, st.x, st.y))
        sim.face(st, heading + 180.0)
        sim._set_keys({VK["W"]})
        x1, y1 = st.x, st.y
        for _ in range(int(4 * goal / 1.0 * sim.cfg.tick_hz) + 1):
            if math.hypot(st.x - x1, st.y - y1) >= goal:
                break
            sim._step(st, True, SurvivorSpeeds().walk)
        sim._set_keys(set())
        sim._ghost = False
        sim.idle(st, 3.0)
        sim.realism_log.append(("back_in", sim.t, st.x, st.y))
        return
    sim._ghost = False
    sim.realism_log.append(("escaped", sim.t, st.x, st.y))
    sim.emit(PlayerStatusObserved(ts_ns=sim._ts(), status=PlayerStatus.ESCAPED))


def killer_tr_events(
    truth: list[tuple[float, float, float, float]],
    killer_path: list[tuple[float, float]],
    *,
    tr_m: float = 32.0,
    hz: float = 4.0,
) -> list[Event]:
    """Terror-radius tiers for a scripted killer position track (same length as truth)."""
    out: list[Event] = []
    next_t = 0.0
    for (t, x, y, _), (kx, ky) in zip(truth, killer_path, strict=False):
        if t < next_t:
            continue
        next_t = t + 1.0 / hz
        d = math.hypot(kx - x, ky - y)
        tier = 0 if d > tr_m else (1 if d > 2 * tr_m / 3 else (2 if d > tr_m / 3 else 3))
        bpm = {0: None, 1: 70.0, 2: 95.0, 3: 125.0}[tier]
        out.append(TerrorRadiusObserved(ts_ns=s_to_ns(t), tier=tier, bpm=bpm, source=TrSource.SIM))
    return out
