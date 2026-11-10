"""Localizer service: input events + observations -> PoseEstimate.

Lifecycle per trial
    NO_MAP      no map identified: pure dead reckoning in a relative frame (breadcrumb trail)
    NO_FIX      map known, no absolute fix yet: still breadcrumb. The trail is kept so the first
                fix can be solved globally by path matching (path_matcher.py)
    SEARCHING   particle filter seeded; belief still multimodal
    CONVERGING  dominant cluster holds >= 40% mass
    LOCKED      dominant cluster >= 75% mass and sigma <= 3 m
    LOST        was locked, uncertainty grew past 12 m (keeps tracking; next fix re-locks)

Every landmark event (generator / exit gate interaction, user tap) runs the global PathMatcher
over (candidate x heading-offset) and refreshes part of the particle population from it, so a
wrong lock is corrected at the next landmark instead of persisting.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from ..core.bus import EventBus
from ..core.clock import Clock, ns_to_s, s_to_ns
from ..core.events import (
    InputFocusChanged,
    InteractionKind,
    InteractionObserved,
    KeyEvent,
    MapIdentified,
    MatchState,
    MatchStateChanged,
    MotionObserved,
    MouseButton,
    MouseDelta,
    ObjectSighted,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
    Tick,
    UserFix,
    UserHeadingFix,
    UserMapOverride,
    UserMark,
)
from ..core.geometry import wrap_deg
from ..input.input_state import InputState
from ..input.keymap import KeyMap
from ..world.map_model import MapData, SpawnCandidate
from ..world.map_registry import MapRegistry
from .global_match import Mode, StartPoseGrid
from .grid_feed import KBankFeeder
from .measurements import EXIT_GATE_STANDOFF_M, GENERATOR_STANDOFF_M, heading_loglik, near_candidates_loglik
from .motion_model import Gait, SurvivorSpeeds, command_from_input
from .occupancy import Occupancy
from .outline import OutlineFields
from .particle_filter import MOVING_GATE, ParticleFilter, PFConfig
from .path_matcher import LandmarkSet, PastEvent, PathMatcher
from .turn_scale import TurnScaleEstimator, TurnScaleSummary

log = logging.getLogger(__name__)

# Placeholder until the 360-degree calibration has run (UI shows a 'Calibrate mouse' chip).
UNCALIBRATED_DEG_PER_COUNT = 0.04
FLOW_STALE_S = 0.6
INCONSISTENT_EVIDENCE = 9.0  # nats below the best achievable log-likelihood
DISAGREE_M = 6.0
LANDMARK_DEDUPE_S = 3.0  # a hotkey mark and a perceived interaction for the same object count once
# Bounds-only global localization (maps with an outline but no landmark candidates):
GRID_INJECT_EVERY_M = 8.0  # sensor-resetting cadence while the outline is still being matched
GRID_INJECT_FRAC = 0.1
GRID_CONFIRM_MASS = 0.75  # LOCKED needs this much grid mass within GRID_CONFIRM_RADIUS_M of the dot
GRID_CONFIRM_RADIUS_M = 5.0
GRID_READOUT_S = 0.5  # grid modes / confirmation are refreshed at most this often
# The player asked for a position from the first generator on, even a rough one (2026-11-10): once a
# generator or gate has been worked on, the heaviest placement is shown however little stands out
# (status SEARCHING = "estimate" in the pane, never LOCKED). Three rules keep that honest and calm:
EST_SWITCH_RATIO = 1.5  # the shown placement is kept until another one holds this many times its mass
EST_SAME_M = 10.0  # ... "the same placement" = within this distance
EST_SAME_DEG = 20.0  # ... and this rotation of the one being shown
EST_SIGMA_MAX_M = 40.0  # a weak estimate is drawn with a wide halo: sigma grows as its mass shrinks
LEARNED_ID_PREFIX = "learned_"  # candidate ids written by localization/layout_learning.merge_learned
# ASSUMPTION (unverified): a 1v4 map lists ~14 generator spawn spots; only used to turn "how many
# spots have been learned" into a coverage estimate (p_unknown = 1 - learned / 14, clipped 0.1..0.9).
EXPECTED_GEN_SPOTS = 14
# The turn-scale estimate moved this far from the scale the grid's breadcrumb uses: rebuild the grid
# (replays the trial, ~0.1-0.5 s, only after a loop closure or a burst of flow evidence).
REBUILD_K_FRAC = 0.025
TURN_APPLY_S = 1.0  # cadence of applying new turn-scale evidence to the particles' own k


class Localizer:
    name = "localizer"

    def __init__(
        self,
        clock: Clock,
        registry: MapRegistry,
        *,
        keymap: KeyMap | None = None,
        deg_per_count: float | None = None,
        deg_per_count_rel_sigma: float | None = None,
        n_particles: int = 5000,
        speeds: SurvivorSpeeds | None = None,
        seed: int | None = None,
        publish_hz: float = 30.0,
        require_match_state: bool = True,
        global_from_bounds: bool = True,
        flow_yaw_gain: float | None = None,
    ) -> None:
        self.clock = clock
        self.registry = registry
        self.input = InputState(keymap or KeyMap.load())
        self.cfg = PFConfig(n=n_particles)
        self._yaw_defaults = (self.cfg.yaw_scale_init_sigma, self.cfg.yaw_scale_min, self.cfg.yaw_scale_max)
        self.calibrated = False
        self.dpc = UNCALIBRATED_DEG_PER_COUNT
        self.flow_yaw_gain = flow_yaw_gain
        self.turn = TurnScaleEstimator(self.cfg.yaw_scale_init_sigma, flow_gain=flow_yaw_gain)
        self.set_turn_rate(deg_per_count, deg_per_count_rel_sigma)
        self.global_from_bounds = global_from_bounds
        self.feed: KBankFeeder | None = None
        self.outline: OutlineFields | None = None
        self._grid_confirmed = False
        self._grid_next_inject = GRID_INJECT_EVERY_M
        self._grid_readout_t = -1e9
        self._grid_cache: tuple[float, list[Mode]] = (0.0, [])
        self._grid_anchor = False  # a generator / gate was worked on this trial: show the best guess from now on
        self._est: tuple[float, float, float] | None = None
        self._est_mass, self._est_sigma, self._est_fresh = 0.0, GRID_CONFIRM_RADIUS_M, True
        self._grid_cache_xy = (0.0, 0.0)
        self._grid_agree: tuple[float, float] = (-1e9, 0.0)  # (time, grid mass near the reported dot)
        self._steps: list[tuple[float, float, float]] = []  # this trial's DR steps (yaw deg, intent, m)
        self._carry_t0: float | None = None
        self._turn_applied: np.ndarray | None = None
        self._turn_apply_t = 0.0
        self._flow_prev: tuple[int, float] | None = None  # (ts, yaw deg) at the last MotionObserved
        self.speeds = speeds or SurvivorSpeeds.load()
        self.rng = np.random.default_rng(seed)
        self.publish_period_ns = int(1e9 / publish_hz)
        self.require_match_state = require_match_state
        self.bus: EventBus | None = None

        self.map: MapData | None = None
        self.occ: Occupancy | None = None
        self.matcher: PathMatcher | None = None
        self.gens: LandmarkSet | None = None
        self.learned_candidates = False
        self.p_unknown: float | None = None
        self.gates: LandmarkSet | None = None
        self.pf: ParticleFilter | None = None
        self.status = PoseStatus.NO_MAP
        self.in_match = not require_match_state
        self.player_status = PlayerStatus.HEALTHY
        self.interacting: InteractionKind | None = None
        self.translating_prob = 1.0
        self._flow_ns = 0
        self._last_tick_ns: int | None = None
        self._last_pub_ns = 0
        self._was_locked = False
        self._pending_psi: tuple[float, float] | None = None
        self._last_xy: tuple[float, float] | None = None
        self._last_landmark_ns: dict[InteractionKind, int] = {}
        self._reset_breadcrumb()

    def set_turn_rate(self, deg_per_count: float | None, rel_sigma: float | None = None) -> None:
        """Degrees of camera yaw per mouse count, from settings or learned from play. Call between
        trials only: the breadcrumb of a running trial was integrated with the previous value.

        ``rel_sigma`` is the relative 1-sigma of a learned-but-uncertain value: the per-particle yaw
        scale ``k`` must span it. None = trust the value as far as the defaults do."""
        self.calibrated = deg_per_count is not None
        self.dpc = deg_per_count if deg_per_count is not None else UNCALIBRATED_DEG_PER_COUNT
        init_sigma, lo, hi = self._yaw_defaults
        if rel_sigma is not None:
            sig = float(min(max(rel_sigma, init_sigma), 0.3))
            half = max(0.2, 3.0 * sig)
            init_sigma, lo, hi = sig, max(0.4, 1.0 - half), min(1.9, 1.0 + half)
        self.cfg.yaw_scale_init_sigma, self.cfg.yaw_scale_min, self.cfg.yaw_scale_max = init_sigma, lo, hi
        self.turn = TurnScaleEstimator(init_sigma, flow_gain=getattr(self, "flow_yaw_gain", None))

    def set_flow_gain(self, gain: float | None) -> None:
        """Gain of the live optical flow's yaw rate (flow yaw / true yaw), learned by mouse_yaw
        (``learned_flow_gain``). None = flow yaw is not used for the turn scale. Between trials."""
        self.flow_yaw_gain = gain
        self.turn.flow_gain = gain

    @property
    def grid(self) -> StartPoseGrid | None:
        return self.feed.grid if self.feed is not None else None

    def turn_scale(self) -> TurnScaleSummary:
        """What this trial taught about the turn rate: true yaw = k x counts x deg/count (k +- sigma),
        from loop closures, calibrated optical-flow yaw and - on outline maps - how well the route fits
        the map at each scale (the grid bank). For the learner / calibration view."""
        s = self.turn.summary()
        f = self.feed
        if f is not None and len(f.ks) > 1:
            k, sd = f.turn_summary()
            ks = f.ks
            floor = float(ks[1] - ks[0]) / math.sqrt(12.0) if len(ks) > 1 else 0.0
            return TurnScaleSummary(k, max(sd, floor), s.closures, s.flow_samples)
        return s

    # ------------------------------------------------------------------ wiring
    def attach(self, bus: EventBus) -> None:
        self.bus = bus
        bus.subscribe(MapIdentified, lambda e: self.set_map(e.map_id))
        bus.subscribe(UserMapOverride, lambda e: self.set_map(e.map_id))
        bus.subscribe(MatchStateChanged, self._on_state)
        for t in (KeyEvent, MouseDelta, MouseButton, InputFocusChanged):
            bus.subscribe(t, self.input.apply)
        bus.subscribe(PlayerStatusObserved, self._on_status)
        bus.subscribe(MotionObserved, self._on_motion)
        bus.subscribe(InteractionObserved, self._on_interaction)
        bus.subscribe(ObjectSighted, self._on_sighted)
        bus.subscribe(UserMark, self._on_mark)
        bus.subscribe(UserFix, self._on_user_fix)
        bus.subscribe(UserHeadingFix, self._on_heading_fix)
        bus.subscribe(Tick, self._on_tick)

    # ------------------------------------------------------------------ map / state
    def set_map(self, map_id: str) -> None:
        if map_id not in self.registry:
            log.warning("unknown map id %s", map_id)
            return
        if self.map is not None and self.map.id == map_id:
            return  # re-identification / user confirming the same map must not wipe the estimate
        self.map = self.registry.get(map_id)
        self.occ = Occupancy.from_map(self.map)
        self.matcher = PathMatcher(self.occ) if self.occ is not None else None

        def lm(cands: list[SpawnCandidate], standoff: float) -> LandmarkSet | None:
            ground = [c for c in cands if c.floor == "ground"]
            if not ground:
                return None
            return LandmarkSet(
                np.array([c.pos_m for c in ground], dtype=np.float64),
                np.array([c.sigma_m for c in ground], dtype=np.float64),
                standoff,
            )

        self.gens = lm(self.map.generators, GENERATOR_STANDOFF_M)
        self.gates = lm(list(self.map.exit_gates), EXIT_GATE_STANDOFF_M)
        # Learned spots (learning/learners/map_layout.py) are incomplete by nature: a repair may be at a
        # spot nobody has learned yet. Those maps take the exhaustive grid path with an explicit
        # 'unknown spot' probability; fully authored maps keep the classic landmark path.
        cands = list(self.map.generators) + list(self.map.exit_gates)
        self.learned_candidates = any(c.id.startswith(LEARNED_ID_PREFIX) for c in cands)
        n_gen = len(self.map.generators)
        self.p_unknown = 1.0 - min(0.9, max(0.1, n_gen / EXPECTED_GEN_SPOTS)) if self.learned_candidates else None
        self.pf = None
        self.past_events = []
        self._last_xy = None
        self.status = PoseStatus.NO_FIX if self.occ is not None else PoseStatus.NO_MAP
        self._was_locked = False
        self.outline = OutlineFields(self.map, self.occ) if self.occ is not None else None
        self._reset_grid(replay=True)

    # ------------------------------------------------------------------ bounds-only global mode
    @property
    def bounds_only(self) -> bool:
        """Grid path: map outline known and no candidates (outline alone), or only LEARNED candidates
        (outline + incomplete landmark knowledge)."""
        if not self.global_from_bounds or self.occ is None:
            return False
        return (self.gens is None and self.gates is None) or self.learned_candidates

    def _reset_grid(self, *, replay: bool = False) -> None:
        """(Re)start the start-pose grid for this trial; ``replay`` feeds the trial's steps so far (the
        map became known mid-trial)."""
        self._grid_confirmed = False
        self._est: tuple[float, float, float] | None = None  # placement being shown: (psi, origin x, origin y)
        self._est_mass, self._est_sigma, self._est_fresh = 0.0, GRID_CONFIRM_RADIUS_M, True
        self._grid_cache = (0.0, [])
        self._grid_readout_t = -1e9
        self._grid_agree = (-1e9, 0.0)
        if not self.bounds_only or self.occ is None:
            self.feed = None
            return
        # one grid per plausible turn scale (calibration prior); closures / flow re-weight them
        self.feed = KBankFeeder(self.occ, 1.0, self.turn.prior_sigma)
        self.feed.extra = self.turn.loglik_at
        if self.turn.informed and not self._in_bank(self.turn.mean()):
            self.feed.rebuild(self.turn.mean(), self.turn.std())
        if replay and self._steps:
            self.feed.steps = []
            for st in self._steps:
                self.feed.step(*st)
            self.feed.flush_all()
        self._grid_next_inject = self.feed.length + GRID_INJECT_EVERY_M

    def _in_bank(self, k: float) -> bool:
        assert self.feed is not None
        ks = self.feed.ks
        half = 0.5 * (float(ks[1] - ks[0]) if len(ks) > 1 else 0.02)
        return float(ks.min()) - half <= k <= float(ks.max()) + half

    def _grid_modes(self, ts_ns: int) -> list[Mode]:
        """Grid modes of the CURRENT position. The (few-ms) read-out runs at most every GRID_READOUT_S;
        in between, each mode is moved along the breadcrumb with its own heading offset."""
        assert self.feed is not None
        f = self.feed
        t = ts_ns / 1e9
        if t - self._grid_readout_t >= GRID_READOUT_S:
            self._grid_readout_t = t
            floor = 0.0 if self._grid_anchor else 0.02  # after the first generator: always the best guess
            self._grid_cache = (0.0, f.modes(n=4, radius_m=GRID_CONFIRM_RADIUS_M, min_mass=floor))
            self._grid_cache_xy = f.rel
            self._est_fresh = True  # new read-out: the shown placement may be reconsidered
        dx = f.x - self._grid_cache_xy[0]
        dy = f.y - self._grid_cache_xy[1]
        out = []
        for md in self._grid_cache[1]:
            r = math.radians(md.psi_deg)
            c, s = math.cos(r), math.sin(r)
            out.append(Mode(md.x + c * dx - s * dy, md.y + s * dx + c * dy, md.psi_deg, md.mass, md.sigma_m))
        return out

    def _seed_from_grid(self, m: int) -> None:
        """Replace ``m`` particles (all when no filter exists) with grid samples. Grid psi is relative
        to the feeder's turn scale: a particle with its own k gets psi shifted so both agree on the
        CURRENT heading."""
        assert self.feed is not None and self.occ is not None
        x, y, psi, kg = self.feed.sample(m, self.rng)
        ok = self.occ.is_walkable(x, y)
        if not ok.any():
            return
        x, y, psi, kg = x[ok], y[ok], psi[ok], kg[ok]
        ks = self.feed.ks
        jitter = 0.5 * float(ks[1] - ks[0]) / math.sqrt(3.0) if len(ks) > 1 else 0.3 * self.turn.prior_sigma
        k = np.clip(kg + self.rng.normal(0.0, jitter, len(x)), self.cfg.yaw_scale_min, self.cfg.yaw_scale_max)
        yaw_deg = self.input.snapshot().yaw_counts * self.dpc
        assert self.pf is not None
        self.pf.seed_points(x, y, psi + (kg - k) * yaw_deg, k=k)

    def _grid_pose(self, ts: int, yaw_counts: int) -> PoseEstimate:
        """Pose while the outline has not singled out one place: the grid's heaviest mode with the
        others as ghost rings (SEARCHING), or the honest relative breadcrumb (NO_FIX) while no mode
        stands out at all. Confirms (hands over to the particle filter) at GRID_CONFIRM_MASS."""
        assert self.feed is not None and self.occ is not None
        modes = self._grid_modes(ts)
        if not modes:
            self.status = PoseStatus.NO_FIX
            return PoseEstimate(
                ts_ns=ts, status=PoseStatus.NO_FIX, x=self.rel_x, y=self.rel_y,
                heading_deg=wrap_deg(yaw_counts * self.dpc), relative=True,
            )  # fmt: skip
        top = modes[0]  # the heaviest: only this one may confirm
        if top.mass >= GRID_CONFIRM_MASS and self.feed.grid.n_points >= 5:
            # one place holds most of the mass: reseed the filter from the grid and let it take over
            self._grid_confirmed = True
            self.pf = ParticleFilter(self.cfg, self.occ, self.rng, self.dpc)
            self._seed_from_grid(3 * self.pf.n)  # (>= n samples: replaces the whole population)
            self._turn_applied = None
            self._apply_turn_evidence(force=True)
            self._grid_next_inject = self.feed.length + GRID_INJECT_EVERY_M
            return self.current_pose(ts)
        top = self._shown_mode(modes)
        others = [md for md in modes if not self._same_placement(md, top)]
        # A cluster's own spread says how tight it is, not how likely: a weak one gets a wide halo.
        sigma = top.sigma_m if top.mass >= 0.5 else min(EST_SIGMA_MAX_M, top.sigma_m / math.sqrt(max(top.mass, 1e-3)))
        self.status = PoseStatus.SEARCHING
        return PoseEstimate(
            ts_ns=ts,
            status=PoseStatus.SEARCHING,
            x=top.x,
            y=top.y,
            heading_deg=wrap_deg(top.psi_deg + self.feed.heading_offset_deg(yaw_counts * self.dpc)),
            sigma_m=sigma,
            heading_sigma_deg=30.0,
            confidence=top.mass,
            hypotheses=tuple((round(md.x, 2), round(md.y, 2), round(md.mass, 4)) for md in (top, *others)),
            psi_deg=wrap_deg(top.psi_deg + (self.feed.k - 1.0) * yaw_counts * self.dpc),
            rel_xy=(self.rel_x, self.rel_y),
        )

    def _same_placement(self, a: Mode, b: Mode) -> bool:
        return (
            math.hypot(a.x - b.x, a.y - b.y) <= EST_SAME_M
            and abs(wrap_deg(a.psi_deg - b.psi_deg + 180.0) - 180.0) <= EST_SAME_DEG
        )

    def _shown_mode(self, modes: list[Mode]) -> Mode:
        """The placement to SHOW while the outline has not decided. The heaviest cluster changes with
        every few metres walked as long as nothing stands out; a dot that hops between them is worse
        than a slightly lighter one that stays put. So the placement being shown is kept until another
        holds EST_SWITCH_RATIO times its mass. Decided once per grid read-out (the mass look-up costs
        milliseconds); in between the shown placement just moves along the breadcrumb. (Confirming /
        LOCKED never looks at this.)"""
        assert self.feed is not None
        f = self.feed
        top = modes[0]
        kept: Mode | None = None
        if self._est is not None:
            psi, x0, y0 = self._est
            r = math.radians(psi)
            c, s = math.cos(r), math.sin(r)
            # where that placement puts the player now
            kept = Mode(x0 + c * f.x - s * f.y, y0 + s * f.x + c * f.y, psi, self._est_mass, self._est_sigma)
            if not self._est_fresh:
                return kept
            same = next((md for md in modes if self._same_placement(md, kept)), None)
            if same is None:
                mass = f.mass_near((kept.x, kept.y), GRID_CONFIRM_RADIUS_M)
                same = Mode(kept.x, kept.y, psi, mass, GRID_CONFIRM_RADIUS_M) if mass > 0.0 else None
            if same is not None and same.mass * EST_SWITCH_RATIO >= top.mass:
                top = same
        self._est_fresh = False
        r = math.radians(top.psi_deg)
        c, s = math.cos(r), math.sin(r)
        self._est = (top.psi_deg, top.x - (c * f.x - s * f.y), top.y - (s * f.x + c * f.y))
        self._est_mass, self._est_sigma = top.mass, top.sigma_m
        return top

    def _grid_step(self, yaw_deg: float, intent_deg: float, dist_m: float) -> None:
        f = self.feed
        if f is None or self.occ is None:
            return
        f.step(yaw_deg, intent_deg, dist_m)
        if self.pf is not None and f.length >= self._grid_next_inject and f.grid.n_points >= 3:
            # after the hand-over the outline keeps refreshing part of the filter (sensor resetting)
            self._grid_next_inject = f.length + GRID_INJECT_EVERY_M
            self._seed_from_grid(int(GRID_INJECT_FRAC * self.pf.n))

    def _grid_agreement(self, ts_ns: int, x: float, y: float) -> float:
        """Grid mass within GRID_CONFIRM_RADIUS_M of a map position (cached for GRID_READOUT_S)."""
        assert self.feed is not None
        t = ts_ns / 1e9
        if t - self._grid_agree[0] >= GRID_READOUT_S:
            self._grid_agree = (t, self.feed.mass_near((x, y), GRID_CONFIRM_RADIUS_M))
        return self._grid_agree[1]

    # ------------------------------------------------------------------ turn scale
    def _apply_turn_evidence(self, *, force: bool = False) -> None:
        """New turn-scale evidence: re-weight particles by their own k, widen/narrow the grid's
        tolerance, and rebuild the grid when the estimate moved away from the scale it integrates."""
        if self.pf is not None:
            cur = self.turn.loglik_at(self.turn.k)
            delta = cur if self._turn_applied is None else cur - self._turn_applied
            if force or float(np.max(np.abs(delta))) > 0.05:
                self.pf.update(np.interp(self.pf.k, self.turn.k, delta))
                self.pf.maybe_resample()
                self._turn_applied = cur
        f = self.feed
        if f is not None:
            self._grid_readout_t = -1e9  # slice weights changed
            self._grid_agree = (-1e9, 0.0)
            k = self.turn.mean()
            if not self._in_bank(k):  # the estimate left the bank's span: re-centre (replays the trial)
                f.rebuild(k, max(self.turn.std(), REBUILD_K_FRAC))

    def _on_state(self, e: MatchStateChanged) -> None:
        if e.state == MatchState.IN_MATCH:
            if not self.in_match:
                self.input.reset_yaw()
                self._reset_breadcrumb()
                self.pf = None
                self.status = PoseStatus.NO_FIX if self.occ is not None else PoseStatus.NO_MAP
                self._was_locked = False
                self._pending_psi = None
                self.turn.reset_path()
                self._carry_t0 = None
                self._grid_anchor = False
                self._reset_grid()
            self.in_match = True
        else:
            self.in_match = not self.require_match_state

    def _reset_breadcrumb(self) -> None:
        self.rel_x = 0.0
        self.rel_y = 0.0
        self.rel_len = 0.0
        self._rel_t = 0.0
        self.rel_path: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.past_events: list[PastEvent] = []
        self._last_xy = None
        self._last_landmark_ns = {}
        self._steps = []
        self._last_repair_ns: int | None = None

    def _on_status(self, e: PlayerStatusObserved) -> None:
        if e.status == PlayerStatus.CARRIED and self.player_status != PlayerStatus.CARRIED:
            self._carry_t0 = self._rel_t
            if self.pf is not None:
                self.pf.begin_carry()
        if self.player_status == PlayerStatus.CARRIED and e.status != PlayerStatus.CARRIED:
            # The killer moved us by an unknown amount (<= carry speed x duration) while the breadcrumb
            # stood still: widen everything by that much instead of forgetting the outline evidence.
            secs = max(self._rel_t - self._carry_t0, 0.0) if self._carry_t0 is not None else 10.0
            radius = self.speeds.carried * secs
            self._carry_t0 = None
            self.turn.add_break(radius)
            if self.feed is not None:
                self.feed.carry(radius)
                self._grid_readout_t = -1e9
                self._grid_agree = (-1e9, 0.0)
        self.player_status = e.status

    def _on_motion(self, e: MotionObserved) -> None:
        self.translating_prob = float(min(max(e.translating_prob, 0.02), 0.995))
        self._flow_ns = e.ts_ns
        if e.yaw_rate_dps is not None and self.turn.flow_gain is not None:
            yaw_deg = self.input.snapshot().yaw_counts * self.dpc
            prev = self._flow_prev
            self._flow_prev = (e.ts_ns, yaw_deg)
            if prev is not None and 0 < e.ts_ns - prev[0] < 0.5e9:
                rate = (yaw_deg - prev[1]) / ((e.ts_ns - prev[0]) / 1e9)
                self.turn.flow(float(e.yaw_rate_dps), rate, e.quality)

    # ------------------------------------------------------------------ observations
    def _on_interaction(self, e: InteractionObserved) -> None:
        if not e.active:
            if self.interacting == e.kind:
                self.interacting = None
            return
        self.interacting = e.kind
        if e.kind in (InteractionKind.GENERATOR, InteractionKind.EXIT_GATE) and self.in_match:
            self._anchor_estimate()
        if e.kind == InteractionKind.GENERATOR and self.in_match:
            self._repair_closure(e.ts_ns)
            if self.turn.last_was_return and self.feed is not None:
                # Back at a generator repaired before: the spot evidence was applied then. Applying it
                # again treats one object as two independent observations - with an UNLEARNED generator
                # that made the outline grid confidently wrong (bench_global --spots: 23-56 % false
                # LOCKED before this guard).
                return
        if e.kind == InteractionKind.EXIT_GATE and self.gates is None:
            self._outline_gate(e.ts_ns, e.confidence)
        self._landmark(e.kind, e.ts_ns, e.confidence)

    def _anchor_estimate(self) -> None:
        """The player works on a generator or a gate: from here on the pane shows the best placement
        there is, as an estimate (see EST_SWITCH_RATIO). The find itself is marked through it."""
        if not self._grid_anchor:
            self._grid_anchor = True
            self._grid_readout_t = -1e9  # read the grid again now, without the mass floor

    def _repair_closure(self, ts_ns: int) -> None:
        """A repair start: the same generator may have been repaired before (loop closure -> turn scale)."""
        if self._last_repair_ns is not None and abs(ts_ns - self._last_repair_ns) < s_to_ns(LANDMARK_DEDUPE_S):
            return
        self._last_repair_ns = ts_ns
        if self.turn.repair():
            self._apply_turn_evidence(force=True)

    def _outline_gate(self, ts_ns: int, confidence: float) -> None:
        """Opening an exit gate on a map without gate candidates: the gates are in the outer wall."""
        if self.outline is None or self.occ is None:
            return
        last = self._last_landmark_ns.get(InteractionKind.EXIT_GATE)
        if last is not None and abs(ts_ns - last) < s_to_ns(LANDMARK_DEDUPE_S):
            return
        self._last_landmark_ns[InteractionKind.EXIT_GATE] = ts_ns
        w = max(0.2, min(1.0, confidence))
        yaw_deg = self.input.snapshot().yaw_counts * self.dpc
        if self.feed is not None:
            self.feed.field(self.outline.gate_here_grid, w, yaw_deg)
            self._grid_readout_t = -1e9
            self._grid_agree = (-1e9, 0.0)
        if self.pf is not None:
            self.pf.update(w * self.outline.gate_here_particles(self.pf.x, self.pf.y))
            self.pf.maybe_resample()

    def _on_sighted(self, e: ObjectSighted) -> None:
        """A gate seen at a bearing / range lies on the outline (maps without gate candidates)."""
        if e.kind != "exit_gate" or e.range_m is None or self.gates is not None or self.outline is None:
            return
        if not self.in_match or e.confidence < 0.3:
            return
        w = max(0.2, min(1.0, e.confidence)) * 0.5  # sightings repeat every frame: each counts a little
        yaw_deg = self.input.snapshot().yaw_counts * self.dpc
        bearing, rng_m = float(e.bearing_deg), float(e.range_m)
        outline = self.outline
        if self.feed is not None:
            self.feed.field(lambda g, rel, head: outline.gate_sighted_grid(g, rel, head, bearing, rng_m), w, yaw_deg)
            self._grid_readout_t = -1e9
        if self.pf is not None:
            heads = self.pf.world_heading(self.input.snapshot().yaw_counts)
            self.pf.update(w * outline.gate_sighted_particles(self.pf.x, self.pf.y, heads, bearing, rng_m))
            self.pf.maybe_resample()

    def _on_mark(self, e: UserMark) -> None:
        kind = {"generator": InteractionKind.GENERATOR, "exit_gate": InteractionKind.EXIT_GATE}.get(e.kind)
        if kind is not None:
            if self.in_match:
                self._anchor_estimate()
            self._landmark(kind, e.ts_ns, 0.9)

    def _landmark(self, kind: InteractionKind, ts_ns: int, confidence: float) -> None:
        lm = {InteractionKind.GENERATOR: self.gens, InteractionKind.EXIT_GATE: self.gates}.get(kind)
        if lm is None:
            return
        last = self._last_landmark_ns.get(kind)
        if last is not None and abs(ts_ns - last) < s_to_ns(LANDMARK_DEDUPE_S):
            return
        self._last_landmark_ns[kind] = ts_ns
        if self.grid is not None:
            self._grid_landmark(lm, confidence)
        else:
            self._landmark_fix(lm, confidence)

    def _grid_landmark(self, lm: LandmarkSet, confidence: float) -> None:
        """Landmark on the grid path: exhaustive mixture update incl. the 'unknown spot' component;
        after the hand-over the particle filter gets the same likelihood."""
        assert self.feed is not None and self.occ is not None
        area = self.occ.free_area_m2
        w = max(0.2, min(1.0, confidence))
        self.feed.landmark(lm, w, self.p_unknown)
        self._grid_readout_t = -1e9  # the posterior changed a lot: refresh the read-out now
        self._grid_agree = (-1e9, 0.0)
        if self.pf is not None:
            ll = near_candidates_loglik(
                self.pf.x,
                self.pf.y,
                lm.centers,
                lm.sigmas,
                standoff_m=lm.standoff_m,
                p_unknown=self.p_unknown,
                area_m2=area,
            )
            self.pf.update(w * ll)
            self.pf.maybe_resample()

    def _psi_prior(self) -> tuple[float, float] | None:
        if self._pending_psi is not None:
            return self._pending_psi
        if self.pf is not None:
            yaw = self.input.snapshot().yaw_counts
            est = self.pf.estimate(yaw)
            if est.mass > 0.6 and est.heading_sigma_deg < 20.0:
                return (wrap_deg(est.heading_deg - yaw * self.dpc), max(3.0 * est.heading_sigma_deg, 15.0))
        return None

    def _match(self, lm: LandmarkSet, psi_prior: tuple[float, float] | None = None):  # -> MatchResult
        assert self.matcher is not None
        return self.matcher.match(
            lm,
            (self.rel_x, self.rel_y),
            self.rel_len,
            self.rel_path,
            self._rel_t,
            self.past_events,
            psi_prior=psi_prior,
        )

    def _landmark_fix(self, lm: LandmarkSet, confidence: float) -> None:
        if self.occ is None or self.matcher is None:
            return
        res = self._match(lm, self._pending_psi)
        if self.pf is None:
            self.pf = ParticleFilter(self.cfg, self.occ, self.rng, self.dpc)
            k_idx, psi = res.sample(self.pf.n, self.rng)
            self.pf.seed_hypotheses(k_idx, psi, lm.centers, lm.sigmas, standoff_m=lm.standoff_m)
            self.status = PoseStatus.SEARCHING
        else:
            pf = self.pf
            ll = near_candidates_loglik(pf.x, pf.y, lm.centers, lm.sigmas, standoff_m=lm.standoff_m)
            ll *= max(0.2, min(1.0, confidence))
            peak = float(
                np.max(
                    near_candidates_loglik(
                        lm.centers[:, 0], lm.centers[:, 1], lm.centers, lm.sigmas, standoff_m=lm.standoff_m
                    )
                )
            )
            evidence = pf.update(ll)
            est = pf.estimate(self.input.snapshot().yaw_counts)
            k_mass = np.exp(res.logp).reshape(lm.centers.shape[0], -1).sum(axis=1)
            best_k = int(np.argmax(k_mass))
            disagree = math.hypot(est.x - lm.centers[best_k, 0], est.y - lm.centers[best_k, 1]) > DISAGREE_M
            if evidence < peak - INCONSISTENT_EVIDENCE:
                frac = 0.8
            elif disagree and k_mass[best_k] > 0.5:
                frac = 0.6
            else:
                frac = 0.15
            log.debug(
                "landmark fix: evidence %.1f peak %.1f matcher best k=%d mass %.2f -> inject %.0f%%",
                evidence,
                peak,
                best_k,
                k_mass[best_k],
                100 * frac,
            )
            k_idx, psi = res.sample(int(frac * pf.n), self.rng)
            pf.seed_hypotheses(k_idx, psi, lm.centers, lm.sigmas, standoff_m=lm.standoff_m, frac=frac)
        self.pf.maybe_resample()
        self.past_events.append(PastEvent((self.rel_x, self.rel_y), self.rel_len, lm))

    def _on_user_fix(self, e: UserFix) -> None:
        if self.occ is None or self.matcher is None:
            return
        lm = LandmarkSet(np.array([e.pos_m], dtype=np.float64), np.array([max(e.radius_m / 2.0, 0.5)]), 0.0)
        res = self._match(lm, self._psi_prior())
        self.pf = ParticleFilter(self.cfg, self.occ, self.rng, self.dpc)
        k_idx, psi = res.sample(self.pf.n, self.rng)
        self.pf.seed_hypotheses(k_idx, psi, lm.centers, lm.sigmas, standoff_m=0.0)
        self.past_events.append(PastEvent((self.rel_x, self.rel_y), self.rel_len, lm))
        self.status = PoseStatus.SEARCHING

    def _on_heading_fix(self, e: UserHeadingFix) -> None:
        yaw = self.input.snapshot().yaw_counts
        if self.pf is None:
            self._pending_psi = (wrap_deg(e.heading_deg - yaw * self.dpc), e.sigma_deg)
            return
        self.pf.update(heading_loglik(self.pf.world_heading(yaw), e.heading_deg, e.sigma_deg))
        self.pf.maybe_resample()

    # ------------------------------------------------------------------ tick
    def _on_tick(self, e: Tick) -> None:
        last = self._last_tick_ns
        self._last_tick_ns = e.ts_ns
        if last is None or not self.in_match:
            return
        dt = min(max(ns_to_s(e.ts_ns - last), 0.0), 0.25)
        if e.ts_ns - self._flow_ns > FLOW_STALE_S * 1e9:
            self.translating_prob = 1.0
        snap = self.input.snapshot()
        cmd = command_from_input(
            snap,
            dt,
            status=self.player_status,
            interacting=self.interacting is not None,
            translating_prob=self.translating_prob,
            speeds=self.speeds,
        )
        self._rel_t += dt
        moving = cmd.translating_prob >= MOVING_GATE
        if moving and cmd.gait not in (Gait.IDLE, Gait.LOCKED, Gait.CARRIED) and cmd.intent_deg is not None:
            yaw_deg = snap.yaw_counts * self.dpc
            h = math.radians(yaw_deg + cmd.intent_deg)
            d = cmd.speed_mps * dt
            self.rel_x += math.sin(h) * d
            self.rel_y -= math.cos(h) * d
            self.rel_len += d
            if self._rel_t - self.rel_path[-1][0] >= 0.1:
                self.rel_path.append((self._rel_t, self.rel_x, self.rel_y))
                if len(self.rel_path) > 4000:
                    self.rel_path = self.rel_path[-3000:]
            self._steps.append((yaw_deg, cmd.intent_deg, d))
            self.turn.step(yaw_deg, cmd.intent_deg, d)
            self._grid_step(yaw_deg, cmd.intent_deg, d)
        if self.pf is not None:
            self.pf.predict(cmd)
            self.pf.maybe_resample()
        if self.feed is not None:
            self.feed.tick()
        if self.turn.flow_gain is not None and self._rel_t - self._turn_apply_t >= TURN_APPLY_S:
            self._turn_apply_t = self._rel_t
            self._apply_turn_evidence()
        if e.ts_ns - self._last_pub_ns >= self.publish_period_ns:
            self._last_pub_ns = e.ts_ns
            pose = self.current_pose(e.ts_ns)
            if self.bus is not None:
                self.bus.publish(pose)

    # ------------------------------------------------------------------ output
    def current_pose(self, ts_ns: int | None = None) -> PoseEstimate:
        ts = self.clock.now_ns() if ts_ns is None else ts_ns
        snap = self.input.snapshot()
        if self.grid is not None and not self._grid_confirmed:
            return self._grid_pose(ts, snap.yaw_counts)
        if self.pf is None:
            return PoseEstimate(
                ts_ns=ts,
                status=self.status,
                x=self.rel_x,
                y=self.rel_y,
                heading_deg=wrap_deg(snap.yaw_counts * self.dpc),
                relative=True,
            )
        est = self.pf.estimate(snap.yaw_counts)
        # Hysteresis: keep reporting the cluster we reported last unless another clearly outweighs
        # it - a marker that flips between two hypotheses every frame is unreadable at a glance.
        chosen = est.clusters[0] if est.clusters else None
        if chosen is not None and self._last_xy is not None:
            for c in est.clusters:
                if math.hypot(c.x - self._last_xy[0], c.y - self._last_xy[1]) < 5.0 and c.mass >= 0.7 * chosen.mass:
                    chosen = c
                    break
        x, y = (chosen.x, chosen.y) if chosen else (est.x, est.y)
        sigma = chosen.sigma_m if chosen else est.sigma_m
        mass = chosen.mass if chosen else est.mass
        heading = chosen.heading_deg if chosen else est.heading_deg
        hsig = chosen.heading_sigma_deg if chosen else est.heading_sigma_deg
        self._last_xy = (x, y)
        locked = mass >= 0.75 and sigma <= 3.0
        if locked and self.feed is not None and self._grid_agreement(ts, x, y) < GRID_CONFIRM_MASS:
            # Outline path: the filter alone may have collapsed onto a pose the outline still finds
            # only one of several plausible ones (e.g. after an unsettled turn rate bent the route).
            # LOCKED needs both to agree; a wrong LOCKED is the worst output we can give.
            locked = False
        if locked:
            status = PoseStatus.LOCKED
        elif self._was_locked and sigma > 12.0:
            status = PoseStatus.LOST
        elif mass >= 0.4 and sigma <= 6.0:
            status = PoseStatus.CONVERGING
        else:
            status = PoseStatus.SEARCHING
        hyps = est.hypotheses
        if status == PoseStatus.LOCKED:
            self._was_locked = True
        self.status = status
        others = tuple(h for h in hyps if math.hypot(h[0] - x, h[1] - y) > 1.0)
        return PoseEstimate(
            ts_ns=ts,
            status=status,
            x=x,
            y=y,
            heading_deg=heading,
            sigma_m=sigma,
            heading_sigma_deg=hsig,
            confidence=mass,
            hypotheses=((round(x, 2), round(y, 2), round(mass, 4)), *others),
            psi_deg=wrap_deg(heading - snap.yaw_counts * self.dpc),
            rel_xy=(self.rel_x, self.rel_y),
        )
