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

import bisect
import dataclasses
import logging
import math
import time
from collections import deque

import numpy as np

from ..core.bus import EventBus
from ..core.clock import Clock, ns_to_s, s_to_ns
from ..core.events import (
    GenCounterObserved,
    HeadingAnchorObserved,
    InputFocusChanged,
    InteractionKind,
    InteractionObserved,
    KeyEvent,
    MapCleared,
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
    TrialCue,
    TrialCueObserved,
    UserFix,
    UserHeadingFix,
    UserMapOverride,
    UserMark,
)
from ..core.geometry import wrap_deg
from ..input.input_state import InputSnapshot, InputState
from ..input.keymap import KeyMap
from ..world.map_model import MapData, SpawnCandidate
from ..world.map_registry import MapRegistry
from . import camera_owner, exit_tail, grid_feed
from .display import (
    DISPLAY_DOT,
    DISPLAY_NONE,
    REASON_CATCHING_UP,
    REASON_FLOORS,
    REASON_NOFIT,
    REASON_UNSURE,
    REASON_WAIT_GEN,
    DisplayGovernor,
    Placement,
)
from .global_match import Mode, StartPoseGrid
from .grid_feed import KBankFeeder, extent_fits
from .measurements import EXIT_GATE_STANDOFF_M, GENERATOR_STANDOFF_M, heading_loglik, near_candidates_loglik
from .motion_model import Gait, MotionCommand, SurvivorSpeeds, command_from_input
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
# ABSOLUTE fit of the route to the outline (round 3, 2026-11-10). The grid's posterior is normalised:
# when the dead-reckoned route fits inside the map under NO placement (a wrong turn rate: the owner's
# Mother's Dwelling trial, route 431 x 487 m on a 112 x 96 m map) the least-bad edge-hugging placements
# still end up with ~100 % of the mass, and the grid confirmed them -> CONVERGING / LOCKED on nonsense.
# The misfit is what the BEST placement pays for the last FIT_WINDOW_M of outline points (global_match:
# StartPoseGrid.misfit); a route that fits pays ~0 (tools: scratch diag, docs/LOCALIZATION.md round 3).
FIT_WINDOW_M = 160.0
FIT_MIN_M = 60.0  # no verdict on less route than this
FIT_BAD_NATS = 8.0  # the route does not fit: NO_FIX, no hand-over, the filter is dropped, the bank refits
# A map with more than one floor is ONE outline (the footprint of all floors) to everything here: the same
# (x, y) is two places, the published scale of the first such map is in doubt (Midwich: the recorded route
# spans 77 m on a 64 m footprint) and no bench has a false-LOCKED row for them. Until a floor state and
# that row exist, such a map gets an AREA at most: never a dot, never LOCKED (review 10).
MULTI_FLOOR_AREA_ONLY = True
FIT_OK_NATS = 3.0  # fits (real trials at the learned rate: <= 1.4); the most hand-over / LOCKED / CONVERGING allow
FIT_CLEAR_M = 80.0  # after "does not fit", it must fit again for this much route before anything is shown
# Turn-scale self-recovery: "the route must fit the map" is evidence about k. When nothing fits, a NEW,
# wider bank around the best-fitting scale replays the last REFIT_TAIL_M of route (queued work).
REFIT_MAX = 3  # per trial
REFIT_TAIL_M = 160.0
REFIT_SIGMA_MIN = 0.10
REFIT_SIGMA_MAX = 0.35
REFIT_K_MIN = 0.3  # bank slices stay above this turn scale (a mirrored / near-zero rate is never "fitted")
# Extent test (grid_feed.extent_fits): independent of the grid's 40 m re-anchoring (which lets any route
# "fit" stretch by stretch), the last 200 m / 600 m of route must fit the map's bounding box under some
# rotation, with the drift tolerance of that length. Necessary, not sufficient - it catches gross errors.
EXTENT_WINDOWS_M = (200.0, 600.0)
EXTENT_EVERY_M = 10.0
EXTENT_SCAN_K = np.geomspace(0.3, 3.0, 41)  # scales scanned when the bank's do not fit (refit centre)
OFFMAP_SNAP_M = 3.0  # a published map dot off the walkable area moves to the nearest walkable cell this close,
#                      further away it is not published (NO_FIX for that tick)
# The owner's "outer wall first" habit (settings.localization.wall_first, opt-in): the first time the player
# is blocked while pushing forward before the first generator, he is most likely at the OUTER wall, facing it.
WALL_BLOCK_S = 0.6  # input says moving, optical flow says not, for this long
WALL_WEIGHT = 1.0
# Round 4: every published pose says what the pane may DRAW (localization/display.py): nothing, soft regions
# or a dot. The governor can only be more careful than the status. False = the round-3 output (display "").
DISPLAY_GOVERNOR = True
ROUTE_SINCE_S = 40.0  # route_points default: the trail of the last ~40 s ...
ROUTE_MAX_POINTS = 160  # ... in at most this many points
# Round 5 (2026-12-14, lane m10/marks-to-lock): the player's own marks on maps WITHOUT candidates.
# F10 "I am at an exit gate switch" = the outline band (outline.gate_here_*), exactly like a perceived gate
# interaction; before, a mark only fed the candidate path and was dropped on outline-only maps.
MARK_GATE_ON_OUTLINE = True
# F9 "I am at a generator" = a repair start for the turn-scale loop closure (turn_scale.repair: same / different
# generator mixture), de-duplicated with a perceived repair within LANDMARK_DEDUPE_S.
MARK_GEN_CLOSURE = True
# A generator worked on (F9 or the repair label) = the player stands INSIDE the outline by a capsule
# (outline.gen_inside_*). Weak; see docs/LOCALIZATION.md round 5 for the bench that decides the switch.
GEN_INSIDE_FIELD = False
MARK_CONFIDENCE = 0.9  # a hotkey mark's weight (as before round 5); the gate / inside likelihoods are mixtures anyway
# An F10 says "exit gate" by the player's word alone - and the first real one (Thompson House, 2026-12-14)
# sits 16 m inside the wall under the only placement the picture supports: pressed from a distance, or not
# at a gate. So a gate MARK counts half (one reading then moves the odds by at most ~1.6 nats, a factor of
# 5); a gate the HUD saw being opened counts in full, and tops up a mark made at the same place (review 9).
MARK_GATE_WEIGHT = 0.5
GATE_SAME_M = 10.0  # gate evidence within this much breadcrumb distance of an earlier one = the same gate visit
GEN_SAME_M = 5.0  # generator evidence this close to an earlier one = the same generator (turn_scale.SAME_VISIT_M)
# own statuses of a living player (a DEAD reading followed by one of these was a misread; exit tail)
LIVING_STATUSES = frozenset(
    {PlayerStatus.HEALTHY, PlayerStatus.INJURED, PlayerStatus.DOWNED, PlayerStatus.CARRIED, PlayerStatus.HOOKED}
)
# Round 6 (lane m11/placement): TENURE before LOCKED - a heading-consistency veto. Both known false LOCKEDs under
# full realism (bench_global seed 3002 on the square outline: 72 m wrong, heading 88 deg off; bench_localization
# seed 1010 on the authored arena: 41 m wrong, heading 157 deg off) are the same story: unmodelled heading jumps
# (+ a speed burst) killed the true hypotheses, then ONE cut (a wall, a generator fix) concentrated the mass on a
# rotated twin, and LOCKED followed 8-20 s / 15-30 m later with no new evidence in between (after a hand-over the
# filter's mass is the grid's mass it was seeded with - not a second opinion). LOCKED now needs the placement it
# reports to have stayed the same placement - its position following the breadcrumb within LOCK_TENURE_SAME_M per
# step and its rotation (psi) within LOCK_TENURE_SAME_DEG - with at least LOCK_TENURE_MASS for LOCK_TENURE_M of
# walking, OR it survived NEW evidence about where (a fix against known generator / gate spots, an outline gate
# reading - not an F9 on an outline map, which only feeds the turn-scale closures) that arrived at least
# LOCK_CONFIRM_MIN_M of walking after it began to be held (the authored bench's trials end at their 4th fix: metres
# alone cost 28 of 29 locks; the evidence that made the placement heavy does not confirm it). A carry or a change
# of placement / rotation restarts the count. Only the STATUS changes (the pose, the accuracy and CONVERGING are
# untouched). docs/LOCALIZATION.md "Round 6" has the bench.
LOCK_TENURE_M = 40.0  # one re-anchor stretch of new route (global_match.REANCHOR_M)
LOCK_CONFIRM_MIN_M = 10.0  # evidence this soon after the hold began is the evidence that made it (seed 3002: the F10)
LOCK_TENURE_MASS = 0.4  # the CONVERGING mass: below it the placement is not "held"
LOCK_TENURE_SAME_M = 5.0  # GRID_CONFIRM_RADIUS_M
LOCK_TENURE_SAME_DEG = 20.0  # EST_SAME_DEG
# ... OR it is a PREDICTION a fix against known spots tested: the placement the filter reports right after the
# fix was already one of its clusters BEFORE the fix (>= LOCK_PRIOR_MASS, carried forward along the breadcrumb by
# its own psi) AND the fix by itself left it at the LOCKED mass (LOCK_PRIOR_MIN_MASS, judged on the first pose
# after the fix: mass that creeps up later without evidence is not the fix's). A placement the fix CREATED (the
# matcher re-seeds near the spots it fits) is a postdiction; seed 1010's rotated twin existed before its fix but
# was left at 0.73 and reached 0.75 8 s later with nothing new. Both must still survive more evidence or
# LOCK_TENURE_M. Most authored trials hold their placement only from the 4th fix on (mass < LOCK_TENURE_MASS
# before it), so "held before the fix" alone kept 8 of their 29 locks. Measured and rejected: the fix's own
# likelihood ratio between the held cluster and its best rival (correct confirmations 0.04-8 nats, wrong ones
# under --realism up to 5.5) and how well the cluster predicted the fix (wrong ones up to -0.5 nats of the best).
LOCK_PRIOR_MASS = 0.05  # a cluster this light is still a hypothesis (estimate() drops below 0.02)
LOCK_PRIOR_HYPS = 6  # clusters looked at before a fix
LOCK_PRIOR_MIN_MASS = 0.75  # ... and the fix by itself left it this heavy (the LOCKED mass)
# Round 7 (lane m12/motion): the wrong DOT. On the authored arena under --realism (seeds 7000-7199, chosen there)
# 67 of 180 runs with a dot showed one > 20 m wrong, 66 of them through CONVERGING (mass >= 0.4, sigma <= 6: drawn
# as a dot without the governor) - rotated twins after the true hypothesis died (heading jumps, count bursts,
# obstacles); wrong and right CONVERGING dots differ in heading error (median 99 vs 4 deg), not in mass, fixes or
# time since a fix. DOT_NEEDS_CONFIRMED draws a dot only for the placement the LOCKED test confirmed (``_hold``:
# held LOCK_TENURE_M, survived evidence, or tested by a fix); any other dot becomes an area. Bench rows in
# docs/LOCALIZATION.md "Round 7".
DOT_NEEDS_CONFIRMED = True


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
        wall_first: bool = False,
    ) -> None:
        self.clock = clock
        self.wall_first = wall_first  # the player's "outer wall first" habit is switched on (settings)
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
        self._nofit = False  # the route fits inside the map under no placement of the bank (see FIT_*)
        self._misfit = 0.0
        self._fit_t = -1e9
        self._refits = 0
        self._k_refit = False  # the bank's span is governed by the fit (refit), not by the turn estimator
        self._wall_used = False
        self._blocked_s = 0.0
        self._extent_len, self._extent_ok, self._good_since = -1e9, True, None
        self._box = (0.0, 0.0)  # walkable bounding box of the map (w, h)
        self.diag: dict[str, int] = dict.fromkeys(
            ("nofit", "refits", "offmap_snapped", "offmap_dropped", "nofit_dropped_filter"), 0
        )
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
        # LOCK_TENURE: (x, y, psi, rel x, rel y, route length when this placement started being held)
        self._tenure: tuple[float, float, float, float, float, float] | None = None
        self._evidence_len = -1e9  # route length at the last evidence about where (LOCK_CONFIRM_MIN_M)
        # LOCK_PRIOR: the clusters (x, y, psi) and the breadcrumb (rel x, rel y) just before the last fix against
        # known spots, until the next _hold call judges the placement the fix left; whether the held one passed
        self._tested: tuple[float, float, list[tuple[float, float, float]]] | None = None
        self._tenure_tested = False
        self._confirmed_xy: tuple[float, float] | None = None
        self.diag_lock: dict[str, int] = {"tenure_vetoes": 0, "tenure_restarts": 0, "tested_confirms": 0}
        self.diag_tested: list[float] = []  # LOCK_PRIOR: mass right after the fix of each tested placement
        self._last_landmark_ns: dict[InteractionKind, int] = {}
        self.display = DisplayGovernor()
        self._gov_in: tuple | None = None  # what _pose saw for the governor: ("grid", modes) / ("pf", clusters, k)
        self._gov_fresh = False  # a new grid read-out since the governor last looked
        self._gov_mass_cache: tuple[float, float, float, float] = (-1.0, 0.0, 0.0, 0.0)
        self.publish_ms: deque[float] = deque(maxlen=20000)  # governor cost per publish (benches read it)
        # (x, y, psi in the route frame at turn scale k, k, steps so far) of the last published map pose
        self._route_basis: tuple[float, float, float, float, int] | None = None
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
        self._yaw_span = (lo, hi)  # restored at every trial start (a refit may widen it for one trial)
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
        bus.subscribe(MapCleared, lambda e: self.clear_map())
        bus.subscribe(UserMapOverride, lambda e: self.set_map(e.map_id))
        bus.subscribe(MatchStateChanged, self._on_state)
        for t in (KeyEvent, MouseDelta, MouseButton, InputFocusChanged):
            bus.subscribe(t, self.input.apply)
        bus.subscribe(PlayerStatusObserved, self._on_status)
        bus.subscribe(MotionObserved, self._on_motion)
        bus.subscribe(InteractionObserved, self._on_interaction)
        bus.subscribe(ObjectSighted, self._on_sighted)
        bus.subscribe(HeadingAnchorObserved, self._on_anchor)
        bus.subscribe(UserMark, self._on_mark)
        bus.subscribe(UserFix, self._on_user_fix)
        bus.subscribe(UserHeadingFix, self._on_heading_fix)
        bus.subscribe(Tick, self._on_tick)
        bus.subscribe(TrialCueObserved, self._on_cue)
        bus.subscribe(GenCounterObserved, self._on_gen_counter)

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
        self.display.reset()
        if self.occ is not None:
            rows = np.flatnonzero(self.occ.walkable.any(axis=1))
            cols = np.flatnonzero(self.occ.walkable.any(axis=0))
            self._box = ((cols[-1] - cols[0] + 1) * self.occ.res, (rows[-1] - rows[0] + 1) * self.occ.res)
        self._reset_grid(replay=True)

    # ------------------------------------------------------------------ bounds-only global mode
    @property
    def bounds_only(self) -> bool:
        """Grid path: map outline known and no candidates (outline alone), or only LEARNED candidates
        (outline + incomplete landmark knowledge)."""
        if not self.global_from_bounds or self.occ is None:
            return False
        return (self.gens is None and self.gates is None) or self.learned_candidates

    def clear_map(self) -> None:
        """The map held so far was the previous trial's (``MapCleared``): back to NO_MAP. The breadcrumb
        of the trial in progress is kept - ``set_map`` replays it once this trial's map is known."""
        if self.map is None:
            return
        self.map = None
        self.occ = None
        self.matcher = None
        self.gens = None
        self.gates = None
        self.learned_candidates = False
        self.p_unknown = None
        self.pf = None
        self.outline = None
        self._box = (0.0, 0.0)
        self._last_xy = None
        self.status = PoseStatus.NO_MAP
        self._was_locked = False
        self.display.reset()
        self._reset_grid()

    def _reset_grid(self, *, replay: bool = False) -> None:
        """(Re)start the start-pose grid for this trial; ``replay`` feeds the trial's steps so far (the
        map became known mid-trial)."""
        self._grid_confirmed = False
        self._nofit, self._misfit, self._fit_t = False, 0.0, -1e9
        self._refits, self._k_refit, self._refit_len = 0, False, -1e9
        self._extent_len, self._extent_ok, self._good_since = -1e9, True, None
        self.cfg.yaw_scale_min, self.cfg.yaw_scale_max = self._yaw_span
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
            self._gov_fresh = True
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
        yaw_deg = self._snap().yaw_counts * self.dpc
        assert self.pf is not None
        self.pf.seed_points(x, y, psi + (kg - k) * yaw_deg, k=k)

    def _grid_pose(self, ts: int, yaw_counts: int) -> PoseEstimate:
        """Pose while the outline has not singled out one place: the grid's heaviest mode with the
        others as ghost rings (SEARCHING), or the honest relative breadcrumb (NO_FIX) while no mode
        stands out at all. Confirms (hands over to the particle filter) at GRID_CONFIRM_MASS."""
        assert self.feed is not None and self.occ is not None
        # Nothing fits (or a refit's replay is still being worked off): no placement is worth showing.
        modes = [] if self._nofit or self.feed.catching_up else self._grid_modes(ts)
        if not modes:
            self.status = PoseStatus.NO_FIX
            return self._relative_pose(ts, yaw_counts)
        top = modes[0]  # the heaviest: only this one may confirm
        if top.mass >= GRID_CONFIRM_MASS and self.feed.grid.n_points >= 5 and self._fit_ok():
            # one place holds most of the mass: reseed the filter from the grid and let it take over
            self._grid_confirmed = True
            self.pf = ParticleFilter(self.cfg, self.occ, self.rng, self.dpc)
            self._seed_from_grid(3 * self.pf.n)  # (>= n samples: replaces the whole population)
            self._turn_applied = None
            self._apply_turn_evidence(force=True)
            self._grid_next_inject = self.feed.length + GRID_INJECT_EVERY_M
            return self.current_pose(ts)
        self._gov_in = ("grid", modes)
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

    def _relative_pose(self, ts: int, yaw_counts: int, status: PoseStatus = PoseStatus.NO_FIX) -> PoseEstimate:
        """The honest answer while no map position is worth showing: the breadcrumb, in its own frame."""
        return PoseEstimate(
            ts_ns=ts, status=status, x=self.rel_x, y=self.rel_y,
            heading_deg=wrap_deg(yaw_counts * self.dpc), relative=True,
        )  # fmt: skip

    # ------------------------------------------------------------------ absolute fit / turn-scale refit
    def _fit_ok(self) -> bool:
        """The route fits the map well enough for a hand-over, CONVERGING or LOCKED (True off the grid path)."""
        if self.feed is None:
            return True
        return not self._nofit and not self.feed.catching_up and self._misfit <= FIT_OK_NATS and self._extent_ok

    def _update_fit(self, ts_ns: int) -> None:
        """Absolute evidence test, at most every GRID_READOUT_S: how much does the BEST placement pay to
        keep the last FIT_WINDOW_M of route inside the map? A lot = no placement fits = the turn rate (or
        the map) is wrong: show nothing, drop a handed-over filter, and look for a turn scale that fits."""
        f = self.feed
        if f is None:
            return
        t = ts_ns / 1e9
        if t - self._fit_t < GRID_READOUT_S:
            return
        self._fit_t = t
        if self.rel_len - self._extent_len >= EXTENT_EVERY_M:
            self._extent_len = self.rel_len
            self._extent_ok = bool(self._extent_fits(f.ks).any())
        if f.catching_up or f.length < FIT_MIN_M:
            return  # verdict unchanged until there is enough (processed) route
        self._misfit = f.misfit(FIT_WINDOW_M)
        good = self._misfit <= FIT_OK_NATS and self._extent_ok
        if not good:
            self._good_since = None
        elif self._good_since is None:
            self._good_since = self.rel_len
        if self._misfit >= FIT_BAD_NATS or not self._extent_ok:
            if not self._nofit:
                self._nofit = True
                self.diag["nofit"] += 1
                if self._grid_confirmed:  # the filter was seeded from a placement that no longer fits
                    self._grid_confirmed = False
                    self.pf = None
                    self._was_locked = False
                    self.diag["nofit_dropped_filter"] += 1
            if f.length >= self._refit_len + 0.5 * REFIT_TAIL_M:
                self._refit()
        elif self._nofit and self._good_since is not None and self.rel_len - self._good_since >= FIT_CLEAR_M:
            self._nofit = False  # fitted again for FIT_CLEAR_M of route on end
            self._grid_readout_t = -1e9

    _refit_len = -1e9  # route length (of the bank) at the last refit

    def _extent_fits(self, ks: np.ndarray) -> np.ndarray:
        """Per turn scale: do the last EXTENT_WINDOWS_M of route fit the map's bounding box under some
        rotation (grid_feed.extent_fits)? Carries inside a window loosen it by their radius."""
        assert self.feed is not None
        ok = np.ones(len(ks), dtype=bool)
        for w in EXTENT_WINDOWS_M:
            carried = sum(r for at, r in self._carries if at >= self.rel_len - w)
            ok &= extent_fits(self.feed.steps, ks, w, self._box, carried)
        return ok

    def _refit(self) -> None:
        """No scale of the bank fits: a new, wider bank (REFIT_*). Centre: when the route's extent rules
        out every scale of the bank, the middle of the nearest run of scales whose extent fits (a scan
        of EXTENT_SCAN_K); else the slice that pays the least misfit. If no scale at all fits, there is
        nothing to refit to: NO_FIX stays (honest)."""
        f = self.feed
        if f is None or self._refits >= REFIT_MAX:
            return
        sigma = min(max(2.0 * f.prior_sigma, REFIT_SIGMA_MIN), REFIT_SIGMA_MAX)
        if not self._extent_ok:
            mask = self._extent_fits(EXTENT_SCAN_K)
            if not mask.any():
                self._refit_len = f.length  # look again after another half tail of route
                return
            idx = np.flatnonzero(mask)
            i = int(idx[np.argmin(np.abs(np.log(EXTENT_SCAN_K[idx] / f.k_center)))])  # nearest feasible scale
            lo = hi = i
            while lo > 0 and mask[lo - 1]:
                lo -= 1
            while hi + 1 < len(mask) and mask[hi + 1]:
                hi += 1
            k_lo, k_hi = float(EXTENT_SCAN_K[lo]), float(EXTENT_SCAN_K[hi])
            k_best = 0.5 * (k_lo + k_hi)
            sigma = min(max(0.25 * (k_hi - k_lo), REFIT_SIGMA_MIN), REFIT_SIGMA_MAX)
        else:
            by = f.misfit_by_slice(FIT_WINDOW_M)
            k_best = min(by, key=lambda kv: kv[1])[0]
        sigma = max(min(sigma, 0.5 * (k_best - REFIT_K_MIN)), 0.05)  # the bank's low edge stays above REFIT_K_MIN
        k_c = max(k_best, REFIT_K_MIN + 2.0 * sigma)
        log.info("route fits the map under no turn scale of the bank: refit around k=%.2f +- %.2f", k_c, sigma)
        f.refit(k_c, sigma, REFIT_TAIL_M)
        self._refits += 1
        self.diag["refits"] += 1
        self._k_refit = True
        self._refit_len = f.length
        # particles seeded after a hand-over must be able to carry the bank's scales
        lo, hi = float(f.ks.min()), float(f.ks.max())
        self.cfg.yaw_scale_min = max(0.2, min(self.cfg.yaw_scale_min, lo - 0.5 * sigma))
        self.cfg.yaw_scale_max = max(self.cfg.yaw_scale_max, hi + 0.5 * sigma)
        self._est = None
        self._grid_cache = (0.0, [])
        self._grid_readout_t = -1e9
        self._grid_agree = (-1e9, 0.0)
        self._grid_next_inject = f.length + GRID_INJECT_EVERY_M

    # ------------------------------------------------------------------ the dot stays on the map
    def _keep_on_map(self, p: PoseEstimate, yaw_counts: int) -> PoseEstimate:
        """A published map position lies on the walkable area: a dot up to OFFMAP_SNAP_M off it moves to
        the nearest walkable cell; further away the pose is not published (relative NO_FIX this tick)."""
        if p.relative or self.occ is None:
            return p
        spot = self.occ.nearest_walkable(p.x, p.y, OFFMAP_SNAP_M)
        if spot is None:
            spot = self._exit_spot(p.x, p.y)
            if spot is not None:
                self.diag["exit_held"] = self.diag.get("exit_held", 0) + 1
        if spot is None:
            self.diag["offmap_dropped"] += 1
            return self._relative_pose(p.ts_ns, yaw_counts)
        if spot != (p.x, p.y):
            self.diag["offmap_snapped"] += 1
            hyps = (
                ((round(spot[0], 2), round(spot[1], 2), p.hypotheses[0][2]), *p.hypotheses[1:]) if p.hypotheses else ()
            )
            return dataclasses.replace(p, x=spot[0], y=spot[1], hypotheses=hyps)
        return p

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
            if (
                self.occ is not None
                and self.occ.nearest_walkable(kept.x, kept.y, OFFMAP_SNAP_M) is None
                and self._exit_spot(kept.x, kept.y) is None
            ):
                # moved along the breadcrumb, the kept placement walked off the map: it is wrong
                kept, self._est = None, None
            elif not self._est_fresh:
                return kept
        if kept is not None:
            same = next((md for md in modes if self._same_placement(md, kept)), None)
            if same is None:
                mass = f.mass_near((kept.x, kept.y), GRID_CONFIRM_RADIUS_M)
                same = Mode(kept.x, kept.y, kept.psi_deg, mass, GRID_CONFIRM_RADIUS_M) if mass > 0.0 else None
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
            if not self._k_refit and not self._in_bank(k):  # left the bank's span: re-centre (replays the trial)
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
                self._wall_used, self._blocked_s = False, 0.0
                self.display.reset()
                self._reset_grid()
            self.in_match = True
        else:
            self.in_match = not self.require_match_state

    def _snap(self) -> InputSnapshot:
        """The input snapshot with HEADING counts: counts made while the camera is clamped (hooked) are
        dropped (``camera_owner``; the same rule as ``track.integrate`` offline)."""
        snap = self.input.snapshot()
        eff = self._cam_counts.update(
            snap.yaw_counts, camera_owner.DROP_CLAMPED_LIVE and camera_owner.is_clamped(self.player_status)
        )
        return snap if eff == snap.yaw_counts else dataclasses.replace(snap, yaw_counts=eff)

    def _reset_breadcrumb(self) -> None:
        self._cam_counts = camera_owner.CameraCounts()  # the trial starts at yaw 0 (input.reset_yaw)
        self.exit = exit_tail.ExitWatch()  # exit tail: from when the route may leave through the outer wall
        self._exit_open = False
        self.rel_x = 0.0
        self.rel_y = 0.0
        self.rel_len = 0.0
        self._rel_t = 0.0
        self.rel_path: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.past_events: list[PastEvent] = []
        self._last_xy = None
        self._tenure = None
        self._evidence_len = -1e9
        self._tested = None
        self._tenure_tested = False
        self.diag_tested = []
        self._last_landmark_ns = {}
        self._steps = []
        self._step_t: list[float] = []  # trial time (s) of each step in _steps (route_points)
        self._route_basis = None
        self._last_repair_ns: int | None = None
        self._carries: list[tuple[float, float]] = []  # (route length, radius) of each carry this trial
        self._gate_at: list[tuple[float, float]] = []  # breadcrumb points where gate evidence was applied
        self._gate_w: list[float] = []  # ... and with which weight (a mark: half; a perceived gate: its own)
        self._gen_at: list[tuple[float, float]] = []  # ... and generator-inside evidence
        self.diag_marks: dict[str, int] = dict.fromkeys(
            ("gate_applied", "gate_same", "gate_topped_up", "gen_applied", "gen_same"), 0
        )

    def _on_status(self, e: PlayerStatusObserved) -> None:
        if e.status == PlayerStatus.CARRIED and self.player_status != PlayerStatus.CARRIED:
            self._carry_t0 = self._rel_t
            if self.pf is not None:
                self.pf.begin_carry()
        if self.player_status == PlayerStatus.CARRIED and e.status != PlayerStatus.CARRIED:
            # The killer moved us by an unknown amount (<= carry speed x duration) while the breadcrumb
            # stood still: widen everything by that much instead of forgetting the outline evidence.
            secs = max(self._rel_t - self._carry_t0, 0.0) if self._carry_t0 is not None else 10.0
            radius = camera_owner.carry_radius(self.speeds.carried, secs, ended_on_hook=e.status == PlayerStatus.HOOKED)
            self._carry_t0 = None
            self.display.carry_ended(e.ts_ns / 1e9)
            keep = grid_feed.CARRY_PSI_KEEP if grid_feed.CARRY_LOSES_HEADING else 1.0
            self.disturb(psi_keep=keep, psi_sigma_deg=grid_feed.CARRY_PSI_SIGMA_DEG, radius_m=radius)
        if e.status == PlayerStatus.DEAD:
            self.exit.note_died()  # no way out in this trial (exit tail)
            self._exit_check()
        elif self.exit.died and e.status in LIVING_STATUSES:
            self.exit.note_alive()  # a living status after DEAD: the DEAD was a misread - the tail may reopen
            self._exit_check()
        self.player_status = e.status

    def disturb(self, *, psi_keep: float = 1.0, psi_sigma_deg: float = 0.0, radius_m: float = 0.0) -> None:
        """The breadcrumb frame broke NOW (round 7 hook): the player was moved by up to ``radius_m`` without
        the route following, and the heading was kept with probability ``psi_keep`` (blurred by
        ``psi_sigma_deg``), else lost (uniform). The end of a carry calls it; a camera cut / fall would too once
        lane m12/camera has measured one (nothing else calls it today)."""
        psi_keep = float(min(max(psi_keep, 0.0), 1.0))
        if self.pf is not None and psi_keep < 1.0:
            self.pf.lose_heading(psi_keep, psi_sigma_deg)
        self.turn.add_break(radius_m)
        self._tenure = None  # whatever was held must be earned again
        self._tested, self._tenure_tested = None, False
        self._carries.append((self.rel_len, radius_m))
        self._gate_at, self._gen_at = [], []  # the breadcrumb frame broke: "same place" is unknown now
        self._gate_w = []
        if self.feed is not None:
            self.feed.carry(radius_m, psi_keep, psi_sigma_deg)
            self._grid_readout_t = -1e9
            self._grid_agree = (-1e9, 0.0)

    def _on_motion(self, e: MotionObserved) -> None:
        self.translating_prob = float(min(max(e.translating_prob, 0.02), 0.995))
        self._flow_ns = e.ts_ns
        if e.yaw_rate_dps is not None and self.turn.flow_gain is not None:
            yaw_deg = self._snap().yaw_counts * self.dpc
            prev = self._flow_prev
            self._flow_prev = (e.ts_ns, yaw_deg)
            if prev is not None and 0 < e.ts_ns - prev[0] < 0.5e9:
                rate = (yaw_deg - prev[1]) / ((e.ts_ns - prev[0]) / 1e9)
                self.turn.flow(float(e.yaw_rate_dps), rate, e.quality)

    # ------------------------------------------------------------------ observations
    def _on_interaction(self, e: InteractionObserved) -> None:
        if e.active and e.kind == InteractionKind.EXIT_GATE:
            self._exit_moment("stop_exit_gate")
        if not e.active:
            if self.interacting == e.kind:
                self.interacting = None
            return
        self.interacting = e.kind
        self._work_at(e.kind, e.ts_ns, e.confidence)

    def _work_at(self, kind: InteractionKind, ts_ns: int, confidence: float, *, mark: bool = False) -> None:
        """The player works on (or, ``mark``: says he stands at) a generator / an exit gate. One path for
        the perceived interaction and the hotkey mark, so both are de-duplicated against each other."""
        if kind in (InteractionKind.GENERATOR, InteractionKind.EXIT_GATE) and self.in_match:
            self._anchor_estimate()
        if kind == InteractionKind.GENERATOR and self.in_match:
            returned = False
            if not mark or MARK_GEN_CLOSURE:
                self._repair_closure(ts_ns)
                returned = self.turn.last_was_return
            if GEN_INSIDE_FIELD and self.gens is None:
                self._outline_gen(ts_ns, confidence)
            if returned and self.feed is not None:
                # Back at a generator repaired before: the spot evidence was applied then. Applying it
                # again treats one object as two independent observations - with an UNLEARNED generator
                # that made the outline grid confidently wrong (bench_global --spots: 23-56 % false
                # LOCKED before this guard).
                return
        if (
            kind == InteractionKind.EXIT_GATE
            and self.gates is None
            and self.in_match
            and (not mark or MARK_GATE_ON_OUTLINE)
        ):
            self._outline_gate(ts_ns, confidence * MARK_GATE_WEIGHT if mark else confidence)
        self._landmark(kind, ts_ns, confidence)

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
        near = [
            i for i, (x, y) in enumerate(self._gate_at) if math.hypot(self.rel_x - x, self.rel_y - y) <= GATE_SAME_M
        ]
        if near:
            # the same gate again (five F10 presses, a resumed opening, a second visit): one object is one
            # observation - counting it twice would let a single (possibly wrong) gate reading dominate.
            # Only a STRONGER reading of it (the HUD sees the gate a mark only claimed) adds the difference.
            had = max(self._gate_w[i] for i in near)
            if w <= had + 1e-9:
                self.diag_marks["gate_same"] += 1
                return
            for i in near:
                self._gate_w[i] = w
            self.diag_marks["gate_topped_up"] += 1
            w -= had
        else:
            self._gate_at.append((self.rel_x, self.rel_y))
            self._gate_w.append(w)
            self.diag_marks["gate_applied"] += 1
        self._evidence_len = self.rel_len  # LOCK_TENURE: evidence about WHERE (an F9 on an outline map is not)
        yaw_deg = self._snap().yaw_counts * self.dpc
        if self.feed is not None:
            self.feed.field(self.outline.gate_here_grid, w, yaw_deg)
            self._grid_readout_t = -1e9
            self._grid_agree = (-1e9, 0.0)
        if self.pf is not None:
            self.pf.update(w * self.outline.gate_here_particles(self.pf.x, self.pf.y))
            self.pf.maybe_resample()

    def _seen_here(self, where: list[tuple[float, float]], radius_m: float) -> bool:
        return any(math.hypot(self.rel_x - x, self.rel_y - y) <= radius_m for x, y in where)

    def _outline_gen(self, ts_ns: int, confidence: float) -> None:
        """A generator worked on, on a map without generator candidates: the player stands inside the
        outline (GEN_INSIDE_FIELD; outline.gen_inside_*). Once per generator visit."""
        if self.outline is None or self.occ is None or self._seen_here(self._gen_at, GEN_SAME_M):
            if self.outline is not None:
                self.diag_marks["gen_same"] += 1
            return
        self._gen_at.append((self.rel_x, self.rel_y))
        self.diag_marks["gen_applied"] += 1
        self._evidence_len = self.rel_len
        w = max(0.2, min(1.0, confidence))
        yaw_deg = self._snap().yaw_counts * self.dpc
        if self.feed is not None:
            self.feed.field(self.outline.gen_inside_grid, w, yaw_deg)
            self._grid_readout_t = -1e9
            self._grid_agree = (-1e9, 0.0)
        if self.pf is not None:
            self.pf.update(w * self.outline.gen_inside_particles(self.pf.x, self.pf.y))
            self.pf.maybe_resample()

    def _on_sighted(self, e: ObjectSighted) -> None:
        """A gate seen at a bearing / range lies on the outline (maps without gate candidates)."""
        if e.kind != "exit_gate" or e.range_m is None or self.gates is not None or self.outline is None:
            return
        if not self.in_match or e.confidence < 0.3:
            return
        w = max(0.2, min(1.0, e.confidence)) * 0.5  # sightings repeat every frame: each counts a little
        yaw_deg = self._snap().yaw_counts * self.dpc
        bearing, rng_m = float(e.bearing_deg), float(e.range_m)
        outline = self.outline
        if self.feed is not None:
            self.feed.field(lambda g, rel, head: outline.gate_sighted_grid(g, rel, head, bearing, rng_m), w, yaw_deg)
            self._grid_readout_t = -1e9
        if self.pf is not None:
            heads = self.pf.world_heading(self._snap().yaw_counts)
            self.pf.update(w * outline.gate_sighted_particles(self.pf.x, self.pf.y, heads, bearing, rng_m))
            self.pf.maybe_resample()

    def _on_anchor(self, e: HeadingAnchorObserved) -> None:
        """A far-away fixed feature (moon, sun) at a bearing on screen: its world azimuth never changes
        within a trial, so camera heading + bearing must repeat - a heading loop closure (turn_scale)."""
        if not self.in_match or e.confidence < 0.3:
            return
        yaw_deg = self._snap().yaw_counts * self.dpc
        if self.turn.anchor(e.anchor, yaw_deg, float(e.bearing_deg), float(e.confidence)):
            self._apply_turn_evidence(force=True)

    def _wall_check(self, cmd: MotionCommand, yaw_deg: float, dt: float, flow_fresh: bool) -> None:
        """The owner's habit (opt-in): walk to the nearest OUTER wall first. The first time input says
        "pushing forward" and the optical flow says "not moving" for WALL_BLOCK_S before the first
        generator, the player most likely stands at the outer wall facing it (outline.wall_here_*, a
        mixture: a tree or a teammate cannot make it confidently wrong)."""
        pushing = (
            flow_fresh
            and cmd.intent_deg is not None
            and cmd.gait in (Gait.RUN, Gait.WALK, Gait.CROUCH)
            and abs(wrap_deg(cmd.intent_deg + 180.0) - 180.0) <= 45.0  # W, W+A, W+D: facing the obstacle
            and cmd.translating_prob < MOVING_GATE
        )
        self._blocked_s = self._blocked_s + dt if pushing else 0.0
        if self._blocked_s < WALL_BLOCK_S or self.outline is None:
            return
        self._wall_used = True
        self.diag["wall_at_s"] = round(self._rel_t, 1)  # when the cue fired (seconds of trial), for the replay tool
        outline = self.outline
        push = float(cmd.intent_deg)
        if self.feed is not None:
            self.feed.field(lambda g, rel, head: outline.wall_here_grid(g, rel, head, push), WALL_WEIGHT, yaw_deg)
            self._grid_readout_t = -1e9
            self._grid_agree = (-1e9, 0.0)
        if self.pf is not None:
            heads = self.pf.world_heading(self._snap().yaw_counts) + push
            self.pf.update(WALL_WEIGHT * outline.wall_here_particles(self.pf.x, self.pf.y, heads))
            self.pf.maybe_resample()

    # ------------------------------------------------------------------ exit tail (round 7)
    def _on_cue(self, e: TrialCueObserved) -> None:
        if e.source == "audio":
            return  # review 11: sound never opens the wall (no cue is published today; MatchModel prefers the HUD)
        if e.cue == TrialCue.EXIT_GATES_POWERED:
            self._exit_moment("gates_powered")
        elif e.cue == TrialCue.EXIT_GATE_OPENED:
            self._exit_moment("gate_opened")

    def _on_gen_counter(self, e: GenCounterObserved) -> None:
        if not self.in_match:
            return
        self.exit.note_counter(self._rel_t, int(e.remaining))  # 0 = the gates have power; > 0 vetoes an F10
        self._exit_check()

    def _exit_moment(self, why: str) -> None:
        """An escape may begin from now (``exit_tail``): the route may leave through the outer wall."""
        if not self.in_match:
            return
        self.exit.note(self._rel_t, why)
        self._exit_check()

    def _exit_check(self) -> None:
        """Open the exit tail when allowed, close it after a death, and keep a filter / feed made since in step
        (every tick: cheap)."""
        want = exit_tail.EXIT_TAIL_ON and self.exit.allowed(self._rel_t)
        if want and not self._exit_open:
            self._exit_open = True
            self.diag["exit_open_at_s"] = round(self._rel_t, 1)
        elif not want and self._exit_open:
            self._exit_open = False  # died (perhaps a misread: a living status reopens it, _on_status)
            self.diag["exit_closed_at_s"] = round(self._rel_t, 1)
        if self._exit_open:
            if self.feed is not None and not self.feed.exit_is_open:
                self.feed.exit_open()
            if self.pf is not None and self.pf.exit_occ is None and self.occ is not None:
                self.pf.exit_occ = self._exit_occ()
        else:
            if self.feed is not None and self.feed.exit_is_open:
                self.feed.exit_close()
            if self.pf is not None:
                self.pf.exit_occ = None

    def _exit_occ(self) -> exit_tail.ExitOccupancy:
        assert self.occ is not None
        cached = getattr(self, "_exit_occ_cache", None)
        if cached is None or cached.occ is not self.occ:
            cached = exit_tail.ExitOccupancy(self.occ)
            self._exit_occ_cache = cached
        return cached

    def _exit_spot(self, x: float, y: float) -> tuple[float, float] | None:
        """Live exit tail: a point past the OUTER wall by at most EXIT_TAIL_M, once leaving is allowed, is
        held at the wall where it left (the nearest walkable cell) - never a dot somewhere else inside."""
        if not self._exit_open or self.occ is None or self.exit.died:
            return None
        by = self._exit_occ().outside_by(x, y)
        if by is None or by > exit_tail.EXIT_TAIL_M:
            return None
        return self.occ.nearest_walkable(x, y, exit_tail.EXIT_TAIL_M + 2.0 * self.occ.res)

    def _on_mark(self, e: UserMark) -> None:
        if e.kind == "exit_gate":
            self._exit_moment("mark_exit_gate")
        kind = {"generator": InteractionKind.GENERATOR, "exit_gate": InteractionKind.EXIT_GATE}.get(e.kind)
        if kind is not None:
            self._work_at(kind, e.ts_ns, MARK_CONFIDENCE, mark=True)

    def _landmark(self, kind: InteractionKind, ts_ns: int, confidence: float) -> None:
        lm = {InteractionKind.GENERATOR: self.gens, InteractionKind.EXIT_GATE: self.gates}.get(kind)
        if lm is None:
            return
        last = self._last_landmark_ns.get(kind)
        if last is not None and abs(ts_ns - last) < s_to_ns(LANDMARK_DEDUPE_S):
            return
        self._last_landmark_ns[kind] = ts_ns
        self._evidence_len = self.rel_len  # LOCK_TENURE: a fix against known spots tests the placement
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

    def _tested_hypotheses(self) -> tuple[float, float, list[tuple[float, float, float]]]:
        """LOCK_PRIOR: the filter's clusters (>= LOCK_PRIOR_MASS) just before a fix, each as (x, y, psi), with the
        breadcrumb point they were seen at."""
        assert self.pf is not None
        yaw = self._snap().yaw_counts
        before = self.pf.estimate(yaw, max_hypotheses=LOCK_PRIOR_HYPS)
        hyps = [
            (c.x, c.y, wrap_deg(c.heading_deg - yaw * self.dpc)) for c in before.clusters if c.mass >= LOCK_PRIOR_MASS
        ]
        return (self.rel_x, self.rel_y, hyps)

    def _psi_prior(self) -> tuple[float, float] | None:
        if self._pending_psi is not None:
            return self._pending_psi
        if self.pf is not None:
            yaw = self._snap().yaw_counts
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
            self._tested = self._tested_hypotheses()  # LOCK_PRIOR: what this fix tests, before it acts
            peak = float(
                np.max(
                    near_candidates_loglik(
                        lm.centers[:, 0], lm.centers[:, 1], lm.centers, lm.sigmas, standoff_m=lm.standoff_m
                    )
                )
            )
            evidence = pf.update(ll)
            est = pf.estimate(self._snap().yaw_counts)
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
        yaw = self._snap().yaw_counts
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
        if self._exit_open or self.exit.allowed_t is not None:
            self._exit_check()  # opens when the moment is reached; follows a death / a misread death
        if e.ts_ns - self._flow_ns > FLOW_STALE_S * 1e9:
            self.translating_prob = 1.0
        snap = self._snap()
        cmd = command_from_input(
            snap,
            dt,
            status=self.player_status,
            interacting=self.interacting is not None,
            translating_prob=self.translating_prob,
            speeds=self.speeds,
        )
        self._rel_t += dt
        if self.wall_first and not self._wall_used and not self._grid_anchor:
            fresh = e.ts_ns - self._flow_ns <= FLOW_STALE_S * 1e9
            self._wall_check(cmd, snap.yaw_counts * self.dpc, dt, fresh)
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
            self._step_t.append(self._rel_t)
            self.turn.step(yaw_deg, cmd.intent_deg, d)
            self._grid_step(yaw_deg, cmd.intent_deg, d)
        if self.pf is not None:
            self.pf.predict(cmd)
            self.pf.maybe_resample()
        if self.feed is not None:
            self.feed.tick()
            self._update_fit(e.ts_ns)
        if self.turn.flow_gain is not None and self._rel_t - self._turn_apply_t >= TURN_APPLY_S:
            self._turn_apply_t = self._rel_t
            self._apply_turn_evidence()
        if e.ts_ns - self._last_pub_ns >= self.publish_period_ns:
            self._last_pub_ns = e.ts_ns
            pose = self.published_pose(e.ts_ns)
            if self.bus is not None:
                self.bus.publish(pose)

    # ------------------------------------------------------------------ output
    def current_pose(self, ts_ns: int | None = None) -> PoseEstimate:
        """The estimator's pose (status, the placement it would show) - NOT governed for display, and
        side-effect free for the GOVERNOR. Not free of state: ``_pose`` runs the LOCKED veto's ``_hold`` (its
        tenure clock and ``_confirmed_xy``), so a bench that calls this at every fix on top of the ticks (as
        ``tools/bench_localization.py`` does) advances the veto a little more often than live (review 11; the
        round 7 scores were made with that timing)."""
        ts = self.clock.now_ns() if ts_ns is None else ts_ns
        yaw_counts = self._snap().yaw_counts
        self._gov_in = None
        return self._keep_on_map(self._pose(ts), yaw_counts)

    def published_pose(self, ts_ns: int) -> PoseEstimate:
        """What goes on the bus: ``current_pose`` plus what the pane may draw (``display``, ``regions``,
        ``switch_seq``, ``reason``; localization/display.py). Never changes the status."""
        pose = self.current_pose(ts_ns)
        yaw_counts = self._snap().yaw_counts
        if DISPLAY_GOVERNOR:
            t0 = time.perf_counter()
            pose = self._govern(pose, ts_ns, yaw_counts)
            self.publish_ms.append(1000.0 * (time.perf_counter() - t0))
        self._set_route_basis(pose, yaw_counts)
        return pose

    def _none_reason(self) -> str:
        if self.map is None or self.occ is None:
            return ""
        if self.feed is not None:
            if self._nofit:
                return REASON_NOFIT
            if self.feed.catching_up:
                return REASON_CATCHING_UP
            if not self._grid_anchor:
                return REASON_WAIT_GEN
        return ""

    def _mass_at(self, x: float, y: float) -> float:
        """Grid mass near a map position, cached per read-out (the governor and _shown_mode ask alike)."""
        assert self.feed is not None
        t, cx, cy, m = self._gov_mass_cache
        if t == self._grid_readout_t and math.hypot(cx - x, cy - y) < 1.0:
            return m
        m = self.feed.mass_near((x, y), GRID_CONFIRM_RADIUS_M)
        self._gov_mass_cache = (self._grid_readout_t, x, y, m)
        return m

    def _on_map_ok(self, x: float, y: float) -> bool:
        return (
            self.occ is None
            or self.occ.nearest_walkable(x, y, OFFMAP_SNAP_M) is not None
            or self._exit_spot(x, y) is not None
        )

    def _route_frame(self) -> tuple[object, tuple[float, float], float]:
        """(frame token, current breadcrumb point, its turn scale) of the placements the governor gets."""
        gi = self._gov_in
        if gi is not None and gi[0] == "grid" and self.feed is not None:
            best = self.feed.best
            return (id(best), best.k), best.rel, best.k
        return "pf", (self.rel_x, self.rel_y), 1.0

    def _floors_unknown(self) -> bool:
        return MULTI_FLOOR_AREA_ONLY and self.map is not None and self.map.is_multi_floor

    def _govern(self, pose: PoseEstimate, ts: int, yaw_counts: int) -> PoseEstimate:
        out = self._govern_flat(pose, ts, yaw_counts)
        if out.display == DISPLAY_DOT and self._floors_unknown():
            r = min(max(2.0 * out.sigma_m if math.isfinite(out.sigma_m) else 40.0, 12.0), 40.0)
            regions = self.display.regions() or (
                (round(out.x, 2), round(out.y, 2), round(r, 1), round(out.confidence, 4)),
            )
            return dataclasses.replace(out, display="area", regions=regions, reason=REASON_FLOORS)
        if out.display == DISPLAY_DOT and DOT_NEEDS_CONFIRMED and not self._dot_confirmed(out.x, out.y):
            # Round 7: a dot only for a CONFIRMED placement (the LOCKED test of round 6: held 40 m, survived new
            # evidence, or a prediction a fix tested) - an unconfirmed CONVERGING / governed dot becomes an area.
            r = min(max(2.0 * out.sigma_m if math.isfinite(out.sigma_m) else 40.0, 12.0), 40.0)
            regions = self.display.regions() or (
                (round(out.x, 2), round(out.y, 2), round(r, 1), round(out.confidence, 4)),
            )
            self.diag_lock["dot_unconfirmed"] = self.diag_lock.get("dot_unconfirmed", 0) + 1
            return dataclasses.replace(out, display="area", regions=regions, reason=REASON_UNSURE)
        return out

    def _dot_confirmed(self, x: float, y: float) -> bool:
        """DOT_NEEDS_CONFIRMED: is (x, y) the placement the last read-out confirmed (``_hold``)?"""
        c = self._confirmed_xy
        return c is not None and math.hypot(c[0] - x, c[1] - y) <= LOCK_TENURE_SAME_M

    def _govern_flat(self, pose: PoseEstimate, ts: int, yaw_counts: int) -> PoseEstimate:
        t = ts / 1e9
        yaw_deg = yaw_counts * self.dpc
        gi = self._gov_in
        frame, rel, k = self._route_frame()
        placements: list[Placement] | None = None
        fresh = True
        mass_at = None
        if gi is not None and gi[0] == "grid":
            placements = [Placement(md.x, md.y, md.psi_deg, md.mass, md.sigma_m) for md in gi[1]]
            fresh, self._gov_fresh = self._gov_fresh, False
            mass_at = self._mass_at
        elif gi is not None and gi[0] == "pf":
            placements = [Placement(c.x, c.y, wrap_deg(c.heading_deg - yaw_deg), c.mass, c.sigma_m) for c in gi[1]]
        carried = None
        if self.player_status == PlayerStatus.CARRIED and self._carry_t0 is not None:
            carried = self.speeds.carried * max(self._rel_t - self._carry_t0 - camera_owner.lift_s(), 0.0)
        head = None if pose.psi_deg is None else pose.psi_deg + yaw_deg
        sigma = pose.sigma_m if math.isfinite(pose.sigma_m) else 40.0
        d = self.display.update(
            t,
            pose.status,
            relative=pose.relative,
            rel=rel,
            frame=frame,
            frame_k=k,
            yaw_deg=yaw_deg,
            placements=placements,
            fresh=fresh,
            fit_ok=self._fit_ok(),
            withhold=REASON_CATCHING_UP if self.feed is not None and self.feed.catching_up else "",
            carried_radius_m=carried,
            pose_xy=None if pose.relative else (pose.x, pose.y),
            pose_head=head,
            pose_sigma_m=sigma,
            mass_at=mass_at,
            on_map=self._on_map_ok,
            none_reason=self._none_reason(),
        )
        if d.display == DISPLAY_DOT and d.dot is not None:
            dot = d.dot
            spot = (dot.x, dot.y) if self.occ is None else self.occ.nearest_walkable(dot.x, dot.y, OFFMAP_SNAP_M)
            if spot is not None:
                m = dot.mass
                sig = dot.sigma_m if m >= 0.5 else min(EST_SIGMA_MAX_M, dot.sigma_m / math.sqrt(max(m, 1e-3)))
                others = tuple(h for h in pose.hypotheses if math.hypot(h[0] - spot[0], h[1] - spot[1]) > EST_SAME_M)
                return dataclasses.replace(
                    pose,
                    x=spot[0],
                    y=spot[1],
                    heading_deg=wrap_deg(dot.psi_deg + k * yaw_deg),
                    psi_deg=wrap_deg(dot.psi_deg + (k - 1.0) * yaw_deg),
                    sigma_m=sig,
                    confidence=m,
                    hypotheses=((round(spot[0], 2), round(spot[1], 2), round(m, 4)), *others),
                    display=DISPLAY_DOT,
                    switch_seq=d.switch_seq,
                    reason="",
                )
            regions = self.display.regions() or ((round(pose.x, 2), round(pose.y, 2), 40.0, 0.0),)
            return dataclasses.replace(pose, display="area", regions=regions, switch_seq=d.switch_seq,
                                       reason=d.reason)  # fmt: skip
        if d.display == DISPLAY_NONE and not pose.relative:
            # (a governed estimate whose placements all left the map: nothing worth drawing)
            return dataclasses.replace(pose, display="area", regions=(), switch_seq=d.switch_seq, reason=d.reason)
        return dataclasses.replace(pose, display=d.display, regions=d.regions, switch_seq=d.switch_seq, reason=d.reason)

    def _set_route_basis(self, pose: PoseEstimate, yaw_counts: int) -> None:
        """Remember how the route maps onto the map for the pose just published (route_points)."""
        if pose.relative or pose.psi_deg is None or not (math.isfinite(pose.x) and math.isfinite(pose.y)):
            self._route_basis = None
            return
        yaw_deg = yaw_counts * self.dpc
        if self.grid is not None and not self._grid_confirmed and self.feed is not None:
            k = self.feed.k
        elif self.pf is not None:
            k = float(np.average(self.pf.k, weights=self.pf.weights()))
        else:
            k = 1.0
        psi_k = pose.psi_deg + yaw_deg - k * yaw_deg  # heading = psi(k=1) + yaw = psi(k) + k yaw
        self._route_basis = (pose.x, pose.y, psi_k, k, len(self._steps))

    def route_points(
        self, since_s: float = ROUTE_SINCE_S, max_points: int = ROUTE_MAX_POINTS
    ) -> list[tuple[float, float]]:
        """The recent route (last ``since_s`` seconds) in MAP metres, oldest first, ending at the published
        position: the trial's dead-reckoning steps integrated at the turn scale the estimate actually uses
        (the grid's best slice, or the filter's mean k - not the k = 1 breadcrumb) and placed through the
        shown placement. Empty while no map position is published. Safe to call from another thread (reads
        append-only lists and an immutable basis)."""
        basis = self._route_basis
        if basis is None:
            return []
        x, y, psi_k, k, n_basis = basis
        steps, times = self._steps, self._step_t
        n = min(n_basis, len(steps), len(times))
        if n <= 0:
            return [(x, y)]
        start = bisect.bisect_left(times, times[n - 1] - since_s, 0, n)
        a = np.asarray(steps[start:n], dtype=np.float64)
        if a.size == 0:
            return [(x, y)]
        h = np.radians(k * a[:, 0] + a[:, 1])
        px = np.concatenate([[0.0], np.cumsum(np.sin(h) * a[:, 2])])
        py = np.concatenate([[0.0], np.cumsum(-np.cos(h) * a[:, 2])])
        px -= px[-1]  # relative to the current point
        py -= py[-1]
        keep = np.flatnonzero(np.diff(np.floor(np.cumsum(np.concatenate([[0.0], a[:, 2]])) / 0.4), prepend=-1.0) > 0)
        if keep.size > max_points:
            keep = keep[np.linspace(0, keep.size - 1, max_points).round().astype(np.int64)]
        r = math.radians(psi_k)
        c, s = math.cos(r), math.sin(r)
        qx, qy = px[keep], py[keep]
        wx, wy = x + c * qx - s * qy, y + s * qx + c * qy
        out = [(round(float(u), 2), round(float(v), 2)) for u, v in zip(wx, wy, strict=True)]
        if not out or out[-1] != (round(x, 2), round(y, 2)):
            out.append((round(x, 2), round(y, 2)))
        return out

    _tenure_vetoed = False

    def _hold(self, x: float, y: float, psi: float, mass: float) -> float:
        """LOCK_TENURE: metres of route walked while the reported placement stayed the same one (position
        follows the breadcrumb rotated by its psi, psi steady) with at least LOCK_TENURE_MASS."""
        tested, self._tested = self._tested, None  # judged on the first call after the fix only
        if mass < LOCK_TENURE_MASS:
            self._tenure = None
            self._tenure_tested = False
            return 0.0
        start = self.rel_len
        t = self._tenure
        if t is not None:
            px, py, ppsi, rx, ry, since = t
            if self._carried_same(px, py, ppsi, rx, ry, x, y, psi):
                start = since
            else:
                self.diag_lock["tenure_restarts"] += 1
                self._tenure_tested = False
        else:
            self._tenure_tested = False
        if tested is not None and any(
            self._carried_same(cx, cy, cpsi, tested[0], tested[1], x, y, psi) for cx, cy, cpsi in tested[2]
        ):
            self.diag_tested.append(round(mass, 2))
            if mass >= LOCK_PRIOR_MIN_MASS:  # the fix ALONE made it lock-heavy: mass that creeps up later is not it
                if not self._tenure_tested:
                    self.diag_lock["tested_confirms"] += 1
                self._tenure_tested = True  # a hypothesis from before the fix, chosen by it: a prediction that passed
        self._tenure = (x, y, psi, self.rel_x, self.rel_y, start)
        if self._tenure_tested or self._evidence_len >= start + LOCK_CONFIRM_MIN_M:
            return max(self.rel_len - start, LOCK_TENURE_M)  # survived new evidence: confirmed
        return self.rel_len - start

    def _carried_same(
        self, px: float, py: float, ppsi: float, rx: float, ry: float, x: float, y: float, psi: float
    ) -> bool:
        """LOCK_TENURE: does placement (px, py, ppsi), seen when the breadcrumb was at (rx, ry), carried forward
        along the breadcrumb by its own psi, land within LOCK_TENURE_SAME_M / _DEG of (x, y, psi) now?"""
        r = math.radians(ppsi)
        dx, dy = self.rel_x - rx, self.rel_y - ry
        qx = px + math.cos(r) * dx - math.sin(r) * dy
        qy = py + math.sin(r) * dx + math.cos(r) * dy
        return (
            math.hypot(qx - x, qy - y) <= LOCK_TENURE_SAME_M
            and abs(wrap_deg(psi - ppsi + 180.0) - 180.0) <= LOCK_TENURE_SAME_DEG
        )

    def _pose(self, ts: int) -> PoseEstimate:
        self._confirmed_xy = None  # set by the filter path's _hold (DOT_NEEDS_CONFIRMED)
        snap = self._snap()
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
        self._gov_in = ("pf", est.clusters)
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
        held_m = self._hold(x, y, wrap_deg(heading - snap.yaw_counts * self.dpc), mass)
        self._confirmed_xy = (x, y) if held_m >= LOCK_TENURE_M else None
        locked = mass >= 0.75 and sigma <= 3.0
        if locked and held_m < LOCK_TENURE_M:
            locked = False  # the placement has not held long enough (heading-consistency veto, round 6)
            if not self._tenure_vetoed:  # count episodes, not ticks
                self.diag_lock["tenure_vetoes"] += 1
            self._tenure_vetoed = True
        else:
            self._tenure_vetoed = False
        if locked and self.feed is not None and self._grid_agreement(ts, x, y) < GRID_CONFIRM_MASS:
            # Outline path: the filter alone may have collapsed onto a pose the outline still finds
            # only one of several plausible ones (e.g. after an unsettled turn rate bent the route).
            # LOCKED needs both to agree; a wrong LOCKED is the worst output we can give.
            locked = False
        fits = self._fit_ok()  # outline path: the route must fit the map for anything better than SEARCHING
        if locked and fits and self._floors_unknown():
            locked = False  # one outline for two floors: CONVERGING at most (MULTI_FLOOR_AREA_ONLY)
        if locked and fits:
            status = PoseStatus.LOCKED
        elif self._was_locked and sigma > 12.0:
            status = PoseStatus.LOST
        elif mass >= 0.4 and sigma <= 6.0 and fits:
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
