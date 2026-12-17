"""Live match state, fed by events, read by the UI as immutable snapshots.

Thread model: mutated only on the bus dispatcher thread; ``snapshot()`` may be called from the
UI thread (guarded by a lock, returns an immutable copy).
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import chain

import numpy as np

from ..core.bus import EventBus
from ..core.clock import Clock, ns_to_s
from ..core.events import (
    CheckpointObserved,
    GenCounterObserved,
    InteractionKind,
    InteractionObserved,
    KillerTerrorRadiusSet,
    MapCleared,
    MapIdentified,
    MatchState,
    MatchStateChanged,
    ObjectSighted,
    PlaceObserved,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
    Role,
    ScreenObserved,
    TerrorRadiusObserved,
    TrialCue,
    TrialCueObserved,
    TrSource,
    UserMapOverride,
    UserMark,
    UserMarkGenerator,
)
from ..localization import route_objects
from . import gen_strategy
from .map_model import MapData
from .map_registry import MapRegistry

ASSOCIATE_RADIUS_M = 5.0
TRAIL_JUMP_M = 8.0
GENS_TO_POWER_GATES = 5  # 1v4 rule: five generators power the exit gates (the HUD counter overrides this)
CUE_DEDUPE_S = 4.0  # a generator heard (audio) and seen (HUD counter) within this window is ONE generator
# Two DIFFERENT sensors reporting the same cue can be further apart than that: the sacrifice sound
# starts ~9-11 s before the HUD skull appears (measured 2026-11-09), so across sources a sacrifice
# within 15 s is the same death. The same sensor repeating itself always uses CUE_DEDUPE_S.
CUE_CROSS_SOURCE_S = {TrialCue.SURVIVOR_SACRIFICED: 15.0}
# Nothing a trial SOUND announces (a generator done, the gates, a hook, a sacrifice) can have happened in
# the first seconds of a trial, and the HUD is not readable during the fly-by (counter first read at
# +7 s, the status column at +8 s in every recorded trial), so nothing would overrule a wrong sound
# there. The learned detector took the sound a trial opens with for three cues at once, in five recorded
# trials out of five (2026-11-11).
TRIAL_OPENING_S = 15.0
# Own statuses that only the HUD's status column reports (the portrait in slot 0). `downed` and `carried`
# also come from the progress label, `dead` and `escaped` from the result screen - other regions, read
# by OCR: they do not prove that the column, where a teammate's skull would appear, can be read.
STATUS_COLUMN_ONLY = frozenset({PlayerStatus.HEALTHY, PlayerStatus.INJURED, PlayerStatus.HOOKED})
TERROR_FRESH_S = 3.0  # a terror-radius source that has been silent this long no longer counts
# Interactions that reveal where an object is (the player is standing at it).
DISCOVERABLE = {
    InteractionKind.GENERATOR: "generator",
    InteractionKind.EXIT_GATE: "exit_gate",
    InteractionKind.CHEST: "chest",
    InteractionKind.TOTEM: "totem",
}
SIGHTABLE = frozenset({"generator", "exit_gate"})  # ObjectSighted kinds worth remembering
DISCOVERY_MERGE_M = 6.0  # same kind within this distance (route frame) = the same object again
MARKABLE = frozenset({"generator", "exit_gate"})  # F9 / F10 marks that are a find (F8 "note" is not)
# A mark made while the route has no position at all (no pose yet) cannot be merged by distance: presses
# of the same key this close together are the same object (the owner pressed F10 five times in 1.3 s).
UNLOCATED_MERGE_S = 10.0
# Back at a generator / gate: WHICH earlier find a visit is, is decided by ``route_objects.decide`` (M16) - the
# distance to the find's last visit against the drift since (metres WALKED, not seconds), the minimum gap between
# two generators, a done generator offering no REPAIR. The same rule groups a stored trial offline (Routes page).
# Before M16: 10 m within 20 s of the last visit, else 6 m from the first place (missed 7 of 12 revisits).
SAME_VISIT_S = route_objects.SAME_VISIT_S  # a checkpoint and the action label it is followed by are one visit
# Re-tethering (M16): back at a generator of the SAME segment, the route's drift since the last visit is known. The
# drawn past (the segment's trail, the finds of the segment) is moved onto the present by the drift's share of the
# offset, in full up to the last visit and less and less along the way to nothing at the player - so the trail runs
# back into the generator and it is drawn once. Display only: never an input to the localizer or LOCKED.
# tools/bench_route_objects.py: trail p90 4.5 -> 3.5 m (5 % drift), 6.7 -> 4.3 m (10 %).
RETETHER_SPREAD = True
DONE_LAG_S = 3.0  # the HUD counter drops up to 1.7 s after the player's REPAIR stops (2026-11-11_172957)
# What the player did at a place (PlaceObserved). A window and a fallen pallet look the same to the detector,
# so a vault is a "vault" spot - unless it is right at a pallet the player themselves dropped.
PLACE_HISTORY_S = 20.0  # breadcrumb remembered for events that arrive after the act (they come 0.4-4 s late)
PLACE_STEP_NS = 100_000_000  # ... one point per 0.1 s
PLACE_TOLERANCE_S = 1.0  # no breadcrumb point this close to the act = its place is unknown, nothing is marked
PALLET_REPEAT_S = 3.0  # two reports of one drop; otherwise every drop is a NEW pallet (one falls only once)
VAULT_MERGE_M = 4.0  # a vault this close to the player's own dropped pallet (or an earlier vault) is the same spot
BASEMENT_LEAD_S = 2.0  # the BASEMENT TIME line shows 0-4 s after the player came up the stairs
# Poses that place the route on the map: an estimate (the best placement so far) or a lock.
# The trial's own route is dead-reckoned. A carry, a hook or an unhook breaks the chain (the killer moved the player,
# the hooked camera is not theirs): a new SEGMENT begins and nothing found before it may be drawn as if its place
# relative to the player were known (the pane's "around you" view; finds never merge across segments). Across a
# break the recorded revisits were 18-85 m off (9 picture-confirmed pairs), within one 1-10 m below 350 m walked.
SEGMENT_BREAKS = {PlayerStatus.CARRIED: "carry", PlayerStatus.HOOKED: "hook"}
WALK_JUMP_M = 8.0  # a step longer than this between two poses is not walking (a frame reset): not counted
SEG_TRAIL_STEP_M = 0.5  # one point of the segment's trail per half metre walked
SEG_TRAIL_POINTS = 2400  # ... at most (1.2 km); the oldest go first
PAST_TRAIL_POINTS = 4800  # earlier segments' trails kept for the review and for relinks (2.4 km in all)
# A RELINK (MatchModel.relink) says how two segments lie to each other: recognised as the same place again, also
# across a carry or hook. A second relink of the same pair agrees when its turn is within RELINK_TURN_TOL_DEG and
# its shift within the two spreads; otherwise it CONTRADICTS the first and the link is removed for the trial (two
# answers that disagree are not averaged into a third nobody measured).
RELINK_TURN_TOL_DEG = 15.0
_ESTIMATE_STATUSES = (PoseStatus.SEARCHING, PoseStatus.CONVERGING, PoseStatus.LOST)
CUE_HISTORY = 8


@dataclass(frozen=True, slots=True)
class GenView:
    id: str
    x: float
    y: float
    sigma_m: float
    fixed: bool
    state: str  # "candidate" | "spawned" | "completed" | "regressing" | "not_spawned"
    recommended_rank: int | None = None


@dataclass(frozen=True, slots=True)
class GateView:
    id: str
    x: float
    y: float
    facing_deg: float | None
    state: str  # "candidate" | "found" | "powered" | "open"


@dataclass(frozen=True, slots=True)
class TerrorView:
    tier: int
    inner_m: float
    outer_m: float
    in_chase: bool
    bpm: float | None
    age_s: float
    lullaby: bool
    calibrated: bool = False  # False: presence/intensity only - no distance may be shown for it


def pose_pin_quality(pose: PoseEstimate | None) -> int:
    """How well a pose places the route on the map: 0 not at all, 1 an estimate, 2 a lock."""
    if pose is None or pose.relative or pose.psi_deg is None or pose.rel_xy is None:
        return 0
    if getattr(pose, "display", "") in ("area", "none"):
        # The display governor refused to show this placement as a place (localization/display.py): a find
        # pinned through it would put the same guess back on the pane, often tens of metres off (review 8).
        return 0
    if not (math.isfinite(pose.x) and math.isfinite(pose.y) and math.isfinite(pose.psi_deg)):
        return 0
    if pose.status == PoseStatus.LOCKED:
        return 2
    return 1 if pose.status in _ESTIMATE_STATUSES else 0


def route_to_map(rx: float, ry: float, pose: PoseEstimate | None) -> tuple[float, float] | None:
    """A point of the trial's ROUTE frame -> map metres through a pose (world = R(psi) @ (p - rel_xy) +
    (x, y), clockwise in the y-down frame). None when the pose places nothing. Only trustworthy close to
    where the pose itself is: further back the route has drifted - hence the pins."""
    if pose_pin_quality(pose) == 0:
        return None
    assert pose is not None and pose.psi_deg is not None and pose.rel_xy is not None
    c, s = math.cos(math.radians(pose.psi_deg)), math.sin(math.radians(pose.psi_deg))
    dx, dy = rx - pose.rel_xy[0], ry - pose.rel_xy[1]
    return (c * dx - s * dy + pose.x, s * dx + c * dy + pose.y)


def onto_map(x: float, y: float, polygon: list[tuple[float, float]] | None) -> tuple[float, float]:
    """A find the player stood at is ON the map. If the placement of the moment puts it outside the
    playable outline, pull it to the nearest point just inside (an estimate may be metres off, but it
    never needs to draw a generator in the void)."""
    if not polygon or len(polygon) < 3:
        return (x, y)
    n = len(polygon)
    inside = False
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    if inside:
        return (x, y)
    best, best_d = (x, y), math.inf
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
        px, py = x1 + t * dx, y1 + t * dy
        d = math.hypot(x - px, y - py)
        if d < best_d:
            best, best_d = (px, py), d
    cx = sum(q[0] for q in polygon) / n
    cy = sum(q[1] for q in polygon) / n
    back = math.hypot(cx - best[0], cy - best[1]) or 1.0
    return (best[0] + (cx - best[0]) / back, best[1] + (cy - best[1]) / back)  # one metre inside


@dataclass(frozen=True, slots=True)
class DiscoveredView:
    """An object the player found during this trial: they worked on it (``touched``) or it was
    recognised on their screen (``seen``). Coordinates are metres in the trial's ROUTE frame - the
    same dead-reckoned frame as ``Localizer.rel_path`` - so a discovery is remembered from the first
    second and lands on the map together with the route once the pose is known.

    ``mx`` / ``my``: where it is PINNED on the map (metres), None while the trial has no placement at
    all. A find is pinned through the pose of the moment it was made and then stays put: mapping an
    old route point through today's pose drags it along with every change of hypothesis and with the
    drift accumulated since (the owner's trial on Toba Landing, 2026-11-10: the estimate changed
    placement 29 times, and through the final pose three of five generators lay outside the map).
    ``pin``: how good the placement was - 0 none, 1 an estimate, 2 a lock. A pin only ever moves when
    the player comes back to the object, or once when the first lock arrives (see ``_pin_all``).

    ``located`` False: a hotkey mark made before the route had any position (no pose yet). It counts -
    the pane says it was noted - but it has no place, so it is never pinned, merged by distance or drawn.
    ``marked``: the player said so with a key (F9 / F10), at least once."""

    # "generator" | "exit_gate" | "hook" | "chest" | "totem" | "pallet" (dropped by the player) | "vault" (window
    # or fallen pallet: unknown which) | "basement" (its stairs are near here, up to ~15 m: an area, never a spot)
    kind: str
    rx: float
    ry: float
    state: str  # "seen" | "stood" (within arm's reach) | "touched" | "completed" (generators) | "dropped" (pallets)
    visits: int
    first_ns: int
    last_ns: int
    mx: float | None = None
    my: float | None = None
    pin: int = 0
    located: bool = True
    marked: bool = False
    done_ns: int = 0  # when it was taken for completed
    # The route segment it was found in (see SEGMENT_BREAKS) and the length the player had walked since the trial
    # began at its first / last VISIT (a sighting is not a visit). ``lx`` / ``ly``: where the player stood at the
    # last visit (route frame) - the newest word on where it is relative to them, moved with the drawn past when the
    # player re-tethers to a generator of the segment (RETETHER_SPREAD); None = the first place (rx, ry).
    segment: int = 0
    first_walked_m: float = 0.0
    last_walked_m: float = 0.0
    lx: float | None = None
    ly: float | None = None
    # A find of an EARLIER segment that a relink brought into the current one: where it lies in the current
    # segment's frame (``ax`` / ``ay``; None = not linked, or a find of the current segment), the spread the link
    # chain adds to its uncertainty (metres), and the index of the find it coincides with (-1: none; a merged
    # find is not drawn - the one it merged into keeps its place). ``link_walked_m``: walked when the link that ties
    # the chain to the current segment was made - its error grows with walking from there, like a visit's.
    # Derived on every relink / segment change.
    ax: float | None = None
    ay: float | None = None
    link_spread_m: float = 0.0
    merged_into: int = -1
    link_walked_m: float = 0.0


@dataclass(frozen=True, slots=True)
class CueView:
    cue: str  # TrialCue value
    ts_ns: int
    source: str


@dataclass(frozen=True, slots=True)
class MatchSnapshot:
    match_state: MatchState = MatchState.OFFLINE
    role: Role = Role.UNKNOWN
    manual_trial: bool = False  # the player started this trial by hand (no automatic detection yet)
    map: MapData | None = None
    pose: PoseEstimate | None = None
    player_status: PlayerStatus = PlayerStatus.UNKNOWN
    gens: tuple[GenView, ...] = ()
    gates: tuple[GateView, ...] = ()
    gens_remaining: int | None = None
    gens_counter_seen: bool = False  # False: counted down from 5 by cues, the HUD has not confirmed it
    gates_powered: bool = False
    survivors_lost: int = 0
    outcome: str = ""  # "" while playing | "escaped" | "dead" (the player's own end of the trial)
    cues: tuple[CueView, ...] = ()  # most recent trial cues, oldest first (the UI reacts to the last one)
    trail: tuple[tuple[float, float], ...] = ()
    terror: TerrorView | None = None
    terror_radius_m: float = 32.0
    strategy: gen_strategy.StrategyReport | None = None
    active_interaction: InteractionKind | None = None
    match_elapsed_s: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)
    # What the player has found this trial, in ROUTE coordinates (see DiscoveredView). The UI maps
    # them through the current pose hypothesis exactly like the trail.
    discovered: tuple[DiscoveredView, ...] = ()
    # The player's last hotkey mark IN A TRIAL (F9 generator, F10 exit gate, F8 note): ``mark_seq`` counts
    # them (the pane confirms every press), ``mark_find`` is the index in ``discovered`` the mark went to
    # (-1 for a note).
    mark_seq: int = 0
    mark_kind: str = ""
    mark_find: int = -1
    # The route segment the player is in (0 from the trial's start; see SEGMENT_BREAKS), why the last one ended
    # ("" | "carry" | "hook" | "unhook" | "screen": the route restarted), the length walked since the trial began
    # (route frame, metres), and the current segment's trail: (route x, route y, walked_m at that point), oldest first.
    segment: int = 0
    segment_cause: str = ""
    walked_m: float = 0.0
    seg_trail: tuple[tuple[float, float, float], ...] = ()
    # False while the trial on screen is NOT the player's own: IN_MATCH after the player's own death / escape
    # without a lobby or loading screen between (SPECTATE: another player's camera). Then nothing is found,
    # walked or segmented, and the own trial's outcome, finds and route stay as they were (the review). Without
    # own-end evidence a re-entered trial stays the player's own (a misread scoreboard must not blind it).
    own_trial: bool = True
    # The live scan (M17) draws only a trial that BEGAN ON SCREEN (in_match right after a loading screen, not started by
    # hand, not found running) and only while the LATEST screen reading is the trial itself (not the Esc menu, the
    # scoreboard, a loading screen). Defaults say "no": when in doubt nothing is drawn.
    began_on_screen: bool = False
    screen: str = ""
    # Earlier segments' trails as walked (their own dead-reckoned coordinates): ((segment, ((x, y, walked), ...)),
    # ...) - the review draws the whole trial broken where it broke. ``linked_trails``: the earlier segments a relink
    # chain ties to the CURRENT one, in its frame: ((segment, spread_m, link_walked_m, ((x, y, walked), ...)), ...).
    # ``seg_links``: the links in force, (a, b, turn_deg, dx, dy, spread_m), a < b, mapping segment a's frame into b's.
    past_trails: tuple[tuple[int, tuple[tuple[float, float, float], ...]], ...] = ()
    linked_trails: tuple[tuple[int, float, float, tuple[tuple[float, float, float], ...]], ...] = ()
    seg_links: tuple[tuple[int, int, float, float, float, float], ...] = ()


# The scoreboard straight into a trial: SPECTATE, or a scoreboard misread in the middle of a trial. Longer than this and
# both the lobby and the loading screen were missed: a new trial (blinding the player's own trial is the worse fault).
SCOREBOARD_MAX_S = 120.0


def reentry(prev: MatchState, left_the_trial: bool, away_s: float, outcome: str, manual: bool) -> str:
    """What the trial being entered is: "new" (the player's own next trial), "spectate" (another player's camera) or
    "same" (the trial that was running). Only the scoreboard leads into SPECTATE, so anything but a step straight from
    it, with neither a lobby nor a loading screen since (``left_the_trial``), is a new trial; so is one started by
    hand. From the scoreboard it is SPECTATE when the player's own end (``outcome``: death / escape) was read. When it
    was not, nothing says the trial is over: it goes on and keeps what it has (recorded 2026-12-14: the third hook,
    no "dead" read, scoreboard, 4 s of another camera - which emptied the whole trial)."""
    if manual or left_the_trial or prev != MatchState.POST_MATCH or away_s > SCOREBOARD_MAX_S:
        return "new"
    return "spectate" if outcome else "same"


def _turn(x: float, y: float, deg: float) -> tuple[float, float]:
    """Rotate a route-frame vector by ``deg`` (clockwise on screen: +x right, +y down, 0 deg = up)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return x * c - y * s, x * s + y * c


def link_inverse(turn: float, dx: float, dy: float) -> tuple[float, float, float]:
    """The inverse of p' = R(turn) p + (dx, dy)."""
    ix, iy = _turn(-dx, -dy, -turn)
    return -turn, ix, iy


def link_compose(first: tuple[float, float, float], then: tuple[float, float, float]) -> tuple[float, float, float]:
    """``first`` then ``then`` as one transform (each (turn, dx, dy))."""
    tx, ty = _turn(first[1], first[2], then[0])
    return (first[0] + then[0]) % 360.0, tx + then[1], ty + then[2]


def link_apply(t: tuple[float, float, float], x: float, y: float) -> tuple[float, float]:
    px, py = _turn(x, y, t[0])
    return px + t[1], py + t[2]


class MatchModel:
    def __init__(self, registry: MapRegistry, clock: Clock, *, trail_points: int = 900) -> None:
        self.registry = registry
        self.clock = clock
        self._lock = threading.Lock()
        self._snap = MatchSnapshot()
        self._gens: dict[str, GenView] = {}
        self._gates: dict[str, GateView] = {}
        self._trail: deque[tuple[float, float]] = deque(maxlen=trail_points)
        self._full_path: list[tuple[float, float, float]] = []  # (t, x, y) for post-match review
        self._last_trail_t = 0
        self._active_gen: str | None = None
        self._left_trial = True  # a lobby or loading screen since the last trial (or no trial yet)
        self._left_match_ns = 0  # when IN_MATCH was left last (see reentry)
        self._match_start_ns: int | None = None
        self._terror_ns: int | None = None
        self._gen_change_ns: int | None = None  # when gens_remaining last dropped (cue de-duplication)
        self._cue_ns: dict[tuple[TrialCue, str], int] = {}  # last time each (cue, source) was reported
        self._opening_until_ns: int | None = None  # sounds before this moment of the trial announce nothing
        self._hud_status_seen = False  # the HUD's status column was read this trial (who is hooked / gone)
        self._terror_obs: dict[TrSource, TerrorRadiusObserved] = {}  # latest observation per sensor
        self._discovered: list[DiscoveredView] = []
        # per find index: where the route had the player at its last visit and when that visit ended (generators:
        # the end of the REPAIR; otherwise its start) - what route_objects.decide reads, as recorded (re-tethering
        # moves only the drawn place, so the live grouping stays the offline one)
        self._visit_at: dict[int, tuple[float, float, int]] = {}
        self._active_discovery: int | None = None  # index of the generator being repaired right now
        self._done: tuple[int, int] | None = None  # (index, when) the counter dropped during the player's repair
        self._let_go: tuple[int, int] | None = None  # (index, when) the player last stopped repairing
        self._visited: dict[str, tuple[int, int]] = {}  # per kind: (index, when) of the last visit
        self._rel_history: deque[tuple[int, float, float]] = deque()  # (ts, route x, y) of the last PLACE_HISTORY_S
        self._segment = 0
        self._walked = 0.0
        self._last_rel: tuple[float, float] | None = None
        self._seg_trail: deque[tuple[float, float, float]] = deque(maxlen=SEG_TRAIL_POINTS)
        self._past_trails: dict[int, tuple[tuple[float, float, float], ...]] = {}
        # (a, b) -> (turn, dx, dy, spread, walked when made)
        self._links: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
        self._dead_links: set[tuple[int, int]] = set()  # contradicted this trial: never linked again

    # ------------------------------------------------------------------ wiring
    def attach(self, bus: EventBus) -> None:
        bus.subscribe(MapIdentified, self._on_map)
        bus.subscribe(MapCleared, self._on_map_cleared)
        bus.subscribe(UserMapOverride, self._on_map)
        bus.subscribe(MatchStateChanged, self._on_state)
        bus.subscribe(ScreenObserved, self._on_screen)
        bus.subscribe(PoseEstimate, self._on_pose)
        bus.subscribe(PlayerStatusObserved, self._on_status)
        bus.subscribe(InteractionObserved, self._on_interaction)
        bus.subscribe(CheckpointObserved, self._on_checkpoint)
        bus.subscribe(GenCounterObserved, self._on_gen_counter)
        bus.subscribe(TerrorRadiusObserved, self._on_terror)
        bus.subscribe(TrialCueObserved, self._on_cue)
        bus.subscribe(ObjectSighted, self._on_object)
        bus.subscribe(PlaceObserved, self._on_place)
        bus.subscribe(KillerTerrorRadiusSet, self._on_tr_set)
        bus.subscribe(UserMarkGenerator, self._on_user_mark)
        bus.subscribe(UserMark, self._on_hotkey_mark)

    def snapshot(self) -> MatchSnapshot:
        with self._lock:
            snap = self._snap
        if snap.terror is not None and self._terror_ns is not None:
            snap = replace(snap, terror=replace(snap.terror, age_s=ns_to_s(self.clock.now_ns() - self._terror_ns)))
        if self._match_start_ns is not None and snap.match_state == MatchState.IN_MATCH:
            snap = replace(snap, match_elapsed_s=ns_to_s(self.clock.now_ns() - self._match_start_ns))
        return snap

    def full_path(self) -> list[tuple[float, float, float]]:
        with self._lock:
            return list(self._full_path)

    def _publish(self, **changes: object) -> None:
        with self._lock:
            self._snap = replace(self._snap, **changes)  # type: ignore[arg-type]

    # ------------------------------------------------------------------ handlers
    def _on_map(self, e: MapIdentified | UserMapOverride) -> None:
        if self._snap.map is not None and self._snap.map.id == e.map_id:
            return  # same map confirmed again mid-trial: keep gen states and trail (new trials reset in _on_state)
        self._load_map(e.map_id)

    def _on_map_cleared(self, e: MapCleared) -> None:
        """The map on show was the previous trial's: back to "no map" until this trial's is known."""
        if self._snap.map is None:
            return
        self._gens = {}
        self._gates = {}
        self._trail.clear()
        self._full_path.clear()
        self._active_gen = None
        self._discovered = []  # the previous trial's finds were pinned on the map that just went
        self._visit_at = {}
        self._active_discovery = self._let_go = self._done = None
        self._visited = {}
        self._publish(map=None, gens=(), gates=(), trail=(), strategy=None, discovered=())

    def _load_map(self, map_id: str) -> None:
        if map_id not in self.registry:
            return
        m = self.registry.get(map_id)
        self._gens = {
            g.id: GenView(g.id, g.pos_m[0], g.pos_m[1], g.sigma_m, g.fixed, "spawned" if g.fixed else "candidate")
            for g in m.generators
        }
        self._gates = {g.id: GateView(g.id, g.pos_m[0], g.pos_m[1], g.facing_deg, "candidate") for g in m.exit_gates}
        self._trail.clear()
        self._full_path.clear()
        self._publish(map=m, gens=self._gen_tuple(), gates=tuple(self._gates.values()), trail=(), strategy=None)
        self._recompute_strategy()

    def _on_screen(self, e: ScreenObserved) -> None:
        scr = "menu" if e.menu_overlay else e.screen
        if scr != self._snap.screen:
            self._publish(screen=scr)

    def _on_state(self, e: MatchStateChanged) -> None:
        if e.state in (MatchState.LOADING, MatchState.LOBBY):
            self._left_trial = True  # whatever trial comes next is the player's own
            if not self._snap.own_trial:
                self._publish(own_trial=True)
        entering = e.state == MatchState.IN_MATCH and self._snap.match_state != MatchState.IN_MATCH
        if e.state != MatchState.IN_MATCH and self._snap.match_state == MatchState.IN_MATCH:
            self._left_match_ns = e.ts_ns
        what = ""
        if entering:
            away_s = ns_to_s(e.ts_ns - self._left_match_ns)
            what = reentry(self._snap.match_state, self._left_trial, away_s, self._snap.outcome, e.manual)
        if what == "spectate":
            # another player's camera after the own end: keep the own trial (outcome, finds, route) as it was
            self._active_discovery = self._let_go = self._done = None
            self._active_gen = None
            self._publish(own_trial=False, began_on_screen=False, match_state=e.state, role=e.role, manual_trial=False)
            return
        if what == "same":
            # The finds, the counter and the route stay - but the localizer starts its route at zero again: a break.
            self._active_gen = None
            self._rel_history.clear()
            self._last_rel = None
            self._break_segment("screen")
        elif entering:
            self._left_trial = False
            self._match_start_ns = e.ts_ns
            self._trail.clear()
            self._full_path.clear()
            self._active_gen = None
            self._gen_change_ns = None
            self._cue_ns = {}
            # An opening follows a loading screen. A trial started by hand may be minutes old, and so is
            # one the app finds running (started late, --replay-from, re-entered after a misread end
            # screen): their first seconds are not an opening, and their sounds are real.
            opening = self._snap.match_state == MatchState.LOADING and not e.manual
            self._opening_until_ns = e.ts_ns + int(TRIAL_OPENING_S * 1e9) if opening else None
            self._hud_status_seen = False
            self._terror_obs = {}
            self._terror_ns = None
            self._discovered = []
            self._visit_at = {}
            self._active_discovery = self._let_go = self._done = None
            self._visited = {}
            self._rel_history.clear()
            self._segment, self._walked, self._last_rel = 0, 0.0, None
            self._seg_trail.clear()
            self._past_trails = {}
            self._links = {}
            self._dead_links = set()
            self._publish(
                discovered=(),
                segment=0,
                segment_cause="",
                walked_m=0.0,
                seg_trail=(),
                past_trails=(),
                linked_trails=(),
                seg_links=(),
                gens_remaining=None if e.role == Role.KILLER else GENS_TO_POWER_GATES,
                gens_counter_seen=False,
                gates_powered=False,
                survivors_lost=0,
                outcome="",
                cues=(),
                player_status=PlayerStatus.UNKNOWN,
                terror=None,
                own_trial=True,
                began_on_screen=opening,
            )
            if self._snap.map is not None:
                self._load_map(self._snap.map.id)
        if e.state != MatchState.IN_MATCH and self._snap.began_on_screen:
            self._publish(began_on_screen=False)
        self._publish(match_state=e.state, role=e.role, manual_trial=e.manual and e.state == MatchState.IN_MATCH)

    def _on_pose(self, e: PoseEstimate) -> None:
        if not self._snap.own_trial:
            return  # a spectated camera: not the player's route
        changes: dict[str, object] = {"pose": e}
        prev = self._snap.pose
        if prev is not None and prev.relative and not e.relative:
            self._trail.clear()  # first absolute fix: relative breadcrumb coords are a different frame
            changes["trail"] = ()
        stable = e.status in (PoseStatus.LOCKED, PoseStatus.CONVERGING)
        fresh = e.ts_ns - self._last_trail_t > 250_000_000
        if not e.relative and stable and fresh and math.isfinite(e.x) and math.isfinite(e.y):
            last = self._trail[-1] if self._trail else None
            if last is not None and math.hypot(e.x - last[0], e.y - last[1]) > TRAIL_JUMP_M:
                self._trail.clear()  # hypothesis switched: do not draw a line across the map
                last = None
            if last is None or math.hypot(e.x - last[0], e.y - last[1]) > 0.4:
                self._trail.append((e.x, e.y))
                self._full_path.append((ns_to_s(e.ts_ns), e.x, e.y))
                self._last_trail_t = e.ts_ns
                changes["trail"] = tuple(self._trail)
        quality = pose_pin_quality(e)
        if quality and any(d.located and (d.pin == 0 or (quality == 2 and d.pin == 1)) for d in self._discovered):
            self._pin_all(e, quality)
            changes["discovered"] = tuple(self._discovered)
        self._publish(**changes)
        rel = self._rel_pose()
        self._walk(rel)
        if rel is not None and (not self._rel_history or e.ts_ns - self._rel_history[-1][0] >= PLACE_STEP_NS):
            self._rel_history.append((e.ts_ns, rel[0], rel[1]))
            while e.ts_ns - self._rel_history[0][0] > PLACE_HISTORY_S * 1e9:
                self._rel_history.popleft()

    def _walk(self, rel: tuple[float, float, float | None] | None) -> None:
        """Length walked (route frame) and the current segment's trail, from consecutive route positions."""
        if rel is None:
            return
        x, y = rel[0], rel[1]
        if self._last_rel is not None:
            step = math.hypot(x - self._last_rel[0], y - self._last_rel[1])
            if step <= WALK_JUMP_M:
                self._walked += step
        self._last_rel = (x, y)
        last = self._seg_trail[-1] if self._seg_trail else None
        if last is None or math.hypot(x - last[0], y - last[1]) >= SEG_TRAIL_STEP_M:
            self._seg_trail.append((round(x, 2), round(y, 2), round(self._walked, 2)))
            self._publish(walked_m=round(self._walked, 2), seg_trail=tuple(self._seg_trail))

    def _pin_point(self, rx: float, ry: float, pose: PoseEstimate | None) -> tuple[float, float] | None:
        xy = route_to_map(rx, ry, pose)
        if xy is None:
            return None
        m = self._snap.map
        polygon = getattr(m, "bounds_polygon_m", None) if m is not None else None
        return onto_map(xy[0], xy[1], [(float(q[0]), float(q[1])) for q in polygon] if polygon else None)

    def _pin_all(self, pose: PoseEstimate, quality: int) -> None:
        """Pin what is not pinned yet (found before the trial had any placement), and - once, when the
        first lock arrives - move the finds that were pinned under a mere estimate to where the lock
        says they are. A find pinned under a lock is never moved by a later pose."""
        for i, d in enumerate(self._discovered):
            if d.located and (d.pin == 0 or (quality == 2 and d.pin == 1)):
                xy = self._pin_point(d.rx, d.ry, pose)
                if xy is not None:
                    self._discovered[i] = replace(d, mx=round(xy[0], 2), my=round(xy[1], 2), pin=quality)

    def _break_segment(self, cause: str) -> None:
        """The route's frame is lost here (a carry, a hook, the route restarted): the next segment begins."""
        if self._seg_trail:
            self._past_trails[self._segment] = tuple(self._seg_trail)
            self._trim_past_trails()
        self._segment += 1
        self._seg_trail.clear()
        self._active_discovery = self._let_go = self._done = None
        self._visited = {}
        self._publish(
            segment=self._segment,
            segment_cause=cause,
            seg_trail=(),
            past_trails=tuple(sorted(self._past_trails.items())),
        )
        self._realign()

    def _on_status(self, e: PlayerStatusObserved) -> None:
        if not self._snap.own_trial:
            return  # the spectated player's portrait: not the player's own status, outcome or segments
        outcome = {PlayerStatus.DEAD: "dead", PlayerStatus.ESCAPED: "escaped"}.get(e.status, self._snap.outcome)
        if e.status in STATUS_COLUMN_ONLY:
            self._hud_status_seen = True  # slot 0 of the status column; the teammates are the slots below
        prev = self._snap.player_status
        cause = SEGMENT_BREAKS.get(e.status, "") if e.status != prev else ""
        if not cause and prev == PlayerStatus.HOOKED and e.status not in (PlayerStatus.HOOKED, PlayerStatus.DEAD):
            cause = "unhook"
        if cause and self._snap.match_state == MatchState.IN_MATCH:
            self._break_segment(cause)
        self._publish(player_status=e.status, outcome=outcome)

    def _on_interaction(self, e: InteractionObserved) -> None:
        if not self._snap.own_trial:
            return  # the spectated player's REPAIR label is not a find of the player's own
        self._publish(active_interaction=e.kind if e.active else None)
        if e.active and e.kind in DISCOVERABLE:
            # "I started working on it" IS the discovery: log it where the player stands, in route
            # coordinates, whether or not the map knows a candidate there.
            rel = self._rel_pose()
            if rel is not None:
                self._done = None
                self._active_discovery = self._visit(DISCOVERABLE[e.kind], rel[0], rel[1], e.ts_ns, "touched")
        elif not e.active and e.kind == InteractionKind.GENERATOR:
            i, self._active_discovery = self._active_discovery, None
            if i is None and self._done is not None and e.ts_ns - self._done[1] > DONE_LAG_S * 1e9:
                self._reopen(self._done[0])  # repaired on through the drop: a teammate's generator was done
            if i is not None and i < len(self._discovered):
                self._let_go = (i, e.ts_ns)
                self._visited["generator"] = (i, e.ts_ns)
                if i in self._visit_at:
                    self._visit_at[i] = (*self._visit_at[i][:2], e.ts_ns)
        if e.kind != InteractionKind.GENERATOR:
            if e.kind == InteractionKind.EXIT_GATE and e.active:
                self._associate_gate()
            return
        if not e.active:
            self._active_gen = None
            return
        self._active_gen = self._touch_nearest_gen()

    def _on_checkpoint(self, e: CheckpointObserved) -> None:
        """The player stands at a generator or an exit gate (no key needed): a find where they stand. It never
        becomes the ACTIVE one - a checkpoint has no end, and a teammate's generator would complete it later."""
        if e.kind not in MARKABLE or not self._snap.own_trial:
            return
        rel = self._rel_pose()
        if rel is not None:
            self._visit(e.kind, rel[0], rel[1], e.ts_ns, "touched" if e.source == "label" else "stood")

    def _reopen(self, i: int) -> None:
        """Taken for done, but a done generator offers no REPAIR: the counter dropped for another one."""
        if i < len(self._discovered) and self._discovered[i].state == "completed":
            self._discovered[i] = replace(self._discovered[i], state="touched")
            self._publish(discovered=tuple(self._discovered))
        self._done = None

    def _visit(self, kind: str, rx: float, ry: float, ts_ns: int, how: str, *, count_again: bool = False) -> int:
        """``_discover`` for what the player DID at a generator / gate (worked on it, stood at it, pressed F9 / F10):
        which earlier find it is, is ``route_objects.decide`` - the rule the Routes page groups a stored trial with.
        Two sensors reporting one visit count once (``count_again``: a key press always counts)."""
        last = self._visited.get(kind)
        cands, idx = [], []
        for i, d in enumerate(self._discovered):
            if d.kind != kind or not d.located or d.segment != self._segment or d.merged_into >= 0 or d.state == "seen":
                continue
            px, py, t_end = self._visit_at.get(i, (d.rx, d.ry, d.last_ns))
            done = d.state == "completed"
            cands.append(route_objects.Candidate(kind, px, py, d.last_walked_m, 0.0, d.segment, t_end / 1e9, done))
            idx.append(i)
        visit = route_objects.Visit(ts_ns / 1e9, ts_ns / 1e9, kind, rx, ry, self._walked, 0.0, self._segment)
        dec = route_objects.decide(visit, cands)
        target = idx[dec.index] if dec.index >= 0 else -1
        if target < 0:  # a sighting of it (no visit yet) is upgraded as before
            near = [
                (math.hypot(d.rx - rx, d.ry - ry), i)
                for i, d in enumerate(self._discovered)
                if d.kind == kind and d.located and d.segment == self._segment and d.state == "seen"
            ]
            target = min(near)[1] if near and min(near)[0] < DISCOVERY_MERGE_M else -1
        same_visit = last is not None and last[0] == target and (ts_ns - last[1]) / 1e9 < SAME_VISIT_S
        if target >= 0 and dec.index >= 0 and RETETHER_SPREAD and not same_visit:
            self._retether(target, rx, ry)
        i = self._discover(kind, rx, ry, ts_ns, how, again=count_again or not same_visit, target=target)
        self._visited[kind] = (i, ts_ns)
        self._visit_at[i] = (rx, ry, ts_ns)
        return i

    def _retether(self, i: int, rx: float, ry: float) -> None:
        """Back at find ``i`` of this segment: move the drawn past onto the present (see RETETHER_SPREAD)."""
        d = self._discovered[i]
        # from where it is DRAWN now: a revisit of another find in between may have moved it and its stretch of the
        # trail already, and that part of the drift must not be corrected a second time (review of M16, finding 6)
        px, py = (d.lx, d.ly) if d.lx is not None and d.ly is not None else (d.rx, d.ry)
        w_a, w_b = d.last_walked_m, self._walked
        share = route_objects.drift_share(w_b - w_a, d.kind)
        sx, sy = (rx - px) * share, (ry - py) * share
        if math.hypot(sx, sy) < 0.05 or w_b <= w_a:
            return
        if self._seg_trail:
            # runs in an event handler, up to SEG_TRAIL_POINTS points: one array pass, no per-point Python
            pts = np.fromiter(chain.from_iterable(self._seg_trail), np.float64, 3 * len(self._seg_trail)).reshape(-1, 3)
            fx, fy = route_objects.spread(pts[:, 2], w_a, w_b, sx, sy)
            xs, ys = np.round(pts[:, 0] + fx, 2).tolist(), np.round(pts[:, 1] + fy, 2).tolist()
            self._seg_trail = deque(zip(xs, ys, pts[:, 2].tolist(), strict=True), maxlen=SEG_TRAIL_POINTS)
        for j, f in enumerate(self._discovered):
            if not f.located or f.segment != self._segment or f.merged_into >= 0:
                continue
            # the recorded place (rx, ry) stays as recorded (pins are made from it); the drawn one moves
            fx_, fy_ = route_objects.spread([f.last_walked_m], w_a, w_b, sx, sy)
            px_, py_ = (f.lx, f.ly) if f.lx is not None and f.ly is not None else (f.rx, f.ry)
            self._discovered[j] = replace(f, lx=round(px_ + float(fx_[0]), 2), ly=round(py_ + float(fy_[0]), 2))
        self._publish(seg_trail=tuple(self._seg_trail), discovered=tuple(self._discovered))

    def _on_object(self, e: ObjectSighted) -> None:
        """Something recognised on screen (vision): remember where it is so the player does not have
        to - the classic case is an exit gate seen in passing. Needs a range to be placed."""
        if not self._snap.own_trial:
            return
        if e.kind not in SIGHTABLE or e.range_m is None or e.confidence < 0.5:
            return
        rel = self._rel_pose()
        if rel is None or rel[2] is None:
            return
        h = math.radians(rel[2] + e.bearing_deg)
        self._discover(e.kind, rel[0] + math.sin(h) * e.range_m, rel[1] - math.cos(h) * e.range_m, e.ts_ns, "seen")

    def _on_place(self, e: PlaceObserved) -> None:
        """The player dropped a pallet, vaulted, or came out of the basement. The marker goes where they stood
        THEN: the event arrives seconds later, when they may be 15 m further on."""
        if not self._snap.own_trial:
            return
        at = (e.act_ns or e.ts_ns) - (int(BASEMENT_LEAD_S * 1e9) if e.kind == "basement_exit" else 0)
        if self._snap.match_state != MatchState.IN_MATCH or not self._rel_history:
            return
        t, rx, ry = min(self._rel_history, key=lambda h: abs(h[0] - at))
        if abs(t - at) > PLACE_TOLERANCE_S * 1e9:
            return
        if e.kind == "pallet_dropped":
            if not any(d.kind == "pallet" and abs(at - d.first_ns) < PALLET_REPEAT_S * 1e9 for d in self._discovered):
                self._discover("pallet", rx, ry, at, "dropped", merge_m=0.0)
        elif e.kind == "vaulted":
            near = [
                (math.hypot(d.rx - rx, d.ry - ry), i)
                for i, d in enumerate(self._discovered)
                if d.kind == "pallet" and d.located and d.first_ns < at and d.segment == self._segment
            ]
            if near and min(near)[0] <= VAULT_MERGE_M:
                i = min(near)[1]
                self._discovered[i] = replace(self._discovered[i], visits=self._discovered[i].visits + 1, last_ns=at)
                self._publish(discovered=tuple(self._discovered))
            else:
                self._discover("vault", rx, ry, at, "seen", merge_m=VAULT_MERGE_M)
        elif e.kind == "basement_exit":
            self._discover("basement", rx, ry, at, "seen", merge_m=math.inf)  # a map has one basement

    def _rel_pose(self) -> tuple[float, float, float | None] | None:
        """The player's position (and camera heading) in the trial's ROUTE frame - the dead-reckoned
        frame that exists from the first step, long before the route is placed on the map."""
        p = self._snap.pose
        if p is None or self._snap.match_state != MatchState.IN_MATCH:
            return None
        if p.relative:
            if not (math.isfinite(p.x) and math.isfinite(p.y)):
                return None
            return (p.x, p.y, p.heading_deg)
        if p.rel_xy is None:
            return None
        heading = None if p.heading_deg is None or p.psi_deg is None else p.heading_deg - p.psi_deg
        return (p.rel_xy[0], p.rel_xy[1], heading)

    # ------------------------------------------------------------------ relinks (segments tied together again)
    def relink(self, seg_a: int, seg_b: int, turn_deg: float, shift_m: tuple[float, float], spread_m: float) -> str:
        """The player is back at a place of segment ``seg_a`` while in ``seg_b`` (recognised by the picture, also
        across a carry or hook): a point p of ``seg_a``'s frame lies at R(turn_deg) p + shift_m in ``seg_b``'s frame,
        give or take ``spread_m`` metres. Earlier segments tied to the current one by a chain of links come back
        into its frame (finds and trail, their uncertainty raised by the chain's spread); finds that now coincide
        within the spread merge (the find already in the frame keeps its place). A second relink of the same pair
        that contradicts the first removes the link for the rest of the trial; one that agrees changes nothing
        (never averaged). Returns "linked" | "kept" | "removed" | "refused". No event is wired to this yet."""
        a, b = int(seg_a), int(seg_b)
        if a == b or min(a, b) < 0 or max(a, b) > self._segment or not spread_m > 0:
            return "refused"
        if not all(math.isfinite(float(v)) for v in (turn_deg, shift_m[0], shift_m[1], spread_m)):
            return "refused"
        t = (float(turn_deg) % 360.0, float(shift_m[0]), float(shift_m[1]))
        if a > b:
            a, b, t = b, a, link_inverse(*t)
        key = (a, b)
        if key in self._dead_links:
            return "refused"
        old = self._links.get(key)
        if old is not None:
            dturn = abs((t[0] - old[0] + 180.0) % 360.0 - 180.0)
            dshift = math.hypot(t[1] - old[1], t[2] - old[2])
            if dturn <= RELINK_TURN_TOL_DEG and dshift <= old[3] + float(spread_m):
                return "kept"
            del self._links[key]
            self._dead_links.add(key)
            self._realign()
            return "removed"
        self._links[key] = (
            round(t[0], 3),
            round(t[1], 3),
            round(t[2], 3),
            round(float(spread_m), 3),
            round(self._walked, 2),
        )
        self._realign()
        return "linked"

    def _chains(self) -> dict[int, tuple[tuple[float, float, float], float, float]]:
        """Every earlier segment a chain of links ties to the current one: its transform into the current frame,
        the chain's spread (summed: each link's error adds) and the walked length when the chain's link to the
        current segment was made. Breadth first, so the shortest chain wins."""
        cur = self._segment
        out: dict[int, tuple[tuple[float, float, float], float, float]] = {cur: ((0.0, 0.0, 0.0), 0.0, -1.0)}
        frontier = [cur]
        while frontier:
            nxt = []
            for s in frontier:
                to_cur, spread, walked = out[s]
                for (a, b), (turn, dx, dy, sp, w) in self._links.items():
                    if s not in (a, b):
                        continue
                    other = a if s == b else b
                    if other in out:
                        continue
                    # other -> s, then s -> current
                    step = (turn, dx, dy) if other == a else link_inverse(turn, dx, dy)
                    out[other] = (link_compose(step, to_cur), spread + sp, w if s == cur else walked)
                    nxt.append(other)
            frontier = nxt
        del out[cur]
        return out

    def _realign(self) -> None:
        """Derive where linked earlier finds and trails lie in the current frame, and which finds coincide."""
        chains = self._chains()
        found: list[DiscoveredView] = []
        for d in self._discovered:
            ch = chains.get(d.segment) if d.located else None
            if ch is None:
                found.append(replace(d, ax=None, ay=None, link_spread_m=0.0, merged_into=-1, link_walked_m=0.0))
                continue
            px, py = (d.lx, d.ly) if d.lx is not None and d.ly is not None else (d.rx, d.ry)
            x, y = link_apply(ch[0], px, py)
            found.append(
                replace(
                    d, ax=round(x, 2), ay=round(y, 2), link_spread_m=round(ch[1], 2), merged_into=-1,
                    link_walked_m=ch[2],
                )
            )  # fmt: skip

        # merge: a linked find that coincides with a find of the current segment (or an earlier linked one of a
        # closer chain) within its spread is the same object; the one already in the frame keeps its place
        def place(d: DiscoveredView) -> tuple[float, float]:
            if d.ax is not None and d.ay is not None:
                return d.ax, d.ay
            return (d.lx, d.ly) if d.lx is not None and d.ly is not None else (d.rx, d.ry)

        order = sorted(
            (i for i, d in enumerate(found) if d.ax is not None),
            key=lambda i: (found[i].link_spread_m, i),
        )
        for i in order:
            d = found[i]
            reach = max(d.link_spread_m, DISCOVERY_MERGE_M) if d.kind != "basement" else math.inf
            best, best_d = -1, math.inf
            for j, o in enumerate(found):
                if j == i or o.kind != d.kind or not o.located or o.merged_into >= 0:
                    continue
                if o.segment != self._segment and (o.ax is None or (o.link_spread_m, j) >= (d.link_spread_m, i)):
                    continue  # only into the current segment or a linked find placed more firmly
                dist = math.hypot(place(o)[0] - place(d)[0], place(o)[1] - place(d)[1])
                if dist <= reach and dist < best_d:
                    best, best_d = j, dist
            if best >= 0:
                found[i] = replace(d, merged_into=best)
        self._discovered = found
        trails = []
        for seg, (t, spread, lw) in sorted(chains.items()):
            pts = self._past_trails.get(seg, ())
            if pts:
                moved = tuple((*(round(v, 2) for v in link_apply(t, x, y)), w) for x, y, w in pts)
                trails.append((seg, round(spread, 2), lw, moved))
        self._publish(
            discovered=tuple(self._discovered),
            linked_trails=tuple(trails),  # type: ignore[arg-type]
            seg_links=tuple((a, b, *v[:4]) for (a, b), v in sorted(self._links.items())),
        )

    def _trim_past_trails(self) -> None:
        """Keep the earlier segments' trails within PAST_TRAIL_POINTS: the oldest segments are thinned first."""
        total = sum(len(v) for v in self._past_trails.values())
        for seg in sorted(self._past_trails):
            if total <= PAST_TRAIL_POINTS:
                break
            pts = self._past_trails[seg]
            thin = pts[::2] if len(pts) > 2 else pts
            if pts and thin[-1] != pts[-1]:
                thin = (*thin, pts[-1])
            total -= len(pts) - len(thin)
            self._past_trails[seg] = thin

    def _discover(
        self,
        kind: str,
        rx: float,
        ry: float,
        ts_ns: int,
        how: str,
        *,
        merge_m: float = DISCOVERY_MERGE_M,
        again: bool = True,
        target: int | None = None,
    ) -> int:
        """Add or refresh a discovered object; returns its index. Objects of one kind closer than
        ``merge_m`` are the same object seen again (a touch upgrades a sighting). ``how``: "seen"
        (recognised on screen), "stood" (its prompt showed: within arm's reach), "touched" (worked on) or
        "marked" (the player's F9 / F10: they stand at it - drawn like a touch). ``again`` False: the same
        visit reported by another sensor, not counted twice. ``target``: the find it is, decided by the caller
        (``_visit``: -1 = a new one); None = the nearest within ``merge_m``."""
        pose = self._snap.pose
        quality = pose_pin_quality(pose)
        xy = self._pin_point(rx, ry, pose) if quality else None
        marked = how == "marked"
        for i, d in enumerate(self._discovered):
            same_segment = d.segment == self._segment
            if target is not None:
                hit_it = i == target
            else:
                hit_it = d.located and d.kind == kind and same_segment and math.hypot(d.rx - rx, d.ry - ry) < merge_m
            if hit_it:
                if d.state == "completed" and how in ("touched", "stood") and ts_ns - d.done_ns > DONE_LAG_S * 1e9:
                    state = "touched"  # REPAIR shows at it: it is not done after all (a teammate's was)
                elif how == "seen" or d.state == "completed":
                    state = d.state
                elif how == "stood":
                    state = "stood" if d.state == "seen" else d.state
                else:
                    state = "touched"
                hit = replace(
                    d,
                    state=state,
                    visits=d.visits + int(again),
                    last_ns=max(d.last_ns, ts_ns),
                    marked=d.marked or marked,
                )
                if how != "seen" and ts_ns >= d.last_ns:
                    hit = replace(hit, last_walked_m=round(self._walked, 2), lx=round(rx, 2), ly=round(ry, 2))
                if xy is not None and how != "seen" and quality >= d.pin:
                    # back at it: where the player stands now is the newest word on where it is
                    hit = replace(hit, mx=round(xy[0], 2), my=round(xy[1], 2), pin=quality)
                self._discovered[i] = hit
                self._publish(discovered=tuple(self._discovered))
                if self._links:
                    self._realign()
                return i
        pinned = (None, None, 0) if xy is None else (round(xy[0], 2), round(xy[1], 2), quality)
        state = "touched" if marked else how
        walked = round(self._walked, 2)
        self._discovered.append(
            DiscoveredView(
                kind,
                round(rx, 2),
                round(ry, 2),
                state,
                1,
                ts_ns,
                ts_ns,
                *pinned,
                marked=marked,
                segment=self._segment,
                first_walked_m=walked,
                last_walked_m=walked,
            )
        )
        self._publish(discovered=tuple(self._discovered))
        if self._links:
            self._realign()
        return len(self._discovered) - 1

    def _discover_unlocated(self, kind: str, ts_ns: int) -> int:
        """A mark made before the route has any position: counted, never placed. Presses of the same key
        within UNLOCATED_MERGE_S are one object."""
        for i, d in enumerate(self._discovered):
            if not d.located and d.kind == kind and ts_ns - d.last_ns < UNLOCATED_MERGE_S * 1e9:
                self._discovered[i] = replace(d, visits=d.visits + 1, last_ns=ts_ns)
                self._publish(discovered=tuple(self._discovered))
                return i
        self._discovered.append(
            DiscoveredView(
                kind, 0.0, 0.0, "touched", 1, ts_ns, ts_ns, located=False, marked=True, segment=self._segment
            )
        )
        self._publish(discovered=tuple(self._discovered))
        return len(self._discovered) - 1

    def _complete_active_discovery(self, ts_ns: int) -> None:
        i = self._active_discovery
        if i is None and self._let_go is not None and 0 <= ts_ns - self._let_go[1] <= DONE_LAG_S * 1e9:
            i = self._let_go[0]  # the counter lags the player's repair stopping
        if i is not None and i < len(self._discovered) and self._discovered[i].kind == "generator":
            self._discovered[i] = replace(self._discovered[i], state="completed", done_ns=ts_ns)
            self._publish(discovered=tuple(self._discovered))
            if i == self._active_discovery:  # still repairing: the end of the repair decides (_on_interaction)
                self._done = (i, ts_ns)
        self._active_discovery = self._let_go = None

    def _on_hotkey_mark(self, e: UserMark) -> None:
        # F9/F10: the player says "I'm at one". In a trial it is a FIND where they stand, like a generator
        # worked on (merged with one within DISCOVERY_MERGE_M), whatever the map knows - an outline-only map
        # has no spots to confirm, and the press must still count and be answered (2026-12-14). It does not
        # start an interaction (we don't know when it ends: gen-counter completions are not attributed to it).
        if self._snap.match_state == MatchState.IN_MATCH and self._snap.own_trial:
            find = -1
            if e.kind in MARKABLE:
                rel = self._rel_pose()
                find = (
                    self._visit(e.kind, rel[0], rel[1], e.ts_ns, "marked", count_again=True)
                    if rel is not None
                    else self._discover_unlocated(e.kind, e.ts_ns)
                )
            self._publish(mark_seq=self._snap.mark_seq + 1, mark_kind=e.kind, mark_find=find)
        # A map with spots and a LOCKED / CONVERGING pose: confirm the spot spawned / the gate is found.
        if e.kind == "generator":
            self._touch_nearest_gen()
        elif e.kind == "exit_gate":
            self._associate_gate()

    def _touch_nearest_gen(self) -> str | None:
        gid = self._nearest_gen()
        if gid is not None:
            g = self._gens[gid]
            if g.state in ("candidate", "not_spawned"):
                self._gens[gid] = replace(g, state="spawned")
                self._publish(gens=self._gen_tuple())
                self._recompute_strategy()
        return gid

    def _nearest_gen(self) -> str | None:
        pose = self._snap.pose
        if pose is None or pose.status not in (PoseStatus.LOCKED, PoseStatus.CONVERGING):
            return None
        best, best_d = None, ASSOCIATE_RADIUS_M
        for g in self._gens.values():
            d = math.hypot(g.x - pose.x, g.y - pose.y)
            if d < best_d:
                best, best_d = g.id, d
        return best

    def _associate_gate(self) -> None:
        pose = self._snap.pose
        if pose is None or pose.status not in (PoseStatus.LOCKED, PoseStatus.CONVERGING):
            return
        for gid, g in self._gates.items():
            if math.hypot(g.x - pose.x, g.y - pose.y) < ASSOCIATE_RADIUS_M + 3:
                self._gates[gid] = replace(g, state="found")
                self._publish(gates=tuple(self._gates.values()))
                return

    def _on_gen_counter(self, e: GenCounterObserved) -> None:
        """The HUD counter is authoritative: it SETS the number (cues only count down from 5)."""
        prev = self._snap.gens_remaining
        if prev is not None and e.remaining < prev:
            self._gen_change_ns = e.ts_ns
            self._complete_active_gen(e.ts_ns)
        self._publish(gens_remaining=e.remaining, gens_counter_seen=True)
        if e.remaining == 0:
            self._power_gates()

    def _on_cue(self, e: TrialCueObserved) -> None:
        if e.source == "audio":  # the learned, fallible sensor (the HUD, the simulator and tests are not)
            if self._opening_until_ns is not None and e.ts_ns < self._opening_until_ns:
                return  # TRIAL_OPENING_S: too early to be true, and no HUD yet to overrule it
            if self._snap.gens_counter_seen and e.cue in (TrialCue.GENERATOR_COMPLETED, TrialCue.EXIT_GATES_POWERED):
                # Once the HUD counter is being read it is the ONLY authority on generators: a learned
                # sound can be wrong (it fired in a real trial in which no generator was ever finished),
                # and the counter reports the real thing within a second anyway. Sounds count generators
                # only while the counter cannot be read at all.
                return
            if self._hud_status_seen and e.cue == TrialCue.SURVIVOR_SACRIFICED:
                # The same for survivors: a skull in the status column is the death, about ten seconds
                # after its sound. A sound alone would add a lost survivor nothing ever takes back
                # (recorded: 6 of 10 sacrifice sounds in five trials had no skull) - and "how many are
                # left" decides what the player does next.
                return
        elif e.source == "hud" and e.cue in (TrialCue.SURVIVOR_HOOKED, TrialCue.SURVIVOR_SACRIFICED):
            self._hud_status_seen = True  # a teammate's slot was read: the column is readable
        cross_ns = CUE_CROSS_SOURCE_S.get(e.cue, CUE_DEDUPE_S) * 1e9
        duplicate = False
        for (cue, source), last in self._cue_ns.items():
            if cue == e.cue and abs(e.ts_ns - last) < (CUE_DEDUPE_S * 1e9 if source == e.source else cross_ns):
                duplicate = True  # the same moment again, from this sensor or from a second one
        self._cue_ns[(e.cue, e.source)] = e.ts_ns
        if duplicate:
            return
        self._publish(cues=(*self._snap.cues, CueView(e.cue.value, e.ts_ns, e.source))[-CUE_HISTORY:])
        if e.cue == TrialCue.GENERATOR_COMPLETED:
            seen = self._gen_change_ns is not None and abs(e.ts_ns - self._gen_change_ns) < CUE_DEDUPE_S * 1e9
            prev = self._snap.gens_remaining
            if not seen and prev is not None and prev > 0:  # the HUD counter has not counted this one yet
                self._gen_change_ns = e.ts_ns
                self._complete_active_gen(e.ts_ns)
                self._publish(gens_remaining=prev - 1)
                if prev - 1 == 0:
                    self._power_gates()
        elif e.cue == TrialCue.EXIT_GATES_POWERED:
            if self._snap.gens_remaining is not None:
                self._publish(gens_remaining=0)
            self._power_gates()
        elif e.cue == TrialCue.SURVIVOR_SACRIFICED:
            self._publish(survivors_lost=min(self._snap.survivors_lost + 1, 4))

    def _complete_active_gen(self, ts_ns: int) -> None:
        self._complete_active_discovery(ts_ns)  # the generator being repaired when the count dropped is done
        if self._active_gen is None:
            return
        g = self._gens[self._active_gen]
        self._gens[self._active_gen] = replace(g, state="completed")
        self._active_gen = None
        self._publish(gens=self._gen_tuple())
        self._recompute_strategy()

    def _power_gates(self) -> None:
        self._gates = {
            k: replace(v, state="powered" if v.state == "candidate" else v.state) for k, v in self._gates.items()
        }
        self._publish(gates=tuple(self._gates.values()), gates_powered=True)

    def _on_terror(self, e: TerrorRadiusObserved) -> None:
        """Fuse the sensors that can tell the killer is near (heartbeat audio, the game's visual heart):
        present if ANY fresh source says so, graded by the strongest tier, beat rate from the heart.
        Only a calibrated source (confidence > 0.5) may claim a distance band; otherwise the honest
        statement is "somewhere inside the terror radius"."""
        self._terror_obs[e.source] = e
        fresh = [o for o in self._terror_obs.values() if e.ts_ns - o.ts_ns < TERROR_FRESH_S * 1e9]
        present = [o for o in fresh if o.tier > 0 or o.in_chase]
        if not present:
            self._terror_ns = None
            self._publish(terror=None)
            return
        tr = self._snap.terror_radius_m
        chase = any(o.in_chase for o in present)
        tier = max((3 if o.in_chase and o.tier == 0 else max(1, min(3, o.tier))) for o in present)
        calibrated = max(o.confidence for o in present) > 0.5
        bpms = sorted(
            (o for o in present if o.bpm), key=lambda o: o.source != TrSource.VISUAL_HEART
        )  # the heart's beat first
        inner = tr * (3 - tier) / 3.0 if calibrated else 0.0
        outer = tr * (4 - tier) / 3.0 if calibrated else tr
        self._terror_ns = e.ts_ns
        self._publish(
            terror=TerrorView(
                tier,
                inner,
                outer,
                chase,
                bpms[0].bpm if bpms else None,
                0.0,
                any(o.lullaby for o in present),
                calibrated,
            )
        )

    def _on_tr_set(self, e: KillerTerrorRadiusSet) -> None:
        self._publish(terror_radius_m=e.radius_m)

    def _on_user_mark(self, e: UserMarkGenerator) -> None:
        if e.gen_id in self._gens:
            self._gens[e.gen_id] = replace(self._gens[e.gen_id], state=e.state)
            self._publish(gens=self._gen_tuple())
            self._recompute_strategy()

    # ------------------------------------------------------------------ strategy
    def _gen_tuple(self) -> tuple[GenView, ...]:
        return tuple(self._gens.values())

    def _recompute_strategy(self) -> None:
        m = self._snap.map
        if m is None or not self._gens:
            return
        known = [g for g in self._gens.values() if g.state in ("spawned", "regressing")]
        live = [g for g in self._gens.values() if g.state in ("candidate", "spawned", "regressing")]
        pool = known if len(known) >= 3 else live
        report = gen_strategy.analyse([(g.id, g.x, g.y) for g in pool], m.width_m, m.height_m)
        ranks = {s.gen_id: i + 1 for i, s in enumerate(report.ranking)}
        self._gens = {k: replace(v, recommended_rank=ranks.get(k)) for k, v in self._gens.items()}
        self._publish(strategy=report, gens=self._gen_tuple())
