"""What the pane may DRAW for a pose: nothing, soft regions, or a dot (round 4, docs/LOCALIZATION.md).

The localizer decides the STATUS (NO_FIX / SEARCHING / CONVERGING / LOCKED / LOST) with all its vetoes.
This governor only decides how carefully that status is drawn, and it can only be MORE careful: a status
that allows no map position (relative pose) is "none"; LOCKED and CONVERGING are a "dot"; a SEARCHING / LOST
estimate is a "dot" only when one placement has EARNED it, otherwise an "area" - up to three soft regions,
no crisp dot, no heading cone. Why: on outline-only maps a placement below ~0.4 mass is a guess (median
30-60 m off in the simulator), and a calm dot that is 50 m wrong looks trustworthy. Hysteresis alone cannot
fix that; showing the ambiguity can.

Placements are TRACKED with an identity (the slice of a multi-hypothesis tracker): each keeps its own
position (propagated rigidly along the breadcrumb through its own rotation), a log-space smoothed mass and
the time since it became dot-worthy. A dot needs:
  * smoothed mass >= DOT_MIN_MASS and >= DOT_RATIO x the next placement, held for DWELL_S;
  * the route fits the map (the localizer's absolute-fit verdict) and nothing is being withheld (a refit's
    replay is worked off, or a carry ended < CARRY_WITHHOLD_S ago);
  * a switch of the shown dot by more than max(JUMP_MIN_M, 3 sigma) spends a token of the JUMP budget (bucket
    of JUMP_TOKENS, one back per JUMP_REFILL_S); with the bucket empty it waits as an area until a placement
    reaches LOCKED_GRADE_MASS.
A shown dot keeps its place while its mass stays >= DOT_KEEP_FRAC x DOT_MIN_MASS and >= KEEP_RATIO x every
other placement; below that the pane falls back to the area (both places are drawn).

Pure and cheap: O(tracks x placements) per publish, no numpy; the localizer supplies the placements
(grid modes at its 0.5 s read-out, particle clusters otherwise) and an optional mass look-up for a shown
placement that dropped out of the read-out. Thresholds come from tools/bench_global.py (see the Round 4
table in docs/LOCALIZATION.md).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ..core.events import PoseStatus
from ..core.geometry import wrap_deg

DOT_MIN_MASS = 0.4  # bench-chosen (docs/LOCALIZATION.md Round 4): at 0.25 a third of the dot samples were > 20 m off
DOT_RATIO = 2.0  # ... and twice the next placement (a mirror pose can hold 0.4 on a symmetric outline)
DWELL_S = 3.0  # ... for this long
DOT_KEEP_FRAC = 0.8  # a shown dot stays while its mass >= this x DOT_MIN_MASS ...
KEEP_RATIO = 1.25  # ... and >= this x every other placement
MASS_TAU_S = 2.0  # log-space EMA of each placement's mass: one read-out cannot flip the order
SAME_M = 10.0  # a read-out mode is the same placement as a tracked one within this distance ...
SAME_DEG = 20.0  # ... and this rotation
MAX_TRACKED = 4
TRACK_DROP_MASS = 1e-3
UNSEEN_MASS = 1e-3  # what a tracked placement that is not in the read-out is taken to hold (decays)
NEW_TRACK_GAIN = 1.0 - math.exp(-0.5 / MASS_TAU_S)  # a new placement enters like one 0.5 s read-out of the EMA
JUMP_MIN_M = 10.0  # a switch moving the dot further than max(this, 3 sigma) spends a token
JUMP_TOKENS = 2
JUMP_REFILL_S = 30.0
LOCKED_GRADE_MASS = 0.75  # with the budget spent, only this much mass earns a dot again
CARRY_WITHHOLD_S = 2.0  # no switch is granted this soon after a carry
REGION_MIN_M = 6.0
REGION_MAX_M = 40.0
MAX_REGIONS = 3
REGION_MIN_SHARE = 0.1  # a region lighter than this share of the heaviest is not drawn

DISPLAY_NONE, DISPLAY_AREA, DISPLAY_DOT = "none", "area", "dot"
LEVEL = {DISPLAY_NONE: 0, DISPLAY_AREA: 1, DISPLAY_DOT: 2}
# the most each status may be drawn as (the governor never draws more than this)
MAX_LEVEL = {
    PoseStatus.NO_MAP: DISPLAY_NONE,
    PoseStatus.NO_FIX: DISPLAY_NONE,
    PoseStatus.SEARCHING: DISPLAY_DOT,
    PoseStatus.CONVERGING: DISPLAY_DOT,
    PoseStatus.LOCKED: DISPLAY_DOT,
    PoseStatus.LOST: DISPLAY_DOT,
}

REASON_WAIT_GEN = "waiting for a generator"
REASON_NOFIT = "route does not fit the map"
REASON_CATCHING_UP = "re-checking the turn rate"
REASON_CARRIED = "carried"
REASON_UNSURE = "not sure yet"
REASON_ALIKE = "two places look alike"
REASON_SETTLING = "settling"
REASON_FLOORS = "this map has two floors"  # the localizer's cap on multi-floor maps (never a dot yet)


@dataclass(frozen=True, slots=True)
class Placement:
    """One hypothesis at the CURRENT moment: map position, the rotation route frame -> map in the frame
    the caller integrates its breadcrumb in (``frame_k``), mass and spread."""

    x: float
    y: float
    psi_deg: float
    mass: float
    sigma_m: float = 3.0


@dataclass(frozen=True, slots=True)
class Decision:
    display: str
    regions: tuple[tuple[float, float, float, float], ...] = ()
    # the dot to draw (only for "dot" from a governed SEARCHING / LOST): map position, rotation in the call's
    # frame, smoothed mass, spread. None = draw the localizer's own pose.
    dot: Placement | None = None
    switch_seq: int = 0
    reason: str = ""


@dataclass(slots=True)
class _Track:
    ident: int
    x: float
    y: float
    head: float  # psi + k x yaw: frame-independent (survives a change of the breadcrumb's turn scale)
    lmass: float
    sigma: float
    t: float  # last mass update
    good_since: float | None = None


@dataclass
class DisplayGovernor:
    tracks: list[_Track] = field(default_factory=list)
    diag: dict[str, int] = field(default_factory=lambda: {"granted": 0, "withheld": 0})

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """A new trial (or map): forget every placement, the budget refills."""
        self.tracks = []
        self._next_id = 1
        self._shown: int | None = None  # ident of the track drawn as a dot (governed SEARCHING / LOST)
        self._last_dot: tuple[float, float, float] | None = None  # (x, y, head) of the dot last drawn
        self._level = DISPLAY_NONE
        self._reason = ""
        self._tokens = float(JUMP_TOKENS)
        self._t_tokens: float | None = None
        self._frame: object = None
        self._rel: tuple[float, float] | None = None
        self._k = 1.0
        self._yaw = 0.0
        self.switch_seq = 0
        self._withheld_for: int | None = None
        self._carry_end_t: float | None = None

    # ------------------------------------------------------------------ inputs
    def carry_ended(self, t: float) -> None:
        self._carry_end_t = t

    def _propagate(self, rel: tuple[float, float], frame: object, k: float, yaw_deg: float) -> None:
        """Move every tracked placement (and the last dot) rigidly along the breadcrumb since the last call.
        A new breadcrumb frame (another turn scale, a rebuilt bank, grid <-> filter) is not propagated across:
        positions stay, rotations are re-derived from the frame-independent heading."""
        same = frame == self._frame and self._rel is not None
        if same:
            dx, dy = rel[0] - self._rel[0], rel[1] - self._rel[1]  # type: ignore[index]
            if dx or dy:
                for tr in self.tracks:
                    tr.x, tr.y = _rot(tr.x, tr.y, tr.head - k * yaw_deg, dx, dy)
                if self._last_dot is not None:
                    x, y, h = self._last_dot
                    self._last_dot = (*_rot(x, y, h - k * yaw_deg, dx, dy), h)
        self._frame, self._rel, self._k, self._yaw = frame, rel, k, yaw_deg

    def _refill(self, t: float) -> None:
        if self._t_tokens is None:
            self._t_tokens = t
        self._tokens = min(float(JUMP_TOKENS), self._tokens + (t - self._t_tokens) / JUMP_REFILL_S)
        self._t_tokens = t

    # ------------------------------------------------------------------ the decision
    def update(
        self,
        t: float,
        status: PoseStatus,
        *,
        relative: bool,
        rel: tuple[float, float] = (0.0, 0.0),
        frame: object = None,
        frame_k: float = 1.0,
        yaw_deg: float = 0.0,
        placements: Sequence[Placement] | None = None,
        fresh: bool = True,
        fit_ok: bool = True,
        withhold: str = "",
        carried_radius_m: float | None = None,
        pose_xy: tuple[float, float] | None = None,
        pose_head: float | None = None,
        pose_sigma_m: float = 3.0,
        mass_at: Callable[[float, float], float] | None = None,
        on_map: Callable[[float, float], bool] | None = None,
        none_reason: str = "",
    ) -> Decision:
        self._refill(t)
        self._propagate(rel, frame, frame_k, yaw_deg)
        if relative or MAX_LEVEL.get(status, DISPLAY_NONE) == DISPLAY_NONE:
            self._level, self._reason = DISPLAY_NONE, none_reason
            self._shown = None
            return Decision(DISPLAY_NONE, (), None, self.switch_seq, none_reason)
        if carried_radius_m is not None and pose_xy is not None:
            # The killer is moving the player and the breadcrumb stands still: wherever the pose says, it is
            # only "somewhere within the carry" - no dot, one region that grows with the carry.
            r = min(max(carried_radius_m, pose_sigma_m, REGION_MIN_M), REGION_MAX_M * 2)
            self._level, self._reason, self._shown = DISPLAY_AREA, REASON_CARRIED, None
            return Decision(DISPLAY_AREA, ((pose_xy[0], pose_xy[1], round(r, 1), 1.0),), None, self.switch_seq,
                            REASON_CARRIED)  # fmt: skip
        if status in (PoseStatus.LOCKED, PoseStatus.CONVERGING):
            # The localizer's own decision (mass, spread, grid agreement, fit): drawn as it is. The placements
            # stay tracked, and the one under the dot becomes the shown one - so a drop back to SEARCHING keeps
            # the dot while that placement still holds (no dot / area flicker at the CONVERGING edge).
            if placements is not None and fresh:
                self._associate(t, placements, frame_k, yaw_deg, mass_at, on_map)
            if pose_xy is not None and pose_head is not None:
                self._note_dot(pose_xy[0], pose_xy[1], pose_head, pose_sigma_m)
                near = [tr for tr in self.tracks if math.hypot(tr.x - pose_xy[0], tr.y - pose_xy[1]) <= SAME_M]
                self._shown = max(near, key=lambda tr: tr.lmass).ident if near else None
            self._level, self._reason = DISPLAY_DOT, ""
            return Decision(DISPLAY_DOT, (), None, self.switch_seq, "")
        # SEARCHING / LOST: governed
        if placements is not None and fresh:
            self._associate(t, placements, frame_k, yaw_deg, mass_at, on_map)
            self._decide(t, fit_ok, withhold)
        return self._emit(frame_k, yaw_deg, pose_xy, pose_sigma_m)

    def _note_dot(self, x: float, y: float, head: float, sigma: float) -> None:
        last = self._last_dot
        if last is not None and math.hypot(x - last[0], y - last[1]) > max(JUMP_MIN_M, 3.0 * sigma):
            self.switch_seq += 1  # the dot moved to another place (the UI cross-fades)
        self._last_dot = (x, y, head)

    def _associate(
        self,
        t: float,
        placements: Sequence[Placement],
        k: float,
        yaw: float,
        mass_at: Callable[[float, float], float] | None,
        on_map: Callable[[float, float], bool] | None,
    ) -> None:
        seen: set[int] = set()
        for pl in placements:
            head = pl.psi_deg + k * yaw
            best, best_d = None, SAME_M
            for tr in self.tracks:
                if tr.ident in seen:
                    continue
                d = math.hypot(tr.x - pl.x, tr.y - pl.y)
                if d <= best_d and abs(wrap_deg(tr.head - head + 180.0) - 180.0) <= SAME_DEG:
                    best, best_d = tr, d
            m = max(pl.mass, 1e-6)
            if best is None:
                # a new placement was "there with almost nothing" until now: it is smoothed in like the
                # others, so one read-out cannot put it on top (and its dwell clock starts when it is)
                lm0 = math.log(UNSEEN_MASS)
                best = _Track(
                    self._next_id, pl.x, pl.y, head, lm0 + NEW_TRACK_GAIN * (math.log(m) - lm0), pl.sigma_m, t
                )
                self._next_id += 1
                self.tracks.append(best)
            else:
                best.x, best.y, best.head, best.sigma = pl.x, pl.y, head, pl.sigma_m
                _ema(best, t, m)
            seen.add(best.ident)
        for tr in self.tracks:
            if tr.ident in seen:
                continue
            m = UNSEEN_MASS
            if tr.ident == self._shown and mass_at is not None:
                m = max(mass_at(tr.x, tr.y), UNSEEN_MASS)  # the dot being shown: what the estimator says now
            _ema(tr, t, m)
        keep = [
            tr for tr in self.tracks if math.exp(tr.lmass) >= TRACK_DROP_MASS and (on_map is None or on_map(tr.x, tr.y))
        ]
        keep.sort(key=lambda tr: -tr.lmass)
        self.tracks = keep[:MAX_TRACKED]

    def _decide(self, t: float, fit_ok: bool, withhold: str) -> None:
        tracks = self.tracks
        if not tracks:
            self._level, self._reason, self._shown = DISPLAY_NONE, REASON_UNSURE, None
            return
        mass = {tr.ident: math.exp(tr.lmass) for tr in tracks}

        def other(ident: int) -> float:
            return max((m for i, m in mass.items() if i != ident), default=0.0)

        for tr in tracks:  # dwell clocks
            worthy = mass[tr.ident] >= DOT_MIN_MASS and mass[tr.ident] >= DOT_RATIO * other(tr.ident)
            tr.good_since = (tr.good_since if tr.good_since is not None else t) if worthy else None
        top = tracks[0]
        shown = next((tr for tr in tracks if tr.ident == self._shown), None)
        blocked = not fit_ok or bool(withhold) or self._after_carry(t)
        if shown is not None and fit_ok:
            m = mass[shown.ident]
            if m >= DOT_KEEP_FRAC * DOT_MIN_MASS and m >= KEEP_RATIO * other(shown.ident):
                self._level, self._reason = DISPLAY_DOT, ""
                return
        cand = top
        held = cand.good_since is not None and t - cand.good_since >= DWELL_S
        if not held or blocked:
            self._shown = None
            self._level = DISPLAY_AREA
            self._reason = self._area_reason(mass, top, fit_ok, withhold, t)
            if held and blocked and self._withheld_for != cand.ident:
                self._withheld_for = cand.ident
                self.diag["withheld"] += 1
            return
        # a placement has earned the dot: is it a jump from the dot the player last saw?
        jump = False
        if self._last_dot is not None:
            lx, ly, _ = self._last_dot
            jump = math.hypot(cand.x - lx, cand.y - ly) > max(JUMP_MIN_M, 3.0 * cand.sigma)
        if jump and self._tokens < 1.0 and mass[cand.ident] < LOCKED_GRADE_MASS:
            self._shown = None
            self._level, self._reason = DISPLAY_AREA, REASON_SETTLING
            if self._withheld_for != cand.ident:
                self._withheld_for = cand.ident
                self.diag["withheld"] += 1
            return
        if jump:
            self._tokens = max(0.0, self._tokens - 1.0)
            self.switch_seq += 1
            self.diag["granted"] += 1
        self._shown = cand.ident
        self._withheld_for = None
        self._level, self._reason = DISPLAY_DOT, ""

    def _after_carry(self, t: float) -> bool:
        return self._carry_end_t is not None and 0.0 <= t - self._carry_end_t < CARRY_WITHHOLD_S

    def _area_reason(self, mass: dict[int, float], top: _Track, fit_ok: bool, withhold: str, t: float) -> str:
        if withhold:
            return withhold
        if not fit_ok:
            return REASON_NOFIT
        if self._after_carry(t):
            return REASON_CARRIED
        m = mass[top.ident]
        if m >= DOT_MIN_MASS and any(i != top.ident and v * DOT_RATIO > m for i, v in mass.items()):
            return REASON_ALIKE
        if m < DOT_MIN_MASS and sum(1 for v in mass.values() if v >= REGION_MIN_SHARE * m) >= 2:
            return REASON_ALIKE if m >= 0.5 * DOT_MIN_MASS else REASON_UNSURE
        return REASON_UNSURE if m < DOT_MIN_MASS else REASON_SETTLING

    def _emit(self, k: float, yaw: float, pose_xy: tuple[float, float] | None, pose_sigma: float) -> Decision:
        if self._level == DISPLAY_DOT:
            tr = next((tr for tr in self.tracks if tr.ident == self._shown), None)
            if tr is not None:
                self._last_dot = (tr.x, tr.y, tr.head)
                dot = Placement(tr.x, tr.y, wrap_deg(tr.head - k * yaw), math.exp(tr.lmass), tr.sigma)
                return Decision(DISPLAY_DOT, (), dot, self.switch_seq, "")
            self._level = DISPLAY_AREA
        if self._level == DISPLAY_NONE and not self.tracks and pose_xy is None:
            return Decision(DISPLAY_NONE, (), None, self.switch_seq, self._reason)
        regions = self.regions()
        if not regions and pose_xy is not None:
            r = min(max(pose_sigma, REGION_MIN_M), REGION_MAX_M) if math.isfinite(pose_sigma) else REGION_MAX_M
            regions = ((round(pose_xy[0], 2), round(pose_xy[1], 2), round(r, 1), 0.0),)
        return Decision(DISPLAY_AREA, regions, None, self.switch_seq, self._reason or REASON_UNSURE)

    def regions(self) -> tuple[tuple[float, float, float, float], ...]:
        """Up to MAX_REGIONS soft regions (x, y, radius m, smoothed mass), heaviest first. A weak placement is
        drawn wide: radius = its spread / sqrt(mass) (clamped REGION_MIN_M..REGION_MAX_M)."""
        if not self.tracks:
            return ()
        top = math.exp(self.tracks[0].lmass)
        out = []
        for tr in self.tracks[:MAX_REGIONS]:
            m = math.exp(tr.lmass)
            if m < REGION_MIN_SHARE * top:
                break
            r = tr.sigma if m >= 0.5 else tr.sigma / math.sqrt(max(m, 1e-3))
            out.append((round(tr.x, 2), round(tr.y, 2), round(min(max(r, REGION_MIN_M), REGION_MAX_M), 1), round(m, 4)))
        return tuple(out)


def _rot(x: float, y: float, psi_deg: float, dx: float, dy: float) -> tuple[float, float]:
    r = math.radians(psi_deg)
    c, s = math.cos(r), math.sin(r)
    return x + c * dx - s * dy, y + s * dx + c * dy


def _ema(tr: _Track, t: float, mass: float) -> None:
    a = 1.0 - math.exp(-max(t - tr.t, 0.0) / MASS_TAU_S)
    tr.lmass += a * (math.log(mass) - tr.lmass)
    tr.t = t
