"""One generator is ONE generator: the visits of a trial's route grouped into objects (M16 lane ``tether``).

The same rule runs on both sides:

* offline (``group``): the whole trial is known - the Routes page, the solver, the automatic placement;
* live (``Grouper`` fed visit by visit, or ``decide`` on the match model's own finds): only the past is known.

``group`` is nothing but a replay of the trial's events through ``Grouper`` in time order, followed by the player's
joins and splits: the live result at the end of a trial equals the offline one by construction (a test pins it), and
the only difference is what the player said on the page.

**The evidence** (frames: route metres, +x right, +y down; times in trial seconds):

* *Distance* between a new visit and the group's LAST visit (the newest word on where it is) against what dead
  reckoning can get wrong since then. MEASURED on 13 picture-confirmed revisits in 10 recorded trials (``ui/around.py``:
  0.8-4.5 m after 9-51 m walked, 2.9-9.2 m after 74-110 m, 10 m after 328 m, 42-57 m after 565-695 m; p90 = 3 m + 9 %
  of the walked length, median 2.5 m + 3.5 %). As a Rayleigh spread: ``sigma = hypot(SIDE_SIGMA_M, DRIFT_PER_M x
  walked, DRIFT_PER_TURN x walked x turns)`` - ``SIDE_SIGMA_M`` is the standoff of the four repair sides of one
  generator (the two long sides stand about 4-5 m apart) plus where the route puts a stop.
* *Different generators stand apart*: the distance between two different ones is spread over a 40 m disc but not
  closer than ``GEN_MIN_GAP_M`` (an ASSUMPTION carried from ``turn_scale.DIFF_MIN_GAP_M``; checked against the owner's
  trials in docs/LOCALIZATION.md "Object grouping"), blurred by the same drift.
* *Done*: the HUD counter dropped while the player was at it and they let go within ``DONE_LAG_S`` - a done generator
  offers no REPAIR, so a later repair is unlikely to be it (a drop elsewhere, or repairing on through the drop, does not
  finish it: ``match_model._reopen``). Not a hard rule: a REPAIR a metre or two from it still is it (the drop was a
  teammate's), which the minimum gap decides. Two done groups are never one (a generator is finished once).
* *Counting*: at most ``MAX_GENERATORS`` generators and ``MAX_GATES`` exit gates. One more is a merge somebody has to
  make: the likeliest pair, ``sure`` = its share among all pairs that could be it, and the drift between them is said.
* *The frame breaks at a carry / hook* (``RouteInput.gaps``, the match model's segments): across one no distance means
  anything, except that the killer cannot have carried the player farther than ``Gap.limit_m``. A merge across a break
  is only ever PROPOSED (``sure`` <= ``CROSS_SURE_MAX``) - unless counting leaves exactly one pair that can be it.

``ObjectGroup.sure`` below ``APPLY_SURE`` is a PROPOSAL: the page asks the player, the live pane keeps the visits
apart. The player's joins and splits always win.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .route_edit import MAX_GATES, MAX_GENERATORS, Issue, ObjectGroup, RouteEdit, RouteInput

F64 = NDArray[np.float64]

KINDS = ("generator", "exit_gate")
# Rayleigh spread of a revisit (see the module docstring; MEASURED p90 / median of ui/around.py, fitted again on the
# owner's 50 trials - docs/LOCALIZATION.md "Object grouping").
SIDE_SIGMA_M = 2.5
DRIFT_PER_M = 0.042
DRIFT_PER_TURN = 0.0  # metres per metre walked per full turn of the path: no evidence beyond the walked length (doc)
GATE_SIDE_SIGMA_M = 4.0  # a gate is ~8 m wide: its switch and the way out through it are metres apart
GEN_MIN_GAP_M = 12.0  # ASSUMPTION (turn_scale.DIFF_MIN_GAP_M): two generators never stand closer
GATE_MIN_GAP_M = 24.0  # GUESS: the two exit gates stand in different stretches of the outer wall
DIFF_DISC_M = 40.0  # a different object is somewhere within this disc (turn_scale's mixture)
PRIOR_ODDS = 1.0  # a revisit and a new object are equally likely a priori: the distance decides
DONE_FACTOR = 0.05  # a done generator offers no REPAIR: a repair there is 20x less likely to be it
MERGE_P = 0.8  # posterior at which a visit is the same object
APPLY_SURE = MERGE_P  # below: a proposal (the page asks, the live pane keeps them apart)
CROSS_SURE_MAX = 0.6  # a merge across a carry / hook never reaches APPLY_SURE by itself ...
COUNT_CERTAIN = 0.99  # ... unless one more object than can exist leaves this share of the evidence to one pair
SAME_VISIT_S = 6.0  # back at it this soon (match_model.SAME_VISIT_S): one visit reported twice
DONE_LAG_S = 3.0  # match_model.DONE_LAG_S: the counter drops up to 1.7 s after the player's REPAIR stops
TURN_STEP_M = 1.0  # the path's direction is taken every metre walked (turns on the spot are not drift)


# ------------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True, slots=True)
class Visit:
    """The player at a generator / gate: from ``t0`` (route position ``x``, ``y``) to ``t1``."""

    t0: float
    t1: float
    kind: str
    x: float
    y: float
    walked: float = 0.0  # metres walked since the trial began, at t0
    turned: float = 0.0  # degrees the path has turned since the trial began (absolute), at t0
    piece: int = 0  # route piece / match-model segment
    mark: bool = False  # the player's F9 / F10 press (no end: it never takes a counter drop for itself)


@dataclass(frozen=True, slots=True)
class Cut:
    """A carry / hook between two pieces: where the frame broke (route frame) and how far the killer can have gone."""

    t0: float
    t1: float
    x: float
    y: float
    walked: float
    limit_m: float
    why: str = "carry"


@dataclass(frozen=True, slots=True)
class Candidate:
    """An earlier object as the decision sees it: its last visit."""

    kind: str
    x: float
    y: float
    walked: float
    turned: float
    piece: int
    t_last: float  # end of its last visit
    done: bool = False


@dataclass(frozen=True, slots=True)
class Decision:
    index: int  # into the candidates, -1 = a new object
    p: float  # posterior of that answer
    d: float = 0.0  # metres between the visit and the object's last visit (route frame)
    walked: float = 0.0  # metres walked since that visit
    why: str = ""


# ------------------------------------------------------------------------------------------------- the model
def sigma_m(walked: float, turns: float = 0.0, kind: str = "generator") -> float:
    """Rayleigh spread of a revisit after ``walked`` metres and ``turns`` full turns of the path."""
    base = GATE_SIDE_SIGMA_M if kind == "exit_gate" else SIDE_SIGMA_M
    w = max(0.0, walked)
    return math.hypot(base, DRIFT_PER_M * w, DRIFT_PER_TURN * w * max(0.0, turns))


def _phi(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def likelihood_ratio(d: float, sigma: float, kind: str = "generator") -> float:
    """p(d | the same object) / p(d | another one): Rayleigh(sigma) against a disc that keeps the minimum gap (both
    densities carry the same factor d, which cancels)."""
    gap = GATE_MIN_GAP_M if kind == "exit_gate" else GEN_MIN_GAP_M
    same = math.exp(-0.5 * (d / sigma) ** 2) / sigma**2
    other = 2.0 / (DIFF_DISC_M**2 - gap**2) * max(_phi((d - gap) / sigma), 1e-12)
    return same / other


def decide(v: Visit, cands: Sequence[Candidate]) -> Decision:
    """Which earlier object (if any) this visit is - the ONE rule of the live pane and the offline grouping. Only
    objects of the same kind last visited in the same piece compete; across a break nothing is merged here."""
    ratios: list[tuple[float, int, float, float, float]] = []
    for i, c in enumerate(cands):
        if c.kind != v.kind or c.piece != v.piece:
            continue
        d = math.hypot(v.x - c.x, v.y - c.y)
        walked = max(0.0, v.walked - c.walked)
        if not c.done and v.t0 - c.t_last < SAME_VISIT_S and d < 2.0 * sigma_m(walked, kind=v.kind) + 2.0:
            return Decision(i, 1.0, d, walked, "The same visit, resumed.")
        s = sigma_m(walked, max(0.0, v.turned - c.turned) / 360.0, v.kind)
        r = PRIOR_ODDS * likelihood_ratio(d, s, v.kind) * (DONE_FACTOR if c.done else 1.0)
        ratios.append((r, i, d, walked, s))
    if not ratios:
        return Decision(-1, 1.0)
    total = 1.0 + sum(r[0] for r in ratios)
    r, i, d, walked, s = max(ratios)
    p = r / total
    if p >= MERGE_P:
        return Decision(i, p, d, walked, _why_same(v.kind, d, walked))
    return Decision(-1, 1.0 / total, d, walked, "")


def _why_same(kind: str, d: float, walked: float) -> str:
    what = "generator" if kind == "generator" else "exit gate"
    if d < 2.0 * SIDE_SIGMA_M and walked < 60.0:
        return f"The same {what}, from another side ({d:.0f} m)."
    return f"The same {what} again: {d:.0f} m off after {walked:.0f} m walked, within what the route drifts."


def ring_ok(a: Candidate, v: Visit, cuts: Sequence[Cut]) -> bool:
    """Across exactly one break: an unknown turn about the break point keeps the distance to it, give or take the
    carry and the drift on both sides - a NECESSARY condition for the same object. Across more breaks: unknown."""
    between = [c for c in cuts if a.t_last <= c.t0 and c.t1 <= v.t0 + 1e-9]
    if len(between) != 1:
        return len(between) > 1
    c = between[0]
    ra, rv = math.hypot(a.x - c.x, a.y - c.y), math.hypot(v.x - c.x, v.y - c.y)
    s = math.hypot(sigma_m(c.walked - a.walked, kind=v.kind), sigma_m(v.walked - c.walked, kind=v.kind))
    return abs(ra - rv) <= c.limit_m + 3.0 * s


# ------------------------------------------------------------------------------------------------- incremental
@dataclass
class _Group:
    kind: str
    visits: list[Visit]
    done_t: float | None = None
    sure: float = 1.0
    whys: list[str] = field(default_factory=list)
    split: bool = False  # started by the player's split: never merged into an earlier object by the rule

    def candidate(self) -> Candidate:
        v = self.visits[-1]
        return Candidate(self.kind, v.x, v.y, v.walked, v.turned, v.piece, v.t1, self.done_t is not None)


class Grouper:
    """The grouping fed in time order, as the live app sees a trial: ``visit`` at a visit's start, ``visit_end`` at
    its end, ``counter`` for every HUD generator counter reading."""

    def __init__(self, cuts: Sequence[Cut] = (), splits: Iterable[float] = ()) -> None:
        self.cuts = tuple(cuts)
        self.splits = {round(float(t), 2) for t in splits}
        self._groups: list[_Group] = []
        self._remaining: int | None = None
        self._open: tuple[int, float, float | None] | None = None  # (group, visit t0, counter drop during it)
        self._last_end: tuple[int, float] | None = None  # (group, t1) of the last generator visit that ended

    # ---------------------------------------------------------------- events
    def visit(self, v: Visit) -> Decision:
        if v.kind not in KINDS:
            return Decision(-1, 1.0)
        split = round(v.t0, 2) in self.splits
        groups = self._groups
        dec = Decision(-1, 1.0) if split else decide(v, [g.candidate() for g in groups])
        if dec.index >= 0:
            g = groups[dec.index]
            g.visits.append(v)
            if dec.why and dec.why not in g.whys:
                g.whys.append(dec.why)
            g.sure = min(g.sure, dec.p)
            if g.done_t is not None and v.t0 - g.done_t > DONE_LAG_S:
                g.done_t = None  # REPAIR at it again: it was not done (the drop was a teammate's)
        else:
            groups.append(_Group(v.kind, [v], split=split))
            self._enforce_cap(v.kind)
            dec = Decision(self._group_of(v), dec.p, dec.d, dec.walked)
        if v.kind == "generator" and not v.mark:
            self._open = (self._group_of(v), v.t0, None)
        return dec

    def visit_end(self, t1: float) -> None:
        if self._open is None:
            return
        gi, _t0, drop = self._open
        self._open = None
        if gi < len(self._groups):
            if drop is not None and t1 - drop <= DONE_LAG_S:
                self._groups[gi].done_t = drop
            self._last_end = (gi, t1)

    def counter(self, t: float, remaining: int) -> None:
        prev, self._remaining = self._remaining, int(remaining)
        if prev is None or remaining >= prev:
            return
        if self._open is not None:
            gi, t0, _ = self._open
            self._open = (gi, t0, t)  # decided at the end of the visit (repairing on through it: a teammate's)
        elif self._last_end is not None and 0.0 <= t - self._last_end[1] <= DONE_LAG_S:
            self._groups[self._last_end[0]].done_t = t

    # ---------------------------------------------------------------- counting
    def _group_of(self, v: Visit) -> int:
        return next(i for i, g in enumerate(self._groups) if v in g.visits)

    def _enforce_cap(self, kind: str) -> None:
        cap = MAX_GENERATORS if kind == "generator" else MAX_GATES
        while sum(1 for g in self._groups if g.kind == kind) > cap:
            pair = self._likeliest_pair(kind)
            if pair is None:
                return
            i, j, share, d, cross = pair
            a, b = self._groups[i], self._groups[j]
            a.visits = sorted(a.visits + b.visits, key=lambda v: v.t0)
            what = "generators" if kind == "generator" else "exit gates"
            n = cap if kind == "generator" else "two"
            if cross:
                why = f"Only {n} {what} exist: across the carry this is likely the same one."
            else:
                why = f"Only {n} {what} exist: these are one, the route drifted about {d:.0f} m between them."
            a.whys.append(why)
            a.sure = min(a.sure, b.sure, share)
            a.done_t = a.done_t if a.done_t is not None else b.done_t
            a.split = a.split or b.split
            del self._groups[j]
            if self._open is not None and self._open[0] >= j:
                gi, t0, drop = self._open
                self._open = (i if gi == j else gi - (gi > j), t0, drop)
            if self._last_end is not None and self._last_end[0] >= j:
                gi, t1 = self._last_end
                self._last_end = (i if gi == j else gi - (gi > j), t1)

    def _likeliest_pair(self, kind: str) -> tuple[int, int, float, float, bool] | None:
        """The pair of objects most likely one (i before j): weight = the likelihood ratio of j's first visit against
        i's last visit before it (same piece), or a flat weight that passes the ring condition (across a break)."""
        idx = [k for k, g in enumerate(self._groups) if g.kind == kind]
        scored: list[tuple[float, int, int, float, bool]] = []
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                gi, gj = self._groups[i], self._groups[j]
                if gj.visits[0].t0 < gi.visits[0].t0:
                    i, j, gi, gj = j, i, gj, gi
                if gi.done_t is not None and gj.done_t is not None:
                    continue  # a generator is finished once
                v = gj.visits[0]
                before = [u for u in gi.visits if u.t0 < v.t0]
                if not before or (gj.split and gj.visits[0].t0 > gi.visits[0].t0):
                    continue
                u = before[-1]
                done = gi.done_t is not None and gi.done_t <= v.t0
                factor = DONE_FACTOR if done and kind == "generator" else 1.0
                if u.piece == v.piece:
                    d = math.hypot(v.x - u.x, v.y - u.y)
                    s = sigma_m(v.walked - u.walked, max(0.0, v.turned - u.turned) / 360.0, kind)
                    scored.append((likelihood_ratio(d, s, kind) * factor, i, j, d, False))
                else:
                    c = Candidate(kind, u.x, u.y, u.walked, u.turned, u.piece, u.t1)
                    if ring_ok(c, v, self.cuts):
                        scored.append((1.0 * factor, i, j, math.nan, True))
        if not scored:
            return None
        total = sum(s[0] for s in scored)
        w, i, j, d, cross = max(scored, key=lambda s: (s[0], -s[1], -s[2]))
        share = w / total if total > 0 else 0.0
        if cross:  # counting leaves no other pair that can be it: certain; otherwise a proposal
            share = 1.0 if share >= COUNT_CERTAIN else min(share, CROSS_SURE_MAX)
        return min(i, j), max(i, j), share, d, cross

    # ---------------------------------------------------------------- result
    def groups(self) -> tuple[ObjectGroup, ...]:
        out = [
            ObjectGroup(g.kind, tuple(v.t0 for v in g.visits), round(g.sure, 3), " ".join(g.whys)) for g in self._groups
        ]
        return tuple(sorted(out, key=lambda o: o.visits[0]))

    def done_visits(self) -> set[float]:
        """First-visit times of the groups taken for done."""
        return {g.visits[0].t0 for g in self._groups if g.done_t is not None}


# ------------------------------------------------------------------------------------------------- offline
def path_turned(x: F64, y: F64, length: F64) -> F64:
    """Absolute turning of the PATH (degrees) up to every sample, its direction taken every ``TURN_STEP_M`` walked."""
    n = len(x)
    if n < 2 or float(length[-1]) < 2.0 * TURN_STEP_M:
        return np.zeros(n)
    marks = np.arange(0.0, float(length[-1]), TURN_STEP_M)
    ix = np.minimum(np.searchsorted(length, marks), n - 1)
    hx, hy = np.diff(x[ix]), np.diff(y[ix])
    ok = np.hypot(hx, hy) > 0.2 * TURN_STEP_M
    head = np.degrees(np.arctan2(hx[ok], -hy[ok]))
    if len(head) < 2:
        return np.zeros(n)
    turn = np.abs((np.diff(head) + 180.0) % 360.0 - 180.0)
    at = marks[1:][ok][1:]
    return np.interp(length, at, np.cumsum(turn), left=0.0)


def visits_of(inp: RouteInput) -> list[Visit]:
    """The route's generator / gate stops and the player's marks (``inp.marks``) as visits, in time order."""
    if len(inp.t) == 0:
        return []
    turned = path_turned(inp.x, inp.y, inp.length)
    starts = [a for a, _b in inp.pieces]
    out = []
    marks = [(float(t), float(t), str(k), True) for t, k in inp.marks]
    for t0, t1, what, mark in sorted([(*s_, False) for s_ in inp.stops] + marks):
        if what not in KINDS:
            continue
        i = int(np.clip(np.searchsorted(inp.t, t0), 0, len(inp.t) - 1))
        piece = max(int(np.searchsorted(starts, i, side="right")) - 1, 0)
        out.append(
            Visit(
                float(t0), float(t1), what,
                float(np.interp(t0, inp.t, inp.x)), float(np.interp(t0, inp.t, inp.y)),
                float(np.interp(t0, inp.t, inp.length)), float(np.interp(t0, inp.t, turned)), piece, mark,
            )
        )  # fmt: skip
    return out


def cuts_of(inp: RouteInput) -> list[Cut]:
    out = []
    for g in inp.gaps:
        if len(inp.t) == 0:
            break
        x, y = float(np.interp(g.t0, inp.t, inp.x)), float(np.interp(g.t0, inp.t, inp.y))
        out.append(Cut(g.t0, g.t1, x, y, float(np.interp(g.t0, inp.t, inp.length)), g.limit_m, g.why))
    return out


def replay(
    visits: Sequence[Visit], counter: Sequence[tuple[float, int]] = (), cuts: Sequence[Cut] = (),
    splits: Iterable[float] = (),
) -> Grouper:  # fmt: skip
    """Feed a whole trial through ``Grouper`` in the order the live app sees it."""
    g = Grouper(cuts, splits)
    events: list[tuple[float, int, object]] = []
    for v in visits:
        events.append((v.t0, 1, v))
        if not v.mark:
            events.append((max(v.t1, v.t0), 0, ("end", v.kind)))
    for t, n in counter:
        events.append((float(t), 2, int(n)))
    events.sort(key=lambda e: (e[0], e[1]))
    for _t, order, what in events:
        if order == 1:
            assert isinstance(what, Visit)
            g.visit(what)
        elif order == 0:
            assert isinstance(what, tuple)
            if what[1] == "generator":
                g.visit_end(_t)
        else:
            assert isinstance(what, int)
            g.counter(_t, what)
    return g


def group(inp: RouteInput, edit: RouteEdit | None = None) -> tuple[ObjectGroup, ...]:
    """The trial's generators and gates: the live rule replayed over the whole trial, then the player's word. Empty
    ``inp.counter`` / ``inp.marks`` mean "not known": no generator is taken for done, no press is added."""
    splits = edit.splits if edit is not None else ()
    groups = list(replay(visits_of(inp), inp.counter, cuts_of(inp), splits).groups())
    for join in edit.joins if edit is not None else ():
        mine = [g for g in groups if any(abs(t - j) < 0.01 for j in join for t in g.visits)]
        kinds = {g.kind for g in mine}
        if len(mine) < 2 or len(kinds) != 1:
            continue
        visits = tuple(sorted(t for g in mine for t in g.visits))
        groups = [g for g in groups if g not in mine]
        groups.append(ObjectGroup(mine[0].kind, visits, 1.0, "You said these are one."))
    return tuple(sorted(groups, key=lambda o: o.visits[0]))


def issues(groups: Sequence[ObjectGroup]) -> tuple[Issue, ...]:
    """What counting decided, for the page to say and point at: a third gate / an eighth generator joined to another."""
    out = []
    for g in groups:
        if g.why.startswith("Only"):
            kind = "third_gate" if g.kind == "exit_gate" else "too_many_gens"
            out.append(Issue(g.visits[-1], kind, g.why))
    return tuple(out)


# ------------------------------------------------------------------------------------------------- re-tethering
@dataclass(frozen=True, slots=True)
class Closure:
    """Two visits of one object in one piece: where the route had the object (``a``) and where it says the player is
    when back at it (``b``). ``dx``, ``dy``: the correction that brings b onto a (route frame)."""

    t_a: float
    t_b: float
    walked_a: float
    walked_b: float
    dx: float
    dy: float
    sure: float


def closures(inp: RouteInput, groups: Sequence[ObjectGroup]) -> list[Closure]:
    """Consecutive visits of every merged object inside one piece: the drift the route made between them."""
    by_t = {round(v.t0, 2): v for v in visits_of(inp)}
    out = []
    for g in groups:
        vs = [by_t[round(t, 2)] for t in g.visits if round(t, 2) in by_t]
        for a, b in pairwise(vs):
            if a.piece == b.piece:
                out.append(Closure(a.t0, b.t0, a.walked, b.walked, a.x - b.x, a.y - b.y, g.sure))
    return out


def drift_share(walked: float, kind: str = "generator") -> float:
    """How much of a revisit's offset is the route's drift (the rest is the side it was worked from): the drift's
    variance against the standoff's."""
    base = GATE_SIDE_SIGMA_M if kind == "exit_gate" else SIDE_SIGMA_M
    dv = (DRIFT_PER_M * max(0.0, walked)) ** 2
    return dv / (dv + base**2)


def spread(walked: F64, w_a: float, w_b: float, dx: float, dy: float) -> tuple[F64, F64]:
    """Shifts of points walked at ``walked`` for a closure between ``w_a`` and ``w_b`` that moves the PAST onto the
    present: the full (dx, dy) up to w_a, then linearly less along the way to nothing at w_b (the player's place now is
    the newest word, so the trail runs back into the object). Returns the (x, y) shifts."""
    w = np.asarray(walked, dtype=np.float64)
    span = max(w_b - w_a, 1e-6)
    f = np.clip((w_b - w) / span, 0.0, 1.0)
    return f * dx, f * dy
