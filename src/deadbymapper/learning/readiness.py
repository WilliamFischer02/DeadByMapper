"""How well trained a map is - honestly (docs/LEARNING.md "Map training").

A pure function from what the knowledge base really holds about one map to a score 0..1, a stage in words,
the one thing that limits it, and what is likely left with the basis of that estimate. The Maps page, the
map's own page, the Learning page and the pane's quality line show it.

Rules (the owner asked for "very clear" numbers, the project for honest ones):
    * An untouched map is 0 - no friendly minimum. A map without an outline is 0 ("No data").
    * "Locks on" needs MEASURED correct locks on real trials (``FitMeasure``, from the autofit lane) and no
      wrong one. There are none today, so no map can reach it.
    * More data never lowers the score unless it disagrees: every term grows with agreeing data; only the
      spread of the spots (they disagree) and low fit confidence (placements that compete) pull it down.
    * Every threshold and target below is a GUESS until the autofit lane measures what actually locks; they
      are named constants so a measured value replaces them in one place.

The formula (also in docs/LEARNING.md):

    a(n)   = 0 (n < 2), 0.6 (n = 2), 1.0 (n >= 3)      weight of a generator spot that n trials agree on
    C      = sum a(n) over the map's learned spots      confirmed spots
    S      = generator spots seen at all (in one trial or more: confirming a spot never lowers S)
    R      = routes placed by hand + sum(conf) of automatic fits that were accepted (conf >= 0.75)
    Q      = clamp(1 - (median spread of confirmed spots - 1.5 m) / 6 m, 0.5, 1)   (1 without confirmed spots)
    P      = 1 - exp(-trials / 6)
    terms  = 0.10 P + 0.25 (1 - exp(-R / 3)) + 0.50 min(1, C / 7) Q + 0.05 min(1, S / 10) [+ 0.10 walked]
    base   = terms / 0.90   (or / 1.00 when the walked share of the outline is measured)
    score  = 0.70 base, then
             < 0.35 unless C >= 3 and the turn rate is not rough            (gate to "Finds areas")
             < 0.70 unless measured locks: >= 3 trials checked, >= 2 correct, 0 wrong, one floor
             = 0.70 + 0.30 min(1, correct / 5) when that gate is open       ("Locks on")
    stage  = No data (no outline) | Outline only (no trial) | Learning (< 0.35) | Finds areas (< 0.70) | Locks on
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

STAGES = ("No data", "Outline only", "Learning", "Finds areas", "Locks on")
AREAS_AT = 0.35
LOCKS_AT = 0.70
# GUESSES (named so a measured value replaces them): a map is about one trial's worth of generators (7)
# confirmed; three placed routes make the route term 63 %; six trials make the played term 63 %.
TARGET_CONFIRMED = 7.0
ROUTES_K = 3.0
TRIALS_K = 6.0
ONCE_TARGET = 10.0
MIN_CONFIRMED_FOR_AREAS = 3.0
ALIGN_MIN_CONF = 0.75  # = localization.layout_learning.ALIGN_MIN_CONF (an automatic fit the learner uses)
# Locks on: measured on real trials, never assumed
LOCK_MIN_SCORED = 3
LOCK_MIN_CORRECT = 2
LOCK_FULL_CORRECT = 5
# the pace used when this player has too few placed routes to measure their own (a GUESS)
PACE_GUESS = 1.5
PACE_MIN_BASIS = 3


@dataclass(frozen=True, slots=True)
class FitMeasure:
    """What the autofit lane MEASURED for this map on real trials (none exist yet): how many trials had
    their automatic placement checked against the truth, how many locked correctly, how many wrongly."""

    trials_scored: int = 0
    correct_locks: int = 0
    false_locks: int = 0
    median_error_m: float | None = None
    source: str = ""  # what measured it (a bench, the review), for the basis line


@dataclass(frozen=True, slots=True)
class Pace:
    """Confirmed spots gained per placed route after a map's first one, pooled over this player's maps."""

    confirmed_per_route: float = PACE_GUESS
    routes: int = 0  # the routes (after each map's first) it was measured on
    maps: int = 0
    measured: bool = False


@dataclass(frozen=True, slots=True)
class ReadinessInput:
    map_id: str
    has_outline: bool = False  # the map has an outline (partial / verified / synthetic)
    multi_floor: bool = False
    verified: bool = False  # the outline was checked in game
    trials: int = 0  # trials recorded on it
    placed_by_hand: int = 0
    fit_conf: tuple[float, ...] = ()  # automatic placements accepted by the learner: their confidence
    best_rejected_conf: float = 0.0  # the best automatic placement NOT accepted (placements that compete)
    spots_agree: tuple[int, ...] = ()  # per learned generator spot: how many trials agree on it
    spot_sigma_m: tuple[float, ...] = ()  # per spot: its spread, metres
    outline_walked: float | None = None  # share of the outline walked (None: not measured - not counted)
    turn_rel_sigma: float | None = None
    turn_rough: bool = True
    fit: FitMeasure | None = None  # typed hook for the autofit lane

    @property
    def fitted_alone(self) -> int:
        return len(self.fit_conf)


@dataclass(frozen=True, slots=True)
class Readiness:
    score: float
    stage: str
    limit: str  # the one thing that limits it now
    left: str  # what is likely left, in plain words ("" at the top)
    basis: str  # what that estimate rests on
    parts: Mapping[str, float] = field(default_factory=dict)

    @property
    def level(self) -> int:
        """0..4 = the stage's index (for glyphs: filled cells)."""
        return STAGES.index(self.stage)


def spot_weight(n: int) -> float:
    return 0.0 if n < 2 else 0.6 if n == 2 else 1.0


def _median(v: Iterable[float]) -> float | None:
    s = sorted(float(x) for x in v if math.isfinite(float(x)))
    if not s:
        return None
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def parts_of(inp: ReadinessInput) -> dict[str, float]:
    confirmed = sum(spot_weight(n) for n in inp.spots_agree)
    once = sum(1 for n in inp.spots_agree if n == 1)
    seen = sum(1 for n in inp.spots_agree if n >= 1)
    routes = inp.placed_by_hand + sum(min(1.0, max(0.0, c)) for c in inp.fit_conf)
    sig = _median(s for n, s in zip(inp.spots_agree, inp.spot_sigma_m, strict=False) if n >= 2)
    q = 1.0 if sig is None else min(1.0, max(0.5, 1.0 - (sig - 1.5) / 6.0))
    p = 1.0 - math.exp(-max(0, inp.trials) / TRIALS_K)
    r = 1.0 - math.exp(-routes / ROUTES_K)
    c = min(1.0, confirmed / TARGET_CONFIRMED)
    s1 = min(1.0, seen / ONCE_TARGET)
    terms = 0.10 * p + 0.25 * r + 0.50 * c * q + 0.05 * s1
    norm = 0.90
    if inp.outline_walked is not None:
        terms += 0.10 * min(1.0, max(0.0, float(inp.outline_walked)))
        norm = 1.0
    return {
        "confirmed": confirmed,
        "once": float(once),
        "routes": routes,
        "spread_m": -1.0 if sig is None else sig,
        "quality": q,
        "played": p,
        "base": terms / norm,
    }


def locks_measured(fit: FitMeasure | None) -> bool:
    return (
        fit is not None
        and fit.trials_scored >= LOCK_MIN_SCORED
        and fit.correct_locks >= LOCK_MIN_CORRECT
        and fit.false_locks == 0
    )


def _score(inp: ReadinessInput, parts: Mapping[str, float]) -> float:
    if not inp.has_outline or inp.trials <= 0:
        return 0.0
    raw = LOCKS_AT * parts["base"]
    if parts["confirmed"] < MIN_CONFIRMED_FOR_AREAS or inp.turn_rough:
        raw = min(raw, AREAS_AT - 0.001)
    if locks_measured(inp.fit) and not inp.multi_floor:
        assert inp.fit is not None
        return max(raw, LOCKS_AT + 0.30 * min(1.0, inp.fit.correct_locks / LOCK_FULL_CORRECT))
    return min(raw, LOCKS_AT - 0.001)


def _stage(inp: ReadinessInput, score: float) -> str:
    if not inp.has_outline:
        return "No data"
    if inp.trials <= 0:
        return "Outline only"
    return "Locks on" if score >= LOCKS_AT else "Finds areas" if score >= AREAS_AT else "Learning"


def _limit(inp: ReadinessInput, parts: Mapping[str, float], stage: str) -> str:
    if not inp.has_outline:
        return "No map outline yet: trials are kept until there is one"
    if inp.trials <= 0:
        return "Never played in learn mode"
    if inp.multi_floor:
        return "Two floors: the pane shows an area at most here"
    if parts["routes"] <= 0:
        if inp.best_rejected_conf > 0:
            return "No route placed yet: the automatic fits compete (two or more placements look alike)"
        return "No route placed on the map yet"
    if parts["confirmed"] < MIN_CONFIRMED_FOR_AREAS:
        if parts["once"] > 0:
            return "Generator spots seen only once: a spot counts when two trials agree"
        return "Too few generator spots from the placed routes"
    if parts["quality"] < 0.8:
        return f"Spots disagree: they spread about {parts['spread_m']:.0f} m"
    if inp.turn_rough:
        return "Mouse turn rate still rough (Calibrate)"
    if stage != "Locks on":
        if inp.fit is None or inp.fit.trials_scored == 0:
            return "No lock on a real trial checked yet"
        if inp.fit.false_locks > 0:
            return "A checked trial locked in the wrong place"
        return "Too few checked trials with a correct lock"
    if parts["confirmed"] < TARGET_CONFIRMED:
        return "More confirmed generator spots"
    if not inp.verified:
        return "Map outline not checked in game"
    return ""


def pace_of(inputs: Iterable[ReadinessInput]) -> Pace:
    """This player's own pace: confirmed spot weight gained per placed route after each map's first,
    pooled over the maps with two or more placed routes (the first route of a map can confirm nothing)."""
    gained, routes, maps = 0.0, 0.0, 0
    for inp in inputs:
        p = parts_of(inp)
        if p["routes"] >= 2:
            gained += p["confirmed"]
            routes += p["routes"] - 1
            maps += 1
    if routes >= PACE_MIN_BASIS:
        return Pace(confirmed_per_route=gained / routes, routes=round(routes), maps=maps, measured=True)
    return Pace(routes=round(routes), maps=maps)


def pace_from(entries: Mapping[str, Mapping[str, Any]]) -> Pace:
    """``pace_of`` straight from the ``map_layout`` section's ``by_map``."""
    return pace_of(input_from_entry(k, v, has_outline=True) for k, v in entries.items())


def _left(inp: ReadinessInput, parts: Mapping[str, float], stage: str, pace: Pace) -> tuple[str, str]:
    if stage == "No data":
        return "a map outline (map data), then play it", "nothing can be learned on a map without an outline"
    if stage == "Outline only":
        return "play it once in learn mode, then place the route (Routes)", "nothing recorded on this map yet"
    if stage == "Locks on":
        return "", f"measured: {inp.fit.correct_locks if inp.fit else 0} correct locks on real trials, none wrong"
    if stage == "Finds areas" or inp.multi_floor:
        if inp.multi_floor:
            return "a floor model in the app (not a matter of more trials)", "two-floor maps are capped at an area"
        if inp.fit is None or inp.fit.trials_scored == 0:
            return "unknown", "no lock on a real trial has been checked yet - nobody can say how many trials it takes"
        need = max(0, LOCK_MIN_SCORED - inp.fit.trials_scored, LOCK_MIN_CORRECT - inp.fit.correct_locks)
        return (
            f"at least {need} more checked trial{'' if need == 1 else 's'} that lock correctly",
            f"measured: {inp.fit.correct_locks} of {inp.fit.trials_scored} checked trials locked correctly",
        )
    # Learning -> Finds areas: simulate more placed routes at the player's own pace
    per = max(0.05, pace.confirmed_per_route)
    pace_txt = (
        f"at your pace so far: {per:.1f} confirmed spots per placed trial ({pace.routes} on {pace.maps} map"
        f"{'' if pace.maps == 1 else 's'})"
        if pace.measured
        else f"a guess: {per:.1f} confirmed spots per placed trial (too few placed trials to measure your own)"
    )
    routes, confirmed = parts["routes"], parts["confirmed"]
    for n in range(1, 31):
        r = routes + n
        c = confirmed + per * max(0.0, n - (1 if routes < 1 else 0))
        sim = parts_of(
            ReadinessInput(
                map_id=inp.map_id,
                has_outline=True,
                trials=inp.trials + n,
                placed_by_hand=0,
                fit_conf=(1.0,) * max(0, math.ceil(r)),
                spots_agree=(3,) * int(c) + ((2,) if c - int(c) >= 0.6 else ()),
                spot_sigma_m=(parts["spread_m"] if parts["spread_m"] > 0 else 1.5,) * (int(c) + 1),
                outline_walked=inp.outline_walked,
            )
        )
        if LOCKS_AT * sim["base"] >= AREAS_AT and sim["confirmed"] >= MIN_CONFIRMED_FOR_AREAS:
            words = f"about {n} more placed trial{'' if n == 1 else 's'}"
            if inp.turn_rough:
                words += " and a settled turn rate"
            return words, pace_txt
    return "more than 30 placed trials at this pace", pace_txt


def readiness(inp: ReadinessInput, pace: Pace | None = None) -> Readiness:
    """The training level of one map (pure; docs/LEARNING.md "Map training")."""
    parts = parts_of(inp)
    score = round(_score(inp, parts), 3)
    stage = _stage(inp, score)
    left, basis = _left(inp, parts, stage, pace or Pace())
    return Readiness(score=score, stage=stage, limit=_limit(inp, parts, stage), left=left, basis=basis, parts=parts)


def input_from_entry(
    map_id: str,
    entry: Mapping[str, Any] | None,
    *,
    has_outline: bool,
    multi_floor: bool = False,
    verified: bool = False,
    turn_rel_sigma: float | None = None,
    turn_rough: bool = True,
    fit: FitMeasure | None = None,
) -> ReadinessInput:
    """One map's ``map_layout`` knowledge entry (+ what the map data and the turn rate say) as the input."""
    k = entry or {}
    manual, accepted, rejected = 0, [], 0.0
    for a in (k.get("alignments") or {}).values():
        conf = float(a.get("conf") or 0.0)
        if str(a.get("source") or "") == "manual":
            manual += 1
        elif conf >= ALIGN_MIN_CONF:
            accepted.append(round(conf, 3))
        else:
            rejected = max(rejected, conf)
    if not k.get("alignments") and int(k.get("aligned") or 0) > 0:
        manual = int(k.get("aligned") or 0)  # an older entry without its alignments: count what it says
    gens = list(k.get("generators") or [])
    return ReadinessInput(
        map_id=map_id,
        has_outline=has_outline and str(k.get("waiting_for") or "") != "map outline",
        multi_floor=multi_floor or str(k.get("waiting_for") or "") == "floors",
        verified=verified,
        trials=int(k.get("trials") or 0),
        placed_by_hand=manual,
        fit_conf=tuple(accepted),
        best_rejected_conf=round(rejected, 3),
        spots_agree=tuple(int(g.get("trials") or 0) for g in gens),
        spot_sigma_m=tuple(float(g.get("sigma") or 3.0) for g in gens),
        turn_rel_sigma=turn_rel_sigma,
        turn_rough=turn_rough,
        fit=fit,
    )


__all__ = [
    "AREAS_AT",
    "LOCKS_AT",
    "STAGES",
    "FitMeasure",
    "Pace",
    "Readiness",
    "ReadinessInput",
    "input_from_entry",
    "pace_from",
    "pace_of",
    "parts_of",
    "readiness",
    "spot_weight",
]
