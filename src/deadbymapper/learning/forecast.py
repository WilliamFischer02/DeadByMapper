"""How close is the player to a match on a map the app can follow? (docs/LEARNING.md "Forecast").

Pure functions over what the knowledge base holds (read-only) and the map registry's list of maps in play.

Two parts:
    (a) per map, its stage today (``readiness``) and how many more PLACED routes it needs for the next stage;
    (b) the chance that the next match is on a map at each stage, and how many matches until that chance
        reaches 1 in 4 / 1 in 2 - under two assumptions: the player places the route after every match, or
        places none.

Honesty rules:
    * "Locks on" (the only stage that may be called accurate) needs MEASURED correct locks on real trials. No
      trial count produces those with today's method (docs/research/2026-12-16/observability.md: generator
      spots learned from play are at best slot level, ~5 m, and give no unique pose in 90 s even to an ideal
      observer). So its forecast is "not reachable with today's method", never a number.
    * Without placed routes nothing advances (automatic placement is off): "places none" is "not reachable"
      unless the stage is already there.
    * Ranges, not numbers: the map draw (seeded simulation) and the learning pace (a measured pace from few
      routes is uncertain by a factor of about 2 - a GUESS) both widen it.

Map draw: the next map is drawn from the maps in play with p_m = (n_m + a / M) / (N + a) - the player's own
counts n_m shrunk to uniform. ``a`` is the Dirichlet-multinomial maximum-likelihood strength on a grid, capped at
``ALPHA_MAX``; with counts that look uniform it is the cap (nearly uniform).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .readiness import (
    AREAS_AT,
    MIN_CONFIRMED_FOR_AREAS,
    STAGES,
    Pace,
    ReadinessInput,
    parts_of,
    readiness,
)

TARGETS = (0.25, 0.50)
NEED_CAP = 80  # placed routes per map beyond which we say "not within reach" (a GUESS of what a player does)
ALPHA_GRID = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
ALPHA_MAX = 500.0
RUNS = 200
SEED = 1729
HORIZON = 5000  # matches; a target not reached by then is "not within reach"
PACE_SPREAD = 2.0  # the measured pace may be off by this factor either way (GUESS: few routes behind it)
PACE_SPREAD_MANY = 1.3  # ... once 10 or more routes are behind it
# Routes placed WITH POINTS (>= 2 of the player's own keyframes): confirmed RIGHT spots per route after a map's first,
# SIMULATED (tools/forecast_pace.py, 60 seeds, the real clustering, 4 generators visited per trial, place error
# median 5 m / p90 12-20 m from the truth ledger; table in docs/LEARNING.md "Forecast"). fast = pool 14 / p90 12 m,
# mid = pool 24 / p90 12 m, slow = pool 40 / p90 20 m. Replaced by the measured pace once POINTS_MIN_MAPS maps have
# two or more such routes.
POINTS_PACE_FAST = 0.43
POINTS_PACE_MID = 0.31
POINTS_PACE_SLOW = 0.22
POINTS_MIN_ANCHORS = 2
POINTS_MIN_MAPS = 2


@dataclass(frozen=True, slots=True)
class MapState:
    map_id: str
    name: str = ""
    stage: str = "Outline only"
    trials: int = 0
    placed: int = 0
    unplaced: tuple[str, ...] = ()  # trial keys ("<session>#<i>") not placed by hand, newest last
    need: int | None = None  # more placed routes for the next stage (Learning -> Finds areas); None: not by routes
    need_lo: int | None = None  # ... at the fast end of the pace range
    need_hi: int | None = None  # ... at the slow end
    lacks: str = ""  # the one thing that limits it (readiness.limit)
    multi_floor: bool = False


@dataclass(frozen=True, slots=True)
class Reach:
    """Matches until the chance of the next match being on a map at ``stage`` or better reaches ``target``."""

    stage: str
    target: float
    places_every: tuple[int, int] | None  # (lo, hi) if reachable placing the route after every match
    places_none: tuple[int, int] | None  # (lo, hi) without placing; (0, 0) already there; None: not reachable
    why: str = ""


@dataclass(frozen=True, slots=True)
class Forecast:
    maps_in_play: int
    trials: int
    chance: Mapping[str, float]  # stage -> chance the next match is on a map at that stage today (sums to 1)
    reach: tuple[Reach, ...]
    closest: tuple[MapState, ...]  # nearest to the next stage, best first
    place_first: MapState | None  # the map whose unplaced route raises the chance most
    place_key: str = ""  # that route's trial key
    headline: str = ""
    detail: str = ""
    waiting: int = 0  # recorded matches that can be placed today
    backlog: tuple[float, float] = (0.0, 0.0)  # chance on a Finds-areas map after placing them all (slow, fast)
    basis: str = ""
    draw: str = ""  # how the map draw was chosen
    states: tuple[MapState, ...] = field(default_factory=tuple)


# ------------------------------------------------------------------ (b) the map draw


def _dm_loglik(counts: np.ndarray, alpha: float) -> float:
    """Dirichlet-multinomial log likelihood (symmetric, total strength ``alpha``) of ``counts``, up to a constant."""
    m = len(counts)
    a = alpha / m
    n = float(counts.sum())
    return float(math.lgamma(alpha) - math.lgamma(n + alpha) + sum(math.lgamma(c + a) - math.lgamma(a) for c in counts))


def draw_strength(counts: Sequence[int]) -> float:
    """Shrinkage strength ``a`` toward uniform: the grid value with the highest marginal likelihood."""
    c = np.asarray(list(counts), dtype=float)
    if c.size == 0 or c.sum() <= 0:
        return ALPHA_MAX
    best = max(ALPHA_GRID, key=lambda a: (_dm_loglik(c, a), a))  # ties: the stronger shrink
    return min(best, ALPHA_MAX)


def map_draw(maps_in_play: Sequence[str], counts: Mapping[str, int]) -> tuple[dict[str, float], float]:
    """p(next match on map) for every map in play, and the shrink strength used. Counts of maps not in play are
    ignored (an old map, a test arena)."""
    ids = list(dict.fromkeys(maps_in_play))
    if not ids:
        return {}, ALPHA_MAX
    n = np.array([max(0, int(counts.get(m, 0))) for m in ids], dtype=float)
    a = draw_strength(n.astype(int).tolist())
    p = (n + a / len(ids)) / (n.sum() + a)
    p = p / p.sum()
    return {m: float(x) for m, x in zip(ids, p, strict=True)}, a


def uniform_check(maps_in_play: int, counts: Sequence[int]) -> tuple[float, float, float]:
    """(observed repeats, expected repeats under uniform, z): repeats = sum n(n-1)/2 (pairs of trials on one map).
    A z near 0 means the counts look like a uniform draw."""
    c = [int(x) for x in counts if int(x) > 0]
    n = sum(c)
    obs = sum(x * (x - 1) / 2 for x in c)
    if maps_in_play <= 0 or n < 2:
        return obs, 0.0, 0.0
    pairs = n * (n - 1) / 2
    p = 1.0 / maps_in_play
    exp = pairs * p
    # variance of the number of coinciding pairs (approximately Poisson for small p)
    sd = math.sqrt(max(exp * (1 - p), 1e-9))
    return obs, exp, (obs - exp) / sd


# ------------------------------------------------------------------ (a) per map: routes to the next stage


def routes_to_areas(inp: ReadinessInput, per_route: float, cap: int = NEED_CAP) -> int | None:
    """More placed routes until ``inp`` reaches Finds areas at ``per_route`` confirmed spots per route (the
    readiness simulation, longer). 0: already there. None: not within ``cap`` routes, or not by routes at all."""
    r = readiness(inp)
    if r.stage in ("Finds areas", "Locks on"):
        return 0
    if r.stage == "No data":
        return None
    parts = parts_of(inp)
    per = max(0.0, per_route)
    routes, confirmed = parts["routes"], parts["confirmed"]
    spread = parts["spread_m"] if parts["spread_m"] > 0 else 1.5
    for n in range(1, cap + 1):
        rr = routes + n
        c = confirmed + per * max(0.0, n - (1 if routes < 1 else 0))
        sim = parts_of(
            ReadinessInput(
                map_id=inp.map_id,
                has_outline=True,
                trials=inp.trials + n,
                fit_conf=(1.0,) * max(0, math.ceil(rr)),
                spots_agree=(3,) * int(c) + ((2,) if c - int(c) >= 0.6 else ()),
                spot_sigma_m=(spread,) * (int(c) + 1),
                outline_walked=inp.outline_walked,
            )
        )
        if 0.70 * sim["base"] >= AREAS_AT and sim["confirmed"] >= MIN_CONFIRMED_FOR_AREAS:
            return n
    return None


def pace_range(pace: Pace) -> tuple[float, float, float]:
    """(fast, mid, slow) confirmed spots per placed route."""
    mid = max(0.02, pace.confirmed_per_route)
    k = PACE_SPREAD_MANY if pace.measured and pace.routes >= 10 else PACE_SPREAD
    return mid * k, mid, mid / k


def points_pace(inputs: Iterable[ReadinessInput], points: Mapping[str, int]) -> tuple[tuple[float, float, float], bool]:
    """(fast, mid, slow) for routes placed with points, and whether it is MEASURED. Measured only when
    ``POINTS_MIN_MAPS`` maps have two or more such routes (their maps' pace; older routes there count too - a
    first approximation); else the simulated constants."""
    maps = [i for i in inputs if int(points.get(i.map_id, 0)) >= 2]
    if len(maps) >= POINTS_MIN_MAPS:
        from .readiness import pace_of

        pc = pace_of(maps)
        if pc.measured:
            return pace_range(pc), True
    return (POINTS_PACE_FAST, POINTS_PACE_MID, POINTS_PACE_SLOW), False


def map_state(
    inp: ReadinessInput,
    pace: Pace,
    *,
    name: str = "",
    unplaced: Sequence[str] = (),
    paces: tuple[float, float, float] | None = None,
) -> MapState:
    r = readiness(inp, pace)
    fast, mid, slow = paces or pace_range(pace)
    by_routes = r.stage in {"Learning", "Outline only"}
    need = routes_to_areas(inp, mid) if by_routes else (0 if r.stage in ("Finds areas", "Locks on") else None)
    lo = routes_to_areas(inp, fast) if by_routes else need
    hi = routes_to_areas(inp, slow) if by_routes else need
    return MapState(
        map_id=inp.map_id,
        name=name or inp.map_id,
        stage=r.stage,
        trials=inp.trials,
        placed=inp.placed_by_hand,
        unplaced=tuple(unplaced),
        need=need,
        need_lo=lo,
        need_hi=hi,
        lacks=r.limit,
        multi_floor=inp.multi_floor,
    )


# ------------------------------------------------------------------ the forecast


def chance_by_stage(states: Iterable[MapState], p: Mapping[str, float]) -> dict[str, float]:
    out = {s: 0.0 for s in STAGES}
    for st in states:
        out[st.stage] = out.get(st.stage, 0.0) + float(p.get(st.map_id, 0.0))
    tot = sum(out.values())
    if tot > 0:
        out = {k: v / tot for k, v in out.items()}
    return out


def _sim_reach(
    probs: np.ndarray, needs: np.ndarray, targets: Sequence[float], runs: int = RUNS, seed: int = SEED
) -> list[tuple[int, int] | None]:
    """Matches until the mass of maps that have collected their ``needs`` placed routes reaches each target.
    Each map's time is a negative binomial (``need`` successes at its own chance per match): the map draws
    are treated as independent across maps (Poissonised multinomial; exact enough for chances of a few %).
    needs < 0: never. Returns (p10, p90) per target, or None when the median run does not get there."""
    rng = np.random.default_rng(seed)
    m = len(probs)
    if m == 0:
        return [None for _ in targets]
    times = np.full((runs, m), np.inf)
    for j in range(m):
        k, pj = int(needs[j]), float(probs[j])
        if k == 0:
            times[:, j] = 0.0
        elif k > 0 and pj > 0:
            times[:, j] = rng.negative_binomial(k, pj, size=runs) + k
    order = np.argsort(times, axis=1)
    t_sorted = np.take_along_axis(times, order, axis=1)
    mass = np.cumsum(probs[order], axis=1)
    out: list[tuple[int, int] | None] = []
    for tgt in targets:
        hit = mass >= tgt - 1e-12
        idx = np.where(hit.any(axis=1), hit.argmax(axis=1), m - 1)
        t = t_sorted[np.arange(runs), idx]
        t = np.where(hit.any(axis=1), t, np.inf)
        if not np.isfinite(np.median(t)) or np.median(t) > HORIZON:
            out.append(None)
            continue
        lo, hi = np.percentile(t, [10, 90], method="higher")  # a rank of the runs, never between two
        out.append((math.ceil(lo), math.ceil(hi) if np.isfinite(hi) else HORIZON))
    return out


def _reach_areas(states: Sequence[MapState], p: Mapping[str, float]) -> list[Reach]:
    ids = [s.map_id for s in states]
    probs = np.array([p.get(i, 0.0) for i in ids], dtype=float)
    now = sum(float(p.get(s.map_id, 0.0)) for s in states if s.stage in ("Finds areas", "Locks on"))
    out = []
    # the matches already recorded and placeable count as a head start (the player places them as well)
    fast = np.array([-1 if s.need_lo is None else max(0, s.need_lo - len(s.unplaced)) for s in states])
    slow = np.array([-1 if s.need_hi is None else max(0, s.need_hi - len(s.unplaced)) for s in states])
    r_fast = _sim_reach(probs, fast, TARGETS)
    r_slow = _sim_reach(probs, slow, TARGETS)
    for tgt, a, b in zip(TARGETS, r_fast, r_slow, strict=True):
        none = (0, 0) if now >= tgt else None
        if now >= tgt:
            every: tuple[int, int] | None = (0, 0)
        elif a is None:
            every = None
        else:
            hi = b[1] if b is not None else None
            every = (a[0], hi) if hi is not None else (a[0], -1)  # -1: no upper end within reach
        why = "" if every is not None else f"fewer than {tgt:.0%} of matches land on maps that could get there"
        out.append(Reach(stage="Finds areas", target=tgt, places_every=every, places_none=none, why=why))
    return out


def _reach_locks(p: Mapping[str, float], states: Sequence[MapState]) -> list[Reach]:
    now = sum(float(p.get(s.map_id, 0.0)) for s in states if s.stage == "Locks on")
    return [
        Reach(
            stage="Locks on",
            target=t,
            places_every=(0, 0) if now >= t else None,
            places_none=(0, 0) if now >= t else None,
            why=""
            if now >= t
            else "no map can lock on with today's method: generator spots learned from play are too coarse "
            "(about 5 m) to fix where you are, and no lock on a real trial has been checked",
        )
        for t in TARGETS
    ]


def _value_of_placing(states: Sequence[MapState], p: Mapping[str, float]) -> tuple[MapState | None, str]:
    """The map whose newest unplaced route brings the 1-in-4 Finds-areas point nearest: fewest routes still
    needed, weighted by how often the map comes up (expected matches to collect the rest ~ need / p)."""
    best, key, score = None, "", math.inf
    for s in states:
        if not s.unplaced or s.need is None or s.need <= 0 or s.multi_floor:
            continue
        pm = float(p.get(s.map_id, 0.0))
        if pm <= 0:
            continue
        sc = (s.need - 1) / pm  # matches still needed on this map after placing this one
        if sc < score or (sc == score and best is not None and s.map_id < best.map_id):
            best, key, score = s, s.unplaced[-1], sc
    return best, key


def _backlog_chance(states: Sequence[MapState], p: Mapping[str, float]) -> tuple[float, float]:
    """Chance that a match lands on a Finds-areas (or better) map once every waiting match is placed and no new one
    is played: (at the slow pace, at the fast pace)."""
    good = ("Finds areas", "Locks on")
    lo = hi = 0.0
    for s in states:
        pm = float(p.get(s.map_id, 0.0))
        if s.stage in good:
            lo += pm
            hi += pm
            continue
        if s.multi_floor:
            continue
        n = len(s.unplaced)
        if s.need_hi is not None and n >= s.need_hi:
            lo += pm
        if s.need_lo is not None and n >= s.need_lo:
            hi += pm
    return lo, hi


def _chance_words(c: tuple[float, float]) -> str:
    lo, hi = (round(x * 100) for x in c)
    return f"about {hi} %" if lo == hi else f"{lo}-{hi} %"


def _range_words(r: tuple[int, int]) -> str:
    lo, hi = r
    if hi < 0:
        return f"at least {lo}"
    lo, hi = _round(lo), _round(hi)
    return f"about {lo}" if lo == hi else f"about {lo}-{hi}"


def _round(n: int) -> int:
    if n < 20:
        return n
    step = 10 if n < 200 else 50 if n < 1000 else 100
    return int(round(n / step) * step)


def forecast(
    inputs: Sequence[ReadinessInput],
    pace: Pace,
    maps_in_play: Sequence[str],
    *,
    names: Mapping[str, str] | None = None,
    unplaced: Mapping[str, Sequence[str]] | None = None,
    points: Mapping[str, int] | None = None,
    waiting: Mapping[str, Sequence[str]] | None = None,
) -> Forecast:
    """The whole answer (pure). ``inputs``: one per map in play (missing maps count as never played);
    ``unplaced``: per map, its trials not placed by hand (newest last); ``points``: per map, routes placed with
    the player's points; ``waiting``: per map, unplaced trials that can be placed TODAY (video kept), newest last.
    The "place every route" forecast uses the with-points pace only (``points_pace``)."""
    names = names or {}
    unplaced = unplaced or {}
    points = points or {}
    waiting = waiting if waiting is not None else unplaced
    paces, paces_measured = points_pace(inputs, points)
    by_id = {i.map_id: i for i in inputs}
    ids = list(dict.fromkeys(maps_in_play))
    states = tuple(
        map_state(
            by_id.get(m) or ReadinessInput(map_id=m, has_outline=True),
            pace,
            name=names.get(m, m),
            unplaced=tuple(waiting.get(m, ())),
            paces=paces,
        )
        for m in ids
    )
    counts = {s.map_id: s.trials for s in states}
    total = sum(counts.values())
    p, _a = map_draw(ids, counts)
    chance = chance_by_stage(states, p)
    reach = tuple(_reach_areas(states, p) + _reach_locks(p, states))
    learning = [s for s in states if s.stage in ("Learning", "Outline only") and s.need is not None]
    closest = tuple(sorted(learning, key=lambda s: (s.need, -s.trials, s.map_id))[:3])
    place, key = _value_of_placing(states, p)
    obs, exp, z = uniform_check(len(ids), list(counts.values()))
    draw = (
        f"maps come up about evenly: your {total} trials on {sum(1 for c in counts.values() if c)} of {len(ids)} "
        f"maps repeat {obs:.0f} times where an even draw gives {exp:.0f}"
        if abs(z) < 2
        else f"your {total} trials favour some maps ({obs:.0f} repeats where an even draw gives {exp:.0f}): "
        "the chances lean toward them"
    )
    fast, _mid, slow = paces
    old = pace.confirmed_per_route
    basis = (
        f"{'your measured pace' if paces_measured else 'a simulated pace'} for routes placed with points: "
        f"{slow:.2f}-{fast:.2f} confirmed generator spots per route (older routes placed without points: "
        f"{old:.2f}{'' if pace.measured else ', a guess'}); {draw}; Locks on needs checked locks on real trials"
    )
    n_wait = sum(len(v) for m, v in waiting.items() if m in set(ids))
    backlog = _backlog_chance(states, p)
    if not ids:
        return Forecast(0, 0, chance, (), (), None, "", "No maps known yet.", "", basis, draw, states)
    locked_now = chance.get("Locks on", 0.0)
    areas = next(r for r in reach if r.stage == "Finds areas" and r.target == TARGETS[0])
    locks_txt = "Tracking you accurately (Locks on) is not reachable with today's method."
    if locked_now >= TARGETS[0]:
        headline = f"About {round(locked_now * 100)} % of your matches land on a map that tracks you accurately."
        detail = ""
    elif total == 0:
        headline = "Nothing learned yet: play a few matches in learn mode, then place their routes."
        detail = locks_txt
    elif areas.places_every == (0, 0):
        headline = "1 in 4 of your matches already lands on a map where the app should show your area."
        detail = locks_txt
    elif areas.places_every is not None:
        head = f"{_range_words(areas.places_every).capitalize()} more matches, if you place each route"
        headline = head + (f" and the {n_wait} you already have." if n_wait else ".")
        detail = (
            "Until 1 in 4 of your matches lands on a map where the app should be able to show your area (not yet "
            "checked on a real match); never if "
            "no route is placed. " + locks_txt
        )
    else:
        headline = "Finding your area stays out of reach at today's pace, even placing every route."
        detail = locks_txt
    if n_wait and backlog[1] > 0:
        detail += f" Placing the {n_wait} matches you already have: {_chance_words(backlog)} of matches."
    elif n_wait:
        detail += f" Placing the {n_wait} you already have brings no map there yet."
    return Forecast(
        maps_in_play=len(ids),
        trials=total,
        chance=chance,
        reach=reach,
        closest=closest,
        place_first=place,
        place_key=key,
        headline=headline,
        detail=detail,
        waiting=n_wait,
        backlog=backlog,
        basis=basis,
        draw=draw,
        states=states,
    )


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def trial_words(key: str) -> str:
    """'2026-12-16_130138#0' -> '16 Dec, 13:01' (the player's own words for a trial); the key itself if odd."""
    try:
        day, rest = key.split("_", 1)
        _, mo, d = day.split("-")
        return f"{int(d)} {_MONTHS[int(mo) - 1]}, {rest[:2]}:{rest[2:4]}"
    except (ValueError, IndexError):
        return key


def _need_words(s: MapState) -> str:
    if s.need is None:
        return "not by placing routes"
    lo, hi = s.need_lo, s.need_hi
    if lo is None:
        lo = s.need
    if hi is None:
        return f"{lo} or more placed routes"
    return f"{lo} placed route{'' if lo == 1 else 's'}" if lo == hi else f"{lo}-{hi} placed routes"


def forecast_dict(f: Forecast) -> dict[str, object]:
    """The card's data (QML): plain words and numbers only."""
    bars = [
        {"stage": s, "chance": round(float(f.chance.get(s, 0.0)), 4)}
        for s in STAGES
        if s != "No data" or f.chance.get(s, 0.0) > 0
    ]
    closest = [
        {
            "mapId": s.map_id,
            "name": s.name,
            "lacks": s.lacks,
            "need": _need_words(s),
            "chance": 0.0,
        }
        for s in f.closest
    ]
    act: dict[str, object] = {}
    if f.place_first is not None and f.place_key:
        act = {
            "key": f.place_key,
            "mapId": f.place_first.map_id,
            "text": f"Place the route of {f.place_first.name}, {trial_words(f.place_key)}",
        }
    waiting_txt = f"{f.waiting} recorded match{'' if f.waiting == 1 else 'es'} can be placed now" if f.waiting else ""
    reach = [
        {
            "stage": r.stage,
            "target": r.target,
            "every": list(r.places_every) if r.places_every is not None else None,
            "none": list(r.places_none) if r.places_none is not None else None,
            "why": r.why,
        }
        for r in f.reach
    ]
    return {
        "headline": f.headline,
        "detail": f.detail,
        "basis": f.basis,
        "bars": bars,
        "closest": closest,
        "action": act,
        "waiting": waiting_txt,
        "reach": reach,
        "trials": f.trials,
        "maps": f.maps_in_play,
    }


def with_placed(inp: ReadinessInput, n: int = 1) -> ReadinessInput:
    """``inp`` with ``n`` more routes placed by hand (and no new spot) - for tests and the 'place first' check."""
    return replace(inp, placed_by_hand=inp.placed_by_hand + n)


__all__ = [
    "Forecast",
    "MapState",
    "Reach",
    "chance_by_stage",
    "draw_strength",
    "forecast",
    "map_draw",
    "map_state",
    "pace_range",
    "routes_to_areas",
    "uniform_check",
    "with_placed",
]
