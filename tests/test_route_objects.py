"""One generator is ONE generator (localization/route_objects.py): offline grouping, the live pane, re-tethering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    CheckpointObserved,
    GenCounterObserved,
    InteractionKind,
    InteractionObserved,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
)
from deadbymapper.localization import route_edit as re_
from deadbymapper.localization import route_objects as ro
from deadbymapper.localization.route_edit import Gap, RouteEdit, RouteInput
from deadbymapper.sim.route_visits import simulate
from deadbymapper.world.map_registry import MapRegistry
from deadbymapper.world.match_model import MatchModel

S = 1_000_000_000
HZ = 10.0


def route(corners: list[tuple[float, float]], speed: float = 4.0) -> tuple[np.ndarray, ...]:
    """(t, x, y, length) of a walk along ``corners`` at ``speed``, sampled at HZ."""
    xs, ys = [corners[0][0]], [corners[0][1]]
    for (ax, ay), (bx, by) in pairwise(corners):
        n = max(int(math.hypot(bx - ax, by - ay) / speed * HZ), 1)
        xs += list(np.linspace(ax, bx, n + 1)[1:])
        ys += list(np.linspace(ay, by, n + 1)[1:])
    x, y = np.array(xs), np.array(ys)
    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    return np.arange(len(x)) / HZ, x, y, np.cumsum(step)


def at(t: np.ndarray, x: np.ndarray, y: np.ndarray, px: float, py: float, after: float = -1.0) -> float:
    """The first time after ``after`` the walk passes (px, py)."""
    d = np.hypot(x - px, y - py)
    d[t <= after] = np.inf
    return float(t[int(np.argmin(d))])


def loop(start: tuple[float, float], length_m: float, end: tuple[float, float]) -> list[tuple[float, float]]:
    """A square detour of about ``length_m`` from ``start`` that comes back to ``end``."""
    side = length_m / 4.0
    sx, sy = start
    return [(sx, sy - side), (sx + side, sy - side), (sx + side, sy), end]


def groups_of(
    inp: RouteInput, counter: Sequence[tuple[float, int]] = (), edit: RouteEdit | None = None
) -> list[tuple[float, ...]]:
    return [g.visits for g in ro.group(replace(inp, counter=tuple(counter)), edit) if g.kind == "generator"]


# ------------------------------------------------------------------------------- the cases the owner described
def test_two_sides_of_one_generator_are_one_even_with_a_little_drift():
    """Worked from the north side, chased round the block (90 m, 23 s), back on the south side: 5 m apart, the route
    says 6.8 m (1.8 m of drift). Before M16: two generators (6 m from the first place; 10 m only within 20 s)."""
    t, x, y, length = route([(0.0, 0.0), *loop((0.0, 0.0), 90.0, (0.0, 6.8)), (0.0, 30.0)])
    tb = at(t, x, y, 0.0, 6.8, after=5.0)
    inp = RouteInput(t, x, y, length, (), ((0.0, 1.0, "generator"), (tb, tb + 15.0, "generator")))
    assert groups_of(inp) == [(0.0, tb)]
    assert len(re_.group_objects(inp)) == 1  # the contract's entry point is this rule now


def test_a_revisit_after_300_m_with_8_m_of_drift_is_the_same_generator():
    corners = [(0.0, 0.0), (75.0, 0.0), (75.0, 75.0), (0.0, 75.0), (8.0, 0.5), (8.0, 40.0)]
    t, x, y, length = route(corners)
    ta, tb = 0.0, at(t, x, y, 8.0, 0.5, after=50.0)
    inp = RouteInput(t, x, y, length, (), ((ta, ta + 1.0, "generator"), (tb, tb + 1.0, "generator")))
    (g,) = ro.group(inp)
    assert g.visits == (ta, tb) and g.sure >= ro.APPLY_SURE and "drifts" in g.why


def test_two_real_generators_13_m_apart_stay_two():
    t, x, y, length = route([(0.0, 0.0), (0.0, -10.0), (13.0, -10.0), (13.0, 0.0), (13.0, 20.0)])
    ta, tb = 0.0, at(t, x, y, 13.0, 0.0)
    inp = RouteInput(t, x, y, length, (), ((ta, ta + 1.0, "generator"), (tb, tb + 1.0, "generator")))
    assert groups_of(inp) == [(ta,), (tb,)]


def test_a_finished_generator_is_not_merged_with_a_fresh_repair_elsewhere():
    """Finished while the player was at it (the counter dropped, they let go at once); 200 m later a REPAIR 5.5 m
    from it is another generator. Before M16 (6 m) the two were one, and the finished one was reopened."""
    corners = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0), (5.5, 0.0), (5.5, -30.0)]
    t, x, y, length = route(corners)
    tb = at(t, x, y, 5.5, 0.0, after=10.0)
    stops = ((0.0, 0.05, "generator"), (tb, tb + 2.0, "generator"))
    inp = RouteInput(t, x, y, length, (), stops)
    counter = [(0.0, 5), (0.04, 4)]
    assert groups_of(inp, counter=counter) == [(0.0,), (tb,)]
    assert groups_of(inp) == [(0.0, tb)]  # without the counter the distance alone says "the same"


def test_a_repair_right_at_a_done_generator_is_it_the_drop_was_a_teammates():
    t, x, y, length = route([(0.0, 0.0), (0.0, -10.0), (8.0, -10.0), (1.0, 0.0), (1.0, 20.0)])
    tb = at(t, x, y, 1.0, 0.0, after=2.0)
    inp = RouteInput(t, x, y, length, (), ((0.0, 0.05, "generator"), (tb, tb + 2.0, "generator")))
    assert groups_of(inp, counter=[(0.0, 5), (0.04, 4)]) == [(0.0, tb)]


def test_two_generators_finished_by_the_player_are_never_counted_into_one():
    """Eight generators 20 m apart in one piece: one too many. The two the player finished are the closest pair the
    count could join - but a generator is finished once, so another pair is joined (as a proposal)."""
    t, x, y, length = route([(20.0 * k, 0.0) for k in range(9)])
    tk = [at(t, x, y, 20.0 * k, 0.0) for k in range(8)]
    tk[1] = at(t, x, y, 14.0, 0.0)  # the second one 14 m from the first: the likeliest pair, if it could be one
    inp = RouteInput(t, x, y, length, (), tuple((a, a + 1.0, "generator") for a in tk))
    joined = [g.visits for g in ro.group(inp) if len(g.visits) > 1]
    assert joined == [(tk[0], tk[1])]  # without the counter: the 14 m pair
    counter = [(0.0, 5), (tk[0] + 0.9, 4), (tk[1] + 0.9, 3)]
    joined = [g for g in ro.group(replace(inp, counter=tuple(counter))) if len(g.visits) > 1]
    assert len(joined) == 1 and joined[0].visits != (tk[0], tk[1]) and joined[0].sure < ro.APPLY_SURE


def test_a_third_exit_gate_means_the_route_drifted_and_the_pair_is_said():
    """Two gates exist. Gate stops at the start, 60 m on, and after 150 m walked 30 m from the first - farther than the
    route drifts in 150 m, so no distance joins it; but only two gates exist: the likeliest pair is one, and the drift
    between them is said for the solver and the page."""
    t, x, y, length = route([(0.0, 0.0), (0.0, 60.0), (30.0, 60.0), (30.0, 0.0), (30.0, -10.0)])
    t1, t2, t3 = 0.0, at(t, x, y, 0.0, 60.0), at(t, x, y, 30.0, 0.0)
    stops = ((t1, t1 + 3.0, "exit_gate"), (t2, t2 + 3.0, "exit_gate"), (t3, t3 + 3.0, "exit_gate"))
    inp = RouteInput(t, x, y, length, (), stops)
    gates = [g for g in ro.group(inp) if g.kind == "exit_gate"]
    assert len(gates) == 2
    joined = next(g for g in gates if len(g.visits) == 2)
    assert joined.visits == (t1, t3) and "drifted about 30 m" in joined.why
    assert [i.kind for i in ro.issues(ro.group(inp))] == ["third_gate"]
    assert len([g for g in re_.group_objects(inp) if g.kind == "exit_gate"]) == 2


def test_across_a_carry_a_merge_is_only_proposed():
    """Eight generator stops, each piece its own (seven carries): the eighth must be one of the seven, but which one
    no distance can say - a proposal, never applied (sure below APPLY_SURE)."""
    corners = [(20.0 * k, 0.0) for k in range(9)]
    t, x, y, length = route(corners)
    tk = [at(t, x, y, 20.0 * k, 0.0) for k in range(8)]
    gaps = tuple(Gap(a + 2.0, a + 3.0, "carry", 300.0) for a in tk[:-1])
    inp = RouteInput(t, x, y, length, gaps, tuple((a, a + 1.0, "generator") for a in tk))
    gens = ro.group(inp)
    assert len(gens) == 7
    joined = [g for g in gens if len(g.visits) == 2]
    assert len(joined) == 1 and joined[0].sure < ro.APPLY_SURE and "carry" in joined[0].why


def test_counting_can_make_a_merge_across_a_carry_certain():
    """Seven generators 30 m apart on the way to a short carry (1 m), then an eighth 40 m from where the carry was.
    The turn across the carry is unknown, but the distance to the carry point is kept: only the generator that stood
    40 m before it can be the eighth - counting makes that merge certain."""
    t, x, y, length = route([(0.0, 0.0), (190.0, 0.0), (190.0, 40.0), (190.0, 45.0)])
    tk = [at(t, x, y, 30.0 * k, 0.0) for k in range(7)]
    tc = at(t, x, y, 190.0, 0.0)
    t8 = at(t, x, y, 190.0, 40.0)
    inp = RouteInput(
        t, x, y, length, (Gap(tc, tc + 0.5, "carry", 1.0),), tuple((a, a + 1.0, "generator") for a in [*tk, t8])
    )
    joined = [g for g in ro.group(inp) if len(g.visits) == 2]
    assert len(joined) == 1 and joined[0].visits == (tk[5], t8) and joined[0].sure == 1.0


def test_the_players_joins_and_splits_win():
    corners = [(0.0, 0.0), (75.0, 0.0), (75.0, 75.0), (0.0, 75.0), (8.0, 0.5), (8.0, 40.0)]
    t, x, y, length = route(corners)
    tb = at(t, x, y, 8.0, 0.5, after=50.0)
    tc = at(t, x, y, 8.0, 40.0, after=tb)
    stops = ((0.0, 1.0, "generator"), (tb, tb + 1.0, "generator"), (tc, tc + 1.0, "generator"))
    inp = RouteInput(t, x, y, length, (), stops)
    assert groups_of(inp) == [(0.0, tb), (tc,)]
    assert groups_of(inp, edit=RouteEdit(splits=(tb,))) == [(0.0,), (tb,), (tc,)]
    joined = ro.group(inp, RouteEdit(joins=((0.0, tc),)))
    assert [g.visits for g in joined] == [(0.0, tb, tc)] and joined[0].sure == 1.0 and "You said" in joined[0].why


def test_the_allowance_grows_with_the_metres_walked_as_measured():
    """ui/around.py: p90 = 3 m + 9 % of the walked length (13 picture-confirmed revisits)."""
    for walked in (0.0, 50.0, 300.0, 600.0):
        p90 = ro.sigma_m(walked) * math.sqrt(2.0 * math.log(10.0))
        assert 0.6 * (3.0 + 0.09 * walked) <= p90 <= 1.9 * (3.0 + 0.09 * walked)


# ------------------------------------------------------------------------------- live = offline
def _live(tr) -> list[tuple[float, ...]]:
    """A simulated trial through the MatchModel as the live app gets it; the visits grouped by the find they went to."""
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    inp = tr.inp
    ev: list[tuple[float, int, object]] = []
    for i, tt in enumerate(inp.t):
        ev.append((float(tt), 0, ("pose", float(inp.x[i]), float(inp.y[i]))))
    for t0, t1, kind in inp.stops:
        ev.append((t0, 1, ("start", kind)))
        ev.append((t1, 1, ("end", kind)))
    for tt, n in tr.counter:
        ev.append((tt, 2, ("count", n)))
    for g in inp.gaps:
        ev.append((g.t0, 1, ("status", PlayerStatus.CARRIED)))
        ev.append((g.t0 + 0.5, 1, ("status", PlayerStatus.HOOKED)))
        ev.append((g.t1, 1, ("status", PlayerStatus.INJURED)))
    ev.sort(key=lambda e: (e[0], e[1]))
    found: dict[float, int] = {}
    for tt, _o, what in ev:
        ns = int(round(tt * 1e9)) + S
        assert isinstance(what, tuple)
        if what[0] == "pose":
            bus.publish(
                PoseEstimate(ts_ns=ns, status=PoseStatus.NO_FIX, x=what[1], y=what[2], relative=True, display="none")
            )
        elif what[0] == "start" and what[1] == "generator":
            bus.publish(InteractionObserved(ts_ns=ns, kind=InteractionKind.GENERATOR, active=True))
            found[tt] = model._active_discovery  # type: ignore[assignment]
        elif what[0] == "start":
            bus.publish(CheckpointObserved(ts_ns=ns, kind="exit_gate", visit=0, confidence=0.9, source="label"))
            found[tt] = model._visited["exit_gate"][0]
        elif what[0] == "end" and what[1] == "generator":
            bus.publish(InteractionObserved(ts_ns=ns, kind=InteractionKind.GENERATOR, active=False))
        elif what[0] == "count":
            bus.publish(GenCounterObserved(ts_ns=ns, remaining=what[1]))
        elif what[0] == "status":
            bus.publish(PlayerStatusObserved(ts_ns=ns, status=what[1]))
    by: dict[int, list[float]] = {}
    for tt, i in found.items():
        by.setdefault(i, []).append(tt)
    return sorted(tuple(sorted(v)) for v in by.values())


@pytest.mark.parametrize("seed,drift", [(1, 0.05), (2, 0.05), (3, 0.10), (4, 0.10), (5, 0.02), (6, 0.05)])
def test_the_live_pane_ends_the_trial_with_the_offline_grouping(seed, drift):
    tr = simulate(seed, drift, duration_s=420.0, gate_visits=2)
    offline = ro.group(tr.inp)
    applied: list[tuple[float, ...]] = []
    for g in offline:  # a proposal (counting across a carry) is not applied live: its visits stay apart
        applied += [g.visits] if g.sure >= ro.APPLY_SURE else [(v,) for v in g.visits]
    assert _live(tr) == sorted(applied)


# ------------------------------------------------------------------------------- re-tethering
def _model():
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    return model, bus


def test_back_at_a_generator_the_trail_runs_back_into_it_and_it_is_drawn_once():
    model, bus = _model()
    t, x, y, _length = route([(0.0, 0.0), (0.0, -40.0), (40.0, -40.0), (40.0, 0.0), (6.0, 0.0), (6.0, 1.0)])
    revisit = at(t, x, y, 6.0, 0.0, after=10.0)
    for i, tt in enumerate(t):
        ns = int(tt * S) + S
        bus.publish(
            PoseEstimate(
                ts_ns=ns, status=PoseStatus.NO_FIX, x=float(x[i]), y=float(y[i]), relative=True, display="none"
            )
        )
        if i == 0:
            bus.publish(InteractionObserved(ts_ns=ns, kind=InteractionKind.GENERATOR, active=True))
            bus.publish(InteractionObserved(ts_ns=ns + S // 2, kind=InteractionKind.GENERATOR, active=False))
        if abs(tt - revisit) < 1e-9:
            before = model.snapshot().seg_trail
            bus.publish(InteractionObserved(ts_ns=ns + S // 10, kind=InteractionKind.GENERATOR, active=True))
            break
    snap = model.snapshot()
    (gen,) = snap.discovered  # one generator, not two
    assert gen.visits == 2 and (gen.rx, gen.ry) == (0.0, 0.0)  # the recorded place stays as recorded
    after = snap.seg_trail
    # the first stretch of trail moved towards where the player stands now (6 m off after 154 m walked) ...
    share = ro.drift_share(154.0)
    assert after[0][0] == pytest.approx(before[0][0] + 6.0 * share, abs=0.3)
    # ... the newest point not at all, and nothing in between jumps
    assert after[-1][:2] == pytest.approx(before[-1][:2], abs=0.05)
    steps = [math.dist(a[:2], b[:2]) for a, b in pairwise(after)]
    assert max(steps) < 1.5


def test_re_tethering_never_reaches_the_localizer():
    """The correction is drawn, never fed back: the match model publishes no event and keeps no pose of its own."""
    import inspect

    from deadbymapper.world import match_model

    src = inspect.getsource(match_model.MatchModel._retether)
    assert "publish(" not in src.replace("self._publish(", "") and "bus" not in src


def test_a_re_tethered_find_keeps_its_recorded_place_shifts_once_and_a_carry_ends_the_shifting():
    """(1) the recorded place stays exactly; (2) a second revisit with no drift since the first adds no shift (the
    offset is measured from the last visit's recorded place, where the touch also drew the find); (3) after a carry the
    older segment's find is never moved again."""
    model, bus = _model()
    lap = [*loop((6.0, 0.0), 160.0, (6.0, 0.0))]
    t, x, y, _length = route([(0.0, 0.0), *loop((0.0, 0.0), 150.0, (6.0, 0.0)), *lap, *lap, (6.0, 1.0)])
    v2 = at(t, x, y, 6.0, 0.0, after=10.0)
    v3 = at(t, x, y, 6.0, 0.0, after=v2 + 10.0)
    v4 = at(t, x, y, 6.0, 0.0, after=v3 + 10.0)
    seen: list = []
    for i, tt in enumerate(t):
        ns = int(tt * S) + S
        bus.publish(
            PoseEstimate(
                ts_ns=ns, status=PoseStatus.NO_FIX, x=float(x[i]), y=float(y[i]), relative=True, display="none"
            )
        )
        if i == 0 or tt in (v2, v3, v4):
            if tt == v4:  # carried off and hooked in between, then back at the same spot
                for k, st in enumerate((PlayerStatus.CARRIED, PlayerStatus.HOOKED, PlayerStatus.INJURED)):
                    bus.publish(PlayerStatusObserved(ts_ns=ns - (3 - k) * S // 4, status=st))
            bus.publish(InteractionObserved(ts_ns=ns + S // 10, kind=InteractionKind.GENERATOR, active=True))
            bus.publish(InteractionObserved(ts_ns=ns + S // 2, kind=InteractionKind.GENERATOR, active=False))
            seen.append(model.snapshot().discovered)
    first = seen[1][0]
    assert len(seen[1]) == 1 and first.visits == 2
    assert (first.rx, first.ry) == (0.0, 0.0)  # (1) exactly as recorded
    assert first.lx is not None and first.lx > 0.5  # it was re-tethered towards the player
    again = seen[2][0]
    assert again.visits == 3 and (again.rx, again.ry) == (0.0, 0.0)
    assert (again.lx, again.ly) == pytest.approx((first.lx, first.ly), abs=0.05)  # (2) no drift since: no new shift
    old = seen[3][0]
    assert len(seen[3]) == 2 and old.visits == 3  # (3) across the carry: another find live ...
    assert (old.lx, old.ly, old.rx, old.ry) == (again.lx, again.ly, 0.0, 0.0)  # ... and the old one does not move


def test_the_players_marks_are_visits_and_empty_fields_mean_not_known():
    t, x, y, length = route([(0.0, 0.0), *loop((0.0, 0.0), 90.0, (2.0, 0.0)), (2.0, 30.0)])
    tb = at(t, x, y, 2.0, 0.0, after=5.0)
    inp = RouteInput(t, x, y, length, (), ((0.0, 1.0, "exit_gate"),), marks=((tb, "exit_gate"), (tb, "hatch")))
    (gate,) = ro.group(inp)
    assert gate.kind == "exit_gate" and gate.visits == (0.0, tb)  # the F10 press at it is one more visit, no new gate
    # a mark never takes the counter's drop for itself: the stop it follows is not "done" because of it
    stops = ((0.0, 1.0, "generator"),)
    marked = RouteInput(t, x, y, length, (), stops, counter=((0.0, 5), (tb + 0.5, 4)), marks=((tb, "generator"),))
    assert [g.visits for g in ro.group(marked)] == [(0.0, tb)]


def test_going_back_and_forth_between_two_generators_corrects_the_drift_once():
    """A, B, A again (the route drifted 6 m on the way), B again (no drift since): the first return already moved B and
    the trail. Correcting B's whole 6 m again drew the trail past B (review of M16, finding 6)."""
    model, bus = _model()
    there, back = loop((30.0, 0.0), 120.0, (6.0, 0.0)), loop((6.0, 0.0), 120.0, (36.0, 0.0))
    t, x, y, _length = route([(0.0, 0.0), (30.0, 0.0), *there, *back, (36.0, 1.0)])
    b1 = at(t, x, y, 30.0, 0.0)
    a2 = at(t, x, y, 6.0, 0.0, after=b1 + 5.0)
    b2 = at(t, x, y, 36.0, 0.0, after=a2 + 5.0)
    for i, tt in enumerate(t):
        ns = int(tt * S) + S
        bus.publish(
            PoseEstimate(
                ts_ns=ns, status=PoseStatus.NO_FIX, x=float(x[i]), y=float(y[i]), relative=True, display="none"
            )
        )
        if i == 0 or tt in (b1, a2, b2):
            bus.publish(InteractionObserved(ts_ns=ns + S // 10, kind=InteractionKind.GENERATOR, active=True))
            bus.publish(InteractionObserved(ts_ns=ns + S // 2, kind=InteractionKind.GENERATOR, active=False))
    snap = model.snapshot()
    a, b = snap.discovered
    assert (a.visits, b.visits) == (2, 2) and (a.rx, b.rx) == (0.0, 30.0)
    at_b1 = min(snap.seg_trail, key=lambda p: abs(p[2] - b.first_walked_m))
    assert b.lx == pytest.approx(36.0, abs=0.1)
    assert at_b1[0] <= b.lx + 0.1  # 39.7 before: the trail ran 3.7 m past the generator
    assert at_b1[0] == pytest.approx(b.lx, abs=1.5)
