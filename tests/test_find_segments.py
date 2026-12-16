"""Segments of the trial's own route (the pane's "around you" view, docs/UI_DESIGN.md).

Everything in the route frame is dead-reckoned. A carry, a hook or an unhook breaks the chain - the killer moved
the player - so the model starts a new SEGMENT: finds never merge across one, and the view draws only the current
one. ``walked_m`` is the length walked since the trial began (the error of a find grows with it, not with time)."""

from __future__ import annotations

import json

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    CheckpointObserved,
    InteractionKind,
    InteractionObserved,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
    from_record,
    to_record,
)
from deadbymapper.world.map_registry import MapRegistry
from deadbymapper.world.match_model import MatchModel

S = 1_000_000_000


def _model():
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    return model, bus


def _start(t: float = 0.0) -> MatchStateChanged:
    return MatchStateChanged(ts_ns=int(t * S), state=MatchState.IN_MATCH)


def _at(t: float, x: float, y: float = 0.0) -> PoseEstimate:
    return PoseEstimate(ts_ns=int(t * S), status=PoseStatus.NO_FIX, x=x, y=y, relative=True, display="none")


def _cp(t: float, kind: str = "generator") -> CheckpointObserved:
    return CheckpointObserved(ts_ns=int(t * S), kind=kind, confidence=0.9, source="label")


def _status(t: float, st: PlayerStatus) -> PlayerStatusObserved:
    return PlayerStatusObserved(ts_ns=int(t * S), status=st)


def _walk(t0: float, x0: float, x1: float, step: float = 0.5, dt: float = 0.1) -> list[PoseEstimate]:
    out, x, t = [], x0, t0
    sign = 1.0 if x1 >= x0 else -1.0
    while (x1 - x) * sign > 1e-9:
        x = x + sign * min(step, abs(x1 - x))
        t += dt
        out.append(_at(t, x))
    return out


def _feed(bus: EventBus, events) -> None:
    for e in events:
        bus.publish(e)


def _trial() -> list:
    """Generator at 0, walk 20 m, carry, hook, unhook, a find at the SAME route spot."""
    ev: list = [_start(), _at(0.1, 0.0), _cp(1.0)]
    ev += _walk(2.0, 0.0, 20.0)
    ev += [_status(10.0, PlayerStatus.INJURED), _status(12.0, PlayerStatus.DOWNED), _status(14.0, PlayerStatus.CARRIED)]
    ev += [_status(20.0, PlayerStatus.HOOKED), _status(60.0, PlayerStatus.INJURED)]
    ev += _walk(61.0, 20.0, 0.0)
    ev += [_cp(70.0)]
    return ev


def test_walked_length_counts_the_route_not_the_time():
    model, bus = _model()
    _feed(bus, [_start(), _at(0.1, 0.0)])
    _feed(bus, _walk(1.0, 0.0, 12.0))
    _feed(bus, [_at(30.0, 12.0)] * 3)  # standing still for a while adds nothing
    snap = model.snapshot()
    assert abs(snap.walked_m - 12.0) < 1e-6
    assert snap.segment == 0


def test_a_find_remembers_how_far_the_player_had_walked_at_its_first_and_last_visit():
    model, bus = _model()
    _feed(bus, [_start(), _at(0.1, 0.0), _cp(0.5)])
    _feed(bus, _walk(1.0, 0.0, 30.0))
    _feed(bus, _walk(20.0, 30.0, 1.5))  # back at it, 1.5 m off by the dead reckoning
    bus.publish(_cp(40.0))
    (gen,) = model.snapshot().discovered
    assert gen.visits == 2
    assert gen.first_walked_m == 0.0
    assert abs(gen.last_walked_m - 58.5) < 1e-6
    # where the player stood at the LAST visit: the newest word on where it is, relative to them
    assert (gen.lx, gen.ly) == (1.5, 0.0)
    assert gen.rx == 0.0  # the first place is kept (pinning and merging use it, as before)


def test_a_carry_starts_a_new_segment_and_finds_never_merge_across_it():
    model, bus = _model()
    _feed(bus, _trial())
    snap = model.snapshot()
    assert snap.segment >= 1
    assert snap.segment_cause == "unhook"  # the last break
    gens = [d for d in snap.discovered if d.kind == "generator"]
    assert len(gens) == 2, "the same route spot after a carry is NOT the same generator"
    assert gens[0].segment == 0 and gens[1].segment == snap.segment
    assert gens[0].visits == 1 and gens[1].visits == 1


def test_carry_hook_and_unhook_each_break_the_chain_and_name_why():
    model, bus = _model()
    _feed(bus, [_start(), _at(0.1, 0.0), _status(1.0, PlayerStatus.INJURED)])
    seen = []
    for t, st in (
        (2.0, PlayerStatus.DOWNED),
        (3.0, PlayerStatus.CARRIED),
        (9.0, PlayerStatus.HOOKED),
        (40.0, PlayerStatus.HOOKED),  # the same status read again: no new break
        (60.0, PlayerStatus.INJURED),
    ):
        bus.publish(_status(t, st))
        snap = model.snapshot()
        seen.append((snap.segment, snap.segment_cause))
    assert seen == [(0, ""), (1, "carry"), (2, "hook"), (2, "hook"), (3, "unhook")]


def test_a_downed_crawl_is_the_players_own_movement_not_a_break():
    model, bus = _model()
    _feed(bus, [_start(), _at(0.1, 0.0), _status(1.0, PlayerStatus.DOWNED), _status(9.0, PlayerStatus.INJURED)])
    assert model.snapshot().segment == 0


def test_the_segment_trail_is_the_current_segment_only():
    model, bus = _model()
    _feed(bus, [_start(), _at(0.1, 0.0)])
    _feed(bus, _walk(1.0, 0.0, 10.0))
    assert len(model.snapshot().seg_trail) >= 10
    bus.publish(_status(20.0, PlayerStatus.CARRIED))
    assert model.snapshot().seg_trail == ()
    _feed(bus, _walk(30.0, 10.0, 14.0))
    trail = model.snapshot().seg_trail
    assert trail and all(x >= 10.0 for x, _y, _w in trail)
    assert trail[-1][2] == model.snapshot().walked_m  # each point carries the walked length at it


def test_a_new_trial_starts_at_segment_zero_with_nothing_walked():
    model, bus = _model()
    _feed(bus, _trial())
    bus.publish(MatchStateChanged(ts_ns=200 * S, state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=300 * S, state=MatchState.LOADING))
    bus.publish(_start(310.0))
    snap = model.snapshot()
    assert (snap.segment, snap.segment_cause, snap.walked_m, snap.seg_trail) == (0, "", 0.0, ())


def test_a_replay_of_the_recorded_events_gives_the_same_segments():
    live, bus = _model()
    events = [*_trial(), InteractionObserved(ts_ns=80 * S, kind=InteractionKind.GENERATOR, active=True)]
    _feed(bus, events)
    records = [json.loads(json.dumps(to_record(e))) for e in events]  # what a recording holds
    replayed, bus2 = _model()
    _feed(bus2, [from_record(r) for r in records])
    a, b = live.snapshot(), replayed.snapshot()
    assert (a.segment, a.segment_cause, a.walked_m) == (b.segment, b.segment_cause, b.walked_m)
    assert [(d.kind, d.segment, d.first_walked_m, d.last_walked_m, d.visits) for d in a.discovered] == [
        (d.kind, d.segment, d.first_walked_m, d.last_walked_m, d.visits) for d in b.discovered
    ]
