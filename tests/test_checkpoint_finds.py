"""Checkpoints (perception/checkpoints.py) become finds without a key: ``CheckpointObserved`` -> match model."""

from __future__ import annotations

from deadbymapper.app import REDERIVED_IN_MEDIA_REPLAY
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    CheckpointObserved,
    GenCounterObserved,
    InteractionKind,
    InteractionObserved,
    MatchState,
    MatchStateChanged,
    PoseEstimate,
    PoseStatus,
    UserMark,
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
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    return model, bus


def _at(bus, t: float, x: float, y: float = 0.0) -> None:
    bus.publish(PoseEstimate(ts_ns=int(t * S), status=PoseStatus.NO_FIX, x=x, y=y, relative=True, display="none"))


def _cp(t: float, kind: str = "generator", source: str = "label", visit: int = 0) -> CheckpointObserved:
    return CheckpointObserved(ts_ns=int(t * S), kind=kind, visit=visit, confidence=0.9, source=source)


def _work(t: float, active: bool) -> InteractionObserved:
    return InteractionObserved(ts_ns=int(t * S), kind=InteractionKind.GENERATOR, active=active)


def test_the_event_round_trips_and_is_read_again_in_a_media_replay():
    e = _cp(12.5, "exit_gate", "offer", 3)
    assert from_record(to_record(e)) == e
    assert CheckpointObserved in REDERIVED_IN_MEDIA_REPLAY


def test_a_generator_is_a_find_without_any_key():
    model, bus = _model()
    _at(bus, 20, 5.0)
    bus.publish(_cp(20.2))
    (gen,) = model.snapshot().discovered
    assert (gen.kind, gen.state, gen.rx, gen.visits, gen.marked) == ("generator", "touched", 5.0, 1, False)
    assert model.snapshot().mark_seq == 0  # no pill: the player pressed nothing


def test_only_the_prompt_is_standing_there_and_working_on_it_upgrades_that():
    model, bus = _model()
    _at(bus, 20, 5.0)
    bus.publish(_cp(20.2, source="offer"))
    assert model.snapshot().discovered[0].state == "stood"
    bus.publish(_work(26.0, True))
    (gen,) = model.snapshot().discovered
    assert gen.state == "touched"
    bus.publish(_cp(60.0, source="offer", visit=1))  # passing it again later takes nothing back
    assert model.snapshot().discovered[0].state == "touched"


def test_one_visit_seen_by_two_sensors_counts_once():
    model, bus = _model()
    _at(bus, 20, 5.0)
    bus.publish(_cp(20.2))
    bus.publish(_work(20.9, True))
    assert model.snapshot().discovered[0].visits == 1
    bus.publish(UserMark(ts_ns=22 * S, kind="generator"))
    (gen,) = model.snapshot().discovered
    assert (gen.visits, gen.marked) == (2, True)  # the press counts, as ever
    assert model.snapshot().mark_find == 0  # the press is still answered


def test_round_the_generator_after_a_short_walk_is_the_same_one():
    model, bus = _model()
    _at(bus, 520, 0.0)
    bus.publish(_cp(520.0))
    bus.publish(_work(521.0, True))
    bus.publish(_work(536.0, False))
    _at(bus, 545, 7.7)  # MEASURED on 2026-12-14_204348: 7.7 m after a 9 s walk
    bus.publish(_cp(545.0, visit=1))
    (gen,) = model.snapshot().discovered
    assert gen.visits == 2


def test_far_or_late_or_done_generators_are_other_ones():
    """M16 (changed on purpose): "late" is metres WALKED, not seconds - 13 m off after a 40 s walk of 40 m."""
    for gap_s, dist, done, detour in ((9.0, 11.0, False, 0.0), (40.0, 13.0, False, 14.0), (9.0, 7.7, True, 0.0)):
        model, bus = _model()
        bus.publish(GenCounterObserved(ts_ns=100 * S, remaining=5))
        _at(bus, 520, 0.0)
        bus.publish(_work(521.0, True))
        if done:
            bus.publish(GenCounterObserved(ts_ns=536 * S, remaining=4))
        bus.publish(_work(536.2, False))
        for k in range(int(detour / 7.0)):  # out and back in steps a walk is counted in
            _at(bus, 537 + k, 0.0, 7.0 * (k + 1))
        _at(bus, 536.2 + gap_s, dist)
        bus.publish(_cp(536.2 + gap_s, visit=1))
        assert len(model.snapshot().discovered) == 2, (gap_s, dist, done)


def test_back_at_it_after_standing_long_is_still_the_same_one():
    """M16: 7.7 m off after 40 s but 8 m walked - the route did not drift in the wait (before M16: two generators)."""
    model, bus = _model()
    _at(bus, 520, 0.0)
    bus.publish(_work(521.0, True))
    bus.publish(_work(536.2, False))
    _at(bus, 576.2, 7.7)
    bus.publish(_cp(576.2, visit=1))
    (gen,) = model.snapshot().discovered
    assert gen.visits == 2


def test_a_teammates_generator_does_not_complete_one_the_player_only_stood_at():
    model, bus = _model()
    bus.publish(GenCounterObserved(ts_ns=10 * S, remaining=5))
    _at(bus, 20, 5.0)
    bus.publish(_cp(20.2))  # one label read in a chase: no interaction follows, so no end either
    bus.publish(GenCounterObserved(ts_ns=90 * S, remaining=4))
    assert model.snapshot().discovered[0].state == "touched"


def test_hooks_nothing_outside_a_trial_and_nothing_without_a_place():
    model, bus = _model()
    bus.publish(_cp(5.0))  # no pose yet
    _at(bus, 20, 5.0)
    bus.publish(_cp(21.0, "hook"))
    assert model.snapshot().discovered == ()
    bus.publish(MatchStateChanged(ts_ns=30 * S, state=MatchState.POST_MATCH))
    bus.publish(_cp(31.0))
    assert model.snapshot().discovered == ()


def test_an_exit_gate_is_a_find_too():
    model, bus = _model()
    _at(bus, 20, 5.0)
    bus.publish(_cp(20.2, "exit_gate", "offer"))
    assert [(d.kind, d.state) for d in model.snapshot().discovered] == [("exit_gate", "stood")]


def test_the_counter_lagging_the_repair_still_completes_the_players_generator():
    for lag_s, state in ((1.7, "completed"), (9.0, "touched")):
        model, bus = _model()
        bus.publish(GenCounterObserved(ts_ns=10 * S, remaining=5))
        _at(bus, 20, 5.0)
        bus.publish(_work(20.0, True))
        bus.publish(_work(80.0, False))
        bus.publish(GenCounterObserved(ts_ns=int((80 + lag_s) * S), remaining=4))
        assert model.snapshot().discovered[0].state == state


def test_a_stop_without_an_action_interval_takes_the_checkpoint():
    from deadbymapper.learning.learners.trial_tracks import _label_stop

    cp = {
        "kind": "checkpoint",
        "t_ns": 99 * S + S // 2,
        "what": "generator",
        "visit": 0,
        "conf": 0.9,
        "source": "label",
    }
    hook = {"kind": "checkpoint", "t_ns": 101 * S, "what": "hook", "visit": 1, "conf": 0.9}
    act = {"kind": "interaction", "t0_ns": 100 * S, "t1_ns": 104 * S, "what": "heal", "conf": 0.8}
    assert _label_stop(100 * S, 105 * S, [hook, cp]) == ("generator", 0.7, "checkpoint")
    assert _label_stop(100 * S, 105 * S, [cp, act])[0] == "heal"  # what happened there wins
    assert _label_stop(110 * S, 115 * S, [cp]) is None


def test_a_teammates_generator_just_after_letting_go_is_put_right_when_repair_shows_again():
    """Review 15: let go at 80 s, a teammate finishes another one at 82 s."""
    for source in ("label", "offer"):
        model, bus = _model()
        bus.publish(GenCounterObserved(ts_ns=10 * S, remaining=5))
        _at(bus, 20, 5.0)
        bus.publish(_work(20.0, True))
        bus.publish(_work(80.0, False))
        bus.publish(GenCounterObserved(ts_ns=82 * S, remaining=4))
        bus.publish(_cp(83.0, source="offer", visit=1))  # its prompt may still be fading out: decides nothing
        assert model.snapshot().discovered[0].state == "completed"
        bus.publish(UserMark(ts_ns=90 * S, kind="generator"))  # a late F9 says where it is, not that it is open
        assert model.snapshot().discovered[0].state == "completed"
        bus.publish(_cp(120.0, source=source, visit=2))
        (gen,) = model.snapshot().discovered
        assert gen.state == "touched"


def test_repairing_on_through_the_drop_means_a_teammate_finished_theirs():
    for end_s, state in ((61.0, "completed"), (75.0, "touched")):
        model, bus = _model()
        bus.publish(GenCounterObserved(ts_ns=10 * S, remaining=5))
        _at(bus, 20, 5.0)
        bus.publish(_work(20.0, True))
        bus.publish(GenCounterObserved(ts_ns=60 * S, remaining=4))
        bus.publish(_work(end_s, False))
        assert model.snapshot().discovered[0].state == state


def test_a_session_of_a_newer_recorder_is_read_to_its_end(tmp_path):
    """An unknown record used to end the session there: half a trial, and nothing complained."""
    import json

    from deadbymapper.learning.session import SessionData

    rows = [to_record(_cp(1.0)), {"type": "FromTheFuture", "ts_ns": 2 * S}, to_record(_cp(3.0))]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + '\n{"type": "Che', encoding="utf-8")
    assert [e.ts_ns for e in SessionData(tmp_path).events] == [1 * S, 3 * S]


def test_a_key_held_when_the_game_loses_the_focus_is_not_held_for_ever():
    from deadbymapper.core.events import InputFocusChanged, KeyEvent
    from deadbymapper.perception.service import PerceptionService

    bus = EventBus(synchronous=True)
    svc = PerceptionService(bus, ManualClock(), None, MapRegistry.load())
    vk = next(iter(svc.move_vks))
    bus.publish(KeyEvent(ts_ns=1, vk=vk, down=True))
    assert svc._move_held == {vk}
    bus.publish(InputFocusChanged(ts_ns=2, camera_control=False))
    assert svc._move_held == set()
