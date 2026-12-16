"""Review 16: a spectated "trial" (SPECTATE on the scoreboard: POST_MATCH -> IN_MATCH after the player's own death)
is not the player's own. Nothing is found, walked or segmented there, and the own trial's outcome, finds and route
stay for the review; a loading screen makes the next trial the player's own again. Without own-end evidence a
re-entered trial stays the player's own (a misread scoreboard must not blind a running trial)."""

from __future__ import annotations

from deadbymapper.core.events import (
    InteractionKind,
    InteractionObserved,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    Role,
)
from deadbymapper.ui import around as ar
from deadbymapper.world import match_model as mm
from test_find_segments import S, _at, _cp, _feed, _model, _start, _status, _walk


def _own_trial_then_death():
    m, bus = _model()
    _feed(bus, [MatchStateChanged(ts_ns=0, state=MatchState.LOADING), _start(1), _at(1.1, 0.0), _cp(2.0)])
    _feed(bus, _walk(3.0, 0.0, 30.0))
    _feed(bus, [_status(40, PlayerStatus.DOWNED), _status(41, PlayerStatus.CARRIED), _status(50, PlayerStatus.HOOKED)])
    _feed(bus, [_status(120, PlayerStatus.DEAD)])
    return m, bus


def _spectate(bus, t=130.0):
    bus.publish(MatchStateChanged(ts_ns=int(t * S), state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=int((t + 10) * S), state=MatchState.IN_MATCH, role=Role.SURVIVOR))


def test_a_spectated_trial_is_not_the_players_own_and_keeps_the_own_review():
    m, bus = _own_trial_then_death()
    own = m.snapshot()
    assert own.own_trial and own.outcome == "dead" and len(own.discovered) == 1
    _spectate(bus)
    _feed(bus, [_at(140.5, 30.0), *_walk(141.0, 30.0, 60.0)])
    bus.publish(InteractionObserved(ts_ns=145 * S, kind=InteractionKind.GENERATOR, active=True))  # their REPAIR
    _feed(bus, [_cp(146.0), _status(150, PlayerStatus.HOOKED), _status(160, PlayerStatus.ESCAPED)])
    s = m.snapshot()
    assert s.match_state == MatchState.IN_MATCH and s.own_trial is False
    assert s.outcome == "dead"  # the own end, not the spectated player's escape
    assert s.discovered == own.discovered and s.segment == own.segment and s.seg_trail == own.seg_trail
    assert s.walked_m == own.walked_m
    now, _before, _faded = ar.current_finds(s.discovered, s.segment, s.walked_m)
    assert not any(d.first_ns >= 140 * S for d in now)


def test_a_loading_screen_makes_the_next_trial_the_players_own_again():
    m, bus = _own_trial_then_death()
    _spectate(bus)
    bus.publish(MatchStateChanged(ts_ns=200 * S, state=MatchState.LOADING))
    _feed(bus, [_start(210), _at(210.5, 0.0), _cp(211.0)])
    s = m.snapshot()
    assert s.own_trial and s.outcome == "" and len(s.discovered) == 1 and s.discovered[0].first_ns >= 210 * S


def test_a_misread_scoreboard_inside_a_running_trial_does_not_blind_it():
    m, bus = _model()
    _feed(bus, [MatchStateChanged(ts_ns=0, state=MatchState.LOADING), _start(1), _at(1.1, 0.0)])
    _spectate(bus, 20.0)  # no own death / escape / result evidence: still the player's own trial
    _feed(bus, [_at(31.0, 0.0), *_walk(31.5, 0.0, 10.0), _cp(40.0)])
    s = m.snapshot()
    assert s.own_trial and len(s.discovered) == 1 and s.walked_m > 9.0


def test_a_trial_started_by_hand_after_the_own_end_is_the_players_word():
    m, bus = _own_trial_then_death()
    bus.publish(MatchStateChanged(ts_ns=130 * S, state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=140 * S, state=MatchState.IN_MATCH, manual=True))
    assert m.snapshot().own_trial and m.snapshot().outcome == ""


def test_a_lobby_after_the_own_end_is_enough_when_the_loading_screen_was_missed():
    """The player died, left through the lobby, and the app did not see the next loading screen: that trial is
    theirs. Taking it for a spectated one would leave them without a dot for a whole match."""
    for between in ([MatchState.LOBBY], [MatchState.LOBBY, MatchState.MENU], [MatchState.LOADING, MatchState.MENU]):
        m, bus = _own_trial_then_death()
        for k, st in enumerate([MatchState.POST_MATCH, *between]):
            bus.publish(MatchStateChanged(ts_ns=(130 + 5 * k) * S, state=st))
        _feed(bus, [_start(210), _at(210.5, 0.0), _cp(211.0)])
        s = m.snapshot()
        assert s.own_trial and s.outcome == "" and len(s.discovered) == 1, between


def test_a_lobby_after_spectating_ends_it_too():
    m, bus = _own_trial_then_death()
    _spectate(bus)
    bus.publish(MatchStateChanged(ts_ns=200 * S, state=MatchState.LOBBY))
    _feed(bus, [_start(210), _at(210.5, 0.0), _cp(211.0)])
    assert m.snapshot().own_trial and len(m.snapshot().discovered) == 1


def test_an_unread_death_then_spectate_keeps_the_whole_trial():
    """Recorded 2026-12-14_225434: the third hook, no "dead" read, the scoreboard, 4 s of another camera, the
    scoreboard. The re-entry used to reset everything (review 17, case B)."""
    m, bus = _model()
    _feed(bus, [MatchStateChanged(ts_ns=0, state=MatchState.LOADING), _start(1), _at(1.1, 0.0), _cp(2.0)])
    _feed(bus, _walk(3.0, 0.0, 30.0))
    own = m.snapshot()
    bus.publish(MatchStateChanged(ts_ns=130 * S, state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=134 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    s = m.snapshot()
    assert s.own_trial and s.discovered == own.discovered and s.walked_m == own.walked_m
    # the localizer's route starts at zero again there: another segment, never a jump drawn in the trail
    assert s.segment == own.segment + 1 and s.segment_cause == "screen" and s.seg_trail == ()
    assert dict(s.past_trails)[own.segment] == own.seg_trail
    _feed(bus, [_at(134.5, 0.0), _cp(135.0)])
    assert len(m.snapshot().discovered) == 2 and m.snapshot().discovered[1].segment == s.segment


def test_the_rule_for_a_trial_that_is_entered():
    post, menu = MatchState.POST_MATCH, MatchState.MENU
    assert mm.reentry(post, False, 10.0, "dead", False) == "spectate"
    assert mm.reentry(post, False, 10.0, "", False) == "same"
    assert mm.reentry(post, True, 10.0, "dead", False) == "new"  # a lobby or loading screen since
    assert mm.reentry(post, False, 10.0, "dead", True) == "new"  # by hand
    assert mm.reentry(menu, False, 10.0, "dead", False) == "new"  # SPECTATE starts from the scoreboard only
    assert mm.reentry(post, False, mm.SCOREBOARD_MAX_S + 1, "dead", False) == "new"  # lobby AND loading missed


def test_relink_refuses_what_is_not_a_number():
    m, bus = _own_trial_then_death()
    nan = float("nan")
    for args in ((nan, (0.0, 0.0), 1.0), (0.0, (nan, 0.0), 1.0), (0.0, (0.0, float("inf")), 1.0)):
        assert m.relink(0, 1, *args) == "refused"
