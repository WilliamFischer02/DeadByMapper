from __future__ import annotations

import pytest

from deadbymapper.capture.regions import Region, load_regions
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    GameProcessChanged,
    InputFocusChanged,
    InteractionKind,
    LogEvent,
    MapAmbiguous,
    MapCandidate,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    Role,
    ScreenObserved,
    UserMapOverride,
    UserTrialControl,
)
from deadbymapper.perception.map_identifier import MapIdentifier, candidates_from_text
from deadbymapper.perception.prompt_reader import PromptInterpreter, load_prompts
from deadbymapper.perception.state_machine import MatchStateMachine

CT = "macmillan_estate.coal_tower"


@pytest.fixture
def ident(registry):
    bus = EventBus(synchronous=True)
    mi = MapIdentifier(registry, ManualClock())
    mi.attach(bus)
    out: list = []
    bus.subscribe(MapIdentified, out.append)
    bus.subscribe(MapAmbiguous, out.append)
    return bus, mi, out


# --------------------------------------------------------------------------- map identification
def test_ocr_needs_two_agreeing_reads(ident, registry):
    bus, mi, out = ident
    for c in candidates_from_text(registry, "COAL T0WER", MapSource.OCR_INTRO, 1)[:1]:
        bus.publish(c)
    assert not [e for e in out if isinstance(e, MapIdentified)] or out[0].confidence >= 0.97
    for c in candidates_from_text(registry, "Coal Tower", MapSource.OCR_INTRO, 2)[:1]:
        bus.publish(c)
    ids = [e for e in out if isinstance(e, MapIdentified)]
    assert ids and ids[-1].map_id == CT


def test_reads_from_before_the_loading_screen_do_not_count_as_this_trials_title(ident):
    bus, mi, out = ident
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.LOBBY, role=Role.UNKNOWN))
    bus.publish(MapCandidate(ts_ns=2, map_id=CT, confidence=0.90, source=MapSource.OCR_INTRO))  # one stray read
    bus.publish(MatchStateChanged(ts_ns=3, state=MatchState.LOADING, role=Role.UNKNOWN))
    bus.publish(MapCandidate(ts_ns=4, map_id=CT, confidence=0.90, source=MapSource.OCR_INTRO))
    assert not [e for e in out if isinstance(e, MapIdentified)]  # the trial's own first read: one is not two
    bus.publish(MapCandidate(ts_ns=5, map_id=CT, confidence=0.90, source=MapSource.OCR_INTRO))
    assert [e.map_id for e in out if isinstance(e, MapIdentified)] == [CT]


def test_a_candidate_from_text_carries_the_maps_name_not_the_text(registry):
    (c, *_rest) = candidates_from_text(registry, "c0al t0wer!!", MapSource.OCR_MENU, 1)
    assert c.map_id == CT and c.raw_text == "Coal Tower"


def test_manual_override_wins_and_sticks(ident):
    bus, mi, out = ident
    bus.publish(UserMapOverride(ts_ns=1, map_id="ormond.ormond_lake_mine"))
    bus.publish(MapCandidate(ts_ns=2, map_id=CT, confidence=0.99, source=MapSource.OCR_MENU))
    bus.publish(MapCandidate(ts_ns=3, map_id=CT, confidence=0.99, source=MapSource.OCR_MENU))
    assert mi.current == "ormond.ormond_lake_mine"


def test_ambiguous_ocr_asks_the_player(ident):
    bus, mi, out = ident
    bus.publish(MapCandidate(ts_ns=1, map_id=CT, confidence=0.90, source=MapSource.OCR_INTRO))
    bus.publish(
        MapCandidate(ts_ns=2, map_id="macmillan_estate.suffocation_pit", confidence=0.88, source=MapSource.OCR_INTRO)
    )
    assert any(isinstance(e, MapAmbiguous) for e in out)


def test_lobby_resets_identification(ident):
    bus, mi, _ = ident
    bus.publish(MapCandidate(ts_ns=1, map_id=CT, confidence=1.0, source=MapSource.DEMO))
    assert mi.current == CT
    bus.publish(MatchStateChanged(ts_ns=2, state=MatchState.LOBBY))
    assert mi.current is None


# --------------------------------------------------------------------------- state machine
def test_state_machine_hysteresis_and_overlay():
    bus = EventBus(synchronous=True)
    sm = MatchStateMachine(ManualClock(), agree=3)
    sm.attach(bus)
    states: list[MatchStateChanged] = []
    focus: list[InputFocusChanged] = []
    bus.subscribe(MatchStateChanged, states.append)
    bus.subscribe(InputFocusChanged, focus.append)
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    assert states[-1].state == MatchState.MENU
    bus.publish(ScreenObserved(ts_ns=1, screen="in_match_survivor"))
    bus.publish(ScreenObserved(ts_ns=2, screen="loading"))  # noise breaks the streak
    for t in range(3, 6):
        bus.publish(ScreenObserved(ts_ns=t, screen="in_match_survivor"))
    assert states[-1].state == MatchState.IN_MATCH and states[-1].role == Role.SURVIVOR
    bus.publish(ScreenObserved(ts_ns=7, screen="in_match_survivor", menu_overlay=True))
    assert focus and focus[-1].camera_control is False
    bus.publish(GameProcessChanged(ts_ns=8, running=False))
    assert states[-1].state == MatchState.OFFLINE


def _sm():
    bus = EventBus(synchronous=True)
    sm = MatchStateMachine(ManualClock(), agree=3)
    sm.attach(bus)
    states: list[MatchStateChanged] = []
    bus.subscribe(MatchStateChanged, states.append)
    return bus, sm, states


def _in_trial(bus) -> None:
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    for t in range(1, 4):
        bus.publish(ScreenObserved(ts_ns=t, screen="in_match_survivor"))


def test_the_games_own_esc_menu_does_not_end_a_trial():
    """Seen live: six seconds in the settings menu right after the intro ended the trial, split the
    recording and reset the pane. A trial never ends in a menu - the way out leads through the tally."""
    bus, sm, states = _sm()
    focus: list[InputFocusChanged] = []
    bus.subscribe(InputFocusChanged, focus.append)
    s = 1_000_000_000
    _in_trial(bus)
    assert states[-1].state == MatchState.IN_MATCH
    seen = len(states)
    bus.publish(ScreenObserved(ts_ns=5 * s, screen="menu", confidence=0.85))  # one stray read: nothing at all
    bus.publish(ScreenObserved(ts_ns=5 * s + 1, screen="in_match_survivor"))
    assert focus == [] and len(states) == seen
    for i in range(60):  # six seconds of the settings screen, ten reads a second
        bus.publish(ScreenObserved(ts_ns=10 * s + i * s // 10, screen="menu", confidence=0.85))
    assert sm.state == MatchState.IN_MATCH and len(states) == seen  # the trial goes on underneath
    assert [f.camera_control for f in focus] == [False]  # the mouse moves a cursor, not the camera
    for i in range(3):
        bus.publish(ScreenObserved(ts_ns=16 * s + i * s // 10, screen="in_match_survivor"))
    assert [f.camera_control for f in focus] == [False, True] and len(states) == seen
    # the real way out: the tally screen, and after it a menu is a menu at once
    for i in range(3):
        bus.publish(ScreenObserved(ts_ns=300 * s + i, screen="tally"))
    assert states[-1].state == MatchState.POST_MATCH
    for i in range(3):
        bus.publish(ScreenObserved(ts_ns=310 * s + i, screen="menu"))
    assert states[-1].state == MatchState.MENU


def test_a_menu_that_stays_ends_the_trial_when_the_tally_screen_was_missed():
    from deadbymapper.perception.state_machine import MENU_ENDS_TRIAL_NS

    bus, sm, states = _sm()
    focus: list[InputFocusChanged] = []
    bus.subscribe(InputFocusChanged, focus.append)
    s = 1_000_000_000
    _in_trial(bus)
    for i in range(MENU_ENDS_TRIAL_NS // s):
        bus.publish(ScreenObserved(ts_ns=10 * s + i * s, screen="menu"))
    assert sm.state == MatchState.IN_MATCH  # not yet: it could still be the Esc menu
    for i in range(3):
        bus.publish(ScreenObserved(ts_ns=10 * s + MENU_ENDS_TRIAL_NS + i * s, screen="menu"))
    assert states[-1].state == MatchState.MENU
    assert [f.camera_control for f in focus] == [False, True]  # released again when the trial ended
    # a lobby is never drawn over a trial: it ends one at once
    bus2, sm2, states2 = _sm()
    _in_trial(bus2)
    for i in range(3):
        bus2.publish(ScreenObserved(ts_ns=10 * s + i, screen="lobby"))
    assert states2[-1].state == MatchState.LOBBY


def test_manual_trial_start_and_stop_drive_the_state_machine():
    bus, sm, states = _sm()
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    bus.publish(UserTrialControl(ts_ns=1, action="start"))
    assert states[-1].state == MatchState.IN_MATCH
    assert states[-1].role == Role.SURVIVOR
    assert states[-1].manual is True
    assert sm.manual is True
    bus.publish(UserTrialControl(ts_ns=2, action="stop"))
    assert states[-1].state == MatchState.MENU and states[-1].manual is False
    assert sm.manual is False


def test_manual_trial_ignores_screen_observations_but_keeps_overlay_focus():
    bus, sm, states = _sm()
    focus: list[InputFocusChanged] = []
    bus.subscribe(InputFocusChanged, focus.append)
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    bus.publish(UserTrialControl(ts_ns=1, action="start"))
    for t in range(2, 6):
        bus.publish(ScreenObserved(ts_ns=t, screen="menu"))  # classifier noise must not end a manual trial
    assert states[-1].state == MatchState.IN_MATCH and states[-1].manual is True
    bus.publish(ScreenObserved(ts_ns=7, screen="in_match_survivor", menu_overlay=True))
    assert focus and focus[-1].camera_control is False
    # A verified log "match_end" is authoritative and ends the manual trial.
    bus.publish(LogEvent(ts_ns=8, kind="match_end", verified=True))
    assert states[-1].state == MatchState.POST_MATCH and states[-1].manual is False
    assert sm.manual is False


def test_manual_trial_stop_without_game_goes_offline_and_process_exit_clears_manual():
    bus, sm, states = _sm()
    bus.publish(UserTrialControl(ts_ns=1, action="start"))
    assert states[-1].state == MatchState.IN_MATCH  # usable before the process watcher saw the game
    bus.publish(UserTrialControl(ts_ns=2, action="stop"))
    assert states[-1].state == MatchState.OFFLINE
    bus.publish(UserTrialControl(ts_ns=3, action="start"))
    bus.publish(GameProcessChanged(ts_ns=4, running=False))
    assert states[-1].state == MatchState.OFFLINE and sm.manual is False


def test_state_machine_adopts_state_published_by_others():
    """Demo/replay publish MatchStateChanged directly; the machine must track it so a manual stop works."""
    bus, sm, states = _sm()
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    n = len(states)
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert len(states) == n + 1  # adopted, not re-published
    assert sm.state == MatchState.IN_MATCH and sm.role == Role.SURVIVOR
    bus.publish(UserTrialControl(ts_ns=2, action="stop"))
    assert states[-1].state == MatchState.MENU
    bus.publish(UserTrialControl(ts_ns=3, action="start"))
    assert states[-1].state == MatchState.IN_MATCH and states[-1].manual is True
    assert states[-1].ts_ns == 3


def test_state_machine_ignores_its_own_events_on_a_queued_bus():
    """Regression: with the async bus the machine can publish A then B before A is dispatched; A must
    not be adopted as 'foreign' and revert the state (the Stop button then silently no-ops)."""
    bus = EventBus(synchronous=False)
    sm = MatchStateMachine(ManualClock(), agree=3)
    sm.attach(bus)
    states: list[MatchStateChanged] = []
    bus.subscribe(MatchStateChanged, states.append)
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    bus.publish(UserTrialControl(ts_ns=1, action="start"))
    bus.drain()  # dispatches GameProcessChanged -> (MENU published) then UserTrialControl -> (IN_MATCH)...
    bus.drain()  # ...then both MatchStateChanged events come back to the machine
    assert sm.state == MatchState.IN_MATCH and sm.manual is True
    bus.publish(UserTrialControl(ts_ns=2, action="stop"))
    bus.drain()
    bus.drain()
    assert states[-1].state == MatchState.MENU and sm.state == MatchState.MENU


def test_unknown_trial_action_is_ignored():
    bus, sm, states = _sm()
    bus.publish(UserTrialControl(ts_ns=1, action="pause"))
    assert states == [] and sm.state == MatchState.OFFLINE


# --------------------------------------------------------------------------- prompts
def test_prompt_interpreter_debounces():
    pi = PromptInterpreter(load_prompts("en"), start_frames=2, stop_frames=2)
    assert pi.feed(["[M1] REPAIR"], 1, progress_visible=False) == []  # offered, not happening
    assert pi.feed(["REPAIR"], 2, progress_visible=True) == []
    started = pi.feed(["REPAIR"], 3, progress_visible=True)
    assert started and started[0].kind == InteractionKind.GENERATOR and started[0].active
    assert pi.feed([], 4, progress_visible=False) == []
    stopped = pi.feed([], 5, progress_visible=False)
    assert stopped and not stopped[0].active
    assert pi.classify("OPEN") is None  # unverified / ambiguous words never become landmarks


# --------------------------------------------------------------------------- regions
def test_region_hud_scaling_shrinks_toward_anchor():
    r = Region("x", 0.01, 0.80, 0.10, 0.10, "bottom_left")
    s = r.scaled(0.5)
    assert s.x == pytest.approx(0.005) and s.y == pytest.approx(0.90) and s.w == pytest.approx(0.05)
    assert r.to_pixels(1920, 1080) == (19, 864, 192, 108)
    assert "gen_counter" in load_regions()
