"""A map belongs to ONE trial.

Seen live on 2026-11-10: the title of the next trial was not read (Trickster's Delusion, a dark intro)
and the pane kept the previous trial's map (The Game) for the whole trial. ``MapIdentifier`` now says
when the map on show stops applying (``MapCleared``) and everything that holds a map lets go of it.
"""

from __future__ import annotations

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    MapCandidate,
    MapCleared,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    PoseStatus,
    Role,
    UserMapOverride,
)
from deadbymapper.localization.localizer import Localizer
from deadbymapper.perception.map_identifier import NEW_TRIAL_GAP_NS, MapIdentifier
from deadbymapper.world.match_model import MatchModel

CT = "macmillan_estate.coal_tower"
OLM = "ormond.ormond_lake_mine"
S = 1_000_000_000


class Rig:
    def __init__(self, registry) -> None:
        self.clock = ManualClock()
        self.bus = EventBus(synchronous=True)
        self.ident = MapIdentifier(registry, self.clock)
        self.ident.attach(self.bus)
        self.model = MatchModel(registry, self.clock)
        self.model.attach(self.bus)
        self.loc = Localizer(self.clock, registry, n_particles=200)
        self.loc.attach(self.bus)
        self.cleared: list[MapCleared] = []
        self.bus.subscribe(MapCleared, self.cleared.append)
        self.t = 0

    def state(self, st: MatchState, after_s: float = 1.0) -> None:
        self.t += int(after_s * S)
        self.clock.set_ns(self.t)
        role = Role.SURVIVOR if st == MatchState.IN_MATCH else Role.UNKNOWN
        self.bus.publish(MatchStateChanged(ts_ns=self.t, state=st, role=role))

    def title(self, map_id: str) -> None:
        self.t += S
        self.clock.set_ns(self.t)
        self.bus.publish(MapCandidate(ts_ns=self.t, map_id=map_id, confidence=1.0, source=MapSource.OCR_INTRO))

    def trial(self, map_id: str | None) -> None:
        """Lobby, loading, the intro title (or none: it was not read), the trial."""
        self.state(MatchState.LOBBY, 30)
        self.state(MatchState.LOADING, 30)
        if map_id is not None:
            self.title(map_id)
        self.state(MatchState.IN_MATCH, 5)

    def shown(self) -> str | None:
        m = self.model.snapshot().map
        return m.id if m is not None else None


@pytest.fixture
def rig(registry) -> Rig:
    return Rig(registry)


def test_a_trial_whose_title_was_not_read_does_not_inherit_the_last_map(rig):
    rig.trial(CT)
    assert rig.shown() == CT and rig.loc.map is not None and rig.loc.map.id == CT
    assert rig.cleared == []
    rig.state(MatchState.POST_MATCH, 600)
    assert rig.shown() == CT  # the tally screen still shows the trial that just ended
    rig.trial(None)
    assert rig.shown() is None
    assert rig.loc.map is None and rig.loc.status == PoseStatus.NO_MAP
    assert len(rig.cleared) == 1  # said once, at the loading screen
    snap = rig.model.snapshot()
    assert snap.gens == () and snap.gates == () and snap.trail == ()


def test_the_next_title_replaces_the_map_and_the_same_map_twice_is_identified_twice(rig):
    seen: list[str] = []
    rig.bus.subscribe(MapIdentified, lambda e: seen.append(e.map_id))
    rig.trial(CT)
    rig.state(MatchState.POST_MATCH, 600)
    rig.trial(OLM)
    assert rig.shown() == OLM and rig.loc.map is not None and rig.loc.map.id == OLM
    rig.state(MatchState.POST_MATCH, 600)
    rig.trial(OLM)
    assert rig.shown() == OLM
    assert seen == [CT, OLM, OLM]


def test_a_missed_loading_screen_still_drops_the_old_map_when_the_trial_begins(rig):
    rig.trial(CT)
    rig.state(MatchState.POST_MATCH, 600)
    rig.state(MatchState.LOBBY, 20)
    assert rig.shown() == CT and rig.cleared == []  # nothing is known to have begun yet
    rig.state(MatchState.IN_MATCH, 60)  # no loading screen was seen, no title was read
    assert rig.shown() is None and len(rig.cleared) == 1


def test_a_misread_screen_in_the_middle_of_a_trial_keeps_its_map(rig):
    rig.trial(CT)
    for wrong in (MatchState.LOBBY, MatchState.MENU, MatchState.LOADING, MatchState.POST_MATCH):
        rig.state(wrong, 120)
        rig.state(MatchState.IN_MATCH, (NEW_TRIAL_GAP_NS - S) / S)
        assert rig.shown() == CT, wrong
    assert rig.cleared == []
    assert rig.loc.map is not None and rig.loc.map.id == CT


def test_two_misread_screens_in_a_row_keep_the_map(rig):
    """Review 6: tally then loading, each read for a moment in the middle of a trial, dropped the map
    for the rest of it (the title is not shown again)."""
    rig.trial(CT)
    rig.state(MatchState.POST_MATCH, 200)
    rig.state(MatchState.LOADING, 1)
    rig.state(MatchState.IN_MATCH, 2)
    assert rig.shown() == CT and rig.cleared == []
    rig.state(MatchState.LOBBY, 100)
    rig.state(MatchState.MENU, 1)
    rig.state(MatchState.LOADING, 1)
    rig.state(MatchState.POST_MATCH, 1)
    rig.state(MatchState.IN_MATCH, 1)
    assert rig.shown() == CT and rig.cleared == []
    assert rig.loc.map is not None and rig.loc.map.id == CT


def test_a_map_that_came_after_the_last_trial_is_this_trials(rig):
    """Picked by hand in the lobby, or a title read before the loading state was believed: the loading
    screen must not wipe it."""
    rig.trial(CT)
    rig.state(MatchState.POST_MATCH, 600)
    rig.state(MatchState.LOBBY, 30)
    rig.bus.publish(UserMapOverride(ts_ns=rig.t + 1, map_id=OLM))
    rig.state(MatchState.LOADING, 30)
    rig.state(MatchState.IN_MATCH, 30)
    assert rig.shown() == OLM and rig.cleared == []
    rig.state(MatchState.POST_MATCH, 600)
    rig.state(MatchState.LOBBY, 30)
    rig.title(CT)  # read early
    rig.state(MatchState.LOADING, 5)
    rig.state(MatchState.IN_MATCH, 5)
    assert rig.shown() == CT and rig.cleared == []


def test_clearing_the_map_takes_the_previous_trials_finds_with_it(rig):
    from deadbymapper.core.events import InteractionKind, InteractionObserved

    rig.trial(CT)
    rig.bus.publish(InteractionObserved(ts_ns=rig.t + 1, kind=InteractionKind.GENERATOR, active=True))
    rig.bus.publish(InteractionObserved(ts_ns=rig.t + 2, kind=InteractionKind.GENERATOR, active=False))
    rig.state(MatchState.POST_MATCH, 600)
    rig.state(MatchState.LOBBY, 30)
    rig.state(MatchState.LOADING, 30)
    assert rig.shown() is None and rig.model.snapshot().discovered == ()


def test_a_map_picked_by_hand_while_the_trial_loads_or_runs_stays(rig):
    rig.trial(CT)
    rig.state(MatchState.POST_MATCH, 600)
    rig.state(MatchState.LOBBY, 30)
    rig.state(MatchState.LOADING, 30)
    assert rig.shown() is None
    rig.bus.publish(UserMapOverride(ts_ns=rig.t + 1, map_id=OLM))  # the title was missed: the player says which
    rig.state(MatchState.IN_MATCH, 20)
    assert rig.shown() == OLM and rig.loc.map is not None and rig.loc.map.id == OLM
    assert len(rig.cleared) == 1


def test_a_map_published_by_someone_else_is_tracked_too(rig):
    """Demo driver and replayed sessions publish MapIdentified themselves."""
    rig.state(MatchState.LOBBY)
    rig.state(MatchState.LOADING)
    rig.bus.publish(MapIdentified(ts_ns=rig.t, map_id=CT, confidence=1.0, source=MapSource.DEMO))
    rig.state(MatchState.IN_MATCH)
    assert rig.shown() == CT and rig.cleared == []
    rig.state(MatchState.POST_MATCH, 300)
    rig.state(MatchState.LOBBY, 30)
    rig.state(MatchState.LOADING, 30)
    assert rig.shown() is None and len(rig.cleared) == 1


def test_nothing_is_cleared_when_nothing_is_shown(rig):
    rig.state(MatchState.MENU)
    rig.state(MatchState.LOBBY)
    rig.state(MatchState.LOADING)
    rig.state(MatchState.IN_MATCH)
    rig.state(MatchState.POST_MATCH, 300)
    rig.state(MatchState.LOBBY, 30)
    rig.state(MatchState.IN_MATCH, 60)
    assert rig.cleared == [] and rig.shown() is None


def test_spectating_after_a_while_on_the_scoreboard_keeps_the_own_trials_map_and_finds(rig):
    """Review 17, case A: 25 s on the scoreboard, then SPECTATE - "a trial began" cleared the map, and the finds of
    the player's own trial with it."""
    from deadbymapper.core.events import InteractionKind, InteractionObserved, PlayerStatus, PlayerStatusObserved

    rig.trial(CT)
    rig.bus.publish(InteractionObserved(ts_ns=rig.t + 1, kind=InteractionKind.GENERATOR, active=True))
    rig.bus.publish(InteractionObserved(ts_ns=rig.t + 2, kind=InteractionKind.GENERATOR, active=False))
    finds = rig.model.snapshot().discovered
    rig.bus.publish(PlayerStatusObserved(ts_ns=rig.t + 3, status=PlayerStatus.DEAD))
    rig.state(MatchState.POST_MATCH, 300)
    rig.state(MatchState.IN_MATCH, 25)
    assert rig.shown() == CT and rig.cleared == [] and rig.model.snapshot().discovered == finds
    rig.state(MatchState.POST_MATCH, 60)
    rig.trial(None)  # the next own trial: nothing of the old one is left
    assert rig.shown() is None and len(rig.cleared) == 1 and rig.model.snapshot().own_trial


def test_minutes_after_the_scoreboard_a_trial_is_a_new_one_even_without_lobby_and_loading(rig):
    rig.trial(CT)
    rig.state(MatchState.POST_MATCH, 300)
    rig.state(MatchState.IN_MATCH, 180)
    assert rig.shown() is None and len(rig.cleared) == 1
