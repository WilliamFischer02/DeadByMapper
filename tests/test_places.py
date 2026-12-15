"""What the player did at a place (PlaceObserved): a pallet dropped, a vault, out of the basement."""

from __future__ import annotations

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    MatchState,
    MatchStateChanged,
    PlaceObserved,
    PoseEstimate,
    PoseStatus,
    Role,
    from_record,
    to_record,
)
from deadbymapper.world.match_model import MatchModel

S = 1_000_000_000


class Walk:
    """A model in a trial, fed with a player who walks east at 4 m/s from t = 0 (x = 4 t)."""

    def __init__(self, registry):
        self.clock = ManualClock()
        self.bus = EventBus(synchronous=True)
        self.model = MatchModel(registry, self.clock)
        self.model.attach(self.bus)
        self.state(MatchState.LOADING)
        self.state(MatchState.IN_MATCH)
        self.t = 0.0

    def state(self, s):
        self.bus.publish(MatchStateChanged(ts_ns=self.clock.now_ns(), state=s, role=Role.SURVIVOR))

    def to(self, t_end, x=lambda t: 4.0 * t, **pose):
        while self.t < t_end - 1e-9:
            self.t = round(self.t + 0.05, 3)
            self.clock.set_ns(int(self.t * S))
            kw = {"status": PoseStatus.NO_FIX, "x": x(self.t), "y": 0.0, "relative": True} | pose
            self.bus.publish(PoseEstimate(ts_ns=int(self.t * S), **kw))

    def place(self, kind, act_s, **kw):
        self.bus.publish(PlaceObserved(ts_ns=int(self.t * S), kind=kind, act_ns=int(act_s * S), **kw))

    @property
    def found(self):
        return self.model.snapshot().discovered


@pytest.fixture
def walk(registry):
    w = Walk(registry)
    yield w
    assert w.bus.error_count == 0  # "nothing was marked" must not mean "the handler raised"


def test_the_event_round_trips():
    e = PlaceObserved(ts_ns=5, kind="pallet_dropped", act_ns=3, detail="stun", confidence=0.95, source="prompt+feed")
    assert from_record(to_record(e)) == e


def test_a_pallet_is_marked_where_the_player_stood_not_where_they_are_now(walk):
    walk.to(10.0)
    walk.place("pallet_dropped", 7.0)
    (d,) = walk.found
    assert (d.kind, d.state, d.visits) == ("pallet", "dropped", 1)
    assert d.rx == pytest.approx(28.0, abs=0.5)  # 4 m/s * 7 s; the player is at 40 m by now


def test_every_drop_is_a_new_pallet_but_one_drop_reported_twice_is_one(walk):
    walk.to(10.0)
    walk.place("pallet_dropped", 5.0)
    walk.place("pallet_dropped", 5.4)
    assert len(walk.found) == 1
    walk.to(20.0, x=lambda t: 22.0)  # 2 m beside the first one, later: a pallet falls only once, so this is another
    walk.place("pallet_dropped", 19.0)
    assert [d.kind for d in walk.found] == ["pallet", "pallet"]


def test_a_vault_at_the_own_dropped_pallet_is_a_visit_to_it_and_elsewhere_a_spot_of_unknown_kind(walk):
    walk.to(6.0)
    walk.place("pallet_dropped", 5.0)  # x = 20
    walk.to(12.0, x=lambda t: 21.0)
    walk.place("vaulted", 11.0)
    (d,) = walk.found
    assert d.kind == "pallet" and d.visits == 2
    walk.to(20.0, x=lambda t: 60.0)
    walk.place("vaulted", 19.0)
    walk.place("vaulted", 19.5)
    assert [(d.kind, d.visits) for d in walk.found] == [("pallet", 2), ("vault", 2)]


def test_a_vault_before_the_drop_is_not_a_visit_to_the_pallet(walk):
    walk.to(8.0, x=lambda t: 20.0)
    walk.place("pallet_dropped", 7.0)
    walk.place("vaulted", 3.0)  # reported late: the pallet was still standing then
    assert [d.kind for d in walk.found] == ["pallet", "vault"]


def test_the_basement_is_one_area_behind_the_player(walk):
    walk.to(10.0)
    walk.place("basement_exit", 9.0)
    (d,) = walk.found
    assert d.kind == "basement" and d.rx == pytest.approx(28.0, abs=0.5)  # two seconds before the line
    walk.to(30.0)
    walk.place("basement_exit", 29.0)
    assert len(walk.found) == 1


def test_an_act_without_a_known_place_marks_nothing(walk):
    walk.place("pallet_dropped", 0.0)  # no breadcrumb yet
    walk.to(60.0)
    walk.place("pallet_dropped", 10.0)  # far older than the breadcrumb that is remembered
    walk.place("something_new", 59.0)
    assert walk.found == ()


def test_nothing_is_marked_outside_a_trial_and_a_new_trial_starts_empty(walk):
    walk.to(10.0)
    walk.place("pallet_dropped", 9.0)
    walk.state(MatchState.POST_MATCH)
    walk.place("pallet_dropped", 5.0)
    assert len(walk.found) == 1
    walk.state(MatchState.LOADING)
    walk.state(MatchState.IN_MATCH)
    assert walk.found == ()
    walk.place("pallet_dropped", 9.0)  # the last trial's breadcrumb is gone
    assert walk.found == ()


def test_a_refused_placement_pins_no_pallet(walk):
    """ "area" means the placement is a guess the pane refuses to show: a marker must not put it back."""
    absolute = {"relative": False, "status": PoseStatus.SEARCHING, "psi_deg": 0.0, "heading_deg": 0.0}
    walk.to(10.0, **absolute, rel_xy=(5.0, 5.0), display="area")
    walk.place("pallet_dropped", 9.0)
    (d,) = walk.found
    assert d.pin == 0 and d.mx is None
