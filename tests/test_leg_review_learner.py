"""The leg review runs in the digest, only for sessions with moved generators, again whenever they move - and a
digest that is stopped or ended inside it never leaves the ledger claiming more than the disk holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.learning import digest as dg
from deadbymapper.learning.learner import DigestInterrupted, LearnerContext
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners import leg_review as lrl
from deadbymapper.learning.placement import place_trial
from deadbymapper.learning.service import LearnService
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization.route_bend import Pin
from deadbymapper.localization.track import TrackSamples, integrate
from deadbymapper.world.map_registry import MapRegistry
from test_learning_core import make_session
from test_positioning2 import DPC, _track_item, run_gen_scenario

SID = "2026-11-09_100000"


class Killed(BaseException):
    """The worker process is ended: nothing after this line runs."""


class StubTracks:
    """Stands in for trial_tracks: hands out a prepared track and counts how often it is asked."""

    name = "trial_tracks"
    title = "Routes"
    version = 1
    requires: tuple[str, ...] = ()
    needs_media = False

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items
        self.calls = 0

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        self.calls += 1
        return self.items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        return {"n": len(evidence)}

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        return []


@pytest.fixture(scope="module")
def track() -> dict[str, Any]:
    arena = MapRegistry.load().get("test_realm.test_arena")
    res = run_gen_scenario(arena, n_visits=4, seed=7100, deg_per_count_true=DPC * 1.06)
    item = _track_item(res, 0, arena.id)
    assert len([s for s in item["stops"] if s["what"] == "generator"]) >= 3
    return item


def _pins(track: dict[str, Any], dx: float = 0.0) -> list[Pin]:
    """Every generator stop where the counted route has it (placed at (40, 50), unturned), shifted dx m more
    per stop."""
    r = integrate(TrackSamples.from_json(track["samples"]), DPC)
    out = []
    for i, s in enumerate(st for st in track["stops"] if st["what"] == "generator"):
        k = int(np.searchsorted(r.t_s, float(s["t0_s"])))
        out.append(Pin(float(s["t0_s"]), "generator", 40.0 + float(r.x[k]) + dx * i, 50.0 + float(r.y[k])))
    return out


def _setup(tmp_path: Path, track: dict[str, Any]) -> tuple[KnowledgeStore, Path, StubTracks, list[Any]]:
    store = KnowledgeStore(tmp_path / "kb")
    sess = make_session(tmp_path / "rec", SID, media=False)
    tracks = StubTracks([track])
    return store, sess, tracks, [tracks, lrl.LegReviewLearner()]


def test_it_is_registered_and_needs_no_media():
    ln = next(x for x in all_learners() if x.name == "leg_review")
    assert ln.needs_media is False and ln.requires == ("trial_tracks",)
    assert not (lrl.USE_TURN_RATE or lrl.USE_SPEED_SCALE or lrl.USE_CARRY_TURN)  # nothing steers the live app


def test_without_moved_generators_it_costs_no_digest(tmp_path, track):
    store, sess, tracks, learners = _setup(tmp_path, track)
    dg.digest_session(sess, store, [tracks])  # digested before this learner existed
    assert not dg.needs_digest(sess, store, learners)  # a new learner of this kind makes no old session pending
    place_trial(store, SID, 0, 40.0, 50.0, 0.0)  # placed, nothing moved
    assert not dg.needs_digest(sess, store, learners)
    report = dg.digest_session(sess, store, learners)
    assert "leg_review" not in report.extracted
    assert "leg_review" not in store.ledger()["sessions"][SID]["learners"]


def test_moving_generators_makes_only_this_learner_due_for_only_this_session(tmp_path, track):
    store, sess, tracks, learners = _setup(tmp_path, track)
    other = make_session(tmp_path / "rec", "2026-11-09_110000", media=False)
    dg.digest_session(sess, store, learners)
    dg.digest_session(other, store, learners)
    calls = tracks.calls
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track))
    assert dg.needs_digest(sess, store, learners) and not dg.needs_digest(other, store, learners)
    assert lrl.leg_reviews(store, SID, 0) == [] and lrl.leg_reviews_pending(store, SID, 0)
    report = dg.digest_session(sess, store, learners)
    assert report.extracted.get("leg_review", 0) >= 3 and tracks.calls == calls  # trial_tracks NOT redone
    rec = store.ledger()["sessions"][SID]["learners"]
    assert rec["leg_review"]["stamp"] == lrl.session_stamp(store, SID) and "stamp" not in rec["trial_tracks"]
    legs = lrl.leg_reviews(store, SID, 0)
    assert len(legs) >= 2 and not lrl.leg_reviews_pending(store, SID, 0)
    assert set(lrl.PAGE_KEYS) <= set(legs[0]) and legs[0]["t0"] < legs[0]["t1"] <= legs[1]["t0"]
    assert all(isinstance(lg["text"], str) and lg["text"].startswith("Between") for lg in legs)
    assert not dg.needs_digest(sess, store, learners)
    # the player moves one more time: the old review is never shown for the new pins
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track, dx=6.0))
    assert lrl.leg_reviews(store, SID, 0) == [] and dg.needs_digest(sess, store, learners)
    dg.digest_session(sess, store, learners)
    assert lrl.leg_reviews(store, SID, 0) and tracks.calls == calls
    # ... and takes them all back: the evidence goes too
    place_trial(store, SID, 0, 40.0, 50.0, 0.0)
    assert dg.needs_digest(sess, store, learners)
    dg.digest_session(sess, store, learners)
    assert store.evidence_doc("leg_review", SID)["items"] == [] and not dg.needs_digest(sess, store, learners)
    sec = store.section("leg_review")
    assert sec["legs"] == 0 and sec["turn_rate"] == {}


@pytest.mark.parametrize("how", ["ended", "stopped"])
def test_a_digest_ended_or_stopped_inside_the_review_claims_nothing(tmp_path, track, monkeypatch, how):
    store, sess, tracks, learners = _setup(tmp_path, track)
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track))
    dg.digest_session(sess, store, learners)
    old = store.ledger()["sessions"][SID]["learners"]["leg_review"]
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track, dx=5.0))  # the review is redone ...
    real = lrl.review_session

    def dies(*a: Any, **k: Any) -> list[dict[str, Any]]:
        raise Killed if how == "ended" else DigestInterrupted

    monkeypatch.setattr(lrl, "review_session", dies)
    if how == "ended":
        with pytest.raises(Killed):
            dg.digest_session(sess, store, learners)
    else:
        report = dg.digest_session(sess, store, learners, should_stop=lambda: False)
        assert report.skipped["leg_review"] == "interrupted"
    # ... and inside it: the ledger is not left saying "current" on the old pins, the old review is not shown
    rec = store.ledger()["sessions"][SID]["learners"]
    assert "leg_review" not in rec or rec["leg_review"].get("stamp") == old["stamp"]
    assert dg.needs_digest(sess, store, learners)
    assert lrl.leg_reviews(store, SID, 0) == []
    assert rec["trial_tracks"] == {"version": 1, "items": 1}  # nothing else came off the record
    monkeypatch.setattr(lrl, "review_session", real)
    report = dg.digest_session(sess, store, learners)
    assert report.ok and report.extracted.get("leg_review")
    for ln in learners:
        assert store.evidence_doc(ln.name, SID) is not None
    assert not dg.needs_digest(sess, store, learners)
    assert store.ledger()["sessions"][SID]["learners"]["leg_review"]["stamp"] == lrl.session_stamp(store, SID)
    assert lrl.leg_reviews(store, SID, 0) and "aggregate_pending" not in store.ledger()


def test_pins_moved_during_the_digest_are_redone_not_given_up(tmp_path, track, monkeypatch):
    store, sess, tracks, learners = _setup(tmp_path, track)
    root = tmp_path / "rec"
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track))
    real = lrl.review_session
    moved = [False]

    def player_moves_a_generator_meanwhile(*a: Any, **k: Any) -> list[dict[str, Any]]:
        out = real(*a, **k)
        if not moved[0]:
            moved[0] = True
            place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track, dx=4.0))
        return out

    monkeypatch.setattr(lrl, "review_session", player_moves_a_generator_meanwhile)
    svc = LearnService(EventBus(synchronous=True), ManualClock(), store=store, learners=learners, root=root)
    assert svc.step() is True
    assert SID not in svc._failed  # not "on hold until the next start"
    assert dg.needs_digest(sess, store, learners) and lrl.leg_reviews(store, SID, 0) == []
    assert svc.step() is True
    assert not dg.needs_digest(sess, store, learners) and lrl.leg_reviews(store, SID, 0)


def test_put_back_generators_leave_the_section_even_when_the_worker_is_ended(tmp_path, track, monkeypatch):
    """Every moved generator put back, the worker ended before the (empty) evidence was written: the session is not
    pending any more, so the section has to be owed or it keeps the removed reviews for good (review 12)."""
    store, sess, _tracks, learners = _setup(tmp_path, track)
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_pins(track, dx=6.0))
    dg.digest_session(sess, store, learners)
    assert store.section("leg_review")["legs"] > 0
    place_trial(store, SID, 0, 40.0, 50.0, 0.0)
    real = store.write_evidence

    def ended(name: str, *a: Any, **k: Any) -> Any:
        if name == "leg_review":
            raise Killed
        return real(name, *a, **k)

    monkeypatch.setattr(store, "write_evidence", ended)
    with pytest.raises(Killed):
        dg.digest_session(sess, store, learners)
    monkeypatch.setattr(store, "write_evidence", real)
    assert dg.needs_digest(sess, store, learners) or dg.aggregates_owed(store) == ["leg_review"]
    if dg.needs_digest(sess, store, learners):
        dg.digest_session(sess, store, learners)
    else:
        dg.finish_aggregates(store, learners)
    assert store.section("leg_review")["legs"] == 0
    assert not dg.needs_digest(sess, store, learners) and not dg.aggregates_owed(store)
