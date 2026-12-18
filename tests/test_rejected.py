"""A recording the player rejected (learning/rejected.py): nothing is learned from it, nothing is deleted, and it can be
taken back. And a trial whose picture may not be shown says so instead of leaving the last frame standing."""

from __future__ import annotations

import time
from typing import Any

import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import rejected
from deadbymapper.learning.learners import trial_pictures as tp
from deadbymapper.learning.placement import place_trial, reject_trial, trial_routes
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.recording.events_file import has_events
from deadbymapper.world.map_registry import MapRegistry
from test_learning_core import CountingLearner, make_session
from test_positioning2 import DPC, _track_item, run_gen_scenario

S = 1_000_000_000


def _trials(store: KnowledgeStore, sid: str, spans: list[tuple[int, int]]) -> None:
    items = [{"kind": "trial", "index": n, "start_ns": a * S, "end_ns": b * S} for n, (a, b) in enumerate(spans)]
    store.write_evidence("trial_timeline", sid, 1, items)


def test_an_item_goes_with_its_trial_and_a_whole_session_only_when_all_its_trials_are_rejected(tmp_path):
    store = KnowledgeStore(tmp_path / "know")
    _trials(store, "a", [(0, 100), (200, 300)])
    _trials(store, "b", [(0, 100)])
    items: list[dict[str, Any]] = [
        {"n": "by number", "trial": 1},
        {"n": "by time", "t_ns": 250 * S},
        {"n": "by start", "t0_ns": 210 * S},
        {"n": "other trial", "trial": 0},
        {"n": "other time", "t_ns": 50 * S},
        {"n": "whole session"},
    ]
    store.write_evidence("x", "a", 1, items)
    store.write_evidence("x", "b", 1, items[:1])
    names = lambda **kw: [(e["_session"], e["n"]) for e in store.evidence("x", **kw)]  # noqa: E731
    before = names()
    rejected.set_rejected(store, "a", 1, True)
    assert names() == [("a", "other trial"), ("a", "other time"), ("a", "whole session"), ("b", "by number")]
    assert [e["index"] for e in store.evidence("trial_timeline") if e["_session"] == "a"] == [0]
    assert names(rejected=True) == before and not rejected.whole(store, "a")
    rejected.set_rejected(store, "a", 0, True)
    assert names() == [("b", "by number")] and rejected.whole(store, "a")
    for n in (0, 1):
        rejected.set_rejected(store, "a", n, False)
    assert names() == before and rejected.keys(store) == frozenset()


def test_sections_are_rebuilt_without_it_once_and_again_when_it_is_taken_back(tmp_path):
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    dirs = [make_session(root, n) for n in ("a", "b")]
    for d in dirs:
        dg.digest_session(d, store, [ln])
        _trials(store, d.name, [(0, 100)])
    full = store.section("bright")["bright"]
    assert dg.aggregates_owed(store) == []
    rejected.set_rejected(store, "a", 0, True)
    assert "bright" in dg.aggregates_owed(store)
    dg.finish_aggregates(store, [ln])
    assert 0 < store.section("bright")["bright"] < full
    assert "bright" not in dg.aggregates_owed(store)  # once, not at every poll
    rejected.set_rejected(store, "a", 0, False)
    assert "bright" in dg.aggregates_owed(store)
    dg.finish_aggregates(store, [ln])
    assert store.section("bright")["bright"] == full and "bright" not in dg.aggregates_owed(store)


def test_a_section_that_takes_minutes_waits_for_the_next_match(tmp_path):
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    dg.digest_session(make_session(root, "a"), store, [ln])
    _trials(store, "a", [(0, 100)])
    section = store.section("bright")
    store.write_section("bright", {**section, "_meta": {**section["_meta"], "aggregate_s": rejected.LAZY_S + 1}})
    rejected.set_rejected(store, "a", 0, True)
    assert "bright" not in dg.aggregates_owed(store)
    store.write_section("bright", section)
    assert "bright" in dg.aggregates_owed(store)


def test_a_failing_aggregate_stays_owed_a_bounded_number_of_times_and_never_counts_as_built(tmp_path):
    """Review of M19: an aggregate that RAISED was noted as built, and its section stayed wrong until a new session
    touched the learner. Now it stays owed and is tried by the next digests, ``MAX_AGGREGATE_TRIES`` times; then it
    waits for new evidence (no loop for ever), and the ledger says why."""
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    dg.digest_session(make_session(root, "a"), store, [ln])
    _trials(store, "a", [(0, 100)])
    full = store.section("bright")["bright"]
    rejected.set_rejected(store, "a", 0, True)
    real = ln.aggregate

    def broken(*_a: Any) -> dict[str, Any]:
        raise ValueError("no")

    ln.aggregate = broken  # type: ignore[method-assign]
    for tries in range(1, dg.MAX_AGGREGATE_TRIES + 1):
        assert "bright" in dg.aggregates_owed(store)
        rep = dg.finish_aggregates(store, [ln])
        assert rep.failed_aggregates == {"bright": "ValueError: no"}
        assert dg.aggregate_failures(store)["bright"]["tries"] == tries
        assert store.section("bright")["bright"] == full  # as old as before - and not on record as rebuilt
    assert "bright" not in dg.aggregates_owed(store)  # given up: it waits for new evidence
    # new evidence of the learner starts again (and the session's other trials still count)
    dg.digest_session(make_session(root, "b"), store, [ln])
    assert dg.aggregate_failures(store)["bright"]["tries"] == 1 and "bright" in dg.aggregates_owed(store)
    ln.aggregate = real  # type: ignore[method-assign]
    assert dg.finish_aggregates(store, [ln]).failed_aggregates == {}
    assert store.section("bright")["bright"] == full  # "a" rejected, "b" counts: the same frames
    assert "bright" not in dg.aggregates_owed(store) and dg.aggregate_failures(store) == {}


def test_the_learning_card_says_which_section_failed_and_owed_only_passes_do_not_retry_it(tmp_path):
    """The service: the health line names the section and its tries; a pass with no new session does not run the
    failing section again every few seconds (only a session's digest retries it)."""
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.learning.service import LearnService

    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    ln.aggregate = lambda *_a: (_ for _ in ()).throw(ValueError("no"))  # type: ignore[method-assign]
    make_session(root, "2026-01-01_000000")
    svc = LearnService(EventBus(synchronous=True), ManualClock(), store=store, learners=[ln], root=root)
    assert svc.step() is True
    assert svc.health == "degraded"
    assert svc._section_trouble(dg.DigestReport(session="", failed_aggregates={"bright": "x"})) == (
        f"bright could not be rebuilt (1 of {dg.MAX_AGGREGATE_TRIES} tries, tried again after the next trial)"
    )
    assert "bright" in dg.aggregates_owed(store) and svc._owed() == []  # owed, but not retried without a session
    assert svc.step() is False and dg.aggregate_failures(store)["bright"]["tries"] == 1
    make_session(root, "2026-01-02_000000")
    # a new session tries it again; its new evidence restarts the count (the section may be fixable now)
    assert svc.step() is True and dg.aggregate_failures(store)["bright"]["tries"] == 1 and svc.health == "degraded"


@pytest.mark.parametrize("how", ["stopped", "ended"])
def test_a_digest_stopped_or_ended_after_a_failing_aggregate_is_finished_by_the_next_one(tmp_path, how):
    """The new branch (a failed aggregate stays owed): stopped after it, or ended in the next aggregate. A clean digest
    afterwards leaves every learner's evidence, a finished session and both sections rebuilt."""
    from test_digest_worker import Killed, _evidence_is_whole

    store, a = KnowledgeStore(tmp_path / "know"), make_session(tmp_path / "rec", "a")
    one, two = CountingLearner(), CountingLearner()
    one.name, two.name = "one", "two"
    learners = [one, two]
    real_one, real_two = one.aggregate, two.aggregate
    one.aggregate = lambda *_a: (_ for _ in ()).throw(ValueError("no"))  # type: ignore[method-assign]
    stop = [False]
    if how == "stopped":
        one.aggregate = lambda *_a: stop.__setitem__(0, True) or (_ for _ in ()).throw(ValueError("no"))  # type: ignore[method-assign]
        rep = dg.digest_session(a, store, learners, should_stop=lambda: stop[0])
        assert rep.failed_aggregates == {"one": "ValueError: no"} and rep.skipped["aggregate"] == "interrupted"
    else:
        two.aggregate = lambda *_a: (_ for _ in ()).throw(Killed())  # type: ignore[method-assign]
        with pytest.raises(Killed):
            dg.digest_session(a, store, learners)
    assert set(dg.aggregates_owed(store)) == {"one", "two"}
    one.aggregate, two.aggregate = real_one, real_two  # type: ignore[method-assign]
    assert dg.digest_session(a, store, learners).ok
    _evidence_is_whole(store, a, learners)
    assert store.section("one")["bright"] == 9 and store.section("two")["bright"] == 9
    assert dg.aggregates_owed(store) == [] and dg.aggregate_failures(store) == {}


def test_the_apps_rebuild_of_the_map_counts_and_never_claims_what_the_section_does_not_hold(tmp_path):
    """Review of M19: rejecting a trial rebuilt its map in the app, but nothing said so, and the worker rebuilt all of
    map_layout after every click (about 11 s). The section now says what it was built without (``_meta.rejected``)."""
    arena = MapRegistry.load().get("test_realm.test_arena")
    store = KnowledgeStore(tmp_path / "kb")
    sids = []
    for n, seed in enumerate((7100, 7101)):
        res = run_gen_scenario(arena, n_visits=3, seed=seed, deg_per_count_true=DPC)
        sid = f"2026-11-09_1{n}0000"
        store.write_evidence("trial_tracks", sid, 2, [_track_item(res, 0, arena.id)])
        store.write_evidence("map_layout", sid, 1, [])  # the learner has evidence of the session: it is concerned
        place_trial(store, sid, 0, 40.0 + n, 50.0, 0.0)
        sids.append(sid)
    assert "map_layout" not in rejected.owed(store)
    reject_trial(store, sids[1], 0)
    section = store.section("map_layout")
    assert section["_meta"]["rejected"] == [f"{sids[1]}#0"] and section["by_map"][arena.id]["trials"] == 1
    owed = rejected.owed(store)
    assert "map_layout" not in owed and "trial_tracks" in owed  # the map is done; the others follow in the background
    reject_trial(store, sids[1], 0, False)
    assert store.section("map_layout")["_meta"]["rejected"] == [] and "map_layout" not in rejected.owed(store)
    # a section built with other rejections than the app knew of before the click: not claimed, rebuilt by the worker
    section = store.section("map_layout")
    store.write_section("map_layout", {**section, "_meta": {**section["_meta"], "rejected": ["elsewhere#3"]}})
    reject_trial(store, sids[0], 0)
    assert store.section("map_layout")["_meta"]["rejected"] == ["elsewhere#3"] and "map_layout" in rejected.owed(store)
    # a worker's section written after the app's carries its own reading: owed again, never wrongly "done"
    reject_trial(store, sids[0], 0, False)
    store.write_section("map_layout", {**store.section("map_layout"), "_meta": {"rejected": []}})
    rejected.set_rejected(store, sids[0], 0, True)  # (as if the app's write had been overtaken)
    assert "map_layout" in rejected.owed(store)


def test_a_map_kept_after_a_failed_rebuild_does_not_count_a_rejected_trial(tmp_path, monkeypatch):
    from deadbymapper.learning.learners import map_layout as ml

    arena = MapRegistry.load().get("test_realm.test_arena")
    store = KnowledgeStore(tmp_path / "kb")
    for n, seed in enumerate((7100, 7101)):
        res = run_gen_scenario(arena, n_visits=3, seed=seed, deg_per_count_true=DPC)
        store.write_evidence("trial_tracks", f"2026-11-09_1{n}0000", 2, [_track_item(res, 0, arena.id)])
        place_trial(store, f"2026-11-09_1{n}0000", 0, 40.0 + n, 50.0, 0.0)
    assert store.section("map_layout")["by_map"][arena.id]["trials"] == 2
    rejected.set_rejected(store, "2026-11-09_110000", 0, True)
    monkeypatch.setattr(ml, "layout_entry", lambda *_a: (_ for _ in ()).throw(RuntimeError("odd trial")))
    learner = ml.MapLayoutLearner() if hasattr(ml, "MapLayoutLearner") else ml.LEARNERS[0]
    from deadbymapper.learning.learner import LearnerContext

    entry = learner.aggregate([], LearnerContext(store))["by_map"][arena.id]
    assert entry["stale"] and entry["trials"] == 1 and "2026-11-09_110000#0" not in entry["alignments"]


def test_the_sessions_learner_numbers_trials_like_the_timeline(tmp_path):
    """The sieve matches a session's trial items by number; the sessions learner counted on its own (0, 1, ...) where
    the timeline's numbers have gaps (a fragment, a killer trial) or a manual label overlaps a detected trial."""
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners.sessions import SessionsLearner
    from deadbymapper.learning.session import SessionData

    store, d = KnowledgeStore(tmp_path / "know"), make_session(tmp_path / "rec", "s", media=False)
    timeline = [
        {"kind": "state", "state": "menu", "t_ns": 0},
        {"kind": "trial", "index": 0, "start_ns": 0, "end_ns": 100 * S, "map_id": "m.a"},
        {"kind": "trial", "start_ns": 50 * S, "end_ns": 120 * S, "map_id": "m.a"},  # a manual label over trial 0
        {"kind": "trial", "index": 3, "start_ns": 300 * S, "end_ns": 400 * S, "map_id": "m.b"},
    ]
    store.write_evidence("trial_timeline", "s", 1, timeline)
    items = SessionsLearner().extract(SessionData(d), LearnerContext(store, {"trial_timeline": timeline}))
    assert [(i["index"], i["map_id"]) for i in items if i["kind"] == "trial"] == [(0, "m.a"), (3, "m.b")]
    store.write_evidence("sessions", "s", 2, items)
    rejected.set_rejected(store, "s", 3, True)
    kept = [(e["index"], e["map_id"]) for e in store.evidence("sessions") if e["kind"] == "trial"]
    assert kept == [(0, "m.a")]


def test_a_rejected_recordings_video_goes_first_but_not_before_the_media_learners_saw_it(tmp_path):
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    numbers = CountingLearner()
    numbers.name, numbers.needs_media = "numbers", False
    dirs = [make_session(root, n) for n in ("a", "b", "c")]
    for d in dirs:
        dg.digest_session(d, store, [ln])
        _trials(store, d.name, [(0, 100)])
    rejected.set_rejected(store, "c", 0, True)  # the newest: the last to go otherwise
    ln.version += 1
    assert not dg.needs_digest(dirs[2], store, [numbers])  # nothing more is learned from it ...
    assert dg.needs_digest(dirs[0], store, [numbers])
    assert dg.needs_digest(dirs[2], store, [ln])  # ... but what needs the video is taken before that goes
    assert next(d.name for d in dg.prune_order(dirs, store)) == "c"
    assert dg.prune_media(store, dg.media_bytes(root) * 0.8 / 1e9, [ln], root) == []
    for d in dirs:
        dg.digest_session(d, store, [ln])
    assert dg.prune_media(store, dg.media_bytes(root) * 0.8 / 1e9, [ln], root) == ["c"]
    assert has_events(root / "c") and store.has_evidence("bright", "c")  # only the video


def test_a_locked_file_never_costs_the_other_rejections_and_one_reading_decides_a_section(tmp_path, monkeypatch):
    from pathlib import Path

    from deadbymapper.learning import store as st

    store, ln = KnowledgeStore(tmp_path / "know"), CountingLearner()
    for n in "ab":
        store.write_evidence("bright", n, 1, [{"bright": 1}])
        _trials(store, n, [(0, 100)])
        rejected.set_rejected(store, n, 0, True)
    monkeypatch.setattr(st, "_RETRY_S", 0.0)
    read = Path.read_text

    def locked(self, *a: Any, **kw: Any) -> str:
        if self.name == rejected.FILE:
            raise PermissionError("in use")
        return read(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", locked)
        with pytest.raises(PermissionError):
            rejected.set_rejected(store, "c", 0, True)
    assert rejected.keys(store) == {"a#0", "b#0"}
    # built while the file was locked: with everything, and noted as that - so it is owed, not wrong for good
    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", locked)
        dg._aggregate(store, [ln])
    assert store.section("bright")["bright"] == 2 and "bright" in dg.aggregates_owed(store)
    # the second reading differs from the first: the section and its note still agree
    real, calls = rejected.keys, [0]

    def flaky(s: KnowledgeStore) -> frozenset[str]:
        calls[0] += 1
        return real(s) if calls[0] == 1 else frozenset()

    with monkeypatch.context() as m:
        m.setattr(rejected, "keys", flaky)
        dg._aggregate(store, [ln])
    assert store.section("bright")["bright"] == 0 and "bright" not in dg.aggregates_owed(store)
    # a note that cannot be written costs nothing, never the digest: the section says itself what it was built without
    rejected.set_rejected(store, "a", 0, False)
    with monkeypatch.context() as m:
        m.setattr(rejected, "write_json", lambda *_a: (_ for _ in ()).throw(PermissionError("in use")))
        dg._aggregate(store, [ln])
    assert store.section("bright")["bright"] == 1 and "bright" not in dg.aggregates_owed(store)
    assert store.section("bright")["_meta"]["rejected"] == ["b#0"]
    # ... and an older section (no reading of its own) still goes by the note
    section = store.section("bright")
    del section["_meta"]["rejected"]
    store.write_section("bright", section)
    assert "bright" in dg.aggregates_owed(store)


def test_pictures_of_a_rejected_trial_are_thinned_first(tmp_path):
    store, root, size = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", 100_000
    root.mkdir()
    for sid in ("s1", "s2"):
        (store.evidence_dir(tp.NAME, sid) / "trial_00.zip").write_bytes(b"x" * size)
        item = {"kind": "pictures", "trial": 0, "map_id": "m.a", "n": 9, "bytes": size, "file": "trial_00.zip"}
        store.write_evidence(tp.NAME, sid, 1, [item])
        _trials(store, sid, [(0, 100)])
    limit = (dg.kept_bytes(store, root) - 0.5 * size) / 1e9
    assert dg.thin_pictures(store, limit, root) == []  # few sets per map: never below the minimum
    rejected.set_rejected(store, "s2", 0, True)
    assert dg.thin_pictures(store, limit, root) == ["s2/trial_00.zip"]


def test_the_map_forgets_a_rejected_route_at_once_and_the_list_still_shows_it(tmp_path):
    arena = MapRegistry.load().get("test_realm.test_arena")
    store = KnowledgeStore(tmp_path / "kb")
    for n, seed in enumerate((7100, 7101)):
        res = run_gen_scenario(arena, n_visits=3, seed=seed, deg_per_count_true=DPC)
        store.write_evidence("trial_tracks", f"2026-11-09_1{n}0000", 2, [_track_item(res, 0, arena.id)])
        place_trial(store, f"2026-11-09_1{n}0000", 0, 40.0 + n, 50.0, 0.0)
    entry = lambda: store.section("map_layout")["by_map"][arena.id]  # noqa: E731
    before = entry()
    assert before["trials"] == 2
    reject_trial(store, "2026-11-09_110000", 0)
    assert entry()["trials"] == 1 and "2026-11-09_110000#0" not in entry()["alignments"]
    routes = trial_routes(store, MapRegistry.load(), limit=1)
    assert [(r.session, r.rejected) for r in routes] == [("2026-11-09_110000", True), ("2026-11-09_100000", False)]
    assert routes[0].placed == (41.0, 50.0, 0.0)  # the player's placement is kept with it
    reject_trial(store, "2026-11-09_110000", 0, False)
    assert entry() == before


def test_a_stretch_without_picture_is_named_not_bridged_with_the_last_frame():
    from deadbymapper.ui.playback import hidden_spans

    frames = [(0, k, k * S) for k in range(80)] + [(0, k, k * S) for k in range(120, 201)]
    at = [(0, 79 * S + 1), (119 * S, 200 * S)]
    got = hidden_spans(frames, at, 0, 204 * S)
    assert [(h["t0"], h["t1"], h["why"]) for h in got] == [(79.2, 120.0, "private")]  # (the last 4 s: always cut)
    got = hidden_spans(frames, [(0, 200 * S)], 0, 400 * S)
    assert [(h["t1"], h["why"]) for h in got] == [(120.0, "missing"), (400.0, "private")]
    assert hidden_spans([], [], 0, 100 * S) == []


# ---------------------------------------------------------------------------------------- GUI
from test_ui_routes_playback import (  # noqa: E402
    SID,
    _wait,
    _window,
    _write_knowledge,
    _write_session,
    live,  # noqa: F401
    qt,  # noqa: F401
)


def test_a_refresh_that_began_before_a_click_never_puts_the_old_list_back(tmp_path, monkeypatch):
    """Seen once in a full run: the page test clicked Reject while a refresh was reading the list; the refresh finished
    last and the page showed the trial as not rejected, with nothing left to correct it."""
    import threading
    from types import SimpleNamespace

    from deadbymapper.learning import placement
    from deadbymapper.ui.views import routes as rv

    job = rv.RoutesJob(KnowledgeStore(tmp_path / "know"), None)
    state, slow, reading = {"rejected": False}, threading.Event(), threading.Event()

    def listing(*_a: Any, **_kw: Any) -> list[Any]:
        seen = state["rejected"]
        if threading.current_thread().name == "refresh":
            reading.set()
            assert slow.wait(10)  # the refresh read the old state and is held up
        return [SimpleNamespace(map_id="", rejected=seen)]

    monkeypatch.setattr(placement, "trial_routes", listing)
    monkeypatch.setattr(rv, "route_view", lambda r, _m: {"state": "waiting", "rejected": r.rejected})
    monkeypatch.setattr(rv.RoutesJob, "_reviews", lambda self, r: {})
    monkeypatch.setattr(rv.RoutesJob, "_map", lambda self, _id: None)
    monkeypatch.setattr(rv, "map_progress", lambda _section: [])
    assert job.begin(is_action=False)
    refresh = threading.Thread(target=job.run, args=(None,), name="refresh")
    refresh.start()
    assert reading.wait(10)
    assert job.begin(is_action=True)
    job.run(lambda: state.update(rejected=True))  # the click: written, then read
    assert job.take()["items"][0]["rejected"] is True
    slow.set()
    refresh.join(10)
    assert job.take() is None and job.saving is False  # the old reading is dropped, nothing is left busy
    assert job.begin(is_action=False)  # and a later refresh is shown again
    job.run(None)
    assert job.take()["items"][0]["rejected"] is True


@pytest.mark.gui
def test_rejecting_on_the_page_and_taking_it_back(qt, live, monkeypatch):  # noqa: F811
    from PySide6.QtCore import Q_ARG, QMetaObject, QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir, recordings_dir
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    _write_knowledge(live.knowledge)
    _write_session(recordings_dir())
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        assert engine.rootObjects(), warnings
        assert _wait(qt, bridge, lambda: bridge.routes.get("state") == "ready")
        dash = _window(qt, "DeadByMapper")
        dash.setProperty("page", "routes")
        assert _wait(qt, bridge, lambda: bridge.playback.get("state") == "ready")
        part = lambda name: dash.findChild(QObject, name)  # noqa: E731
        button = part("rejectRecording")
        assert button.property("visible") is True and button.property("text") == "Reject"

        def settled(state: bool) -> bool:
            items = bridge.routes.get("items") or []
            return not bridge.routes.get("busy") and bool(items) and items[0]["rejected"] is state

        QMetaObject.invokeMethod(button, "clicked")
        assert _wait(qt, bridge, lambda: settled(True), 15.0)
        assert rejected.keys(live.knowledge) == {f"{SID}#0"} and bridge.routes["waiting"] == 0
        assert _wait(qt, bridge, lambda: button.property("text") == "Use again")
        assert part("placementSummary").property("text").startswith("Rejected: the app no longer learns")
        assert part("placeRoute").property("enabledLook") is False and part("proposals").property("visible") is False
        seen = bridge.routeEdit(f"{SID}#0", "view", {})["keyCount"]
        edit = part("routePlacer")
        QMetaObject.invokeMethod(edit, "editRequested", Q_ARG("QVariant", "add_key"), Q_ARG("QVariant", {"t": 12.0}),
                                 Q_ARG("QVariant", False))  # fmt: skip
        assert bridge.routeEdit(f"{SID}#0", "view", {})["keyCount"] == seen  # looked at, not worked on
        # it can still be watched; the picture ends where the scoreboard begins, and the page says so there
        assert _wait(qt, bridge, lambda: bridge.playFrame > 0 and part("playbackFrame").property("visible"))
        QMetaObject.invokeMethod(button, "clicked")
        assert _wait(qt, bridge, lambda: settled(False), 15.0)
        assert rejected.keys(live.knowledge) == frozenset()
        pb = dict(bridge.playback)
        line = "Picture hidden until 0:50: a menu was on screen"
        pb["hidden"] = [{"t0": 20.0, "t1": 50.0, "why": "private", "line": line}]
        part("trialPlayback").setProperty("pb", pb)
        bridge.seekPlayback(30.0)
        assert _wait(qt, bridge, lambda: part("playbackFrame").property("visible") is False)
        assert _wait(qt, bridge, lambda: part("playbackNoPicture").property("text") == line)
        bridge.seekPlayback(51.0)
        assert _wait(qt, bridge, lambda: part("playbackFrame").property("visible") is True)
        assert warnings == []
    finally:
        bridge.flush()
        del engine


def test_an_idle_app_reads_the_routes_again_only_when_the_knowledge_changed(tmp_path, monkeypatch):
    """Measured on the owner's data (2026-12-18): the idle app read and SOLVED every route again each 30 s whatever had
    happened - 9 % of a core next to 3 % for everything else. The periodic re-read asks first whether anything the list
    is read from has changed; a click, an opened page and a finished digest always read."""
    from deadbymapper.learning import placement
    from deadbymapper.ui.views import routes as rv

    store = KnowledgeStore(tmp_path / "know")
    job, reads = rv.RoutesJob(store, None), []
    monkeypatch.setattr(placement, "trial_routes", lambda *_a, **_kw: reads.append(1) or [])
    monkeypatch.setattr(rv, "map_progress", lambda _section: [])

    def tick(**kw: Any) -> int:
        assert job.begin(is_action=False)  # (a skipped re-read must leave the job free for the next one)
        job.run(None, **kw)
        return len(reads)

    assert not job.unchanged()  # nothing read yet
    assert tick(if_changed=True) == 1  # the first one reads
    assert tick(if_changed=True) == 1 and job.unchanged()  # nothing changed: not read again
    assert tick() == 2  # asked for (a click, the page opened): always
    assert tick(if_changed=True) == 2

    store.write_section("map_layout", {"by_map": {}})  # a section replaced by the digest
    assert not job.unchanged()
    assert tick(if_changed=True) == 3 and tick(if_changed=True) == 3
    ev = store.root / "evidence" / "trial_tracks"
    ev.mkdir(parents=True)
    (ev / "2026-12-18_010203.json").write_text("{}", encoding="utf-8")  # a new session's evidence
    assert tick(if_changed=True) == 4
    (ev / "2026-12-18_010203.json").write_text('{"items": []}', encoding="utf-8")  # ... replaced
    assert tick(if_changed=True) == 5
    (store.root / "labels").mkdir(exist_ok=True)
    (store.root / "labels" / "2026-12-18_010203.review.json").write_text("{}", encoding="utf-8")  # the player's word
    assert tick(if_changed=True) == 6 and tick(if_changed=True) == 6

    # ... and without any change at most every ROUTES_REREAD_S ("today" becomes "yesterday"; what the stamp cannot see)
    assert not job.unchanged(now=time.monotonic() + rv.ROUTES_REREAD_S + 1)
    job._read_at -= rv.ROUTES_REREAD_S + 1
    assert tick(if_changed=True) == 7
    # a folder that cannot be listed says nothing: then the list is read
    monkeypatch.setattr(rv.RoutesJob, "stamp", lambda self: None)
    assert tick(if_changed=True) == 8 and tick(if_changed=True) == 9
