"""A recording the player rejected (learning/rejected.py): nothing is learned from it, nothing is deleted, and it can be
taken back. And a trial whose picture may not be shown says so instead of leaving the last frame standing."""

from __future__ import annotations

from typing import Any

import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import rejected
from deadbymapper.learning.learners import trial_pictures as tp
from deadbymapper.learning.placement import place_trial, reject_trial, trial_routes
from deadbymapper.learning.store import KnowledgeStore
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


def test_a_section_that_takes_minutes_waits_for_the_next_match_and_a_failing_one_is_not_retried_for_ever(tmp_path):
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    dg.digest_session(make_session(root, "a"), store, [ln])
    _trials(store, "a", [(0, 100)])
    section = store.section("bright")
    store.write_section("bright", {**section, "_meta": {**section["_meta"], "aggregate_s": rejected.LAZY_S + 1}})
    rejected.set_rejected(store, "a", 0, True)
    assert "bright" not in dg.aggregates_owed(store)
    store.write_section("bright", section)
    assert "bright" in dg.aggregates_owed(store)

    def broken(*_a: Any) -> dict[str, Any]:
        raise ValueError("no")

    ln.aggregate = broken  # type: ignore[method-assign]
    dg.finish_aggregates(store, [ln])
    assert "bright" not in dg.aggregates_owed(store)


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
    assert (root / "c" / "events.jsonl").exists() and store.has_evidence("bright", "c")  # only the video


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
    # a note that cannot be written costs one more rebuild, never the digest
    rejected.set_rejected(store, "a", 0, False)
    with monkeypatch.context() as m:
        m.setattr(rejected, "write_json", lambda *_a: (_ for _ in ()).throw(PermissionError("in use")))
        dg._aggregate(store, [ln])
    assert store.section("bright")["bright"] == 1 and "bright" in dg.aggregates_owed(store)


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
