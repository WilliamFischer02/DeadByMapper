"""Round 7: what the app is doing right now (top right of every dashboard page), and what a placed route
taught its map (Maps page, Routes page, Learning page)."""

from __future__ import annotations

import threading

import pytest

from deadbymapper.learning.view import LearnView, MapProgress, map_progress
from deadbymapper.ui.bridge import AppBridge, activity_view
from test_ui_controls import DASH, _load, _publish, _pump, _wait, _window, fake_placement, live, qt  # noqa: F401


def _act(mode="idle", *, app_mode="live", game=False, saving=False, **learn):
    return activity_view(mode, app_mode=app_mode, game_running=game, learn=LearnView(**learn), saving=saving)


@pytest.mark.parametrize("mode", ["loading", "match"])
def test_a_trial_says_whether_it_is_recorded(mode):
    on = _act(mode, enabled=True, recording=True, digest_state="waiting", sessions_pending=2)
    off = _act(mode, enabled=False)
    full = _act(mode, enabled=True, paused="disk")
    assert (on["kind"], off["kind"], full["kind"]) == ("live_learning", "live", "live")
    assert "off" in off["detail"] and "full" in full["detail"]
    assert on["busy"] and off["busy"]


def test_working_on_old_recordings_is_busy_and_says_how_many_are_left():
    a = _act(digest_state="digesting", sessions_pending=3, enabled=True)
    assert a["kind"] == "learning" and a["busy"] and "3 recordings to go" in a["detail"]
    assert "keep the app open" in a["detail"]
    assert "1 recording to go" in _act(digest_state="digesting", sessions_pending=1)["detail"]
    # learning goes on with learn mode switched OFF (it is about what is on disk already)
    assert _act(digest_state="digesting", enabled=False)["busy"]
    # the moment between two recordings is not "safe to close"
    assert _act(digest_state="idle", sessions_pending=2)["busy"]
    # ... unless nothing will ever start by itself: then "keep the app open" would stay for good
    off = _act(digest_state="idle", sessions_pending=2, auto=False)
    assert not off["busy"] and "2 recordings to go, automatic learning is off" in off["detail"]


def test_only_real_idleness_is_safe_to_close():
    idle = _act(enabled=True, sessions_digested=30)
    assert idle["kind"] == "idle" and not idle["busy"] and "safe to close" in idle["detail"]
    ready = _act(game=True, enabled=True, recording=True)
    assert ready["kind"] == "ready" and "safe to close" not in ready["detail"]
    assert _act(saving=True)["kind"] == "saving" and _act(saving=True)["busy"]
    assert _act(digest_state="error")["kind"] == "problem"
    assert _act("match", app_mode="demo")["kind"] == "demo"


def _gen(trials):
    return {"kind": "generator", "x": 1.0, "y": 2.0, "trials": trials}


def test_map_progress_counts_what_the_live_map_really_uses():
    sec = {
        "by_map": {
            "a": {"trials": 2, "aligned": 2, "generators": [_gen(1), _gen(2), _gen(2)], "exit_gates": []},
            "b": {"trials": 1, "aligned": 1, "generators": [_gen(1)], "exit_gates": []},
            "c": {"trials": 1, "aligned": 0, "generators": []},
            "d": {"trials": 2, "waiting_for": "floors", "generators": []},
        }
    }
    a, b, c, d = map_progress(sec)
    assert a == MapProgress("a", 2, 2, 3, 2)
    assert a.line() == "2 of 2 routes placed, 3 generator spots, 2 confirmed by a second trial"
    assert b.line().startswith("1 of 1 route placed, 1 generator spot seen once")
    assert c.line() == "1 trial recorded, no route placed yet"
    assert "two floors" in d.line()
    assert map_progress({}) == ()


def test_the_learning_page_line_changes_when_a_route_is_placed():
    """It used to be the first map of the alphabet: placing a route on any other map changed nothing."""
    from deadbymapper.learning.learners.map_layout import MapLayoutLearner

    ln = MapLayoutLearner()
    waiting = {"trials": 1, "aligned": 0, "generators": []}
    before = ln.describe({"by_map": {"r.azarov": waiting, "r.thompson": {**waiting, "trials": 2}}})[0]
    after = ln.describe(
        {"by_map": {"r.azarov": waiting, "r.thompson": {"trials": 2, "aligned": 1, "generators": [_gen(1)] * 5}}}
    )[0]
    assert before == "3 trials on 2 maps, no route placed yet"
    assert after == "1 route placed on 1 map: 5 generator spots, 0 confirmed by a second trial"
    assert ln.describe({}) == [] and ln.describe({"by_map": {}}) == []


@pytest.mark.gui
def test_the_sign_follows_the_app_on_every_page(qt, live, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QObject

    from deadbymapper.core.events import MatchState, MatchStateChanged

    view = {"v": LearnView(enabled=True)}
    monkeypatch.setattr(live, "learn_view", lambda: view["v"])
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    dash = _window(qt, DASH)
    title = dash.findChild(QObject, "activityTitle")
    pill = dash.findChild(QObject, "activityPill")
    assert _wait(qt, bridge, lambda: title.property("text") == "Idle")
    view["v"] = LearnView(enabled=True, digest_state="digesting", sessions_pending=2)
    assert _wait(qt, bridge, lambda: title.property("text") == "Learning from your trials")
    for page in ("live", "routes", "learning", "calibrate", "maps"):
        dash.setProperty("page", page)
        _pump(qt, bridge, 2)
        assert pill.property("visible") is True and pill.property("busy") is True
    _publish(live, MatchStateChanged(ts_ns=live.clock.now_ns(), state=MatchState.IN_MATCH))
    assert _wait(qt, bridge, lambda: title.property("text") == "In a trial, recording")
    assert warnings == []
    del engine


@pytest.mark.gui
def test_saving_a_route_is_shown_and_then_what_it_taught(qt, live, fake_placement, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QObject

    from deadbymapper.learning import placement

    go, real = threading.Event(), placement.place_trial

    def slow(store, *a, **kw):
        assert go.wait(10.0)
        real(store, *a, **kw)
        mid = placement.trial_routes(None, None)[0].map_id
        live.knowledge.write_section(
            "map_layout", {"by_map": {mid: {"trials": 1, "aligned": 1, "generators": [_gen(1)] * 5}}}
        )

    monkeypatch.setattr(placement, "place_trial", slow)
    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    dash = _window(qt, DASH)
    dash.setProperty("page", "routes")
    assert _wait(qt, bridge, lambda: len(bridge.routes.get("items", [])) == 3)
    r = bridge.routes["items"][0]
    start = r["start"]
    bridge.placeRoute(r["session"], r["trial"], start["x0"], start["y0"], start["psi"])
    try:
        assert _wait(qt, bridge, lambda: bridge.activity["kind"] == "saving")
    finally:
        go.set()
    assert _wait(qt, bridge, lambda: bridge.activity["kind"] == "idle")
    assert bridge.routes["progress"][r["mapId"]].startswith("1 of 1 route placed, 5 generator spots seen once")
    learned = dash.findChild(QObject, "mapLearnedLine")
    assert _wait(qt, bridge, lambda: "5 generator spots" in learned.property("text")), learned.property("text")
    assert warnings == []
    del engine


def test_two_saves_never_relearn_at_the_same_time(monkeypatch):
    """The later re-learn has to see both placements; side by side the last writer drops the other one."""
    from deadbymapper.learning import placement
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.ui.bridge import RoutesJob

    monkeypatch.setattr(placement, "trial_routes", lambda *_a, **_k: [])
    job = RoutesJob(KnowledgeStore(), None)
    running, most, guard = 0, 0, threading.Lock()

    def save():
        nonlocal running, most
        with guard:
            running += 1
            most = max(most, running)
        threading.Event().wait(0.05)
        with guard:
            running -= 1

    threads = []
    for _ in range(4):
        assert job.begin(is_action=True)
        threads.append(threading.Thread(target=job.run, args=(save,)))
    assert job.saving
    for t in threads:
        t.start()
    for t in threads:
        t.join(10.0)
    assert most == 1 and not job.saving
