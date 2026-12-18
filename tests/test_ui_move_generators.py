"""Routes page: each generator of a recorded trial can be dragged to where it really was (the owner, 2026-12-15:
"go generator by generator and move each marker along the path ... the path connecting before and after that
generator should re-adjust itself")."""

from __future__ import annotations

import json
import math

import pytest

from test_ui_routes_playback import (
    ARENA,
    DPC,
    SID,
    _pump,
    _route_item,
    _track_item,
    _wait,
    _window,
    live,  # noqa: F401 - a fixture
    qt,  # noqa: F401 - a fixture
)


def _two_generators() -> dict:
    """Generators at 10 s and 34 s, an exit gate at 52 s."""
    item = _track_item()
    item["stops"].insert(1, {"t0_s": 34.0, "t1_s": 39.0, "what": "generator", "conf": 0.9})
    item["dpc_used"] = DPC
    return item


def _write_two_generators(store) -> None:
    item = _two_generators()
    store.write_evidence("trial_tracks", SID, 3, [item])
    store.write_evidence("trial_timeline", SID, 3, [{"kind": "state", "t_ns": 1, "state": "in_match", "conf": 0.9}])


def _review_like_the_digest_does(store, session_dir) -> None:
    from deadbymapper.learning.learners.leg_review import NAME, LegReviewLearner, review_session
    from deadbymapper.learning.session import SessionData

    items = review_session(store, SessionData(session_dir), [_two_generators()])
    store.write_evidence(NAME, SID, LegReviewLearner.version, items)


def _footage_like_the_digest_does(store, session_dir) -> None:
    from deadbymapper.learning.learners.leg_footage import NAME, LegFootageLearner, footage_session
    from deadbymapper.learning.session import SessionData

    reviews = store.evidence_doc("leg_review", SID)["items"]
    items = footage_session(store, SessionData(session_dir), [_two_generators()], reviews, [])
    store.write_evidence(NAME, SID, LegFootageLearner.version, items)


@pytest.mark.gui
def test_a_generator_is_dragged_the_path_follows_and_it_is_saved(qt, live):  # noqa: F811
    """On the editor (M16) a generator is ONE marker; dragging it puts it where it was (a keyframe of its visits), one
    undo takes the drag back, "It is right here" holds another, and saving teaches the map the spot."""
    from deadbymapper.config.paths import recordings_dir
    from deadbymapper.learning.placement import trial_routes
    from test_ui_route_editor import Page

    page = Page(qt, live, two_gens=True)
    try:

        def obj(t):
            return next(o for o in page.ev()["objects"] if t in o["visits"])

        g2 = obj(34.0)
        per_px = 1.0 / page.canvas.property("s")
        page.drag(page.pixel(g2["x"], g2["y"]), page.pixel(g2["x"] + 9.0, g2["y"] + 12.0))
        put = (obj(34.0)["x"], obj(34.0)["y"])
        assert put == pytest.approx((g2["x"] + 9.0, g2["y"] + 12.0), abs=2 * per_px)
        assert obj(34.0)["anchored"] and page.ev()["placement"]["psi"] == 0.0  # not the whole route's numbers
        assert page.ev()["undoWords"] == "Undo: move the generator"
        page.click("undoPlacement")
        assert page.wait(lambda: not obj(34.0)["anchored"])
        page.click("redoPlacement")
        assert page.wait(lambda: obj(34.0)["anchored"])
        # the other generator is fine as it is: one button says so
        g1 = obj(10.0)
        page.tap(page.pixel(g1["x"], g1["y"]))
        button = page.find("stopPin")
        assert page.wait(lambda: button.property("visible") and button.property("text") == "It is right here")
        page.click("stopPin")
        assert page.wait(lambda: obj(10.0)["anchored"] and button.property("text") == "Put back")
        # save: both are kept, the map learned the spot where the player put it, nothing is left to save
        save = page.find("placeRoute")
        assert save.property("enabledLook") is True
        page.click("placeRoute")
        assert page.wait(
            lambda: len(page.bridge.routes["items"][0]["start"]["pins"]) == 2 and not page.bridge.routes.get("busy")
        )
        page.pump(3)
        route = trial_routes(live.knowledge, live.registry)[0]
        assert {round(p.t) for p in route.pins} == {10, 34}
        spots = live.knowledge.section("map_layout")["by_map"][ARENA]["generators"]
        put = (obj(34.0)["x"], obj(34.0)["y"])
        assert any(math.hypot(g["x"] - put[0], g["y"] - put[1]) < 0.1 and g["weight"] == 1.0 for g in spots)
        assert page.wait(lambda: save.property("enabledLook") is False)
        # ... and once the digest has looked at the stretch between the two, the page says what it found
        assert page.bridge.routes["items"][0]["reviewPending"] is True
        assert page.wait(lambda: page.js("page.reviewLine").startswith("Looking for why"))  # (the service was asked)
        _review_like_the_digest_does(live.knowledge, recordings_dir() / SID)
        page.bridge.refreshRoutes()
        assert page.wait(lambda: len(page.bridge.routes["items"][0]["reviews"]) == 1)
        text = page.bridge.routes["items"][0]["reviews"][0]["text"]
        assert text.startswith("Between generator 1 and generator 2 ")
        line = page.find("placementSummary")  # generator 1 is selected; its footage is still owed
        assert page.wait(lambda: line.property("text") == text + " Looking at the footage…")
        _footage_like_the_digest_does(live.knowledge, recordings_dir() / SID)
        page.bridge.refreshRoutes()
        assert page.wait(lambda: page.bridge.routes["items"][0]["reviews"][0]["footage"])
        assert page.wait(lambda: line.property("text") == text + " Footage: the video of this trial is gone.")
        # "put back": the generator follows the route again
        g2 = obj(34.0)
        page.tap(page.pixel(g2["x"], g2["y"]))
        assert page.wait(lambda: button.property("text") == "Put back")
        page.click("stopPin")
        assert page.wait(lambda: not obj(34.0)["anchored"] and obj(10.0)["anchored"])
        assert json.dumps(page.ev())  # plain types only
        assert page.warnings == []
    finally:
        page.close()


@pytest.mark.gui
def test_a_saved_route_opens_exactly_where_it_was_saved(qt, live, monkeypatch):  # noqa: F811
    """Switching routes used the route shown BEFORE to keep the new one on the map: Greenville Square opened 28 m
    beside its saved place and "changed" (2026-12-15)."""
    import dataclasses

    from PySide6.QtCore import QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    near = dataclasses.replace(_route_item(), placed=(30.0, 90.0, 0.0), suggestion=None)
    far = dataclasses.replace(
        near, trial=1, route=((-500.0, 40.0), (-520.0, 40.0), (-510.0, 60.0)), placed=(560.0, 10.0, 0.0), stops=()
    )
    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: [near, far])
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        dash = _window(qt, "DeadByMapper")
        dash.setProperty("page", "routes")
        placer = dash.findChild(QObject, "routePlacer")
        assert _wait(qt, bridge, lambda: len(bridge.routes.get("items", [])) == 2 and placer.property("hasMap"))
        page = placer.parent()
        while page.property("selKey") is None:
            page = page.parent()
        for trial, want in ((1, (560.0, 10.0)), (0, (30.0, 90.0)), (1, (560.0, 10.0))):
            page.setProperty("selKey", f"{SID}#{trial}")
            assert _wait(qt, bridge, lambda want=want: (placer.property("x0"), placer.property("y0")) == want)
            assert page.property("dirty") is False
    finally:
        bridge.flush()
        del engine


@pytest.mark.gui
def test_a_digest_that_ends_never_undoes_unsaved_work_nor_reads_during_a_trial(qt, live, monkeypatch):  # noqa: F811
    """Review 12: the list is read again when a digest ENDS, only for a page on screen and never when a loading
    trial merely holds the digest - and what the player moved and has not saved stays."""
    import dataclasses

    from PySide6.QtCore import QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine, QQmlExpression, qmlContext

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    first = dataclasses.replace(_route_item(), placed=None, suggestion=(30.0, 60.0, 0.0), suggestion_confidence=0.3)
    listed = [first]
    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: list(listed))
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        dash = _window(qt, "DeadByMapper")
        dash.setProperty("page", "routes")
        placer = dash.findChild(QObject, "routePlacer")
        assert _wait(qt, bridge, lambda: bridge.routes.get("items") and placer.property("hasMap"))
        assert _wait(qt, bridge, lambda: bridge._pb_active)
        _pump(qt, bridge, 5)

        def js(code):
            return QQmlExpression(qmlContext(placer), placer, code).evaluate()

        jobs = []
        # (in a context: ``monkeypatch.undo()`` here also ended the isolation from the player's REAL folder - the rest
        # of this test, and the app's stop, ran against it at every full run until ``user_dir`` refused, 2026-12-17)
        with monkeypatch.context() as mp:
            mp.setattr(bridge, "_routes_job", jobs.append)
            for state in ("digesting", "waiting", "digesting", "waiting"):  # held by a trial: not the end of it
                bridge._refresh_after_digest(state)
            assert jobs == []
            bridge._refresh_after_digest("idle")
            assert jobs == [None]
            bridge._refresh_after_digest("idle")
            assert jobs == [None]  # once per digest
            for attr in ("_pb_active", "_play_allowed"):
                bridge._refresh_after_digest("digesting")
                mp.setattr(bridge, attr, False)
                bridge._refresh_after_digest("idle")
                mp.setattr(bridge, attr, True)
            assert jobs == [None]

        # the player moves the route (not saved); the digest comes back with another opinion and a newer trial
        js("sel = 'route'")
        _pump(qt, bridge, 2)
        js("nudge(7, 0)")
        _pump(qt, bridge, 2)
        mine = (placer.property("x0"), placer.property("y0"))
        assert mine == pytest.approx((37.0, 60.0))
        listed[:] = [
            dataclasses.replace(first, trial=1),
            dataclasses.replace(first, suggestion=(80.0, 20.0, 90.0), suggestion_confidence=0.6),
        ]
        bridge.refreshRoutes()
        assert _wait(qt, bridge, lambda: len(bridge.routes["items"]) == 2)
        _pump(qt, bridge, 5)
        assert (placer.property("x0"), placer.property("y0"), placer.property("psi")) == (*mine, 0.0)
        # the list says so, and a visit to the newer trial does not throw the work away
        assert f"{SID}#0" in bridge.editDirty
        page = js("page")[0]
        page.setProperty("selKey", f"{SID}#1")
        assert _wait(qt, bridge, lambda: placer.property("x0") == pytest.approx(30.0))
        page.setProperty("selKey", f"{SID}#0")
        assert _wait(qt, bridge, lambda: (placer.property("x0"), placer.property("y0")) == pytest.approx(mine))
        assert dash.findChild(QObject, "placeRoute").property("enabledLook") is True
    finally:
        bridge.flush()
        del engine


@pytest.mark.gui
def test_one_dragged_generator_teaches_its_own_spot_only_never_the_pages_holds(qt, live):  # noqa: F811
    """Review 13: the holds that keep the rest of the piece where it is drawn were saved as the player's word and
    learned as exact spots at stops nobody touched. They are source "hold": only the dragged generator is learned."""
    from test_ui_route_editor import Page

    page = Page(qt, live, two_gens=True)
    try:

        def obj(t):
            return next(o for o in page.ev()["objects"] if t in o["visits"])

        g1, g2 = obj(10.0), obj(34.0)
        page.drag(page.pixel(g2["x"], g2["y"]), page.pixel(g2["x"] + 9.0, g2["y"] + 12.0))
        put = (obj(34.0)["x"], obj(34.0)["y"])
        sess = page.sess()
        assert sess.state.handles and all(a.source == "hold" for a in sess.edit.anchors if a.t in sess.state.handles)
        page.click("placeRoute")
        assert page.wait(lambda: not page.bridge._saving and not page.bridge.routes.get("busy"), 10.0)
        page.pump(3)
        spots = live.knowledge.section("map_layout")["by_map"][ARENA]["generators"]
        firm = [g for g in spots if g["weight"] == 1.0]
        assert firm and all(math.hypot(g["x"] - put[0], g["y"] - put[1]) < 0.1 for g in firm)
        assert not any(math.hypot(g["x"] - g1["x"], g["y"] - g1["y"]) < 0.5 for g in firm)  # the neighbour: not taught
        assert page.warnings == []
    finally:
        page.close()
