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
    _write_session,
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
    import os

    from PySide6.QtCore import QMetaObject, QObject, QPoint, QPointF, Qt, QUrl
    from PySide6.QtQml import QQmlApplicationEngine, QQmlExpression, qmlContext
    from PySide6.QtTest import QTest

    from deadbymapper.config.paths import qml_dir, recordings_dir
    from deadbymapper.learning.placement import place_trial, trial_routes
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    _write_two_generators(live.knowledge)
    _write_session(recordings_dir(), video=False)
    place_trial(live.knowledge, SID, 0, 30.0, 90.0, 0.0, scale=0.4)
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        dash = _window(qt, "DeadByMapper")
        dash.setProperty("page", "routes")
        assert _wait(qt, bridge, lambda: bridge.playback.get("state") == "ready")
        placer = dash.findChild(QObject, "routePlacer")
        canvas = next(c for c in placer.childItems() if c.metaObject().className().startswith("MapCanvas"))
        assert _wait(qt, bridge, lambda: placer.property("timed") and placer.property("hasMap"))
        key = f"{SID}#0"
        stops = bridge.playback["stops"]
        g1, g2, gate = (next(s for s in stops if s["t"] == t) for t in (10.0, 34.0, 52.0))

        def pins():
            v = placer.property("pins")
            return v.toVariant() if hasattr(v, "toVariant") else v

        def js(code):
            v = QQmlExpression(qmlContext(placer), placer, code).evaluate()
            return v[0] if isinstance(v, tuple) else v

        def where(t):
            """Map metres of the route at trial time ``t``, as saved + moved now (what the page draws)."""
            b = bridge._pb_data.bend(tuple(placer.property(k) for k in ("x0", "y0", "psi", "size")), pins())
            return b.at(t)

        def pixel(x, y):
            s, ox, oy = (canvas.property(k) for k in ("s", "ox", "oy"))
            p = canvas.mapToScene(QPointF(ox + x * s, oy + y * s))
            return QPoint(round(p.x()), round(p.y()))

        def drag(t, dx, dy, steps=6):
            x, y = where(t)
            a, b = pixel(x, y), pixel(x + dx, y + dy)
            QTest.mousePress(dash, Qt.LeftButton, Qt.NoModifier, a)
            for k in range(1, steps + 1):
                QTest.mouseMove(
                    dash, QPoint(a.x() + (b.x() - a.x()) * k // steps, a.y() + (b.y() - a.y()) * k // steps)
                )
                _pump(qt, bridge)
            QTest.mouseRelease(dash, Qt.LeftButton, Qt.NoModifier, b)
            _pump(qt, bridge, 2)

        before = {t: where(t) for t in (5.0, 10.0, 34.0, 52.0)}
        base = [placer.property(k) for k in ("x0", "y0", "psi", "size")]
        drag(34.0, 9.0, 12.0)
        assert [placer.property(k) for k in ("x0", "y0", "psi", "size")] == base  # not the whole route
        assert len(pins()) == 1 and pins()[0]["t"] == 34.0
        per_px = 1.0 / canvas.property("s")
        assert where(34.0) == pytest.approx((before[34.0][0] + 9, before[34.0][1] + 12), abs=2 * per_px)
        for t in (5.0, 10.0, 52.0):  # the generator before, the gate after and what lies beyond them stay
            assert where(t) == pytest.approx(before[t], abs=1e-6)
        # what QML draws is what Python computes, on every part of the route
        for p in bridge.playback["path"][::9]:
            got = [js(f"{f}({p['x']}, {p['y']}, {p['l']})") for f in ("mx", "my")]
            assert got == pytest.approx(where(p["t"]), abs=0.1)
        assert placer.property("canUndo") is True
        if shot := os.environ.get("DBM_SHOT"):
            _pump(qt, bridge, 10)
            dash.grabWindow().save(shot)
        # one undo takes the whole drag back; redo brings it again
        QMetaObject.invokeMethod(placer, "undo")
        assert pins() == []
        QMetaObject.invokeMethod(placer, "redo")
        assert len(pins()) == 1
        # moving the whole route leaves the generator where the player put it
        put = where(34.0)
        placer.setProperty("x0", base[0] + 4.0)
        assert where(34.0) == pytest.approx(put) and where(10.0)[0] == pytest.approx(before[10.0][0] + 4.0)
        placer.setProperty("x0", base[0])
        # the other generator is fine as it is: one button says so
        x, y = where(10.0)
        QTest.mouseClick(dash, Qt.LeftButton, Qt.NoModifier, pixel(x, y))
        _pump(qt, bridge, 2)
        button = dash.findChild(QObject, "stopPin")
        assert button.property("visible") and button.property("text") == "It is right here"
        QMetaObject.invokeMethod(button, "clicked")
        _pump(qt, bridge, 2)
        assert sorted(p["t"] for p in pins()) == [10.0, 34.0] and button.property("text") == "Put back"
        assert where(10.0) == pytest.approx(before[10.0], abs=0.01)
        # save: the label holds both, the map learned the spot where the player put it, the page shows it as saved
        save = dash.findChild(QObject, "placeRoute")
        assert save.property("enabledLook") is True
        QMetaObject.invokeMethod(save, "clicked")
        assert _wait(
            qt, bridge, lambda: len(bridge.routes["items"][0]["start"]["pins"]) == 2 and not bridge.routes.get("busy")
        )
        _pump(qt, bridge, 3)
        route = trial_routes(live.knowledge, live.registry)[0]
        assert {round(p.t) for p in route.pins} == {10, 34}
        spots = live.knowledge.section("map_layout")["by_map"][ARENA]["generators"]
        assert any(math.hypot(g["x"] - put[0], g["y"] - put[1]) < 0.1 and g["weight"] == 1.0 for g in spots)
        assert save.property("enabledLook") is False  # nothing left to save
        # ... and once the digest has looked at the stretch between the two, the page says what it found
        page = js("page")
        assert bridge.routes["items"][0]["reviewPending"] is True
        assert page.property("reviewLine").startswith("Looking for why")
        _review_like_the_digest_does(live.knowledge, recordings_dir() / SID)
        bridge.refreshRoutes()
        assert _wait(qt, bridge, lambda: len(bridge.routes["items"][0]["reviews"]) == 1)
        _pump(qt, bridge, 2)
        text = bridge.routes["items"][0]["reviews"][0]["text"]
        assert text.startswith("Between generator 1 and generator 2 ")
        line = dash.findChild(QObject, "placementSummary")  # generator 1 is selected; its footage is still owed
        assert line.property("text") == text + " Looking at the footage…"
        _footage_like_the_digest_does(live.knowledge, recordings_dir() / SID)
        bridge.refreshRoutes()
        assert _wait(qt, bridge, lambda: bridge.routes["items"][0]["reviews"][0]["footage"])
        _pump(qt, bridge, 2)
        assert line.property("text") == text + " Footage: the video of this trial is gone."
        # "put back": the stop returns to the recorded route
        x, y = where(34.0)
        QTest.mouseClick(dash, Qt.LeftButton, Qt.NoModifier, pixel(x, y))
        _pump(qt, bridge, 2)
        QMetaObject.invokeMethod(button, "clicked")
        _pump(qt, bridge, 2)
        assert [p["t"] for p in pins()] == [10.0] and where(34.0) == pytest.approx(before[34.0], abs=0.01)
        assert key and g1["movable"] and g2["movable"] and gate["movable"]
        assert json.dumps(bridge.checkPlacement(key, *base, pins()))  # plain types only
        assert warnings == []
    finally:
        bridge.flush()
        del engine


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
            _pump(qt, bridge, 3)
            assert (placer.property("x0"), placer.property("y0")) == want
            assert page.property("changed") is False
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
        monkeypatch.setattr(bridge, "_routes_job", jobs.append)
        for state in ("digesting", "waiting", "digesting", "waiting"):  # held by a trial: not the end of it
            bridge._refresh_after_digest(state)
        assert jobs == []
        bridge._refresh_after_digest("idle")
        assert jobs == [None]
        bridge._refresh_after_digest("idle")
        assert jobs == [None]  # once per digest
        for attr in ("_pb_active", "_play_allowed"):
            bridge._refresh_after_digest("digesting")
            monkeypatch.setattr(bridge, attr, False)
            bridge._refresh_after_digest("idle")
            monkeypatch.setattr(bridge, attr, True)
        assert jobs == [None]
        monkeypatch.undo()
        monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: list(listed))

        # the player moves the route (not saved); the digest comes back with another opinion and a newer trial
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
        # moved generators whose path is not there: the saved line, and nothing on it can be changed
        js("(function(){ pins = [{t: 10, what: 'generator', x: 1, y: 2}] })()")
        assert placer.property("frozen") is True
        before = [placer.property(k) for k in ("x0", "y0", "psi", "size")]
        js("(function(){ nudge(5, 5); nudgeTurn(5); nudgeSize(0.1); setPlacement({x0: 1, y0: 1, psi: 1}); undo() })()")
        _pump(qt, bridge, 2)
        assert [placer.property(k) for k in ("x0", "y0", "psi", "size")] == before
        assert dash.findChild(QObject, "placeRoute").property("enabledLook") is False
    finally:
        bridge.flush()
        del engine
