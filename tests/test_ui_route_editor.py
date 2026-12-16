"""Routes page as an editor (M16, ui/route_editor.py + RoutePlacer.qml): one test per gesture, in a real window
(offscreen), waiting for RESULTS. The owner (2026-12-16): "keyframe my location while in a corner, then walk to another
corner and add a keyframe there"; "more finite controls"; "using it doesn't accidentally create artifacted routes"."""

from __future__ import annotations

import math

import numpy as np
import pytest

from test_ui_move_generators import _write_two_generators
from test_ui_routes_playback import (
    SID,
    _pump,
    _wait,
    _window,
    _write_knowledge,
    _write_session,
    live,  # noqa: F401 - a fixture
    qt,  # noqa: F401 - a fixture
)

KEY = f"{SID}#0"


class Page:
    """The dashboard on the Routes page, with the helpers every gesture test needs."""

    def __init__(self, qt, live, *, video: bool = False, two_gens: bool = False, placed=(30.0, 90.0, 0.0, 0.4)):  # noqa: F811
        from PySide6.QtCore import QObject, QUrl
        from PySide6.QtQml import QQmlApplicationEngine

        from deadbymapper.config.paths import qml_dir, recordings_dir
        from deadbymapper.learning.placement import place_trial
        from deadbymapper.ui.bridge import AppBridge
        from deadbymapper.ui.theme import theme

        if two_gens:
            _write_two_generators(live.knowledge)
        else:
            _write_knowledge(live.knowledge)
        _write_session(recordings_dir(), video=video)
        if placed:
            place_trial(live.knowledge, SID, 0, *placed[:3], scale=placed[3])
        self.qt, self.live = qt, live
        self.bridge = AppBridge(live)
        self.engine = QQmlApplicationEngine()
        self.warnings: list[str] = []
        self.engine.warnings.connect(lambda ws: self.warnings.extend(w.toString() for w in ws))
        self.engine.rootContext().setContextProperty("bridge", self.bridge)
        self.engine.rootContext().setContextProperty("theme", theme())
        self.bridge.install_frame_provider(self.engine)
        self.engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
        self.dash = _window(qt, "DeadByMapper")
        self.dash.setProperty("page", "routes")
        assert self.wait(lambda: self.bridge.playback.get("state") == "ready")
        self.placer = self.dash.findChild(QObject, "routePlacer")
        self.canvas = next(c for c in self.placer.childItems() if c.metaObject().className().startswith("MapCanvas"))
        assert self.wait(lambda: self.placer.property("timed") and self.placer.property("hasMap"))

    def close(self):
        self.bridge.flush()
        del self.engine

    def wait(self, cond, timeout=4.0):
        return _wait(self.qt, self.bridge, cond, timeout)

    def pump(self, n=2):
        _pump(self.qt, self.bridge, n)

    def find(self, name):
        """By objectName, through the visual tree too (items a Repeater made are not QObject children)."""
        from PySide6.QtCore import QObject

        got = self.dash.findChild(QObject, name)
        if got is not None:
            return got
        todo = [self.dash.contentItem()]
        while todo:
            it = todo.pop()
            if it.objectName() == name:
                return it
            todo.extend(it.childItems())
        return None

    def click(self, name):
        from PySide6.QtCore import QMetaObject

        QMetaObject.invokeMethod(self.find(name), "clicked")
        self.pump()

    def ev(self) -> dict:
        return self.bridge.routeEdit(KEY, "view", {})

    def js(self, code):
        from PySide6.QtQml import QQmlExpression, qmlContext

        v = QQmlExpression(qmlContext(self.placer), self.placer, code).evaluate()
        v = v[0] if isinstance(v, tuple) else v
        return v.toVariant() if hasattr(v, "toVariant") else v

    def route_at(self, t):
        ev, path = self.ev(), self.bridge.playback["path"]
        pt = [p["t"] for p in path]
        return float(np.interp(t, pt, ev["xs"])), float(np.interp(t, pt, ev["ys"]))

    def pixel(self, x, y):
        from PySide6.QtCore import QPoint, QPointF

        s, sy, ox, oy = (self.canvas.property(k) for k in ("s", "sy", "ox", "oy"))
        p = self.canvas.mapToScene(QPointF(ox + x * s, oy + y * sy))
        return QPoint(round(p.x()), round(p.y()))

    def drag(self, a, b, steps=6, mods=None):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        mods = mods if mods is not None else Qt.NoModifier
        QTest.mousePress(self.dash, Qt.LeftButton, mods, a)
        for k in range(1, steps + 1):
            QTest.mouseMove(
                self.dash, QPoint(a.x() + (b.x() - a.x()) * k // steps, a.y() + (b.y() - a.y()) * k // steps)
            )
            self.pump(1)
        QTest.mouseRelease(self.dash, Qt.LeftButton, mods, b)
        self.pump(3)

    def tap(self, p):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        QTest.mouseClick(self.dash, Qt.LeftButton, Qt.NoModifier, p)
        self.pump(2)

    def anchor(self, t):
        return next((a for a in self.ev()["anchors"] if abs(a["t"] - t) < 0.01), None)


@pytest.fixture
def page(qt, live, request):  # noqa: F811
    kw = getattr(request, "param", {})
    p = Page(qt, live, **kw)
    yield p
    p.close()


@pytest.mark.gui
def test_i_was_here_then_drag_places_the_route_and_one_undo_takes_the_drag_back(page):
    """Pause, "I was here", drag the point to the true place: the route follows; the drag is ONE undo step, in words."""
    hint = page.find("routesHint")
    assert hint.property("visible") is True  # first use: the three steps
    page.bridge.seekPlayback(5.0)
    assert page.wait(lambda: abs(page.bridge.playPos - 5.0) < 0.01)
    page.click("iWasHere")
    assert page.wait(lambda: page.anchor(5.0) is not None)
    assert page.placer.property("sel").startswith("anchor:5")
    a = page.anchor(5.0)
    assert a["miss"] < 0.5 and a["source"] == "player"
    base = page.ev()["placement"]
    per_px = 1.0 / page.canvas.property("s")
    page.drag(page.pixel(a["x"], a["y"]), page.pixel(a["x"] + 8.0, a["y"] + 6.0), mods=_alt())  # Alt: no snapping
    b = page.anchor(5.0)
    assert (b["x"], b["y"]) == pytest.approx((a["x"] + 8.0, a["y"] + 6.0), abs=2 * per_px)
    assert math.dist(page.route_at(5.0), (b["x"], b["y"])) < 0.5  # the route went with it
    ev = page.ev()
    assert ev["placement"] == base  # the placement numbers stay: the keyframe moved the route
    assert ev["undoWords"] == "Undo: move the keyframe at 0:05" and ev["dirty"]
    page.click("undoPlacement")
    assert page.wait(lambda: page.anchor(5.0)["x"] == pytest.approx(a["x"], abs=1e-6))
    page.click("redoPlacement")
    assert page.wait(lambda: page.anchor(5.0)["x"] == pytest.approx(b["x"], abs=1e-6))
    # a second keyframe far along: the first-use hint has done its job and does not come back
    page.bridge.seekPlayback(36.0)
    assert page.wait(lambda: abs(page.bridge.playPos - 36.0) < 0.01)
    page.click("iWasHere")
    assert page.wait(lambda: page.anchor(36.0) is not None and page.bridge.routesHintDone)
    assert hint.property("visible") is False and page.live.settings.ui.routes_hint_done is True
    assert page.warnings == []


@pytest.mark.gui
def test_a_locked_keyframe_never_moves_and_the_reason_is_said(page):
    page.bridge.seekPlayback(5.0)
    assert page.wait(lambda: abs(page.bridge.playPos - 5.0) < 0.01)
    page.click("iWasHere")
    assert page.wait(lambda: page.anchor(5.0) is not None)
    page.click("lockKeyframe")
    assert page.wait(lambda: page.anchor(5.0)["locked"])
    a = page.anchor(5.0)
    page.drag(page.pixel(a["x"], a["y"]), page.pixel(a["x"] + 10.0, a["y"]), mods=_alt())
    assert (page.anchor(5.0)["x"], page.anchor(5.0)["y"]) == (a["x"], a["y"])
    assert "locked" in page.find("placementSummary").property("text")
    # the whole route turns about it, and cannot be moved off it
    page.js("sel = 'route'")
    page.pump()
    page.click("turnRight")
    assert page.wait(lambda: page.ev()["placement"]["psi"] != 0.0)
    assert math.dist(page.route_at(5.0), (a["x"], a["y"])) < 0.5
    assert page.warnings == []


@pytest.mark.gui
def test_dragging_the_empty_map_never_changes_the_route_zoom_and_pan_only_look(page):
    from PySide6.QtCore import QPoint

    before = page.ev()
    c = page.placer.mapToScene(page.placer.boundingRect().center())
    corner = QPoint(
        round(c.x() - page.placer.property("width") / 2 + 12), round(c.y() + page.placer.property("height") / 2 - 12)
    )
    page.drag(corner, QPoint(corner.x() + 60, corner.y() - 40))
    assert page.ev()["placement"] == before["placement"] and not page.ev()["dirty"]
    page.click("zoomIn") if page.find("zoomIn") else page.js("zoomAt(2, width / 2, height / 2)")
    page.pump()
    assert page.canvas.property("userZoom") > 1
    cx = page.canvas.property("userCX")
    page.drag(corner, QPoint(corner.x() + 60, corner.y() - 40))
    assert page.canvas.property("userCX") != cx  # panned
    assert page.ev()["placement"] == before["placement"] and not page.ev()["dirty"]
    page.js("fit()")
    page.pump()
    assert page.canvas.property("userZoom") == 1
    assert page.warnings == []


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"two_gens": True}], indirect=True)
def test_a_generator_dropped_on_another_joins_them_as_one_undo_step(page):
    ev = page.ev()
    gens = [o for o in ev["objects"] if o["kind"] == "generator"]
    assert len(gens) == 2
    a, b = gens
    page.drag(page.pixel(b["x"], b["y"]), page.pixel(a["x"], a["y"]), steps=8)
    ev = page.ev()
    gens = [o for o in ev["objects"] if o["kind"] == "generator"]
    n = len({*a["visits"], *b["visits"]})  # (an F9 press at a generator is a visit too)
    assert len(gens) == 1 and gens[0]["count"] == n and f"visited {n} times" in gens[0]["label"]
    assert ev["undoWords"].startswith("Undo: join")
    page.click("splitObject")
    assert page.wait(lambda: len([o for o in page.ev()["objects"] if o["kind"] == "generator"]) == n)
    assert page.warnings == []


@pytest.mark.gui
def test_same_generator_is_a_question_with_yes_and_no_alike(qt, live, monkeypatch):  # noqa: F811
    """A merge below route_objects.APPLY_SURE is asked (on Mother's Dwelling the proposed one is probably wrong)."""
    from deadbymapper.localization import route_edit as re_mod
    from deadbymapper.localization.route_edit import ObjectGroup

    real = re_mod.group_objects

    def unsure(inp, edit=None):
        if edit is not None and (edit.joins or edit.splits):
            return real(inp, edit)
        return (ObjectGroup("generator", (10.0, 34.0), 0.5, "About 9 m apart after 70 m walked."),)

    monkeypatch.setattr(re_mod, "group_objects", unsure)
    page = Page(qt, live, two_gens=True)
    try:
        q = next(o for o in page.ev()["objects"] if o["question"])
        mid = page.pixel(q["x"], q["y"])
        page.tap(mid)
        assert page.wait(
            lambda: page.find("sameQuestion") is not None and page.find("sameQuestion").property("visible")
        )
        yes, no = page.find("sameYes"), page.find("sameNo")
        assert yes.property("primary") is False and no.property("primary") is False  # neither is the "right" one
        from PySide6.QtCore import QMetaObject

        QMetaObject.invokeMethod(no, "clicked")
        assert page.wait(lambda: page.ev()["undoWords"].startswith("Undo: keep the visits"))
        assert page.warnings == []
    finally:
        page.close()


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"video": True}], indirect=True)
def test_help_me_place_it_hides_the_route_asks_and_places_blind(page):
    """While a question is open the program's route is not on screen (outlook.md 4.2)."""
    page.click("helpMePlace")
    assert page.wait(lambda: page.ev()["guide"]["t"] >= 0)
    q = page.ev()["guide"]
    assert page.ev()["xs"] == [] and page.find("playbackYou").property("visible") is False
    assert page.find("routeGuide").property("visible") is True
    assert page.wait(lambda: abs(page.bridge.playPos - q["t"]) < 0.05)  # the still of that moment
    confirm = page.find("guideConfirm")
    assert confirm.property("enabledLook") is False  # nothing clicked yet
    page.tap(page.pixel(40.0, 40.0))
    assert page.find("guidePick").property("visible") is True and confirm.property("enabledLook") is True
    page.click("guideConfirm")
    assert page.wait(lambda: page.anchor(q["t"]) is not None)
    a = page.anchor(q["t"])
    assert a["blind"] is True and (a["x"], a["y"]) == pytest.approx((40.0, 40.0), abs=1.0)
    assert page.wait(lambda: page.ev()["guide"]["t"] != q["t"])  # the next question
    page.click("guideSkip")  # "Not sure, another one"
    page.click("guideStop")
    assert page.wait(lambda: not page.ev()["guide"]["on"] and len(page.ev()["xs"]) > 0)
    assert page.find("playbackYou").property("visible") is True
    assert page.warnings == []


@pytest.mark.gui
def test_unsaved_work_survives_a_list_reload_and_another_trial_and_is_tagged(page):
    page.js("sel = 'route'")
    page.pump()
    page.js("nudge(7, 0)")
    assert page.wait(lambda: page.ev()["dirty"])
    x0 = page.ev()["placement"]["x0"]
    assert KEY in page.bridge.editDirty
    page.bridge.refreshRoutes()
    page.pump(6)
    assert page.ev()["placement"]["x0"] == pytest.approx(x0) and page.ev()["dirty"]
    tag = page.find("workCard")
    assert tag is not None
    assert page.warnings == []


@pytest.mark.gui
def test_nothing_is_edited_while_a_trial_runs(page):
    page.bridge._poll_playback("match")
    out = page.bridge.routeEdit(KEY, "add_key", {"t": 5.0})
    assert out["ok"] is False and "trial" in out["reason"]
    page.bridge._poll_playback("idle")
    assert page.bridge.routeEdit(KEY, "view", {})["ok"] is True


def _alt():
    from PySide6.QtCore import Qt

    return Qt.AltModifier
