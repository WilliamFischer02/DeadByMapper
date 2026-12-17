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


def _write_turn_late(store) -> None:
    """Two generators (10 s, 34 s) and a second turn AFTER the carry: 45 degrees left at 50-51 s (the trial's turn scale
    then bends the second piece too)."""
    from deadbymapper.localization.track import TrackSamples
    from test_ui_move_generators import _two_generators

    item = _two_generators()
    sm = TrackSamples.from_json(item["samples"])
    t = np.asarray(sm.t_ms)
    yaw = np.asarray(sm.yaw).copy()
    yaw = np.where(t < 50_000, yaw, np.where(t < 51_000, 900 - (t - 50_000) * 450 // 1000, 450)).astype(np.int64)
    item["samples"] = TrackSamples(t, yaw, np.asarray(sm.keys)).to_json()
    store.write_evidence("trial_tracks", SID, 3, [item])
    store.write_evidence("trial_timeline", SID, 3, [{"kind": "state", "t_ns": 1, "state": "in_match", "conf": 0.9}])


class Page:
    """The dashboard on the Routes page, with the helpers every gesture test needs."""

    def __init__(
        self, qt, live, *, video: bool = False, two_gens: bool = False, turn_late: bool = False,  # noqa: F811
        placed=(30.0, 90.0, 0.0, 0.4), wait_placer: bool = True,
    ):  # fmt: skip
        from PySide6.QtCore import QObject, QUrl
        from PySide6.QtQml import QQmlApplicationEngine

        from deadbymapper.config.paths import qml_dir, recordings_dir
        from deadbymapper.learning.placement import place_trial
        from deadbymapper.ui.bridge import AppBridge
        from deadbymapper.ui.theme import theme

        if turn_late:
            _write_turn_late(live.knowledge)
        elif two_gens:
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
        from PySide6.QtCore import qInstallMessageHandler

        def _messages(mode, ctx, msg):  # binding loops do not come through engine.warnings
            if "Binding loop" in msg or "binding loop" in msg:
                self.warnings.append(msg)

        self._old_handler = qInstallMessageHandler(_messages)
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
        if wait_placer:  # the automatic placement takes 0.5-3 s: a gesture test waits for it, never races it
            assert self.wait(lambda: self.sess() is not None and not self.sess().looking, 15.0)
            self.pump(2)

    def sess(self):
        return self.bridge._editors.get(KEY)

    def close(self):
        from PySide6.QtCore import qInstallMessageHandler

        qInstallMessageHandler(self._old_handler)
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
    assert a["miss"] < 0.5 and a["source"] == "draft" and a["draft"]  # where the PROGRAM drew it: not their word yet
    assert page.find("confirmKeyframe").property("visible") is True
    assert "Drag it to where you were" in page.find("inspectorTitle").property("text")
    base = page.ev()["placement"]
    per_px = 1.0 / page.canvas.property("s")
    # away from the outer wall: QTest moves carry no Alt, and the snap radius is 10 px (7 m on this small map)
    page.drag(page.pixel(a["x"], a["y"]), page.pixel(a["x"] + 8.0, a["y"] - 6.0), mods=_alt())
    b = page.anchor(5.0)
    assert (b["x"], b["y"]) == pytest.approx((a["x"] + 8.0, a["y"] - 6.0), abs=2 * per_px)
    assert b["source"] == "player" and page.find("confirmKeyframe").property("visible") is False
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
    # the real asker asks about generators too: an answer there is an object, not drawn as a keyframe while blind
    assert page.wait(lambda: page.sess()._anchor(page.sess().state, round(q["t"], 2)) is not None)
    a = page.sess()._anchor(page.sess().state, round(q["t"], 2))
    assert a.blind is True and a.source == "player" and (a.x, a.y) == pytest.approx((40.0, 40.0), abs=1.0)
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
def test_closing_with_an_unsaved_route_asks_once_and_a_request_to_quit_keeps_it_as_a_draft(page):
    """The X asks "Save 1 changed route?" in the page's own style; quit.request / the recorder never wait: the edit
    is kept as a draft and offered again at the next start."""
    from deadbymapper.config.paths import user_dir
    from deadbymapper.ui.route_editor import DRAFTS_FILE, read_drafts

    ended = []
    page.bridge._end_app = lambda: ended.append(1)
    page.js("sel = 'route'")
    page.pump()
    page.js("nudge(7, 0)")
    assert page.wait(lambda: page.ev()["dirty"])
    x0 = page.ev()["placement"]["x0"]
    page.bridge.requestQuit()
    assert page.bridge.quitAsk == 1 and not ended
    bar = page.find("quitQuestion")
    assert page.wait(lambda: bar.property("visible") is True)
    page.bridge.answerQuit("keep")
    assert page.bridge.quitAsk == 0 and not ended and page.ev()["dirty"]
    page.bridge.quitNow()  # the quit.request file / the recorder's hand-over: no question
    assert ended == [1] and KEY in read_drafts(user_dir())
    # the next start: the draft comes back, unsaved, with words, and the list tags it until then
    item = next(r for r in page.bridge.routes["items"] if r["key"] == KEY)
    page.bridge._editors.clear()
    page.bridge._drafts = read_drafts(user_dir())
    assert KEY in page.bridge.editDirty
    ev = page.bridge.routeEdit(KEY, "open", item)
    assert ev["dirty"] and ev["placement"]["x0"] == pytest.approx(x0, abs=0.01)
    assert ev["message"].startswith("Your unsaved changes from last time")
    page.bridge.saveRoute(KEY)  # saved: the draft is gone from the disk once place_trial has returned
    assert page.wait(lambda: not (user_dir() / DRAFTS_FILE).exists() and not page.bridge._saving)
    assert page.warnings == []


@pytest.mark.gui
def test_a_trial_nobody_placed_offers_help_first_and_save_is_bright_only_with_a_change(qt, live):  # noqa: F811
    page = Page(qt, live, placed=None)
    try:
        top, bottom, save = page.find("helpMePlaceTop"), page.find("helpMePlace"), page.find("placeRoute")
        assert page.wait(lambda: top.property("visible") is True)
        assert top.property("primary") is True and bottom.property("visible") is False
        assert save.property("primary") is False
        ev = page.ev()
        assert ev["issues"] == [] and ev["guessLine"].startswith("A guess.")
        assert all(lk["label"].endswith(" s") for lk in ev["links"])  # no metres between pieces nobody placed
        page.bridge.seekPlayback(5.0)
        assert page.wait(lambda: abs(page.bridge.playPos - 5.0) < 0.01)
        page.click("iWasHere")
        assert page.wait(lambda: page.ev()["dirty"])
        assert page.wait(lambda: save.property("primary") is True and top.property("visible") is False)
        assert page.warnings == []
    finally:
        page.close()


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


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"video": True}], indirect=True)
def test_the_video_fits_its_box_without_a_binding_loop(page):
    """The installed build logged a binding loop on TrialPlayback's fitW (the Image's implicit size fed its width)."""
    frame = page.find("playbackFrame")
    page.bridge.seekPlayback(3.0)
    assert page.wait(lambda: page.bridge.playFrame > 0 and frame.property("visible"))
    for w, h in ((1280, 800), (900, 600), (1600, 1000), (1000, 700)):
        page.dash.resize(w, h)
        page.pump(6)
        assert frame.property("width") > 0
    assert page.warnings == []


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"turn_late": True}], indirect=True)
def test_a_drop_never_moves_a_piece_that_was_not_touched_and_has_two_keyframes(page):
    """Pieces: 0-40 s and 45-60 s (carried 40-45 s, a turn after it). Two keyframes hold the second piece; a generator
    of the first is dragged 16 m: no point after the carry moves by more than 1 m (0.43 m). Asked as an xfail until the
    solver is local; it passes here since the page stopped resizing a saved route on open (1.06 m before: the size
    followed the moved generator and moved every piece). On Coal Tower 2026-12-15_221311 the solver still moves an
    untouched stretch by 10 m with holds alone (idempotence, lane solver)."""
    for t in (54.0, 59.0):  # both late in the piece: its start (45-54 s) is held by nothing but the solve
        assert page.bridge.routeEdit(KEY, "add_key", {"t": t})["ok"] is True
    path = page.bridge.playback["path"]
    after = [k for k, p in enumerate(path) if p["t"] >= 45.5]
    before = page.ev()
    gen = next(o for o in before["objects"] if o["kind"] == "generator" and min(o["visits"]) < 30.0)
    page.drag(page.pixel(gen["x"], gen["y"]), page.pixel(gen["x"] + 15.0, gen["y"] + 5.0), steps=8, mods=_alt())
    ev = page.ev()
    assert ev["undoWords"].startswith("Undo: move")
    moved = max(math.dist((before["xs"][k], before["ys"][k]), (ev["xs"][k], ev["ys"][k])) for k in after)
    assert moved <= 1.0, f"the untouched piece moved {moved:.2f} m"
    assert page.warnings == []


def _slow_placer(monkeypatch, gate):
    """Lane placer's propose() as slow as it really is (0.5-3 s): it answers only when ``gate`` is set."""
    from deadbymapper.localization.route_edit import Proposal, RouteEdit
    from deadbymapper.ui import route_editor as red

    def slow(inp, mp, learned, exclude=None, *, strict=False):
        assert gate.wait(20.0)
        return (Proposal(RouteEdit(70.0, 30.0, 90.0, 0.4), 0.85), Proposal(RouteEdit(20.0, 20.0, 0.0, 0.4), 0.1))

    monkeypatch.setattr(red, "placer_proposals", slow)


@pytest.mark.gui
def test_a_late_placement_never_moves_the_route_under_a_press_even_mid_drag(qt, live, monkeypatch):  # noqa: F811
    """The race the placer merge exposed: a generator is being dragged when the automatic placement lands. It only
    fills the guess cards; the drop lands where the mouse let go and the route did not jump."""
    import threading

    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    gate = threading.Event()
    _slow_placer(monkeypatch, gate)
    page = Page(qt, live, two_gens=True, placed=None, wait_placer=False)
    try:
        assert page.sess().looking and page.find("lookingForPlacement").property("visible") is True
        assert page.find("placementSummary").property("text") == "Looking for the best placement\u2026"
        opened = page.ev()["placement"]
        g = next(o for o in page.ev()["objects"] if 34.0 in o["visits"])
        a, b = page.pixel(g["x"], g["y"]), page.pixel(g["x"] + 9.0, g["y"] + 12.0)
        QTest.mousePress(page.dash, Qt.LeftButton, Qt.NoModifier, a)
        for k in range(1, 4):
            QTest.mouseMove(page.dash, QPoint(a.x() + (b.x() - a.x()) * k // 6, a.y() + (b.y() - a.y()) * k // 6))
            page.pump(1)
        gate.set()  # the placement lands in the middle of the drag
        assert page.wait(lambda: not page.sess().looking and len(page.ev()["proposals"]) == 2)
        for k in range(4, 7):
            QTest.mouseMove(page.dash, QPoint(a.x() + (b.x() - a.x()) * k // 6, a.y() + (b.y() - a.y()) * k // 6))
            page.pump(1)
        QTest.mouseRelease(page.dash, Qt.LeftButton, Qt.NoModifier, b)
        page.pump(3)
        ev = page.ev()
        per_px = 1.0 / page.canvas.property("s")
        put = next(o for o in ev["objects"] if 34.0 in o["visits"])
        assert (put["x"], put["y"]) == pytest.approx((g["x"] + 9.0, g["y"] + 12.0), abs=2 * per_px)
        assert ev["placement"] == opened and ev["origin"] != "proposal" and ev["fitSeq"] == 0
        assert ev["undoWords"] == "Undo: move the generator" and ev["canSave"] is True
        assert page.warnings == []
    finally:
        gate.set()
        page.close()


@pytest.mark.gui
def test_an_untouched_route_takes_the_late_placement_with_nothing_to_undo_and_save_waits(qt, live, monkeypatch):  # noqa: F811
    import threading

    gate = threading.Event()
    _slow_placer(monkeypatch, gate)
    page = Page(qt, live, placed=None, wait_placer=False)
    try:
        save = page.find("placeRoute")
        assert save.property("enabledLook") is False  # nothing of the player's yet
        gate.set()
        assert page.wait(lambda: page.ev()["origin"] == "proposal" and not page.sess().looking)
        page.pump(2)
        ev = page.ev()
        assert ev["placement"]["x0"] == 70.0 and ev["fitSeq"] == 1 and page.canvas.property("userZoom") == 1
        assert not ev["canUndo"] and page.sess().undo_stack == []
        assert ev["proposals"][0]["word"] == "a guess"  # 0.85: right about half the time - never "likely"
        # our own guess is not saved with one click: "This is right" first
        assert save.property("enabledLook") is False and page.find("acceptGuess").property("visible") is True
        page.bridge.saveRoute(KEY)
        page.pump(2)
        assert page.bridge.routes["items"][0]["state"] != "placed" and "This is right" in page.ev()["message"]
        page.click("acceptGuess")
        assert page.wait(lambda: save.property("enabledLook") is True)
        assert page.find("acceptGuess").property("visible") is False
        assert page.warnings == []
    finally:
        gate.set()
        page.close()


@pytest.mark.gui
def test_on_the_real_placer_two_keyframes_put_the_piece_where_they_say(qt, live):  # noqa: F811
    """The real route_autoplace guess lands on a trial nobody placed; two keyframes dragged to known places (the guess's
    first piece turned 8 degrees and moved 5 m towards the middle) put that piece there - the guess's own points never
    argue with them."""
    page = Page(qt, live, placed=None)
    try:
        assert page.ev()["origin"] == "proposal"
        path_t = np.array([p["t"] for p in page.bridge.playback["path"]])
        ev = page.ev()
        before = np.array([ev["xs"], ev["ys"]]).T
        piece = path_t < 39.5
        mid = before[piece].mean(axis=0)
        c = np.array([page.canvas.property("mapW"), page.canvas.property("mapH")], float) / 2.0
        off = (c - mid) / max(float(np.hypot(*(c - mid))), 1e-6) * 5.0
        r = math.radians(8.0)
        rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        truth = (before - mid) @ rot.T + mid + off  # a rigid pose the guess did not have
        for t in (5.0, 35.0):
            page.bridge.seekPlayback(t)
            assert page.wait(lambda t=t: abs(page.bridge.playPos - t) < 0.01)
            page.click("iWasHere")
            assert page.wait(lambda t=t: page.anchor(t) is not None)
            a = page.anchor(t)
            gx, gy = (float(np.interp(t, path_t, truth[:, k])) for k in (0, 1))
            page.drag(page.pixel(a["x"], a["y"]), page.pixel(gx, gy), mods=_alt())
            b = page.anchor(t)
            assert math.dist((b["x"], b["y"]), (gx, gy)) < 1.0
        ev = page.ev()
        after = np.array([ev["xs"], ev["ys"]]).T
        err = np.hypot(*(after[piece] - truth[piece]).T)
        assert float(np.median(err)) < 1.0, float(np.median(err))
        assert page.warnings == []
    finally:
        page.close()


def _nudged(page):
    page.js("sel = 'route'")
    page.pump()
    page.js("nudge(7, 0)")
    assert page.wait(lambda: page.ev()["dirty"])
    return page.ev()["placement"]["x0"]


@pytest.mark.gui
def test_save_and_quit_during_a_trial_keeps_everything_as_a_draft(page):
    """Review 13: Save in the quit question while a trial ran returned early (no editing in a trial), then the drafts
    were cleared and the app ended: the work was gone. Nothing is saved in a trial; all of it stays a draft."""
    from deadbymapper.config.paths import user_dir
    from deadbymapper.ui.route_editor import read_drafts

    ended = []
    page.bridge._end_app = lambda: ended.append(1)
    x0 = _nudged(page)
    page.bridge._poll_playback("match")
    page.bridge.requestQuit()
    page.bridge.answerQuit("save")
    assert ended == [1]
    drafts = read_drafts(user_dir())
    assert drafts[KEY]["x0"] == pytest.approx(x0, abs=0.01)
    assert page.warnings == []


@pytest.mark.gui
def test_a_save_that_fails_keeps_the_work_unsaved_and_on_disk_also_when_quitting(page, monkeypatch):
    from deadbymapper.config.paths import user_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.route_editor import read_drafts

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(placement, "place_trial", broken)
    x0 = _nudged(page)
    page.bridge.saveRoute(KEY)
    assert page.wait(lambda: not page.bridge._saving)
    ev = page.ev()
    assert ev["dirty"] and ev["message"].startswith("Could not save that placement")
    assert read_drafts(user_dir())[KEY]["x0"] == pytest.approx(x0, abs=0.01)
    # the quit question's Save fails too: the app ends, the draft stays for the next start
    ended = []
    page.bridge._end_app = lambda: ended.append(1)
    page.bridge.requestQuit()
    page.bridge.answerQuit("save")
    assert page.wait(lambda: ended == [1])
    assert read_drafts(user_dir())[KEY]["x0"] == pytest.approx(x0, abs=0.01)
    assert page.warnings == []


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"video": True}], indirect=True)
def test_help_asks_again_in_a_new_session_of_the_same_route(page):
    """Review 13: the asker's bookkeeping was per route while the question numbers restart per session - open A, Help,
    Stop, open B, open A again, Help: it waited for ever."""
    page.click("helpMePlace")
    assert page.wait(lambda: page.ev()["guide"]["t"] >= 0, 10.0)
    page.click("guideStop")
    assert page.wait(lambda: not page.ev()["guide"]["on"])
    item = next(r for r in page.bridge.routes["items"] if r["key"] == KEY)
    page.bridge._editors.clear()  # another route was opened: this one's session is gone
    page.bridge.routeEdit(KEY, "open", item)
    assert page.wait(lambda: page.sess() is not None and not page.sess().looking, 15.0)
    page.click("helpMePlace")
    assert page.wait(lambda: page.ev()["guide"]["t"] >= 0, 10.0)
    assert page.warnings == []


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"video": True}], indirect=True)
def test_an_asker_that_fails_says_so_on_the_page(page, monkeypatch):
    from deadbymapper.localization import route_autoplace

    def boom(*a, **k):
        raise RuntimeError("asker broke")

    monkeypatch.setattr(route_autoplace, "ask_next", boom)
    page.click("helpMePlace")
    assert page.wait(lambda: page.ev()["message"].startswith("Help could not choose"), 10.0)
    assert page.ev()["guide"]["t"] >= 0  # and it still asks, in the page's own order
    assert page.warnings == []


def _short_side(item) -> float:
    return min(float(item.property("width")), float(item.property("height")))


def _overflow(page, root_name: str) -> list[str]:
    """Visible items under `root_name` that reach past its right edge (a chip cut off at the column's border)."""
    from PySide6.QtCore import QPointF

    page.dash.grabWindow()  # a Flow lays out in the polish before a frame: draw one
    root = page.find(root_name)
    rw = float(root.property("width"))
    out, todo = [], list(root.childItems())
    while todo:
        it = todo.pop()
        if not it.isVisible() or it.width() <= 0:
            continue
        right = it.mapToItem(root, QPointF(it.width(), 0)).x()
        if right > rw + 0.5 and it.metaObject().className().split("_")[0] not in ("Repeater", "Flickable"):
            out.append(f"{it.metaObject().className()} {it.objectName()!r} right {right:.0f} > {rw:.0f}")
        todo.extend(it.childItems())
    return out


@pytest.mark.gui
@pytest.mark.parametrize("page", [{"video": True}], indirect=True)
def test_the_map_is_the_big_thing_while_a_route_is_edited_down_to_the_owners_side_screen(page):
    """The owner's dashboard sits on a 1024 x 768 side screen at 1024 x 697 (lead, 2026-12-16): there the map draws at
    least 440 px on its shorter side while a route is edited, at 1080 x 720 too, 600 at 1400 x 900. The picture is one
    click from large, the guided mode gives both alike, and nothing the selection offers runs out of its column."""
    page.bridge.seekPlayback(20.0)
    page.bridge.routeEdit(KEY, "add_key", {"t": 20.0})
    page.pump(4)
    page.placer.setProperty("sel", "anchor:20.0")
    routes = page.find("routesPage")
    video = page.find("trialPlayback")
    for (w, h), least in (((1024, 697), 440), ((1080, 720), 440), ((1400, 900), 600), ((2560, 1600), 600)):
        page.dash.resize(w, h)
        assert page.wait(lambda w=w, h=h: page.dash.width() == w and page.dash.height() == h)
        page.pump(6)
        assert page.placer.property("selAnchor") is not None
        assert _short_side(page.canvas) >= least, (w, h, page.canvas.width(), page.canvas.height())
        assert _overflow(page, "routeInspector") == [], (w, h, _overflow(page, "routeInspector"))
        assert _overflow(page, "proposals") == [], (w, h)
        # one click: the picture takes the wide column, the map the narrow one; again: back
        map_big, pic_small = _short_side(page.canvas), float(video.property("width"))
        page.click("swapPicture")
        page.pump(4)
        assert float(video.property("width")) > pic_small and _short_side(page.canvas) < map_big, (w, h)
        page.click("swapPicture")
        page.pump(4)
        assert _short_side(page.canvas) == map_big
    assert routes.property("bigPicture") is False
    # the guided mode: the picture to recognise and the map to click, side by side alike
    page.dash.resize(1024, 697)
    page.pump(4)
    page.bridge.routeEdit(KEY, "guide_start", {})
    assert page.wait(lambda: page.find("routeGuide").property("visible"), 8.0)
    page.pump(6)
    vw, mw = float(video.property("width")), float(page.placer.property("width"))
    assert abs(vw - mw) <= 2 and _short_side(page.canvas) >= 400, (vw, mw, page.canvas.height())
    assert page.warnings == []
