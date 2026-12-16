"""Small windows (docs/UI_DESIGN.md "Small windows"): the owner keeps the dashboard on a small side screen.

Every page must be usable from 640 x 400 logical px up (and readable at 480 x 800): the rail collapses,
columns stack, the page scrolls, nothing overlaps, nothing is cut off, no control is out of reach. The
layout audit (ui/layout_audit.py) walks the rendered item tree and fails on any of that; these tests run
it on every page at the target sizes, every screenful of a page that scrolls, and prove that the audit
itself catches what it claims to (an audit that finds nothing proves nothing).
"""

from __future__ import annotations

import os
import time

import pytest

from deadbymapper.ui.dashboard_window import fit_rect
from deadbymapper.ui.pane_window import Rect, screen_of

SIDE = Rect(1920, 0, 800, 560)  # a small side screen right of the main one (its available area)
MAIN = Rect(0, 0, 1920, 1032)


def _inside(r: Rect, s: Rect) -> bool:
    return s.x <= r.x and s.y <= r.y and r.x + r.w <= s.x + s.w and r.y + r.h <= s.y + s.h


# ------------------------------------------------------------------------------------------ pure
def test_a_window_that_fits_is_left_exactly_where_the_player_put_it():
    r = Rect(1950, 20, 700, 500)
    assert fit_rect(r, SIDE, 480, 400) == r


def test_a_window_larger_than_its_screen_is_shrunk_onto_it():
    r = fit_rect(Rect(1920, 0, 1080, 720), SIDE, 480, 400)  # the default size on the side screen
    assert _inside(r, SIDE) and r.w <= 800 and r.h <= 560


def test_a_window_on_a_screen_that_is_gone_comes_back_whole():
    lost = Rect(3000, 200, 1080, 720)  # it was on a third screen
    target = fit_rect(lost, screen_of(lost, [MAIN, SIDE]), 480, 400)
    assert _inside(target, MAIN)  # on none: the primary
    partly = Rect(1700, 300, 600, 500)  # mostly on the side screen, partly off its bottom-left
    t2 = fit_rect(partly, screen_of(partly, [MAIN, SIDE]), 480, 400)
    assert any(_inside(t2, s) for s in (MAIN, SIDE))


def test_never_below_the_minimum_even_on_a_tiny_screen():
    r = fit_rect(Rect(0, 0, 1080, 720), Rect(0, 0, 400, 300), 480, 400)
    assert (r.w, r.h) == (480, 400) and (r.x, r.y) == (0, 0)  # the title bar corner stays on the screen


def test_breakpoints_live_in_the_theme_and_the_window_goes_down_to_480_x_400():
    from deadbymapper.ui.theme import theme

    tokens = theme()

    for k in ("dashMinW", "dashMinH", "bpRailCompact", "bpShort", "bpTwoCol", "bpThreeCol", "bpWideRoutes"):
        assert isinstance(tokens[k], int), k
    assert tokens["dashMinW"] <= 480 and tokens["dashMinH"] <= 400
    assert tokens["bpTwoCol"] < tokens["bpThreeCol"]


# ------------------------------------------------------------------------------------------ GUI
@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


def _pump(qapp, bridge=None, seconds: float = 0.3) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        if bridge is not None:
            bridge.refresh()
        time.sleep(0.02)


@pytest.fixture
def dashboard(qt, monkeypatch, tmp_path):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    import deadbymapper.app as app_mod
    from deadbymapper.config.paths import qml_dir
    from deadbymapper.config.settings import Settings
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    monkeypatch.setenv("DBM_USER_DIR", str(tmp_path))
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    settings = Settings()
    settings.learn.auto_digest = False
    app = app_mod.App("live", settings)
    app.start()
    bridge = AppBridge(app)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    assert engine.rootObjects(), warnings
    dash = next(w for w in qt.topLevelWindows() if w.title() == "DeadByMapper")
    try:
        yield qt, bridge, dash, warnings
    finally:
        for w in list(qt.topLevelWindows()):
            w.hide()
        del engine
        _pump(qt)
        app.stop()


SIZES = ((640, 400), (480, 800), (800, 600), (1080, 720), (1366, 768))
PAGES = ("live", "routes", "learning", "calibrate", "maps")


@pytest.mark.gui
def test_every_page_at_every_size_passes_the_layout_audit(dashboard):
    from PySide6.QtCore import QObject

    from deadbymapper.ui.layout_audit import audit_window

    qapp, bridge, dash, warnings = dashboard
    assert dash.minimumWidth() <= 480 and dash.minimumHeight() <= 400
    problems: list[str] = []
    for w, h in SIZES:
        dash.resize(w, h)
        for page in PAGES:
            dash.setProperty("page", page)
            _pump(qapp, bridge, 0.25)
            ps = dash.findChild(QObject, f"{page}Page").findChild(QObject, "pageScroll")
            assert ps is not None, page  # every page scrolls when the window is short
            full, view = float(ps.property("contentHeight")), float(ps.property("height"))
            cy = 0.0
            while True:
                ps.setProperty("contentY", cy)
                _pump(qapp, None, 0.05)
                res = audit_window(dash)
                problems += [f"{page} {w}x{h} @{cy:.0f}: {p}" for p in res.problems]
                if cy + view >= full - 1:
                    break
                cy = min(full - view, cy + view * 0.9)
            ps.setProperty("contentY", 0.0)
    assert problems == [], "\n".join(problems)
    assert warnings == []


@pytest.mark.gui
def test_the_rail_collapses_and_the_footer_goes_on_a_short_window(dashboard):
    from PySide6.QtCore import QObject, QPointF

    qapp, bridge, dash, _w = dashboard
    rail = dash.findChild(QObject, "rail")
    dash.resize(1080, 720)
    _pump(qapp, bridge)
    wide = rail.property("width")
    dash.resize(640, 400)
    _pump(qapp, bridge)
    assert rail.property("width") < wide
    # every rail button is still on screen at the smallest height
    for name in ("navLive", "navRoutes", "navLearning", "navCalibrate", "navMaps", "navPane"):
        b = dash.findChild(QObject, name)
        p = b.mapToScene(QPointF(0, 0))
        assert p.y() >= 0 and p.y() + b.height() <= 400, name


@pytest.mark.gui
def test_the_pane_at_its_smallest_size_passes_the_audit(dashboard):
    from deadbymapper.ui.layout_audit import audit_window

    qapp, bridge, _dash, warnings = dashboard
    from deadbymapper.ui.pane_window import install_pane_window

    ctl = install_pane_window(qapp, bridge, bridge._app.settings.ui)
    bridge.setPaneMode("on")
    bridge.setPaneSize(270)
    _pump(qapp, bridge, 0.5)
    pane = next(w for w in qapp.topLevelWindows() if w.title() == "DeadByMapper - Minimap")
    res = audit_window(pane)
    del ctl
    assert res.problems == [] and warnings == []


@pytest.mark.gui
def test_the_audit_catches_overflow_overlap_and_controls_out_of_reach(qt):
    """The audit must FIND what it claims to: a text wider than its box, two texts on one another, a
    button partly outside the window, a card on a card - and say nothing about an elided text."""
    from PySide6.QtCore import QByteArray, QUrl
    from PySide6.QtQml import QQmlComponent, QQmlEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.layout_audit import audit_window

    engine = QQmlEngine()
    from deadbymapper.ui.theme import theme

    engine.rootContext().setContextProperty("theme", theme())
    src = b"""
import QtQuick
import QtQuick.Window
import "components"
Window {
    width: 300; height: 200; visible: true; title: "audit probe"
    Text { objectName: "wide"; x: 10; y: 10; width: 40; text: "far too long for forty pixels" }
    Text { objectName: "elided"; x: 10; y: 40; width: 40; elide: Text.ElideRight; text: "far too long, but elided" }
    Text { x: 10; y: 70; text: "first text" }
    Text { x: 20; y: 72; text: "second text" }
    ActionButton { x: 250; y: 150; text: "Off the edge" }
    Card { x: 10; y: 110; width: 100; height: 60 }
    Card { x: 60; y: 130; width: 100; height: 60 }
}
"""
    comp = QQmlComponent(engine)
    comp.setData(QByteArray(src), QUrl.fromLocalFile(str(qml_dir() / "probe.qml")))
    win = comp.create()
    assert win is not None, comp.errorString()
    try:
        _pump(qt)
        res = audit_window(win)
        text = "\n".join(res.problems)
        assert "text wider than its box" in text and "far too long for forty" in text
        assert "elided" not in text.split("far too long for forty")[0]  # the elided one is no fault
        assert "overlap" in text and "first text" in text and "second text" in text
        assert "out of reach" in text and "ActionButton" in text
        assert text.count("Card") >= 2  # the two cards on one another
        assert any("far too long, but elided" in e for e in res.elided) or res.elided == []
    finally:
        win.hide()
        win.deleteLater()
        _pump(qt)
