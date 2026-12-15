"""Overlay size (settings.ui.pane_size): the owner's "I want to be able to adjust the size of the
minimap / overlay". Five quarter steps (0.75x - 1.75x of 380 x 452, 360 = the default), set on the
dashboard, applied live, saved by the app; the pane keeps its anchored corner and never leaves any of
itself off the screen. The window form keeps its own geometry."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from deadbymapper.ui.pane_window import (
    OVERLAY_MARGIN_X,
    OVERLAY_MARGIN_Y,
    PANE_SIZE_STEPS,
    Rect,
    clamp_into,
    fit_pane_size,
    pane_dims,
    resized_rect,
    restore_rect,
    snap_pane_size,
)

FHD = Rect(0, 0, 1920, 1032)  # 1080p minus the taskbar
FHD_200 = Rect(0, 0, 960, 516)  # the same screen at 200 %


def _inside(r: Rect, s: Rect) -> bool:
    return s.x <= r.x and s.y <= r.y and r.x + r.w <= s.x + s.w and r.y + r.h <= s.y + s.h


# ------------------------------------------------------------------------------------------ pure
def test_sizes_snap_to_five_steps_and_land_on_the_grid():
    assert PANE_SIZE_STEPS[1] == 360 and pane_dims(360) == (380, 452)  # the default is the pane as it was
    assert snap_pane_size(100) == 270 and snap_pane_size(9999) == 630 and snap_pane_size(400) == 360
    assert snap_pane_size(float("nan")) == 360 and snap_pane_size("x") == 360 and snap_pane_size(None) == 360
    for s in PANE_SIZE_STEPS:
        w, h = pane_dims(s)
        assert w % 4 == 0 and h % 4 == 0  # whole device pixels at 100 / 125 / 150 / 200 %
    assert pane_dims(270)[0] < 300 and pane_dims(630)[1] > 760


def test_the_largest_step_that_fits_the_screen_is_used():
    assert fit_pane_size(630, FHD) == 630
    assert fit_pane_size(630, FHD_200) == 360  # 540 px high does not hold 1.25x
    assert fit_pane_size(270, FHD_200) == 270
    assert fit_pane_size(630, Rect(0, 0, 200, 200)) == 270  # nothing fits: the smallest, pushed on screen


def test_growing_keeps_the_anchored_corner_and_stays_on_the_screen():
    w0, h0 = pane_dims(360)
    default = Rect(FHD.w - w0 - OVERLAY_MARGIN_X, OVERLAY_MARGIN_Y, w0, h0)
    w, h = pane_dims(630)
    grown = resized_rect(default, w, h, FHD)
    assert grown.x + grown.w == default.x + default.w and grown.y == default.y  # top-right kept
    assert _inside(grown, FHD)
    left_low = Rect(30, 600, w0, h0)  # bottom-left quarter: the bottom-left corner is kept ...
    g2 = resized_rect(left_low, w, h, FHD)
    assert g2.x == 30 and _inside(g2, FHD)  # ... and pushed up where the screen ends
    shrunk = resized_rect(grown, *pane_dims(270), FHD)
    assert shrunk.x + shrunk.w == grown.x + grown.w and shrunk.y == grown.y
    assert clamp_into(Rect(1800, 900, w, h), FHD) == clamp_into(Rect(5000, 5000, w, h), FHD)


def test_a_restored_overlay_is_wholly_on_its_screen_at_every_size():
    for size in PANE_SIZE_STEPS:
        for spot in ((None, None), (1700, 900), (-50, -20), (10, 10)):
            ui = SimpleNamespace(pane_x=spot[0], pane_y=spot[1], pane_size=size)
            for screen in (FHD, FHD_200):
                r = restore_rect("overlay", ui, [screen])
                assert _inside(r, screen), (size, spot, screen, r)
                assert (r.w, r.h) == pane_dims(fit_pane_size(size, screen))
    ui = SimpleNamespace(pane_x=None, pane_y=None, pane_size=630)
    r = restore_rect("overlay", ui, [FHD])
    assert r.x + r.w == FHD.w - OVERLAY_MARGIN_X and r.y == OVERLAY_MARGIN_Y  # default spot: top-right


# ------------------------------------------------------------------------------------------ bridge / GUI
@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


@pytest.fixture
def live(monkeypatch):
    import deadbymapper.app as app_mod
    from deadbymapper.config.settings import Settings

    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = app_mod.App("live", Settings())
    app.start()
    yield app
    app.stop()


def _pump(qapp, bridge, n=3):
    for _ in range(n):
        qapp.processEvents()
        bridge.refresh()
        time.sleep(0.02)


def _wait(qapp, bridge, cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        _pump(qapp, bridge, 1)
        if cond():
            return True
    return False


def test_the_setter_snaps_applies_and_is_saved_by_the_app(qt, live):
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)
    try:
        assert bridge.paneSize == 360 and bridge.paneSizeSteps == list(PANE_SIZE_STEPS)
        seen = []
        bridge.paneSizeChanged.connect(lambda: seen.append(bridge.paneSize))
        bridge.setPaneSize(9000)
        assert bridge.paneSize == 630 and live.settings.ui.pane_size == 630
        bridge.setPaneSize(630)  # no change, no signal
        bridge.setPaneSize(280)
        assert seen == [630, 270]
        bridge.flush()
        assert load_settings().ui.pane_size == 270
    finally:
        bridge.flush()


@pytest.mark.gui
def test_the_overlay_follows_the_size_live_and_stays_on_the_screen(qt, live):
    from PySide6.QtCore import QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import PaneWindowController
    from deadbymapper.ui.theme import theme

    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    pane = [w for w in qt.topLevelWindows() if w.title() == "DeadByMapper - Minimap"][-1]
    try:
        ctl = PaneWindowController(pane, bridge, live.settings.ui, screens=lambda: [FHD])
        bridge.setPaneMode("on")
        bridge.setMapCallouts("clock")
        _pump(qt, bridge)
        g0 = pane.geometry()
        assert (g0.width(), g0.height()) == (380, 452) and pane.property("k") == 1
        right, top = g0.x() + g0.width(), g0.y()
        canvas = pane.findChild(QObject, "mapCanvas")
        for size, k in ((630, 1.75), (270, 0.75), (450, 1.25), (360, 1.0)):
            bridge.setPaneSize(size)
            w, h = pane_dims(size)
            assert _wait(qt, bridge, lambda w=w: pane.width() == w)
            g = pane.geometry()
            r = Rect(g.x(), g.y(), g.width(), g.height())
            assert (r.w, r.h) == (w, h) and _inside(r, FHD)
            assert (r.x + r.w, r.y) == (right, top)  # the top-right corner stays put
            assert pane.property("k") == k and canvas.property("k") == k
            assert canvas.property("small") is (size == 270)
            assert canvas.property("callouts") == ("off" if size == 270 else "clock")
        assert (live.settings.ui.pane_x, live.settings.ui.pane_y) == (None, None)  # the default spot stays default
        # a spot the player chose follows its corner and is remembered; the window form is left alone
        pane.setPosition(40, 500)
        _pump(qt, bridge)
        bridge.setPaneSize(630)
        assert _wait(qt, bridge, lambda: pane.width() == pane_dims(630)[0])
        g = pane.geometry()
        assert _inside(Rect(g.x(), g.y(), g.width(), g.height()), FHD) and g.x() == 40
        assert (live.settings.ui.pane_x, live.settings.ui.pane_y) == (g.x(), g.y())
        bridge.setPaneWindow("window")
        _pump(qt, bridge)
        before = pane.geometry()
        bridge.setPaneSize(270)
        _pump(qt, bridge)
        assert pane.geometry() == before and ctl.mode == "window"
        assert warnings == []
    finally:
        bridge.flush()
        del engine


_SCALE_PROBE = r"""
import os, sys, time
from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickWindow  # noqa: F401 - topLevelWindows() then returns QQuickWindow (grabWindow)
import deadbymapper.app as app_mod
from deadbymapper.config.paths import qml_dir
from deadbymapper.config.settings import Settings
from deadbymapper.ui.bridge import AppBridge
from deadbymapper.ui.pane_window import PaneWindowController, Rect
from deadbymapper.ui.theme import theme
qapp = QGuiApplication(sys.argv)
app_mod.App._build_live = lambda self: None
app = app_mod.App("live", Settings()); app.start()
bridge = AppBridge(app)
engine = QQmlApplicationEngine(); warnings = []
engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
engine.rootContext().setContextProperty("bridge", bridge)
engine.rootContext().setContextProperty("theme", theme())
engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
pane = [w for w in qapp.topLevelWindows() if w.title() == "DeadByMapper - Minimap"][-1]
ctl = PaneWindowController(pane, bridge, app.settings.ui, screens=lambda: [Rect(0, 0, 1920, 1032)])
bridge.setPaneMode("on"); bridge.setMapTiles(True)
for size in (270, 630, 270):
    bridge.setPaneSize(size)
    end = time.monotonic() + 1.0
    while time.monotonic() < end:
        qapp.processEvents(); bridge.refresh(); time.sleep(0.02)
    pane.grabWindow()
print("WARNINGS", len(warnings)); [print(w) for w in warnings]
bridge.flush(); del engine; app.stop()
"""


@pytest.mark.gui
@pytest.mark.parametrize("scale", ["1.5", "2"])
def test_smallest_and_largest_have_no_qml_warnings_at_150_and_200_percent(scale, tmp_path):
    env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        QT_QUICK_BACKEND="software",
        QT_SCALE_FACTOR=scale,
        DBM_USER_DIR=str(tmp_path / "user"),
        OMP_NUM_THREADS="2",
    )
    out = subprocess.run(
        [sys.executable, "-c", _SCALE_PROBE], env=env, capture_output=True, text=True, timeout=180, check=False
    )
    assert "WARNINGS 0" in out.stdout, out.stdout + out.stderr
