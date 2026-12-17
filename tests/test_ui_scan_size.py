"""The owner's dashboard sits on a 1024 x 768 side screen at 1024 x 697: in a trial with the live scan on, the scan is
the page - at least 420 px of view, all of it visible without scrolling (docs/UI_DESIGN.md "Live scan")."""

from __future__ import annotations

import time

import pytest

from test_ui_smoke import _load, qt  # noqa: F401 - the fixture

pytestmark = pytest.mark.gui


def _find(item, name):
    if item.objectName() == name:
        return item
    for c in item.childItems():
        got = _find(c, name)
        if got is not None:
            return got
    return None


def test_the_scan_is_the_page_in_a_trial_down_to_the_owners_side_screen(qt):  # noqa: F811
    from PySide6.QtCore import QObject

    from deadbymapper.app import App
    from deadbymapper.config.settings import Settings
    from deadbymapper.ui.bridge import AppBridge

    app = App("demo", Settings())  # the demo plays a trial
    app.start()
    try:
        time.sleep(1.0)
        bridge = AppBridge(app)
        engine, warnings = _load(bridge)

        def pump(n=10):
            for _ in range(n):
                qt.processEvents()
                bridge.refresh()
                time.sleep(0.03)

        pump(20)
        assert bridge.mode == "match" and bridge.scanSwitch == "on"
        dash = next(w for w in qt.topLevelWindows() if w.title() == "DeadByMapper")
        for (w, h), least in (((1024, 697), 420), ((1400, 900), 600), ((2560, 1600), 1000)):
            dash.resize(w, h)
            pump(12)
            frame = _find(dash.contentItem(), "scanFrame")
            assert frame is not None and frame.property("visible") is True
            top = frame.mapToItem(dash.contentItem(), 0, 0).y()
            fh = float(frame.property("height"))
            assert fh >= least, (w, h, fh)
            assert top + fh <= h, (w, h, top, fh)  # all of it on screen, no scrolling
        assert isinstance(frame, QObject)
        assert warnings == []
        del engine
        del bridge
    finally:
        app.stop()
