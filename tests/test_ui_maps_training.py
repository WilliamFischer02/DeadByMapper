"""Maps page: the training bar is readable at a glance (bar + percent per map), an untouched map says
"0 %", the status pill gives way where a row is short (the map's own panel always has it), and the
list can be ordered best trained first (docs/UI_DESIGN.md "Map training")."""

from __future__ import annotations

import os
import time

import pytest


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


def _wait(qapp, bridge, cond, seconds: float = 15.0) -> None:
    """Until ``cond()`` holds: a resize needs as long as a busy machine takes (CLAUDE.md, GUI tests)."""
    end = time.monotonic() + seconds
    while not cond() and time.monotonic() < end:
        _pump(qapp, bridge, 0.05)
    assert cond()


@pytest.fixture
def maps_page(qt, monkeypatch, tmp_path):
    from PySide6.QtCore import QObject, QUrl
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
    dash.setProperty("page", "maps")
    page = dash.findChild(QObject, "mapsPage")
    try:
        yield qt, bridge, dash, page, warnings
    finally:
        for w in list(qt.topLevelWindows()):
            w.hide()
        del engine
        _pump(qt)
        app.stop()


def _items(item):
    """Every item under `item` in the visual tree (ListView delegates have no QObject parent)."""
    for c in item.childItems():
        yield c
        yield from _items(c)


def _visible_rows(page, name: str) -> list:
    from PySide6.QtCore import QObject

    lst = page.findChild(QObject, "mapsList")
    return [o for o in _items(lst) if o.objectName() == name and o.isVisible()]


def _pct(bar) -> str:
    return next(o for o in _items(bar) if o.objectName() == "trainingPct").property("text")


@pytest.mark.gui
def test_an_untouched_map_reads_0_percent_with_a_real_bar(maps_page):
    from PySide6.QtCore import QObject

    qapp, bridge, dash, page, warnings = maps_page
    dash.resize(1366, 768)
    # the list shows a training bar per map
    _wait(qapp, bridge, lambda: (r := _visible_rows(page, "rowTraining")) and all(b.property("barW") == 120 for b in r))
    bars = _visible_rows(page, "rowTraining")
    for b in bars:
        assert b.property("barW") == 120 and b.property("barH") >= 6
        assert _pct(b) == "0 %"
    panel = page.findChild(QObject, "mapTrainingBar")
    _wait(qapp, bridge, lambda: panel.property("stage") in ("No data", "Outline only"))  # never played
    assert _pct(panel) == "0 %"
    assert warnings == []


@pytest.mark.gui
def test_the_status_pill_gives_way_on_short_rows_and_stays_on_the_panel(maps_page):
    qapp, bridge, dash, page, _w = maps_page
    dash.resize(1366, 768)  # list beside the diagram: a row has room for name + bar + percent only
    _wait(qapp, bridge, lambda: _visible_rows(page, "rowTraining") and not _visible_rows(page, "rowStatus"))
    from PySide6.QtCore import QObject

    panel_status = page.findChild(QObject, "mapStatus")
    _wait(qapp, bridge, lambda: panel_status.property("visible") and panel_status.property("status") != "")
    assert _visible_rows(page, "rowTraining") and not _visible_rows(page, "rowStatus")  # still, with the panel there
    dash.resize(800, 600)  # the list on its own, full width: the pill comes back
    _wait(qapp, bridge, lambda: _visible_rows(page, "rowStatus"))
    # Narrow rows keep a (shorter, thinner) bar and the percent. 420 px, not the window's minimum of 480: there the
    # bar is within a few px of full, and whether it is 116 or 120 follows the font's width for the percent (62 px on
    # Windows, 43 on Linux CI, where "< 120 at 480" failed). The rule itself holds at any font: what is in the row fits.
    dash.resize(420, 600)

    def shortened() -> bool:
        rows = _visible_rows(page, "rowTraining")
        return bool(rows) and all(40 <= b.property("barW") < 120 for b in rows)

    _wait(qapp, bridge, shortened)
    for b in _visible_rows(page, "rowTraining"):
        assert _pct(b) == "0 %" and 40 <= b.property("barW") < 120
        # the name's minimum, the bar and the percent with their gaps (MapsPage.qml ``room``)
        assert 12 + 130 + 8 + b.property("barW") + 8 + b.property("pctW") + 12 <= b.parentItem().width()


@pytest.mark.gui
def test_best_trained_first_orders_by_score_then_name(maps_page):
    qapp, bridge, dash, page, warnings = maps_page
    rows = [
        {"header": True, "label": "Realm A", "name": "", "status": ""},
        {"header": False, "label": "", "id": "a.low", "name": "Low", "status": "partial", "train": {"score": 0.1}},
        {"header": False, "label": "", "id": "a.none", "name": "Alpha", "status": "stub", "train": {}},
        {"header": True, "label": "Realm B", "name": "", "status": ""},
        {"header": False, "label": "", "id": "b.high", "name": "High", "status": "partial", "train": {"score": 0.4}},
        {"header": False, "label": "", "id": "b.none", "name": "Beta", "status": "stub", "train": {"score": 0}},
    ]
    page.setProperty("libRows", rows)
    page.setProperty("order", 1)
    _pump(qapp, None, 0.2)
    got = page.property("rows")
    got = got.toVariant() if hasattr(got, "toVariant") else got
    assert [r["name"] for r in got] == ["High", "Low", "Alpha", "Beta"]
    page.setProperty("order", 0)
    _pump(qapp, None, 0.2)
    got = page.property("rows")
    got = got.toVariant() if hasattr(got, "toVariant") else got
    assert len(got) == 6 and got[0]["header"]
    assert warnings == []
