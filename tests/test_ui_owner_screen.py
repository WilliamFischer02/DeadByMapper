"""The UI pass of 2026-12-19 (m22/ui): the version on every page, and what the owner's own screens showed wrong.

The owner keeps the dashboard on a 1024 x 768 side screen (the window 1024 x 697) and plays with the minimap at
size S. Checked here: the version at the foot of the rail on every page (with the build commit when an exe has one,
the version alone from source, one spelling), the pane on a map WITHOUT a layout saying so while it is centred on
the player, the key strip measured at every size step, the Learning card's topic rows readable in a narrow card, and
the Maps page naming the map it draws. GUI tests wait for a RESULT, never a fixed number of pumps.
"""

from __future__ import annotations

import os
import time
from typing import Any

import pytest

# A map with status stub (no outline). The first choice, the RPD west wing, got its outline in the same round
# (m22/maps): ``_stub_trial`` checks the status, so the next map to get one fails with a reason.
STUB = "subdivisions.hartshorne_mall"


# ------------------------------------------------------------------------------------------ pure
def test_the_snapshot_carries_the_build_and_the_link_view_passes_it_on():
    from types import SimpleNamespace

    from deadbymapper.app import AppSnapshot
    from deadbymapper.ui.views.health import link_view

    assert AppSnapshot.__dataclass_fields__["build"].default == ""  # a new field with a default (core contract)
    snap = SimpleNamespace(
        window=None,
        game_running=False,
        platform=None,
        mode="live",
        display_mode="unknown",
        version="9.8.7",
        build="1a2b3c4",
    )
    view = link_view(snap)
    assert view["version"] == "9.8.7" and view["build"] == "1a2b3c4"
    del snap.build  # an older / hand-made snapshot without the field: no build, never an error
    assert link_view(snap)["build"] == ""


def test_the_map_data_chip_says_the_status_before_the_long_map_name():
    from types import SimpleNamespace

    from deadbymapper.ui.views.health import chips_view

    mp = SimpleNamespace(name="Raccoon City Police Station West Wing", status="stub")
    snap = SimpleNamespace(mode="live", health={}, match=SimpleNamespace(map=mp), game_running=False)
    chip = next(c for c in chips_view(snap) if c["key"] == "map")
    assert chip["detail"] == "No layout yet · Raccoon City Police Station West Wing"


# ------------------------------------------------------------------------------------------ GUI
@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


def _wait(qapp: Any, bridge: Any, cond: Any, timeout_s: float = 8.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        qapp.processEvents()
        bridge.refresh()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def ui(qt, monkeypatch, tmp_path):
    """The live app without sensors, its bridge and the QML of the real app (dashboard + minimap)."""
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    import deadbymapper.app as app_mod
    from deadbymapper.config.paths import qml_dir
    from deadbymapper.config.settings import Settings
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.pane_window import install_pane_window
    from deadbymapper.ui.theme import theme

    monkeypatch.setenv("DBM_USER_DIR", str(tmp_path))
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    settings = Settings()
    settings.learn.auto_digest = False
    app = app_mod.App("live", settings)
    app.digest.busy = lambda: True  # hold the digest: nothing here may be learned from
    app.start()
    bridge = AppBridge(app)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    assert engine.rootObjects(), warnings
    ctl = install_pane_window(qt, bridge, app.settings.ui)
    dash = next(w for w in qt.topLevelWindows() if w.title() == "DeadByMapper")
    try:
        yield qt, app, bridge, dash, warnings
    finally:
        del ctl
        for w in list(qt.topLevelWindows()):
            w.hide()
        del engine
        end = time.monotonic() + 0.2
        while time.monotonic() < end:
            qt.processEvents()
        app.stop()


def _pane(qapp: Any) -> Any:
    return next(w for w in qapp.topLevelWindows() if w.title() == "DeadByMapper - Minimap")


@pytest.mark.gui
def test_the_version_stands_at_the_foot_of_the_rail_on_every_page(ui):
    from PySide6.QtCore import QObject, QPointF

    from deadbymapper import __version__

    qapp, _app, bridge, dash, warnings = ui
    text = dash.findChild(QObject, "railVersionText")
    build = dash.findChild(QObject, "railBuildText")
    assert _wait(qapp, bridge, lambda: text.property("text") == "v" + __version__)
    assert build.property("visible") is False  # from source: the version only
    nav_pane = dash.findChild(QObject, "navPane")
    for w, h in ((1024, 697), (640, 400), (1600, 1000)):
        dash.resize(w, h)
        for page in ("live", "routes", "learning", "calibrate", "maps"):
            dash.setProperty("page", page)
            assert _wait(qapp, bridge, lambda: text.property("text") == "v" + __version__)
            top = text.mapToScene(QPointF(0, 0)).y()
            assert top >= 0 and top + text.property("height") <= h, (w, h, page)  # on screen, every page
            pane_bottom = nav_pane.mapToScene(QPointF(0, 0)).y() + nav_pane.property("height")
            assert pane_bottom <= top, (w, h)  # under the Minimap button, never on it
    # one spelling: the Live page's subtitle no longer repeats it
    dash.setProperty("page", "live")
    qapp.processEvents()
    subtitles = [
        o.property("text")
        for o in dash.findChildren(QObject)
        if o.metaObject().className() == "QQuickText" and "companion for Dead by Daylight" in str(o.property("text"))
    ]
    assert subtitles and all(__version__ not in s for s in subtitles)
    assert warnings == []


@pytest.mark.gui
def test_an_exe_shows_the_commit_it_was_built_from_under_the_version(ui, monkeypatch):
    from PySide6.QtCore import QObject

    from deadbymapper import buildinfo

    qapp, _app, bridge, dash, warnings = ui
    monkeypatch.setattr(buildinfo, "commit", lambda: "1a2b3c4")
    build = dash.findChild(QObject, "railBuildText")
    assert _wait(qapp, bridge, lambda: build.property("visible") is True and build.property("text") == "1a2b3c4")
    assert bridge.link["build"] == "1a2b3c4"
    assert warnings == []


def _stub_trial(app: Any, map_id: str = STUB) -> None:
    """A trial on a map without a layout, as the live localizer reports it: NO_MAP poses in the route frame.
    With another ``map_id``: the same trial on a map that has one (the pane's inset speaks for itself there)."""
    from deadbymapper.core.events import (
        MatchState,
        MatchStateChanged,
        PoseEstimate,
        PoseStatus,
        Role,
        UserMapOverride,
    )

    t = app.clock.now_ns()
    for st in (MatchState.MENU, MatchState.LOADING):
        t += 1_000_000
        app.bus.publish(MatchStateChanged(ts_ns=t, state=st))
    app.bus.publish(MatchStateChanged(ts_ns=t + 1_000_000, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    if map_id == STUB:
        assert app.registry.get(STUB).status == "stub", f"{STUB} has an outline now: pick another map without one"
    app.bus.publish(UserMapOverride(ts_ns=t + 2_000_000, map_id=map_id))
    for i in range(30):
        app.bus.publish(
            PoseEstimate(
                ts_ns=t + 3_000_000 + i * 100_000_000, status=PoseStatus.NO_MAP, x=0.0, y=-0.5 * i, relative=True
            )
        )


@pytest.mark.gui
def test_the_pane_says_why_there_is_no_map_on_a_map_without_a_layout(ui):
    """Three of the owner's six trials of 2026-12-18 were on maps with no outline: centred on the player ("around
    you", their setting) the pane showed a trail on an empty grid and nothing said why."""
    from PySide6.QtCore import QObject

    qapp, app, bridge, _dash, warnings = ui
    bridge.setPaneCenter("you")
    bridge.setPaneSize(270)  # the owner's size
    _stub_trial(app)
    pane = _pane(qapp)
    hint = pane.findChild(QObject, "paneHint")
    note = pane.findChild(QObject, "paneNoLayout")
    assert note is not None and hint is not None
    assert _wait(qapp, bridge, lambda: bridge.map.get("id") == STUB and bridge.aroundOn is True)
    assert _wait(qapp, bridge, lambda: note.property("visible") is True)
    assert note.property("text") == "· no map layout"
    assert _wait(qapp, bridge, lambda: "No layout for this map yet" in str(hint.property("text")))
    # the map view keeps its own words (breadcrumb), and the status-row note belongs to "around you" only
    bridge.setPaneCenter("map")
    assert _wait(qapp, bridge, lambda: bridge.aroundOn is False)
    assert _wait(qapp, bridge, lambda: note.property("visible") is False)
    assert warnings == []


@pytest.mark.gui
@pytest.mark.parametrize(
    "map_id",
    ["raccoon_city.raccoon_city_police_station_west_wing", "coldwind_farm.thompson_house"],
)
def test_the_pane_never_says_no_layout_on_a_map_that_has_one(ui, map_id):
    """The other half (review of m22): the two lanes of that round met on the RPD west wing - one gave it an outline,
    the other used it as "the map without a layout". Around you, on a map with an outline, neither line may show."""
    from PySide6.QtCore import QObject

    qapp, app, bridge, _dash, warnings = ui
    assert app.registry.get(map_id).has_geometry
    bridge.setPaneCenter("you")
    bridge.setPaneSize(270)
    _stub_trial(app, map_id)
    pane = _pane(qapp)
    hint = pane.findChild(QObject, "paneHint")
    note = pane.findChild(QObject, "paneNoLayout")
    assert _wait(qapp, bridge, lambda: bridge.map.get("id") == map_id and bridge.aroundOn is True)
    for _ in range(10):
        qapp.processEvents()
    assert note.property("visible") is False
    assert "No layout" not in str(hint.property("text"))
    assert warnings == []


@pytest.mark.gui
def test_the_key_strip_is_measured_again_at_every_size_step(ui):
    from PySide6.QtCore import QObject

    from deadbymapper.ui.layout_audit import audit_window
    from deadbymapper.ui.pane_window import PANE_SIZE_STEPS

    qapp, _app, bridge, _dash, warnings = ui
    bridge.setPaneMode("on")
    pane = _pane(qapp)
    problems: list[str] = []
    strip = pane.findChild(QObject, "paneKeyStrip")
    assert strip is not None

    def key_texts() -> list[Any]:  # Repeater delegates: walk the item tree, not the QObject tree
        out, todo = [], list(strip.childItems())
        while todo:
            it = todo.pop()
            todo += it.childItems()
            if it.objectName() == "keyCell":
                out += [ch for ch in it.childItems() if ch.metaObject().className() == "QQuickText"]
        return out

    def fits() -> bool:
        texts = key_texts()
        return bool(texts) and all(t.property("width") + 0.5 >= t.property("contentWidth") for t in texts)

    for step in (*PANE_SIZE_STEPS, 270):  # up and back down: every change re-measures
        bridge.setPaneSize(step)
        assert _wait(qapp, bridge, lambda: pane.width() > 0 and fits()), (
            step,
            [(t.property("text"), t.property("width"), t.property("contentWidth")) for t in key_texts()],
        )
        problems += [f"{step}: {p}" for p in audit_window(pane).problems if "keyCell" in p]
    assert problems == [], "\n".join(problems)
    assert warnings == []


@pytest.mark.gui
def test_learning_topics_keep_their_words_in_a_narrow_card(ui):
    from PySide6.QtCore import QObject

    from deadbymapper.learning.view import LearnTopic, LearnView

    qapp, app, bridge, dash, warnings = ui
    topics = (
        LearnTopic(
            "camera_motion", "Movement seen by the camera", "859 minutes of camera movement from 89 trials", 0.5
        ),
        LearnTopic("gate_appearance", "Recognising exit gates", "Recognises exit gates on screen", 0.8),
    )
    app.learn_view = lambda: LearnView(enabled=True, topics=topics)
    dash.resize(1024, 697)
    dash.setProperty("page", "learning")
    page = dash.findChild(QObject, "learningPage")

    def title() -> Any:  # a ListView delegate: walk the item tree
        todo = list(page.childItems())
        while todo:
            o = todo.pop()
            todo += o.childItems()
            name = o.metaObject().className()
            is_title = name == "QQuickText" and o.property("text") == "Movement seen by the camera"
            if is_title and o.isVisible() and o.property("width") > 0:
                return o
        return None

    assert _wait(qapp, bridge, lambda: title() is not None)
    t = title()
    # narrow (at 1024 px the card is ~200 px wide): the words get the whole row, the meter goes under them - beside a
    # 96 px meter the title kept ~90 px ("Movement seen b...", measured on the owner's data). Font metrics differ per
    # machine, so the rule is checked, not a pixel count.
    row = t.parentItem()
    assert _wait(qapp, bridge, lambda: t.property("width") == row.property("width") > 0), (
        t.property("width"),
        row.property("width"),
    )
    meter = next(ch for ch in row.childItems() if ch.metaObject().className().startswith("LevelMeter"))
    assert meter.property("y") >= t.property("y") + 2 * t.property("height")  # under the title and its detail line
    assert warnings == []


@pytest.mark.gui
def test_the_maps_page_names_the_map_it_draws(ui):
    from PySide6.QtCore import QObject

    qapp, _app, bridge, dash, warnings = ui
    dash.resize(1024, 697)
    dash.setProperty("page", "maps")
    dash.setProperty("mapSel", "coldwind_farm.thompson_house")
    name = dash.findChild(QObject, "mapPreviewName")
    assert _wait(qapp, bridge, lambda: name.property("text") == "The Thompson House")
    assert name.property("implicitWidth") <= name.property("width")
    assert warnings == []
