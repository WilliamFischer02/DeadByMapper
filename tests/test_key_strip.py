"""The pane's key strip: the app's own keys under the hint line, glyph then key name.

The keys come from the live keymap (never hard-coded): a rebound key moves its cell, a removed key
drops it. There is no pallet key - pallets are noticed by themselves.
"""

from __future__ import annotations

import os
import threading
import time

import pytest

from deadbymapper.core.events import MatchState, MatchStateChanged, Role, UserMark
from deadbymapper.input.keymap import VK, KeyMap
from deadbymapper.ui.bridge import pane_keys

S = 1_000_000_000
PANE = "DeadByMapper - Minimap"


def test_the_default_keys_in_key_order():
    keys = pane_keys(KeyMap.load().hotkeys)
    assert [(k["key"], k["kind"]) for k in keys] == [
        ("F6", "floor_change"),
        ("F7", "minimap"),
        ("F8", "note"),
        ("F9", "generator"),
        ("F10", "exit_gate"),
    ]


def test_a_rebound_key_moves_its_cell_and_a_removed_key_drops_it():
    # F7 taken off the minimap and given to the generator mark; F9 unbound
    hot = {VK["F6"]: "floor_change", VK["F8"]: "note", VK["F7"]: "generator", VK["F10"]: "exit_gate"}
    assert [(k["key"], k["kind"]) for k in pane_keys(hot)] == [
        ("F6", "floor_change"),
        ("F7", "generator"),
        ("F8", "note"),
        ("F10", "exit_gate"),
    ]
    # a kind the pane has no glyph for (or a future one) gets no cell
    assert pane_keys({VK["F6"]: "pallet"}) == []
    assert pane_keys({}) == []


# --------------------------------------------------------------------------- the pane, offscreen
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


def _load(bridge):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.theme import theme

    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    assert engine.rootObjects(), warnings
    return engine, warnings


def _publish(app, *events) -> None:
    done = threading.Event()
    last = events[-1]
    unsubscribe = app.bus.subscribe(None, lambda e: done.set() if e is last else None)
    try:
        for e in events:
            app.bus.publish(e)
        assert done.wait(15.0)
    finally:
        unsubscribe()


def _wait(qapp, bridge, cond, timeout: float = 8.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        bridge.refresh()
        if cond():
            return True
        time.sleep(0.01)
    return False


def _items(pane, name):
    out, todo = [], [pane.contentItem()]
    while todo:
        it = todo.pop()
        if it.objectName() == name and it.isVisible():
            out.append(it)
        todo.extend(it.childItems())
    return out


def _cells(pane):
    return sorted(
        (
            (c.mapToScene(c.position()).x(), str(c.property("key")), bool(c.property("lit")))
            for c in _items(pane, "keyCell")
        ),
    )


@pytest.mark.gui
def test_the_strip_lists_the_keys_under_the_hint_and_lights_the_pressed_one(qt, live):
    from PySide6.QtCore import QObject

    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    try:
        t0 = app.clock.now_ns()
        _publish(
            app,
            MatchStateChanged(ts_ns=t0, state=MatchState.LOADING),
            MatchStateChanged(ts_ns=t0 + 1, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        )
        pane = [w for w in qt.topLevelWindows() if w.title() == PANE][-1]
        find = lambda name: pane.findChild(QObject, name)  # noqa: E731
        assert _wait(qt, bridge, lambda: len(_cells(pane)) == 5), _cells(pane)
        assert [k for _, k, _ in _cells(pane)] == ["F6", "F7", "F8", "F9", "F10"]
        assert not any(lit for *_, lit in _cells(pane))

        strip, hint, canvas = find("paneKeyStrip"), find("paneHint"), find("mapCanvas")
        # the lowest row: under the hint line, the map ends above the hint, all inside the pane
        assert strip.property("y") >= hint.property("y") + hint.property("height")
        assert canvas.property("y") + canvas.property("height") <= hint.property("y")
        assert strip.property("y") + strip.property("height") <= pane.height()
        assert strip.property("x") >= 0
        assert strip.property("x") + strip.property("width") <= pane.width()
        # quieter than the hint: smaller (or the 10 px floor) and never a brighter ink
        assert strip.property("textPx") <= hint.property("font").pixelSize()

        # a press lights its cell for the pill's time, and only that one
        _publish(app, UserMark(ts_ns=app.clock.now_ns(), kind="generator"))
        assert _wait(qt, bridge, lambda: [k for _, k, lit in _cells(pane) if lit] == ["F9"]), _cells(pane)
        assert warnings == []
    finally:
        del engine
