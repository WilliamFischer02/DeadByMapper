"""Closing the app (2026-12-17, the owner's PC): X on the dashboard with a changed route, "Save" - the save was written,
then the window sat on "Saving... the app closes when it is written." for two minutes and Windows ended it as hung.

Reproduced offscreen (m20/quit): ``_end_app`` calls ``QCoreApplication.quit()``, Qt first asks every window to
close, and the dashboard's ``onClosing`` refused because ``quitAsk`` was still -1 (saving) or N (the question): Qt
cancels a quit that a window vetoes, so the event loop simply ran on. Every earlier test replaced ``_end_app``
and never saw it.

These tests run the REAL ``_end_app`` inside a real ``exec()``, with a guard that ends the loop with another code."""

from __future__ import annotations

import pytest

from test_ui_route_editor import KEY, Page, _nudged
from test_ui_routes_playback import live, qt  # noqa: F401 - fixtures

GUARD_RC = 7  # what exec() returns when the guard, not the app, ended it


def _exec_until_quit(qt, action, seconds: float = 8.0) -> int:  # noqa: F811
    """``action`` runs INSIDE the event loop, as the player's click does (``quit()`` before ``exec()`` does nothing)."""
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, action)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(lambda: qt.exit(GUARD_RC))
    guard.start(int(seconds * 1000))
    try:
        return int(qt.exec())
    finally:
        guard.stop()


@pytest.fixture
def page(qt, live, monkeypatch):  # noqa: F811
    from deadbymapper.ui import bridge as bmod

    monkeypatch.setattr(bmod, "QUIT_FALLBACK_S", 60.0, raising=False)  # this test sees Qt's own answer
    p = Page(qt, live)
    yield p
    p.close()


@pytest.mark.gui
@pytest.mark.parametrize("choice", ["save", "discard", "save_in_trial"])
def test_every_answer_to_the_quit_question_ends_the_app(page, qt, choice):  # noqa: F811
    from deadbymapper.config.paths import user_dir
    from deadbymapper.ui.route_editor import read_drafts

    _nudged(page)
    if choice == "save_in_trial":
        page.bridge._poll_playback("match")
    page.bridge.requestQuit()
    assert page.bridge.quitAsk == 1
    answer = "discard" if choice == "discard" else "save"
    rc = _exec_until_quit(qt, lambda: page.bridge.answerQuit(answer))
    assert rc == 0, "the quit was cancelled: a window refused to close"
    assert not page.dash.isVisible()
    drafts = read_drafts(user_dir())
    if choice == "save":
        assert KEY not in drafts and not page.bridge._saving  # written, then the app ended
    elif choice == "save_in_trial":
        assert KEY in drafts  # nothing is saved in a trial: all of it stays a draft
    else:
        assert KEY not in drafts
    assert page.warnings == []


@pytest.mark.gui
def test_a_quit_request_while_the_question_is_up_still_ends_the_app(page, qt):  # noqa: F811
    """quit.request / the recorder's hand-over arrive while the player looks at "Save 1 changed route?": the app ends,
    the change is kept as a draft (the hand-over would otherwise never get its lock)."""
    from deadbymapper.config.paths import user_dir
    from deadbymapper.ui.route_editor import read_drafts

    _nudged(page)
    page.bridge.requestQuit()
    assert page.bridge.quitAsk == 1
    assert _exec_until_quit(qt, page.bridge.quitNow) == 0
    assert KEY in read_drafts(user_dir())
    assert page.warnings == []


REFUSER_QML = b"""
import QtQuick
import QtQuick.Window
Window {
    title: "refuses to close"
    visible: true
    width: 80; height: 60
    onClosing: function (close) { close.accepted = false }
}
"""


@pytest.mark.gui
def test_a_window_that_refuses_its_close_cannot_keep_the_app_alive(page, qt, monkeypatch, caplog):  # noqa: F811
    """Whatever window refuses next time: the quit ends anyway, ``QUIT_FALLBACK_S`` later, and says why in the log."""
    import logging

    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlComponent

    from deadbymapper.ui import bridge as bmod

    monkeypatch.setattr(bmod, "QUIT_FALLBACK_S", 0.5)
    comp = QQmlComponent(page.engine)
    comp.setData(REFUSER_QML, QUrl())
    refuser = comp.create()
    assert refuser is not None, comp.errorString()
    try:
        with caplog.at_level(logging.WARNING, logger="deadbymapper.ui.bridge"):
            assert _exec_until_quit(qt, page.bridge.quitNow) == 0
        assert any("a window refused to close" in r.getMessage() for r in caplog.records)
    finally:
        refuser.setProperty("visible", False)
        refuser.deleteLater()


@pytest.mark.gui
def test_the_quit_starts_the_hang_watch(page, qt, monkeypatch):  # noqa: F811
    from deadbymapper.core import hang_watch

    armed: list[str] = []
    monkeypatch.setattr(hang_watch, "arm", lambda why, **k: armed.append(why) or True)
    assert _exec_until_quit(qt, page.bridge.quitNow) == 0
    assert len(armed) == 1 and "asked to end" in armed[0]


def _blocking_place(monkeypatch):
    """place_trial that waits until released (a save that is slow - or never reports)."""
    import threading

    from deadbymapper.learning import placement

    release = threading.Event()
    real = placement.place_trial

    def slow(*a, **k):
        release.wait(30.0)
        return real(*a, **k)

    monkeypatch.setattr(placement, "place_trial", slow)
    return release


@pytest.mark.gui
def test_while_it_saves_the_window_says_what_it_is_doing(page, qt, monkeypatch):  # noqa: F811
    release = _blocking_place(monkeypatch)
    ended: list[int] = []
    page.bridge._end_app = lambda: ended.append(1)
    try:
        _nudged(page)
        page.bridge.requestQuit()
        page.bridge.answerQuit("save")
        assert page.bridge.quitAsk == -1
        bar = page.find("quitQuestion")
        assert page.wait(lambda: bar.property("visible") is True)
        texts = [it.property("text") for it in bar.childItems()[0].childItems() if it.property("visible")]
        assert texts == ["Saving 1 route\u2026 DeadByMapper closes when it is written."]
        assert not ended
    finally:
        release.set()
    assert page.wait(lambda: ended == [1], 10.0)
    assert page.warnings == []


@pytest.mark.gui
def test_a_save_that_never_reports_back_does_not_keep_the_app_open(page, qt, monkeypatch, caplog):  # noqa: F811
    """Hypothesis (b) of the freeze, as a bound: the quit waits for the saves at most ``QUIT_SAVE_WAIT_S``; the change
    is then still a draft on disk and is offered at the next start."""
    import logging

    from deadbymapper.config.paths import user_dir
    from deadbymapper.ui import bridge as bmod
    from deadbymapper.ui.route_editor import read_drafts

    monkeypatch.setattr(bmod, "QUIT_SAVE_WAIT_S", 0.5)
    release = _blocking_place(monkeypatch)
    try:
        _nudged(page)
        page.bridge.requestQuit()
        with caplog.at_level(logging.WARNING, logger="deadbymapper.ui.bridge"):
            assert _exec_until_quit(qt, lambda: page.bridge.answerQuit("save")) == 0
        assert KEY in read_drafts(user_dir())
        assert any("not written after" in r.getMessage() for r in caplog.records)
    finally:
        release.set()
