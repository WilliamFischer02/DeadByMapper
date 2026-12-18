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
