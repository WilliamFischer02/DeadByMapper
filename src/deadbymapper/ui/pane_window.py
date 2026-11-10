"""The minimap pane's window: overlay or normal window, where it sits, and switching live.

    overlay (default)  frameless, always on top, never takes focus (WindowDoesNotAcceptFocus +
                       WS_EX_NOACTIVATE), click-through (WindowTransparentForInput + WS_EX_TRANSPARENT),
                       fixed size, no taskbar button (Tool). Position = settings.ui.pane_x/y, or the
                       top-right corner of the primary screen while the player has not moved it.
    window             a normal top-level window with a title bar: NOT on top, NOT click-through,
                       resizable (the pane scales its chrome, the map fills the rest), in the taskbar.
                       Geometry = settings.ui.window_x/y/w/h, kept apart from the overlay's.

Qt and Windows both need the window hidden while its type changes (Tool <-> Window decides the
taskbar button and WS_EX_TOOLWINDOW), so a switch is hide -> flags + geometry -> show, all on the Qt
thread, and the Win32 guard in ``overlay_window`` re-asserts the extended styles after every show.
The pane is shown without activation in BOTH modes (``_q_showWithoutActivating``): a pane window
appearing as a trial loads must never pull focus away from the game.

Only a geometry the PLAYER chose is remembered. The spot the controller itself applied (the default or
a restored one) is never written back: a run on another screen - the installer's warm-up renders on
Qt's invisible 800x600 screen - once saved that screen's top-right corner as if the player had put
the pane there, which on a real display is left of centre.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

PANE_W = 380  # logical px; keep in step with theme paneW / paneH
PANE_H = 452
OVERLAY_MARGIN_X = 24  # default overlay spot: top-right of the primary screen, below the title area
OVERLAY_MARGIN_Y = 72
WINDOW_MIN = (320, 380)
WINDOW_MAX = (1520, 1808)  # 4x the pane: a whole second monitor's height at most
GRIP = (48, 24)  # this much of the window's top-left must be on a screen to keep a saved spot
# The default overlay spot of Qt's 800 px wide offscreen screen. Builds before 2026-11-10 could save it
# from a warm-up run; a saved spot equal to it means "never placed" (on that screen it IS the default).
STALE_OFFSCREEN_SPOT = (800 - PANE_W - OVERLAY_MARGIN_X, OVERLAY_MARGIN_Y)


@dataclass(frozen=True, slots=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def intersects(self, o: Rect) -> bool:
        return self.x < o.x + o.w and o.x < self.x + self.w and self.y < o.y + o.h and o.y < self.y + self.h


def pane_flags(window_mode: str, click_through: bool) -> Any:
    """The Qt window flags for a mode (pure; tested)."""
    from PySide6.QtCore import Qt

    W = Qt.WindowType
    if window_mode == "window":
        return (
            W.Window
            | W.WindowTitleHint
            | W.WindowSystemMenuHint
            | W.WindowMinimizeButtonHint
            | W.WindowMaximizeButtonHint
            | W.WindowCloseButtonHint
        )
    flags = W.Tool | W.FramelessWindowHint | W.WindowStaysOnTopHint | W.WindowDoesNotAcceptFocus
    return flags | W.WindowTransparentForInput if click_through else flags


def default_rect(window_mode: str, screen: Rect) -> Rect:
    if window_mode == "window":
        return Rect(screen.x + (screen.w - PANE_W) // 2, screen.y + (screen.h - PANE_H) // 2, PANE_W, PANE_H)
    return Rect(screen.x + screen.w - PANE_W - OVERLAY_MARGIN_X, screen.y + OVERLAY_MARGIN_Y, PANE_W, PANE_H)


def clamp_size(w: int, h: int) -> tuple[int, int]:
    return (min(max(int(w), WINDOW_MIN[0]), WINDOW_MAX[0]), min(max(int(h), WINDOW_MIN[1]), WINDOW_MAX[1]))


def restore_rect(window_mode: str, ui: Any, screens: list[Rect]) -> Rect:
    """Where the pane goes for a mode: the saved spot if part of it (its top-left grip) is still on
    a screen - a monitor may have been unplugged since - else the mode's default on the primary."""
    primary = screens[0] if screens else Rect(0, 0, 1920, 1080)
    if window_mode == "window":
        x, y, w, h = ui.window_x, ui.window_y, ui.window_w, ui.window_h
        w, h = clamp_size(w or PANE_W, h or PANE_H)
    else:
        x, y, w, h = ui.pane_x, ui.pane_y, PANE_W, PANE_H
    if x is None or y is None:
        return default_rect(window_mode, primary)
    if window_mode != "window" and (int(x), int(y)) == STALE_OFFSCREEN_SPOT:
        return default_rect(window_mode, primary)
    grip = Rect(int(x), int(y), GRIP[0], GRIP[1])
    if not any(grip.intersects(s) for s in screens):
        return default_rect(window_mode, primary)
    return Rect(int(x), int(y), w, h)


def remember_rect(window_mode: str, ui: Any, r: Rect) -> bool:
    """Store the pane's geometry for its mode. True if anything changed."""
    if window_mode == "window":
        new = {"window_x": r.x, "window_y": r.y, "window_w": r.w, "window_h": r.h}
    else:
        new = {"pane_x": r.x, "pane_y": r.y}
    changed = False
    for k, v in new.items():
        if getattr(ui, k) != v:
            setattr(ui, k, v)
            changed = True
    return changed


class PaneWindowController:
    """Owns the pane window's flags, size limits and geometry for the app's lifetime (Qt thread).
    Visibility stays a QML binding on ``bridge.paneVisible``; a mode switch re-asserts it."""

    def __init__(self, pane: Any, bridge: Any, ui: Any, *, screens: Any = None) -> None:
        self.pane = pane
        self.bridge = bridge
        self.ui = ui
        self._screens = screens or self._qt_screens
        self._mode: str | None = None
        self._applying = False
        self._applied: Rect | None = None  # what the controller put there itself: not the player's choice
        # Shown without activation in both modes: appearing must never steal focus from the game.
        pane.setProperty("_q_showWithoutActivating", True)
        bridge.paneChanged.connect(self.sync)
        bridge.uiChanged.connect(self._apply_input_flag)
        for sig in (pane.xChanged, pane.yChanged, pane.widthChanged, pane.heightChanged):
            sig.connect(self._remember)
        self.sync()

    @staticmethod
    def _qt_screens() -> list[Rect]:
        from PySide6.QtGui import QGuiApplication

        out = []
        primary = QGuiApplication.primaryScreen()
        for s in [primary, *[s for s in QGuiApplication.screens() if s is not primary]]:
            if s is not None:
                g = s.availableGeometry()
                out.append(Rect(g.x(), g.y(), g.width(), g.height()))
        return out

    @property
    def mode(self) -> str | None:
        return self._mode

    def sync(self) -> None:
        mode = str(self.bridge.property("paneWindow") or "overlay")
        if mode != self._mode:
            self._switch(mode)

    def _switch(self, mode: str) -> None:
        from PySide6.QtCore import QSize

        pane = self.pane
        self._applying = True
        try:
            was_visible = pane.isVisible()
            if was_visible:
                pane.hide()  # Tool <-> Window (taskbar button, WS_EX_TOOLWINDOW) only changes while hidden
            pane.setFlags(pane_flags(mode, bool(self.bridge.property("clickThrough"))))
            r = restore_rect(mode, self.ui, self._screens())
            if mode == "window":
                pane.setMinimumSize(QSize(*WINDOW_MIN))
                pane.setMaximumSize(QSize(*WINDOW_MAX))
            else:
                pane.setMinimumSize(QSize(PANE_W, PANE_H))
                pane.setMaximumSize(QSize(PANE_W, PANE_H))
            pane.setGeometry(r.x, r.y, r.w, r.h)
            self._applied = r
            self._mode = mode
            if bool(self.bridge.property("paneVisible")):
                pane.show()
        finally:
            self._applying = False
        log.info("pane window mode: %s at %s", mode, r)

    def _apply_input_flag(self) -> None:
        """Click-through toggled (or the mode changed it): only the input flag, no hide/show."""
        if self._mode is None:
            return
        want = pane_flags(self._mode, bool(self.bridge.property("clickThrough")))
        if self.pane.flags() != want:
            self.pane.setFlags(want)

    def _remember(self, *_args: Any) -> None:
        if self._applying or self._mode is None or not self.pane.isVisible():
            return
        g = self.pane.geometry()
        r = Rect(g.x(), g.y(), g.width(), g.height())
        if r == self._applied:
            return  # still where the controller put it (a show or a screen change fires these signals too)
        self._applied = None  # the player moved or resized it: from here on every geometry is theirs
        if remember_rect(self._mode, self.ui, r):
            self.bridge.request_save()


def install_pane_window(qapp: Any, bridge: Any, ui: Any) -> PaneWindowController | None:
    """Find the pane by title and put it under the controller (any platform, offscreen included)."""
    from .overlay_window import PANE_TITLE

    pane = next((w for w in qapp.topLevelWindows() if w.title() == PANE_TITLE), None)
    if pane is None:
        return None
    return PaneWindowController(pane, bridge, ui)
