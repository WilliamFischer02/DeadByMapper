"""The dashboard window on small and changing screens (docs/UI_DESIGN.md "Small windows").

The owner keeps the dashboard on a small side screen. Whatever screen it opens on - or is moved back onto
when its screen is unplugged - it comes up FULLY visible: never larger than the screen's available area
(down to the window's minimum), never partly off it. A window that already fits is left exactly where it
is: the player's own size and spot win.

Where the player puts it is remembered (`settings.ui.dashboard_x/y/w/h`, logical px) and restored at the next
start, fitted to the screens there are then. Only the PLAYER's moves are saved: a geometry the fitter set
itself (a screen that went away, a start on the laptop alone) is not, so the spot on the other monitor is
still there when it comes back.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .pane_window import Rect, screen_of

log = logging.getLogger(__name__)

EDGE = 8  # a window pushed back onto its screen keeps this much from the edge


def fit_rect(r: Rect, screen: Rect, min_w: int, min_h: int) -> Rect:
    """``r`` made to fit on ``screen``: shrunk to the screen (never below the minimum) and moved so all of it
    is on the screen. Untouched when it already fits (pure; tested)."""
    if r.x >= screen.x and r.y >= screen.y and r.x + r.w <= screen.x + screen.w and r.y + r.h <= screen.y + screen.h:
        return r
    w = max(min_w, min(r.w, screen.w - 2 * EDGE))
    h = max(min_h, min(r.h, screen.h - 2 * EDGE))
    x = min(max(r.x, screen.x + EDGE), screen.x + screen.w - w - EDGE)
    y = min(max(r.y, screen.y + EDGE), screen.y + screen.h - h - EDGE)
    # a screen smaller than the minimum: the title bar corner stays on it
    return Rect(int(max(x, screen.x)), int(max(y, screen.y)), int(w), int(h))


def restore_rect(ui: Any, current: Rect, screens: list[Rect], min_w: int, min_h: int) -> Rect | None:
    """The saved dashboard geometry fitted to today's screens; None when nothing was saved (pure; tested).
    A saved size without a spot (or the reverse) keeps what is there for the missing half."""
    x, y = getattr(ui, "dashboard_x", None), getattr(ui, "dashboard_y", None)
    w, h = getattr(ui, "dashboard_w", None), getattr(ui, "dashboard_h", None)
    if x is None and y is None and w is None and h is None:
        return None
    r = Rect(
        int(current.x if x is None else x),
        int(current.y if y is None else y),
        max(min_w, int(current.w if w is None else w)),
        max(min_h, int(current.h if h is None else h)),
    )
    if not screens:
        return r
    return fit_rect(r, screen_of(r, screens), min_w, min_h)


def remember_rect(ui: Any, r: Rect) -> bool:
    """Store the dashboard's geometry. True if anything changed."""
    changed = False
    for k, v in (("dashboard_x", r.x), ("dashboard_y", r.y), ("dashboard_w", r.w), ("dashboard_h", r.h)):
        if getattr(ui, k, None) != v:
            setattr(ui, k, v)
            changed = True
    return changed


class DashboardFitter:
    """Keeps the dashboard window on a screen (Qt thread): at start, when a screen goes away, and when the
    window lands on another screen (a screen change, a resolution change). With `ui` and `save` it also
    restores the player's saved geometry at start and saves their moves and resizes."""

    def __init__(self, win: Any, qapp: Any, ui: Any = None, save: Callable[[], None] | None = None) -> None:
        self.win = win
        self.qapp = qapp
        self.ui = ui
        self.save = save
        self._applying = False
        self._applied: Rect | None = None  # what the fitter put there itself: not the player's choice
        win.screenChanged.connect(self._on_screen)
        qapp.screenRemoved.connect(lambda *_a: self.fit("screen removed"))
        qapp.primaryScreenChanged.connect(lambda *_a: self.fit("primary screen changed"))
        self._watch(win.screen())
        if ui is not None:
            self._restore()
        self.fit("start")
        if ui is not None and save is not None:
            for sig in (win.xChanged, win.yChanged, win.widthChanged, win.heightChanged):
                sig.connect(self._remember)

    def _geometry(self) -> Rect:
        g = self.win.geometry()
        return Rect(g.x(), g.y(), g.width(), g.height())

    def _set(self, r: Rect) -> None:
        self._applying = True
        try:
            self.win.setGeometry(r.x, r.y, r.w, r.h)
        finally:
            self._applying = False
        self._applied = r

    def _restore(self) -> None:
        cur = self._geometry()
        r = restore_rect(self.ui, cur, self.screens(self.qapp), self.win.minimumWidth(), self.win.minimumHeight())
        if r is not None and r != cur:
            self._set(r)
            log.info("dashboard restored: %s", r)

    def _remember(self, *_args: Any) -> None:
        from PySide6.QtCore import Qt

        if self._applying or not self.win.isVisible() or self.win.windowState() != Qt.WindowState.WindowNoState:
            return  # maximised / minimised: the normal geometry stays what it was
        r = self._geometry()
        if r == self._applied:
            return
        self._applied = None
        if remember_rect(self.ui, r) and self.save is not None:
            self.save()

    def _on_screen(self, screen: Any = None) -> None:
        self._watch(screen if screen is not None else self.win.screen())
        self.fit("screen changed")

    def _watch(self, screen: Any) -> None:
        if screen is not None:
            screen.availableGeometryChanged.connect(lambda *_a: self.fit("screen area changed"))

    @staticmethod
    def screens(qapp: Any) -> list[Rect]:
        out = []
        primary = qapp.primaryScreen()
        for s in [primary, *[s for s in qapp.screens() if s is not primary]]:
            if s is not None:
                g = s.availableGeometry()
                out.append(Rect(g.x(), g.y(), g.width(), g.height()))
        return out

    def fit(self, why: str) -> None:
        g = self.win.geometry()
        cur = Rect(g.x(), g.y(), g.width(), g.height())
        screens = self.screens(self.qapp)
        if not screens:
            return
        target = fit_rect(cur, screen_of(cur, screens), self.win.minimumWidth(), self.win.minimumHeight())
        if target != cur:
            self._set(target)
            log.info("dashboard fitted to its screen (%s): %s -> %s", why, cur, target)


def install_dashboard_fit(
    qapp: Any, title: str = "DeadByMapper", ui: Any = None, save: Callable[[], None] | None = None
) -> DashboardFitter | None:
    win = next((w for w in qapp.topLevelWindows() if w.title() == title), None)
    return DashboardFitter(win, qapp, ui, save) if win is not None else None


__all__ = ["DashboardFitter", "fit_rect", "install_dashboard_fit", "remember_rect", "restore_rect"]
