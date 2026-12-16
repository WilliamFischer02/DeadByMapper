"""The dashboard window on small and changing screens (docs/UI_DESIGN.md "Small windows").

The owner keeps the dashboard on a small side screen. Whatever screen it opens on - or is moved back onto
when its screen is unplugged - it comes up FULLY visible: never larger than the screen's available area
(down to the window's minimum), never partly off it. A window that already fits is left exactly where it
is: the player's own size and spot win.
"""

from __future__ import annotations

import logging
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


class DashboardFitter:
    """Keeps the dashboard window on a screen (Qt thread): at start, when a screen goes away, and when the
    window lands on another screen (a screen change, a resolution change)."""

    def __init__(self, win: Any, qapp: Any) -> None:
        self.win = win
        self.qapp = qapp
        win.screenChanged.connect(self._on_screen)
        qapp.screenRemoved.connect(lambda *_a: self.fit("screen removed"))
        qapp.primaryScreenChanged.connect(lambda *_a: self.fit("primary screen changed"))
        self._watch(win.screen())
        self.fit("start")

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
            self.win.setGeometry(target.x, target.y, target.w, target.h)
            log.info("dashboard fitted to its screen (%s): %s -> %s", why, cur, target)


def install_dashboard_fit(qapp: Any, title: str = "DeadByMapper") -> DashboardFitter | None:
    win = next((w for w in qapp.topLevelWindows() if w.title() == title), None)
    return DashboardFitter(win, qapp) if win is not None else None


__all__ = ["DashboardFitter", "fit_rect", "install_dashboard_fit"]
