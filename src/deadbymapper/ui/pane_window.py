"""The minimap pane's window: overlay or normal window, where it sits, and switching live.

    overlay (default)  frameless, always on top, never takes focus (WindowDoesNotAcceptFocus +
                       WS_EX_NOACTIVATE), click-through (WindowTransparentForInput + WS_EX_TRANSPARENT),
                       fixed size (settings.ui.pane_size: five steps, 0.75x-1.75x the 380 x 452 pane), no
                       taskbar button (Tool). Position = settings.ui.pane_x/y, or the top-right corner of
                       the primary screen while the player has not moved it. A size change keeps the
                       corner the pane is anchored to (the screen corner it is nearest) and never leaves
                       any of it off the screen.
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
import math
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

PANE_W = 380  # logical px; keep in step with theme paneW / paneH
PANE_H = 452
# settings.ui.pane_size: the overlay's size as the side of its map at 1x (360). Five steps of a quarter
# scale (0.75x - 1.75x), the same quarter steps the window form scales its chrome by: every box of the
# pane stays on whole pixels, and text is re-laid out at the new size (never a bitmap zoom).
PANE_SIZE_DEFAULT = 360
PANE_SIZE_STEPS = (270, 360, 450, 540, 630)
SCREEN_MARGIN = 8  # a pane is never closer to a screen edge than this when it has to be pushed back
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


def snap_pane_size(v: Any) -> int:
    """The nearest of the five size steps (an unreadable or hand-edited value lands on one)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return PANE_SIZE_DEFAULT
    if not math.isfinite(f):
        return PANE_SIZE_DEFAULT
    return min(PANE_SIZE_STEPS, key=lambda s: (abs(s - f), s))


def pane_dims(size: int) -> tuple[int, int]:
    """Overlay width and height for a size step, on the 4 px grid."""
    k = snap_pane_size(size) / PANE_SIZE_DEFAULT
    return 4 * round(PANE_W * k / 4), 4 * round(PANE_H * k / 4)


def fit_pane_size(size: int, screen: Rect) -> int:
    """The largest step up to `size` whose pane fits on `screen` (the smallest step at worst)."""
    want = snap_pane_size(size)
    for s in sorted(PANE_SIZE_STEPS, reverse=True):
        w, h = pane_dims(s)
        if s <= want and w <= screen.w - 2 * SCREEN_MARGIN and h <= screen.h - 2 * SCREEN_MARGIN:
            return s
    return PANE_SIZE_STEPS[0]


def screen_of(r: Rect, screens: list[Rect]) -> Rect:
    """The screen holding most of `r` (the primary when it is on none)."""
    best, area = (screens[0] if screens else Rect(0, 0, 1920, 1080)), 0
    for s in screens:
        a = max(0, min(r.x + r.w, s.x + s.w) - max(r.x, s.x)) * max(0, min(r.y + r.h, s.y + s.h) - max(r.y, s.y))
        if a > area:
            best, area = s, a
    return best


def clamp_into(r: Rect, screen: Rect) -> Rect:
    """`r` moved (never resized) so that all of it is on `screen`; untouched when it already is."""
    x = min(max(r.x, screen.x), screen.x + screen.w - r.w)
    y = min(max(r.y, screen.y), screen.y + screen.h - r.h)
    if x != r.x or y != r.y:  # pushed back: keep a small margin from the edge it was pushed off
        x = min(max(x, screen.x + SCREEN_MARGIN), screen.x + screen.w - r.w - SCREEN_MARGIN)
        y = min(max(y, screen.y + SCREEN_MARGIN), screen.y + screen.h - r.h - SCREEN_MARGIN)
    return Rect(x, y, r.w, r.h)


def resized_rect(r: Rect, w: int, h: int, screen: Rect) -> Rect:
    """`r` at a new size, keeping the corner it is anchored to - the screen corner nearest to its
    centre (top-right for the default spot) - and then fully on the screen."""
    right = r.x + r.w / 2 > screen.x + screen.w / 2
    bottom = r.y + r.h / 2 > screen.y + screen.h / 2
    x = r.x + r.w - w if right else r.x
    y = r.y + r.h - h if bottom else r.y
    return clamp_into(Rect(int(x), int(y), int(w), int(h)), screen)


def clamp_size(w: int, h: int) -> tuple[int, int]:
    return (min(max(int(w), WINDOW_MIN[0]), WINDOW_MAX[0]), min(max(int(h), WINDOW_MIN[1]), WINDOW_MAX[1]))


def restore_rect(window_mode: str, ui: Any, screens: list[Rect]) -> Rect:
    """Where the pane goes for a mode: the saved spot if part of it (its top-left grip) is still on
    a screen - a monitor may have been unplugged since - else the mode's default on the primary."""
    primary = screens[0] if screens else Rect(0, 0, 1920, 1080)
    if window_mode == "window":
        x, y, w, h = ui.window_x, ui.window_y, ui.window_w, ui.window_h
        w, h = clamp_size(w or PANE_W, h or PANE_H)
        if x is None or y is None:
            return default_rect(window_mode, primary)
        grip = Rect(int(x), int(y), GRIP[0], GRIP[1])
        if not any(grip.intersects(s) for s in screens):
            return default_rect(window_mode, primary)
        return Rect(int(x), int(y), w, h)
    # overlay: the size step that fits the screen it goes on, all of it on that screen
    x, y = ui.pane_x, ui.pane_y
    size = getattr(ui, "pane_size", PANE_SIZE_DEFAULT)
    grip = Rect(int(x), int(y), GRIP[0], GRIP[1]) if x is not None and y is not None else None
    if grip is None or (int(x), int(y)) == STALE_OFFSCREEN_SPOT or not any(grip.intersects(s) for s in screens):
        w, h = pane_dims(fit_pane_size(size, primary))
        return clamp_into(
            Rect(primary.x + primary.w - w - OVERLAY_MARGIN_X, primary.y + OVERLAY_MARGIN_Y, w, h), primary
        )
    screen = next(s for s in screens if grip.intersects(s))
    w, h = pane_dims(fit_pane_size(size, screen))
    return clamp_into(Rect(int(x), int(y), w, h), screen)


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
        if hasattr(bridge, "paneSizeChanged"):
            bridge.paneSizeChanged.connect(self.resize)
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
                pane.setMinimumSize(QSize(r.w, r.h))
                pane.setMaximumSize(QSize(r.w, r.h))
            pane.setGeometry(r.x, r.y, r.w, r.h)
            self._applied = r
            self._mode = mode
            if bool(self.bridge.property("paneVisible")):
                pane.show()
        finally:
            self._applying = False
        log.info("pane window mode: %s at %s", mode, r)

    def resize(self) -> None:
        """settings.ui.pane_size changed (the dashboard's size switch): the overlay takes the new size
        at once, keeping its anchored corner and staying on its screen. The window form keeps its own
        geometry (it is resized by hand)."""
        from PySide6.QtCore import QSize

        if self._mode != "overlay":
            return
        pane = self.pane
        g = pane.geometry()
        cur = Rect(g.x(), g.y(), g.width(), g.height())
        screens = self._screens()
        screen = screen_of(cur, screens)
        w, h = pane_dims(fit_pane_size(getattr(self.ui, "pane_size", PANE_SIZE_DEFAULT), screen))
        if (w, h) == (cur.w, cur.h):
            return
        r = resized_rect(cur, w, h, screen)
        self._applying = True
        try:
            pane.setMinimumSize(QSize(1, 1))  # lift the old fixed size before the new one is set
            pane.setMaximumSize(QSize(WINDOW_MAX[0] * 2, WINDOW_MAX[1] * 2))
            pane.setGeometry(r.x, r.y, r.w, r.h)
            pane.setMinimumSize(QSize(w, h))
            pane.setMaximumSize(QSize(w, h))
            self._applied = r
        finally:
            self._applying = False
        # a spot the player chose follows its anchored corner (their own size choice moved it); the
        # default spot stays "not placed" - it is recomputed from the screen at every start
        if self.ui.pane_x is not None and self.ui.pane_y is not None and remember_rect("overlay", self.ui, r):
            self.bridge.request_save()
        log.info("pane size: %s -> %s", cur, r)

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
