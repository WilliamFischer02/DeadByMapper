"""The UI settings granted in m14 (lock_zoom, map_view, the dashboard's own geometry): old files load
unchanged, an unknown map view never costs the settings file, the dashboard's spot is restored fitted to
today's screens, and only the player's moves are saved (ui/dashboard_window.py)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from deadbymapper.config.settings import Settings, UiSettings, load_settings, save_settings
from deadbymapper.ui.bridge import norm_map_view
from deadbymapper.ui.dashboard_window import remember_rect, restore_rect
from deadbymapper.ui.pane_window import Rect

PRIMARY = Rect(0, 0, 2560, 1560)
SIDE = Rect(2560, 0, 1280, 984)


def test_an_old_settings_file_loads_unchanged_with_the_new_defaults(tmp_path):
    old = {"schema_version": 1, "ui": {"pane_x": 100, "pane_y": 40, "pane_mode": "on", "window_w": 700}}
    p = tmp_path / "settings.json"
    p.write_text(json.dumps(old), encoding="utf-8")
    s = load_settings(p)
    assert not (tmp_path / "settings.bad.json").exists()
    assert (s.ui.pane_x, s.ui.pane_y, s.ui.pane_mode, s.ui.window_w) == (100, 40, "on", 700)
    assert s.ui.lock_zoom is True and s.ui.map_view == "3d"  # 3-D is the default since it reads as 3-D
    assert (s.ui.dashboard_x, s.ui.dashboard_y, s.ui.dashboard_w, s.ui.dashboard_h) == (None,) * 4


def test_an_unknown_map_view_is_the_default_and_never_invalidates_the_file(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"ui": {"map_view": "4d", "pane_size": 300}}), encoding="utf-8")
    s = load_settings(p)
    assert s.ui.pane_size == 300  # the file was read, not replaced by defaults
    assert norm_map_view(s.ui.map_view) == "3d"
    assert norm_map_view("2d") == "2d" and norm_map_view("3d") == "3d"
    p.write_text(json.dumps({"ui": {"map_view": "2d"}}), encoding="utf-8")
    assert load_settings(p).ui.map_view == "2d"  # a player who chose 2-D keeps it


def test_the_new_fields_round_trip(tmp_path):
    s = Settings()
    s.ui.lock_zoom, s.ui.map_view = False, "2d"
    s.ui.dashboard_x, s.ui.dashboard_y, s.ui.dashboard_w, s.ui.dashboard_h = 2600, 20, 900, 700
    p = tmp_path / "settings.json"
    save_settings(s, p)
    back = load_settings(p).ui
    assert (back.lock_zoom, back.map_view) == (False, "2d")
    assert (back.dashboard_x, back.dashboard_y, back.dashboard_w, back.dashboard_h) == (2600, 20, 900, 700)


def test_nothing_saved_leaves_the_dashboard_where_qt_put_it():
    assert restore_rect(UiSettings(), Rect(100, 100, 1080, 720), [PRIMARY], 480, 400) is None


def test_a_saved_spot_on_the_side_screen_comes_back_there():
    ui = UiSettings(dashboard_x=2600, dashboard_y=30, dashboard_w=900, dashboard_h=700)
    assert restore_rect(ui, Rect(0, 0, 1080, 720), [PRIMARY, SIDE], 480, 400) == Rect(2600, 30, 900, 700)


def test_a_saved_spot_on_a_screen_that_is_gone_is_fitted_onto_one_that_is_there():
    ui = UiSettings(dashboard_x=2600, dashboard_y=30, dashboard_w=900, dashboard_h=700)
    r = restore_rect(ui, Rect(0, 0, 1080, 720), [PRIMARY], 480, 400)
    assert r is not None
    assert r.x >= PRIMARY.x and r.x + r.w <= PRIMARY.x + PRIMARY.w and r.y + r.h <= PRIMARY.h
    assert (r.w, r.h) == (900, 700)  # it fits: the player's size is kept


def test_a_saved_size_larger_than_the_screen_is_shrunk_never_below_the_minimum():
    ui = UiSettings(dashboard_x=2560, dashboard_y=0, dashboard_w=2000, dashboard_h=1400)
    r = restore_rect(ui, Rect(0, 0, 1080, 720), [PRIMARY, SIDE], 480, 400)
    assert r is not None and r.w <= SIDE.w and r.h <= SIDE.h and r.w >= 480 and r.h >= 400


def test_remember_reports_a_change_only_when_there_is_one():
    ui = SimpleNamespace(dashboard_x=None, dashboard_y=None, dashboard_w=None, dashboard_h=None)
    assert remember_rect(ui, Rect(10, 20, 900, 700)) is True
    assert remember_rect(ui, Rect(10, 20, 900, 700)) is False
    assert (ui.dashboard_x, ui.dashboard_w) == (10, 900)


def test_the_fitter_restores_and_saves_only_the_players_moves(monkeypatch):
    """With a stand-in window and screens (no real screen offscreen): the restore is not saved, a move is."""
    import pytest

    pytest.importorskip("PySide6.QtCore")
    from PySide6.QtCore import QObject, QRect, Qt, Signal

    from deadbymapper.ui.dashboard_window import DashboardFitter

    class Screen(QObject):
        availableGeometryChanged = Signal()

        def __init__(self, r: Rect) -> None:
            super().__init__()
            self.r = r

        def availableGeometry(self) -> QRect:
            return QRect(self.r.x, self.r.y, self.r.w, self.r.h)

    class App(QObject):
        screenRemoved = Signal(object)
        primaryScreenChanged = Signal(object)

        def __init__(self, screens: list[Screen]) -> None:
            super().__init__()
            self._s = screens

        def primaryScreen(self) -> Screen:
            return self._s[0]

        def screens(self) -> list[Screen]:
            return self._s

    class Win(QObject):
        screenChanged = Signal(object)
        xChanged = Signal(int)
        yChanged = Signal(int)
        widthChanged = Signal(int)
        heightChanged = Signal(int)

        def __init__(self, screen: Screen) -> None:
            super().__init__()
            self._g = QRect(100, 100, 1080, 720)
            self._screen = screen

        def geometry(self) -> QRect:
            return QRect(self._g)

        def setGeometry(self, x: int, y: int, w: int, h: int) -> None:
            self._g = QRect(x, y, w, h)
            self.xChanged.emit(x)

        def minimumWidth(self) -> int:
            return 480

        def minimumHeight(self) -> int:
            return 400

        def isVisible(self) -> bool:
            return True

        def windowState(self):
            return Qt.WindowState.WindowNoState

        def screen(self) -> Screen:
            return self._screen

    screens = [Screen(PRIMARY), Screen(SIDE)]
    qapp, win = App(screens), Win(screens[0])
    ui = UiSettings(dashboard_x=2600, dashboard_y=30, dashboard_w=900, dashboard_h=700)
    saves: list[int] = []
    DashboardFitter(win, qapp, ui, lambda: saves.append(1))
    g = win.geometry()
    assert (g.x(), g.y(), g.width(), g.height()) == (2600, 30, 900, 700)
    assert saves == []  # restoring is not a move by the player
    win._g = QRect(300, 200, 1000, 650)  # the player drags it back to the main screen
    win.xChanged.emit(300)
    assert saves == [1] and (ui.dashboard_x, ui.dashboard_y, ui.dashboard_w, ui.dashboard_h) == (300, 200, 1000, 650)
