"""Qt bootstrap: crisp text + true high-DPI, load Main.qml, optional offscreen screenshots for QA."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from ..app import App
from ..config.paths import qml_dir

log = logging.getLogger(__name__)


DASHBOARD_TITLE = "DeadByMapper"


def raise_dashboard(qapp: Any) -> bool:
    """Bring the dashboard to the front: un-minimise, show, raise, activate (Qt thread). The player
    asked for it by starting the app again, so taking the focus is what they expect here - the only
    place in the app that does."""
    from PySide6.QtCore import Qt

    win = next((w for w in qapp.topLevelWindows() if w.title() == DASHBOARD_TITLE), None)
    if win is None:
        return False
    if win.windowStates() & Qt.WindowState.WindowMinimized:
        win.setWindowStates(win.windowStates() & ~Qt.WindowState.WindowMinimized)
    win.show()
    win.raise_()
    win.requestActivate()
    return True


def run_ui(app: App, *, screenshot_dir: Path | None = None, screenshot_delay_ms: int = 7000) -> int:
    if screenshot_dir is not None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        # Headless: software scene graph. With QT_QPA_PLATFORM=windows the real GPU backend renders,
        # so a screenshot is pixel-identical to what the user sees (use that for crispness QA).
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        if sys.platform == "win32":
            # The offscreen plugin uses a FreeType font database that only sees QT_QPA_FONTDIR;
            # without it every glyph renders as a box and screenshots cannot be reviewed.
            fonts = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "Fonts")
            os.environ.setdefault("QT_QPA_FONTDIR", fonts)

    from PySide6.QtCore import Qt, QTimer, QUrl
    from PySide6.QtGui import QGuiApplication, QIcon
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickWindow

    from .bridge import AppBridge
    from .theme import theme

    # Crispness rules (docs/UI_DESIGN.md#crispness): no fractional-DPI rounding blur, native text.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QQuickWindow.setTextRenderType(QQuickWindow.TextRenderType.NativeTextRendering)

    qapp = QGuiApplication.instance() or QGuiApplication(sys.argv)
    qapp.setApplicationName("DeadByMapper")
    qapp.setOrganizationName("Goob Entertainment Co.")
    icon = qml_dir() / "icons" / "app_icon.svg"
    if icon.exists():
        qapp.setWindowIcon(QIcon(str(icon)))

    bridge = AppBridge(app)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme(app.settings.ui.palette))
    engine.warnings.connect(lambda ws: [log.warning("QML: %s", w.toString()) for w in ws])
    bridge.install_frame_provider(engine)  # Routes page: watching a trial back
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    roots = engine.rootObjects()
    if not roots:
        log.error("Main.qml failed to load")
        return 1
    # Overlay or window, where it sits (per mode), live switching; then the Win32 guard: as an overlay
    # the pane never takes focus and lets clicks through to the game (WS_EX_* styles).
    from .overlay_window import install_pane_styles
    from .pane_window import install_pane_window

    pane_ctl = install_pane_window(qapp, bridge, app.settings.ui)  # noqa: F841 - lives as long as the app
    install_pane_styles(qapp, bridge)
    # The dashboard comes up fully visible on whatever screen it opens on (a small side screen), and is
    # brought back when its screen goes away. Offscreen (QA, warm-up) there is no real screen to fit to.
    dash_fit = None
    if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        from .dashboard_window import install_dashboard_fit

        # ... and where the player puts it is remembered (settings.ui.dashboard_x/y/w/h)
        dash_fit = install_dashboard_fit(  # noqa: F841 - lives as long as the app
            qapp, DASHBOARD_TITLE, app.settings.ui, bridge.request_save
        )

    # Every programmatic exit goes through the bridge, never qapp.quit() directly: the pane window
    # answers a close by hiding, and Qt cancels a quit that a visible window vetoes.
    # A programmatic exit never asks (the quit.request file, the recorder's hand-over, a screenshot run): unsaved
    # routes become drafts the Routes page offers at the next start. Only the player's X asks (bridge.requestQuit).
    quit_app = bridge.quitNow
    show_dashboard = bridge.showDashboard

    if screenshot_dir is not None:
        names = {"DeadByMapper": "dashboard", "DeadByMapper - Minimap": "pane"}

        def grab() -> None:
            try:
                screenshot_dir.mkdir(parents=True, exist_ok=True)
                for win in qapp.topLevelWindows():
                    name = names.get(win.title())
                    if name and isinstance(win, QQuickWindow) and win.isVisible():
                        img = win.grabWindow()
                        path = screenshot_dir / f"{name}.png"
                        img.save(str(path))
                        log.info("saved %s (%dx%d @%.2fx)", path, img.width(), img.height(), img.devicePixelRatio())
            finally:
                quit_app()

        QTimer.singleShot(screenshot_delay_ms, grab)

    # A clean exit on request, for updating a running instance without hunting for its window:
    # creating the file `<user dir>/quit.request` makes the app close exactly as the X button does
    # (recordings are finalised). Local file, this user's own folder - nothing listens on a network.
    from ..config.paths import user_dir

    quit_request = user_dir() / "quit.request"
    quit_request.unlink(missing_ok=True)  # a stale request must not close the instance being started
    # A second launch does not start a second copy (core/single_instance.py): it leaves this file, and
    # the dashboard comes to the front - also during a trial, when it is otherwise hidden.
    from ..core.single_instance import SHOW_REQUEST

    show_request = user_dir() / SHOW_REQUEST
    show_request.unlink(missing_ok=True)

    def check_requests() -> None:
        if quit_request.exists():
            log.info("exit requested through %s", quit_request.name)
            quit_request.unlink(missing_ok=True)
            quit_app()
            return
        if show_request.exists():
            show_request.unlink(missing_ok=True)
            log.info("started a second time: showing the dashboard instead")
            show_dashboard()
            raise_dashboard(qapp)

    quit_timer = QTimer()
    quit_timer.timeout.connect(check_requests)
    quit_timer.start(1000)
    ret = int(qapp.exec())
    quit_timer.stop()
    from ..core.hang_watch import step

    # Out of the event loop nothing repaints or answers Windows any more: the windows go NOW, so the rest of the
    # teardown (the recording is finalised, sensors stop) never shows a window that looks dead.
    for win in qapp.topLevelWindows():
        win.hide()
    with step("saving the settings and stopping the playback and the scan", 4.0):
        bridge.flush()  # a slider drag in the last half second is still saved
    # Tear down QML before the bridge it binds to (avoids 'Cannot read property of null' at exit).
    with step("tearing down the QML windows", 2.0):
        del engine
        del bridge
    return ret
