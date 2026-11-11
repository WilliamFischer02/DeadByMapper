import QtQuick
import QtQuick.Window

// Two windows, one app:
//   dashboard - game link, sensors, routes, learning, calibration, map library (shown when NOT in a trial,
//               or when the player starts the app again during one: bridge.dashboardForced)
//   pane      - the glanceable minimap. When: bridge.paneVisible (settings.ui.pane_mode: auto = from
//               the loading screen to the scoreboard, on, off). As what: an overlay (frameless, always
//               on top, never takes focus) or a normal window - flags and geometry are owned by
//               ui/pane_window.py, which switches them live.
QtObject {
    id: root

    property Window dashboard: DashboardWindow {
        visible: (bridge.mode !== "match" && bridge.mode !== "loading") || bridge.showDashboardInMatch
                 || bridge.dashboardForced
    }

    property Window pane: MinimapWindow {
        visible: bridge.paneVisible
    }
}
