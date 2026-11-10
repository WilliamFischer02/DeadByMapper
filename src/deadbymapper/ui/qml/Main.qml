import QtQuick
import QtQuick.Window

// Two windows, one app:
//   dashboard - game link, sensors, calibration, map library (shown when NOT in a trial)
//   pane      - the glanceable minimap (shown from the loading screen to the scoreboard; frameless,
//               always on top, never takes focus)
QtObject {
    id: root

    property Window dashboard: DashboardWindow {
        visible: (bridge.mode !== "match" && bridge.mode !== "loading") || bridge.showDashboardInMatch
    }

    property Window pane: MinimapWindow {
        visible: bridge.mode === "loading" || bridge.mode === "match" || bridge.mode === "review"
    }
}
