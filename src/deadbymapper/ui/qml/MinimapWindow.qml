import QtQuick
import QtQuick.Window
import "components"

// The in-trial pane. Glance budget: < 1 s to answer "where am I / where's the next gen / how close
// is the killer". One number (gens left), one line of guidance, zero dialogs. Never takes focus.
//
// See-through "glass": the frame (header, footer, side rails) is `paneBase` at bridge.paneOpacity,
// the map viewport is lighter still (x paneViewportK), so the game picture shows through. Markers
// and text are always fully opaque. Flat alpha only: no blur, no acrylic (docs/UI_DESIGN.md).
Window {
    id: pane
    width: theme.paneW
    height: theme.paneH
    x: Screen.width - width - 24
    y: 72
    color: "transparent"
    title: "DeadByMapper - Minimap"
    flags: Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
           | (bridge.clickThrough ? Qt.WindowTransparentForInput : 0)

    readonly property var pl: bridge.player
    readonly property var hud: bridge.hud
    readonly property var terror: bridge.terror
    readonly property string st: pl.status || "no_map"
    readonly property bool loading: bridge.mode === "loading"
    readonly property bool review: bridge.mode === "review"
    readonly property string outcome: hud.outcome || ""
    readonly property bool over: review || outcome !== ""
    readonly property bool gates: hud.gatesPowered === true && !over
    readonly property bool busy: loading || (!over && (st === "no_fix" || st === "searching" || st === "converging" || st === "lost"))

    // glass
    readonly property color base: theme.paneBase
    readonly property color frameFill: Qt.rgba(base.r, base.g, base.b, bridge.paneOpacity)
    readonly property color viewFill: Qt.rgba(base.r, base.g, base.b, bridge.paneOpacity * theme.paneViewportK)
    // viewport rectangle (4 px grid, so edges land on whole device pixels at 100-200 %)
    readonly property int vx: 8
    readonly property int vy: 64
    readonly property int vw: width - 16
    readonly property int vh: height - 36 - vy

    function statusText() {
        if (loading) return "LOADING"
        if (outcome === "escaped") return "ESCAPED"
        if (outcome === "dead") return "DIED"
        if (review) return "TRIAL OVER"
        switch (st) {
        case "locked": return "LOCKED"
        case "converging": return "LOCATING"
        case "searching": return "LOCATING"
        case "no_fix": return "NO FIX YET"
        case "lost": return "RE-LOCATING"
        default: return "BREADCRUMB"
        }
    }
    function hint() {
        if (loading) return bridge.map.name ? "Loading into " + bridge.map.name + " — the pane is ready"
                                            : "Loading into a trial — the map appears once it is identified"
        if (outcome === "escaped") return "You escaped — this was your route"
        if (outcome === "dead") return "You died — this was your route"
        if (review) return "Trial over — this was your route"
        // A distance is only ever stated for a calibrated heartbeat model; otherwise "near" is the truth.
        var near = terror.calibrated === false ? "Heartbeat — the killer is near"
                                               : "Heartbeat — killer within " + Math.round(terror.outer) + " m"
        if (terror.active && terror.chase) return terror.calibrated === false ? "Chase" : "Chase — killer inside " + Math.round(terror.outer) + " m"
        if (gates) return "Exit gates powered — get to a gate"
        if (!bridge.map.id) return terror.active ? near : "Reading the map name — it shows as the trial starts"
        if (bridge.map.status === "stub")
            return terror.active && terror.tier >= 2 ? near : "No layout data for this map yet — breadcrumb only"
        if (terror.active && (terror.tier >= 2 || terror.calibrated === false) && st !== "locked") return near
        // Locating never asks for anything in game: the route itself narrows it down.
        if (st === "no_fix") return "Locating — keep playing, your route narrows it down"
        if (st === "searching" || st === "converging") return "Narrowing down — every turn and generator helps"
        if (st === "lost") return "Uncertain again — re-locating from your route"
        if (hud.next) return "Next gen ringed — " + hud.nextReason
        return ""
    }

    Item {
        id: card
        anchors.fill: parent

        // ---- glass: frame at paneOpacity around a lighter viewport (abutting, never overlapping)
        Rectangle {
            x: 0; y: 0; width: pane.width; height: pane.vy
            topLeftRadius: theme.radius; topRightRadius: theme.radius
            color: pane.frameFill
        }
        Rectangle {
            x: 0; y: pane.vy + pane.vh; width: pane.width; height: pane.height - y
            bottomLeftRadius: theme.radius; bottomRightRadius: theme.radius
            color: pane.frameFill
        }
        Rectangle { x: 0; y: pane.vy; width: pane.vx; height: pane.vh; color: pane.frameFill }
        Rectangle { x: pane.vx + pane.vw; y: pane.vy; width: pane.width - x; height: pane.vh; color: pane.frameFill }
        Rectangle { x: pane.vx; y: pane.vy; width: pane.vw; height: pane.vh; color: pane.viewFill }
        // hairline border; turns gate blue once the exit gates are powered
        Rectangle {
            anchors.fill: parent
            radius: theme.radius
            color: "transparent"
            border.color: pane.gates ? theme.gateEdge : theme.hairline
            border.width: 1
        }

        // Every box sits on the 4 px grid, so at 125/150/175 % edges still land on whole device pixels.
        Item {
            id: header
            anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: 16; rightMargin: 16; topMargin: 12 }
            height: 40

            Text {
                id: mapName
                y: 0
                width: header.width - 88
                height: 18
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: (bridge.map.name || (pane.loading ? "Loading into trial" : "Map unknown")).toUpperCase()
                color: theme.text
                font.family: theme.font
                font.pixelSize: 12
                font.weight: Font.DemiBold
                font.letterSpacing: 1.1
            }
            // learn mode: one tiny dot while picture + sound are being recorded
            Rectangle {
                visible: bridge.learn.recording === true
                x: Math.min(mapName.contentWidth, mapName.width) + 8
                y: 6
                width: 6; height: 6; radius: 3
                color: theme.rec
            }
            Rectangle {
                id: pip
                x: 0; y: 26
                width: 8; height: 8; radius: 4
                color: (pane.st === "locked" && !pane.loading) || pane.outcome === "escaped" ? theme.player : "transparent"
                border.color: (pane.st === "locked" && !pane.loading) || pane.outcome === "escaped" ? theme.player : theme.textDim
                border.width: 1.5
                SequentialAnimation on opacity {
                    running: pane.busy
                    loops: Animation.Infinite
                    NumberAnimation { to: 0.25; duration: 700; easing.type: Easing.InOutSine }
                    NumberAnimation { to: 1.0; duration: 700; easing.type: Easing.InOutSine }
                    onStopped: pip.opacity = 1
                }
            }
            Text {
                id: statusWord
                x: 16; y: 22
                height: 16
                verticalAlignment: Text.AlignVCenter
                text: pane.statusText()
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 11
                font.letterSpacing: 0.8
            }
            // survivors: 4 pips, a hollow ring per survivor lost. Only once someone is lost (calm).
            Row {
                visible: (pane.hud.survivorsLost || 0) > 0 && !pane.loading
                x: Math.ceil(statusWord.x + statusWord.contentWidth) + 12
                y: 27
                spacing: 4
                Repeater {
                    model: 4
                    Rectangle {
                        width: 6; height: 6; radius: 3
                        readonly property bool lost: index >= 4 - (pane.hud.survivorsLost || 0)
                        color: lost ? "transparent" : theme.textDim
                        border.color: lost ? theme.textMute : theme.textDim
                        border.width: 1
                    }
                }
            }
            GenCounter {
                anchors.right: parent.right
                y: 4
                visible: !pane.loading
                count: pane.hud.gensRemaining === undefined ? -1 : pane.hud.gensRemaining
                confirmed: pane.hud.gensConfirmed !== false
                gates: pane.gates
            }
            DragHandler {
                target: null
                onActiveChanged: if (active) pane.startSystemMove()
            }
        }

        // heartbeat tier without a dot: 3 segments under the header (hidden while silent)
        TerrorMeter {
            x: 16; y: 56
            width: pane.width - 32
            active: pane.terror.active === true && !pane.over && !pane.loading
            tier: pane.terror.tier || 0
            chase: pane.terror.chase === true
            bpm: pane.terror.bpm || 0
            calibrated: pane.terror.calibrated !== false
        }

        MapCanvas {
            id: canvas
            objectName: "mapCanvas"
            x: pane.vx; y: pane.vy; width: pane.vw; height: pane.vh
            opacity: pane.loading ? 0.6 : 1.0
        }

        Text {
            id: footer
            anchors { left: parent.left; right: parent.right; bottom: parent.bottom; leftMargin: 16; rightMargin: 16; bottomMargin: 10 }
            height: 16
            verticalAlignment: Text.AlignVCenter
            text: pane.hint()
            color: pane.gates ? theme.gate : theme.textDim
            font.family: theme.font
            font.pixelSize: 11
            font.weight: pane.gates ? Font.DemiBold : Font.Normal
            elide: Text.ElideRight
        }
    }
}
