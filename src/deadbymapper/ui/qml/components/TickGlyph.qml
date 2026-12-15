import QtQuick
import QtQuick.Shapes

// The glyph of one moment on a trial's timeline (Routes page: scrubber and event list), in the app's
// marker language - shape first, colour second:
//   stop_generator   orange diamond (a repair)          mark_*          the hotkey glyphs (MarkGlyph)
//   stop_exit_gate   gate bar                           status_downed   hollow bar
//   stop_*           small grey dot (heal, unhook ...)  status_carried  half-height bar
//   gen_done         green diamond with a tick          status_hooked   full bar
//   gates_powered    gate bar on a gate-blue ring       gate_opened     hollow gate bar
//   place_pallet     the dropped-pallet board           place_vault     the vault arc (window or pallet)
//   place_basement   the stairs-down glyph              (PlaceGlyph: the pane's own markers)
Item {
    id: tg
    property string kind: ""
    property real g: 10
    width: g
    height: g
    readonly property bool isMark: kind.indexOf("mark_") === 0
    readonly property bool isPlace: kind.indexOf("place_") === 0

    MarkGlyph {
        visible: tg.isMark
        anchors.fill: parent
        g: tg.g
        kind: tg.kind.substring(5)
    }
    PlaceGlyph {
        visible: tg.isPlace
        anchors.fill: parent
        g: tg.g
        kind: tg.kind.substring(6)
    }
    GenMarker {
        visible: tg.kind === "stop_generator" || tg.kind === "gen_done"
        size: tg.g
        genState: tg.kind === "gen_done" ? "completed" : "spawned"
    }
    Rectangle {
        visible: tg.kind === "stop_exit_gate" || tg.kind === "gates_powered" || tg.kind === "gate_opened"
        anchors.verticalCenter: parent.verticalCenter
        width: tg.g
        height: Math.max(4, Math.round(tg.g * 0.4))
        radius: 1
        color: tg.kind === "gate_opened" ? "transparent" : theme.gate
        border.color: tg.kind === "gate_opened" ? theme.gate : theme.onLight
        border.width: 1
    }
    Rectangle {
        visible: tg.kind === "gates_powered"
        anchors.centerIn: parent
        width: tg.g + 6; height: width; radius: width / 2
        color: "transparent"
        border.color: theme.gate
        border.width: 1
    }
    Rectangle {
        visible: tg.kind.indexOf("stop_") === 0 && tg.kind !== "stop_generator" && tg.kind !== "stop_exit_gate"
        anchors.centerIn: parent
        width: Math.round(tg.g * 0.6); height: width; radius: width / 2
        color: theme.minor
        border.color: theme.onLight
        border.width: 1
    }
    Rectangle {
        visible: tg.kind.indexOf("status_") === 0
        anchors.verticalCenter: parent.verticalCenter
        width: tg.g
        height: tg.kind === "status_carried" ? Math.round(tg.g * 0.4) : Math.round(tg.g * 0.7)
        radius: 1
        color: tg.kind === "status_downed" ? "transparent" : theme.danger
        border.color: theme.danger
        border.width: 1
    }
}
