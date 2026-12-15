import QtQuick

// What was found or marked this trial but is NOT on the map (no position earned yet): one glyph per find,
// in the pane's footer - "◆◆◆ ▬ noted". Counted by repetition, never a second number (one number per
// pane: gens left), and it never says where anything is. bridge.noted = {generator: n, exit_gate: m}.
Row {
    id: nt
    property int gens: 0
    property int gates: 0
    property real k: 1
    readonly property int g: Math.round(9 * k)
    readonly property int maxEach: 7
    spacing: Math.round(6 * k)
    height: Math.round(16 * k)

    Row {
        visible: nt.gens > 0
        spacing: Math.round(3 * nt.k)
        anchors.verticalCenter: parent.verticalCenter
        Repeater {
            model: Math.min(nt.gens, nt.maxEach)
            MarkGlyph { kind: "generator"; g: nt.g }
        }
    }
    Row {
        visible: nt.gates > 0
        spacing: Math.round(3 * nt.k)
        anchors.verticalCenter: parent.verticalCenter
        Repeater {
            model: Math.min(nt.gates, nt.maxEach)
            MarkGlyph { kind: "exit_gate"; g: Math.round(12 * nt.k) }
        }
    }
    Text {
        height: nt.height
        verticalAlignment: Text.AlignVCenter
        text: (nt.gens > nt.maxEach || nt.gates > nt.maxEach ? "+ " : "") + "noted"
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: Math.round(11 * nt.k)
    }
}
