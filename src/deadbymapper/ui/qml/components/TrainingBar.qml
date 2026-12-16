import QtQuick

// How well a map is trained (learning/readiness.py, docs/LEARNING.md "Map training"): a bar for the
// score 0..1 with hairline notches where the stages begin (Finds areas at 0.35, Locks on at 0.70), and
// the stage in words beside it (`showWord`). Meaning is never colour-only: the word, the fill length and
// the notches carry it; the colour only repeats it (amber learning, blue areas, green locks).
// An untouched map is an empty track - no friendly minimum.
Item {
    id: tb
    property var train: ({})          // {score, stage, level, limit, left, basis} from bridge.library
    property bool showWord: true
    property int barW: 64
    property int barH: 4
    readonly property real score: Math.max(0, Math.min(1, Number(tb.train.score || 0)))
    readonly property string stage: tb.train.stage || "No data"
    readonly property color ink: tb.stage === "Locks on" ? theme.genDone
                               : tb.stage === "Finds areas" ? theme.gate
                               : tb.stage === "Learning" ? theme.warn : theme.textMute

    implicitWidth: barW + (showWord ? 8 + word.implicitWidth : 0)
    implicitHeight: Math.max(barH, showWord ? 16 : 0)
    Accessible.role: Accessible.ProgressBar
    Accessible.name: "Map training: " + tb.stage + (tb.train.limit ? ". " + tb.train.limit : "")

    Rectangle {
        id: track
        y: Math.round((tb.height - tb.barH) / 2)
        width: tb.barW; height: tb.barH; radius: tb.barH / 2
        color: theme.surface2
        Rectangle {
            visible: tb.score > 0
            width: Math.max(tb.barH, Math.round(tb.score * parent.width)); height: parent.height; radius: parent.radius
            color: tb.ink
        }
        // the stage thresholds: where "Finds areas" and "Locks on" begin
        Repeater {
            model: [0.35, 0.70]
            Rectangle {
                x: Math.round(modelData * track.width); y: -1
                width: 1; height: track.height + 2
                color: theme.hairlineStrong
            }
        }
    }
    Text {
        id: word
        visible: tb.showWord
        x: tb.barW + 8
        width: Math.max(0, tb.width - x)
        height: tb.height
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
        text: tb.stage
        color: tb.stage === "No data" || tb.stage === "Outline only" ? theme.textMute : theme.text
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
    }
}
