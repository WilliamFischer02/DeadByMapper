import QtQuick

// How well a map is trained (learning/readiness.py, docs/LEARNING.md "Map training"): a bar for the
// score 0..1 with notches where the stages begin (Finds areas at 0.35, Locks on at 0.70), the score in
// percent beside it (`showPct`, right-aligned in a fixed column so a list of them lines up) and the
// stage in words after that (`showWord`). Meaning is never colour-only: the number, the fill length,
// the notches and the word carry it; the colour only repeats it (amber learning, blue areas, green locks).
// An untouched map is an empty track and "0 %" - no friendly minimum.
Item {
    id: tb
    property var train: ({})          // {score, stage, level, limit, left, basis} from bridge.library
    property bool showWord: true
    property bool showPct: true
    property int barW: 120
    property int barH: 6
    property int pctSize: 12
    readonly property real score: Math.max(0, Math.min(1, Number(tb.train.score || 0)))
    readonly property int pct: Math.round(tb.score * 100)
    readonly property string pctText: tb.pct + " %"
    readonly property string stage: tb.train.stage || "No data"
    readonly property color ink: tb.stage === "Locks on" ? theme.genDone
                               : tb.stage === "Finds areas" ? theme.gate
                               : tb.stage === "Learning" ? theme.warn : theme.textMute
    readonly property int pctW: tb.showPct ? Math.ceil(pctMetrics.width) + 2 : 0
    readonly property int pctX: tb.barW > 0 ? tb.barW + 8 : 0
    readonly property int wordX: tb.showPct ? tb.pctX + tb.pctW + 10 : tb.barW + 8

    implicitWidth: (showPct ? pctX + pctW : barW) + (showWord ? wordX - (showPct ? pctX + pctW : barW) + word.implicitWidth : 0)
    implicitHeight: Math.max(barH, showWord || showPct ? 16 : 0)
    Accessible.role: Accessible.ProgressBar
    Accessible.name: "Map training: " + tb.pctText + ", " + tb.stage + (tb.train.limit ? ". " + tb.train.limit : "")

    TextMetrics {
        id: pctMetrics
        font.family: theme.font
        font.pixelSize: tb.pctSize
        font.weight: Font.DemiBold
        text: "100 %"
    }
    Rectangle {
        id: track
        visible: tb.barW > 0
        y: Math.round((tb.height - tb.barH) / 2)
        width: tb.barW; height: tb.barH; radius: Math.floor(tb.barH / 2)
        color: theme.surface2
        border.width: 1
        border.color: theme.hairline
        Rectangle {
            visible: tb.score > 0
            width: Math.max(tb.barH, Math.round(tb.score * parent.width)); height: parent.height; radius: parent.radius
            color: tb.ink
        }
        // the stage thresholds: where "Finds areas" and "Locks on" begin
        Repeater {
            model: [0.35, 0.70]
            Rectangle {
                x: Math.round(modelData * track.width); y: -2
                width: 1; height: track.height + 4
                color: theme.hairlineStrong
            }
        }
    }
    Text {
        id: pctLabel
        objectName: "trainingPct"
        visible: tb.showPct
        x: tb.pctX
        width: tb.pctW
        height: tb.height
        horizontalAlignment: Text.AlignRight
        verticalAlignment: Text.AlignVCenter
        text: tb.pctText
        color: tb.pct > 0 ? theme.text : theme.textMute
        font.family: theme.font
        font.pixelSize: tb.pctSize
        font.weight: Font.DemiBold
    }
    Text {
        id: word
        visible: tb.showWord
        x: tb.wordX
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
