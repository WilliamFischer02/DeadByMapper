import QtQuick
import QtQuick.Shapes

// How well-established a piece of learned knowledge is: a word + a short bar, never a percentage.
// Trend from the latest digest: a small up chevron (grew) or down chevron (shrank), shape-coded.
Item {
    id: lm
    property real level: 0      // 0..1
    property real trend: 0
    readonly property string word: level >= 0.67 ? "Solid" : level >= 0.34 ? "Getting there" : "Just started"
    width: 96
    height: 32

    Text {
        anchors.right: parent.right
        y: 0
        height: 16
        verticalAlignment: Text.AlignVCenter
        text: lm.word
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 11
    }
    Shape {
        visible: Math.abs(lm.trend) >= 0.005
        x: 0; y: 21
        width: 8; height: 6
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: lm.trend > 0 ? theme.genDone : theme.warn
            strokeWidth: 1.5
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            startX: 1; startY: lm.trend > 0 ? 5 : 1
            PathLine { x: 4; y: lm.trend > 0 ? 1 : 5 }
            PathLine { x: 7; y: lm.trend > 0 ? 5 : 1 }
        }
    }
    Rectangle {
        id: track
        x: 16; y: 22
        width: lm.width - 16; height: 4
        radius: 2
        color: theme.surface2
        Rectangle {
            width: Math.max(4, Math.round(track.width * Math.max(0, Math.min(1, lm.level))))
            height: parent.height
            radius: 2
            color: theme.gate
        }
    }
}
