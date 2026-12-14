import QtQuick
import QtQuick.Shapes

// The legend for reference material on a map: a dashed square (exactly how reference squares and
// structures are drawn) + "reference layout". Reference = ONE published arrangement, not this trial.
Row {
    id: lg
    property real k: 1
    property int px: Math.round(10 * k)
    readonly property int g: Math.round(10 * k)  // glyph size
    spacing: Math.round(5 * k)
    height: Math.round(16 * k)

    Item {
        width: lg.g; height: lg.height
        Shape {
            anchors.verticalCenter: parent.verticalCenter
            width: parent.width; height: parent.width
            ShapePath {
                fillColor: "transparent"
                strokeColor: theme.refStroke
                strokeWidth: 1
                strokeStyle: ShapePath.DashLine
                dashPattern: [2, 2]
                startX: 0.5; startY: 0.5
                PathLine { x: lg.g - 0.5; y: 0.5 }
                PathLine { x: lg.g - 0.5; y: lg.g - 0.5 }
                PathLine { x: 0.5; y: lg.g - 0.5 }
                PathLine { x: 0.5; y: 0.5 }
            }
        }
    }
    Text {
        height: lg.height
        verticalAlignment: Text.AlignVCenter
        text: "reference, may differ"
        color: theme.textMute
        font.family: theme.font
        font.pixelSize: lg.px
    }
}
