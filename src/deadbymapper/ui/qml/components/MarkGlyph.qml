import QtQuick
import QtQuick.Shapes

// A small glyph for a hotkey mark / a noted find, in the pane's chrome (never on the map). Same shape
// language as the map markers, so it is recognised rather than read:
//   generator  solid orange diamond with a dark keyline
//   exit_gate  the gate bar: a gate-blue bar on a dark keyline
//   note       a flag (F8 "note this moment"), `player` ink
//   floor_change  three steps going up (F6 "I am changing floor here"), `player` ink
//   minimap    the pane: a square frame with the player's dot (F7 show / hide, key strip only)
// `g` = the glyph box in px (square); centred in it. Vector only: crisp at every scale.
Item {
    id: mg
    property string kind: "generator"
    property real g: 10
    width: g
    height: g

    Shape {
        visible: mg.kind === "generator"
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: theme.onLight
            strokeWidth: 1
            fillColor: theme.gen
            joinStyle: ShapePath.MiterJoin
            startX: mg.g / 2; startY: 0.5
            PathLine { x: mg.g - 0.5; y: mg.g / 2 }
            PathLine { x: mg.g / 2; y: mg.g - 0.5 }
            PathLine { x: 0.5; y: mg.g / 2 }
            PathLine { x: mg.g / 2; y: 0.5 }
        }
    }
    Rectangle {
        visible: mg.kind === "exit_gate"
        anchors.verticalCenter: parent.verticalCenter
        width: parent.width
        height: Math.max(4, Math.round(mg.g * 0.45))
        radius: 1
        color: theme.gate
        border.color: theme.onLight
        border.width: 1
    }
    Shape {
        visible: mg.kind === "note"
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: theme.player
            strokeWidth: 1.5
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            startX: mg.g * 0.25; startY: mg.g
            PathLine { x: mg.g * 0.25; y: 0 }
        }
        ShapePath {
            strokeColor: "transparent"
            fillColor: theme.player
            startX: mg.g * 0.25 + 0.75; startY: 0.5
            PathLine { x: mg.g - 0.5; y: mg.g * 0.28 }
            PathLine { x: mg.g * 0.25 + 0.75; y: mg.g * 0.56 }
            PathLine { x: mg.g * 0.25 + 0.75; y: 0.5 }
        }
    }
    // minimap (F7 show / hide): the pane itself - a square frame with the player's dot in it
    Rectangle {
        visible: mg.kind === "minimap"
        anchors.fill: parent
        color: "transparent"
        border.color: theme.textDim
        border.width: 1
        radius: 1
        Rectangle {
            anchors.centerIn: parent
            width: Math.max(2, 2 * Math.round(mg.g * 0.15)); height: width; radius: width / 2
            color: theme.player
        }
    }
    Shape {
        visible: mg.kind === "floor_change"
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: theme.player
            strokeWidth: 1.5
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            joinStyle: ShapePath.MiterJoin
            startX: 0.5; startY: mg.g - 0.75
            PathLine { x: mg.g / 3; y: mg.g - 0.75 }
            PathLine { x: mg.g / 3; y: mg.g * 0.6 }
            PathLine { x: mg.g * 2 / 3; y: mg.g * 0.6 }
            PathLine { x: mg.g * 2 / 3; y: mg.g * 0.25 }
            PathLine { x: mg.g - 0.5; y: mg.g * 0.25 }
        }
    }
}
