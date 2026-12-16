import QtQuick
import QtQuick.Shapes

// A square dashboard button with a vector glyph (same look and states as ActionButton, outlined):
// play, pause, prev (to the previous event), next, undo, redo, left, right, up, down, plus, minus, fit. `label` is the accessible
// name - a glyph never stands alone for a screen reader. Keyboard: Tab focuses, Enter / Space activates.
FocusScope {
    id: ib
    property string glyph: "play"
    property string label: ""
    property bool enabledLook: true
    property bool primary: false
    signal clicked()
    width: 32
    height: 32
    activeFocusOnTab: enabledLook
    Accessible.role: Accessible.Button
    Accessible.name: label
    Keys.onSpacePressed: if (enabledLook) clicked()
    Keys.onReturnPressed: if (enabledLook) clicked()
    Keys.onEnterPressed: if (enabledLook) clicked()

    readonly property color ink: !enabledLook ? theme.textMute : primary ? theme.onLight : theme.text

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: !ib.enabledLook ? (ib.primary ? theme.surface2 : "transparent")
             : ib.primary ? (ma.pressed ? theme.pressed : ma.containsMouse ? theme.white : theme.player)
             : (ma.pressed ? theme.surface2 : ma.containsMouse ? theme.surfaceHover : "transparent")
        border.width: ib.activeFocus ? 2 : ib.primary ? 0 : 1
        border.color: ib.activeFocus ? theme.focusRing : theme.hairlineStrong
        Behavior on color { ColorAnimation { duration: 150 } }
    }

    // 14 x 14 glyph box, centred on whole pixels
    Item {
        x: 9; y: 9
        width: 14; height: 14

        // play: a triangle
        Shape {
            visible: ib.glyph === "play"
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: "transparent"
                fillColor: ib.ink
                startX: 3; startY: 1
                PathLine { x: 13; y: 7 }
                PathLine { x: 3; y: 13 }
                PathLine { x: 3; y: 1 }
            }
        }
        // pause: two bars
        Rectangle { visible: ib.glyph === "pause"; x: 3; y: 1; width: 3; height: 12; color: ib.ink }
        Rectangle { visible: ib.glyph === "pause"; x: 8; y: 1; width: 3; height: 12; color: ib.ink }
        // prev / next event: a bar and a triangle
        Rectangle { visible: ib.glyph === "prev"; x: 1; y: 2; width: 2; height: 10; color: ib.ink }
        Shape {
            visible: ib.glyph === "prev"
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: "transparent"
                fillColor: ib.ink
                startX: 13; startY: 2
                PathLine { x: 4; y: 7 }
                PathLine { x: 13; y: 12 }
                PathLine { x: 13; y: 2 }
            }
        }
        Rectangle { visible: ib.glyph === "next"; x: 11; y: 2; width: 2; height: 10; color: ib.ink }
        Shape {
            visible: ib.glyph === "next"
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: "transparent"
                fillColor: ib.ink
                startX: 1; startY: 2
                PathLine { x: 10; y: 7 }
                PathLine { x: 1; y: 12 }
                PathLine { x: 1; y: 2 }
            }
        }
        // undo / redo: a hooked arrow
        Shape {
            visible: ib.glyph === "undo" || ib.glyph === "redo"
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            transform: Scale { origin.x: 7; xScale: ib.glyph === "redo" ? -1 : 1 }
            ShapePath {
                strokeColor: ib.ink
                strokeWidth: 1.75
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                startX: 2; startY: 5
                PathLine { x: 9; y: 5 }
                PathArc { x: 9; y: 12; radiusX: 3.5; radiusY: 3.5 }
                PathLine { x: 5; y: 12 }
            }
            ShapePath {
                strokeColor: ib.ink
                strokeWidth: 1.75
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                startX: 5; startY: 2
                PathLine { x: 2; y: 5 }
                PathLine { x: 5; y: 8 }
            }
        }
        // plus / minus (zoom, size steps), fit (four corners: the whole map), up / down (chevrons)
        Rectangle { visible: ib.glyph === "plus" || ib.glyph === "minus"; x: 2; y: 6; width: 10; height: 2; color: ib.ink }
        Rectangle { visible: ib.glyph === "plus"; x: 6; y: 2; width: 2; height: 10; color: ib.ink }
        Shape {
            visible: ib.glyph === "fit"
            anchors.fill: parent
            ShapePath {
                strokeColor: ib.ink; strokeWidth: 1.5; fillColor: "transparent"; capStyle: ShapePath.SquareCap
                startX: 1; startY: 5
                PathLine { x: 1; y: 1 }
                PathLine { x: 5; y: 1 }
                PathMove { x: 9; y: 1 }
                PathLine { x: 13; y: 1 }
                PathLine { x: 13; y: 5 }
                PathMove { x: 13; y: 9 }
                PathLine { x: 13; y: 13 }
                PathLine { x: 9; y: 13 }
                PathMove { x: 5; y: 13 }
                PathLine { x: 1; y: 13 }
                PathLine { x: 1; y: 9 }
            }
        }
        Shape {
            visible: ib.glyph === "up" || ib.glyph === "down"
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            transform: Scale { origin.y: 7; yScale: ib.glyph === "down" ? -1 : 1 }
            ShapePath {
                strokeColor: ib.ink
                strokeWidth: 1.75
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                startX: 2; startY: 9
                PathLine { x: 7; y: 4 }
                PathLine { x: 12; y: 9 }
            }
        }
        // left / right: a chevron
        Shape {
            visible: ib.glyph === "left" || ib.glyph === "right"
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            transform: Scale { origin.x: 7; xScale: ib.glyph === "right" ? -1 : 1 }
            ShapePath {
                strokeColor: ib.ink
                strokeWidth: 1.75
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                startX: 9; startY: 2
                PathLine { x: 4; y: 7 }
                PathLine { x: 9; y: 12 }
            }
        }
    }

    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: ib.enabledLook
        enabled: ib.enabledLook
        cursorShape: Qt.PointingHandCursor
        onClicked: { ib.forceActiveFocus(); ib.clicked() }
    }
}
