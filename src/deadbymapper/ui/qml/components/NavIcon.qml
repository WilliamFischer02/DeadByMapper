import QtQuick
import QtQuick.Shapes

// Rail icons, drawn as 18 px vector strokes (crisp at every scale, one family: 1.5 px, round caps).
//   live      - a ring with the "you" dot (the pane)
//   maps      - a folded map
//   calibrate - a crosshair
Shape {
    id: ic
    property string kind: "live"
    property color ink: theme.textDim
    width: 18; height: 18
    preferredRendererType: Shape.CurveRenderer

    ShapePath {
        strokeColor: ic.kind === "live" ? ic.ink : "transparent"
        strokeWidth: 1.5
        fillColor: "transparent"
        PathAngleArc { centerX: 9; centerY: 9; radiusX: 7.25; radiusY: 7.25; startAngle: 0; sweepAngle: 360 }
    }
    ShapePath {
        strokeColor: "transparent"
        fillColor: ic.kind === "live" ? ic.ink : "transparent"
        PathAngleArc { centerX: 9; centerY: 9; radiusX: 2.5; radiusY: 2.5; startAngle: 0; sweepAngle: 360 }
    }
    ShapePath {
        strokeColor: ic.kind === "maps" ? ic.ink : "transparent"
        strokeWidth: 1.5
        fillColor: "transparent"
        joinStyle: ShapePath.RoundJoin
        capStyle: ShapePath.RoundCap
        startX: 1.75; startY: 3.5
        PathLine { x: 6.5; y: 1.75 }
        PathLine { x: 11.5; y: 3.5 }
        PathLine { x: 16.25; y: 1.75 }
        PathLine { x: 16.25; y: 14.5 }
        PathLine { x: 11.5; y: 16.25 }
        PathLine { x: 6.5; y: 14.5 }
        PathLine { x: 1.75; y: 16.25 }
        PathLine { x: 1.75; y: 3.5 }
        PathMove { x: 6.5; y: 1.75 }
        PathLine { x: 6.5; y: 14.5 }
        PathMove { x: 11.5; y: 3.5 }
        PathLine { x: 11.5; y: 16.25 }
    }
    ShapePath {
        strokeColor: ic.kind === "calibrate" ? ic.ink : "transparent"
        strokeWidth: 1.5
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        PathAngleArc { centerX: 9; centerY: 9; radiusX: 5.5; radiusY: 5.5; startAngle: 0; sweepAngle: 360 }
        PathMove { x: 9; y: 0.75 }
        PathLine { x: 9; y: 4.5 }
        PathMove { x: 9; y: 13.5 }
        PathLine { x: 9; y: 17.25 }
        PathMove { x: 0.75; y: 9 }
        PathLine { x: 4.5; y: 9 }
        PathMove { x: 13.5; y: 9 }
        PathLine { x: 17.25; y: 9 }
    }
}
