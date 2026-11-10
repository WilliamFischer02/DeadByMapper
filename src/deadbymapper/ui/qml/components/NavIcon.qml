import QtQuick
import QtQuick.Shapes

// Rail icons: 24 px vector strokes, one family (1.75 px, round caps and joins), crisp at every scale.
// Each glyph borrows the app's own marker language so it is recognised, not learned:
//   live      the pane: ring + "you" dot + heading chevron
//   routes    a route from a start ring to a generator diamond
//   learning  three rising bars (the level meters of what has been learned)
//   calibrate a mouse (the page is the mouse turn rate)
//   maps      a folded map
//   pane      the minimap window; `off` crosses it out
Shape {
    id: ic
    property string kind: "live"
    property color ink: theme.textDim
    property bool off: false
    property color bg: theme.rail  // what the icon sits on (the slash cuts a gap of it)
    readonly property real sw: 1.75
    width: 24; height: 24
    preferredRendererType: Shape.CurveRenderer

    // ---- live
    ShapePath {
        strokeColor: ic.kind === "live" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        PathAngleArc { centerX: 12; centerY: 12; radiusX: 9.5; radiusY: 9.5; startAngle: 0; sweepAngle: 360 }
    }
    ShapePath {
        strokeColor: "transparent"
        fillColor: ic.kind === "live" ? ic.ink : "transparent"
        PathAngleArc { centerX: 12; centerY: 13.5; radiusX: 2.75; radiusY: 2.75; startAngle: 0; sweepAngle: 360 }
    }
    ShapePath {
        strokeColor: ic.kind === "live" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        startX: 8.75; startY: 8.75
        PathLine { x: 12; y: 6 }
        PathLine { x: 15.25; y: 8.75 }
    }

    // ---- routes: start ring, S-curve, generator diamond
    ShapePath {
        strokeColor: ic.kind === "routes" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        PathAngleArc { centerX: 5.5; centerY: 18.5; radiusX: 2.5; radiusY: 2.5; startAngle: 0; sweepAngle: 360 }
        PathMove { x: 8; y: 18.5 }
        PathCubic { x: 15; y: 7.5; control1X: 19; control1Y: 18.5; control2X: 5; control2Y: 7.5 }
    }
    ShapePath {
        strokeColor: ic.kind === "routes" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: ic.kind === "routes" ? ic.ink : "transparent"
        joinStyle: ShapePath.MiterJoin
        startX: 19; startY: 3.5
        PathLine { x: 22; y: 6.5 }
        PathLine { x: 19; y: 9.5 }
        PathLine { x: 16; y: 6.5 }
        PathLine { x: 19; y: 3.5 }
    }

    // ---- learning: rising bars on a baseline
    ShapePath {
        strokeColor: ic.kind === "learning" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        PathRectangle { x: 3.5; y: 14; width: 4; height: 6.5; radius: 1 }
        PathRectangle { x: 10; y: 9; width: 4; height: 11.5; radius: 1 }
        PathRectangle { x: 16.5; y: 3.5; width: 4; height: 17; radius: 1 }
    }

    // ---- calibrate: a mouse (body, button split, wheel)
    ShapePath {
        strokeColor: ic.kind === "calibrate" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        PathRectangle { x: 6; y: 2.5; width: 12; height: 19; radius: 6 }
        PathMove { x: 6; y: 10 }
        PathLine { x: 18; y: 10 }
        PathMove { x: 12; y: 2.5 }
        PathLine { x: 12; y: 10 }
    }

    // ---- maps: folded map
    ShapePath {
        strokeColor: ic.kind === "maps" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        joinStyle: ShapePath.RoundJoin
        capStyle: ShapePath.RoundCap
        startX: 2.5; startY: 5
        PathLine { x: 8.5; y: 2.75 }
        PathLine { x: 15.5; y: 5 }
        PathLine { x: 21.5; y: 2.75 }
        PathLine { x: 21.5; y: 19 }
        PathLine { x: 15.5; y: 21.25 }
        PathLine { x: 8.5; y: 19 }
        PathLine { x: 2.5; y: 21.25 }
        PathLine { x: 2.5; y: 5 }
        PathMove { x: 8.5; y: 2.75 }
        PathLine { x: 8.5; y: 19 }
        PathMove { x: 15.5; y: 5 }
        PathLine { x: 15.5; y: 21.25 }
    }

    // ---- pane: the minimap window (header bar + a dot); crossed out when off
    ShapePath {
        strokeColor: ic.kind === "pane" ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        PathRectangle { x: 3; y: 4; width: 18; height: 16; radius: 3 }
        PathMove { x: 3; y: 8.5 }
        PathLine { x: 21; y: 8.5 }
    }
    ShapePath {
        strokeColor: "transparent"
        fillColor: ic.kind === "pane" && !ic.off ? ic.ink : "transparent"
        PathAngleArc { centerX: 12; centerY: 14.25; radiusX: 2.25; radiusY: 2.25; startAngle: 0; sweepAngle: 360 }
    }
    ShapePath {
        // a rail-coloured gap under the slash keeps it readable where it crosses the outline
        strokeColor: ic.kind === "pane" && ic.off ? ic.bg : "transparent"
        strokeWidth: ic.sw + 3
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        startX: 4; startY: 21.5
        PathLine { x: 20; y: 2.5 }
    }
    ShapePath {
        strokeColor: ic.kind === "pane" && ic.off ? ic.ink : "transparent"
        strokeWidth: ic.sw
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        startX: 4; startY: 21.5
        PathLine { x: 20; y: 2.5 }
    }
}
