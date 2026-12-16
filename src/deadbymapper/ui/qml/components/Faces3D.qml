import QtQuick
import QtQuick.Shapes
import QtQuick.Window

// One painter-ordered layer of the 3-D map (ui/map3d/live.py; docs/UI_DESIGN.md "3-D map"). The faces come in
// PLAN METRES of the oblique projection - (x + ax z, y - ay z) - so this layer maps them with the canvas's own
// ground affine (px = ox + u s, py = oy + v s) and lines up with every 2-D layer. Each face is one Shape: a fill
// (already a theme token, shaded per facing) and a 1 device-px edge on pixel centres, dashed for reference /
// ghost; holes are odd-even sub-paths; lines are stroked only. The list is replaced only when the bridge
// rebuilt it (a change), never per frame.
Item {
    id: f3
    property var faces: []
    property real s: 1
    property real ox: 0
    property real oy: 0

    readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
    readonly property int hairDev: Math.max(1, Math.floor(dpr))
    readonly property real hair: hairDev / dpr
    function crisp(c) { return (Math.round(c * dpr) + (hairDev % 2 ? 0.5 : 0)) / dpr }
    function ring(flat, closed) {
        var out = []
        for (var i = 0; i + 1 < flat.length; i += 2)
            out.push(Qt.point(crisp(f3.ox + flat[i] * f3.s), crisp(f3.oy + flat[i + 1] * f3.s)))
        if (closed && flat.length >= 2)
            out.push(Qt.point(crisp(f3.ox + flat[0] * f3.s), crisp(f3.oy + flat[1] * f3.s)))
        return out
    }
    function rings(face) {
        var out = [ring(face.p, !face.line)]
        for (var i = 0; i < (face.h || []).length; ++i)
            out.push(ring(face.h[i], true))
        return out
    }

    Repeater {
        model: f3.faces
        Shape {
            anchors.fill: parent
            ShapePath {
                fillColor: modelData.fill
                fillRule: ShapePath.OddEvenFill
                strokeColor: modelData.stroke
                strokeWidth: f3.hair
                strokeStyle: modelData.dash ? ShapePath.DashLine : ShapePath.SolidLine
                dashPattern: [3, 3]
                joinStyle: ShapePath.MiterJoin
                capStyle: ShapePath.FlatCap
                PathMultiline { paths: f3.rings(modelData) }
            }
        }
    }
}
