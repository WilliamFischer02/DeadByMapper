import QtQuick
import QtQuick.Shapes
import QtQuick.Window

// 3-D map SCAFFOLD (ui/map3d; docs/research/2026-12-15/3_map3d.md). OFF and unreachable: no page
// instantiates it (tests/test_map3d.py pins that); only ui/map3d/proto.py renders it offscreen.
// Draws a painter-ordered draw list from ui/map3d/project.py: each face = one Shape (fill + 1 device-px
// edge on pixel centres, dashed for reference / ghost), holes as extra sub-paths (odd-even fill), lines
// stroked only. Colours arrive already resolved from theme tokens. The player marker is ALWAYS last.
Item {
    id: v
    clip: true

    property var faces: []
    property var playerPt: null      // [x, y] in this item's pixels, or null (no dot earned)
    property real playerHeading: -1

    readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
    readonly property int hairDev: Math.max(1, Math.floor(dpr))
    readonly property real hair: hairDev / dpr
    function crisp(c) { return (Math.round(c * dpr) + (hairDev % 2 ? 0.5 : 0)) / dpr }
    function ring(flat, closed) {
        var out = []
        for (var i = 0; i + 1 < flat.length; i += 2)
            out.push(Qt.point(crisp(flat[i]), crisp(flat[i + 1])))
        if (closed && flat.length >= 2)
            out.push(Qt.point(crisp(flat[0]), crisp(flat[1])))
        return out
    }
    function rings(face) {
        var out = [ring(face.p, !face.line)]
        for (var i = 0; i < (face.h || []).length; ++i)
            out.push(ring(face.h[i], true))
        return out
    }

    Repeater {
        objectName: "faces"
        model: v.faces
        Shape {
            anchors.fill: parent
            ShapePath {
                fillColor: modelData.fill
                fillRule: ShapePath.OddEvenFill
                strokeColor: modelData.stroke
                strokeWidth: v.hair
                strokeStyle: modelData.dash ? ShapePath.DashLine : ShapePath.SolidLine
                dashPattern: [3, 3]
                joinStyle: ShapePath.MiterJoin
                capStyle: ShapePath.FlatCap
                PathMultiline { paths: v.rings(modelData) }
            }
        }
    }

    PlayerMarker {
        objectName: "playerMarker"
        visible: !!v.playerPt
        x: v.playerPt ? v.playerPt[0] : 0
        y: v.playerPt ? v.playerPt[1] : 0
        heading: v.playerHeading
        poseStatus: "locked"
    }
}
