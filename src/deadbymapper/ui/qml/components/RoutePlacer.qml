import QtQuick
import QtQuick.Shapes

// One trial's route on its map, to be dragged and turned into place (Routes page, outside trials).
// The route is in its own frame (origin = spawn, metres, +y down); its placement is (x0, y0, psi):
//     map = R(psi) @ route_point + (x0, y0)      (R clockwise in the y-down frame, learning/placement.py)
// Turning happens about the route's centroid (what the eye expects), and the centroid is clamped to
// the map's box, so the route can never be lost off the map.
// Input: drag anywhere = move; the round handle = turn; wheel = turn 5 degrees (Shift: 1);
// keyboard (when focused): arrows move 1 m (Shift: 5 m), [ and ] turn 5 degrees.
FocusScope {
    id: rp
    property var route: ({})
    property var view: ({})
    property real x0: 0
    property real y0: 0
    property real psi: 0
    signal edited()

    readonly property var pts: route && route.route ? route.route : []
    readonly property real cx: route && route.centroid ? route.centroid.x : 0
    readonly property real cy: route && route.centroid ? route.centroid.y : 0
    readonly property real rad: psi * Math.PI / 180
    readonly property real cosr: Math.cos(rad)
    readonly property real sinr: Math.sin(rad)
    function mx(x, y) { return cosr * x - sinr * y + x0 }
    function my(x, y) { return sinr * x + cosr * y + y0 }
    readonly property real cmx: mx(cx, cy)
    readonly property real cmy: my(cx, cy)
    // the route's reach from its centroid (metres): sizes the turn handle's arm
    readonly property real reach: {
        var r = 0
        for (var i = 0; i < pts.length; ++i)
            r = Math.max(r, Math.hypot(pts[i].x - cx, pts[i].y - cy))
        return r
    }
    readonly property bool hasMap: base.hasMap

    function place(start) {
        x0 = start ? start.x0 : 0
        y0 = start ? start.y0 : 0
        psi = start ? start.psi : 0
        clampCentroid()
    }
    function clampCentroid() {
        if (!base.hasMap) return
        var nx = Math.min(Math.max(cmx, 0), base.mapW), ny = Math.min(Math.max(cmy, 0), base.mapH)
        x0 += nx - cmx
        y0 += ny - cmy
    }
    function turnTo(deg) {
        var Cx = cmx, Cy = cmy
        var p = Math.round((((deg % 360) + 360) % 360) * 10) / 10
        var c = Math.cos(p * Math.PI / 180), s = Math.sin(p * Math.PI / 180)
        x0 = Cx - (c * cx - s * cy)
        y0 = Cy - (s * cx + c * cy)
        psi = p
        edited()
    }
    function turnBy(d) { turnTo(psi + d) }
    function moveBy(dxm, dym) {
        x0 += dxm
        y0 += dym
        clampCentroid()
        edited()
    }

    activeFocusOnTab: true
    clip: true
    Accessible.role: Accessible.Graphic
    Accessible.name: "Route on the map. Arrow keys move it, brackets turn it."
    Keys.onLeftPressed: (e) => moveBy(e.modifiers & Qt.ShiftModifier ? -5 : -1, 0)
    Keys.onRightPressed: (e) => moveBy(e.modifiers & Qt.ShiftModifier ? 5 : 1, 0)
    Keys.onUpPressed: (e) => moveBy(0, e.modifiers & Qt.ShiftModifier ? -5 : -1)
    Keys.onDownPressed: (e) => moveBy(0, e.modifiers & Qt.ShiftModifier ? 5 : 1)
    Keys.onPressed: (e) => {
        if (e.key === Qt.Key_BracketLeft) { turnBy(-5); e.accepted = true }
        else if (e.key === Qt.Key_BracketRight) { turnBy(5); e.accepted = true }
    }

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: theme.bg
        border.width: rp.activeFocus ? 2 : 1
        border.color: rp.activeFocus ? theme.focusRing : theme.hairline
    }

    MapCanvas {
        id: base
        anchors.fill: parent
        anchors.margins: 2
        live: false
        glass: 1.0
        mapData: rp.view && rp.view.map ? rp.view.map : ({})
        under: rp.view && rp.view.underlay ? rp.view.underlay : ({})
    }

    Item {
        id: ovl
        anchors.fill: base
        visible: base.hasMap
        function toX(x, y) { return base.px(rp.mx(x, y)) }
        function toY(x, y) { return base.py(rp.my(x, y)) }

        // drag anywhere to move; the wheel turns
        MouseArea {
            id: mover
            anchors.fill: parent
            property real lx: 0
            property real ly: 0
            cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
            onPressed: (m) => { lx = m.x; ly = m.y; rp.forceActiveFocus() }
            onPositionChanged: (m) => {
                if (!pressed) return
                rp.moveBy((m.x - lx) / base.s, (m.y - ly) / base.s)
                lx = m.x; ly = m.y
            }
            onWheel: (w) => rp.turnBy((w.angleDelta.y > 0 ? 1 : -1) * (w.modifiers & Qt.ShiftModifier ? 1 : 5))
        }

        // the map's own candidate spots (hollow, faint): a well-placed route's stops sit on them
        Repeater {
            model: rp.view && rp.view.gens ? rp.view.gens : []
            GenMarker {
                size: 10
                x: Math.round(base.px(modelData.x) - 5); y: Math.round(base.py(modelData.y) - 5)
                genState: "candidate"
                opacity: 0.7
            }
        }
        Repeater {
            model: rp.view && rp.view.gates ? rp.view.gates : []
            GateMarker {
                x: Math.round(base.px(modelData.x)); y: Math.round(base.py(modelData.y))
                gateState: "candidate"
                facing: modelData.facing
                calm: true
            }
        }

        // the route
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.onLight
                strokeWidth: 4
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathPolyline { path: ovl.routePath }
            }
            ShapePath {
                strokeColor: theme.route
                strokeWidth: 2
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathPolyline { path: ovl.routePath }
            }
        }
        readonly property var routePath: {
            var out = []
            for (var i = 0; i < rp.pts.length; ++i)
                out.push(Qt.point(toX(rp.pts[i].x, rp.pts[i].y), toY(rp.pts[i].x, rp.pts[i].y)))
            return out
        }

        // spawn (route origin): a hollow ring in `player`
        Rectangle {
            visible: rp.pts.length > 0
            width: 12; height: 12; radius: 6
            x: Math.round(ovl.toX(0, 0) - 6); y: Math.round(ovl.toY(0, 0) - 6)
            color: theme.onLight
            border.color: theme.player
            border.width: 2
        }

        // stops, in the marker language: generator = diamond, exit gate = bar, others = small dot
        Repeater {
            model: rp.route && rp.route.stops ? rp.route.stops : []
            Item {
                x: Math.round(ovl.toX(modelData.x, modelData.y)); y: Math.round(ovl.toY(modelData.x, modelData.y))
                GenMarker {
                    visible: modelData.what === "generator"
                    size: 12
                    x: -6; y: -6
                    genState: "spawned"
                }
                GateMarker {
                    visible: modelData.what === "exit_gate"
                    gateState: "found"
                    calm: true
                }
                Rectangle {
                    visible: modelData.what !== "generator" && modelData.what !== "exit_gate"
                    x: -3; y: -3; width: 6; height: 6; radius: 3
                    color: theme.minor
                    border.color: theme.onLight
                    border.width: 1
                }
            }
        }

        // turn handle: an arm from the centroid to a round grip, pointing along the route's "up"
        // (shortened where needed so the grip never leaves the view)
        readonly property real armPx: {
            var want = Math.max(rp.reach * base.s + 20, 56)
            var cx = base.px(rp.cmx), cy = base.py(rp.cmy), dx = Math.sin(rp.rad), dy = -Math.cos(rp.rad), m = 16
            var t = want
            if (dx > 1e-6) t = Math.min(t, (width - m - cx) / dx)
            else if (dx < -1e-6) t = Math.min(t, (m - cx) / dx)
            if (dy > 1e-6) t = Math.min(t, (height - m - cy) / dy)
            else if (dy < -1e-6) t = Math.min(t, (m - cy) / dy)
            return Math.max(28, t)
        }
        readonly property real hx: base.px(rp.cmx) + Math.sin(rp.rad) * armPx
        readonly property real hy: base.py(rp.cmy) - Math.cos(rp.rad) * armPx
        Shape {
            anchors.fill: parent
            ShapePath {
                strokeColor: theme.textDim
                strokeWidth: 1
                strokeStyle: ShapePath.DashLine
                dashPattern: [3, 3]
                fillColor: "transparent"
                startX: base.px(rp.cmx); startY: base.py(rp.cmy)
                PathLine { x: ovl.hx; y: ovl.hy }
            }
        }
        Rectangle {
            x: Math.round(base.px(rp.cmx) - 3); y: Math.round(base.py(rp.cmy) - 3)
            width: 6; height: 6; radius: 3
            color: theme.textDim
        }
        Rectangle {
            id: grip
            objectName: "routeTurnHandle"
            width: 22; height: 22; radius: 11
            x: Math.round(ovl.hx - 11); y: Math.round(ovl.hy - 11)
            color: turner.pressed ? theme.pressed : turner.containsMouse ? theme.white : theme.player
            border.color: theme.onLight
            border.width: 2
            // two arrow heads on a ring: "turn"
            Shape {
                anchors.centerIn: parent
                width: 12; height: 12
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: theme.onLight
                    strokeWidth: 1.5
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    PathAngleArc { centerX: 6; centerY: 6; radiusX: 4.5; radiusY: 4.5; startAngle: -60; sweepAngle: 300 }
                }
            }
            MouseArea {
                id: turner
                anchors.fill: parent
                anchors.margins: -6
                hoverEnabled: true
                cursorShape: Qt.SizeAllCursor
                preventStealing: true
                onPressed: rp.forceActiveFocus()
                onPositionChanged: (m) => {
                    if (!pressed) return
                    var p = mapToItem(ovl, m.x, m.y)
                    var dx = p.x - base.px(rp.cmx), dy = p.y - base.py(rp.cmy)
                    if (Math.hypot(dx, dy) < 8) return
                    rp.turnTo(Math.atan2(dx, -dy) * 180 / Math.PI)
                }
            }
        }
    }

    Text {
        visible: !base.hasMap
        anchors.centerIn: parent
        width: parent.width - 48
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.WordWrap
        text: "This map has no outline yet, so there is nothing to place the route on."
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 13
    }
}
