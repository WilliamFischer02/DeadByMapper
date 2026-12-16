import QtQuick
import QtQuick.Shapes
import QtQuick.Window

// "Around you" (docs/UI_DESIGN.md "Around you"; ui/around.py): the trial's OWN map in the ROUTE frame, centred on
// the player - shown in a trial whenever the pose is not LOCKED (bridge.aroundOn). Up = the way the player looked
// at the start; never north, never the map's clock. A sharp dot with its cone, always; this segment's trail and
// finds around it (2-D glyphs, or models on a tilted ground in 3-D), a light ground grid that moves under the dot,
// pointers at the edge for the generators and gates outside the view, a scale bar (the only text).
// Honesty: everything is dead-reckoned - a find (and a trail piece) fades with the length WALKED since the player
// was last there (one calm fade, measured: ui/around.py); earlier segments (before a carry / hook) are not drawn.
// Static layers are NOT rebuilt per frame: the world moves under the dot (one translation); the trail's closed
// pieces and the finds change only when they change; fades are bindings on the walked length (1 m steps).
Item {
    id: av
    clip: true

    // The software scene graph (offscreen QA only) does not clip Shapes: there the view is one layer at 1:1 (a
    // software layer renders nothing at another pixel ratio), and a software layer has no alpha - so it gets an opaque
    // backing in the viewport's own colour (`backing`). The RHI backends (the real pane; QA with --rhi) clip by
    // themselves and keep the see-through glass.
    readonly property bool softClip: GraphicsInfo.api === GraphicsInfo.Software && Screen.devicePixelRatio === 1
    layer.enabled: visible && softClip
    property color backing: theme.paneBase
    property real k: 1
    property bool small: false
    property var keepOut: null      // {x, y, w, h}: the inset's box in this item's pixels - pointers stay out of it
    readonly property var a: bridge.around || ({})
    readonly property var at: bridge.aroundAt || ({})
    readonly property var terror: bridge.terror || ({})
    readonly property bool view3d: a.view3d === true
    readonly property real squash: view3d ? Number(a.squash || 1) : 1
    readonly property real radius: Number(at.radius || 25)
    readonly property real pad: Math.round(10 * k)
    // px per metre: `radius` metres fit from the dot to the nearer edge both ways (the tilted ground is squashed)
    readonly property real s: Math.max(0.5, Math.min(width / 2 - pad, (height / 2 - pad) / squash) / radius)
    readonly property real sy: s * squash
    readonly property real cx: Math.round(width / 2)
    readonly property real cy: Math.round(height / 2)
    readonly property real meX: Number(at.x || 0)
    readonly property real meY: Number(at.y || 0)
    readonly property real walked: Math.floor(Number(at.walked || 0))  // 1 m steps: fades re-bind rarely
    readonly property bool models3d: view3d && Number(a.symbolM || 0) * s >= 10

    // ---- honesty (ui/around.py: err90, fade) - the same numbers, sent by the bridge
    function err90(ws) { return Number(a.errBase || 3) + Number(a.errPer || 0.09) * Math.max(0, ws) }
    function fadeOf(w) {
        var e = err90(walked - w)
        if (e > Number(a.errDrop || 40)) return 0
        var sharp = Number(a.fadeSharp || 6), fl = Number(a.fadeFloor || 0.3)
        if (e <= sharp) return 1
        return 1 - Math.min(1, (e - sharp) / (Number(a.fadeFloorM || 30) - sharp)) * (1 - fl)
    }

    // ---- crisp hairlines (device pixels), as MapCanvas
    readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
    readonly property int hairDev: Math.max(1, Math.floor(dpr))
    readonly property real hair: hairDev / dpr
    function crisp(v) { return (Math.round(v * dpr) + (hairDev % 2 ? 0.5 : 0)) / dpr }
    // world points (route metres) -> pixels of the moving world item; y unsquashed (the ribbon's own Scale squashes)
    function line(pts) {
        var out = []
        for (var i = 0; i < (pts || []).length; ++i)
            out.push(Qt.point(pts[i].x * s, pts[i].y * s))
        return out
    }

    Rectangle { anchors.fill: parent; visible: av.softClip; color: Qt.rgba(av.backing.r, av.backing.g, av.backing.b, 1) }

    // ------------------------------------------------------------ the world: moves under the dot, never rebuilt
    Item {
        id: world
        objectName: "aroundWorld"
        x: Math.round(av.cx - av.meX * av.s)
        y: Math.round(av.cy - av.meY * av.sy)

        // light ground grid: 8 m cells, every 4th line a step brighter; rebuilt only when the dot crosses a cell
        Item {
            id: grid
            readonly property real cell: 8
            readonly property int nx: Math.ceil(av.width / (cell * av.s)) + 3
            readonly property int ny: Math.ceil(av.height / (cell * av.sy)) + 3
            readonly property real x0: Math.floor((av.meX - av.width / 2 / av.s) / cell) * cell - cell
            readonly property real y0: Math.floor((av.meY - av.height / 2 / av.sy) / cell) * cell - cell
            function lines(major) {
                var out = [], top = y0 * av.sy, bottom = (y0 + ny * cell) * av.sy
                var left = x0 * av.s, right = (x0 + nx * cell) * av.s
                for (var i = 0; i <= nx; ++i) {
                    var gx = x0 + i * cell
                    if ((Math.round(gx / cell) % 4 === 0) === major)
                        out.push([Qt.point(av.crisp(gx * av.s), top), Qt.point(av.crisp(gx * av.s), bottom)])
                }
                for (var j = 0; j <= ny; ++j) {
                    var gy = y0 + j * cell
                    if ((Math.round(gy / cell) % 4 === 0) === major)
                        out.push([Qt.point(left, av.crisp(gy * av.sy)), Qt.point(right, av.crisp(gy * av.sy))])
                }
                return out
            }
            Shape {
                ShapePath {
                    strokeColor: theme.aroundGrid
                    strokeWidth: av.hair
                    fillColor: "transparent"
                    PathMultiline { paths: grid.lines(false) }
                }
            }
            Shape {
                ShapePath {
                    strokeColor: theme.aroundGridMajor
                    strokeWidth: av.hair
                    fillColor: "transparent"
                    PathMultiline { paths: grid.lines(true) }
                }
            }
        }

        // the trail: closed pieces (each fades as a whole with the length walked since), then the open last piece.
        // In 3-D a ribbon on the tilted ground (the Scale squashes its width with the ground).
        Item {
            id: trailLayer
            transform: Scale { yScale: av.squash }
            readonly property color ink: av.view3d ? theme.trailRibbon : theme.trail
            readonly property real wide: av.view3d ? Math.max(3, Math.round(0.9 * av.s)) : Math.max(1.5, 1.5 * av.k)
            Repeater {
                objectName: "aroundTrail"
                model: av.a.trail || []
                Shape {
                    opacity: av.fadeOf(Number(modelData.w || 0))
                    visible: opacity > 0
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: trailLayer.ink
                        strokeWidth: trailLayer.wide
                        fillColor: "transparent"
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        PathPolyline { path: av.line(modelData.pts) }
                    }
                }
            }
            Shape {
                objectName: "aroundTrailHead"
                visible: (av.at.head || []).length > 1
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: trailLayer.ink
                    strokeWidth: trailLayer.wide
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    joinStyle: ShapePath.RoundJoin
                    PathPolyline { path: av.line(av.at.head) }
                }
            }
        }

        // this segment's finds, north first (the tilted view paints far to near): the glyph (2-D) or the model (3-D,
        // at 3/4 size: no find outweighs the player), faded by the length walked since the last visit
        Repeater {
            objectName: "aroundFinds"
            model: av.a.finds || []
            Item {
                id: find
                readonly property real since: av.walked - Number(modelData.w || 0)
                readonly property bool asModel: av.models3d && (modelData.faces || []).length > 0
                x: Math.round(modelData.x * av.s)
                y: Math.round(modelData.y * av.sy)
                opacity: av.fadeOf(Number(modelData.w || 0))
                visible: opacity > 0
                Faces3D {
                    visible: find.asModel
                    faces: find.asModel ? modelData.faces : []
                    s: 0.75 * av.s; sy: 0.75 * av.sy
                }
                DiscoveredMarker {
                    visible: !find.asModel
                    kind: modelData.kind
                    discState: modelData.state
                    areaPx: Math.max(10 * av.k, Math.min(Number(modelData.r || 0) * av.s, 0.35 * Math.min(av.width, av.height)))
                    hair: av.hair
                    small: av.small
                    k: av.k
                }
            }
        }
    }

    // ------------------------------------------------------------ killer distance band (around you; calibrated only)
    TerrorRing {
        visible: av.terror.active === true && av.terror.calibrated === true
        x: av.cx; y: av.cy
        squash: av.squash
        innerPx: Number(av.terror.inner || 0) * av.s
        outerPx: Number(av.terror.outer || 0) * av.s
        bpm: Number(av.terror.bpm || 0)
        chase: av.terror.chase === true
    }

    // ------------------------------------------------------------ pointers: what is outside the view
    // A pin on the inside of the border where the line from the dot to the find leaves the view: a dark disc with the
    // find's own glyph, its point towards the find. Only for finds OUTSIDE the view (a find on screen is its own
    // mark); pins that would overlap become one pin with a small count. The nearest unfinished generator's pin is
    // ringed and full strength, the rest quieter. The first one's rough distance is in the hint line.
    readonly property int arrowR: Math.round(8 * k)
    readonly property real arrowTip: Math.round(6 * k)
    readonly property real arrowM: arrowR + arrowTip + 2
    readonly property var arrowPins: {
        var list = at.arrows || [], W = width - 2 * arrowM, H = height - 2 * arrowM
        if (W <= 0 || H <= 0) return []
        var P = 2 * (W + H)
        function toP(x, y) {  // clockwise from the top-left corner of the inset rectangle
            x -= arrowM; y -= arrowM
            if (y <= 0.5) return x
            if (x >= W - 0.5) return W + y
            if (y >= H - 0.5) return W + H + (W - x)
            return 2 * W + H + (H - y)
        }
        function fromP(p) {
            p = ((p % P) + P) % P
            var x, y
            if (p < W) { x = p; y = 0 }
            else if (p < W + H) { x = W; y = p - W }
            else if (p < 2 * W + H) { x = W - (p - W - H); y = H }
            else { x = 0; y = H - (p - 2 * W - H) }
            return { x: x + arrowM, y: y + arrowM }
        }
        var lo = -1, hi = -1
        if (keepOut) {  // the inset holds the bottom-right corner: that stretch of the edge is taken
            lo = W + Math.max(0, keepOut.y - arrowR - 2 - arrowM)
            hi = W + H + Math.max(0, W - (keepOut.x - arrowR - 2 - arrowM))
        }
        var rows = []
        for (var i = 0; i < list.length; ++i) {
            var fx = cx + (Number(list[i].x) - meX) * s, fy = cy + (Number(list[i].y) - meY) * sy
            if (fx >= 0 && fx <= width && fy >= 0 && fy <= height) continue  // on screen: its own mark says it
            var dx = fx - cx, dy = fy - cy, tt = 1
            if (dx > 0) tt = Math.min(tt, (width - arrowM - cx) / dx)
            if (dx < 0) tt = Math.min(tt, (arrowM - cx) / dx)
            if (dy > 0) tt = Math.min(tt, (height - arrowM - cy) / dy)
            if (dy < 0) tt = Math.min(tt, (arrowM - cy) / dy)
            var p = toP(cx + Math.max(0, tt) * dx, cy + Math.max(0, tt) * dy)
            if (lo >= 0 && p > lo && p < hi) p = (p - lo < hi - p) ? lo : hi
            rows.push({ p: p, ang: Math.atan2(dy, dx), kind: list[i].kind, first: list[i].first === true,
                        a: Number(list[i].a || 1), n: 1 })
        }
        // the server sorts the nearest unfinished generator first: a pin that overlaps an earlier one joins it
        var pins = [], gap = 2 * arrowR + 3
        for (var j = 0; j < rows.length; ++j) {
            var host = null
            for (var q = 0; q < pins.length && !host; ++q)
                if (Math.abs(pins[q].p - rows[j].p) < gap || Math.abs(Math.abs(pins[q].p - rows[j].p) - P) < gap) host = pins[q]
            if (host) host.n += 1
            else pins.push(rows[j])
        }
        for (var m = 0; m < pins.length; ++m) {
            var pt = fromP(pins[m].p)
            pins[m].x = pt.x
            pins[m].y = pt.y
        }
        return pins
    }
    Repeater {
        objectName: "aroundArrows"
        model: av.arrowPins
        Item {
            id: arrow
            readonly property int r: av.arrowR
            readonly property real tip: av.arrowTip
            readonly property color rim: modelData.first ? theme.player : theme.hairlineStrong
            readonly property real a0: Math.PI * 38 / 180  // where the point leaves the disc
            opacity: (modelData.first ? 1.0 : 0.6) * Math.max(0.3, modelData.a)
            x: Math.round(modelData.x - r)
            y: Math.round(modelData.y - r)
            width: 2 * r; height: 2 * r
            // the pin: disc and point as ONE outline (a map pin lying on its side), pointing at the find
            Shape {
                anchors.fill: parent
                rotation: modelData.ang * 180 / Math.PI
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: arrow.rim
                    strokeWidth: modelData.first ? 1.5 : 1
                    fillColor: theme.bg
                    joinStyle: ShapePath.MiterJoin
                    startX: arrow.r + arrow.r * Math.cos(arrow.a0); startY: arrow.r - arrow.r * Math.sin(arrow.a0)
                    PathLine { x: 2 * arrow.r + arrow.tip; y: arrow.r }
                    PathLine { x: arrow.r + arrow.r * Math.cos(arrow.a0); y: arrow.r + arrow.r * Math.sin(arrow.a0) }
                    PathArc {
                        x: arrow.r + arrow.r * Math.cos(arrow.a0); y: arrow.r - arrow.r * Math.sin(arrow.a0)
                        radiusX: arrow.r; radiusY: arrow.r
                        useLargeArc: true
                    }
                }
            }
            MarkGlyph {
                anchors.centerIn: parent
                kind: modelData.kind
                g: modelData.kind === "exit_gate" ? Math.round(10 * av.k) : Math.round(8 * av.k)
            }
            Text {  // pins that overlapped: how many this one stands for
                visible: modelData.n > 1
                x: Math.round(arrow.r * 0.25); y: -Math.round(arrow.r * 0.9)
                text: modelData.n
                color: theme.text
                style: Text.Outline; styleColor: theme.bg
                font.family: theme.font
                font.pixelSize: Math.max(9, Math.round(9 * av.k))
                font.bold: true
            }
        }
    }

    // ------------------------------------------------------------ you: always, sharp, in the middle
    PlayerMarker {
        objectName: "aroundPlayer"
        x: av.cx; y: av.cy
        heading: Number(av.at.heading === undefined ? -1 : av.at.heading)
        squash: av.squash
        poseStatus: "locked"
        dot: 16; darkRing: 2.5; coneR: 44
        coneColor: theme.playerConeStrong
        scale: av.k
    }

    // ------------------------------------------------------------ scale bar (the only text on the map)
    Item {
        objectName: "aroundScale"
        readonly property real len: av.s * 20 <= 90 * av.k ? 20 : av.s * 10 <= 90 * av.k ? 10 : 5
        x: Math.round(6 * av.k)
        y: av.height - Math.round(24 * av.k)
        Rectangle {
            width: Math.round(parent.len * av.s) + aroundScaleTxt.implicitWidth + 17; height: Math.round(18 * av.k)
            radius: 4
            color: theme.onLight
            opacity: 0.7
        }
        Rectangle { x: 6; y: Math.round(8 * av.k); width: Math.round(parent.len * av.s); height: Math.round(2 * av.k); color: theme.textDim }
        Text {
            id: aroundScaleTxt
            x: Math.round(parent.len * av.s) + 11
            height: Math.round(18 * av.k)
            verticalAlignment: Text.AlignVCenter
            text: parent.len + " m"
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: Math.max(10, Math.round(10 * av.k))
        }
    }
}
