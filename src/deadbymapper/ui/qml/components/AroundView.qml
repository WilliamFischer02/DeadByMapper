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
    property bool qaHide: false     // QA only (qa_scenes --around-bleed): the pane without this view, to compare
    property var keepOut: null      // {x, y, w, h}: the inset's box in this item's pixels - pointers stay out of it
    property var seenLinked: ({})   // segments whose returning trail has been shown (faded in once)
    property var seenFinds: ({})    // ids of returning finds already shown
    // `review`: the trial is over - the whole trial's own route (bridge.aroundReview: every segment, broken where it
    // broke, the finds on it, start and end) fitted to the canvas; no dot, no pins, nothing faded
    property bool review: false
    readonly property var a: bridge.around || ({})
    readonly property var at: bridge.aroundAt || ({})
    readonly property var rv: bridge.aroundReview || ({})
    readonly property var terror: bridge.terror || ({})
    readonly property var src: review ? rv : a
    readonly property bool view3d: src.view3d === true
    readonly property real squash: view3d ? Number(src.squash || 1) : 1
    readonly property real radius: Number(at.radius || 25)
    readonly property real pad: Math.round(10 * k)
    readonly property var box: rv.box || [0, 0, 0, 0]
    // px per metre: `radius` metres fit from the dot to the nearer edge both ways (the tilted ground is squashed);
    // the review fits the whole route (at least 20 m across)
    // the review keeps the route above the inset (when there is one): it fits into the height over the inset's top
    readonly property real fitH: review && keepOut ? Math.max(height / 2, keepOut.y - pad) : height
    readonly property real s: review
        ? Math.max(0.5, Math.min((width - 4 * pad) / Math.max(20, box[2] - box[0]),
                                 (fitH - 4 * pad) / (Math.max(20, box[3] - box[1]) * squash)))
        : Math.max(0.5, Math.min(width / 2 - pad, (height / 2 - pad) / squash) / radius)
    readonly property real sy: s * squash
    readonly property real cx: Math.round(width / 2)
    readonly property real cy: Math.round(fitH / 2)
    readonly property real meX: review ? (box[0] + box[2]) / 2 : Number(at.x || 0)
    readonly property real meY: review ? (box[1] + box[3]) / 2 : Number(at.y || 0)
    readonly property real walked: Math.floor(Number(at.walked || 0))  // 1 m steps: fades re-bind rarely
    readonly property bool models3d: view3d && Number(src.symbolM || 0) * s >= 10

    // ---- honesty (ui/around.py: err90, fade) - the same numbers, sent by the bridge. `sp`: what a relink chain
    // adds (a find or trail of an earlier segment brought back into this one)
    function err90(ws) { return Number(a.errBase || 3) + Number(a.errPer || 0.09) * Math.max(0, ws) }
    function fadeOf(w, sp) {
        if (review) return 1
        var e = err90(walked - w) + Math.max(0, Number(sp || 0))
        if (e > Number(a.errDrop || 40)) return 0
        var sharp = Number(a.fadeSharp || 6), fl = Number(a.fadeFloor || 0.3)
        if (e <= sharp) return 1
        return 1 - Math.min(1, (e - sharp) / (Number(a.fadeFloorM || 30) - sharp)) * (1 - fl)
    }

    // ---- the view cuts its OWN geometry to the canvas: the scene graph's clip did not hold in the software renderer
    // at 150 / 200 % (trail and models over the header), and nothing may rest on it. Lines are cut against the canvas
    // as seen from `clip` - the dot's place, re-taken whenever it has moved clipQ metres - shrunk by clipQ, so they
    // stay inside however the dot moves until the next cut: the trail and the grid are rebuilt every clipQ metres
    // walked, never per frame. A find is drawn only while its whole mark lies inside; outside, it gets a pin.
    readonly property real clipQ: 0.6
    property real clipX: 0
    property real clipY: 0
    function recut() {
        if (Math.abs(meX - clipX) >= clipQ || Math.abs(meY - clipY) >= clipQ) { clipX = meX; clipY = meY }
    }
    onMeXChanged: recut()
    onMeYChanged: recut()
    // a rectangle in route metres: what the canvas shows around (ax, ay), shrunk by `q` metres and by `px` pixels
    function viewRect(ax, ay, q, px, pyy) {
        var hw = width / 2 / s, hh = height / 2 / sy
        return { x0: ax - hw + q + px / s, x1: ax + hw - q - px / s, y0: ay - hh + q + pyy / sy, y1: ay + hh - q - pyy / sy }
    }
    // Liang-Barsky per segment, runs joined (ui/around.py clip_polyline is the tested twin); points -> world pixels
    // (y unsquashed: the trail layer squashes itself)
    function clipRuns(pts, rc) {
        var runs = [], cur = []
        for (var i = 0; i + 1 < (pts || []).length; ++i) {
            var ax = pts[i].x, ay = pts[i].y, dx = pts[i + 1].x - ax, dy = pts[i + 1].y - ay
            var t0 = 0, t1 = 1, ok = true
            var pq = [[-dx, ax - rc.x0], [dx, rc.x1 - ax], [-dy, ay - rc.y0], [dy, rc.y1 - ay]]
            for (var j = 0; j < 4 && ok; ++j) {
                var pp = pq[j][0], qq = pq[j][1]
                if (pp === 0) { if (qq < 0) ok = false; continue }
                var r = qq / pp
                if (pp < 0) t0 = Math.max(t0, r)
                else t1 = Math.min(t1, r)
                if (t0 > t1) ok = false
            }
            if (!ok) { if (cur.length > 1) runs.push(cur); cur = []; continue }
            if (cur.length === 0) cur.push(Qt.point((ax + t0 * dx) * s, (ay + t0 * dy) * s))
            cur.push(Qt.point((ax + t1 * dx) * s, (ay + t1 * dy) * s))
            if (t1 < 1) { if (cur.length > 1) runs.push(cur); cur = [] }
        }
        if (cur.length > 1) runs.push(cur)
        return runs
    }
    // the half-extent of a find's mark on screen: [left, top, right, bottom] in px from its point
    function markBox(kind, box) {
        if (models3d && box && box.length === 4)
            return [-0.75 * box[0] * s, -0.75 * box[1] * sy, 0.75 * box[2] * s, 0.75 * box[3] * sy]
        var e = Math.round((kind === "exit_gate" ? 20 : 14) * k)
        return [e, e, e, e]
    }
    function markInside(kind, x, y, box, r) {
        var fx = cx + (x - meX) * s, fy = cy + (y - meY) * sy
        var b = kind === "basement" ? [r, r * squash, r, r * squash] : markBox(kind, box)
        return fx - b[0] >= 1 && fy - b[1] >= 1 && fx + b[2] <= width - 1 && fy + b[3] <= height - 1
    }

    // ---- crisp hairlines (device pixels), as MapCanvas
    readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
    readonly property int hairDev: Math.max(1, Math.floor(dpr))
    readonly property real hair: hairDev / dpr
    function crisp(v) { return (Math.round(v * dpr) + (hairDev % 2 ? 0.5 : 0)) / dpr }
    Rectangle { anchors.fill: parent; visible: av.softClip; color: Qt.rgba(av.backing.r, av.backing.g, av.backing.b, 1) }

    // ------------------------------------------------------------ the world: moves under the dot, never rebuilt
    Item {
        id: world
        objectName: "aroundWorld"
        x: Math.round(av.cx - av.meX * av.s)
        y: Math.round(av.cy - av.meY * av.sy)

        // light ground grid: 8 m cells, every 4th line a step brighter; cut to the canvas, rebuilt per cut (clipQ)
        Item {
            id: grid
            readonly property real cell: 8
            readonly property var rc: av.viewRect(av.clipX, av.clipY, av.clipQ, 1, 1)
            function lines(major) {
                var out = [], top = rc.y0 * av.sy, bottom = rc.y1 * av.sy
                var left = rc.x0 * av.s, right = rc.x1 * av.s
                if (rc.x1 <= rc.x0 || rc.y1 <= rc.y0) return out
                for (var gx = Math.ceil(rc.x0 / cell) * cell; gx <= rc.x1; gx += cell)
                    if ((Math.round(gx / cell) % 4 === 0) === major)
                        out.push([Qt.point(av.crisp(gx * av.s), top), Qt.point(av.crisp(gx * av.s), bottom)])
                for (var gy = Math.ceil(rc.y0 / cell) * cell; gy <= rc.y1; gy += cell)
                    if ((Math.round(gy / cell) % 4 === 0) === major)
                        out.push([Qt.point(left, av.crisp(gy * av.sy)), Qt.point(right, av.crisp(gy * av.sy))])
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
            // closed pieces are cut per cut (clipQ), the open piece (rebuilt every tick anyway) against the canvas now
            readonly property var rcClosed: av.viewRect(av.clipX, av.clipY, av.clipQ, wide / 2 + 1, wide / 2 * av.squash + 1)
            Repeater {
                objectName: "aroundTrail"
                model: av.review ? [] : (av.a.trail || [])
                Shape {
                    opacity: av.fadeOf(Number(modelData.w || 0), 0)
                    visible: opacity > 0
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: trailLayer.ink
                        strokeWidth: trailLayer.wide
                        fillColor: "transparent"
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        PathMultiline { paths: av.clipRuns(modelData.pts, trailLayer.rcClosed) }
                    }
                }
            }
            // earlier segments a relink brought back: one piece each, faded in over 0.5 s the first time it shows
            // (a piece already on screen when the list changes does not flash: `seenLinked`)
            Repeater {
                objectName: "aroundLinked"
                model: av.review ? [] : (bridge.aroundLinked || [])
                Shape {
                    id: linkedPiece
                    property real born: av.seenLinked[modelData.seg] ? 1 : 0
                    Behavior on born { NumberAnimation { duration: 500; easing.type: Easing.OutQuad } }
                    Component.onCompleted: { born = 1; av.seenLinked[modelData.seg] = true }
                    opacity: born * av.fadeOf(Number(modelData.w || 0), Number(modelData.sp || 0))
                    visible: opacity > 0
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: trailLayer.ink
                        strokeWidth: trailLayer.wide
                        fillColor: "transparent"
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        PathMultiline { paths: av.clipRuns(modelData.pts, trailLayer.rcClosed) }
                    }
                }
            }
            // the review: every segment of the trial as walked, broken where it broke
            Repeater {
                objectName: "aroundReviewSegs"
                model: av.review ? (av.rv.segs || []) : []
                Shape {
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: trailLayer.ink
                        strokeWidth: trailLayer.wide
                        fillColor: "transparent"
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        PathMultiline { paths: av.clipRuns(modelData.pts, trailLayer.rcClosed) }
                    }
                }
            }
            // the open piece: its own property (bridge.aroundHead), changed every half metre walked, cut per cut (clipQ)
            // like the closed pieces - never per tick: a new path costs the pane a second frame
            readonly property var head: av.review ? [] : (bridge.aroundHead || [])
            Shape {
                objectName: "aroundTrailHead"
                visible: trailLayer.head.length > 1
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: trailLayer.ink
                    strokeWidth: trailLayer.wide
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    joinStyle: ShapePath.RoundJoin
                    PathMultiline { paths: av.clipRuns(trailLayer.head, trailLayer.rcClosed) }
                }
            }
            // ... and the last leg to the dot: a plain line (moves with the dot at the tick rate, one frame per tick)
            Rectangle {
                id: leg
                objectName: "aroundTrailLeg"
                readonly property var p: trailLayer.head.length > 0 ? trailLayer.head[trailLayer.head.length - 1] : null
                readonly property real x0: p ? Number(p.x) * av.s : 0
                readonly property real y0: p ? Number(p.y) * av.s : 0
                readonly property real len: p ? Math.hypot(av.meX * av.s - x0, av.meY * av.s - y0) : 0
                visible: p !== null && len >= 0.5
                x: x0 - trailLayer.wide / 2
                y: y0 - trailLayer.wide / 2
                width: len + trailLayer.wide
                height: trailLayer.wide
                radius: trailLayer.wide / 2
                antialiasing: true
                color: trailLayer.ink
                transformOrigin: Item.TopLeft
                transform: Rotation {
                    origin.x: trailLayer.wide / 2; origin.y: trailLayer.wide / 2
                    angle: Math.atan2(av.meY * av.s - leg.y0, av.meX * av.s - leg.x0) * 180 / Math.PI
                }
            }
        }

        // this segment's finds, north first (the tilted view paints far to near): the glyph (2-D) or the model (3-D,
        // at 3/4 size: no find outweighs the player), faded by the length walked since the last visit
        Repeater {
            objectName: "aroundFinds"
            model: av.src.finds || []
            Item {
                id: find
                readonly property real since: av.walked - Number(modelData.w || 0)
                readonly property bool asModel: av.models3d && (modelData.faces || []).length > 0
                x: Math.round(modelData.x * av.s)
                y: Math.round(modelData.y * av.sy)
                readonly property real areaPx: Math.max(10 * av.k, Math.min(Number(modelData.r || 0) * av.s, 0.35 * Math.min(av.width, av.height)))
                // a find a relink brought back fades in once, over 0.5 s (`seenFinds`); the rest are there at once
                property real born: Number(modelData.sp || 0) > 0 && !av.seenFinds[modelData.id] ? 0 : 1
                Behavior on born { NumberAnimation { duration: 500; easing.type: Easing.OutQuad } }
                Component.onCompleted: { born = 1; av.seenFinds[modelData.id] = true }
                opacity: born * av.fadeOf(Number(modelData.w || 0), Number(modelData.sp || 0))
                // only while its whole mark is inside the canvas (outside: a pin at the edge, for generators / gates)
                visible: opacity > 0 && av.markInside(modelData.kind, modelData.x, modelData.y, modelData.box, areaPx)
                Faces3D {
                    visible: find.asModel
                    faces: find.asModel ? modelData.faces : []
                    s: 0.75 * av.s; sy: 0.75 * av.sy
                }
                DiscoveredMarker {
                    visible: !find.asModel
                    kind: modelData.kind
                    discState: modelData.state
                    areaPx: find.areaPx
                    hair: av.hair
                    small: av.small
                    k: av.k
                }
            }
        }
    }

    // ------------------------------------------------------------ killer distance band (around you; calibrated only)
    TerrorRing {
        visible: !av.review && av.terror.active === true && av.terror.calibrated === true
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
        var list = bridge.aroundArrows || [], W = width - 2 * arrowM, H = height - 2 * arrowM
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
            var fd = null, fl = a.finds || []
            for (var f = 0; f < fl.length && !fd; ++f)
                if (fl[f].kind === list[i].kind && fl[f].x === list[i].x && fl[f].y === list[i].y) fd = fl[f]
            if (markInside(list[i].kind, Number(list[i].x), Number(list[i].y), fd ? fd.box : null, 0)) continue  // drawn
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
        // the server sorts the nearest unfinished generator first: a pin near an earlier one of the same kind joins it
        // (one pin, a count); pins of other kinds that would touch slide along the edge
        var pins = [], join = 4 * arrowR, gap = 2 * arrowR + 3
        function near(a1, b1, g) { var d = Math.abs(a1 - b1); return d < g || Math.abs(d - P) < g }
        for (var j = 0; j < rows.length; ++j) {
            var host = null
            for (var q = 0; q < pins.length && !host; ++q)
                if (pins[q].kind === rows[j].kind && near(pins[q].p, rows[j].p, join)) host = pins[q]
            if (host) host.n += 1
            else pins.push(rows[j])
        }
        pins.sort(function (a1, b1) { return a1.p - b1.p })
        for (var z = 1; z < pins.length; ++z)
            if (pins[z].p - pins[z - 1].p < gap) pins[z].p = pins[z - 1].p + gap
        for (var m = 0; m < pins.length; ++m) {
            var pt = fromP(pins[m].p)
            pins[m].x = pt.x
            pins[m].y = pt.y
        }
        return pins
    }
    Repeater {
        objectName: "aroundArrows"
        // by count: the pins persist while their number holds and only move / turn (a new delegate per tick would
        // rebuild its Shape every frame)
        model: av.review ? 0 : av.arrowPins.length
        Item {
            id: arrow
            readonly property var pin: av.arrowPins[index] || ({ x: 0, y: 0, ang: 0, kind: "", first: false, a: 1, n: 1 })
            readonly property int r: av.arrowR
            readonly property real tip: av.arrowTip
            readonly property color rim: pin.first ? theme.player : theme.hairlineStrong
            readonly property real a0: Math.PI * 38 / 180  // where the point leaves the disc
            opacity: (pin.first ? 1.0 : 0.6) * Math.max(0.3, pin.a)
            x: Math.round(pin.x - r)
            y: Math.round(pin.y - r)
            width: 2 * r; height: 2 * r
            // the pin: disc and point as ONE outline (a map pin lying on its side), pointing at the find
            Shape {
                anchors.fill: parent
                rotation: pin.ang * 180 / Math.PI
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: arrow.rim
                    strokeWidth: pin.first ? 1.5 : 1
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
                kind: pin.kind
                g: pin.kind === "exit_gate" ? Math.round(10 * av.k) : Math.round(8 * av.k)
            }
            Text {  // pins that overlapped: how many this one stands for
                visible: pin.n > 1
                x: Math.round(arrow.r * 0.25); y: -Math.round(arrow.r * 0.9)
                text: pin.n
                color: theme.text
                style: Text.Outline; styleColor: theme.bg
                font.family: theme.font
                font.pixelSize: Math.max(10, Math.round(10 * av.k))  // the pane's minimum text size
                font.bold: true
            }
        }
    }

    // ------------------------------------------------------------ you: always, sharp, in the middle
    // ------------------------------------------------------------ the review's start and end (in the world: they move
    // with nothing, the review does not pan)
    Rectangle {
        objectName: "aroundStart"
        readonly property var p: av.rv.start || ({ x: 0, y: 0 })
        readonly property real px: av.cx + (Number(p.x) - av.meX) * av.s
        readonly property real py: av.cy + (Number(p.y) - av.meY) * av.sy
        visible: av.review && av.rv.start !== undefined && px > width && py > height && px < av.width - width && py < av.height - height
        width: Math.round(12 * av.k); height: width; radius: width / 2
        x: Math.round(px - width / 2); y: Math.round(py - height / 2)
        color: "transparent"
        border.color: theme.player
        border.width: Math.max(1.5, 2 * av.k)
    }
    PlayerMarker {
        objectName: "aroundEnd"
        readonly property var p: av.rv.end || ({ x: 0, y: 0 })
        x: Math.round(av.cx + (Number(p.x) - av.meX) * av.s)
        y: Math.round(av.cy + (Number(p.y) - av.meY) * av.sy)
        visible: av.review && av.rv.end !== undefined && x > 12 && y > 12 && x < av.width - 12 && y < av.height - 12
        heading: -1
        poseStatus: "locked"
        dot: 12; darkRing: 2
        scale: av.k
    }

    PlayerMarker {
        objectName: "aroundPlayer"
        visible: !av.review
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
        readonly property real len: [100, 50, 20, 10, 5].find(function (m) { return av.s * m <= 90 * av.k }) || 5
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
