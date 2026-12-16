import QtQuick
import QtQuick.Shapes

// One trial's route on its map, to be dragged and turned into place (Routes page, outside trials).
// The route is in its own frame (origin = spawn, metres, +y down); its placement is (x0, y0, psi, size):
//     map = size * R(psi) @ route_point + (x0, y0)   (R clockwise in the y-down frame, learning/placement.py)
//
// Watching back (`pb` = bridge.playback of THIS route): the drawn line is the timed route, walked up to
// the playhead in full ink and dim after it; "you" (the pane's own player marker, with the camera's
// heading) sits where the player was at that moment and follows the placement live while it is moved.
// Linked both ways: click the line or a stop / mark to watch from there, drag "you" along the line to
// scrub. While "you" is shown, turning happens about "you" (pause on a frame that shows a landmark,
// move the route until "you" sits on it, then turn the rest into place); otherwise about the route's
// middle. The centroid is clamped to the map box, so the route can never be lost off the map.
//
// Single generators / exit gates: drag the marker to where it really was. It becomes a PIN in map metres
// (white keyline = the player's word), the path to the stop before and after it bends to connect them
// (`bender` = bridge.bendRoute -> legs, localization/route_bend.py; here they are only applied), and moving or
// turning the whole route later leaves it where it was put. Click = select; Alt + arrows = 1 m (Shift: 5 m);
// Delete = put it back on the route; Escape = nothing selected.
//
// Input: drag (anywhere off the line) = move; the round handle / Q E (Shift: 5 deg) / [ ] / the wheel
// (Shift: 1 deg) = turn; + / - (Shift: 10 %) or Ctrl + wheel = size, about the same pivot; arrows = 1 m
// (Shift: 5 m); Ctrl+Z / Ctrl+Y = undo / redo; Space = play.
FocusScope {
    id: rp
    property var route: ({})
    property var view: ({})
    property var pb: ({})         // bridge.playback when it belongs to this route
    property var cursor: ({})     // bridge.playCursor
    property var check: ({})      // bridge.checkPlacement for the current placement
    property bool notPlaced: false
    property real x0: 0
    property real y0: 0
    property real psi: 0
    property real size: 1         // size of the route on the map (1 = as measured)
    property var pins: []         // stops moved one by one: {t, what, x, y} in map metres
    property var bender: null     // (x0, y0, psi, size, pins) -> {legs, pinned}
    property real selT: -1        // trial time of the selected generator / gate stop, -1 = none
    readonly property var bent: timed && pins.length && bender ? bender(x0, y0, psi, size, pins) : ({})
    readonly property var legs: bent.legs || []
    // pins are there but the timed route is not (loading, or a trial is running): the saved line, as it is - and
    // nothing can be changed: an edit would move parts of the route the player cannot see moving
    readonly property bool frozen: pins.length > 0 && !timed
    readonly property var selStop: {
        for (var i = 0; i < stopList.length; ++i)
            if (stopList[i].movable === true && stopList[i].t === selT) return stopList[i]
        return null
    }
    readonly property bool selPinned: selStop !== null && isPinned(selStop)
    function isPinned(s) { return s.movable === true && (bent.pinned || []).indexOf(s.t) >= 0 }
    function stopName(s) { return s.what === "exit_gate" ? "Exit gate" : "Generator " + (s.n || "") }
    // pins of this stop, and of stops with no step between them (`knot`, route_bend.stop_groups: they move as one)
    function pinsWithout(s) {
        return pins.filter(p => {
            for (var i = 0; i < stopList.length; ++i)
                if (stopList[i].t === p.t && stopList[i].movable && stopList[i].knot === s.knot) return false
            return Math.abs(p.t - s.t) > 0.005
        })
    }
    function pinTo(s, x, y) {
        var out = pinsWithout(s)
        out.push({ t: s.t, what: s.what,
                   x: Math.round(Math.min(Math.max(x, 0), base.mapW) * 100) / 100,
                   y: Math.round(Math.min(Math.max(y, 0), base.mapH) * 100) / 100 })
        pins = out
        edited()
    }
    // "it was right here": the stop is the player's word without being moved
    function pinHere(s) { mark(false); pinTo(s, mx(s.x, s.y, s.l), my(s.x, s.y, s.l)) }
    function unpin(s) { mark(false); pins = pinsWithout(s); edited() }
    function nudgeStop(dxm, dym) {
        if (selStop === null) return
        mark(true)
        pinTo(selStop, mx(selStop.x, selStop.y, selStop.l) + dxm, my(selStop.x, selStop.y, selStop.l) + dym)
    }
    readonly property real sizeMin: 0.4
    readonly property real sizeMax: 2.0
    signal edited()
    signal seekRequested(real t)
    signal playToggleRequested()

    readonly property bool timed: !!pb && pb.state === "ready" && (pb.path || []).length > 1
    readonly property var pts: timed ? pb.path : (route && route.route ? route.route : [])
    readonly property var stopList: timed ? (pb.stops || []) : frozen ? [] : (route && route.stops ? route.stops : [])
    readonly property var markList: timed ? (pb.marks || []) : []
    // what the player did at places (session events): pallets dropped, vault spots, the basement area
    readonly property var placeList: timed ? (pb.places || []) : []
    readonly property var placeKinds: {
        var out = []
        for (var i = 0; i < placeList.length; ++i)
            if (out.indexOf(placeList[i].kind) < 0) out.push(placeList[i].kind)
        return out
    }
    readonly property bool hasCursor: timed && !!cursor && cursor.known === true
    // "you" inside the drawn view (a route placed half off the map can carry "you" out of it)
    readonly property bool youInView: hasCursor && ovl.inView(ovl.cux, ovl.cuy, 0)
    readonly property real cx: route && route.centroid ? route.centroid.x : 0
    readonly property real cy: route && route.centroid ? route.centroid.y : 0
    // the turning pivot: "you" while watching back, else the route's middle
    // (a bent route turns about its middle: "you" may be on a stretch the player has already put right)
    readonly property real pvx: youInView && !pins.length ? cursor.x : cx
    readonly property real pvy: youInView && !pins.length ? cursor.y : cy
    readonly property real rad: psi * Math.PI / 180
    readonly property real cosr: Math.cos(rad)
    readonly property real sinr: Math.sin(rad)
    // route point -> map. With moved stops, l (path length) says which leg of the bent route it is on.
    function legAt(l) {
        if (l === undefined || !legs.length) return null
        var k = legs.length - 1
        while (k > 0 && legs[k].l0 > l) --k
        return legs[k]
    }
    function legU(g, l) { return Math.min(Math.max((l - g.l0) / Math.max(g.l1 - g.l0, 1e-9), 0), 1) }
    function mx(x, y, l) {
        var g = legAt(l)
        return g ? g.a * x - g.b * y + g.tx + legU(g, l) * g.ex : size * (cosr * x - sinr * y) + x0
    }
    function my(x, y, l) {
        var g = legAt(l)
        return g ? g.b * x + g.a * y + g.ty + legU(g, l) * g.ey : size * (sinr * x + cosr * y) + y0
    }
    readonly property real cmx: mx(cx, cy)
    readonly property real cmy: my(cx, cy)
    // the route's reach from the pivot (route metres): sizes the turn handle's arm
    readonly property real reach: {
        var r = 0
        for (var i = 0; i < pts.length; ++i)
            r = Math.max(r, Math.hypot(pts[i].x - pvx, pts[i].y - pvy))
        return r
    }
    readonly property bool hasMap: base.hasMap

    // ---- undo / redo: one entry per gesture (a drag, a button, a burst of keys)
    property var undoStack: []
    property var redoStack: []
    property double lastMark: 0
    readonly property bool canUndo: undoStack.length > 0
    readonly property bool canRedo: redoStack.length > 0
    function snapshot() { return { x0: x0, y0: y0, psi: psi, size: size, pins: pins } }
    function mark(coalesce) {
        if (frozen) return
        var now = Date.now()
        if (coalesce && now - lastMark < 700) { lastMark = now; return }
        lastMark = now
        var u = undoStack.slice()
        u.push(snapshot())
        if (u.length > 100) u.shift()
        undoStack = u
        redoStack = []
    }
    function restore(s) { x0 = s.x0; y0 = s.y0; psi = s.psi; size = s.size; pins = s.pins; edited() }
    function undo() {
        if (frozen || !undoStack.length) return
        var u = undoStack.slice(), r = redoStack.slice()
        r.push(snapshot())
        var s = u.pop()
        undoStack = u; redoStack = r; lastMark = 0
        restore(s)
    }
    function redo() {
        if (frozen || !redoStack.length) return
        var u = undoStack.slice(), r = redoStack.slice()
        u.push(snapshot())
        var s = r.pop()
        undoStack = u; redoStack = r; lastMark = 0
        restore(s)
    }

    // `fresh`: not the player's own placement - its middle is kept on the map. `middle` is the NEW route's: this runs
    // from the page's selection change, when `route` (and cx / cy) may still be the route shown before. Clamping
    // with that one moved saved routes on opening (28 m on Greenville Square, 2026-12-15).
    function place(start, fresh, middle) {
        x0 = start ? start.x0 : 0
        y0 = start ? start.y0 : 0
        psi = start ? start.psi : 0
        size = start && start.scale > 0 ? start.scale : 1
        pins = start && start.pins ? start.pins : []
        if (fresh && middle && base.hasMap) {
            var c = Math.cos(psi * Math.PI / 180), s = Math.sin(psi * Math.PI / 180)
            var px = size * (c * middle.x - s * middle.y) + x0, py = size * (s * middle.x + c * middle.y) + y0
            x0 += Math.min(Math.max(px, 0), base.mapW) - px
            y0 += Math.min(Math.max(py, 0), base.mapH) - py
        }
        undoStack = []
        redoStack = []
    }
    // a starting point picked by the player (a suggestion): undoable, never saved by itself
    function setPlacement(s) {
        if (frozen) return
        mark(false)
        x0 = s.x0; y0 = s.y0; psi = ((s.psi % 360) + 360) % 360
        size = 1  // suggestions are made at the measured size
        clampCentroid()
        edited()
    }
    function clampCentroid() {
        if (!base.hasMap) return
        var nx = Math.min(Math.max(cmx, 0), base.mapW), ny = Math.min(Math.max(cmy, 0), base.mapH)
        x0 += nx - cmx
        y0 += ny - cmy
    }
    function turnTo(deg) {
        if (frozen) return
        var Px = mx(pvx, pvy), Py = my(pvx, pvy)
        var p = Math.round((((deg % 360) + 360) % 360) * 10) / 10
        var c = Math.cos(p * Math.PI / 180), s = Math.sin(p * Math.PI / 180)
        x0 = Px - size * (c * pvx - s * pvy)
        y0 = Py - size * (s * pvx + c * pvy)
        psi = p
        clampCentroid()
        edited()
    }
    // the size, about the same pivot as a turn: what "you" stand on stays under "you"
    function sizeTo(k) {
        if (frozen) return
        var Px = mx(pvx, pvy), Py = my(pvx, pvy)
        var n = Math.min(Math.max(Math.round(k * 100) / 100, sizeMin), sizeMax)
        x0 = Px - n * (cosr * pvx - sinr * pvy)
        y0 = Py - n * (sinr * pvx + cosr * pvy)
        size = n
        clampCentroid()
        edited()
    }
    function turnBy(d) { turnTo(psi + d) }
    function moveBy(dxm, dym) {
        if (frozen) return
        x0 += dxm
        y0 += dym
        clampCentroid()
        edited()
    }
    // buttons and keys: one undo step per gesture
    function nudge(dxm, dym) { mark(true); moveBy(dxm, dym) }
    function nudgeTurn(d) { mark(true); turnBy(d) }
    function nudgeSize(d) { mark(true); sizeTo(size + d) }

    activeFocusOnTab: true
    clip: true
    Accessible.role: Accessible.Graphic
    Accessible.name: "Route on the map. Arrow keys move it, Q and E turn it, plus and minus change its size, Control Z undoes. Click a generator to select it, Alt and arrow keys move only that one."
    function arrow(e, dx, dy) {
        var k = e.modifiers & Qt.ShiftModifier ? 5 : 1
        if (e.modifiers & Qt.AltModifier) nudgeStop(dx * k, dy * k)
        else nudge(dx * k, dy * k)
    }
    Keys.onLeftPressed: (e) => arrow(e, -1, 0)
    Keys.onRightPressed: (e) => arrow(e, 1, 0)
    Keys.onUpPressed: (e) => arrow(e, 0, -1)
    Keys.onDownPressed: (e) => arrow(e, 0, 1)
    // Alt + arrows move the selected generator (a plain arrow still moves the whole route)
    Keys.onShortcutOverride: (e) => { if (e.modifiers & Qt.AltModifier && selStop !== null) e.accepted = true }
    Keys.onPressed: (e) => {
        var big = (e.modifiers & Qt.ShiftModifier) !== 0
        var ctrl = (e.modifiers & Qt.ControlModifier) !== 0
        if (ctrl && e.key === Qt.Key_Z) { if (big) redo(); else undo(); e.accepted = true }
        else if (ctrl && e.key === Qt.Key_Y) { redo(); e.accepted = true }
        else if (e.key === Qt.Key_Q) { nudgeTurn(big ? -5 : -1); e.accepted = true }
        else if (e.key === Qt.Key_E) { nudgeTurn(big ? 5 : 1); e.accepted = true }
        else if (e.key === Qt.Key_BracketLeft) { nudgeTurn(-5); e.accepted = true }
        else if (e.key === Qt.Key_BracketRight) { nudgeTurn(5); e.accepted = true }
        else if (e.key === Qt.Key_Plus || e.key === Qt.Key_Equal) { nudgeSize(big ? 0.1 : 0.01); e.accepted = true }
        else if (e.key === Qt.Key_Minus || e.key === Qt.Key_Underscore) { nudgeSize(big ? -0.1 : -0.01); e.accepted = true }
        else if (e.key === Qt.Key_Delete && selPinned) { unpin(selStop); e.accepted = true }
        else if (e.key === Qt.Key_Escape && selStop !== null) { selT = -1; e.accepted = true }
        else if (e.key === Qt.Key_Space) { playToggleRequested(); e.accepted = true }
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
        hostPlaces: rp.placeKinds
    }

    Item {
        id: ovl
        anchors.fill: base
        visible: base.hasMap
        function toX(x, y, l) { return base.px(rp.mx(x, y, l)) }
        // markers are drawn only inside the view (never over the rest of the page)
        function inView(x, y, m) { return x >= -m && y >= -m && x <= width + m && y <= height + m }
        function toY(x, y, l) { return base.py(rp.my(x, y, l)) }

        // canvas pixels of every drawn route point (one pass per change of placement or route)
        readonly property var routePath: {
            var out = [], i
            if (rp.frozen) {
                var line = rp.route && rp.route.onMap ? rp.route.onMap : []
                for (i = 0; i < line.length; ++i) out.push(Qt.point(base.px(line[i].x), base.py(line[i].y)))
                return out
            }
            for (i = 0; i < rp.pts.length; ++i) {
                var p = rp.pts[i]
                out.push(Qt.point(toX(p.x, p.y, p.l), toY(p.x, p.y, p.l)))
            }
            return out
        }
        // "you" on the canvas
        readonly property real cux: rp.hasCursor ? toX(rp.cursor.x, rp.cursor.y, rp.cursor.l) : 0
        readonly property real cuy: rp.hasCursor ? toY(rp.cursor.x, rp.cursor.y, rp.cursor.l) : 0
        readonly property int ci: rp.hasCursor ? Math.min(Math.max(rp.cursor.i, 0), routePath.length - 1) : routePath.length - 1
        // walked up to "you" in full ink, the rest dim; without a cursor the whole line is drawn as walked
        readonly property var walkedPath: {
            if (!rp.hasCursor) return routePath
            var out = routePath.slice(0, ci + 1)
            out.push(Qt.point(cux, cuy))
            return out
        }
        readonly property var restPath: {
            if (!rp.hasCursor) return []
            var out = [Qt.point(cux, cuy)]
            return out.concat(routePath.slice(ci + 1))
        }
        // a segment cut to the view (Liang-Barsky): nothing is ever drawn outside the map box
        function cut(x1, y1, x2, y2) {
            var t0 = 0, t1 = 1, dx = x2 - x1, dy = y2 - y1
            var p = [-dx, dx, -dy, dy], q = [x1, width - x1, y1, height - y1]
            for (var i = 0; i < 4; ++i) {
                if (p[i] === 0) { if (q[i] < 0) return null; continue }
                var r = q[i] / p[i]
                if (p[i] < 0) { if (r > t1) return null; t0 = Math.max(t0, r) }
                else { if (r < t0) return null; t1 = Math.min(t1, r) }
            }
            return { x1: x1 + t0 * dx, y1: y1 + t0 * dy, x2: x1 + t1 * dx, y2: y1 + t1 * dy }
        }
        // a polyline cut to the view: the pieces inside it (a route placed half off the map is drawn
        // only where the map is - never over the rest of the page, whatever the scene graph backend)
        function clip(pts) {
            var out = [], cur = []
            for (var i = 0; i + 1 < pts.length; ++i) {
                var c = cut(pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y)
                if (c === null) { if (cur.length > 1) out.push(cur); cur = []; continue }
                if (!cur.length) cur.push(Qt.point(c.x1, c.y1))
                cur.push(Qt.point(c.x2, c.y2))
                if (c.x2 !== pts[i + 1].x || c.y2 !== pts[i + 1].y) { if (cur.length > 1) out.push(cur); cur = [] }
            }
            if (cur.length > 1) out.push(cur)
            return out
        }
        function clipAll(list) {
            var out = []
            for (var k = 0; k < list.length; ++k) out = out.concat(clip(list[k]))
            return out
        }
        readonly property var routeClip: clip(routePath)
        readonly property var walkedClip: clip(walkedPath)
        readonly property var restClip: clip(restPath)
        // parts of the line outside the outline (bridge.checkPlacement index runs into the drawn path)
        readonly property var outsidePaths: {
            var runs = rp.check && rp.check.outside ? rp.check.outside : []
            var out = []
            for (var r = 0; r < runs.length; ++r) {
                var seg = routePath.slice(Math.max(runs[r][0], 0), Math.min(runs[r][1], routePath.length - 1) + 1)
                if (seg.length > 1) out.push(seg)
            }
            return clipAll(out)
        }
        function nearest(x, y) {
            var best = -1, bd = 1e9
            for (var i = 0; i < routePath.length; ++i) {
                var dx = routePath[i].x - x, dy = routePath[i].y - y
                var d = dx * dx + dy * dy
                if (d < bd) { bd = d; best = i }
            }
            return { i: best, d: Math.sqrt(bd) }
        }
        // a generator / exit-gate stop under the pointer (the ones that can be moved), else null
        function hitStop(x, y) {
            if (!rp.timed) return null
            var best = null, bd = 10
            for (var i = 0; i < rp.stopList.length; ++i) {
                var s = rp.stopList[i]
                if (s.movable !== true) continue
                var d = Math.hypot(toX(s.x, s.y, s.l) - x, toY(s.x, s.y, s.l) - y)
                if (d < bd) { bd = d; best = s }
            }
            return best
        }
        // a stop or a mark under the pointer: its trial time, else -1
        function hitMoment(x, y) {
            if (!rp.timed) return -1
            var best = -1, bd = 9
            for (var i = 0; i < rp.stopList.length; ++i) {
                var s = rp.stopList[i], d = Math.hypot(toX(s.x, s.y, s.l) - x, toY(s.x, s.y, s.l) - y)
                if (d < bd) { bd = d; best = s.t }
            }
            for (var j = 0; j < rp.markList.length; ++j) {
                var m = rp.markList[j], dm = Math.hypot(toX(m.x, m.y, m.l) - x, toY(m.x, m.y, m.l) - 12 - y)
                if (dm < bd) { bd = dm; best = m.t }
            }
            for (var p = 0; p < rp.placeList.length; ++p) {  // a pallet / vault marker (the basement is an area)
                var pl = rp.placeList[p]
                if (pl.kind === "basement") continue
                var dp = Math.hypot(toX(pl.x, pl.y, pl.l) - x, toY(pl.x, pl.y, pl.l) - y)
                if (dp < bd) { bd = dp; best = pl.t }
            }
            return best
        }

        // drag to move, click the line / a stop / a mark to watch from there, drag "you" to scrub
        MouseArea {
            id: mover
            anchors.fill: parent
            hoverEnabled: true
            property real lx: 0
            property real ly: 0
            property real px0: 0
            property real py0: 0
            property int mode: 0      // 0 idle, 1 moving, 2 scrubbing, 3 click-to-seek (until it moves), 4 moving one stop
            property var grab: null   // the stop pressed on, and where it was then (map metres)
            property real gx: 0
            property real gy: 0
            property real pendingT: -1
            property string over: ""  // what the pointer is over: "stop" | "you" | "moment" | "line" | ""
            cursorShape: mode === 1 || mode === 4 ? Qt.ClosedHandCursor
                       : over === "you" || over === "stop" ? Qt.SizeAllCursor
                       : over !== "" ? Qt.PointingHandCursor : Qt.OpenHandCursor
            function hoverAt(x, y) {
                if (ovl.hitStop(x, y) !== null) return "stop"  // before "you": paused at a generator, "you" stand on it
                if (rp.hasCursor && Math.hypot(x - ovl.cux, y - ovl.cuy) <= 12) return "you"
                if (ovl.hitMoment(x, y) >= 0) return "moment"
                if (rp.timed && ovl.nearest(x, y).d <= 6) return "line"
                return ""
            }
            onPressed: (m) => {
                rp.forceActiveFocus()
                lx = m.x; ly = m.y; px0 = m.x; py0 = m.y
                var what = hoverAt(m.x, m.y)
                grab = null
                if (what === "stop") {
                    grab = ovl.hitStop(m.x, m.y)
                    rp.selT = grab.t
                    gx = rp.mx(grab.x, grab.y, grab.l); gy = rp.my(grab.x, grab.y, grab.l)
                    pendingT = grab.t; mode = 3
                    return
                }
                if (what === "you") { mode = 2; return }
                if (what === "moment") { pendingT = ovl.hitMoment(m.x, m.y); mode = 3; return }
                if (what === "line") { pendingT = rp.pts[ovl.nearest(m.x, m.y).i].t; mode = 3; return }
                pendingT = -1
                mode = 3  // a plain click on the map only deselects; a drag moves
            }
            onPositionChanged: (m) => {
                if (!pressed) { over = hoverAt(m.x, m.y); return }
                if (mode === 2) {
                    var n = ovl.nearest(m.x, m.y)
                    if (n.i >= 0) rp.seekRequested(rp.pts[n.i].t)
                    return
                }
                if (mode === 3 && Math.hypot(m.x - px0, m.y - py0) > 4) { rp.mark(false); mode = grab !== null ? 4 : 1 }
                if (mode === 4) {  // by as much as the pointer moved: the marker does not jump under it
                    rp.pinTo(grab, gx + (m.x - px0) / base.s, gy + (m.y - py0) / base.s)
                }
                if (mode === 1) {
                    rp.moveBy((m.x - lx) / base.s, (m.y - ly) / base.s)
                    lx = m.x; ly = m.y
                }
            }
            onReleased: {
                if (mode === 3 && pendingT >= 0) rp.seekRequested(pendingT)
                else if (mode === 3) rp.selT = -1
                mode = 0
            }
            onExited: over = ""
            onWheel: (w) => {
                var up = w.angleDelta.y > 0 ? 1 : -1
                if (w.modifiers & Qt.ControlModifier) rp.nudgeSize(up * 0.02)
                else rp.nudgeTurn(up * (w.modifiers & Qt.ShiftModifier ? 1 : 5))
            }
        }

        // the map's own candidate spots (hollow, faint): a well-placed route's stops sit on them
        Repeater {
            model: rp.view && rp.view.gens ? rp.view.gens : []
            GenMarker {
                size: 10
                visible: ovl.inView(x + 5, y + 5, 0)
                x: Math.round(base.px(modelData.x) - 5); y: Math.round(base.py(modelData.y) - 5)
                genState: "candidate"
                opacity: 0.7
            }
        }
        Repeater {
            model: rp.view && rp.view.gates ? rp.view.gates : []
            GateMarker {
                visible: ovl.inView(x, y, 0)
                x: Math.round(base.px(modelData.x)); y: Math.round(base.py(modelData.y))
                gateState: "candidate"
                facing: modelData.facing
                calm: true
            }
        }

        // the route: a dark keyline under all of it, the rest dim, the walked part in full ink
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.onLight
                strokeWidth: 4
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.routeClip }
            }
            ShapePath {
                strokeColor: theme.trail
                strokeWidth: 1.5
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.restClip }
            }
            ShapePath {
                strokeColor: rp.hasCursor ? theme.player : theme.route
                strokeWidth: 2
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.walkedClip }
            }
        }
        // where the line leaves the outline: dashed amber over it (and named in the summary line)
        Shape {
            objectName: "routeOutside"
            anchors.fill: parent
            visible: ovl.outsidePaths.length > 0
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.warn
                strokeWidth: 2
                fillColor: "transparent"
                strokeStyle: ShapePath.DashLine
                dashPattern: [2, 2]
                capStyle: ShapePath.FlatCap
                PathMultiline { paths: ovl.outsidePaths }
            }
        }

        // spawn (route origin): a hollow ring in `player`
        Rectangle {
            visible: rp.pts.length > 0 && !rp.frozen && ovl.inView(x + 6, y + 6, 0)
            width: 12; height: 12; radius: 6
            x: Math.round(ovl.toX(0, 0, 0) - 6); y: Math.round(ovl.toY(0, 0, 0) - 6)
            color: theme.onLight
            border.color: theme.player
            border.width: 2
        }

        // an exit-gate mark that is not at the outer wall: an amber ring and a dashed line to the wall
        readonly property var gate: rp.check && rp.check.gate ? rp.check.gate : ({})
        readonly property bool gateOff: gate.d !== undefined && gate.atWall === false
        readonly property var gateSeg: gateOff ? cut(base.px(gate.x || 0), base.py(gate.y || 0), base.px(gate.wx || 0), base.py(gate.wy || 0)) : null
        Shape {
            anchors.fill: parent
            visible: ovl.gateSeg !== null
            ShapePath {
                strokeColor: theme.warn
                strokeWidth: 1
                strokeStyle: ShapePath.DashLine
                dashPattern: [3, 3]
                fillColor: "transparent"
                startX: ovl.gateSeg ? ovl.gateSeg.x1 : 0; startY: ovl.gateSeg ? ovl.gateSeg.y1 : 0
                PathLine { x: ovl.gateSeg ? ovl.gateSeg.x2 : 0; y: ovl.gateSeg ? ovl.gateSeg.y2 : 0 }
            }
        }
        Rectangle {
            objectName: "gateWallHint"
            visible: ovl.gateOff && ovl.inView(x + 12, y + 12, 0)
            width: 24; height: 24; radius: 12
            x: Math.round(base.px(ovl.gate.x || 0) - 12)
            y: Math.round(base.py(ovl.gate.y || 0) - 12)
            color: "transparent"
            border.color: theme.warn
            border.width: 1.5
        }

        // what the player did at places, in the pane's own marker language (under the stops): a pallet they
        // dropped, a vault spot (window or pallet - unknown), the basement as an area. One that happens AFTER
        // the playhead is dim: the pallet was still standing at that moment of the video.
        Repeater {
            objectName: "routePlaces"
            model: rp.placeList
            DiscoveredMarker {
                // the basement's 15 m, never past the view's edge (nothing is drawn outside the map box)
                readonly property real rpx: modelData.kind === "basement"
                                            ? Math.max(10, Math.min(15 * rp.size * base.s, 0.35 * Math.min(ovl.width, ovl.height),
                                                                    x, y, ovl.width - x, ovl.height - y)) : 0
                visible: ovl.inView(x, y, -6)
                x: Math.round(ovl.toX(modelData.x, modelData.y, modelData.l)); y: Math.round(ovl.toY(modelData.x, modelData.y, modelData.l))
                kind: modelData.kind
                discState: modelData.kind === "pallet" ? "dropped" : "seen"
                approx: modelData.kind === "basement"
                areaPx: rpx
                hair: base.hair
                calm: true
                opacity: rp.hasCursor && modelData.t > rp.cursor.t + 0.05 ? 0.35 : 1.0
            }
        }

        // stops, in the marker language (generator = diamond, exit gate = bar, others = small dot);
        // generator stops carry their visit order
        Repeater {
            model: rp.stopList
            Item {
                visible: ovl.inView(x, y, 0)
                x: Math.round(ovl.toX(modelData.x, modelData.y, modelData.l)); y: Math.round(ovl.toY(modelData.x, modelData.y, modelData.l))
                readonly property bool mine: rp.isPinned(modelData)
                // selected: a ring; moved by the player: the pane's white "yours" keyline
                Rectangle {
                    visible: modelData.movable === true && modelData.t === rp.selT
                    x: -14; y: -14; width: 28; height: 28; radius: 14
                    color: "transparent"
                    border.color: theme.focusRing
                    border.width: 1.5
                }
                Rectangle {
                    objectName: "pinnedStop"
                    visible: parent.mine
                    x: -8; y: -8; width: 16; height: 16
                    rotation: modelData.what === "generator" ? 45 : 0
                    color: theme.onLight
                    border.color: theme.player
                    border.width: 1.5
                    antialiasing: true
                }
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
                MapLabel {
                    visible: (modelData.n || 0) > 0
                    x: parent.mine || modelData.t === rp.selT ? 15 : 11; y: -9
                    text: modelData.n || ""
                    px: 10
                    bold: true
                    badge: true
                    ink: theme.text
                }
            }
        }
        // the player's own hotkey marks: a pin (pole + glyph on a dark badge) standing on the spot
        Repeater {
            model: rp.markList
            Item {
                visible: ovl.inView(x, y - 22, 0) && ovl.inView(x, y, 0)
                x: Math.round(ovl.toX(modelData.x, modelData.y, modelData.l)); y: Math.round(ovl.toY(modelData.x, modelData.y, modelData.l))
                Rectangle { x: 0; y: -8; width: 1; height: 8; color: theme.player }
                Rectangle {
                    x: -8; y: -22; width: 16; height: 16; radius: 8
                    color: theme.mapLabelBack
                    border.color: theme.hairlineStrong
                    border.width: 1
                    MarkGlyph { anchors.centerIn: parent; g: 9; kind: modelData.kind }
                }
            }
        }

        // turn handle: an arm from the pivot to a round grip, pointing along the route's "up"
        // (shortened where needed so the grip never leaves the view)
        readonly property real pivX: base.px(rp.mx(rp.pvx, rp.pvy))
        readonly property real pivY: base.py(rp.my(rp.pvx, rp.pvy))
        readonly property real armPx: {
            var want = Math.min(Math.max(rp.reach * rp.size * base.s * 0.6 + 20, 56), 140)
            var cx = pivX, cy = pivY, dx = Math.sin(rp.rad), dy = -Math.cos(rp.rad), m = 16
            var t = want
            if (dx > 1e-6) t = Math.min(t, (width - m - cx) / dx)
            else if (dx < -1e-6) t = Math.min(t, (m - cx) / dx)
            if (dy > 1e-6) t = Math.min(t, (height - m - cy) / dy)
            else if (dy < -1e-6) t = Math.min(t, (m - cy) / dy)
            return Math.max(28, t)
        }
        readonly property real hx: pivX + Math.sin(rp.rad) * armPx
        readonly property real hy: pivY - Math.cos(rp.rad) * armPx
        readonly property var armSeg: width > 0 && height > 0 ? cut(pivX, pivY, hx, hy) : null
        Shape {
            anchors.fill: parent
            visible: ovl.armSeg !== null
            ShapePath {
                strokeColor: theme.textDim
                strokeWidth: 1
                strokeStyle: ShapePath.DashLine
                dashPattern: [3, 3]
                fillColor: "transparent"
                startX: ovl.armSeg ? ovl.armSeg.x1 : 0; startY: ovl.armSeg ? ovl.armSeg.y1 : 0
                PathLine { x: ovl.armSeg ? ovl.armSeg.x2 : 0; y: ovl.armSeg ? ovl.armSeg.y2 : 0 }
            }
        }
        Rectangle {
            visible: !rp.youInView && ovl.inView(ovl.pivX, ovl.pivY, 0)
            x: Math.round(ovl.pivX - 3); y: Math.round(ovl.pivY - 3)
            width: 6; height: 6; radius: 3
            color: theme.textDim
        }

        // "you" at the playhead: the pane's player marker with the camera's heading. Downed / carried /
        // hooked: no cone (the camera is not the player's) and a word saying so instead of a guess.
        PlayerMarker {
            id: you
            objectName: "playbackYou"
            visible: rp.youInView
            x: ovl.cux; y: ovl.cuy
            readonly property var leg: rp.hasCursor ? rp.legAt(rp.cursor.l) : null
            heading: rp.hasCursor && rp.cursor.heading >= 0 ? (rp.cursor.heading + rp.psi + (leg ? leg.turn : 0) + 720) % 360 : -1
            sigmaPx: 0
            poseStatus: "locked"
        }
        MapLabel {
            visible: rp.youInView && (rp.cursor.note || "") !== "" && ovl.inView(x, y, 0)
            x: Math.round(ovl.cux); y: Math.round(ovl.cuy - 20)
            text: (rp.cursor.note || "") + " — heading unknown"
            px: 10
            ink: theme.text
        }

        Rectangle {
            id: grip
            objectName: "routeTurnHandle"
            visible: ovl.inView(ovl.hx, ovl.hy, 0) && ovl.width > 0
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
                onPressed: (m) => {
                    var p = mapToItem(ovl, m.x, m.y)
                    // a generator under the handle wins: the press goes to the map below
                    if (ovl.hitStop(p.x, p.y) !== null) { m.accepted = false; return }
                    rp.forceActiveFocus(); rp.mark(false)
                }
                onPositionChanged: (m) => {
                    if (!pressed) return
                    var p = mapToItem(ovl, m.x, m.y)
                    var dx = p.x - ovl.pivX, dy = p.y - ovl.pivY
                    if (Math.hypot(dx, dy) < 8) return
                    rp.turnTo(Math.atan2(dx, -dy) * 180 / Math.PI)
                }
            }
        }

        // not placed yet: the route is only where it starts (suggestion or middle), say so
        Rectangle {
            visible: rp.notPlaced
            x: 8; y: 8
            height: 22
            width: npTxt.implicitWidth + 16
            radius: theme.radiusTiny
            color: theme.mapLabelBack
            Text {
                id: npTxt
                anchors.centerIn: parent
                text: "Not placed on the map yet"
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 11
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
