import QtQuick
import QtQuick.Shapes

// One trial's route on its map, as the editor has it (Routes page, outside trials; docs/UI_DESIGN.md "Routes").
// ALL geometry is Python's (ui/route_editor.py through bridge.routeEdit): `ev` holds the solved route per DRAWN vertex
// (xs / ys, map metres, the same vertices as pb.path), its pieces (they part at a carry / hook), the carries as links,
// one marker per generator / gate with its visits, the keyframes, the issues and the strain. This file only draws them
// and turns pointer / keys into edit requests (`editRequested`) - never a coordinate of its own.
//
// Gestures (nothing happens by accident):
//   plain drag on the map or the line   = pan (when zoomed in); wheel = zoom about the pointer; F = fit
//   click the line / a moment           = watch from there; drag "you" = scrub
//   drag a keyframe / generator / gate  = move it (one undo step); it snaps to wall corners and walls, Alt = no snap;
//                                         a generator dropped on another generator joins them
//   the selection's grips               = move (four arrows) and turn (round grip on the arm) about the pivot
//                                         (crosshair: drag it to turn about another point); Ctrl + drag = move it too
//   keys (map focused)                  = arrows 1 m, Q / E 1 deg, + / - 1 % (Shift: ten times finer), K "I was here",
//                                         L lock, Delete, Esc, Ctrl+Z / Ctrl+Y, hold C = compare with the saved route
FocusScope {
    id: rp
    property var ev: ({})          // bridge.routeEdit(...) view
    property var view: ({})        // bridge.routeMap(mapId)
    property var pb: ({})          // bridge.playback when it belongs to this route
    property var cursor: ({})      // bridge.playCursor
    property string sel: ""        // "" | "route" | "piece:k" | "anchor:t" | "object:t0" | "issue:i"
    property bool snapOn: true
    // "Help me place it": while a question is open the route is hidden (the view has none) and a click on the map is the
    // answer (`guidePick`, confirmed on the page); Enter confirms
    readonly property bool asking: ready && !!ev.guide && ev.guide.blind === true && ev.guide.t >= 0
    property var guidePick: null
    signal guideConfirm()
    signal editRequested(string op, var args, bool later)
    signal seekRequested(real t)
    signal playToggleRequested()
    signal keyframeRequested()
    signal compareRequested(bool on)

    // ---- what the bridge gave
    readonly property bool hasMap: base.hasMap
    readonly property bool ready: ev.ok === true
    readonly property bool timed: ready && ev.timed === true && !!pb && pb.state === "ready" && (pb.path || []).length === (ev.xs || []).length
    readonly property bool editable: ready && ev.compare !== true
    readonly property var xs: ready ? ev.xs : []
    readonly property var ys: ready ? ev.ys : []
    readonly property var pieces: ready ? (ev.pieces || []) : []
    // the piece under the pointer (its number tab and its carry labels show then; otherwise only the selected one's)
    property int hoverPiece: -1
    function pieceIndexAt(t) {
        for (var i = 0; i < pieces.length; ++i) if (t <= pieces[i].t1 + 1e-6) return i
        return pieces.length - 1
    }
    function pieceShown(k) { return k >= 0 && (k === selPiece || k === hoverPiece) }
    readonly property var anchorList: ready ? (ev.anchors || []) : []
    readonly property var objectList: ready ? (ev.objects || []) : []
    readonly property var linkList: ready ? (ev.links || []) : []
    readonly property var issueList: ready ? (ev.issues || []) : []
    readonly property var markList: timed ? (pb.marks || []) : []
    readonly property var placeList: timed ? (pb.places || []) : []
    readonly property var placeKinds: {
        var out = []
        for (var i = 0; i < placeList.length; ++i)
            if (out.indexOf(placeList[i].kind) < 0) out.push(placeList[i].kind)
        return out
    }
    readonly property var placement: ready ? ev.placement : ({ x0: 0, y0: 0, psi: 0, scale: 1 })
    // kept for the tests and the page: the whole route's numbers as the editor has them
    readonly property real x0: placement.x0
    readonly property real y0: placement.y0
    readonly property real psi: placement.psi
    readonly property real size: placement.scale
    readonly property bool canUndo: ready && ev.canUndo === true
    readonly property bool canRedo: ready && ev.canRedo === true

    // ---- the selection
    readonly property string target: sel === "" || sel.indexOf("issue:") === 0 ? "" : sel
    readonly property int selPiece: target.indexOf("piece:") === 0 ? Number(target.split(":")[1]) : -1
    readonly property var selAnchor: {
        if (target.indexOf("anchor:") !== 0) return null
        var t = Number(target.split(":")[1])
        for (var i = 0; i < anchorList.length; ++i) if (Math.abs(anchorList[i].t - t) < 0.005) return anchorList[i]
        return null
    }
    readonly property var selObject: {
        if (target.indexOf("object:") !== 0) return null
        var t = Number(target.split(":")[1])
        for (var i = 0; i < objectList.length; ++i)
            if (objectList[i].visits.some(v => Math.abs(v - t) < 0.005)) return objectList[i]
        return null
    }
    readonly property var selIssue: sel.indexOf("issue:") === 0 ? (issueList[Number(sel.split(":")[1])] || null) : null
    // a stretch the route had to bend clearly beyond walking (ev.stretches): selected by a click on it, said in words
    readonly property var stretchList: ready ? (ev.stretches || []) : []
    readonly property var selStretch: sel.indexOf("stretch:") === 0 ? (stretchList[Number(sel.split(":")[1])] || null) : null
    function stretchAt(i) {
        for (var k = 0; k < stretchList.length; ++k) if (i >= stretchList[k].i0 && i <= stretchList[k].i1) return k
        return -1
    }
    // a selection that went away (undo, a merge) is nothing selected
    onAnchorListChanged: if (target.indexOf("anchor:") === 0 && selAnchor === null) sel = ""
    onObjectListChanged: if (target.indexOf("object:") === 0 && selObject === null) sel = ""
    onPiecesChanged: if (selPiece >= pieces.length) sel = ""

    // the cursor ("you") on the map: between the drawn vertices around the playhead
    readonly property bool hasCursor: timed && !!cursor && cursor.known === true && cursor.i >= 0
    readonly property real youX: hasCursor ? lerp(xs, cursor.i, cursor.t) : 0
    readonly property real youY: hasCursor ? lerp(ys, cursor.i, cursor.t) : 0
    function lerp(arr, i, t) {
        var p = pb.path || [], j = Math.min(i + 1, arr.length - 1)
        if (i < 0 || j < 0 || i >= arr.length || j >= p.length || i >= p.length) return 0  // (a view being replaced)
        if (j === i || p[j].t <= p[i].t) return arr[i]
        var f = Math.min(Math.max((t - p[i].t) / (p[j].t - p[i].t), 0), 1)
        return arr[i] + f * (arr[j] - arr[i])
    }
    function pieceAt(t) {
        for (var k = 0; k < pieces.length; ++k) if (t <= pieces[k].t1 + 1e-6) return pieces[k]
        return pieces.length ? pieces[pieces.length - 1] : null
    }
    readonly property bool youInView: hasCursor && ovl.inView(base.px(youX), base.py(youY), 0)

    // ---- the pivot: one the player dragged (for this selection), else the editor's choice for it
    property var customPivot: null    // {x, y, target}
    onTargetChanged: customPivot = null
    readonly property var pivot: {
        if (customPivot !== null && customPivot.target === target) return { x: customPivot.x, y: customPivot.y, why: "about the point you chose" }
        if (selAnchor !== null) return { x: selAnchor.x, y: selAnchor.y, why: "" }
        if (selObject !== null) return { x: selObject.x, y: selObject.y, why: "" }
        if (selPiece >= 0 && pieces[selPiece]) return { x: pieces[selPiece].px, y: pieces[selPiece].py, why: pieces[selPiece].pivotWhy }
        var rp0 = ready ? ev.routePivot : ({ x: 0, y: 0, why: "" })
        if (rp0.why !== "about the locked keyframe" && youInView) return { x: youX, y: youY, why: "about you (the video's moment)" }
        return rp0
    }
    // the selection's own "up" (the turn grip's arm): the route's turn, or the piece's
    readonly property real targetTurn: selPiece >= 0 && pieces[selPiece] ? pieces[selPiece].turn : psi
    readonly property bool canTurn: target === "route" || selPiece >= 0
    readonly property bool hasGrips: editable && hasMap && canTurn && xs.length > 1

    // ---- requests (the page sends them to the bridge; `later` = coalesced to one per frame)
    function send(op, args) { editRequested(op, args || ({}), false) }
    // any press, key, zoom or pan counts as working on this route: from then on a late automatic placement only
    // fills the guess cards and never moves the route (sent once per route)
    function touch() { if (ev && ev.ok && ev.interacted !== true) send("touch") }
    // while a press lasts the map keeps its size: a selection, a changed button row or a guess landing must not
    // rescale the map under the mouse (the host binds its width / height to heldW / heldH while this is true)
    readonly property bool gestureOn: mover.pressed || moverGrip.pressed || turner.pressed
    property real heldW: 0
    property real heldH: 0
    // a placement that landed by itself on an untouched route: the view is fitted once, nothing animates
    readonly property int fitSeq: ev && ev.fitSeq ? ev.fitSeq : 0
    onFitSeqChanged: if (fitSeq > 0) fit()
    function sendLater(op, args) { editRequested(op, args || ({}), true) }
    function fmt(t) { var s = Math.max(0, Math.floor(t)); return Math.floor(s / 60) + ":" + (s % 60 < 10 ? "0" : "") + (s % 60) }
    // keys and buttons: one undo step per burst (the editor coalesces equal words)
    function nudge(dxm, dym) {
        if (!editable) return
        if (selAnchor !== null) send("transform", { target: target, dx: dxm, dy: dym })
        else if (selObject !== null) send("transform", { target: "object:" + selObject.id, dx: dxm, dy: dym })
        else if (target !== "") send("transform", { target: target, dx: dxm, dy: dym, px: pivot.x, py: pivot.y })
        else panBy(-dxm * base.s, -dym * base.s)
    }
    function nudgeTurn(d) { if (editable && canTurn) send("transform", { target: target, dpsi: d, px: pivot.x, py: pivot.y }) }
    function nudgeSize(d) {
        if (!editable) return
        send("transform", { target: "route", k: Math.max(0.01, (size + d) / size), px: pivot.x, py: pivot.y })
    }
    function turnTo(deg) { nudgeTurn(((deg - targetTurn) % 360 + 540) % 360 - 180) }
    function sizeTo(k) { if (editable && k > 0) send("transform", { target: "route", k: k / size, px: pivot.x, py: pivot.y }) }

    // ---- zoom and pan (MapCanvas recomputes the view: never a bitmap zoom)
    readonly property real zoomMax: 8
    function zoomAt(f, px, py) {
        touch()
        var z0 = base.userZoom, z1 = Math.min(Math.max(z0 * f, 1), zoomMax)
        if (z1 === z0) return
        var mx = (px - base.ox) / base.s, my = (py - base.oy) / base.sy
        var cx = z0 > 1 ? base.userCX : base.mapW / 2, cy = z0 > 1 ? base.userCY : base.mapH / 2
        base.userCX = Math.min(Math.max(mx + (cx - mx) * z0 / z1, 0), base.mapW)
        base.userCY = Math.min(Math.max(my + (cy - my) * z0 / z1, 0), base.mapH)
        base.userZoom = z1
    }
    function panBy(dxp, dyp) {
        if (base.userZoom <= 1) return
        touch()
        base.userCX = Math.min(Math.max(base.userCX - dxp / base.s, 0), base.mapW)
        base.userCY = Math.min(Math.max(base.userCY - dyp / base.sy, 0), base.mapH)
    }
    function fit() { base.userZoom = 1; base.userCX = base.mapW / 2; base.userCY = base.mapH / 2 }
    // bring a map point into view (a keyframe picked in the list)
    function show(x, y) {
        var px = base.px(x), py = base.py(y)
        if (px < 24 || py < 24 || px > ovl.width - 24 || py > ovl.height - 24) {
            if (base.userZoom > 1) { base.userCX = x; base.userCY = y }
        }
    }

    activeFocusOnTab: true
    clip: true
    Accessible.role: Accessible.Graphic
    Accessible.name: "Route on the map. Click a keyframe, a generator or a piece number to select it. Arrow keys move the selection, Q and E turn it, plus and minus size the route, K adds a keyframe at the video's moment, Control Z undoes."
    Keys.onPressed: (e) => {
        touch()
        var fine = (e.modifiers & Qt.ShiftModifier) !== 0
        var ctrl = (e.modifiers & Qt.ControlModifier) !== 0
        var step = fine ? 0.1 : 1
        if (e.key === Qt.Key_C && !e.isAutoRepeat && !ctrl) { compareRequested(true); e.accepted = true; return }
        if (ctrl && e.key === Qt.Key_Z) { send(fine ? "redo" : "undo"); e.accepted = true }
        else if (ctrl && e.key === Qt.Key_Y) { send("redo"); e.accepted = true }
        else if (e.key === Qt.Key_Left) { nudge(-step, 0); e.accepted = true }
        else if (e.key === Qt.Key_Right) { nudge(step, 0); e.accepted = true }
        else if (e.key === Qt.Key_Up) { nudge(0, -step); e.accepted = true }
        else if (e.key === Qt.Key_Down) { nudge(0, step); e.accepted = true }
        else if (e.key === Qt.Key_Q) { nudgeTurn(-step); e.accepted = true }
        else if (e.key === Qt.Key_E) { nudgeTurn(step); e.accepted = true }
        else if (e.key === Qt.Key_Plus || e.key === Qt.Key_Equal) { nudgeSize(fine ? 0.001 : 0.01); e.accepted = true }
        else if (e.key === Qt.Key_Minus || e.key === Qt.Key_Underscore) { nudgeSize(fine ? -0.001 : -0.01); e.accepted = true }
        else if (e.key === Qt.Key_K) { keyframeRequested(); e.accepted = true }
        else if (e.key === Qt.Key_L && selAnchor !== null) { send("set_anchor", { t: selAnchor.t, locked: !selAnchor.locked }); e.accepted = true }
        else if (e.key === Qt.Key_Delete && selAnchor !== null) { send("delete_anchor", { t: selAnchor.t }); e.accepted = true }
        else if (e.key === Qt.Key_Delete && selObject !== null && selObject.anchored) { send("object_reset", { t: selObject.id }); e.accepted = true }
        else if (e.key === Qt.Key_Escape) { if (mover.mode >= 4) mover.cancel(); else sel = ""; e.accepted = true }
        else if (e.key === Qt.Key_F || e.key === Qt.Key_Home) { fit(); e.accepted = true }
        else if (e.key === Qt.Key_Space) { playToggleRequested(); e.accepted = true }
        else if ((e.key === Qt.Key_Return || e.key === Qt.Key_Enter) && asking && guidePick !== null) { guideConfirm(); e.accepted = true }
    }
    Keys.onReleased: (e) => { if (e.key === Qt.Key_C && !e.isAutoRepeat) { compareRequested(false); e.accepted = true } }
    onActiveFocusChanged: if (!activeFocus && ev.compare === true) compareRequested(false)

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: theme.bg
        border.width: rp.activeFocus ? 2 : 1
        border.color: rp.activeFocus ? theme.focusRing : rp.ev.compare === true ? theme.warn : theme.hairline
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
        function inView(x, y, m) { return x >= -m && y >= -m && x <= width + m && y <= height + m }

        // canvas pixels of every drawn vertex (one pass per new solve or view change)
        readonly property var routePath: {
            var out = [], xs = rp.xs, ys = rp.ys
            for (var i = 0; i < xs.length; ++i) out.push(Qt.point(base.px(xs[i]), base.py(ys[i])))
            return out
        }
        readonly property int ci: rp.hasCursor ? Math.min(rp.cursor.i, routePath.length - 1) : routePath.length - 1
        // the walked line in pieces (a carry is never drawn as walked path: its link is dashed)
        function piecesOf(lo, hi) {   // vertex range [lo, hi] cut into the pieces
            var out = []
            if (!rp.pieces.length) { if (hi - lo >= 1) out.push(routePath.slice(lo, hi + 1)); return out }
            for (var k = 0; k < rp.pieces.length; ++k) {
                var a = Math.max(rp.pieces[k].i0, lo), b = Math.min(rp.pieces[k].i1 - 1, hi)
                if (b - a >= 1) out.push(routePath.slice(a, b + 1))
            }
            return out
        }
        readonly property var walkedPaths: {
            var out = piecesOf(0, ci)
            if (rp.hasCursor && out.length) out[out.length - 1].push(Qt.point(base.px(rp.youX), base.py(rp.youY)))
            return clipAll(out)
        }
        readonly property var restPaths: rp.hasCursor ? clipAll(piecesOf(ci, routePath.length - 1)) : []
        readonly property var allPaths: clipAll(piecesOf(0, routePath.length - 1))
        readonly property var selPath: rp.selPiece >= 0 && rp.pieces[rp.selPiece]
            ? clipAll([routePath.slice(rp.pieces[rp.selPiece].i0, rp.pieces[rp.selPiece].i1)]) : []
        // strain: a band under the line - wider where the shape cannot be right (readable without colour)
        function runPaths(level) {
            var runs = rp.ready ? (rp.ev.strainRuns || []) : [], out = []
            for (var r = 0; r < runs.length; ++r)
                if (runs[r].level === level) out.push(routePath.slice(runs[r].i0, runs[r].i1 + 1))
            return clipAll(out)
        }
        readonly property var bentPaths: runPaths(1)
        readonly property var wrongPaths: runPaths(2)
        readonly property var outsidePaths: {
            var runs = rp.ready && rp.ev.check ? (rp.ev.check.outside || []) : [], out = []
            for (var r = 0; r < runs.length; ++r) {
                var seg = routePath.slice(Math.max(runs[r][0], 0), Math.min(runs[r][1], routePath.length - 1) + 1)
                if (seg.length > 1) out.push(seg)
            }
            return clipAll(out)
        }
        // the line as it was when the gesture began: the change is previewed against it
        property var ghost: []
        // object spokes: from each visit's place on the route to the one marker (the route re-tethers to it)
        readonly property var spokePaths: {
            var out = []
            for (var i = 0; i < rp.objectList.length; ++i) {
                var o = rp.objectList[i]
                for (var j = 0; j < (o.spokes || []).length; ++j) {
                    var sp = o.spokes[j]
                    if (Math.hypot(sp.x - o.x, sp.y - o.y) * base.s >= 3)
                        out.push([Qt.point(base.px(sp.x), base.py(sp.y)), Qt.point(base.px(o.x), base.py(o.y))])
                }
            }
            return clipAll(out)
        }
        // how far the route misses a keyframe: a hairline from it to where the route is at its moment
        readonly property var missPaths: {
            var out = []
            for (var i = 0; i < rp.anchorList.length; ++i) {
                var a = rp.anchorList[i]
                if (a.miss >= 1 && !a.object) out.push([Qt.point(base.px(a.rx), base.py(a.ry)), Qt.point(base.px(a.x), base.py(a.y))])
            }
            return clipAll(out)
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
        function nearest(x, y) {
            var best = -1, bd = 1e18
            for (var i = 0; i < routePath.length; ++i) {
                var dx = routePath[i].x - x, dy = routePath[i].y - y, d = dx * dx + dy * dy
                if (d < bd) { bd = d; best = i }
            }
            return { i: best, d: Math.sqrt(bd) }
        }
        // what lies under the pointer, the most specific first; grab areas are larger than the marks
        function hit(x, y) {
            var i, best = null, bd = 13
            for (i = 0; i < rp.anchorList.length; ++i) {
                var a = rp.anchorList[i]
                if (a.object || a.hidden) continue
                var d = Math.hypot(base.px(a.x) - x, base.py(a.y) - y)
                if (d < bd) { bd = d; best = { what: "anchor", t: a.t, x: a.x, y: a.y } }
            }
            if (best) return best
            bd = 14
            for (i = 0; i < rp.objectList.length; ++i) {
                var o = rp.objectList[i]
                if (o.static) continue
                if (o.question) {   // a question: its parts and its "?" select it; nothing of it is dragged
                    var pts = o.parts.concat([{ x: o.x, y: o.y }])
                    for (var j = 0; j < pts.length; ++j)
                        if (Math.hypot(base.px(pts[j].x) - x, base.py(pts[j].y) - y) < 12) return { what: "question", t: o.id }
                    continue
                }
                var dd = Math.hypot(base.px(o.x) - x, base.py(o.y) - y)
                if (dd < bd) { bd = dd; best = { what: "object", t: o.id, x: o.x, y: o.y, kind: o.kind } }
            }
            if (best) return best
            for (i = 0; i < rp.issueList.length; ++i) {
                var s = rp.issueList[i]
                if (Math.hypot(base.px(s.x) + 12 - x, base.py(s.y) - 12 - y) < 10) return { what: "issue", i: i, t: s.t }
            }
            if (rp.pieces.length > 1) {
                for (i = 0; i < rp.pieces.length; ++i) {
                    var pc = rp.pieces[i], v = routePath[pc.i0]
                    if (v && rp.pieceShown(i) && Math.abs(v.x - 12 - x) <= 10 && Math.abs(v.y - 12 - y) <= 10) return { what: "piece", k: i }
                }
            }
            if (rp.youInView && Math.hypot(x - base.px(rp.youX), y - base.py(rp.youY)) <= 12) return { what: "you" }
            for (i = 0; i < rp.markList.length; ++i) {
                var m = rp.markList[i], mi = Math.min(Math.max(timeIndex(m.t), 0), routePath.length - 1)
                if (routePath[mi] && Math.hypot(routePath[mi].x - x, routePath[mi].y - 14 - y) < 10) return { what: "moment", t: m.t }
            }
            if (rp.timed) {
                var n = nearest(x, y)
                if (n.d <= 7) return { what: "line", t: rp.pb.path[n.i].t }
            }
            return { what: "" }
        }
        function timeIndex(t) {
            var p = rp.pb.path || [], lo = 0, hi = p.length - 1
            while (lo < hi) { var mid = (lo + hi + 1) >> 1; if (p[mid].t <= t) lo = mid; else hi = mid - 1 }
            return lo
        }
        // where each generator / gate label goes: right of its marker, else left, above or below - never over another
        // label or marker; a label with no free place is left out (least important first: not selected, not placed by
        // the player, visited once, later in the trial). Width estimated from the text (10 px bold).
        readonly property var labelSpots: {
            var out = {}, rects = [], objs = rp.objectList.filter(o => !o.question && !o.static)
            var i
            for (i = 0; i < objs.length; ++i) {
                var cx = Math.round(base.px(objs[i].x)), cy = Math.round(base.py(objs[i].y))
                rects.push({ x: cx - 8, y: cy - 8, w: 16, h: 16 })
            }
            function rank(o) {
                var picked = rp.selObject !== null && rp.selObject.id === o.id
                return (picked ? 0 : 1000) + (o.anchored ? 0 : 100) + (o.count > 1 ? 0 : 10) + (o.n || 0) * 0.01
            }
            var order = objs.slice().sort((a, b) => rank(a) - rank(b))
            for (i = 0; i < order.length; ++i) {
                var o = order[i]
                var picked = rp.selObject !== null && rp.selObject.id === o.id
                var txt = (o.n || "") + (o.count > 1 ? " · " + o.count + "×" : "") + (o.sure < 1 ? " ?" : "")
                var w = 8 + txt.length * 6.5, hh = 16, gapx = o.anchored || picked ? 15 : 11
                var ox = Math.round(base.px(o.x)), oy = Math.round(base.py(o.y))
                var tries = [[gapx, -9], [-gapx - w, -9], [-w / 2, -12 - hh], [-w / 2, 12]]
                var put = null
                for (var j = 0; j < tries.length && put === null; ++j) {
                    var r = { x: ox + tries[j][0], y: oy + tries[j][1], w: w, h: hh }, free = true
                    for (var k = 0; k < rects.length && free; ++k) {
                        var q = rects[k]
                        if (Math.abs(q.x - ox + 8) < 0.5 && Math.abs(q.y - oy + 8) < 0.5) continue  // its own marker
                        free = !(r.x < q.x + q.w && q.x < r.x + r.w && r.y < q.y + q.h && q.y < r.y + r.h)
                    }
                    if (free) put = r
                }
                if (put === null && picked) put = { x: ox + gapx, y: oy - 9, w: w, h: hh }
                if (put !== null) {
                    rects.push(put)
                    out[o.id] = { dx: Math.round(put.x - ox), dy: Math.round(put.y - oy) }
                }
            }
            return out
        }
        // where the objects were when the drag began: what the player aims at (the route bends around the dragged one,
        // so its neighbours may shift a little while it moves)
        property var frozenObjects: []
        function sameKindObjectAt(x, y, kind, notId) {
            for (var i = 0; i < frozenObjects.length; ++i) {
                var o = frozenObjects[i]
                if (o.kind === kind && o.id !== notId && !o.static && Math.hypot(base.px(o.x) - x, base.py(o.y) - y) < 16) return o
            }
            return null
        }

        MouseArea {
            id: mover
            objectName: "routeMover"
            anchors.fill: parent
            hoverEnabled: true
            acceptedButtons: Qt.LeftButton
            property real px0: 0
            property real py0: 0
            property real lx: 0
            property real ly: 0
            // 0 idle, 1 pending click, 2 panning, 3 scrubbing, 4 dragging a keyframe, 5 dragging an object, 6 moving the selection
            property int mode: 0
            property var grab: null
            property var join: null      // a same-kind object under a dragged one: dropping joins them
            property string over: ""
            cursorShape: mode >= 4 ? Qt.ClosedHandCursor : mode === 2 ? Qt.ClosedHandCursor
                       : over === "anchor" || over === "object" || over === "you" ? Qt.SizeAllCursor
                       : rp.asking ? Qt.CrossCursor
                       : over !== "" ? Qt.PointingHandCursor : base.userZoom > 1 ? Qt.OpenHandCursor : Qt.ArrowCursor
            function cancel() { rp.send("cancel"); mode = 0; join = null; ovl.ghost = [] }
            onPressed: (m) => {
                rp.forceActiveFocus()
                rp.touch()
                px0 = lx = m.x; py0 = ly = m.y
                grab = rp.asking ? { what: "" } : ovl.hit(m.x, m.y)
                join = null
                if (grab.what === "you") { mode = 3; return }
                if ((m.modifiers & Qt.ControlModifier) && rp.target !== "" && rp.editable) { mode = 6; return }
                mode = 1
            }
            onPositionChanged: (m) => {
                if (!pressed) {
                    var h = ovl.hit(m.x, m.y)
                    over = h.what
                    rp.hoverPiece = h.what === "piece" ? h.k : h.what === "line" ? rp.pieceIndexAt(h.t) : -1
                    return
                }
                var far = Math.hypot(m.x - px0, m.y - py0) > 4
                if (mode === 3) {
                    var n = ovl.nearest(m.x, m.y)
                    if (n.i >= 0) rp.seekRequested(rp.pb.path[n.i].t)
                    return
                }
                if (mode === 1 && far) {
                    if (grab.what === "anchor" && rp.editable) {
                        rp.sel = "anchor:" + grab.t
                        ovl.ghost = ovl.allPaths
                        rp.send("begin", { words: "move the keyframe at " + rp.fmt(grab.t) })
                        mode = 4
                    } else if (grab.what === "object" && rp.editable) {
                        rp.sel = "object:" + grab.t
                        ovl.ghost = ovl.allPaths
                        ovl.frozenObjects = rp.objectList
                        rp.send("begin", { words: "move " + (grab.kind === "exit_gate" ? "the exit gate" : "the generator") })
                        mode = 5
                    } else mode = 2
                }
                var dxm = (m.x - px0) / base.s, dym = (m.y - py0) / base.sy
                if (mode === 4)
                    rp.sendLater("move_anchor", { t: grab.t, x: grab.x + dxm, y: grab.y + dym, rel: "gesture",
                                                  snap: rp.snapOn && !(m.modifiers & Qt.AltModifier), snapM: 10 / base.s })
                else if (mode === 5) {
                    join = grab.kind === "generator" || grab.kind === "exit_gate" ? ovl.sameKindObjectAt(m.x, m.y, grab.kind, grab.t) : null
                    rp.sendLater("object_move", { t: grab.t, x: grab.x + dxm, y: grab.y + dym, rel: "gesture",
                                                  snap: rp.snapOn && !(m.modifiers & Qt.AltModifier), snapM: 10 / base.s })
                } else if (mode === 6 && far) {
                    if (ovl.ghost.length === 0) { ovl.ghost = ovl.allPaths; rp.send("begin", { words: "" }) }
                    rp.sendLater("transform", { target: rp.target, dx: dxm, dy: dym, px: rp.pivot.x, py: rp.pivot.y, rel: "gesture" })
                } else if (mode === 2) {
                    rp.panBy(m.x - lx, m.y - ly)
                }
                lx = m.x; ly = m.y
            }
            onReleased: (m) => {
                if (mode === 1 && rp.asking) {   // the answer to "where were you here?"
                    rp.guidePick = { x: (m.x - base.ox) / base.s, y: (m.y - base.oy) / base.sy }
                } else if (mode === 1) {   // a click: select and watch from that moment
                    if (grab.what === "anchor") { rp.sel = "anchor:" + grab.t; rp.seekRequested(grab.t) }
                    else if (grab.what === "object") { rp.sel = "object:" + grab.t; rp.seekRequested(grab.t) }
                    else if (grab.what === "issue") { rp.sel = "issue:" + grab.i; rp.seekRequested(grab.t) }
                    else if (grab.what === "piece") rp.sel = "piece:" + grab.k
                    else if (grab.what === "question") rp.sel = "object:" + grab.t
                    else if (grab.what === "line") {
                        var sk = rp.stretchAt(ovl.nearest(m.x, m.y).i)
                        if (sk >= 0) rp.sel = "stretch:" + sk
                        rp.seekRequested(grab.t)
                    }
                    else if (grab.what === "moment") rp.seekRequested(grab.t)
                    else rp.sel = ""
                } else if (mode === 5 && join !== null) {
                    rp.send("cancel")   // the drag is undone and the drop is ONE step: "join generator 2 and 5"
                    rp.send("merge", { a: grab.t, b: join.id })
                    rp.sel = "object:" + join.id
                } else if (mode >= 4) {
                    rp.send("end")
                }
                mode = 0; join = null; ovl.ghost = []
            }
            onCanceled: if (mode >= 4) cancel(); else mode = 0
            onExited: { over = ""; rp.hoverPiece = -1 }
            onWheel: (w) => rp.zoomAt(w.angleDelta.y > 0 ? 1.25 : 0.8, w.x, w.y)
        }

        // the map's own candidate spots (hollow, faint)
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

        // the line before the change (while dragging): a dim dashed ghost
        Shape {
            anchors.fill: parent
            visible: ovl.ghost.length > 0
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.textMute
                strokeWidth: 1
                fillColor: "transparent"
                strokeStyle: ShapePath.DashLine
                dashPattern: [3, 3]
                PathMultiline { paths: ovl.ghost }
            }
        }
        // strain bands (under the line): 6 px = bent to fit, 10 px = cannot be right
        Shape {
            objectName: "strainBands"
            anchors.fill: parent
            visible: ovl.bentPaths.length + ovl.wrongPaths.length > 0
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.warnEdge
                strokeWidth: 6
                fillColor: "transparent"
                capStyle: ShapePath.FlatCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.bentPaths }
            }
            ShapePath {
                strokeColor: theme.downEdge
                strokeWidth: 10
                fillColor: "transparent"
                capStyle: ShapePath.FlatCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.wrongPaths }
            }
        }
        // the route: a dark keyline under all of it, the rest dim, the walked part in full ink, the selected piece bold
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.onLight
                strokeWidth: 4
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.allPaths }
            }
            ShapePath {
                strokeColor: theme.trail
                strokeWidth: 1.5
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.restPaths }
            }
            ShapePath {
                strokeColor: rp.hasCursor ? theme.player : theme.route
                strokeWidth: 2
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.walkedPaths }
            }
            ShapePath {
                strokeColor: theme.selection
                strokeWidth: 3
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathMultiline { paths: ovl.selPath }
            }
        }
        // where the line leaves the outline: dashed amber over it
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
        // spokes and misses: hairlines (a visit's place -> its object; a keyframe -> the route at its moment)
        Shape {
            anchors.fill: parent
            visible: ovl.spokePaths.length + ovl.missPaths.length > 0
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.gen
                strokeWidth: 1
                fillColor: "transparent"
                strokeStyle: ShapePath.DashLine
                dashPattern: [1, 2]
                PathMultiline { paths: ovl.spokePaths }
            }
            ShapePath {
                strokeColor: theme.player
                strokeWidth: 1
                fillColor: "transparent"
                strokeStyle: ShapePath.DashLine
                dashPattern: [2, 2]
                PathMultiline { paths: ovl.missPaths }
            }
        }

        // carries / hooks: a dashed straight link, never walked path, a small neutral mark at its middle; the words
        // ("Carried 23 s", metres only between two pieces the player placed) only for the selected / hovered piece;
        // amber + a word when the killer cannot have walked that far
        Repeater {
            objectName: "routeLinks"
            model: rp.linkList
            Item {
                id: lki
                anchors.fill: parent
                readonly property bool said: rp.pieceShown(modelData.pieceA) || rp.pieceShown(modelData.pieceB)
                readonly property real mx: (base.px(modelData.ax) + base.px(modelData.bx)) / 2
                readonly property real my: (base.py(modelData.ay) + base.py(modelData.by)) / 2
                Rectangle {
                    visible: !lki.said && ovl.inView(lki.mx, lki.my, -4)
                    x: Math.round(lki.mx) - 3; y: Math.round(lki.my) - 3; width: 6; height: 6
                    rotation: 45
                    antialiasing: true
                    color: theme.mapLabelBack
                    border.color: modelData.ok ? theme.textDim : theme.warn
                    border.width: 1
                }
                readonly property var seg: ovl.cut(base.px(modelData.ax), base.py(modelData.ay), base.px(modelData.bx), base.py(modelData.by))
                Shape {
                    anchors.fill: parent
                    visible: parent.seg !== null
                    ShapePath {
                        strokeColor: modelData.ok ? theme.textDim : theme.warn
                        strokeWidth: modelData.ok ? 1.5 : 2
                        fillColor: "transparent"
                        strokeStyle: ShapePath.DashLine
                        dashPattern: [4, 3]
                        startX: parent.parent.seg ? parent.parent.seg.x1 : 0; startY: parent.parent.seg ? parent.parent.seg.y1 : 0
                        PathLine { x: parent.parent.seg ? parent.parent.seg.x2 : 0; y: parent.parent.seg ? parent.parent.seg.y2 : 0 }
                    }
                }
                MapLabel {
                    objectName: "linkLabel"
                    readonly property real mx: lki.mx
                    readonly property real my: lki.my
                    visible: lki.said && ovl.inView(mx, my, -20)
                    x: Math.round(Math.min(Math.max(mx - width / 2, 2), ovl.width - width - 2)); y: Math.round(my - height - 3)
                    text: (modelData.ok ? "" : "! ") + modelData.label
                    px: 10
                    ink: modelData.ok ? theme.textDim : theme.warn
                }
            }
        }

        // what the player did at places (under everything that can be dragged)
        Repeater {
            objectName: "routePlaces"
            model: rp.placeList
            DiscoveredMarker {
                readonly property int vi: Math.min(Math.max(ovl.timeIndex(modelData.t), 0), ovl.routePath.length - 1)
                readonly property real rpx: modelData.kind === "basement"
                                            ? Math.max(10, Math.min(15 * rp.size * base.s, 0.35 * Math.min(ovl.width, ovl.height),
                                                                    x, y, ovl.width - x, ovl.height - y)) : 0
                visible: ovl.routePath.length > 0 && ovl.inView(x, y, -6)
                x: ovl.routePath.length ? Math.round(ovl.routePath[vi].x) : 0
                y: ovl.routePath.length ? Math.round(ovl.routePath[vi].y) : 0
                kind: modelData.kind
                discState: modelData.kind === "pallet" ? "dropped" : "seen"
                approx: modelData.kind === "basement"
                areaPx: rpx
                hair: base.hair
                calm: true
                opacity: rp.hasCursor && modelData.t > rp.cursor.t + 0.05 ? 0.35 : 1.0
            }
        }
        // the player's hotkey marks: a pin standing on the route at its moment
        Repeater {
            model: rp.markList
            Item {
                readonly property int vi: Math.min(Math.max(ovl.timeIndex(modelData.t), 0), ovl.routePath.length - 1)
                visible: ovl.routePath.length > 0 && ovl.inView(x, y - 22, 0) && ovl.inView(x, y, 0)
                x: ovl.routePath.length ? Math.round(ovl.routePath[vi].x) : 0
                y: ovl.routePath.length ? Math.round(ovl.routePath[vi].y) : 0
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

        // piece numbers (only with more than one piece): a square tab at each piece's start - click selects the piece
        Repeater {
            objectName: "pieceTabs"
            model: rp.pieces.length > 1 ? rp.pieces : []
            Rectangle {
                readonly property var v: ovl.routePath[modelData.i0]
                // piece numbers belong to the piece selector: on the map only for the selected / hovered piece
                visible: !!v && rp.pieceShown(index) && ovl.inView(v.x - 12, v.y - 12, -10)
                x: v ? Math.round(v.x - 22) : 0; y: v ? Math.round(v.y - 22) : 0
                width: 20; height: 20; radius: 3
                color: rp.selPiece === index ? theme.selection : theme.mapLabelBack
                border.color: rp.selPiece === index ? theme.onLight : theme.hairlineStrong
                border.width: 1
                Text {
                    anchors.centerIn: parent
                    text: index + 1
                    color: rp.selPiece === index ? theme.onLight : theme.text
                    font.family: theme.font
                    font.pixelSize: 11
                    font.weight: Font.DemiBold
                }
            }
        }

        // generators and gates: ONE marker per object, its visits on its label; "yours" keyline when the player put it;
        // a dashed ring and "?" when the grouping is a guess
        Repeater {
            objectName: "routeObjects"
            model: rp.objectList
            Item {
                id: om
                visible: !modelData.question && ovl.inView(x, y, 0)
                x: Math.round(base.px(modelData.x)); y: Math.round(base.py(modelData.y))
                readonly property bool picked: rp.selObject !== null && rp.selObject.id === modelData.id
                readonly property bool joinTarget: false
                Rectangle {
                    visible: om.picked || om.joinTarget
                    x: -15; y: -15; width: 30; height: 30; radius: 15
                    color: "transparent"
                    border.color: om.joinTarget ? theme.ok : theme.focusRing
                    border.width: om.joinTarget ? 2.5 : 1.5
                }
                Rectangle {
                    objectName: "pinnedStop"
                    visible: modelData.anchored
                    x: -8; y: -8; width: 16; height: 16
                    rotation: modelData.kind === "generator" ? 45 : 0
                    color: theme.onLight
                    border.color: theme.player
                    border.width: 1.5
                    antialiasing: true
                }
                Rectangle {   // the grouping is a guess: a dashed-looking ring of four arcs is too busy; a hollow ring
                    visible: modelData.sure < 1
                    x: -11; y: -11; width: 22; height: 22; radius: 11
                    color: "transparent"
                    border.color: theme.warn
                    border.width: 1
                }
                GenMarker { visible: modelData.kind === "generator"; size: 12; x: -6; y: -6; genState: "spawned" }
                GateMarker { visible: modelData.kind === "exit_gate"; gateState: "found"; calm: true }
                Rectangle {
                    visible: modelData.kind !== "generator" && modelData.kind !== "exit_gate"
                    x: -3; y: -3; width: 6; height: 6; radius: 3
                    color: theme.minor
                    border.color: theme.onLight
                    border.width: 1
                }
                MapLabel {
                    objectName: "objectLabel"
                    readonly property var spot: ovl.labelSpots[modelData.id] || null
                    visible: ((modelData.n || 0) > 0 || modelData.count > 1) && spot !== null
                    x: spot ? spot.dx : 11; y: spot ? spot.dy : -9
                    text: (modelData.n || "") + (modelData.count > 1 ? " · " + modelData.count + "×" : "") + (modelData.sure < 1 ? " ?" : "")
                    px: 10
                    bold: true
                    badge: true
                    ink: modelData.sure < 1 ? theme.warn : theme.text
                }
                // an exit gate off the wall: a dashed line to the nearest wall
                Shape {
                    visible: modelData.atWall === false
                    ShapePath {
                        strokeColor: theme.warn
                        strokeWidth: 1
                        strokeStyle: ShapePath.DashLine
                        dashPattern: [3, 3]
                        fillColor: "transparent"
                        startX: 0; startY: 0
                        PathLine { x: base.px(modelData.wx || 0) - om.x; y: base.py(modelData.wy || 0) - om.y }
                    }
                }
            }
        }

        // a grouping the evidence does not decide: its visits apart, joined by a dashed line, and the question at the
        // middle ("Same generator?  Yes / No" when it is selected; Yes joins, No keeps them apart - both undo)
        Repeater {
            objectName: "routeQuestions"
            model: rp.objectList.filter(o => o.question)
            Item {
                id: qo
                anchors.fill: parent
                readonly property var obj: modelData
                readonly property bool picked: rp.selObject !== null && rp.selObject.id === modelData.id
                readonly property var seg: modelData.parts.length > 1
                    ? ovl.clip(modelData.parts.map(p => Qt.point(base.px(p.x), base.py(p.y)))) : []
                Shape {
                    anchors.fill: parent
                    ShapePath {
                        strokeColor: theme.warn
                        strokeWidth: qo.picked ? 2 : 1
                        fillColor: "transparent"
                        strokeStyle: ShapePath.DashLine
                        dashPattern: [3, 3]
                        PathMultiline { paths: qo.seg }
                    }
                }
                Repeater {
                    model: modelData.parts
                    Item {
                        visible: ovl.inView(x, y, 0)
                        x: Math.round(base.px(modelData.x)); y: Math.round(base.py(modelData.y))
                        GenMarker { visible: qo.obj.kind === "generator"; size: 12; x: -6; y: -6; genState: "spawned" }
                        GateMarker { visible: qo.obj.kind === "exit_gate"; gateState: "found"; calm: true }
                        Rectangle {
                            visible: qo.picked
                            x: -12; y: -12; width: 24; height: 24; radius: 12
                            color: "transparent"; border.color: theme.focusRing; border.width: 1.5
                        }
                    }
                }
                // the "?" at the middle; selected, the question with its two answers
                Rectangle {
                    visible: !qo.picked && ovl.inView(x + 9, y + 9, 0)
                    x: Math.round(base.px(modelData.x) - 9); y: Math.round(base.py(modelData.y) - 9)
                    width: 18; height: 18; radius: 9
                    color: theme.mapLabelBack
                    border.color: theme.warn
                    border.width: 1.5
                    Text { anchors.centerIn: parent; text: "?"; color: theme.warn; font.family: theme.font; font.pixelSize: 12; font.weight: Font.Bold }
                }
                Rectangle {
                    objectName: "sameQuestion"
                    visible: qo.picked && mover.mode < 4 && ovl.width >= 200
                    readonly property real ax: base.px(modelData.x)
                    readonly property real ay: base.py(modelData.y)
                    width: askRow.width + 16
                    height: askRow.height + 12
                    radius: theme.radiusSmall
                    x: Math.round(Math.min(Math.max(ax - width / 2, 4), ovl.width - width - 4))
                    y: Math.round(ay + 16 + height < ovl.height - 4 ? ay + 16 : Math.max(ay - 16 - height, 4))
                    color: theme.surface2
                    border.color: theme.hairlineStrong
                    border.width: 1
                    Row {
                        id: askRow
                        x: 8; y: 6
                        spacing: 6
                        Text { height: 24; verticalAlignment: Text.AlignVCenter; text: modelData.ask; color: theme.text; font.family: theme.font; font.pixelSize: 12; font.weight: Font.DemiBold }
                        ActionButton { objectName: "sameYes"; text: "Yes"; pad: 16; height: 24; onClicked: rp.send("join", { t: modelData.id }) }
                        ActionButton { objectName: "sameNo"; text: "No"; pad: 16; height: 24; onClicked: rp.send("keep_apart", { t: modelData.id }) }
                    }
                }
            }
        }

        // dropping here joins the dragged generator / gate with this one: a bold ring where it was when the drag began
        Item {
            objectName: "joinRing"
            visible: mover.join !== null
            x: mover.join !== null ? Math.round(base.px(mover.join.x)) : 0
            y: mover.join !== null ? Math.round(base.py(mover.join.y)) : 0
            Rectangle { x: -16; y: -16; width: 32; height: 32; radius: 16; color: "transparent"; border.color: theme.onLight; border.width: 5 }
            Rectangle { x: -16; y: -16; width: 32; height: 32; radius: 16; color: "transparent"; border.color: theme.ok; border.width: 2.5 }
            MapLabel { x: 18; y: -9; text: "Join"; px: 10; bold: true; badge: true; ink: theme.ok }
        }

        // keyframes: a target ring (any moment) or an L bracket (a corner); exact = solid, "about here" = a dashed
        // circle of its size in metres; locked = a bar under it; the player's colour, a guess's points dashed and dim
        Repeater {
            objectName: "routeKeyframes"
            model: rp.anchorList
            Item {
                id: kf
                visible: !modelData.object && !modelData.hidden && ovl.inView(x, y, 0)
                x: Math.round(base.px(modelData.x)); y: Math.round(base.py(modelData.y))
                readonly property bool picked: rp.selAnchor !== null && rp.selAnchor.t === modelData.t
                readonly property real rad: Math.min(Math.max(modelData.sigma * base.s, 8), 60)
                opacity: modelData.source === "auto" ? 0.6 : 1
                Rectangle {
                    visible: !modelData.exact
                    x: -kf.rad; y: -kf.rad; width: 2 * kf.rad; height: 2 * kf.rad; radius: kf.rad
                    color: "transparent"
                    border.color: theme.player
                    border.width: 1
                    opacity: 0.6
                }
                Rectangle {
                    visible: kf.picked
                    x: -14; y: -14; width: 28; height: 28; radius: 14
                    color: "transparent"
                    border.color: theme.focusRing
                    border.width: 1.5
                }
                Rectangle {   // target ring; a DRAFT (put where the program draws the route) is hollow, without its dot
                    visible: modelData.kind !== "corner"
                    x: -6; y: -6; width: 12; height: 12; radius: 6
                    color: modelData.draft === true ? "transparent" : theme.onLight
                    border.color: modelData.handle ? theme.textDim : theme.player
                    border.width: 2
                    Rectangle {
                        visible: modelData.draft !== true
                        anchors.centerIn: parent; width: 2; height: 2; color: modelData.handle ? theme.textDim : theme.player
                    }
                }
                Shape {   // corner bracket: the corner sits at its inside point (0, 0)
                    visible: modelData.kind === "corner"
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: theme.onLight
                        strokeWidth: 5
                        fillColor: "transparent"
                        capStyle: ShapePath.SquareCap
                        startX: -9; startY: 0
                        PathLine { x: 0; y: 0 }
                        PathLine { x: 0; y: -9 }
                    }
                    ShapePath {
                        strokeColor: theme.player
                        strokeWidth: 2
                        fillColor: "transparent"
                        capStyle: ShapePath.SquareCap
                        startX: -9; startY: 0
                        PathLine { x: 0; y: 0 }
                        PathLine { x: 0; y: -9 }
                    }
                }
                Rectangle {   // locked: a solid bar under the mark (shape, not colour)
                    visible: modelData.locked
                    x: -6; y: 9; width: 12; height: 3
                    color: theme.text
                    border.color: theme.onLight
                    border.width: 1
                }
                MapLabel {
                    visible: kf.picked || modelData.miss >= 3
                    x: 10; y: -20
                    text: rp.fmt(modelData.t) + (modelData.miss >= 1 ? " · " + modelData.missWord : "")
                    px: 10
                    ink: modelData.miss >= 3 ? theme.warn : theme.textDim
                }
            }
        }

        // issues at their place: a warning triangle beside the spot (shape + colour), click = read it
        Repeater {
            objectName: "routeIssues"
            model: rp.issueList
            Item {
                visible: ovl.inView(x + 12, y - 12, 0)
                x: Math.round(base.px(modelData.x)); y: Math.round(base.py(modelData.y))
                Shape {
                    x: 4; y: -21
                    width: 16; height: 15
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: theme.onLight
                        strokeWidth: 1.5
                        fillColor: rp.selIssue === modelData ? theme.white : theme.warn
                        joinStyle: ShapePath.RoundJoin
                        startX: 8; startY: 0.5
                        PathLine { x: 15.5; y: 14.5 }
                        PathLine { x: 0.5; y: 14.5 }
                        PathLine { x: 8; y: 0.5 }
                    }
                }
                Rectangle { x: 11; y: -16; width: 2; height: 5; color: theme.onLight }
                Rectangle { x: 11; y: -10; width: 2; height: 2; color: theme.onLight }
            }
        }

        // the answer being given: a target the player can click again to move
        Item {
            objectName: "guidePick"
            visible: rp.asking && rp.guidePick !== null
            x: rp.guidePick ? Math.round(base.px(rp.guidePick.x)) : 0
            y: rp.guidePick ? Math.round(base.py(rp.guidePick.y)) : 0
            Rectangle { x: -11; y: -11; width: 22; height: 22; radius: 11; color: "transparent"; border.color: theme.onLight; border.width: 4 }
            Rectangle { x: -11; y: -11; width: 22; height: 22; radius: 11; color: "transparent"; border.color: theme.player; border.width: 2 }
            Rectangle { x: -16; y: 0; width: 9; height: 1; color: theme.player }
            Rectangle { x: 8; y: 0; width: 9; height: 1; color: theme.player }
            Rectangle { x: 0; y: -16; width: 1; height: 9; color: theme.player }
            Rectangle { x: 0; y: 8; width: 1; height: 9; color: theme.player }
        }

        // a snap: a ring on the corner / a tick on the wall where the point landed (while it holds)
        Rectangle {
            objectName: "snapMark"
            readonly property var sn: rp.ready ? (rp.ev.snap || ({})) : ({})
            visible: mover.mode >= 4 && sn.what !== undefined && sn.what !== ""
            x: Math.round(base.px(sn.x || 0) - 9); y: Math.round(base.py(sn.y || 0) - 9)
            width: 18; height: 18
            radius: sn.what === "corner" ? 2 : 9
            color: "transparent"
            border.color: theme.ok
            border.width: 2
        }

        // "you" at the playhead, with the camera's heading turned by its piece's turn
        PlayerMarker {
            id: you
            objectName: "playbackYou"
            visible: rp.youInView
            x: base.px(rp.youX); y: base.py(rp.youY)
            readonly property var pc: rp.hasCursor ? rp.pieceAt(rp.cursor.t) : null
            heading: rp.hasCursor && rp.cursor.heading >= 0 ? (rp.cursor.heading + (pc ? pc.turn : rp.psi) + 720) % 360 : -1
            sigmaPx: 0
            poseStatus: "locked"
        }
        MapLabel {
            visible: rp.youInView && (rp.cursor.note || "") !== "" && ovl.inView(x, y, 0)
            x: Math.round(you.x); y: Math.round(you.y - 20)
            text: (rp.cursor.note || "") + " — heading unknown"
            px: 10
            ink: theme.text
        }

        // ---- the selection's grips: pivot (crosshair, draggable), move (four arrows), turn (round grip on an arm)
        readonly property real pivX: base.px(rp.pivot.x)
        readonly property real pivY: base.py(rp.pivot.y)
        readonly property real rad: rp.targetTurn * Math.PI / 180
        readonly property real armPx: {
            var want = 70, dx = Math.sin(rad), dy = -Math.cos(rad), m = 16, t = want
            if (dx > 1e-6) t = Math.min(t, (width - m - pivX) / dx)
            else if (dx < -1e-6) t = Math.min(t, (m - pivX) / dx)
            if (dy > 1e-6) t = Math.min(t, (height - m - pivY) / dy)
            else if (dy < -1e-6) t = Math.min(t, (m - pivY) / dy)
            return Math.max(30, t)
        }
        readonly property real hx: pivX + Math.sin(rad) * armPx
        readonly property real hy: pivY - Math.cos(rad) * armPx
        readonly property var armSeg: rp.hasGrips && width > 0 ? cut(pivX, pivY, hx, hy) : null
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
        Item {
            id: pivotMark
            objectName: "routePivot"
            visible: rp.hasGrips && ovl.inView(ovl.pivX, ovl.pivY, 0)
            x: Math.round(ovl.pivX); y: Math.round(ovl.pivY)
            Rectangle { x: -7; y: 0; width: 15; height: 1; color: theme.text }
            Rectangle { x: 0; y: -7; width: 1; height: 15; color: theme.text }
            Rectangle { x: -4; y: -4; width: 9; height: 9; radius: 4.5; color: "transparent"; border.color: theme.text; border.width: 1 }
            MouseArea {
                x: -10; y: -10; width: 21; height: 21
                cursorShape: Qt.CrossCursor
                preventStealing: true
                onPositionChanged: (m) => {
                    if (!pressed) return
                    var p = mapToItem(ovl, m.x, m.y)
                    rp.customPivot = { x: (p.x - base.ox) / base.s, y: (p.y - base.oy) / base.sy, target: rp.target }
                }
            }
        }
        // move grip: below the pivot
        Rectangle {
            id: moveGrip
            objectName: "routeMoveHandle"
            visible: rp.hasGrips && ovl.inView(ovl.pivX, ovl.pivY + 30, 0)
            width: 22; height: 22; radius: 4
            x: Math.round(ovl.pivX - 11); y: Math.round(ovl.pivY + 19)
            color: moverGrip.pressed ? theme.pressed : moverGrip.containsMouse ? theme.white : theme.player
            border.color: theme.onLight
            border.width: 2
            Rectangle { anchors.centerIn: parent; width: 12; height: 2; color: theme.onLight }
            Rectangle { anchors.centerIn: parent; width: 2; height: 12; color: theme.onLight }
            MouseArea {
                id: moverGrip
                anchors.fill: parent
                anchors.margins: -6
                hoverEnabled: true
                cursorShape: Qt.SizeAllCursor
                preventStealing: true
                property real px0: 0
                property real py0: 0
                onPressed: (m) => {
                    rp.forceActiveFocus()
                    rp.touch()
                    var p = mapToItem(ovl, m.x, m.y)
                    px0 = p.x; py0 = p.y
                    ovl.ghost = ovl.allPaths
                    rp.send("begin", { words: "move " + (rp.target === "route" ? "the whole route" : "piece " + (rp.selPiece + 1)) })
                }
                onPositionChanged: (m) => {
                    if (!pressed) return
                    var p = mapToItem(ovl, m.x, m.y)
                    rp.sendLater("transform", { target: rp.target, dx: (p.x - px0) / base.s, dy: (p.y - py0) / base.sy,
                                                px: rp.pivot.x, py: rp.pivot.y, rel: "gesture" })
                }
                onReleased: { rp.send("end"); ovl.ghost = [] }
                onCanceled: { rp.send("cancel"); ovl.ghost = [] }
            }
        }
        Rectangle {
            id: grip
            objectName: "routeTurnHandle"
            visible: rp.hasGrips && ovl.inView(ovl.hx, ovl.hy, 0)
            width: 22; height: 22; radius: 11
            x: Math.round(ovl.hx - 11); y: Math.round(ovl.hy - 11)
            color: turner.pressed ? theme.pressed : turner.containsMouse ? theme.white : theme.player
            border.color: theme.onLight
            border.width: 2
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
                property real a0: 0
                property real pvx: 0
                property real pvy: 0
                onPressed: (m) => {
                    rp.forceActiveFocus()
                    rp.touch()
                    var p = mapToItem(ovl, m.x, m.y)
                    pvx = ovl.pivX; pvy = ovl.pivY
                    a0 = Math.atan2(p.x - pvx, -(p.y - pvy)) * 180 / Math.PI
                    ovl.ghost = ovl.allPaths
                    rp.send("begin", { words: "turn " + (rp.target === "route" ? "the whole route" : "piece " + (rp.selPiece + 1)) })
                }
                onPositionChanged: (m) => {
                    if (!pressed) return
                    var p = mapToItem(ovl, m.x, m.y)
                    if (Math.hypot(p.x - pvx, p.y - pvy) < 8) return
                    var a = Math.atan2(p.x - pvx, -(p.y - pvy)) * 180 / Math.PI
                    var d = ((a - a0) % 360 + 540) % 360 - 180
                    if (m.modifiers & Qt.ShiftModifier) d = Math.round(d)
                    rp.sendLater("transform", { target: rp.target, dpsi: d, px: rp.pivot.x, py: rp.pivot.y, rel: "gesture" })
                }
                onReleased: { rp.send("end"); ovl.ghost = [] }
                onCanceled: { rp.send("cancel"); ovl.ghost = [] }
            }
        }

        // ---- the loupe: while a point is dragged, the map around it 4x larger (vector, re-laid out - never a bitmap zoom)
        Rectangle {
            id: loupe
            objectName: "routeLoupe"
            readonly property bool on: (mover.mode === 4 || mover.mode === 5) && ovl.width >= 240
            readonly property var at: {
                if (!on) return null
                if (mover.mode === 4 && rp.selAnchor !== null) return { x: rp.selAnchor.x, y: rp.selAnchor.y }
                if (mover.mode === 5 && rp.selObject !== null) return { x: rp.selObject.x, y: rp.selObject.y }
                return null
            }
            visible: at !== null
            width: 128; height: 128
            radius: theme.radiusSmall
            // in the corner away from the dragged point
            x: at !== null && base.px(at.x) < ovl.width / 2 ? ovl.width - width - 8 : 8
            y: 8
            color: theme.bg
            border.color: theme.hairlineStrong
            border.width: 1
            clip: true
            MapCanvas {
                id: lens
                anchors.fill: parent
                anchors.margins: 1
                live: false
                glass: 1.0
                visible: loupe.visible
                mapData: base.mapData
                under: ({})
                callouts: "off"
                tiles: false
                userZoom: loupe.at !== null ? Math.min(base.userZoom * 4, 32) : 1
                userCX: loupe.at !== null ? loupe.at.x : base.mapW / 2
                userCY: loupe.at !== null ? loupe.at.y : base.mapH / 2
            }
            Shape {
                anchors.fill: lens
                visible: loupe.visible
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: theme.route
                    strokeWidth: 2
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    joinStyle: ShapePath.RoundJoin
                    PathMultiline {
                        paths: {
                            if (loupe.at === null) return []
                            var out = [], cur = [], r = 64 / lens.s + 2
                            for (var i = 0; i < rp.xs.length; ++i) {
                                if (Math.abs(rp.xs[i] - loupe.at.x) < r && Math.abs(rp.ys[i] - loupe.at.y) < r)
                                    cur.push(Qt.point(lens.px(rp.xs[i]), lens.py(rp.ys[i])))
                                else if (cur.length) { if (cur.length > 1) out.push(cur); cur = [] }
                            }
                            if (cur.length > 1) out.push(cur)
                            return out
                        }
                    }
                }
            }
            Rectangle { x: 63; y: 52; width: 1; height: 24; color: theme.focusRing }
            Rectangle { x: 52; y: 63; width: 24; height: 1; color: theme.focusRing }
        }

        // the wall question after a snap: at the point, one click answers, never blocking, never answered by default
        Rectangle {
            id: wallAsk
            objectName: "wallQuestion"
            readonly property var a: rp.selAnchor !== null && rp.selAnchor.askWall === true && mover.mode < 4 ? rp.selAnchor : null
            // the keyframe asked about, kept when ``a`` turns null between the press and the click (the press can change the
            // selection or the mover's mode): "wallAsk.a.t" then raised "TypeError: Value is null" (owner's log, 2026-12-16)
            property real askedT: -1
            onAChanged: if (a !== null) askedT = a.t
            visible: a !== null && ovl.width >= 200
            readonly property real ax: a !== null ? base.px(a.x) : 0
            readonly property real ay: a !== null ? base.py(a.y) : 0
            width: wallRow.width + 16
            height: 34 + wallQ.height
            radius: theme.radiusSmall
            x: Math.round(Math.min(Math.max(ax - width / 2, 4), ovl.width - width - 4))
            y: Math.round(ay + 18 + height < ovl.height - 4 ? ay + 18 : Math.max(ay - 18 - height, 4))
            color: theme.surface2
            border.color: theme.hairlineStrong
            border.width: 1
            Text {
                id: wallQ
                x: 8; y: 6
                text: "Is this the outer wall?"
                color: theme.text
                font.family: theme.font
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }
            Row {
                id: wallRow
                x: 8; y: wallQ.y + wallQ.height + 4
                spacing: 4
                ActionButton { objectName: "wallOuter"; text: "Outer wall"; pad: 14; height: 24; onClicked: if (wallAsk.askedT >= 0) rp.send("set_anchor", { t: wallAsk.askedT, wall: "outer" }) }
                ActionButton { objectName: "wallInner"; text: "Inside the level"; pad: 14; height: 24; onClicked: if (wallAsk.askedT >= 0) rp.send("set_anchor", { t: wallAsk.askedT, wall: "inner" }) }
                ActionButton { text: "Not now"; pad: 12; height: 24; onClicked: if (wallAsk.askedT >= 0) rp.send("wall_later", { t: wallAsk.askedT }) }
            }
        }

        // zoom buttons (top right) and the snap switch
        Column {
            objectName: "zoomButtons"
            x: ovl.width - width - 6; y: 6
            spacing: 4
            visible: ovl.width >= 160
            IconButton { objectName: "zoomIn"; glyph: "plus"; label: "Zoom in"; width: 28; height: 28; onClicked: rp.zoomAt(1.5, ovl.width / 2, ovl.height / 2) }
            IconButton { objectName: "zoomOut"; glyph: "minus"; label: "Zoom out"; width: 28; height: 28; enabledLook: base.userZoom > 1; onClicked: rp.zoomAt(1 / 1.5, ovl.width / 2, ovl.height / 2) }
            IconButton { objectName: "zoomFit"; glyph: "fit"; label: "Show the whole map (F)"; width: 28; height: 28; enabledLook: base.userZoom > 1; onClicked: rp.fit() }
        }

        // compare: what is shown is the SAVED route
        Rectangle {
            visible: rp.ev.compare === true
            x: 8; y: ovl.height - height - 8
            height: 22
            width: cmpTxt.implicitWidth + 16
            radius: theme.radiusTiny
            color: theme.mapLabelBack
            Text {
                id: cmpTxt
                anchors.centerIn: parent
                text: "The saved route — let go to see your changes"
                color: theme.warn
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
