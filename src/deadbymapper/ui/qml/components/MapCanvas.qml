import QtQuick
import QtQuick.Shapes
import QtQuick.Window

// North-up map view in METRES. Layer order (bottom -> top):
//   tap area, map fill, reference underlay (optional), 8 m grid / 16 m tile lattice, zone dividers,
//   reference squares, structures, detail labels (letters, words, zone and clock numbers), scale bar,
//   exit gates, generators, things you found (bridge.discovered), trail / route, terror ring,
//   alternative hypotheses, a fading copy of the previous placement (cross-fade), player / regions.
// The player is ALWAYS last (never occluded). Fills are translucent (the pane is see-through);
// markers are opaque with dark outlines so they read over bright game scenes.
// `live: false` draws only the map (outline, underlay, grid, structures, detail, scale bar): the Routes
// page puts its own route on top. `k`: window-mode marker scale. `glass`: the pane's opacity (underlay).
// Map detail (docs/UI_DESIGN.md "Map detail"): `callouts` clock | zones | off and `tiles` (lattice,
// reference squares, letters) follow the player's settings; everything is drawn from numbers.
// Position display (PoseEstimate.display via bridge.player.display): "" = not governed (the status
// decides, as before), "none" = nothing, "area" = soft regions (bridge.regions), "dot" = the dot. A new
// player.switchSeq cross-fades (400 ms) instead of sliding the dot across the map.
Item {
    id: cv
    clip: true
    // zoomed, shapes reach past the canvas: the software scene graph (offscreen QA) does not clip Shapes - one
    // layer at 1:1 does (as the inset and PageScroll); the hardware backends clip by themselves
    // (and as the pane's inset: its soft area reaches past the small box). A software layer has no alpha: the inset gets
    // an opaque backing in the inset frame's colour there (offscreen QA only)
    readonly property bool softLayer: GraphicsInfo.api === GraphicsInfo.Software && (inset || zt > 0 || userZoom > 1) && Screen.devicePixelRatio === 1
    layer.enabled: softLayer

    property bool live: true
    // the pane's small corner map while "around you" is shown (MinimapWindow): the map, the soft area and the
    // finds pinned on it only - no grid, labels, scale bar, edge tab, ghost rings, taps or breadcrumb
    property bool inset: false
    property real k: 1
    property bool small: false  // the smallest pane: no map text but the scale bar (tile letters, structure labels)
    property real glass: bridge.paneOpacity
    property var mapData: bridge.map
    property var under: bridge.underlay
    property var player: bridge.player
    property var terror: bridge.terror
    property string callouts: bridge.mapCallouts || "clock"
    property bool tiles: bridge.mapTiles !== false
    // the "reference layout" legend: inside the map (dashboard), or the host draws it (the pane footer)
    property bool legendInside: !live
    property var regions: live ? (bridge.regions || []) : []
    readonly property var disc: live ? bridge.discovered : ({ frame: "none", items: [] })
    // what the player did at places (drawn under the objectives) vs. the things they found (over them)
    readonly property var placeKinds: ["pallet", "vault", "basement"]
    readonly property var placeItems: (disc.items || []).filter(function (it) { return placeKinds.indexOf(it.kind) >= 0 })
    readonly property var findItems: (disc.items || []).filter(function (it) { return placeKinds.indexOf(it.kind) < 0 })
    // place kinds drawn right now (the pane's footer legend names them)
    readonly property var placesShown: {
        if (!(live && !idle && !loading)) return []
        var drawn = (disc.frame === "map" && hasMap && !relative) || (disc.frame === "route" && relative && !hasMap)
        if (!drawn) return []
        var out = []
        for (var i = 0; i < placeItems.length; ++i)
            if (out.indexOf(placeItems[i].kind) < 0) out.push(placeItems[i].kind)
        return out
    }
    // the basement's radius on screen: its metres, clamped (always visible as an area, never the whole map)
    // ... and never past the canvas edge (vector shapes are not clipped by every backend)
    function areaPx(rm, x, y) {
        return Math.max(10 * k, Math.min(Number(rm || 0) * s, 0.35 * Math.min(width, height), x, y, width - x, height - y))
    }
    readonly property bool hasMap: (mapData.w || 0) > 0 && (mapData.h || 0) > 0
    readonly property real mapW: hasMap ? mapData.w : 96
    readonly property real mapH: hasMap ? mapData.h : 96
    readonly property real pad: 10
    // the whole map fitted to the canvas ...
    readonly property real s0: Math.max(0.01, Math.min((width - 2 * pad) / fitW, (height - 2 * pad) / ((fitH + e3y) * squash)))
    // ---- 3-D map (docs/UI_DESIGN.md "3-D map", ui/map3d/live.py): the map seen from the south, tilted - ground y
    // is squashed (sy = s * squash), heights go straight up; px(x) and py(y) stay separable, so every 2-D layer
    // (dot, trail, regions, badges, hit test, zoom) keeps its code with `sy` for y and lands on the same ground as
    // the 3-D faces. Nothing appears in 3-D that the 2-D view would refuse. The fit keeps room above the map for
    // heights (e3y, ground metres). The Maps page may turn the model (`turned`): then only the 3-D faces draw.
    property var m3d: live ? bridge.map3d : ({})
    readonly property bool view3d: bridge.mapView === "3d" && !!m3d && m3d.on === true && hasMap
    readonly property real squash: view3d ? Number(m3d.squash || 1) : 1
    readonly property real e3y: view3d ? Number(m3d.zk || 0) * Number(m3d.zReserve || 0) : 0
    readonly property bool turned: view3d && Number(m3d.yaw || 0) !== 0
    readonly property real fitW: turned ? Number(m3d.w || mapW) : mapW
    readonly property real fitH: turned ? Number(m3d.h || mapH) : mapH
    // generators stand as models when one is at least ~10 px wide; smaller, the flat glyph only (no pile)
    readonly property bool models3d: view3d && Number(m3d.symbolM || 0) * s >= 10
    readonly property var modelIds: models3d ? (m3d.models || []) : []
    readonly property real genLift: models3d ? Number(m3d.genTop || 0) * sy : 0
    // ... and, only while a LOCKED dot is shown, a little closer (docs/UI_DESIGN.md "Zoom on lock"):
    // `zoom` eases 1 -> zoomK, the view centres on the player (a dead-zone camera that re-centres only
    // when the player leaves the middle of the view) and never shows space beyond the map's border.
    // the Routes editor's own zoom and pan (never live): `userZoom` x the fit, centred on (userCX, userCY) metres -
    // the view is recomputed (strokes stay 1 px, text is laid out at its size), never a bitmap zoom
    property real userZoom: 1
    property real userCX: mapW / 2
    property real userCY: mapH / 2
    readonly property real s: s0 * (live ? zoom : userZoom)
    readonly property real sy: s * squash
    readonly property real zt: zoomK > 1 ? Math.max(0, Math.min(1, (zoom - 1) / (zoomK - 1))) : 0
    readonly property real viewCX: !live && userZoom > 1 ? userCX : (mapW / 2) * (1 - zt) + camX * zt
    readonly property real viewCY: !live && userZoom > 1 ? userCY : (mapH / 2) * (1 - zt) + camY * zt
    readonly property real ox: Math.round(axisOrigin(width, fitW, viewCX, s))
    // in 3-D the drawing starts e3y above the map's 0 (the heights of whatever stands at its top edge)
    readonly property real oy: Math.round(axisOrigin(height, fitH + e3y, viewCY + e3y, sy) + e3y * sy)
    // where the start of `len` metres lands on one axis (`sc` px per metre) for a view centred on `c` metres
    // from that start: the map fills the view (clamped at its border) when it is larger, centred when not
    function axisOrigin(view, len, c, sc) {
        var span = len * sc
        if (span <= view - 2 * pad) return (view - span) / 2
        return Math.min(pad, Math.max(view - pad - span, view / 2 - c * sc))
    }

    // ---- zoom on lock: never for an area, an estimate, a breadcrumb or a two-floor map, and not once the
    // exit gates are powered (the endgame needs the whole map: the gates are at its edges)
    property bool lockZoom: live && bridge.lockZoom !== false && !gatesPowered
    readonly property real zoomK: 1.6
    readonly property bool zoomWanted: lockZoom && live && !idle && !loading && !review && hasMap && !relative
                                       && mapData.multiFloor !== true
                                       && player.status === "locked" && (disp === "" || disp === "dot")
    // the dot itself is gone (area / none / breadcrumb / end of trial): out at once, no waiting
    readonly property bool zoomForbidden: !(lockZoom && live && !idle && !loading && !review && hasMap && !relative
                                            && mapData.multiFloor !== true && (disp === "" || disp === "dot"))
    property bool zoomed: false
    property real zoom: zoomed ? zoomK : 1.0
    Behavior on zoom { NumberAnimation { duration: 600; easing.type: Easing.InOutCubic } }
    property real camX: mapW / 2
    property real camY: mapH / 2
    Behavior on camX { enabled: cv.zoomed; NumberAnimation { duration: 350; easing.type: Easing.OutCubic } }
    Behavior on camY { enabled: cv.zoomed; NumberAnimation { duration: 350; easing.type: Easing.OutCubic } }
    // hysteresis: in after the lock has held 2 s, out after it has been gone 1.5 s (at once without a dot)
    onZoomWantedChanged: { zoomIn.stop(); zoomOut.stop(); if (zoomWanted && !zoomed) zoomIn.start(); else if (!zoomWanted && zoomed) zoomOut.start() }
    onZoomForbiddenChanged: if (zoomForbidden) { zoomIn.stop(); zoomOut.stop(); zoomed = false }
    Timer { id: zoomIn; interval: 2000; onTriggered: if (cv.zoomWanted) { cv.aimCamera(true); cv.zoomed = true } }
    Timer { id: zoomOut; interval: 1500; onTriggered: if (!cv.zoomWanted) cv.zoomed = false }
    // the camera centre (metres) for the player at c on one axis whose drawing spans lo..hi metres (`sc` px per
    // metre before the zoom), clamped so the zoomed view stays on the map
    function camAxis(c, view, lo, hi, sc) {
        var half = (view / 2 - pad) / (sc * zoomK)
        return hi - lo <= 2 * half ? (lo + hi) / 2 : Math.max(lo + half, Math.min(hi - half, c))
    }
    // dead zone: re-centre an axis only when the player has left the middle 40 % of the view on it
    function aimCamera(force) {
        var tx = camAxis(shownMX, width, 0, mapW, s0), ty = camAxis(shownMY, height, -e3y, mapH, s0 * squash)
        var dx = (shownMX - camX) * s0 * zoomK, dy = (shownMY - camY) * s0 * squash * zoomK
        if (force || (Math.abs(dx) > 0.2 * width && Math.abs(tx - camX) > 0.5)) camX = tx
        if (force || (Math.abs(dy) > 0.2 * height && Math.abs(ty - camY) > 0.5)) camY = ty
    }
    Timer { interval: 250; repeat: true; running: cv.zoomed; onTriggered: cv.aimCamera(false) }
    // zoomed, a marker whose box would cross the canvas edge is not drawn: a vector glyph is not clipped
    // by every scene-graph backend (the software one draws it over the pane's frame)
    function inView(x, y, r) { return zt === 0 || (x - r >= 0 && y - r >= 0 && x + r <= width && y + r <= height) }
    readonly property bool relative: player.relative === true || !hasMap
    readonly property bool loading: bridge.mode === "loading"
    readonly property bool review: bridge.mode === "review"
    readonly property bool idle: live && bridge.mode === "idle"
    readonly property bool gatesPowered: bridge.hud.gatesPowered === true

    // ---- map detail
    readonly property var tg: mapData.tiles || ({})
    readonly property bool hasTileGrid: (tg.cell || 0) > 0
    readonly property bool showTiles: tiles && hasMap
    // the 8 m grid and the 16 m lattice start at the tile grid's origin (the map's own lattice)
    readonly property real gx0: showTiles && hasTileGrid ? ((tg.x0 % 8) + 8) % 8 : 0
    readonly property real gy0: showTiles && hasTileGrid ? ((tg.y0 % 8) + 8) % 8 : 0
    readonly property real lx0: showTiles && hasTileGrid ? ((tg.x0 % 16) + 16) % 16 : 0
    readonly property real ly0: showTiles && hasTileGrid ? ((tg.y0 % 16) + 16) % 16 : 0
    readonly property real tilePx: 16 * s  // one 16 m tile on screen: what the declutter rules measure
    readonly property bool hasRefStructures: {
        var st = mapData.structures || []
        for (var i = 0; i < st.length; ++i)
            if (st[i].fixed === false) return true
        return false
    }
    // reference material is on screen: the legend explains the dashed squares
    readonly property bool refShown: hasMap && ((showTiles && (tg.refs || []).length > 0)
                                                || (hasRefStructures && (!live || tiles)))
    function isLattice(v, origin) { return Math.abs((((v - origin) % 16) + 16) % 16) < 0.01 }

    // ---- position display (governed by the localizer; "" = as before)
    readonly property string disp: live ? (player.display || "") : ""
    readonly property bool governed: disp !== ""
    readonly property bool showDot: !governed || disp === "dot"
    readonly property bool showArea: disp === "area"
    readonly property real regionWMax: {
        var m = 0
        for (var i = 0; i < regions.length; ++i) m = Math.max(m, Number(regions[i].w || 0))
        return m
    }
    function regionPx(rm) { return Math.max(12 * k, Math.min(Number(rm || 0) * s, 0.45 * Math.min(width, height))) }
    // what the player marker is drawn at (metres): follows the pose, JUMPS on a switch (never slides)
    property real shownMX: 0
    property real shownMY: 0
    property bool glide: true
    property real fade: 1          // 0 -> 1 over 400 ms after a switch; the previous placement fades out
    property int seenSeq: -1
    property string seenDisp: ""
    property var lastPose: ({})
    property var ghost: ({ disp: "", x: 0, y: 0, heading: -1, sigma: 0, status: "", regions: [] })
    property var regionsNow: []
    property var regionsBefore: []
    property real regionsAt: 0
    onRegionsChanged: {
        regionsBefore = regionsNow
        regionsNow = regions
        regionsAt = Date.now()
    }
    function follow() {
        var p = player || {}
        var seq = Number(p.switchSeq || 0)
        var d = live ? (p.display || "") : ""
        var nx = Number(p.x || 0), ny = Number(p.y || 0)
        if (d !== "" && seenSeq >= 0 && (seq !== seenSeq || d !== seenDisp)) {
            // A switch of the shown placement: the old one fades out where it was, the new one fades in
            // where it is. A slide would draw a streak across the map that nobody walked.
            if (seenDisp === "dot" || seenDisp === "area")
                ghost = {
                    disp: seenDisp, x: shownMX, y: shownMY,
                    heading: Number(lastPose.heading === undefined ? -1 : lastPose.heading),
                    sigma: Number(lastPose.sigma || 0), status: String(lastPose.status || ""),
                    // the regions shown BEFORE the switch, whichever signal arrived first this tick
                    regions: Date.now() - regionsAt < 20 ? regionsBefore : regionsNow
                }
            else
                ghost = { disp: "", x: 0, y: 0, heading: -1, sigma: 0, status: "", regions: [] }
            glide = false
            shownMX = nx
            shownMY = ny
            glide = true
            fade = 0
            xfade.restart()
        } else {
            shownMX = nx
            shownMY = ny
        }
        seenSeq = seq
        seenDisp = d
        lastPose = p
    }
    onPlayerChanged: follow()
    Component.onCompleted: follow()
    NumberAnimation { id: xfade; target: cv; property: "fade"; from: 0; to: 1; duration: 400; easing.type: Easing.InOutQuad }

    // a map label close to the drawn player steps back (the player is never covered)
    readonly property bool playerDrawn: live && !idle && !relative && !loading && showDot
    readonly property real ppx: px(shownMX)
    readonly property real ppy: py(shownMY)
    function nearPlayer(x, y) {
        if (!playerDrawn) return false
        var dx = x - ppx, dy = y - ppy
        return dx * dx + dy * dy < (18 * k) * (18 * k)
    }
    // ... and so does one under a generator or gate marker (markers carry the meaning; a label is a
    // landmark). Canvas pixels of every objective drawn right now.
    readonly property var markerPts: {
        var out = []
        if (!live || idle) return out
        var g = bridge.gens || []
        for (var i = 0; i < g.length; ++i)
            if (g[i].state !== "not_spawned") out.push({ x: px(g[i].x), y: py(g[i].y) })
        var e = bridge.gates || []
        for (var j = 0; j < e.length; ++j) out.push({ x: px(e[j].x), y: py(e[j].y) })
        return out
    }
    function covered(x, y) {
        if (nearPlayer(x, y)) return true
        var r2 = (12 * k) * (12 * k)
        for (var i = 0; i < markerPts.length; ++i) {
            var dx = x - markerPts[i].x, dy = y - markerPts[i].y
            if (dx * dx + dy * dy < r2) return true
        }
        return false
    }

    function px(xm) { return ox + xm * s }
    function py(ym) { return oy + ym * sy }
    // Hairlines are snapped in DEVICE pixels (the canvas origin sits on the 4 px grid, so it is on a
    // device pixel at 100/125/150/175/200 %): one hairline = floor(dpr) device px, never 1.5 px.
    readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
    readonly property int hairDev: Math.max(1, Math.floor(dpr))
    readonly property real hair: hairDev / dpr
    function snap(v) { return Math.round(v * dpr) / dpr }
    // stroke centre for a crisp hairline: half-pixel centre for odd device widths, whole for even
    function crisp(v) { return (Math.round(v * dpr) + (hairDev % 2 ? 0.5 : 0)) / dpr }
    function poly(pts, closed) {
        var out = []
        for (var i = 0; i < pts.length; ++i)
            out.push(Qt.point(crisp(px(pts[i].x)), crisp(py(pts[i].y))))
        if (closed && pts.length > 0)
            out.push(Qt.point(crisp(px(pts[0].x)), crisp(py(pts[0].y))))
        return out
    }
    function segPaths(segs) {
        var out = []
        for (var i = 0; i < (segs || []).length; ++i)
            out.push([Qt.point(crisp(px(segs[i].x1)), crisp(py(segs[i].y1))),
                      Qt.point(crisp(px(segs[i].x2)), crisp(py(segs[i].y2)))])
        return out
    }
    function refPaths(refs) {
        var out = []
        for (var i = 0; i < (refs || []).length; ++i)
            out = out.concat(segPaths(refs[i].segs))
        return out
    }
    // the trail as polylines; a governed trail is cut wherever it jumps (> 12 m between two samples 0.1 s
    // apart is a change of placement, never a walk): no line across the map
    function trailPaths(pts) {
        if (!governed) return [line(pts)]
        var out = [], cur = []
        for (var i = 0; i < pts.length; ++i) {
            if (i > 0 && Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y) > 12) {
                if (cur.length > 1) out.push(cur)
                cur = []
            }
            cur.push(Qt.point(px(pts[i].x), py(pts[i].y)))
        }
        if (cur.length > 1) out.push(cur)
        return out
    }
    function bboxCentre(pts) {
        var x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9
        for (var i = 0; i < pts.length; ++i) {
            x0 = Math.min(x0, pts[i].x); x1 = Math.max(x1, pts[i].x)
            y0 = Math.min(y0, pts[i].y); y1 = Math.max(y1, pts[i].y)
        }
        return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 }
    }
    function line(pts) {
        var out = []
        for (var i = 0; i < pts.length; ++i)
            out.push(Qt.point(px(pts[i].x), py(pts[i].y)))
        return out
    }

    Rectangle { anchors.fill: parent; visible: (cv.inset || !cv.live) && cv.softLayer; color: cv.inset ? theme.paneBase : theme.bg }

    // ------------------------------------------------------------ tap-to-fix ("I am here")
    MouseArea {
        anchors.fill: parent
        enabled: cv.live && !cv.idle && !bridge.clickThrough && cv.hasMap && !cv.inset
        onClicked: (mouse) => bridge.tapMap((mouse.x - cv.ox) / cv.s, (mouse.y - cv.oy) / cv.sy)
    }

    // ------------------------------------------------------------ map layer
    // the ground: in 3-D (not turned) too - the tilted ground is this outline with the y squash
    Shape {
        anchors.fill: parent
        visible: cv.hasMap && !cv.turned
        ShapePath {
            fillColor: theme.mapFillGlass
            strokeColor: theme.mapStroke
            strokeWidth: cv.hair
            PathPolyline { path: cv.poly(cv.mapData.bounds || [], true) }
        }
    }

    // ------------------------------------------------------------ the player's own reference image
    // Placed by the map's px->m affine, clipped to the map bbox, at overlay.opacity x pane opacity.
    // Absent file = no underlay (bridge.underlay is empty). Downscaled with mipmaps, never upscaled art.
    Item {
        id: underlay
        visible: cv.hasMap && !!cv.under.url && !cv.turned
        x: cv.ox; y: cv.oy
        width: Math.round(cv.mapW * cv.s); height: Math.round(cv.mapH * cv.sy)
        clip: true
        opacity: (cv.under.opacity || 0) * cv.glass
        Image {
            objectName: "underlayImage"
            source: underlay.visible ? cv.under.url : ""
            asynchronous: true
            cache: false
            smooth: true
            mipmap: true
            // image pixel (px, py) -> metres (a px + b py + c, d px + e py + f) -> canvas (x s)
            transform: Matrix4x4 {
                matrix: Qt.matrix4x4(cv.s * (cv.under.a || 0), cv.s * (cv.under.b || 0), 0, cv.s * (cv.under.c || 0),
                                     cv.sy * (cv.under.d || 0), cv.sy * (cv.under.e || 0), 0, cv.sy * (cv.under.f || 0),
                                     0, 0, 1, 0,
                                     0, 0, 0, 1)
            }
        }
    }

    // one faint square = one 8 m border-wall segment (the game's own distance unit); under the tiles
    // switch every second line is the 16 m tile lattice, a step brighter
    Repeater {
        model: cv.hasMap && !cv.turned && !cv.inset ? Math.floor((cv.mapW - cv.gx0) / 8) + 1 : 0
        Rectangle {
            readonly property real at: cv.gx0 + index * 8
            x: cv.snap(cv.px(at)); y: cv.oy
            width: cv.hair; height: Math.round(cv.mapH * cv.sy)
            color: cv.showTiles ? (cv.isLattice(at, cv.lx0) ? theme.lattice : theme.grid)
                                : (index % 4 === 0 ? theme.gridMajor : theme.grid)
        }
    }
    Repeater {
        model: cv.hasMap && !cv.turned && !cv.inset ? Math.floor((cv.mapH - cv.gy0) / 8) + 1 : 0
        Rectangle {
            readonly property real at: cv.gy0 + index * 8
            x: cv.ox; y: cv.snap(cv.py(at))
            width: Math.round(cv.mapW * cv.s); height: cv.hair
            color: cv.showTiles ? (cv.isLattice(at, cv.ly0) ? theme.lattice : theme.grid)
                                : (index % 4 === 0 ? theme.gridMajor : theme.grid)
        }
    }

    // 3 x 3 keypad zones: faint dividers, clipped to the outline (bridge: zoneLines)
    Shape {
        anchors.fill: parent
        visible: cv.hasMap && cv.callouts === "zones" && !cv.turned
        ShapePath {
            fillColor: "transparent"
            strokeColor: theme.zoneLine
            strokeWidth: cv.hair
            PathMultiline { paths: cv.segPaths(cv.mapData.zoneLines) }
        }
    }

    // reference squares of the tile grid (main building M, shack S, maze tiles m, landmarks L): ONE
    // published arrangement - dashed, dim, never filled, never a claim about this trial
    Shape {
        objectName: "tileRefs"
        anchors.fill: parent
        visible: cv.showTiles && (cv.tg.refs || []).length > 0 && !cv.turned
        ShapePath {
            fillColor: "transparent"
            strokeColor: theme.refStroke
            strokeWidth: cv.hair
            strokeStyle: ShapePath.DashLine
            dashPattern: [3, 3]
            PathMultiline { paths: cv.refPaths(cv.tg.refs) }
        }
    }

    // 3-D: what stands on the ground (over the grid, which lies on it) - the outer wall, buildings in three tones
    // with short shadows, reference buildings as translucent volumes, two-floor plates
    Faces3D {
        objectName: "m3dBase"
        anchors.fill: parent
        visible: cv.view3d
        faces: cv.view3d ? (cv.m3d.base || []) : []
        s: cv.s; sy: cv.sy; ox: cv.ox; oy: cv.oy
    }
    Repeater {
        model: cv.view3d ? [] : (cv.mapData.structures || [])  // in 3-D the base layer draws them
        Shape {
            anchors.fill: parent
            readonly property bool ref: modelData.fixed === false
            // A structure that is not at the same spot every trial is reference material: on the live pane
            // only under the tiles switch, and then only in reference styling (dashed, dim, no fill).
            visible: !cv.live || modelData.fixed !== false || cv.tiles
            ShapePath {
                fillColor: !parent.ref && modelData.solid ? theme.structFillGlass : "transparent"
                strokeColor: parent.ref ? theme.refStroke : modelData.solid ? theme.structStroke : theme.tileStroke
                strokeWidth: cv.hair
                strokeStyle: !parent.ref && modelData.solid ? ShapePath.SolidLine : ShapePath.DashLine
                dashPattern: [3, 3]
                PathPolyline { path: cv.poly(modelData.points, true) }
            }
        }
    }

    // ------------------------------------------------------------ detail labels (under every marker)
    // letters on structures and reference squares: under the tiles switch, only where they fit
    Repeater {
        model: cv.hasMap && cv.tiles && !cv.small && !cv.turned ? (cv.mapData.structures || []) : []
        MapLabel {
            readonly property var bb: cv.bboxCentre(modelData.points)
            visible: (modelData.label || "") !== "" && (!cv.live || modelData.fixed !== false || cv.tiles)
                     && Math.min(bb.w, bb.h) * cv.s >= 16 * cv.k
            x: Math.round(cv.px(bb.x)); y: Math.round(cv.py(bb.y))
            text: modelData.label || ""
            px: Math.round(10 * cv.k)
            bold: true
            quiet: modelData.fixed === false
            ink: modelData.fixed === false ? theme.textMute : theme.textDim
            opacity: cv.covered(x, y) ? 0.2 : 1
        }
    }
    Repeater {
        model: cv.showTiles && !cv.small && !cv.turned && cv.tilePx >= 24 * cv.k ? (cv.tg.refs || []) : []
        MapLabel {
            visible: modelData.letter !== ""
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            text: modelData.letter
            px: Math.round(10 * cv.k)
            bold: true
            quiet: true
            ink: theme.textMute
            opacity: cv.covered(x, y) ? 0.2 : 1
        }
    }
    // callout words (MID, TOP MID ...): dim, and only while a tile is wide enough to hold one
    Repeater {
        model: cv.hasMap && cv.callouts !== "off" && !cv.turned && cv.tilePx >= 40 * cv.k ? (cv.mapData.words || []) : []
        MapLabel {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            text: modelData.t
            px: Math.round(10 * cv.k)
            tracking: 0.6 * cv.k
            quiet: true
            ink: theme.textMute
            opacity: cv.covered(x, y) ? 0.2 : 1
        }
    }
    Repeater {
        model: cv.hasMap && cv.callouts === "zones" && !cv.turned ? (cv.mapData.zones || []) : []
        MapLabel {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            text: modelData.t
            px: Math.round(13 * cv.k)
            bold: true
            badge: true
            ink: theme.textDim
            opacity: cv.covered(x, y) ? 0.2 : 1
        }
    }
    // clock numbers just inside the outline; on a map too small for twelve, only 12 / 3 / 6 / 9
    Repeater {
        model: cv.hasMap && cv.callouts === "clock" && !cv.turned ? (cv.mapData.clock || []) : []
        MapLabel {
            visible: cv.tilePx >= 28 * cv.k || ["12", "3", "6", "9"].indexOf(modelData.t) >= 0
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            text: modelData.t
            px: Math.round(11 * cv.k)
            bold: true
            badge: true
            ink: theme.textDim
            opacity: cv.covered(x, y) ? 0.2 : 1
        }
    }

    // scale bar on a small dark backing (legible over any scene behind; map labels use the same backing)
    Item {
        id: scaleBar
        visible: cv.hasMap && !cv.inset
        x: cv.ox + 4
        y: Math.round(cv.oy + cv.fitH * cv.sy) - Math.round(22 * cv.k)
        width: Math.round(8 * cv.s) + scaleTxt.implicitWidth + 17
        Rectangle {
            width: scaleBar.width; height: Math.round(18 * cv.k)
            radius: 4
            color: theme.onLight
            opacity: 0.7
        }
        Rectangle { x: 6; y: Math.round(8 * cv.k); width: Math.round(8 * cv.s); height: Math.round(2 * cv.k); color: theme.textDim }
        Text {
            id: scaleTxt
            x: Math.round(8 * cv.s) + 11; y: 0
            height: Math.round(18 * cv.k)
            verticalAlignment: Text.AlignVCenter
            text: "8 m"
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: Math.max(10, Math.round(10 * cv.k))  // the one text on the pane's map: always legible
        }
    }

    // "reference layout" legend (dashboard maps; the pane puts it in its footer, the map is too full), with
    // the places the host draws on top of this map (`hostPlaces`, the Routes page: pallet / vault / basement)
    property var hostPlaces: []
    Item {
        id: legendBox
        objectName: "refLegend"
        // right-aligned beside the scale bar, one line; where that line does not fit, its two parts stack (the
        // places above the reference words); on a map too narrow for either part it is left out (never over the route)
        readonly property real gap: Math.round(10 * cv.k)
        // from the conditions, never from `visible` (a child's visible follows this box's: a loop)
        readonly property real placeW: cv.hostPlaces.length > 0 ? placeLegend.width : 0
        readonly property real refW: cv.refShown ? refLegend.width : 0
        readonly property real lineW: placeW + refW + (placeW > 0 && refW > 0 ? gap : 0)
        readonly property real roomW: Math.round(cv.ox + cv.fitW * cv.s) - 4 - (scaleBar.x + scaleBar.width + 6) - 12
        readonly property bool stacked: lineW > roomW
        readonly property real boxW: stacked ? Math.max(placeW, refW) : lineW
        readonly property real rightX: Math.round(cv.ox + cv.fitW * cv.s) - width - 4
        readonly property bool besideBar: rightX >= scaleBar.x + scaleBar.width + 6
        visible: cv.legendInside && (cv.refShown || cv.hostPlaces.length > 0) && besideBar
        width: boxW + 12
        height: stacked && placeW > 0 && refW > 0 ? Math.round(34 * cv.k) : Math.round(18 * cv.k)
        x: rightX
        y: Math.round(cv.oy + cv.fitH * cv.sy) - Math.round(4 * cv.k) - height
        Rectangle { anchors.fill: parent; radius: 4; color: theme.mapLabelBack }
        PlaceLegend {
            id: placeLegend
            objectName: "mapPlaceLegend"
            visible: cv.hostPlaces.length > 0
            kinds: cv.hostPlaces
            k: cv.k
            x: 6
            y: Math.round(cv.k)
        }
        RefLegend {
            id: refLegend
            visible: cv.refShown
            k: cv.k
            x: legendBox.stacked || legendBox.placeW === 0 ? 6 : 6 + legendBox.placeW + legendBox.gap
            y: legendBox.stacked && legendBox.placeW > 0 ? Math.round(17 * cv.k) : Math.round(cv.k)
        }
    }

    // 3-D: solid models of the learned / perceived spots and of the finds with a pin, then the walls the
    // depth lane observed (on the map only with a dot) - under every 2-D badge
    Faces3D {
        objectName: "m3dObjects"
        anchors.fill: parent
        visible: cv.models3d
        faces: cv.models3d ? (cv.m3d.objects || []) : []
        s: cv.s; sy: cv.sy; ox: cv.ox; oy: cv.oy
    }
    Faces3D {
        objectName: "m3dWalls"
        anchors.fill: parent
        visible: cv.view3d && cv.m3d.wallsAt === "map"
        faces: visible ? (cv.m3d.walls || []) : []
        s: cv.s; sy: cv.sy; ox: cv.ox; oy: cv.oy
    }

    // ------------------------------------------------------------ what you did at places this trial
    // A pallet you dropped, a vault spot, the basement area (bridge.discovered, kinds in placeKinds): UNDER
    // the objectives - quieter than generators and gates, and never covering them. Same frame rules as the
    // finds below; the basement is always an approximate area.
    Repeater {
        objectName: "placeMarkers"
        model: cv.disc.frame === "map" && cv.hasMap && !cv.relative && !cv.loading ? cv.placeItems : []
        DiscoveredMarker {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            visible: cv.inView(x, y, 10 * cv.k)
            kind: modelData.kind
            discState: modelData.state
            approx: modelData.approx === true
            areaPx: cv.areaPx(modelData.r, x, y)
            hair: cv.hair
            small: cv.small
            calm: cv.review
            k: cv.k
        }
    }

    // ------------------------------------------------------------ objectives
    Repeater {
        model: cv.live && !cv.idle ? bridge.gates : []
        GateMarker {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            visible: cv.inView(x, y, len)
            gateState: modelData.state
            calm: cv.review
            facing: modelData.facing
            len: Math.round(15 * cv.k)
        }
    }
    Repeater {
        model: cv.live && !cv.idle ? bridge.gens : []
        GenMarker {
            // in 3-D a generator standing as a model wears its badge on top (the model's base mark is the spot)
            readonly property real lift: cv.modelIds.indexOf(modelData.id) >= 0 ? cv.genLift + size / 2 + 1 : 0
            size: 2 * Math.round(6 * cv.k)
            x: Math.round(cv.px(modelData.x) - size / 2)
            y: Math.round(cv.py(modelData.y) - size / 2 - lift)
            genState: modelData.state
            rank: cv.gatesPowered || cv.review ? 0 : modelData.rank
            visible: modelData.state !== "not_spawned" && cv.inView(x + size / 2, y + size / 2, size + 4 * cv.k)
        }
    }
    // Zoomed, the ringed next generator may be outside the view: a tab at the edge stands in for it, where the
    // line from the dot (else the view's middle) to it leaves the view - the generator's own diamond (upright,
    // its state colour) in a dark disc, ringed in the ring's colour and breathing with it, and a pointer on the
    // disc towards the generator. The camera never moves for it (docs/UI_DESIGN.md "Zoom on lock").
    readonly property var nextGen: {
        if (!live || idle || review || gatesPowered) return null
        var g = bridge.gens || []
        for (var i = 0; i < g.length; ++i)
            if (g[i].rank === 1 && g[i].state !== "completed" && g[i].state !== "not_spawned") return g[i]
        return null
    }
    Item {
        id: edgeHint
        objectName: "nextGenHint"
        readonly property real gx: cv.nextGen ? cv.px(cv.nextGen.x) : 0
        readonly property real gy: cv.nextGen ? cv.py(cv.nextGen.y) : 0
        readonly property int gs: 2 * Math.round(6 * cv.k)             // the generator marker's size
        readonly property int r: Math.round(gs / 2 + 6)                 // the disc = the marker's ring
        readonly property real tip: Math.round(7 * cv.k)                // the pointer beyond the disc
        readonly property real fx: cv.playerDrawn ? cv.ppx : cv.width / 2
        readonly property real fy: cv.playerDrawn ? cv.ppy : cv.height / 2
        readonly property real ang: Math.atan2(gy - fy, gx - fx)
        // where the ray from the dot to the generator leaves the view, inset by the disc and its pointer
        readonly property real t: {
            var dx = gx - fx, dy = gy - fy, m = r + tip + 2, tt = 1
            if (dx > 0) tt = Math.min(tt, (cv.width - m - fx) / dx)
            if (dx < 0) tt = Math.min(tt, (m - fx) / dx)
            if (dy > 0) tt = Math.min(tt, (cv.height - m - fy) / dy)
            if (dy < 0) tt = Math.min(tt, (m - fy) / dy)
            return Math.max(0, tt)
        }
        visible: cv.nextGen !== null && cv.zt > 0.5 && !cv.inset && !cv.inView(gx, gy, gs + 4 * cv.k)
        x: Math.round(fx + t * (gx - fx) - r)
        y: Math.round(fy + t * (gy - fy) - r)
        width: 2 * r; height: 2 * r
        // the pointer: a solid triangle on the disc's rim, turned towards the generator
        Item {
            anchors.fill: parent
            rotation: edgeHint.ang * 180 / Math.PI
            Shape {
                anchors.fill: parent
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: theme.bg
                    strokeWidth: 1
                    fillColor: theme.player
                    joinStyle: ShapePath.MiterJoin
                    startX: edgeHint.r * 2 - 2; startY: edgeHint.r - 5 * cv.k
                    PathLine { x: edgeHint.r * 2 + edgeHint.tip; y: edgeHint.r }
                    PathLine { x: edgeHint.r * 2 - 2; y: edgeHint.r + 5 * cv.k }
                    PathLine { x: edgeHint.r * 2 - 2; y: edgeHint.r - 5 * cv.k }
                }
            }
        }
        Rectangle {
            anchors.fill: parent
            radius: width / 2
            color: theme.bg
            border.width: 1
            border.color: theme.hairlineStrong
        }
        Rectangle {
            anchors.fill: parent
            radius: width / 2
            color: "transparent"
            border.color: theme.player
            border.width: 1.5
            SequentialAnimation on opacity {
                running: edgeHint.visible
                loops: 3  // nothing animates while nothing changes: a change pulses 3 times, then a still mark
                NumberAnimation { to: 0.45; duration: 1400; easing.type: Easing.InOutSine }
                NumberAnimation { to: 1.0; duration: 1400; easing.type: Easing.InOutSine }
            }
        }
        GenMarker {
            size: edgeHint.gs
            x: edgeHint.r - size / 2; y: edgeHint.r - size / 2
            genState: cv.nextGen ? cv.nextGen.state : "candidate"
            rank: 0                                                  // the disc is its ring
        }
    }

    // ------------------------------------------------------------ what you found this trial
    // Mapped through the current pose like the trail; only drawn when the pose places them on the map
    // (frame "map"). Breadcrumb trials draw them in the breadcrumb view below instead.
    Repeater {
        model: cv.disc.frame === "map" && cv.hasMap && !cv.relative && !cv.loading ? cv.findItems : []
        DiscoveredMarker {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            visible: cv.inView(x, y, 12 * cv.k)
            kind: modelData.kind
            discState: modelData.state
            approx: modelData.approx === true
            powered: cv.gatesPowered && !cv.review
            calm: cv.review
            k: cv.k
            // a gate on an east / west wall stands upright, like the map's gate bars: the spot's own
            // facing when it snapped to one, else which wall it is near
            vertical: modelData.kind === "exit_gate"
                      && (modelData.facing === 90 || modelData.facing === 270
                          || (modelData.facing < 0 && (modelData.x < 8 || modelData.x > cv.mapW - 8)))
        }
    }

    // ------------------------------------------------------------ trail (last ~40 s)
    Shape {
        anchors.fill: parent
        visible: cv.live && !cv.relative && !cv.loading && !cv.inset && bridge.trail.length > 1 && cv.showDot
        opacity: cv.governed ? cv.fade : 1
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: cv.review ? theme.route : theme.trail
            strokeWidth: cv.review ? 2 : 1.5
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            PathMultiline { paths: cv.trailPaths(bridge.trail) }
        }
    }

    // ------------------------------------------------------------ killer distance band
    TerrorRing {
        // A ring in metres is only drawn for a distance-calibrated heartbeat model; "near" has no radius.
        visible: cv.live && !cv.relative && !cv.loading && !cv.review && cv.terror.active === true
                 && cv.terror.calibrated !== false && cv.showDot
        opacity: cv.governed ? cv.fade : 1
        x: cv.px(cv.shownMX); y: cv.py(cv.shownMY)
        squash: cv.squash
        innerPx: Number(cv.terror.inner || 0) * cv.s
        outerPx: Number(cv.terror.outer || 0) * cv.s
        bpm: Number(cv.terror.bpm || 0)
        chase: cv.terror.chase === true
    }

    // ------------------------------------------------------------ alternative hypotheses (tap to confirm)
    Repeater {
        model: !cv.live || cv.inset || cv.relative || cv.loading || cv.review || !cv.showDot ? [] : bridge.hypotheses
        Rectangle {
            width: 2 * Math.round(7 * cv.k); height: width; radius: width / 2
            x: Math.round(cv.px(modelData.x) - width / 2); y: Math.round(cv.py(modelData.y) - width / 2)
            color: "transparent"
            border.color: theme.player
            border.width: 1.5
            opacity: 0.25 + 0.6 * Math.min(1, modelData.w * 2)
            MouseArea {
                anchors.fill: parent
                anchors.margins: -8
                enabled: !bridge.clickThrough
                onClicked: bridge.tapMap(modelData.x, modelData.y)
            }
        }
    }

    // ------------------------------------------------------------ the previous placement, fading out
    Item {
        anchors.fill: parent
        visible: cv.governed && cv.fade < 1 && cv.ghost.disp !== "" && !cv.relative && !cv.loading && !cv.idle
        opacity: 1 - cv.fade
        Repeater {
            model: cv.ghost.disp === "area" ? cv.ghost.regions : []
            RegionMarker {
                x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
                r: cv.regionPx(modelData.r)
                squash: cv.squash
                strength: cv.regionWMax > 0 ? Number(modelData.w || 0) / cv.regionWMax : 1
                hair: cv.hair
            }
        }
        PlayerMarker {
            visible: cv.ghost.disp === "dot"
            x: cv.px(cv.ghost.x); y: cv.py(cv.ghost.y)
            scale: cv.k
            heading: cv.ghost.heading
            sigmaPx: (cv.ghost.sigma > 0 ? cv.ghost.sigma : 0) * cv.s
            squash: cv.squash
            poseStatus: cv.ghost.status
        }
    }

    // ------------------------------------------------------------ you: somewhere in here (AREA display)
    Repeater {
        objectName: "regions"
        model: cv.live && cv.showArea && !cv.idle && !cv.relative && !cv.loading ? cv.regions : []
        RegionMarker {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            r: cv.regionPx(modelData.r)
            squash: cv.squash
            strength: cv.regionWMax > 0 ? Number(modelData.w || 0) / cv.regionWMax : 1
            hair: cv.hair
            opacity: cv.fade * (0.35 + 0.65 * Math.max(0, Math.min(1, strength)))
        }
    }

    // ------------------------------------------------------------ you
    PlayerMarker {
        objectName: "playerMarker"
        visible: cv.live && !cv.idle && !cv.relative && !cv.loading && cv.showDot
        opacity: cv.governed ? cv.fade : 1
        x: cv.px(cv.shownMX); y: cv.py(cv.shownMY)
        scale: cv.k
        // no glide: a 40 ms tween on every 30 Hz pose kept the pane repainting at the screen's rate; the dot moves
        // as often as its content changes (at most 30 Hz)
        heading: cv.player.heading
        sigmaPx: (cv.player.sigma > 0 ? cv.player.sigma : 0) * cv.s
        squash: cv.squash
        poseStatus: cv.player.status
    }

    // ------------------------------------------------------------ breadcrumb mode (no map layout)
    // Only without map geometry. On a mapped trial with no fix yet the map shows with NO dot: a dot in
    // the middle of a real map would look like a position (a false lock is the worst bug).
    Item {
        id: crumbs
        anchors.fill: parent
        visible: cv.live && !cv.idle && cv.relative && !cv.hasMap && !cv.loading && !cv.inset
        readonly property real k: 2.4 * cv.k  // px per metre
        function toPath(pts) {
            var out = []
            for (var i = 0; i < pts.length; ++i)
                out.push(Qt.point(width / 2 + (pts[i].x - cv.player.x) * k, height / 2 + (pts[i].y - cv.player.y) * k))
            return out
        }
        Rectangle {
            anchors.centerIn: parent
            width: Math.min(parent.width, parent.height) - 24; height: width; radius: width / 2
            color: "transparent"
            border.color: theme.hairline
            border.width: 1
        }
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.trail
                strokeWidth: 1.5
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathPolyline { path: crumbs.toPath(bridge.crumbs) }
            }
        }
        // things found / done this trial, in the same route frame as the breadcrumb (places under finds)
        Repeater {
            model: cv.disc.frame === "route" ? cv.placeItems.concat(cv.findItems) : []
            DiscoveredMarker {
                x: Math.round(crumbs.width / 2 + (modelData.x - cv.player.x) * crumbs.k)
                y: Math.round(crumbs.height / 2 + (modelData.y - cv.player.y) * crumbs.k)
                kind: modelData.kind
                discState: modelData.state
                approx: modelData.approx === true
                areaPx: Math.max(10 * cv.k, Math.min(Number(modelData.r || 0) * crumbs.k, 0.35 * Math.min(crumbs.width, crumbs.height), x, y, crumbs.width - x, crumbs.height - y))
                hair: cv.hair
                small: cv.small
                powered: cv.gatesPowered && !cv.review
                calm: cv.review
                k: cv.k
            }
        }
        PlayerMarker {
            x: crumbs.width / 2; y: crumbs.height / 2
            heading: cv.player.heading
            poseStatus: "locked"
            scale: cv.k
        }
    }
    // ------------------------------------------------------------ 3-D: "around you" (observed walls without a dot)
    // The walls the depth lane observed, in the ROUTE frame, centred on the player (the content MOVES, it is not
    // rebuilt per frame); orientation = the route frame's, the cone shows where the camera looks. Never at map
    // position without a dot: an area is not a place.
    Rectangle {
        id: around
        objectName: "m3dInset"
        readonly property real size: Math.round(0.36 * Math.min(cv.width, cv.height))
        readonly property real si: size / 24  // 24 m across
        readonly property var at: bridge.map3dAt || ({})
        visible: cv.live && cv.view3d && !cv.inset && !bridge.aroundOn && cv.m3d.wallsAt === "inset" && (cv.m3d.inset || []).length > 0
                 && at.x !== undefined
        x: 6; y: cv.height - size - 6
        width: size; height: size
        radius: 4
        color: theme.paneBase
        border.width: 1
        border.color: theme.hairlineStrong
        clip: true
        // the software scene graph does not clip Shapes (offscreen QA): one layer at 1:1 does (see PageScroll)
        layer.enabled: visible && GraphicsInfo.api === GraphicsInfo.Software && Screen.devicePixelRatio === 1
        Item {
            x: Math.round(around.size / 2 - Number(around.at.x || 0) * around.si)
            y: Math.round(around.size / 2 - Number(around.at.y || 0) * around.si * cv.squash)
            Faces3D {
                objectName: "m3dInsetFaces"
                faces: around.visible ? (cv.m3d.inset || []) : []
                s: around.si
                sy: around.si * cv.squash
            }
        }
        PlayerMarker {
            x: around.size / 2; y: around.size / 2
            squash: cv.squash
            heading: Number(around.at.heading === undefined ? -1 : around.at.heading)
            poseStatus: "locked"
            scale: 0.8 * cv.k
        }
    }
}
