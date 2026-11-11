import QtQuick
import QtQuick.Shapes
import QtQuick.Window

// North-up map view in METRES. Layer order (bottom -> top):
//   tap area, map fill, reference underlay (optional), 8 m grid, structures, scale bar, exit gates,
//   generators, things you found (bridge.discovered), trail / route, terror ring, alternative
//   hypotheses, player.
// The player is ALWAYS last (never occluded). Fills are translucent (the pane is see-through);
// markers are opaque with dark outlines so they read over bright game scenes.
// `live: false` draws only the map (outline, underlay, grid, structures, scale bar): the Routes page
// puts its own route on top. `k`: window-mode marker scale. `glass`: the pane's opacity (underlay).
Item {
    id: cv
    clip: true

    property bool live: true
    property real k: 1
    property real glass: bridge.paneOpacity
    property var mapData: bridge.map
    property var under: bridge.underlay
    property var player: bridge.player
    property var terror: bridge.terror
    readonly property var disc: live ? bridge.discovered : ({ frame: "none", items: [] })
    readonly property bool hasMap: (mapData.w || 0) > 0 && (mapData.h || 0) > 0
    readonly property real mapW: hasMap ? mapData.w : 96
    readonly property real mapH: hasMap ? mapData.h : 96
    readonly property real pad: 10
    readonly property real s: Math.max(0.01, Math.min((width - 2 * pad) / mapW, (height - 2 * pad) / mapH))
    readonly property real ox: Math.round((width - mapW * s) / 2)
    readonly property real oy: Math.round((height - mapH * s) / 2)
    readonly property bool relative: player.relative === true || !hasMap
    readonly property bool loading: bridge.mode === "loading"
    readonly property bool review: bridge.mode === "review"
    readonly property bool idle: live && bridge.mode === "idle"
    readonly property bool gatesPowered: bridge.hud.gatesPowered === true

    function px(xm) { return ox + xm * s }
    function py(ym) { return oy + ym * s }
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
    function line(pts) {
        var out = []
        for (var i = 0; i < pts.length; ++i)
            out.push(Qt.point(px(pts[i].x), py(pts[i].y)))
        return out
    }

    // ------------------------------------------------------------ tap-to-fix ("I am here")
    MouseArea {
        anchors.fill: parent
        enabled: cv.live && !cv.idle && !bridge.clickThrough && cv.hasMap
        onClicked: (mouse) => bridge.tapMap((mouse.x - cv.ox) / cv.s, (mouse.y - cv.oy) / cv.s)
    }

    // ------------------------------------------------------------ map layer
    Shape {
        anchors.fill: parent
        visible: cv.hasMap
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
        visible: cv.hasMap && !!cv.under.url
        x: cv.ox; y: cv.oy
        width: Math.round(cv.mapW * cv.s); height: Math.round(cv.mapH * cv.s)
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
                                     cv.s * (cv.under.d || 0), cv.s * (cv.under.e || 0), 0, cv.s * (cv.under.f || 0),
                                     0, 0, 1, 0,
                                     0, 0, 0, 1)
            }
        }
    }

    // one faint square = one 8 m border-wall segment (the game's own distance unit)
    Repeater {
        model: cv.hasMap ? Math.floor(cv.mapW / 8) + 1 : 0
        Rectangle {
            x: cv.snap(cv.px(index * 8)); y: cv.oy
            width: cv.hair; height: Math.round(cv.mapH * cv.s)
            color: index % 4 === 0 ? theme.gridMajor : theme.grid
        }
    }
    Repeater {
        model: cv.hasMap ? Math.floor(cv.mapH / 8) + 1 : 0
        Rectangle {
            x: cv.ox; y: cv.snap(cv.py(index * 8))
            width: Math.round(cv.mapW * cv.s); height: cv.hair
            color: index % 4 === 0 ? theme.gridMajor : theme.grid
        }
    }

    Repeater {
        model: cv.mapData.structures || []
        Shape {
            anchors.fill: parent
            // a structure that is not at the same spot every trial is reference material: not on the live pane
            visible: !cv.live || modelData.fixed !== false
            ShapePath {
                fillColor: modelData.solid ? theme.structFillGlass : "transparent"
                strokeColor: modelData.solid ? theme.structStroke : theme.tileStroke
                strokeWidth: cv.hair
                strokeStyle: modelData.solid ? ShapePath.SolidLine : ShapePath.DashLine
                dashPattern: [3, 3]
                PathPolyline { path: cv.poly(modelData.points, true) }
            }
        }
    }

    // scale bar on a small dark backing (the only text on the map; legible over any scene behind)
    Item {
        visible: cv.hasMap
        x: cv.ox + 4
        y: Math.round(cv.oy + cv.mapH * cv.s) - Math.round(22 * cv.k)
        Rectangle {
            width: Math.round(8 * cv.s) + scaleTxt.implicitWidth + 17; height: Math.round(18 * cv.k)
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
            font.pixelSize: Math.round(10 * cv.k)
        }
    }

    // ------------------------------------------------------------ objectives
    Repeater {
        model: cv.live && !cv.idle ? bridge.gates : []
        GateMarker {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
            gateState: modelData.state
            calm: cv.review
            facing: modelData.facing
            len: Math.round(15 * cv.k)
        }
    }
    Repeater {
        model: cv.live && !cv.idle ? bridge.gens : []
        GenMarker {
            size: 2 * Math.round(6 * cv.k)
            x: Math.round(cv.px(modelData.x) - size / 2)
            y: Math.round(cv.py(modelData.y) - size / 2)
            genState: modelData.state
            rank: cv.gatesPowered || cv.review ? 0 : modelData.rank
            visible: modelData.state !== "not_spawned"
        }
    }

    // ------------------------------------------------------------ what you found this trial
    // Mapped through the current pose like the trail; only drawn when the pose places them on the map
    // (frame "map"). Breadcrumb trials draw them in the breadcrumb view below instead.
    Repeater {
        model: cv.disc.frame === "map" && cv.hasMap && !cv.relative && !cv.loading ? cv.disc.items : []
        DiscoveredMarker {
            x: Math.round(cv.px(modelData.x)); y: Math.round(cv.py(modelData.y))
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
        visible: cv.live && !cv.relative && !cv.loading && bridge.trail.length > 1
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: cv.review ? theme.route : theme.trail
            strokeWidth: cv.review ? 2 : 1.5
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            PathPolyline { path: cv.line(bridge.trail) }
        }
    }

    // ------------------------------------------------------------ killer distance band
    TerrorRing {
        // A ring in metres is only drawn for a distance-calibrated heartbeat model; "near" has no radius.
        visible: cv.live && !cv.relative && !cv.loading && !cv.review && cv.terror.active === true
                 && cv.terror.calibrated !== false
        x: cv.px(cv.player.x); y: cv.py(cv.player.y)
        innerPx: Number(cv.terror.inner || 0) * cv.s
        outerPx: Number(cv.terror.outer || 0) * cv.s
        bpm: Number(cv.terror.bpm || 0)
        chase: cv.terror.chase === true
    }

    // ------------------------------------------------------------ alternative hypotheses (tap to confirm)
    Repeater {
        model: !cv.live || cv.relative || cv.loading || cv.review ? [] : bridge.hypotheses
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

    // ------------------------------------------------------------ you
    PlayerMarker {
        visible: cv.live && !cv.idle && !cv.relative && !cv.loading
        x: cv.px(cv.player.x); y: cv.py(cv.player.y)
        scale: cv.k
        Behavior on x { NumberAnimation { duration: 40 } }
        Behavior on y { NumberAnimation { duration: 40 } }
        heading: cv.player.heading
        sigmaPx: (cv.player.sigma > 0 ? cv.player.sigma : 0) * cv.s
        poseStatus: cv.player.status
    }

    // ------------------------------------------------------------ breadcrumb mode (no map layout)
    // Only without map geometry. On a mapped trial with no fix yet the map shows with NO dot: a dot in
    // the middle of a real map would look like a position (a false lock is the worst bug).
    Item {
        id: crumbs
        anchors.fill: parent
        visible: cv.live && !cv.idle && cv.relative && !cv.hasMap && !cv.loading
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
        // things found this trial, in the same route frame as the breadcrumb
        Repeater {
            model: cv.disc.frame === "route" ? cv.disc.items : []
            DiscoveredMarker {
                x: Math.round(crumbs.width / 2 + (modelData.x - cv.player.x) * crumbs.k)
                y: Math.round(crumbs.height / 2 + (modelData.y - cv.player.y) * crumbs.k)
                kind: modelData.kind
                discState: modelData.state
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
}
