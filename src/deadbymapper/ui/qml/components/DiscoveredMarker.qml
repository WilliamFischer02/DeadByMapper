import QtQuick
import QtQuick.Shapes

// Something the player found THIS trial (bridge.discovered), drawn where they found it. Same shape
// language as the map markers, plus a "yours" mark so it never reads as a mere candidate spot:
//   generator  diamond inside a white diamond keyline. seen = hollow, worked on = solid orange,
//              completed = green + tick (like a completed gen). stood = the player stood at it without a key
//              or a label (cf0e4c2): drawn like "worked on", dimmer (no new colour: the same fill at 55 %).
//   exit gate  the gate bar on a dark badge with a gate-blue border: "a gate you saw / touched is
//              HERE". Once the gates are powered the badge grows and a gate ring breathes around it
//              (the powered-gate motion, docs/UI_DESIGN.md); calm after the trial. stood: the bar dimmer.
//   chest / totem / hook  small, quiet outlines in `minor`: a square, a triangle, a T.
//   What the player DID at a place (PlaceObserved) - quieter than generators and gates (a trial can hold
//   15+ vaults), never animated, never ringed, drawn UNDER the objectives:
//   pallet     a pallet the player dropped: a yellow board lying flat (PlaceGlyph) - "this one is down".
//   vault      a vault spot: a window OR a fallen pallet, nobody knows which - a small grey hop arc, never
//              drawn like the pallet.
//   basement   its stairs are near here (up to ~15 m): a flat AREA (`areaPx` radius) with a dotted rim and a
//              stairs glyph + "Basement" on its top edge - not in the middle, which is ON the route, where the
//              player's pallets and vaults are; ALWAYS approximate, never a point. The word gives way on the
//              smallest pane (`small`) and when the area is too small to hold it.
// Centred on (x, y): width/height 0, children drawn around the origin. `k` = window-mode scale.
Item {
    id: dm
    property string kind: "generator"
    property string discState: "touched"
    property bool powered: false   // exit gates powered (gate badges emphasise)
    property bool calm: false      // post-match: nothing moves
    property real k: 1
    property bool vertical: false  // a gate on an east / west wall: the badge stands upright
    // found while the position was only an ESTIMATE: the spot is approximate, so the marker is dimmed
    // (it turns solid when the player comes back to it under a lock, or when the first lock arrives)
    property bool approx: false
    property real areaPx: 0        // basement: the area's radius on screen (px, already clamped)
    property real hair: 1          // basement: its rim is one device pixel
    property bool small: false     // basement: no word, the glyph only
    readonly property bool isArea: kind === "basement"
    readonly property bool stood: discState === "stood"
    readonly property real stoodDim: 0.55
    // the basement IS the approximate form (an area): its soft fill and rim say so, its label stays legible
    opacity: approx && !isArea ? 0.5 : 1.0
    width: 0
    height: 0

    // ---------------------------------------------------------------- basement (an area, never a point)
    Item {
        id: base
        visible: dm.isArea
        readonly property real r: Math.max(dm.areaPx, 10 * dm.k)
        Shape {
            x: -base.r; y: -base.r
            width: 2 * base.r; height: 2 * base.r
            ShapePath {
                fillColor: theme.basementFill
                strokeColor: theme.basementEdge
                strokeWidth: dm.hair
                strokeStyle: ShapePath.DashLine
                dashPattern: [1, 2.5]
                PathAngleArc {
                    centerX: base.r; centerY: base.r
                    radiusX: base.r - dm.hair / 2; radiusY: base.r - dm.hair / 2
                    startAngle: 0; sweepAngle: 360
                }
            }
        }
        // stairs glyph + word on a quiet dark backing, like the map's other words
        Rectangle {
            id: baseTag
            objectName: "basementLabel"
            readonly property bool worded: !dm.small && 2 * base.r >= baseRow.wordW + 16 * dm.k
            readonly property int pad: Math.round(4 * dm.k)
            width: 2 * Math.round((baseRow.width + 2 * pad) / 2)
            height: 2 * Math.round(9 * dm.k)
            x: -width / 2; y: Math.round(-base.r - height / 2)
            radius: Math.min(4 * dm.k, height / 2)
            color: theme.mapLabelBackQuiet
            Row {
                id: baseRow
                readonly property real wordW: glyph.width + spacing + word.implicitWidth
                x: baseTag.pad
                anchors.verticalCenter: parent.verticalCenter
                spacing: Math.round(4 * dm.k)
                PlaceGlyph { id: glyph; kind: "basement"; g: Math.round(10 * dm.k); anchors.verticalCenter: parent.verticalCenter }
                Text {
                    id: word
                    visible: baseTag.worded
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Basement"
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: Math.max(10, Math.round(10 * dm.k))
                }
            }
        }
    }

    // ---------------------------------------------------------------- vault spot / dropped pallet
    PlaceGlyph {
        visible: dm.kind === "vault" || dm.kind === "pallet"
        kind: dm.kind
        g: dm.kind === "pallet" ? 2 * Math.round(5 * dm.k) : 2 * Math.round(4 * dm.k)
        x: -width / 2; y: -height / 2
    }

    // ---------------------------------------------------------------- generator
    Item {
        visible: dm.kind === "generator"
        readonly property real s: 12 * dm.k        // the diamond, as a map generator
        readonly property real o: 20 * dm.k        // the "yours" keyline around it
        readonly property color fill: dm.discState === "completed" ? theme.genDone : theme.gen
        id: gen
        Shape {
            x: -gen.o / 2; y: -gen.o / 2
            width: gen.o; height: gen.o
            preferredRendererType: Shape.CurveRenderer
            // dark keyline under the white one: readable over bright scenes behind the glass
            ShapePath {
                strokeWidth: 3.5 * dm.k
                strokeColor: theme.onLight
                fillColor: "transparent"
                joinStyle: ShapePath.MiterJoin
                startX: gen.o / 2; startY: 1
                PathLine { x: gen.o - 1; y: gen.o / 2 }
                PathLine { x: gen.o / 2; y: gen.o - 1 }
                PathLine { x: 1; y: gen.o / 2 }
                PathLine { x: gen.o / 2; y: 1 }
            }
            ShapePath {
                strokeWidth: 1.5 * dm.k
                strokeColor: theme.player
                fillColor: "transparent"
                joinStyle: ShapePath.MiterJoin
                startX: gen.o / 2; startY: 1
                PathLine { x: gen.o - 1; y: gen.o / 2 }
                PathLine { x: gen.o / 2; y: gen.o - 1 }
                PathLine { x: 1; y: gen.o / 2 }
                PathLine { x: gen.o / 2; y: 1 }
            }
        }
        Shape {
            x: -gen.s / 2; y: -gen.s / 2
            width: gen.s; height: gen.s
            opacity: dm.stood ? dm.stoodDim : 1.0
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                readonly property bool hollow: dm.discState === "seen"
                strokeWidth: hollow ? 1.5 * dm.k : 1
                strokeColor: hollow ? gen.fill : Qt.darker(gen.fill, 1.7)
                fillColor: hollow ? theme.onLight : gen.fill
                joinStyle: ShapePath.MiterJoin
                startX: gen.s / 2; startY: 0.75
                PathLine { x: gen.s - 0.75; y: gen.s / 2 }
                PathLine { x: gen.s / 2; y: gen.s - 0.75 }
                PathLine { x: 0.75; y: gen.s / 2 }
                PathLine { x: gen.s / 2; y: 0.75 }
            }
            ShapePath {
                strokeColor: dm.discState === "completed" ? theme.white : "transparent"
                strokeWidth: 1.6 * dm.k
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                startX: gen.s * 0.31; startY: gen.s * 0.52
                PathLine { x: gen.s * 0.45; y: gen.s * 0.66 }
                PathLine { x: gen.s * 0.71; y: gen.s * 0.37 }
            }
        }
    }

    // ---------------------------------------------------------------- exit gate (remembered)
    Item {
        id: gate
        visible: dm.kind === "exit_gate"
        readonly property bool big: dm.powered
        readonly property int longSide: Math.round((big ? 30 : 24) * dm.k)
        readonly property int shortSide: Math.round((big ? 18 : 14) * dm.k)
        readonly property int bw: dm.vertical ? shortSide : longSide
        readonly property int bh: dm.vertical ? longSide : shortSide
        Rectangle {
            id: gateRing
            visible: gate.big
            anchors.centerIn: parent
            width: gate.longSide + Math.round(16 * dm.k); height: width; radius: width / 2
            color: "transparent"
            border.color: theme.gate
            border.width: 2 * dm.k
            opacity: 0.9
            SequentialAnimation on opacity {
                running: gateRing.visible && !dm.calm
                onStopped: gateRing.opacity = 0.9
                loops: 3  // nothing animates while nothing changes: a change pulses 3 times, then a still mark
                NumberAnimation { to: 0.3; duration: 1400; easing.type: Easing.InOutSine }
                NumberAnimation { to: 0.9; duration: 1400; easing.type: Easing.InOutSine }
            }
        }
        Rectangle {
            x: -Math.round(gate.bw / 2); y: -Math.round(gate.bh / 2)
            width: gate.bw; height: gate.bh
            radius: Math.round(4 * dm.k)
            color: theme.onLight
            border.color: theme.gate
            border.width: Math.round(1.5 * dm.k * 2) / 2
            Rectangle {
                anchors.centerIn: parent
                opacity: dm.stood ? dm.stoodDim : 1.0
                width: dm.vertical ? Math.round(4 * dm.k) : Math.round(parent.width * 0.62)
                height: dm.vertical ? Math.round(parent.height * 0.62) : Math.round(4 * dm.k)
                radius: Math.round(2 * dm.k)
                color: theme.gate
            }
        }
    }

    // ---------------------------------------------------------------- chest / totem / hook (quiet)
    Shape {
        visible: dm.kind === "chest" || dm.kind === "totem" || dm.kind === "hook"
        readonly property real z8: 8 * dm.k
        id: minor
        x: -minor.z8 / 2; y: -minor.z8 / 2
        width: minor.z8; height: minor.z8
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeWidth: 3 * dm.k
            strokeColor: theme.onLight
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            joinStyle: ShapePath.MiterJoin
            PathSvg { path: dm.kind === "chest" ? "M 0.75 0.75 L 7.25 0.75 L 7.25 7.25 L 0.75 7.25 Z"
                          : dm.kind === "totem" ? "M 4 0.5 L 7.5 7.25 L 0.5 7.25 Z"
                          : "M 0.75 1 L 7.25 1 M 4 1 L 4 7.5" }
            scale: Qt.size(dm.k, dm.k)
        }
        ShapePath {
            strokeWidth: 1.25 * dm.k
            strokeColor: theme.minor
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            joinStyle: ShapePath.MiterJoin
            PathSvg { path: dm.kind === "chest" ? "M 0.75 0.75 L 7.25 0.75 L 7.25 7.25 L 0.75 7.25 Z"
                          : dm.kind === "totem" ? "M 4 0.5 L 7.5 7.25 L 0.5 7.25 Z"
                          : "M 0.75 1 L 7.25 1 M 4 1 L 4 7.5" }
            scale: Qt.size(dm.k, dm.k)
        }
    }
}
