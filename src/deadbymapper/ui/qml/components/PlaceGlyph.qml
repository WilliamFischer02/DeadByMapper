import QtQuick
import QtQuick.Shapes

// What the player did at a place, as one small vector glyph - the same drawing on the pane's map, in its
// "noted" tally, in legends and on the Routes page's timeline (shape first, colour second):
//   pallet    a board LYING FLAT: a low, wide slab of three planks, `pallet` yellow with a dark keyline.
//             Wide and low with plank lines, so it is neither the generator's diamond nor the gate's thin
//             plain bar (which only ever lies on the map's edge).
//   vault     the hop over an obstacle: an open arc over a short post, `minor` grey, thin. A vault is a
//             window OR a fallen pallet - nobody knows which - so it never looks like the pallet.
//   basement  steps going DOWN to the right, `minor` grey (the floor-change key's steps go up).
// `g` = the glyph box (width; the pallet is lower than wide). Pixel-snapped boxes, vector strokes, no art.
Item {
    id: pg
    property string kind: "pallet"
    property real g: 10
    width: g
    height: g

    // ---------------------------------------------------------------- pallet: a board lying flat
    Rectangle {
        id: board
        visible: pg.kind === "pallet"
        readonly property int bw: Math.max(8, 2 * Math.round(pg.g / 2))
        readonly property int bh: Math.max(5, 2 * Math.round(pg.g * 0.3))
        width: bw
        height: bh
        x: Math.round((pg.width - bw) / 2)
        y: Math.round((pg.height - bh) / 2)
        color: theme.pallet
        border.color: theme.onLight
        border.width: 1
        // two plank joints: three planks side by side (2 / 2 / 2 px at 10, 3 / 2 / 3 at 12)
        readonly property int plank: Math.round((bw - 4) / 3)
        Rectangle { x: 1 + board.plank; y: 1; width: 1; height: board.bh - 2; color: theme.onLight }
        Rectangle { x: board.bw - 2 - board.plank; y: 1; width: 1; height: board.bh - 2; color: theme.onLight }
    }

    // ---------------------------------------------------------------- vault: an arc over a post
    Shape {
        visible: pg.kind === "vault"
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        readonly property real r: pg.g / 2 - 1
        readonly property real cy: pg.g * 0.8
        id: hop
        // dark keyline under it: readable over bright scenes behind the glass
        ShapePath {
            strokeColor: theme.onLight
            strokeWidth: Math.max(2.25, pg.g * 0.28)
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            PathAngleArc { centerX: pg.g / 2; centerY: hop.cy; radiusX: hop.r; radiusY: hop.r * 0.9; startAngle: 180; sweepAngle: 180 }
        }
        ShapePath {
            strokeColor: theme.onLight
            strokeWidth: Math.max(2.25, pg.g * 0.28)
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            startX: pg.g / 2; startY: pg.g - 0.5
            PathLine { x: pg.g / 2; y: hop.cy - hop.r * 0.35 }
        }
        ShapePath {
            strokeColor: theme.minor
            strokeWidth: Math.max(1.25, pg.g * 0.14)
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            PathAngleArc { centerX: pg.g / 2; centerY: hop.cy; radiusX: hop.r; radiusY: hop.r * 0.9; startAngle: 180; sweepAngle: 180 }
        }
        ShapePath {
            strokeColor: theme.minor
            strokeWidth: Math.max(1.25, pg.g * 0.14)
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            startX: pg.g / 2; startY: pg.g - 0.5
            PathLine { x: pg.g / 2; y: hop.cy - hop.r * 0.35 }
        }
    }

    // ---------------------------------------------------------------- basement: steps going down
    Shape {
        visible: pg.kind === "basement"
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {  // dark keyline under the steps (reads on a light track or scene)
            strokeColor: theme.onLight
            strokeWidth: Math.max(1.5, pg.g * 0.13) + 1.5
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            joinStyle: ShapePath.MiterJoin
            startX: 0.5; startY: pg.g * 0.2
            PathLine { x: pg.g / 3; y: pg.g * 0.2 }
            PathLine { x: pg.g / 3; y: pg.g * 0.5 }
            PathLine { x: pg.g * 2 / 3; y: pg.g * 0.5 }
            PathLine { x: pg.g * 2 / 3; y: pg.g * 0.8 }
            PathLine { x: pg.g - 0.5; y: pg.g * 0.8 }
        }
        ShapePath {
            strokeColor: theme.minor
            strokeWidth: Math.max(1.5, pg.g * 0.13)
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            joinStyle: ShapePath.MiterJoin
            startX: 0.5; startY: pg.g * 0.2
            PathLine { x: pg.g / 3; y: pg.g * 0.2 }
            PathLine { x: pg.g / 3; y: pg.g * 0.5 }
            PathLine { x: pg.g * 2 / 3; y: pg.g * 0.5 }
            PathLine { x: pg.g * 2 / 3; y: pg.g * 0.8 }
            PathLine { x: pg.g - 0.5; y: pg.g * 0.8 }
        }
    }
}
