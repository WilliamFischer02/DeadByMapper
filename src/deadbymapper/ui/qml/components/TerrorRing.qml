import QtQuick
import QtQuick.Shapes

// Killer distance band from the terror radius: an annulus around YOU (the heartbeat is
// non-directional, so we show 'somewhere in this ring', never a fake direction).
// It contracts as the heartbeat swells and pulses in time with the detected bpm.
// `squash` < 1: the 3-D map's tilted ground - the rings are ellipses (the same metres across, `squash` as high);
// the band is the flat ring squashed (a fill), the edges stay crisp strokes.
Item {
    id: tr
    property real innerPx: 0
    property real outerPx: 0
    property real bpm: 0
    property bool chase: false
    property real squash: 1
    width: 0
    height: 0

    Behavior on innerPx { NumberAnimation { duration: 380; easing.type: Easing.OutCubic } }
    Behavior on outerPx { NumberAnimation { duration: 380; easing.type: Easing.OutCubic } }

    Item {
        opacity: tr.beatO
        transform: Scale { yScale: tr.squash }
        Rectangle {
            id: band
            width: 2 * tr.outerPx; height: width
            x: -tr.outerPx; y: -tr.outerPx
            radius: tr.outerPx
            color: tr.innerPx < 1 ? (tr.chase ? theme.dangerFillChase : theme.dangerFill) : "transparent"
            border.width: tr.innerPx < 1 ? 0 : Math.max(1, tr.outerPx - tr.innerPx)
            border.color: tr.chase ? theme.dangerFillChase : theme.dangerFill
        }
    }
    Shape {
        opacity: tr.beatO
        ShapePath {
            fillColor: "transparent"
            strokeColor: theme.dangerEdge
            strokeWidth: 1.5
            PathAngleArc {
                radiusX: Math.max(0, tr.outerPx - 0.75); radiusY: Math.max(0, tr.outerPx * tr.squash - 0.75)
                startAngle: 0; sweepAngle: 360
            }
        }
        ShapePath {
            fillColor: "transparent"
            strokeColor: tr.innerPx >= 1 ? theme.dangerInner : "transparent"
            strokeWidth: 1
            PathAngleArc {
                radiusX: Math.max(0, tr.innerPx - 0.5); radiusY: Math.max(0, tr.innerPx * tr.squash - 0.5)
                startAngle: 0; sweepAngle: 360
            }
        }
    }

    // the beat: bridge.heartBeat (10 Hz steps inside the bridge's refresh), from 1.0 down to 0.55 here
    // (on the parts, so a caller's own opacity on the ring still applies)
    readonly property real beatO: visible && bpm > 0 ? 1.0 - (1.0 - Number(bridge.heartBeat || 1)) * (0.45 / 0.55) : 1.0
}
