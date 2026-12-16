import QtQuick
import QtQuick.Shapes

// "You are somewhere in here" - one region of an AREA display (the position is not known well enough
// for a dot). A soft disc that fades out to its edge plus a dashed hairline ring: a field, never a
// point. No dot, no heading cone - nothing in it may look like a LOCKED position.
// Centred on (x, y); `r` in pixels (already clamped by the canvas); `strength` 0..1 (the region's mass
// against the heaviest one) sets how present it is. `squash` < 1: the 3-D map's tilted ground - the region is an
// ellipse r wide and r x squash high (the same metres), its rim still a crisp hairline.
Item {
    id: rm
    property real r: 20
    property real squash: 1
    readonly property real ry: r * squash
    property real strength: 1
    property real hair: 1
    width: 0
    height: 0
    opacity: 0.35 + 0.65 * Math.max(0, Math.min(1, strength))

    Shape {
        x: -rm.r; y: -rm.r
        width: 2 * rm.r; height: 2 * rm.r
        // the soft fill is a circle squashed onto the ground (a fill has no edge to blur)
        transform: Scale { origin.x: rm.r; origin.y: rm.r; yScale: rm.squash }
        ShapePath {
            strokeColor: "transparent"
            fillGradient: RadialGradient {
                centerX: rm.r; centerY: rm.r; centerRadius: rm.r
                focalX: rm.r; focalY: rm.r
                GradientStop { position: 0.0; color: theme.regionFill }
                GradientStop { position: 0.7; color: theme.regionFillEdge }
                GradientStop { position: 1.0; color: theme.playerClear }
            }
            PathAngleArc {
                centerX: rm.r; centerY: rm.r
                radiusX: rm.r; radiusY: rm.r
                startAngle: 0; sweepAngle: 360
            }
        }
    }
    Shape {
        x: -rm.r; y: -rm.ry
        width: 2 * rm.r; height: 2 * rm.ry
        ShapePath {
            fillColor: "transparent"
            strokeColor: theme.regionEdge
            strokeWidth: rm.hair
            strokeStyle: ShapePath.DashLine
            dashPattern: [3, 3]
            PathAngleArc {
                centerX: rm.r; centerY: rm.ry
                radiusX: rm.r - rm.hair / 2; radiusY: rm.ry - rm.hair / 2
                startAngle: 0; sweepAngle: 360
            }
        }
    }
}
