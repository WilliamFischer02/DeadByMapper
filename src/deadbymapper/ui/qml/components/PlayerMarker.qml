import QtQuick
import QtQuick.Shapes

// "Where am I?" - the highest-contrast element, always on top.
// Uncertainty is shown SPATIALLY (halo radius = sigma), never as a number.
// `squash` < 1: the 3-D map's tilted ground - the halo and the heading cone lie ON the ground (squashed like it,
// the cone turned first, then squashed); the dot is an icon and stays round.
Item {
    id: p
    property real heading: -1      // deg, 0 = map up, clockwise; -1 = unknown (no cone)
    property real sigmaPx: 0
    property real squash: 1
    property string poseStatus: "no_map"
    // "around you" makes the player the strongest mark: a bigger dot in a dark ring and a longer, brighter cone
    property real dot: 12
    property real darkRing: 0
    property real coneR: 30
    property color coneColor: theme.playerCone
    readonly property bool locked: poseStatus === "locked"
    readonly property real haloR: Math.max(10, Math.min(sigmaPx * 1.4, 90))
    width: 0
    height: 0

    // uncertainty halo (radial gradient - a soft *field*, edges stay crisp because the marker is crisp)
    Shape {
        x: -p.haloR; y: -p.haloR
        width: 2 * p.haloR; height: 2 * p.haloR
        visible: !p.locked || p.sigmaPx > 6
        transform: Scale { origin.x: p.haloR; origin.y: p.haloR; yScale: p.squash }
        ShapePath {
            strokeColor: "transparent"
            fillGradient: RadialGradient {
                centerX: p.haloR; centerY: p.haloR; centerRadius: p.haloR
                focalX: p.haloR; focalY: p.haloR
                GradientStop { position: 0.0; color: theme.playerHalo }
                GradientStop { position: 1.0; color: theme.playerClear }
            }
            PathAngleArc {
                centerX: p.haloR; centerY: p.haloR
                radiusX: p.haloR; radiusY: p.haloR
                startAngle: 0; sweepAngle: 360
            }
        }
    }

    // heading cone (where the camera looks)
    Item {
        transform: Scale { yScale: p.squash }
        Item {
            visible: p.heading >= 0
            rotation: p.heading
            Behavior on rotation { RotationAnimation { duration: 90; direction: RotationAnimation.Shortest } }
            Shape {
                id: cone
                readonly property real rr: p.coneR
                readonly property real hw: Math.ceil(rr * Math.sin(Math.PI * 30 / 180))
                x: -hw; y: -rr
                width: 2 * hw; height: rr
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: "transparent"
                    fillGradient: LinearGradient {
                        x1: cone.hw; y1: cone.rr; x2: cone.hw; y2: 0
                        GradientStop { position: 0.0; color: p.coneColor }
                        GradientStop { position: 1.0; color: theme.playerClear }
                    }
                    startX: cone.hw; startY: cone.rr
                    PathLine { x: cone.hw - cone.rr * Math.sin(Math.PI * 30 / 180); y: cone.rr - cone.rr * Math.cos(Math.PI * 30 / 180) }
                    PathArc {
                        x: cone.hw + cone.rr * Math.sin(Math.PI * 30 / 180); y: cone.rr - cone.rr * Math.cos(Math.PI * 30 / 180)
                        radiusX: cone.rr; radiusY: cone.rr
                    }
                    PathLine { x: cone.hw; y: cone.rr }
                }
            }
        }
    }

    // the dot (and, around you, a dark ring that lifts it off any ground)
    Rectangle {
        visible: p.darkRing > 0
        width: p.dot + 2 * p.darkRing; height: width; radius: width / 2
        x: -width / 2; y: -height / 2
        color: theme.onLight
    }
    Rectangle {
        width: p.dot; height: p.dot; radius: p.dot / 2
        x: -p.dot / 2; y: -p.dot / 2
        color: theme.player
        border.color: theme.onLight
        border.width: 2
    }
}
