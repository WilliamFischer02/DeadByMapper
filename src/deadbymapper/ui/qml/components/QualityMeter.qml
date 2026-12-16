import QtQuick

// How good the position is (bridge.quality, ui/quality.py): three bars of rising height, filled up to the
// level (0 none, 1 low, 2 medium, 3 high) - the count and the shape carry it, the colour only repeats it
// (muted / amber / blue / the player's colour for a lock). Empty bars stay as dim filled bars, so "none"
// still reads as a meter, not as a missing icon (1 px outlines on 3 px bars read as a "0" at size S).
// Pixel-snapped: whole-pixel boxes.
Item {
    id: qm
    property int level: 0
    property real k: 1.0
    readonly property int barW: Math.max(3, Math.round(3 * k))
    readonly property int gapW: Math.max(2, Math.round(2 * k))
    readonly property color ink: level >= 3 ? theme.player : level === 2 ? theme.gate : level === 1 ? theme.warn : theme.textMute
    implicitWidth: 3 * barW + 2 * gapW
    implicitHeight: Math.max(8, Math.round(10 * k))
    Accessible.role: Accessible.Indicator
    Accessible.name: "Position quality: " + ["none", "low", "medium", "high"][Math.max(0, Math.min(3, level))]

    Repeater {
        model: 3
        Rectangle {
            readonly property bool on: index < qm.level
            x: index * (qm.barW + qm.gapW)
            height: Math.round(qm.height * (index + 1) / 3)
            y: qm.height - height
            width: qm.barW
            color: on ? qm.ink : theme.hairlineStrong
        }
    }
}
