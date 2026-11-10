import QtQuick

// "How close is the killer?" without a position fix: three segments under the pane header.
// Lit segments = heartbeat tier (1 = outer third of the terror radius ... 3 = inner third), so the
// COUNT carries the meaning, not just the red. Lit segments beat at the measured bpm; a chase is
// all three, solid (no beat). Hidden while the heartbeat is silent (calm by default).
// Non-directional by construction (docs/FAIR_PLAY.md: band only, never a direction).
// While the heartbeat model is NOT calibrated to distance (`calibrated: false`), the tier is only a
// loudness ordering: the meter then shows ONE state - a single full-width bar meaning "inside the
// terror radius" - instead of three steps that would read as distance thirds.
Item {
    id: tm
    property bool active: false
    property int tier: 0
    property bool chase: false
    property real bpm: 0
    property bool calibrated: false   // fail safe: presence only unless told otherwise
    readonly property int lit: chase || !calibrated ? 3 : Math.max(0, Math.min(3, tier))
    readonly property int gap: calibrated || chase ? 4 : 0   // uncalibrated: one continuous bar
    readonly property int segW: Math.floor((width - 2 * gap) / 3)
    property real beat: 1.0
    height: 4
    visible: active && lit > 0

    Repeater {
        model: 3
        Rectangle {
            x: index * (tm.segW + tm.gap)
            width: index === 2 ? tm.width - x : tm.segW
            height: tm.height
            radius: tm.gap > 0 ? 2 : 0
            color: index < tm.lit ? theme.danger : theme.meterTrack
            opacity: index < tm.lit ? tm.beat : 1.0
        }
    }

    SequentialAnimation on beat {
        running: tm.visible && !tm.chase && tm.bpm > 0
        loops: Animation.Infinite
        NumberAnimation { to: 1.0; duration: 110 }
        NumberAnimation { to: 0.45; duration: Math.max(220, 60000 / Math.max(tm.bpm, 30) - 110); easing.type: Easing.OutCubic }
        onStopped: tm.beat = 1.0
    }
}
