import QtQuick

// Manual trial start/stop - a FALLBACK: trials are detected from the screen by themselves. So in live
// mode the button is outlined (never the brightest thing on the card) and its caption says so.
//   idle      -> "Start trial", caption FALLBACK (the demo keeps it primary: it is the demo's restart)
//   in trial  -> "Stop trial", caption says how the trial began:
//                MANUAL (you pressed Start) or DETECTED (the app saw the match start).
// Laid out like a form field (label / control / caption) so it lines up with MapPicker.
Column {
    id: ctl
    readonly property bool inTrial: bridge.hud.inTrial === true
    readonly property bool manual: bridge.hud.trialManual === true
    readonly property bool filled: !ctl.inTrial && bridge.isDemo
    spacing: 4

    Text {
        height: 16
        verticalAlignment: Text.AlignVCenter
        text: "TRIAL"
        color: theme.textMute
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
        font.letterSpacing: 1.3
    }
    Rectangle {
        id: btn
        // Fixed width: the button does not jump when its label flips between Start and Stop.
        width: 112; height: 32; radius: theme.radiusSmall
        color: ctl.filled ? (ma.pressed ? theme.pressed : ma.containsMouse ? theme.white : theme.player)
                          : (ma.containsMouse ? theme.surfaceHover : "transparent")
        border.color: btn.activeFocus ? theme.focusRing : ctl.filled ? "transparent" : theme.hairlineStrong
        border.width: btn.activeFocus ? 2 : 1
        activeFocusOnTab: true
        Accessible.role: Accessible.Button
        Accessible.name: ctl.inTrial ? "Stop trial" : "Start trial by hand"
        Keys.onSpacePressed: ctl.inTrial ? bridge.stopTrial() : bridge.startTrial()
        Keys.onReturnPressed: ctl.inTrial ? bridge.stopTrial() : bridge.startTrial()
        Behavior on color { ColorAnimation { duration: 150 } }
        Text {
            anchors.fill: parent
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            text: ctl.inTrial ? "Stop trial" : "Start trial"
            color: ctl.filled ? theme.onLight : theme.text
            font.family: theme.font
            font.pixelSize: 13
            font.weight: Font.DemiBold
        }
        MouseArea {
            id: ma
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: ctl.inTrial ? bridge.stopTrial() : bridge.startTrial()
        }
    }
    Text {
        height: 16
        verticalAlignment: Text.AlignVCenter
        text: ctl.inTrial ? (ctl.manual ? "MANUAL" : "DETECTED") : bridge.isDemo ? "" : "FALLBACK"
        color: ctl.manual ? theme.textDim : theme.textMute
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
        font.letterSpacing: 1.3
    }
}
