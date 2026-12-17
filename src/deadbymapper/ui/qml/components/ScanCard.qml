import QtQuick

// Live scan (docs/UI_DESIGN.md "Live scan"): the player's OWN game picture laid onto a flat floor around a small
// figure of them, seen from behind and above, heading up (ui/scan/, perception/scan_ground.py). Memory only.
// Compact (one line + the switch) outside a trial or when switched off; in a trial it takes `viewH`.
Card {
    id: sc
    objectName: "scanCard"
    property real viewH: 260
    readonly property var sv: bridge.scanView
    readonly property bool on: bridge.scanSwitch === "on"
    readonly property bool inTrial: bridge.mode === "match"
    readonly property bool big: on && inTrial
    readonly property bool drawn: sv.state === "live" && (sv.seq || 0) > 0
    // everything of the card that is not the view (LivePage gives the view the rest of the height)
    eyebrow: "Live scan"
    title: !on ? "Switched off" : !inTrial ? "Shows in a trial" : drawn ? "Your camera on a flat floor: a picture, not a measured map" : "Waiting for your camera"
    pipColor: drawn ? theme.ok : "transparent"
    minTitleW: 170
    height: naturalHeight
    actions: [
        SegmentedSwitch {
            objectName: "scanSwitch"
            options: ["Off", "On"]
            segW: 52
            accessibleName: "Live scan"
            current: sc.on ? 1 : 0
            onPicked: (i) => bridge.setScanView(i === 1 ? "on" : "off")
        }
    ]

    Text {
        id: line
        width: parent.width - (sc.actionsReach > 0 ? sc.actionsWidth : 0)
        visible: !sc.big
        height: sc.big ? 0 : implicitHeight
        wrapMode: Text.WordWrap
        maximumLineCount: 2
        elide: Text.ElideRight
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 13
        text: !sc.on ? "Turn it on to see your own picture laid onto the ground around you during a trial."
            : !sc.inTrial ? "In a trial your camera's picture is laid onto the ground around you. Nothing is stored."
            : sc.drawn ? "What your camera sees, laid on a flat floor. A picture, not a measured map."
            : "Shows while the camera is yours (not while downed, carried or hooked)."
    }
}
