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
    readonly property real chrome: bodyTop + frame.y + 20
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

    Rectangle {
        id: frame
        objectName: "scanFrame"
        visible: sc.big
        y: sc.big ? Math.max(0, sc.actionsReach + 6) : Math.max(line.height + 10, sc.actionsReach + 8)
        width: parent.width
        height: sc.big ? sc.viewH : 0
        color: theme.bg
        border.color: theme.hairline
        border.width: 1
        radius: 4
        clip: true

        readonly property bool showing: visible && sc.visible && Window.window !== null
                                        && Window.window.visibility !== Window.Minimized
                                        && Window.window.visibility !== Window.Hidden
        function report() {
            const dpr = Window.window ? Window.window.devicePixelRatio : 1
            bridge.setScanShown(showing, Math.round(img.width * dpr), Math.round(img.height * dpr))
        }
        onShowingChanged: report()
        onWidthChanged: report()
        onHeightChanged: report()
        Component.onCompleted: report()
        Component.onDestruction: bridge.setScanShown(false, 0, 0)

        Image {
            id: img
            objectName: "scanImage"
            anchors.fill: parent
            anchors.margins: 1
            visible: sc.drawn
            cache: false
            asynchronous: false
            smooth: true             // drawn at the device size up to 640 x 400 (CPU budget), scaled by Qt above that
            fillMode: Image.Stretch
            source: sc.drawn ? "image://scan/" + sc.sv.seq : ""
        }
        PlayerMarker {
            objectName: "scanPlayer"
            visible: sc.drawn
            x: Math.round(img.x + img.width * (sc.sv.px || 0.5))
            y: Math.round(img.y + img.height * (sc.sv.py || 0.75))
            heading: 0
            squash: 0.56
            poseStatus: "locked"
            dot: 12; darkRing: 2; coneR: 30
            coneColor: theme.playerConeStrong
        }
        Text {
            anchors.centerIn: parent
            visible: !sc.drawn
            width: parent.width - 40
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 13
            text: "Nothing to show yet: the view starts when the trial picture is yours."
        }
    }
}
