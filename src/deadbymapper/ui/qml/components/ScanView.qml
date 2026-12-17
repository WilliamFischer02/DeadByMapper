import QtQuick

// The live scan as the page (in a trial, switch on): the drawing fills the item; the switch and one honest caption sit
// over its top edge (docs/UI_DESIGN.md "Live scan").
Item {
    id: sv0
    objectName: "scanView"
    readonly property var sv: bridge.scanView
    readonly property bool drawn: sv.state === "live" && (sv.seq || 0) > 0
    Rectangle {
        id: frame
        objectName: "scanFrame"
        anchors.fill: parent
        color: theme.bg
        border.color: theme.hairline
        border.width: 1
        radius: 4
        clip: true

        readonly property bool showing: visible && sv0.visible && Window.window !== null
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
            visible: sv0.drawn
            cache: false
            asynchronous: false
            smooth: true             // drawn at the device size up to 640 x 400 (CPU budget), scaled by Qt above that
            fillMode: Image.Stretch
            source: sv0.drawn ? "image://scan/" + sv0.sv.seq : ""
        }
        PlayerMarker {
            objectName: "scanPlayer"
            visible: sv0.drawn
            x: Math.round(img.x + img.width * (sv0.sv.px || 0.5))
            y: Math.round(img.y + img.height * (sv0.sv.py || 0.75))
            heading: 0
            squash: 0.56
            poseStatus: "locked"
            dot: 12; darkRing: 2; coneR: 30
            coneColor: theme.playerConeStrong
        }
        Text {
            anchors.centerIn: parent
            visible: !sv0.drawn
            width: parent.width - 40
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 13
            text: "Nothing to show yet: the view starts when the trial picture is yours."
        }
    }
    Rectangle {
        anchors { left: parent.left; top: parent.top; margins: 8 }
        width: cap.implicitWidth + 20; height: 26; radius: 13
        color: theme.surface
        border.color: theme.hairline
        Text {
            id: cap
            anchors.centerIn: parent
            text: "LIVE SCAN · your camera on a flat floor: a picture, not a measured map"
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 11
        }
    }
    SegmentedSwitch {
        objectName: "scanSwitchBig"
        anchors { right: parent.right; top: parent.top; margins: 8 }
        options: ["Off", "On"]
        segW: 44
        accessibleName: "Live scan"
        current: 1
        onPicked: (i) => bridge.setScanView(i === 1 ? "on" : "off")
    }
}
