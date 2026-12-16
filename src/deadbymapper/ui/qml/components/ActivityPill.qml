import QtQuick

// What the app is doing right now (bridge.activity), top right on every dashboard page: a glyph, a title
// and one line. The state is in the words and in the SHAPE of the glyph, the colour only repeats it:
//   live_learning  red dot in a ring (recording)      live      solid green dot
//   learning       three level bars, the top one breathing while it works
//   saving         the same bars                       problem   amber bar
//   ready          green ring                          idle/demo grey ring
// "busy" (do not close the window now) also gets a visible edge.
Rectangle {
    id: ap
    objectName: "activityPill"
    readonly property var a: bridge.activity || ({})
    readonly property string kind: a.kind || "idle"
    readonly property bool busy: a.busy === true
    readonly property bool working: kind === "learning" || kind === "saving"
    readonly property color ink: kind === "live_learning" ? theme.rec
                                : kind === "live" || kind === "ready" ? theme.ok
                                : kind === "problem" ? theme.warn
                                : working ? theme.player : theme.off

    // small window: one line (the title; the detail stays in the accessible name), and never wider than
    // `maxWidth` - the words elide instead of running under the page title
    property bool compact: false
    property real maxWidth: 10000
    // measured apart from the Text items: an eliding Text's implicitWidth follows its width (a binding loop)
    width: Math.min(2 * Math.ceil((44 + Math.max(titleM.advanceWidth, compact ? 0 : lineM.advanceWidth) + 14) / 2),
                    2 * Math.floor(maxWidth / 2))
    TextMetrics { id: titleM; text: ap.a.title || ""; font.family: theme.font; font.pixelSize: 13; font.weight: Font.DemiBold }
    TextMetrics { id: lineM; text: ap.a.detail || ""; font.family: theme.font; font.pixelSize: 11 }
    height: compact ? 32 : 44
    radius: theme.radiusSmall
    color: busy ? theme.surface2 : "transparent"
    border.width: 1
    border.color: busy ? theme.hairlineStrong : theme.hairline
    Accessible.role: Accessible.StaticText
    Accessible.name: (a.title || "") + ". " + (a.detail || "")

    Item {
        id: glyph
        x: 14; y: (ap.height - 16) / 2
        width: 16; height: 16
        Rectangle {  // ring
            visible: !ap.working && ap.kind !== "live" && ap.kind !== "problem"
            anchors.fill: parent
            radius: 8
            color: "transparent"
            border.width: 2
            border.color: ap.ink
        }
        Rectangle {  // dot
            visible: ap.kind === "live_learning" || ap.kind === "live"
            anchors.centerIn: parent
            width: ap.kind === "live" ? 12 : 8; height: width; radius: width / 2
            color: ap.ink
        }
        Rectangle {  // bar
            visible: ap.kind === "problem"
            x: 6; width: 4; height: 16; radius: 2
            color: ap.ink
        }
        Repeater {  // three rising bars, the Learning icon of the rail
            model: 3
            Rectangle {
                id: bar
                visible: ap.working
                x: index * 6; width: 4; height: 6 + index * 5; y: 16 - height; radius: 1
                color: ap.ink
                SequentialAnimation on opacity {
                    running: ap.working && index === 2 && ap.visible
                    loops: 3  // nothing animates while nothing changes: a change pulses 3 times, then a still mark
                    onRunningChanged: if (!running) bar.opacity = 1
                    NumberAnimation { to: 0.25; duration: 900; easing.type: Easing.InOutSine }
                    NumberAnimation { to: 1.0; duration: 900; easing.type: Easing.InOutSine }
                }
            }
        }
    }
    Text {
        id: titleTxt
        objectName: "activityTitle"
        x: 44; y: ap.compact ? 7 : 5; height: 18
        width: ap.width - x - 14
        elide: Text.ElideRight
        verticalAlignment: Text.AlignVCenter
        text: ap.a.title || ""
        color: theme.text
        font.family: theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
    }
    Text {
        id: lineTxt
        objectName: "activityLine"
        visible: !ap.compact
        x: 44; y: 23; height: 16
        width: ap.width - x - 14
        elide: Text.ElideRight
        verticalAlignment: Text.AlignVCenter
        text: ap.a.detail || ""
        color: theme.textDim
        font.family: theme.font; font.pixelSize: 11
    }
}
