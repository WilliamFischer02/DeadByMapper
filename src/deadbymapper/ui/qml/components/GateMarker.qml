import QtQuick

// Exit gate: BAR lying along the map edge (shape-coded). candidate = faint, found = solid,
// powered = solid + breathing ring (go there now), open = solid + steady ring.
// The dark outline keeps the bar readable over bright game scenes behind the see-through pane.
Item {
    id: gt
    property string gateState: "candidate"
    property real facing: -1
    property real len: 15
    property bool calm: false  // post-match: no motion, the trial is over
    readonly property bool vertical: facing === 90 || facing === 270
    readonly property bool known: gateState !== "candidate"
    readonly property bool powered: gateState === "powered"
    width: 0
    height: 0

    Rectangle {
        id: ring
        visible: gt.powered || gt.gateState === "open"
        anchors.centerIn: parent
        width: gt.len + 12; height: width; radius: width / 2
        color: "transparent"
        border.color: theme.gate
        border.width: 1.5
        opacity: 0.9
        SequentialAnimation on opacity {
            running: gt.powered && !gt.calm
            onStopped: ring.opacity = 0.9
            loops: 3  // nothing animates while nothing changes: a change pulses 3 times, then a still mark
            NumberAnimation { to: 0.3; duration: 1400; easing.type: Easing.InOutSine }
            NumberAnimation { to: 0.9; duration: 1400; easing.type: Easing.InOutSine }
        }
    }
    Rectangle {
        width: gt.vertical ? 5 : gt.len
        height: gt.vertical ? gt.len : 5
        x: -Math.round(width / 2)
        y: -Math.round(height / 2)
        radius: 2
        color: gt.known ? theme.gate : theme.gateCandidate
        border.width: 1
        border.color: gt.known ? theme.onLight : theme.gateCandidate
    }
}
