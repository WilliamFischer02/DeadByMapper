import QtQuick

// Two-way mode switch (e.g. Normal | Learn). The selected segment is filled; both carry words, so
// the state never depends on colour. Keyboard: Tab focuses it, Left/Right or Space flips it.
FocusScope {
    id: sw
    property var options: ["Off", "On"]
    property int current: 0
    property string accessibleName: ""
    signal picked(int index)
    property int segW: 64
    width: segW * options.length + 4
    height: 32
    activeFocusOnTab: true

    Accessible.role: Accessible.PageTabList
    Accessible.name: sw.accessibleName

    Keys.onLeftPressed: if (sw.current > 0) sw.picked(sw.current - 1)
    Keys.onRightPressed: if (sw.current < sw.options.length - 1) sw.picked(sw.current + 1)
    Keys.onSpacePressed: sw.picked((sw.current + 1) % sw.options.length)

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: theme.field
        border.width: 1
        border.color: sw.activeFocus ? theme.focusRing : theme.hairlineStrong
    }
    Rectangle {
        id: thumb
        visible: sw.current >= 0  // -1: none of the options (e.g. a value set in the file by hand)
        x: 2 + Math.max(0, sw.current) * sw.segW
        y: 2
        width: sw.segW; height: sw.height - 4
        radius: theme.radiusSmall - 2
        color: theme.player
        Behavior on x { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }
    }
    Repeater {
        model: sw.options
        Item {
            x: 2 + index * sw.segW
            y: 2
            width: sw.segW; height: sw.height - 4
            Rectangle {
                anchors.fill: parent
                radius: theme.radiusSmall - 2
                color: index !== sw.current && ma.containsMouse ? theme.surfaceHover : "transparent"
                Behavior on color { ColorAnimation { duration: 150 } }
            }
            Text {
                anchors.fill: parent
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                text: modelData
                color: index === sw.current ? theme.onLight : theme.textDim
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
                Behavior on color { ColorAnimation { duration: 150 } }
            }
            MouseArea {
                id: ma
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: { sw.forceActiveFocus(); if (index !== sw.current) sw.picked(index) }
            }
        }
    }
}
