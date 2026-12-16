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
    // A segment is never narrower than its word (+ 12 px): `segW` is a minimum. `fit` > 0 (a small window
    // stacks the label above the switch and hands it the row's width): segments shrink to fit it, and a
    // word that still does not fit elides - the switch never runs past its row.
    property real fit: 0
    FontMetrics { id: fm; font.family: theme.font; font.pixelSize: 13; font.weight: Font.DemiBold }
    readonly property int needSeg: {
        var m = 0
        for (var i = 0; i < options.length; ++i) m = Math.max(m, Math.ceil(fm.advanceWidth(options[i])))
        return m + 12
    }
    readonly property int naturalWidth: Math.max(segW, needSeg) * options.length + 4
    readonly property int seg: fit > 0 ? Math.max(24, Math.min(Math.max(segW, needSeg), Math.floor((fit - 4) / options.length)))
                                       : Math.max(segW, needSeg)
    width: seg * options.length + 4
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
        x: 2 + Math.max(0, sw.current) * sw.seg
        y: 2
        width: sw.seg; height: sw.height - 4
        radius: theme.radiusSmall - 2
        color: theme.player
        Behavior on x { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }
    }
    Repeater {
        model: sw.options
        Item {
            x: 2 + index * sw.seg
            y: 2
            width: sw.seg; height: sw.height - 4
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
                leftPadding: 4; rightPadding: 4
                elide: Text.ElideRight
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
