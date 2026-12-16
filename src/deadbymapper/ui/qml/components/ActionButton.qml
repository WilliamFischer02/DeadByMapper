import QtQuick

// Dashboard button. `primary`: the one filled (brightest) action on a card; otherwise outlined.
// `checked`: the chosen one of a row of choices (filled surface + an underline: a shape, not only a colour).
// `enabledLook: false` = visibly unavailable and not focusable. Fixed `minWidth` keeps a row of
// buttons from jumping when labels change. Keyboard: Tab focuses, Enter / Space activates.
FocusScope {
    id: btn
    property string text
    property bool primary: false
    property bool checked: false
    property bool enabledLook: true
    property int minWidth: 0
    property int pad: 28  // horizontal padding around the label (compact rows use less)
    signal clicked()
    width: Math.max(minWidth, Math.ceil(lbl.implicitWidth) + pad)
    height: 32
    activeFocusOnTab: enabledLook
    Accessible.role: Accessible.Button
    Accessible.name: text
    Keys.onSpacePressed: if (enabledLook) clicked()
    Keys.onReturnPressed: if (enabledLook) clicked()
    Keys.onEnterPressed: if (enabledLook) clicked()

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: !btn.enabledLook ? (btn.primary ? theme.surface2 : "transparent")
             : btn.primary ? (ma.pressed ? theme.pressed : ma.containsMouse ? theme.white : theme.player)
             : (ma.pressed || btn.checked ? theme.surface2 : ma.containsMouse ? theme.surfaceHover : "transparent")
        border.width: btn.activeFocus ? 2 : btn.primary ? 0 : 1
        border.color: btn.activeFocus ? theme.focusRing : theme.hairlineStrong
        Behavior on color { ColorAnimation { duration: 150 } }
    }
    Rectangle {
        visible: btn.checked && !btn.primary
        x: 8; width: parent.width - 16; height: 2
        y: parent.height - 5
        color: theme.text
    }
    Text {
        id: lbl
        anchors.centerIn: parent
        text: btn.text
        color: !btn.enabledLook ? theme.textMute : btn.primary ? theme.onLight : theme.text
        font.family: theme.font
        font.pixelSize: 13
        font.weight: Font.DemiBold
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: btn.enabledLook
        enabled: btn.enabledLook
        cursorShape: Qt.PointingHandCursor
        onClicked: { btn.forceActiveFocus(); btn.clicked() }
    }
}
