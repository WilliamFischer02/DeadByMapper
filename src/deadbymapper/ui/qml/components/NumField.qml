import QtQuick

// A typed number (Routes page: turn in degrees, size in percent). Shows `value` with its unit; while focused the player
// types, Enter commits (`committed(v)`), Esc puts the shown value back, Up / Down step by 1 (Shift: 0.1).
FocusScope {
    id: nf
    property real value: 0
    property string unit: ""
    property int decimals: 1
    property string accessibleName: ""
    signal committed(real v)
    width: 64
    height: 28
    activeFocusOnTab: enabled
    Accessible.role: Accessible.EditableText
    Accessible.name: accessibleName

    function shown() { return Number(value).toFixed(decimals) }
    onValueChanged: if (!input.activeFocus) input.text = shown()
    Component.onCompleted: input.text = shown()

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: theme.field
        border.width: input.activeFocus ? 2 : 1
        border.color: input.activeFocus ? theme.focusRing : theme.hairlineStrong
    }
    TextInput {
        id: input
        focus: true
        x: 6
        width: parent.width - 12 - unitTxt.implicitWidth
        height: parent.height
        verticalAlignment: TextInput.AlignVCenter
        horizontalAlignment: TextInput.AlignRight
        color: nf.enabled ? theme.text : theme.textMute
        selectionColor: theme.selection
        selectedTextColor: theme.onLight
        font.family: theme.font
        font.pixelSize: 12
        font.features: { "tnum": 1 }
        selectByMouse: true
        enabled: nf.enabled
        validator: DoubleValidator { notation: DoubleValidator.StandardNotation }
        onActiveFocusChanged: if (activeFocus) selectAll(); else text = nf.shown()
        onAccepted: { var v = Number(text.replace(",", ".")); if (isFinite(v)) nf.committed(v); selectAll() }
        Keys.onEscapePressed: (e) => { text = nf.shown(); nf.focus = false; e.accepted = true }
        Keys.onUpPressed: (e) => nf.committed(nf.value + (e.modifiers & Qt.ShiftModifier ? 0.1 : 1))
        Keys.onDownPressed: (e) => nf.committed(nf.value - (e.modifiers & Qt.ShiftModifier ? 0.1 : 1))
    }
    Text {
        id: unitTxt
        x: parent.width - width - 6
        height: parent.height
        verticalAlignment: Text.AlignVCenter
        text: nf.unit
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 12
    }
}
