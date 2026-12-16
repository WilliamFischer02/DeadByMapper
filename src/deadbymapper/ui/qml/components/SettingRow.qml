import QtQuick

// One setting: a caps label and its control on one row, or - when the row is too narrow for both
// (small windows, docs/UI_DESIGN.md "Small windows") - the label above the control, which then gets the
// whole row (`controlFit`, handed to a SegmentedSwitch's `fit`). The control is a child; it binds its
// x / y / fit to controlX / controlY / controlFit and the row is told its natural width.
Item {
    id: sr
    property string label
    property int labelW: 48
    property real controlNatural: 0
    readonly property bool stacked: labelW + controlNatural > width + 0.5
    readonly property real controlX: stacked ? 0 : labelW
    readonly property real controlY: stacked ? 20 : 0
    readonly property real controlFit: stacked ? width : 0
    height: stacked ? 48 : 28

    Text {
        width: sr.stacked ? sr.width : sr.labelW
        height: sr.stacked ? 16 : 28
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
        text: sr.label
        color: theme.textMute
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
        font.letterSpacing: 1.3
    }
}
