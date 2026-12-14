import QtQuick

// A label ON the map (clock number, zone number, callout word, reference letter): small native text on
// a dark backing, so it reads over any game scene behind the glass - the same treatment as the scale
// bar. Positioned by its CENTRE (x, y); the backing is pixel-snapped around it.
Item {
    id: ml
    property alias text: t.text
    property int px: 10
    property color ink: theme.textDim
    property bool bold: false
    property real tracking: 0
    // the backing's alpha comes from the token (mapLabelBack); `quiet` labels use the lighter one
    property bool quiet: false
    // numbers sit on a round-ended badge at least as wide as it is tall (a lone "1" stays a badge)
    property bool badge: false
    width: 0
    height: 0

    Rectangle {
        id: bg
        height: 2 * Math.round((ml.px + 5) / 2)
        width: Math.max(ml.badge ? height : 0, 2 * Math.round((t.implicitWidth + Math.max(6, ml.px * 0.6)) / 2))
        x: -width / 2
        y: -height / 2
        radius: ml.badge ? height / 2 : Math.min(4, height / 2)
        color: ml.quiet ? theme.mapLabelBackQuiet : theme.mapLabelBack
    }
    Text {
        id: t
        anchors.centerIn: bg
        color: ml.ink
        font.family: theme.font
        font.pixelSize: ml.px
        font.weight: ml.bold ? Font.DemiBold : Font.Normal
        font.letterSpacing: ml.tracking
    }
}
