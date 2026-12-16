import QtQuick

// Dashboard card: eyebrow (caps caption), title (card title, 15 px), body.
// Optional: a status pip that leads the title (the title is the pip's label), and a header action
// area (`actions`) right-aligned on the eyebrow line; the title elides before it. On a narrow card
// (the title would keep less than `minTitleW`) the actions move to their own line under the title,
// left-aligned, and the body starts under them - nothing overlaps at any width (docs/UI_DESIGN.md
// "Small windows").
// `naturalHeight` is what the card needs at its current width: pages that stack cards (small windows)
// size them with it. It is the header + `bodyNatural` + the bottom padding; `bodyNatural` defaults to
// the body's positioned children and is set by cards whose body fills the space it is given.
Rectangle {
    id: card
    property string eyebrow
    property string title
    property color pipColor: "transparent"
    property bool pipPulse: false
    default property alias content: body.data
    property alias actions: act.data
    property int minTitleW: 160
    readonly property bool dbmCard: true  // layout audit (ui/layout_audit.py): cards never overlap
    readonly property bool actionsBelow: act.width > 0 && card.width - 40 - act.width - 24 < card.minTitleW
    readonly property real actionsWidth: act.width > 0 && !actionsBelow ? act.width + 24 : 0
    property real bodyNatural: body.childrenRect.y + body.childrenRect.height
    readonly property real bodyTop: body.y
    // beside the title, the actions may reach down into the body: that band (from the body's top) is
    // theirs on the right `actionsWidth` px - body content there stays left of them
    readonly property real actionsReach: actionsWidth > 0 ? Math.max(0, act.y + act.height - body.y) : 0
    readonly property real naturalHeight: Math.ceil(body.y + bodyNatural + 20)

    radius: theme.radius
    color: theme.surface
    border.color: theme.hairline
    border.width: 1

    Text {
        id: eb
        x: 20; y: 16
        width: card.width - 40 - (card.actionsBelow ? 0 : card.actionsWidth)
        height: 16
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
        visible: card.eyebrow !== ""
        text: card.eyebrow.toUpperCase()
        color: theme.textMute
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
        font.letterSpacing: 1.3
    }
    Rectangle {
        id: pip
        visible: card.pipColor.a > 0
        x: 20
        y: tt.y + 6
        width: 8; height: 8; radius: 4
        color: card.pipColor
        SequentialAnimation on opacity {
            running: card.pipPulse && pip.visible
            loops: 3  // nothing animates while nothing changes: a change pulses 3 times, then a still mark
            NumberAnimation { to: 0.3; duration: 900; easing.type: Easing.InOutSine }
            NumberAnimation { to: 1.0; duration: 900; easing.type: Easing.InOutSine }
            onStopped: pip.opacity = 1
        }
    }
    Text {
        id: tt
        x: pip.visible ? 36 : 20
        y: eb.visible ? 36 : 16
        height: 20
        verticalAlignment: Text.AlignVCenter
        width: card.width - x - 20 - card.actionsWidth
        elide: Text.ElideRight
        visible: card.title !== ""
        text: card.title
        color: theme.text
        font.family: theme.fontDisplay
        font.pixelSize: 15
        font.weight: Font.DemiBold
    }
    Row {
        id: act
        x: card.actionsBelow ? 20 : card.width - 20 - width
        y: card.actionsBelow ? (tt.visible ? tt.y + tt.height : eb.visible ? eb.y + eb.height : 16) + 10 : 16
        spacing: 12
    }
    Item {
        id: body
        anchors {
            left: card.left; right: card.right; bottom: card.bottom
            top: card.actionsBelow ? act.bottom : tt.visible ? tt.bottom : (eb.visible ? eb.bottom : card.top)
            leftMargin: 20; rightMargin: 20; bottomMargin: 20; topMargin: 12
        }
    }
}
