import QtQuick
import QtQuick.Window

// One rail target: a 24 px icon over a short caption in a 64 x 60 hit area (>= 44 px both ways).
// Selected = filled tile + full-ink icon + a 3 px accent bar at the rail edge (shape AND colour).
// Optional status badge on the icon's top-right corner:
//   "rec"   - a red dot (learn mode is recording)
//   "warn"  - an amber dot (needs attention, e.g. the turn rate is still rough)
//   "count" - a small pill with a number (e.g. trials waiting to be placed)
// The badge is a hint, never the only carrier: the tooltip and the accessible name say it in words.
// Keyboard: Tab / Up / Down move (KeyNavigation set by the rail), Enter or Space activates.
FocusScope {
    id: rb
    property string kind
    property string label
    property string tip
    property bool current: false
    property bool off: false          // the pane button: crossed-out icon
    property string badge: ""         // "" | "rec" | "warn" | "count"
    property int badgeCount: 0
    property string caption: label    // what sits under the icon (the pane button shows its state)
    // small window (docs/UI_DESIGN.md "Small windows"): a 44 x 44 icon-only target (still >= 44 px); the
    // caption goes, the tooltip and the accessible name keep the words
    property bool compact: false
    signal activated()

    width: compact ? 44 : 64; height: compact ? 44 : 60
    activeFocusOnTab: true
    Accessible.role: kind === "pane" ? Accessible.Button : Accessible.PageTab
    Accessible.name: rb.tip !== "" ? rb.tip : rb.label
    Keys.onReturnPressed: rb.activated()
    Keys.onEnterPressed: rb.activated()
    Keys.onSpacePressed: rb.activated()

    readonly property bool hot: hover.hovered || rb.activeFocus

    Rectangle {
        id: tile
        anchors.fill: parent
        radius: 10
        color: rb.current ? theme.surface2 : (hover.hovered ? theme.surface : "transparent")
        border.width: rb.activeFocus ? 2 : 0
        border.color: theme.focusRing
        Behavior on color { ColorAnimation { duration: 150 } }
    }
    // selected: an accent bar on the rail's inner edge (position, not just a fill colour)
    Rectangle {
        visible: rb.current
        x: rb.compact ? -6 : -8; y: rb.compact ? 10 : 16
        width: 3; height: rb.height - 2 * y
        radius: 1.5
        color: theme.player
    }
    NavIcon {
        id: icon
        x: Math.round((rb.width - width) / 2); y: 10
        kind: rb.kind
        off: rb.off
        bg: tile.color.a > 0 ? tile.color : theme.rail
        ink: rb.current || rb.hot ? theme.text : theme.textDim
    }
    // status badge on the icon's top-right corner, ringed in the tile colour so it never merges
    Rectangle {
        visible: rb.badge === "rec" || rb.badge === "warn"
        x: icon.x + 17; y: icon.y - 3
        width: 10; height: 10; radius: 5
        color: rb.badge === "rec" ? theme.rec : theme.warn
        border.width: 2
        border.color: tile.color.a > 0 ? tile.color : theme.rail
    }
    Rectangle {
        visible: rb.badge === "count" && rb.badgeCount > 0
        x: icon.x + 14; y: icon.y - 5
        width: Math.max(16, cnt.implicitWidth + 8); height: 16; radius: 8
        color: theme.gate
        border.width: 2
        border.color: tile.color.a > 0 ? tile.color : theme.rail
        Text {
            id: cnt
            anchors.centerIn: parent
            text: rb.badgeCount > 9 ? "9+" : String(rb.badgeCount)
            color: theme.onLight
            font.family: theme.font
            font.pixelSize: 11
            font.weight: Font.Bold
        }
    }
    Text {
        visible: !rb.compact
        x: 0; y: 38
        width: rb.width
        height: 14
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
        text: rb.caption
        color: rb.current ? theme.text : theme.textMute
        font.family: theme.font
        font.pixelSize: 11
        font.weight: rb.current ? Font.DemiBold : Font.Normal
        font.letterSpacing: rb.kind === "pane" ? 0.8 : 0
    }

    HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor }
    TapHandler { onTapped: { rb.forceActiveFocus(); rb.activated() } }

    // tooltip: to the right of the rail, after a short hover or at once on keyboard focus
    Timer { id: tipDelay; interval: 450; running: hover.hovered; onTriggered: tipBox.wanted = true }
    Connections { target: hover; function onHoveredChanged() { if (!hover.hovered) tipBox.wanted = false } }
    Rectangle {
        id: tipBox
        property bool wanted: false
        // never past the window's right edge (a small window wraps the words instead)
        readonly property real room: Math.max(160, (rb.Window.width > 0 ? rb.Window.width : 1080) - rb.mapToItem(null, rb.width + 16, 0).x - 12)
        visible: rb.tip !== "" && (wanted || rb.activeFocus)
        x: rb.width + 16
        y: Math.round((rb.height - height) / 2)
        z: 10
        width: Math.ceil(Math.min(tipTxt.implicitWidth + 20, room)); height: Math.max(28, Math.ceil(tipTxt.contentHeight) + 12)
        radius: theme.radiusTiny
        color: theme.surface2
        border.color: theme.hairlineStrong
        border.width: 1
        Text {
            id: tipTxt
            x: 10
            width: tipBox.width - 20
            height: tipBox.height
            verticalAlignment: Text.AlignVCenter
            wrapMode: Text.WordWrap
            text: rb.tip
            color: theme.text
            font.family: theme.font
            font.pixelSize: 13
        }
    }
}
