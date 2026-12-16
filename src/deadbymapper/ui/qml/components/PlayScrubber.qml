import QtQuick

// The trial's timeline (Routes page): ONLY the trial span, 0 .. duration. Three lanes:
//   top     the player's hotkey marks (flags in the mark glyphs)
//   middle  the track (walked part in `player` ink) with the stops on it: diamond = generator repair,
//           bar = exit gate, dot = anything else; what the player did at places sits on it too (the
//           pane's glyphs: pallet board, vault arc, basement steps); the playhead knob
//   bottom  own status spans (downed hollow, carried half, hooked full bar) and the trial's cues
//           (generator done, gates powered, a gate opened)
// Keyframes (the editor's anchors) sit on the top lane too, as small target rings (player ink; a bar under a locked one);
// clicking one picks it (`keyPicked`). `from` + `duration` is the window shown: the whole trial, or the few seconds
// around a question ("Help me place it").
// Click or drag anywhere to seek; hover names the moment under the pointer. Keyboard (focused):
// Left / Right 5 s (Shift: 1 s), Home / End, Space play / pause.
FocusScope {
    id: sc
    property real duration: 0
    property real pos: 0
    property var ticks: []
    property var spans: []
    property var keys: []          // [{t, kind, locked}]
    property real from: 0
    signal keyPicked(real t)
    property bool enabledLook: true
    signal seek(real t)
    signal toggle()
    height: 44
    activeFocusOnTab: enabledLook
    Accessible.role: Accessible.Slider
    Accessible.name: "Trial time " + fmt(pos) + " of " + fmt(duration) + ". Left and right arrows move 5 seconds."

    readonly property real inset: 7
    readonly property real span: Math.max(1, width - 2 * inset)
    function tx(t) { return Math.round(inset + (duration > 0 ? Math.min(Math.max(t - from, 0), duration) / duration : 0) * span) }
    function tAt(x) { return from + (duration > 0 ? Math.min(Math.max((x - inset) / span, 0), 1) * duration : 0) }
    function inside(t) { return t >= from - 0.01 && t <= from + duration + 0.01 }
    function fmt(t) { var s = Math.max(0, Math.floor(t)); return Math.floor(s / 60) + ":" + (s % 60 < 10 ? "0" : "") + (s % 60) }
    function lane(kind) {
        if (kind.indexOf("mark_") === 0) return 0
        if (kind.indexOf("stop_") === 0 || kind.indexOf("place_") === 0) return 1
        return 2
    }
    // the moment nearest to x (within 6 px), for the hover line
    function near(x) {
        var best = null, bd = 7
        for (var i = 0; i < ticks.length; ++i) {
            if (!inside(ticks[i].t)) continue
            var d = Math.abs(tx(ticks[i].t) - x)
            if (d < bd) { bd = d; best = ticks[i] }
        }
        return best
    }

    function nearKey(x) {
        for (var i = 0; i < keys.length; ++i) if (inside(keys[i].t) && Math.abs(tx(keys[i].t) - x) <= 6) return keys[i]
        return null
    }
    Keys.onLeftPressed: (e) => seek(Math.max(from, pos - (e.modifiers & Qt.ShiftModifier ? 1 : 5)))
    Keys.onRightPressed: (e) => seek(Math.min(from + duration, pos + (e.modifiers & Qt.ShiftModifier ? 1 : 5)))
    Keys.onPressed: (e) => {
        if (e.key === Qt.Key_Home) { seek(from); e.accepted = true }
        else if (e.key === Qt.Key_End) { seek(from + duration); e.accepted = true }
        else if (e.key === Qt.Key_Space) { toggle(); e.accepted = true }
    }

    // focus ring around the whole timeline
    Rectangle {
        anchors.fill: parent
        anchors.margins: -3
        radius: theme.radiusTiny
        color: "transparent"
        border.width: sc.activeFocus ? 2 : 0
        border.color: theme.focusRing
    }

    // track + walked part
    Rectangle {
        x: sc.inset; y: 18
        width: sc.span; height: 4; radius: 2
        color: theme.meterTrack
    }
    Rectangle {
        x: sc.inset; y: 18
        width: Math.max(0, sc.tx(sc.pos) - sc.inset); height: 4; radius: 2
        color: sc.enabledLook ? theme.player : theme.textMute
    }

    // own status spans (bottom lane)
    Repeater {
        model: sc.spans
        Rectangle {
            visible: modelData.t1 >= sc.from && modelData.t0 <= sc.from + sc.duration
            x: sc.tx(modelData.t0)
            width: Math.max(2, sc.tx(modelData.t1) - x)
            y: modelData.kind === "carried" ? 33 : 30
            height: modelData.kind === "carried" ? 4 : 8
            radius: 1
            color: modelData.kind === "downed" ? "transparent" : theme.danger
            border.color: theme.danger
            border.width: 1
        }
    }
    // every moment, in its lane
    Repeater {
        model: sc.ticks
        TickGlyph {
            readonly property int ln: sc.lane(modelData.kind)
            visible: sc.inside(modelData.t) && (ln !== 2 || modelData.kind.indexOf("status_") !== 0)  // spans draw the statuses
            kind: modelData.kind
            g: modelData.kind === "place_pallet" ? 10 : ln === 1 ? 8 : 9
            x: sc.tx(modelData.t) - Math.round(g / 2)
            y: ln === 0 ? 1 : ln === 1 ? 16 : 30
        }
    }

    // keyframes: target rings on the top lane (a corner is an L), a bar under a locked one
    Repeater {
        objectName: "keyframeLane"
        model: sc.keys
        Item {
            visible: sc.inside(modelData.t)
            x: sc.tx(modelData.t); y: 5
            Rectangle {
                x: -4; y: -4; width: 9; height: 9; radius: modelData.kind === "corner" ? 1 : 4.5
                color: theme.onLight
                border.color: theme.player
                border.width: 1.5
            }
            Rectangle { visible: modelData.locked === true; x: -4; y: 7; width: 9; height: 2; color: theme.text }
        }
    }

    // playhead
    Rectangle {
        x: sc.tx(sc.pos); y: 0
        width: 1; height: sc.height
        color: theme.player
        opacity: 0.6
    }
    Rectangle {
        x: sc.tx(sc.pos) - 6; y: 14
        width: 12; height: 12; radius: 6
        color: sc.enabledLook ? theme.player : theme.textMute
        border.color: theme.onLight
        border.width: 2
    }

    // hover: the time and the moment under the pointer
    Rectangle {
        id: tip
        visible: hover.containsMouse && sc.enabledLook && sc.duration > 0
        readonly property var hit: visible ? sc.near(hover.mouseX) : null
        z: 2
        height: 22
        width: tipTxt.implicitWidth + 16
        radius: theme.radiusTiny
        x: Math.round(Math.min(Math.max(hover.mouseX - width / 2, 0), sc.width - width))
        y: -height - 6
        color: theme.surface2
        border.color: theme.hairlineStrong
        border.width: 1
        Text {
            id: tipTxt
            anchors.centerIn: parent
            text: tip.hit ? sc.fmt(tip.hit.t) + " · " + tip.hit.label : sc.fmt(sc.tAt(hover.mouseX))
            color: theme.text
            font.family: theme.font
            font.pixelSize: 11
        }
    }

    MouseArea {
        id: hover
        anchors.fill: parent
        hoverEnabled: true
        enabled: sc.enabledLook
        cursorShape: Qt.PointingHandCursor
        preventStealing: true
        onPressed: (m) => {
            sc.forceActiveFocus()
            var k = m.y < 14 ? sc.nearKey(m.x) : null
            if (k) { sc.keyPicked(k.t); sc.seek(k.t); return }
            var h = sc.near(m.x)
            sc.seek(h ? h.t : sc.tAt(m.x))
        }
        onPositionChanged: (m) => { if (pressed) sc.seek(sc.tAt(m.x)) }
    }
}
