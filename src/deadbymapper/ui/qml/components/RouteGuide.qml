import QtQuick

// "Help me place it" (Routes page, docs/UI_DESIGN.md "Routes"): one moment at a time, "Where were you here?". The video
// shows the moment (a few seconds can be scrubbed); the player clicks the spot on the map, confirms, and gets the next
// one. The program's route and guesses are HIDDEN meanwhile (Python sends none), or the answer would only repeat them.
// Always: "Not sure, another one", "Not a place I know", Back, Stop. How sure the placement is, in words; and when it is
// good enough. Never forced: the page opens on the best placement and this is one button.
Item {
    id: g
    property var gd: ({})
    property var pick: null
    property bool enabledLook: true
    signal edit(string op, var args)
    readonly property bool asking: gd.t !== undefined && gd.t >= 0
    implicitHeight: col.height

    function fmt(t) { var s = Math.max(0, Math.floor(t)); return Math.floor(s / 60) + ":" + (s % 60 < 10 ? "0" : "") + (s % 60) }

    Column {
        id: col
        width: parent.width
        spacing: 6
        Text {
            objectName: "guideQuestion"
            width: parent.width
            elide: Text.ElideRight
            text: g.gd.wait ? "Finding the moment that helps most…"
                : g.asking ? "Where were you here?  (" + g.fmt(g.gd.t) + ")"
                : g.gd.end === "good" ? "That is as good as questions make it."
                : g.gd.end === "asked" ? "No more moments to ask about."
                : ""
            color: theme.text
            font.family: theme.font
            font.pixelSize: 14
            font.weight: Font.DemiBold
        }
        Text {
            width: parent.width
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            elide: Text.ElideRight
            text: !g.asking ? "Save to keep it, or Stop to see the route and change it by hand."
                : g.pick !== null ? "Your answer is the ring on the map. Confirm it, or click somewhere else."
                : (g.gd.why ? g.gd.why + " " : "") + "Click the spot on the map."
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 12
        }
        // how sure it is now: placements left, metres, per piece; and whether that is enough
        Text {
            objectName: "guideStatus"
            width: parent.width
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            elide: Text.ElideRight
            text: {
                var parts = []
                if ((g.gd.lead || "") !== "") parts.push(g.gd.lead)
                parts = parts.concat(g.gd.pieces || [])
                var s = parts.join(" · ")
                if (g.gd.enough) s = "✓ Good enough to save. " + s
                return s || (g.gd.answered > 0 ? g.gd.answered + " answered" : "")
            }
            color: g.gd.enough ? theme.ok : theme.textMute
            font.family: theme.font
            font.pixelSize: 11
        }
        Flow {
            width: parent.width
            spacing: 6
            ActionButton {
                objectName: "guideConfirm"
                visible: g.asking
                text: "Confirm (Enter)"
                primary: true
                pad: 14
                height: 28
                enabledLook: g.enabledLook && g.pick !== null
                onClicked: if (g.pick !== null) g.edit("guide_answer", g.pick)
            }
            ActionButton {
                objectName: "guideSkip"
                visible: g.asking
                text: "Not sure, another one"
                pad: 12
                height: 28
                enabledLook: g.enabledLook
                onClicked: g.edit("guide_skip", {})
            }
            ActionButton {
                objectName: "guideUnknown"
                visible: g.asking
                text: "Not a place I know"
                pad: 12
                height: 28
                enabledLook: g.enabledLook
                onClicked: g.edit("guide_skip", { unknown: true })
            }
            ActionButton {
                objectName: "guideBack"
                text: "Back"
                pad: 12
                height: 28
                enabledLook: g.enabledLook && g.gd.canBack === true
                onClicked: g.edit("guide_back", {})
            }
            ActionButton {
                objectName: "guideStop"
                text: g.asking ? "Stop" : "Done"
                pad: 12
                height: 28
                enabledLook: g.enabledLook
                Accessible.name: "Stop asking and show the route"
                onClicked: g.edit("guide_stop", {})
            }
        }
    }
}
