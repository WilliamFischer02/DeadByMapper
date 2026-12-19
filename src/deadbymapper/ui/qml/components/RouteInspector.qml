import QtQuick
import QtQuick.Controls.Basic

// Under the Routes page's map: what is selected and what can be done to it, with exact steps (docs/UI_DESIGN.md "Routes").
//   nothing   a line on how to start, and "Whole route"
//   route / a piece   move 1 m (arrows), turn 1 deg, size 1 % (the whole route only), typed numbers; size from keyframes
//   a keyframe        its kind, exact / about here, lock, delete
//   a generator / gate   right here / put back, split, join / keep apart, put on the wall
//   an issue          what is wrong there and the one thing to do
// Every change goes out as `edit(op, args)`; the numbers come back from Python (ui/route_editor.py), nothing is computed here.
Item {
    id: ins
    property var placer: null
    property var ev: ({})
    property bool enabledLook: true
    signal edit(string op, var args)
    readonly property var p: placer
    readonly property var pieces: ev.pieces || []
    readonly property string what: !p || !ev.ok ? "" : p.selIssue !== null ? "issue" : p.selStretch !== null ? "stretch"
                                  : p.selAnchor !== null ? "anchor"
                                  : p.selObject !== null ? "object" : p.target === "route" ? "route" : p.selPiece >= 0 ? "piece" : ""
    implicitHeight: head.height + 6 + body.height

    function kindIndex(k) { return ["corner", "point", "generator", "exit_gate"].indexOf(k) }

    // ---- row 1: what is selected (words), and the choice of the whole route / one piece
    Item {
        id: head
        width: parent.width
        // a stretch's or an issue's words are a sentence with advice: the full width, wrapped, the chips below it - and so
        // is any line that does not fit beside the chips (at 1024 px the first hint read "... or a piece nu...")
        readonly property bool sentence: ins.what === "stretch" || ins.what === "issue"
                                         || (ins.what === "anchor" && ins.p.selAnchor.draft === true)
                                         || headFit.advanceWidth > width - chips.width - 8
        height: sentence ? chips.y + 28 : 28
        TextMetrics { id: headFit; font: headTxt.font; text: headTxt.text }
        Text {
            id: headTxt
            width: head.sentence ? parent.width : parent.width - chips.width - 8
            y: head.sentence ? 2 : (28 - height) / 2
            wrapMode: head.sentence ? Text.WordWrap : Text.NoWrap
            maximumLineCount: 4
            elide: Text.ElideRight
            objectName: "inspectorTitle"
            text: {
                if (!ins.p || !ins.ev.ok) return ""
                if (ins.what === "issue") return ins.p.selIssue.text
                if (ins.what === "stretch") return ins.p.selStretch.words
                if (ins.what === "anchor" && ins.p.selAnchor.draft === true)
                    return ins.p.selAnchor.label + " · Drag it to where you were, or press It is right here"
                if (ins.what === "anchor") return ins.p.selAnchor.label + (ins.p.selAnchor.locked ? " · locked" : "")
                    + (ins.p.selAnchor.miss >= 1 ? " · " + ins.p.selAnchor.missWord : "")
                    + (!ins.p.selAnchor.exact && !ins.p.selAnchor.object ? " · about here: teaches the map a rough place only" : "")
                if (ins.what === "object") return ins.p.selObject.label
                if (ins.what === "route") return "Whole route · " + (ins.p.pivot.why || "")
                if (ins.what === "piece") {
                    var pc = ins.pieces[ins.p.selPiece]
                    return "Piece " + (ins.p.selPiece + 1) + " (" + ins.p.fmt(pc.t0) + "–" + ins.p.fmt(pc.t1) + ") · " + (ins.p.pivot.why || "")
                }
                return ins.pieces.length > 1 ? "Click a keyframe, a generator or a piece number on the map."
                                             : "Click a keyframe or a generator on the map, or pick the whole route."
            }
            color: ins.what === "issue" || ins.what === "stretch" ? theme.warn : ins.what === "" ? theme.textDim : theme.text
            font.family: theme.font
            font.pixelSize: 12
            font.weight: ins.what === "" || ins.what === "issue" || ins.what === "stretch" ? Font.Normal : Font.DemiBold
        }
        Row {
            id: chips
            x: parent.width - width
            y: head.sentence ? Math.ceil(headTxt.height) + 8 : 0
            spacing: 4
            ActionButton {
                objectName: "selectRoute"
                text: "Whole route"
                pad: 12
                height: 28
                primary: ins.what === "route"
                enabledLook: ins.enabledLook
                onClicked: ins.p.sel = ins.what === "route" ? "" : "route"
            }
            IconButton {
                visible: ins.pieces.length > 1
                width: 28; height: 28
                glyph: "left"; label: "Previous piece"
                enabledLook: ins.enabledLook
                onClicked: ins.p.sel = "piece:" + ((ins.p.selPiece < 0 ? 0 : ins.p.selPiece) + ins.pieces.length - 1) % ins.pieces.length
            }
            Text {
                visible: ins.pieces.length > 1
                height: 28
                verticalAlignment: Text.AlignVCenter
                text: ins.p && ins.p.selPiece >= 0 ? "Piece " + (ins.p.selPiece + 1) + "/" + ins.pieces.length : ins.pieces.length + " pieces"
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 12
            }
            IconButton {
                visible: ins.pieces.length > 1
                width: 28; height: 28
                glyph: "right"; label: "Next piece"
                enabledLook: ins.enabledLook
                onClicked: ins.p.sel = "piece:" + ((ins.p.selPiece < 0 ? -1 : ins.p.selPiece) + 1) % ins.pieces.length
            }
        }
    }

    // ---- row 2 (wraps when narrow)
    Flow {
        id: body
        y: head.height + 6
        width: parent.width
        spacing: 6

        // route / piece: move, turn, size
        Row {
            visible: ins.what === "route" || ins.what === "piece"
            spacing: 2
            Text { height: 28; verticalAlignment: Text.AlignVCenter; text: "Move "; color: theme.textDim; font.family: theme.font; font.pixelSize: 12 }
            IconButton { width: 28; height: 28; glyph: "left"; label: "Move 1 metre left"; enabledLook: ins.enabledLook; onClicked: ins.p.nudge(-1, 0) }
            IconButton { width: 28; height: 28; glyph: "up"; label: "Move 1 metre up"; enabledLook: ins.enabledLook; onClicked: ins.p.nudge(0, -1) }
            IconButton { width: 28; height: 28; glyph: "down"; label: "Move 1 metre down"; enabledLook: ins.enabledLook; onClicked: ins.p.nudge(0, 1) }
            IconButton { width: 28; height: 28; glyph: "right"; label: "Move 1 metre right"; enabledLook: ins.enabledLook; onClicked: ins.p.nudge(1, 0) }
        }
        Row {
            visible: ins.what === "route" || ins.what === "piece"
            spacing: 2
            Text { height: 28; verticalAlignment: Text.AlignVCenter; text: "Turn "; color: theme.textDim; font.family: theme.font; font.pixelSize: 12 }
            IconButton { objectName: "turnLeft"; width: 28; height: 28; glyph: "minus"; label: "Turn 1 degree left"; enabledLook: ins.enabledLook; onClicked: ins.p.nudgeTurn(-1) }
            NumField {
                objectName: "turnField"
                value: ins.p ? ins.p.targetTurn : 0
                unit: "°"
                decimals: 1
                enabled: ins.enabledLook
                accessibleName: "Turn in degrees"
                onCommitted: (v) => ins.p.turnTo(v)
            }
            IconButton { objectName: "turnRight"; width: 28; height: 28; glyph: "plus"; label: "Turn 1 degree right"; enabledLook: ins.enabledLook; onClicked: ins.p.nudgeTurn(1) }
        }
        Row {
            visible: ins.what === "route"
            spacing: 2
            Text { height: 28; verticalAlignment: Text.AlignVCenter; text: "Size "; color: theme.textDim; font.family: theme.font; font.pixelSize: 12 }
            IconButton { objectName: "sizeDown"; width: 28; height: 28; glyph: "minus"; label: "Make the route 1 percent smaller"; enabledLook: ins.enabledLook; onClicked: ins.p.nudgeSize(-0.01) }
            NumField {
                objectName: "sizeField"
                value: ins.p ? ins.p.size * 100 : 100
                unit: "%"
                decimals: 1
                enabled: ins.enabledLook
                accessibleName: "Size in percent"
                onCommitted: (v) => ins.p.sizeTo(v / 100)
            }
            IconButton { objectName: "sizeUp"; width: 28; height: 28; glyph: "plus"; label: "Make the route 1 percent larger"; enabledLook: ins.enabledLook; onClicked: ins.p.nudgeSize(0.01) }
            ActionButton {
                objectName: "sizeFromKeys"
                height: 28
                pad: 10
                text: ins.ev.autoSize ? "From keyframes ✓" : "From keyframes"
                primary: ins.ev.autoSize === true
                enabledLook: ins.enabledLook && ins.ev.canSizeFromKeys === true
                Accessible.name: "Let two keyframes far apart set the size"
                onClicked: ins.edit("size_from_keys", { on: !ins.ev.autoSize })
            }
        }

        // a keyframe
        SegmentedSwitch {
            visible: ins.what === "anchor"
            options: ["Corner", "Point", "Generator", "Gate"]
            segW: 64
            fit: body.width  // never past the column's edge (a word that does not fit elides)
            accessibleName: "What this keyframe is"
            current: ins.what === "anchor" ? Math.max(0, ins.kindIndex(ins.p.selAnchor.kind)) : 0
            onPicked: (i) => ins.edit("set_anchor", { t: ins.p.selAnchor.t, kind: ["corner", "point", "generator", "exit_gate"][i] })
        }
        SegmentedSwitch {
            visible: ins.what === "anchor"
            options: ["Exact", "About here"]
            segW: 70
            fit: body.width
            accessibleName: "How sure you are of this place"
            current: ins.what === "anchor" && !ins.p.selAnchor.exact ? 1 : 0
            onPicked: (i) => ins.edit("set_anchor", { t: ins.p.selAnchor.t, exact: i === 0 })
        }
        ActionButton {
            objectName: "confirmKeyframe"
            visible: ins.what === "anchor" && ins.p.selAnchor.draft === true
            height: 28
            pad: 12
            text: "It is right here"
            enabledLook: ins.enabledLook
            Accessible.name: "It is right here: this keyframe is where you were"
            onClicked: ins.edit("set_anchor", { t: ins.p.selAnchor.t, confirm: true })
        }
        ActionButton {
            objectName: "lockKeyframe"
            visible: ins.what === "anchor"
            height: 28
            pad: 12
            text: ins.what === "anchor" && ins.p.selAnchor.locked ? "Unlock (L)" : "Lock (L)"
            enabledLook: ins.enabledLook
            Accessible.name: "Lock: a locked keyframe never moves; the route turns about it"
            onClicked: ins.edit("set_anchor", { t: ins.p.selAnchor.t, locked: !ins.p.selAnchor.locked })
        }
        ActionButton {
            objectName: "deleteKeyframe"
            visible: ins.what === "anchor"
            height: 28
            pad: 12
            text: "Delete"
            enabledLook: ins.enabledLook && ins.what === "anchor" && !ins.p.selAnchor.locked
            onClicked: ins.edit("delete_anchor", { t: ins.p.selAnchor.t })
        }

        // a generator / exit gate
        ActionButton {
            objectName: "stopPin"
            visible: ins.what === "object" && ins.p.selObject.question !== true
            height: 28
            pad: 12
            text: ins.what === "object" && ins.p.selObject.anchored ? "Put back" : "It is right here"
            enabledLook: ins.enabledLook
            Accessible.name: ins.what === "object" && ins.p.selObject.anchored ? "Put it back where the route says" : "It is in the right place"
            onClicked: ins.p.selObject.anchored ? ins.edit("object_reset", { t: ins.p.selObject.id }) : ins.edit("object_here", { t: ins.p.selObject.id })
        }
        ActionButton {
            objectName: "splitObject"
            visible: ins.what === "object" && ins.p.selObject.count > 1 && ins.p.selObject.question !== true
            height: 28
            pad: 12
            text: "Split visits"
            enabledLook: ins.enabledLook
            Accessible.name: "These visits were to different generators: keep each apart"
            onClicked: ins.edit("keep_apart", { t: ins.p.selObject.id })
        }
        // a grouping that is a question: Yes and No look alike (the proposed merge can be wrong)
        Row {
            visible: ins.what === "object" && ins.p.selObject.question === true
            spacing: 4
            Text { height: 28; verticalAlignment: Text.AlignVCenter; text: ins.what === "object" ? ins.p.selObject.ask : ""; color: theme.warn; font.family: theme.font; font.pixelSize: 12 }
            ActionButton { height: 28; pad: 16; text: "Yes"; enabledLook: ins.enabledLook; Accessible.name: "Yes, one: join them"; onClicked: ins.edit("join", { t: ins.p.selObject.id }) }
            ActionButton { height: 28; pad: 16; text: "No"; enabledLook: ins.enabledLook; Accessible.name: "No, different: keep them apart"; onClicked: ins.edit("keep_apart", { t: ins.p.selObject.id }) }
        }
        ActionButton {
            objectName: "gateToWall"
            visible: ins.what === "object" && ins.p.selObject.atWall === false
            height: 28
            pad: 12
            text: "Put it on the wall"
            enabledLook: ins.enabledLook
            onClicked: ins.edit("gate_to_wall", { t: ins.p.selObject.id })
        }

        // an issue: what to do, and the one button that does it
        Text {
            visible: ins.what === "issue"
            width: Math.min(implicitWidth, Math.max(80, body.width - 6 - 90 * issueActs.count))
            height: 28
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: ins.what === "issue" ? ins.p.selIssue.advice : ""
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 12
        }
        Repeater {
            id: issueActs
            objectName: "issueActions"
            model: ins.what === "issue" ? (ins.p.selIssue.actions || []) : []
            ActionButton {
                objectName: "issueAction" + index
                height: 28
                pad: 12
                text: modelData.label
                enabledLook: ins.enabledLook
                onClicked: {
                    var a = modelData
                    if (a.seek !== undefined) bridge.seekPlayback(a.seek)
                    if (a.select) ins.p.sel = a.select
                    else ins.edit(a.op, a.args || ({}))
                }
            }
        }
        // a stretched stretch: the thing that would settle it
        ActionButton {
            visible: ins.what === "stretch"
            height: 28
            pad: 12
            text: "Watch it"
            enabledLook: ins.enabledLook
            Accessible.name: "Watch this stretch, then press I was here where you know the place"
            onClicked: bridge.seekPlayback(ins.p.selStretch.t0)
        }

        Text {
            visible: ins.what === ""
            width: body.width
            height: 28
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: "Drag the map to look around, wheel to zoom. Arrow keys, Q / E and + / − change what is selected."
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 11
        }
    }
}
