import QtQuick
import QtQuick.Controls.Basic

// Routes page (outside trials, entirely optional): watch a recorded trial back and put its route on
// the map, which teaches the app where the generators you worked on are.
// Left: recent trials (newest first, with who placed it). Right: the trial's video and its map SIDE BY
// SIDE (stacked when narrow), one clock for both - "you" on the map sits where the player was at the
// video's time and follows the placement while it is moved. Under them: one line that sums up how the
// placement sits, and save / remove.
// Data: bridge.routes (learning.placement.trial_routes, off the Qt thread), bridge.playback /
// playPos / playCursor (ui/playback.py, off the Qt thread). A missing backend is an honest "nothing to
// place yet", a pruned video an honest "the video was deleted" - never an error, never a dead end.
// Small windows (docs/UI_DESIGN.md "Small windows"): from bpWideRoutes up the list sits beside the work
// card; narrower, the list (a fixed height) is above it, the rows of buttons wrap, and the page scrolls.
Item {
    id: page
    property int gap: theme.gap
    readonly property real boxW: ps.box.width
    readonly property bool wide: boxW >= theme.bpWideRoutes
    readonly property int listH: 232
    // the work card needs this much to show video, map and both button rows (more when they wrap)
    readonly property int workMin: wide ? 560 : 900
    readonly property real workH: wide ? Math.max(ps.height, workMin) : Math.max(ps.height - listH - gap, workMin)
    readonly property var rs: bridge.routes || ({})
    readonly property var items: rs.items || []
    readonly property bool busy: rs.busy === true
    property string selKey: ""
    readonly property var sel: {
        for (var i = 0; i < items.length; ++i)
            if (items[i].key === selKey) return items[i]
        return items.length ? items[0] : null
    }
    property var view: ({})
    property string loaded: ""   // key + start + state the placer was last set from
    property var loadedStart: null  // ... and that start: what "not saved yet" is measured against on a refresh
    property bool discard: false // the player asked for the route to be taken off the map: their edits go too
    readonly property var pb: bridge.playback || ({})
    readonly property bool pbMine: sel !== null && pb.key === sel.key
    readonly property var pbSel: pbMine ? pb : ({})
    property var check: ({})
    property int sugIdx: -1      // the suggestion last picked (-1: none picked on this visit)

    function sync() {
        if (!sel) { loaded = ""; return }
        var sig = sel.key + "|" + JSON.stringify(sel.start) + "|" + sel.state
        if (sig === loaded) return
        // the list was read again (a digest ended, another route was saved) while this route is being worked on:
        // what the player did and has not saved stays, whatever the app thinks of the route now (review 12)
        if (loaded.split("|")[0] === sel.key && !discard && differs(loadedStart) && differs(sel.start)) {
            loaded = sig
            loadedStart = sel.start
            bridge.openPlayback(sel.session, sel.trial)
            checkTimer.restart()
            return
        }
        discard = false
        if (loaded.split("|")[0] !== sel.key) {
            view = bridge.routeMap(sel.mapId)
            placer.selT = -1  // (kept when the same route comes back from a save)
            sugIdx = -1
        }
        loaded = sig
        loadedStart = sel.start
        placer.place(sel.start, sel.state !== "placed", sel.centroid)
        bridge.openPlayback(sel.session, sel.trial)
        checkTimer.restart()
    }
    onSelChanged: sync()
    // "on screen" = this page is the one shown AND its window is not minimised or hidden: nothing is
    // decoded for a dashboard nobody can see
    readonly property bool onScreen: visible && Window.visibility !== Window.Hidden
                                     && Window.visibility !== Window.Minimized
    onOnScreenChanged: { bridge.setPlaybackActive(onScreen); if (onScreen) bridge.refreshRoutes() }
    Component.onCompleted: bridge.setPlaybackActive(onScreen)
    onPbSelChanged: checkTimer.restart()  // the timed route (and the marks) arrived: re-check

    function angleDiff(a, b) { var d = Math.abs(((a - b) % 360 + 540) % 360 - 180); return d }
    function differs(start) {
        return !!start && (Math.abs(placer.x0 - start.x0) > 0.05 || Math.abs(placer.y0 - start.y0) > 0.05
                           || angleDiff(placer.psi, start.psi) > 0.05 || Math.abs(placer.size - start.scale) > 0.002
                           || pinSig(placer.pins) !== pinSig(start.pins))
    }
    readonly property bool changed: sel !== null && differs(sel.start)
    // moved generators the app could not find again (the trial was analysed anew): said once, gone with the next save
    readonly property int lost: sel !== null && sel.lostPins > 0 ? sel.lostPins : 0
    readonly property string lostLine: lost === 0 || changed ? ""
        : (lost === 1 ? "One generator you moved is" : lost + " generators you moved are")
          + " back on the recorded path, because this trial was analysed again. Move it again if it is wrong, or just save."
    function pinSig(pins) {
        return (pins || []).map(p => [p.t, p.what, p.x, p.y].join()).sort().join(";")
    }
    // placed / not placed / changed since save - in words, with a shape (PlacementTag)
    readonly property string placeState: !sel ? ""
        : changed ? "changed"
        : sel.state === "placed" ? "placed"
        : sel.state === "auto" ? "auto" : "waiting"

    // the placement check is asked for after the hand stops for a moment (not on every pixel)
    Timer {
        id: checkTimer
        interval: 60
        onTriggered: page.check = page.sel ? bridge.checkPlacement(page.sel.key, placer.x0, placer.y0, placer.psi, placer.size, placer.pins) : ({})
    }

    readonly property string mapLearned: sel ? ((page.rs.progress || {})[sel.mapId] || "") : ""

    // why the path was off around the selected generator, or how many stretches were looked at: what the app
    // found in the recording once generators were moved and saved (learning/learners/leg_review.py)
    // only while the app is at it or about to be: a deleted recording is never looked at again
    readonly property bool learning: {
        var lv = bridge.learn || ({})
        return lv.auto !== false && (lv.pending > 0 || lv.digestState === "digesting" || lv.digestState === "waiting")
    }
    function stretch(r) {
        return r.text + (r.footage ? " " + r.footage : r.look && learning ? " Looking at the footage…" : "")
    }
    readonly property string reviewLine: {
        if (!sel || changed) return ""
        var rv = sel.reviews || [], i
        if (sel.reviewPending === true)
            return learning ? "Looking for why the path was off between the generators you moved…" : ""
        if (!rv.length) return ""
        if (placer.selT >= 0) {
            for (i = 0; i < rv.length; ++i) if (Math.abs(rv[i].t1 - placer.selT) < 0.05) return stretch(rv[i])
            for (i = 0; i < rv.length; ++i) if (Math.abs(rv[i].t0 - placer.selT) < 0.05) return stretch(rv[i])
        }
        var right = 0, unsure = 0
        for (i = 0; i < rv.length; ++i) {
            if (rv[i].cause === "ok") ++right
            else if (rv[i].cause === "unknown" || rv[i].cause === "too_short") ++unsure
        }
        var found = rv.length - right - unsure
        return rv.length + (rv.length === 1 ? " stretch" : " stretches") + " between moved generators checked: "
            + right + " right, " + found + " explained, " + unsure + " unclear. Click a generator to read why."
    }

    function fmt(t) { var s = Math.max(0, Math.floor(t)); return Math.floor(s / 60) + ":" + (s % 60 < 10 ? "0" : "") + (s % 60) }
    function originLine() {
        if (!sel) return ""
        if (sel.state === "placed") return "Placed by you. Move it to correct it, then save again."
        if (sel.state === "auto") return "Placed automatically — learning already uses it. Correct it only if it is clearly off."
        if (sel.origin === "suggestion") return "Starts where the app thinks it fits (" + sel.confidenceWord + "). Pause on a landmark, then move the route until you sit on it."
        return "Starts in the middle of the map. Pause on a landmark, then move the route until you sit on it."
    }

    PageScroll {
        id: ps
        anchors.fill: parent
        contentMinHeight: page.wide ? page.workH : page.listH + page.gap + page.workH

    // ------------------------------------------------------------------ list of trials
    Card {
        id: listCard
        // even: crisp at 150 %
        width: page.wide ? Math.max(200, Math.min(260, 2 * Math.floor(page.boxW * 0.12))) : page.boxW
        height: page.wide ? page.workH : page.listH
        bodyNatural: 0
        eyebrow: "Recent trials"
        title: page.items.length ? page.items.length + (page.items.length === 1 ? " route" : " routes")
                                   + ((page.rs.waiting || 0) > 0 ? " · " + page.rs.waiting + " waiting" : "")
                                 : "No routes yet"
        Item {
            anchors.fill: parent
            ListView {
                id: list
                objectName: "routesList"
                width: parent.width - theme.scrollBar - 8
                height: parent.height - whyTxt.height - 12
                clip: true
                spacing: 4
                boundsBehavior: Flickable.StopAtBounds
                model: page.items
                ScrollBar.vertical: bar
                activeFocusOnTab: page.items.length > 0
                keyNavigationEnabled: true
                currentIndex: {
                    for (var i = 0; i < page.items.length; ++i)
                        if (page.sel && page.items[i].key === page.sel.key) return i
                    return -1
                }
                Keys.onUpPressed: if (currentIndex > 0) page.selKey = page.items[currentIndex - 1].key
                Keys.onDownPressed: if (currentIndex < page.items.length - 1) page.selKey = page.items[currentIndex + 1].key
                delegate: Item {
                    id: row
                    readonly property bool current: page.sel !== null && modelData.key === page.sel.key
                    width: ListView.view.width
                    height: 56
                    Accessible.role: Accessible.ListItem
                    Accessible.name: modelData.mapName + ", " + modelData.when + ", " + modelData.stateLabel
                    Rectangle {
                        anchors.fill: parent
                        radius: theme.radiusSmall
                        color: row.current ? theme.surface2 : rowHover.hovered ? theme.surfaceHover : "transparent"
                        border.width: row.current && list.activeFocus ? 2 : 0
                        border.color: theme.focusRing
                        Behavior on color { ColorAnimation { duration: 150 } }
                    }
                    Text {
                        x: 12; y: 9
                        width: parent.width - stateTag.width - 32
                        height: 18
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: modelData.mapName
                        color: theme.text
                        font.family: theme.font
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                    }
                    Text {
                        x: 12; y: 29
                        width: parent.width - 24
                        height: 16
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: modelData.when + " · " + modelData.duration
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 11
                    }
                    PlacementTag {
                        id: stateTag
                        x: parent.width - width - 10; y: 9
                        tagState: modelData.state
                    }
                    HoverHandler { id: rowHover; cursorShape: Qt.PointingHandCursor }
                    TapHandler { onTapped: { page.selKey = modelData.key; list.forceActiveFocus() } }
                }
            }
            ListFade { list: list; visible: list.visible && !list.atYEnd; width: list.width; y: list.height - height }
            SlimScrollBar { id: bar; x: parent.width - width; height: list.height }

            // empty / unavailable / loading / error: honest words, never a dead end
            Column {
                visible: page.items.length === 0
                anchors.centerIn: list
                width: parent.width - 16
                spacing: 6
                Text {
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    text: page.rs.state === "idle" ? "Looking for recorded trials…"
                        : page.rs.state === "error" ? "Could not read the trials"
                        : "Nothing to place yet"
                    color: theme.text
                    font.family: theme.font
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
                Text {
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    text: page.rs.state === "error" ? (page.rs.detail || "")
                        : "Play a trial in learn mode; its route shows up here afterwards."
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                    lineHeight: 1.2
                }
            }
            Text {
                id: whyTxt
                y: parent.height - height
                width: parent.width
                wrapMode: Text.WordWrap
                objectName: "mapLearnedLine"
                // what the selected trial's map has learned so far: changes when a route is saved or removed
                text: page.mapLearned !== "" ? "This map: " + page.mapLearned + "."
                    : "Placing a route teaches the app where the generators you worked on are. Once or twice per map is enough."
                color: page.mapLearned !== "" ? theme.textDim : theme.textMute
                font.family: theme.font
                font.pixelSize: 11
                lineHeight: 1.15
            }
        }
    }

    // ------------------------------------------------------------------ watch back + place
    Card {
        id: workCard
        objectName: "workCard"
        x: page.wide ? listCard.width + page.gap : 0
        y: page.wide ? 0 : listCard.height + page.gap
        width: 2 * Math.floor((page.boxW - x) / 2); height: page.workH
        bodyNatural: 0
        eyebrow: "Watch back and place"
        title: page.sel ? page.sel.mapName + " · " + page.sel.when : "Optional"
        actions: [
            PlacementTag {
                visible: page.sel !== null
                tagState: page.placeState
                long: true
            }
        ]

        Item {
            id: body
            anchors.fill: parent
            readonly property int gap: 16
            // three lines once generators were moved: why a stretch was off, and what its footage shows
            readonly property int summaryH: page.sel !== null && ((page.sel.start.pins || []).length > 1 || page.lost > 0 || !wide) ? 46 : 18
            readonly property int bottomH: summaryH + 8 + actionsRow.height
            readonly property int mainH: height - bottomH - 12
            // side by side down to the smallest window (568 px here): stacked, the map would be a strip
            readonly property bool wide: width >= 540
            // map column: half the width, no wider than the height it can use (it is about square)
            readonly property int mapW: wide ? Math.min(Math.floor((width - gap) / 2), mainH - 100) : width
            readonly property int leftW: wide ? width - gap - mapW : width
            readonly property int videoBlockH: wide ? mainH
                : Math.min(Math.round(width * 0.625), Math.round(mainH * 0.36)) + 32 + 8 + 44 + 10

            TrialPlayback {
                id: playback
                objectName: "trialPlayback"
                visible: page.sel !== null
                width: body.leftW
                height: body.videoBlockH
                pb: page.pbSel
                showList: body.wide
            }

            Item {
                id: mapCol
                visible: page.sel !== null
                x: body.wide ? body.leftW + body.gap : 0
                y: body.wide ? 0 : body.videoBlockH + 12
                width: body.mapW
                height: body.wide ? body.mainH : body.mainH - y

                RoutePlacer {
                    id: placer
                    objectName: "routePlacer"
                    width: parent.width
                    height: parent.height - caption.height - nudges.height - 16
                    route: page.sel || ({})
                    view: page.view
                    pb: page.pbSel
                    cursor: page.pbMine ? bridge.playCursor : ({})
                    check: page.check
                    bender: (x0, y0, psi, size, pins) => bridge.bendRoute(page.sel ? page.sel.key : "", x0, y0, psi, size, pins)
                    notPlaced: page.sel !== null && page.sel.state === "waiting" && !page.changed
                    onEdited: {
                        // the first route of the list was picked by nobody: from now on this one is, even if a
                        // newer trial comes in above it
                        if (page.selKey === "" && page.sel) page.selKey = page.sel.key
                        page.discard = false
                        checkTimer.restart()
                    }
                    onSeekRequested: (t) => bridge.seekPlayback(t)
                    onPlayToggleRequested: bridge.togglePlaying()
                }
                // the map's clock: the same trial time as the video, and what "you" means right now
                Text {
                    id: caption
                    objectName: "mapCaption"
                    y: placer.height + 8
                    width: parent.width
                    height: 16
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    readonly property var cu: page.pbMine ? bridge.playCursor : ({})
                    text: placer.frozen ? "The route can be changed once the recorded path is loaded."
                        : !page.pbMine || page.pb.state !== "ready" ? page.originLine()
                        : page.fmt(bridge.playPos) + " · " + (cu.known === true && !placer.youInView
                            ? "You are off the map at this moment — move the route"
                            : (cu.note || "") !== ""
                            ? cu.note + " — the camera is not yours, so the heading is not shown"
                            : placer.selStop !== null ? (placer.selPinned
                                ? placer.stopName(placer.selStop) + " is where you put it; the path follows"
                                : "Drag " + placer.stopName(placer.selStop).toLowerCase() + " to where it really was")
                            : "You at this moment. Drag a generator to where it really was")
                    color: theme.textMute
                    font.family: theme.font
                    font.pixelSize: 11
                }
                Item {
                    id: nudges
                    y: caption.y + caption.height + 8
                    width: parent.width
                    // narrow: undo / redo go to a third row (and the size value under its buttons)
                    readonly property bool wrapUndo: turnRow.width + 12 + undoRow.width > width
                    readonly property bool wrapSize: sizeButtons.width + 12 + sizeValue.implicitWidth > width
                    height: 72 + (wrapUndo || wrapSize ? 40 : 0)
                    readonly property bool on: page.sel !== null && placer.hasMap && !page.busy && !placer.frozen
                    // size: the second row, with the value beside the buttons that change it
                    Row {
                        id: sizeButtons
                        objectName: "sizeRow"
                        y: 40
                        spacing: 4
                        ActionButton { objectName: "sizeDownBig"; text: "−10%"; pad: 16; enabledLook: nudges.on && placer.size > placer.sizeMin; Accessible.name: "Make the route 10 percent smaller"; onClicked: placer.nudgeSize(-0.1) }
                        ActionButton { text: "−2%"; pad: 16; enabledLook: nudges.on && placer.size > placer.sizeMin; Accessible.name: "Make the route 2 percent smaller"; onClicked: placer.nudgeSize(-0.02) }
                        ActionButton { text: "+2%"; pad: 16; enabledLook: nudges.on && placer.size < placer.sizeMax; Accessible.name: "Make the route 2 percent larger"; onClicked: placer.nudgeSize(0.02) }
                        ActionButton { text: "+10%"; pad: 16; enabledLook: nudges.on && placer.size < placer.sizeMax; Accessible.name: "Make the route 10 percent larger"; onClicked: placer.nudgeSize(0.1) }
                    }
                    Text {
                        id: sizeValue
                        objectName: "sizeReadout"
                        x: nudges.wrapSize ? 0 : nudges.width - width
                        y: nudges.wrapSize ? 80 : 40
                        height: 32
                        verticalAlignment: Text.AlignVCenter
                        text: "Size " + Math.round(placer.size * 100) + "%"
                        color: theme.text
                        font.family: theme.font
                        font.pixelSize: 12
                    }
                    Row {
                        id: turnRow
                        spacing: 4
                        ActionButton { text: "−90°"; pad: 16; enabledLook: nudges.on; Accessible.name: "Turn 90 degrees left"; onClicked: placer.nudgeTurn(-90) }
                        ActionButton { text: "−5°"; pad: 16; enabledLook: nudges.on; Accessible.name: "Turn 5 degrees left"; onClicked: placer.nudgeTurn(-5) }
                        ActionButton { text: "+5°"; pad: 16; enabledLook: nudges.on; Accessible.name: "Turn 5 degrees right"; onClicked: placer.nudgeTurn(5) }
                        ActionButton { text: "+90°"; pad: 16; enabledLook: nudges.on; Accessible.name: "Turn 90 degrees right"; onClicked: placer.nudgeTurn(90) }
                    }
                    Row {
                        id: undoRow
                        x: nudges.width - width
                        y: nudges.wrapUndo ? (nudges.wrapSize ? 80 : 80) : 0
                        spacing: 4
                        IconButton { objectName: "undoPlacement"; glyph: "undo"; label: "Undo"; enabledLook: nudges.on && placer.canUndo; onClicked: placer.undo() }
                        IconButton { objectName: "redoPlacement"; glyph: "redo"; label: "Redo"; enabledLook: nudges.on && placer.canRedo; onClicked: placer.redo() }
                    }
                }
            }

            Text {
                visible: page.sel === null
                width: parent.width
                height: body.mainH
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                wrapMode: Text.WordWrap
                text: "A trial's route appears here once there is one. Nothing here is ever needed to play."
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 13
            }

            // ---------------------------------------------------------- how it sits, in one line
            Text {
                id: summary
                objectName: "placementSummary"
                visible: page.sel !== null
                y: body.mainH + 12
                width: parent.width
                height: body.summaryH
                verticalAlignment: Text.AlignVCenter
                wrapMode: Text.WordWrap
                maximumLineCount: body.summaryH > 18 ? 3 : 1
                elide: Text.ElideRight
                text: page.busy ? "Saving and re-learning the map…"
                    : (page.rs.detail || "") !== "" ? page.rs.detail
                    : page.lostLine !== "" ? page.lostLine
                    : page.reviewLine !== "" ? page.reviewLine
                    : (page.check.line || "") !== "" ? page.check.line
                    : "Move the route inside the outline; this line tells you how it sits."
                color: (page.rs.detail || "") !== "" && !page.busy ? theme.warn
                     : page.lostLine !== "" ? theme.warn
                     : page.reviewLine !== "" ? theme.text
                     : page.check.level === "warn" ? theme.warn : theme.textDim
                font.family: theme.font
                font.pixelSize: 12
            }

            // ---------------------------------------------------------- actions
            Item {
                id: actionsRow
                visible: page.sel !== null
                y: summary.y + summary.height + 8
                width: parent.width
                // narrow: Save goes to a second line, with the stop / suggestion buttons left of it
                readonly property bool twoLines: leftActs.width + 24 + saveBtn.width > width
                readonly property real midLeft: twoLines ? 0 : leftActs.width
                readonly property real midY: twoLines ? 40 : 0
                readonly property real midRoom: saveBtn.x - midLeft - 24
                height: twoLines ? 72 : 32
                readonly property bool on: page.sel !== null && placer.hasMap && !page.busy
                readonly property bool editable: on && !placer.frozen
                readonly property var sugs: page.pbSel.state === "ready" ? (page.pbSel.suggestions || []) : []
                Row {
                    id: leftActs
                    spacing: 6
                    ActionButton {
                        id: removeBtn
                        objectName: "removeRoute"
                        visible: page.sel !== null && page.sel.state === "placed"
                        text: "Remove placement"
                        enabledLook: actionsRow.on
                        onClicked: { page.discard = true; bridge.unplaceRoute(page.sel.session, page.sel.trial) }
                    }
                    ActionButton {
                        objectName: "resetPlacement"
                        text: "Reset"
                        enabledLook: actionsRow.editable && page.changed
                        Accessible.name: "Back to where it started"
                        onClicked: { placer.mark(false); placer.place(page.sel.start, page.sel.state !== "placed", page.sel.centroid); page.sugIdx = -1; checkTimer.restart() }
                    }
                }
                // the selected generator / exit gate: say it is right as it is, or put it back on the route
                Row {
                    id: pinRow
                    objectName: "stopActions"
                    visible: placer.selStop !== null && page.pbMine
                    x: actionsRow.midLeft + Math.max(actionsRow.twoLines ? 0 : 6, Math.round((saveBtn.x - actionsRow.midLeft - width) / 2))
                    y: actionsRow.midY
                    spacing: 8
                    Text {
                        visible: implicitWidth + 130 <= actionsRow.midRoom
                        height: 32
                        verticalAlignment: Text.AlignVCenter
                        text: placer.selStop !== null ? placer.stopName(placer.selStop) : ""
                        color: theme.text
                        font.family: theme.font
                        font.pixelSize: 12
                    }
                    ActionButton {
                        objectName: "stopPin"
                        pad: 16
                        text: placer.selPinned ? "Put back" : "It is right here"
                        enabledLook: actionsRow.editable
                        Accessible.name: placer.selPinned ? "Put this stop back on the recorded route" : "This stop is already in the right place"
                        onClicked: placer.selPinned ? placer.unpin(placer.selStop) : placer.pinHere(placer.selStop)
                    }
                }
                // the offline alignment's candidate placements, as starting points (never saved by themselves)
                Row {
                    id: sugRow
                    objectName: "suggestions"
                    visible: !pinRow.visible && actionsRow.sugs.length > 0 && width <= actionsRow.midRoom
                    x: actionsRow.midLeft + Math.round((saveBtn.x - actionsRow.midLeft - width) / 2)
                    y: actionsRow.midY
                    spacing: 4
                    IconButton {
                        glyph: "left"; label: "Previous suggestion"
                        enabledLook: actionsRow.editable
                        onClicked: {
                            var n = actionsRow.sugs.length
                            page.sugIdx = page.sugIdx <= 0 ? n - 1 : page.sugIdx - 1
                            placer.setPlacement(actionsRow.sugs[page.sugIdx])
                        }
                    }
                    Text {
                        height: 32
                        verticalAlignment: Text.AlignVCenter
                        text: page.sugIdx < 0 ? "Suggestions (" + actionsRow.sugs.length + ")"
                            : "Suggestion " + (page.sugIdx + 1) + " of " + actionsRow.sugs.length + " · " + actionsRow.sugs[page.sugIdx].word
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 12
                    }
                    IconButton {
                        glyph: "right"; label: "Next suggestion"
                        enabledLook: actionsRow.editable
                        onClicked: {
                            page.sugIdx = (page.sugIdx + 1) % actionsRow.sugs.length
                            placer.setPlacement(actionsRow.sugs[page.sugIdx])
                        }
                    }
                }
                ActionButton {
                    id: saveBtn
                    objectName: "placeRoute"
                    x: actionsRow.width - width
                    y: actionsRow.midY
                    text: page.sel !== null && page.sel.state === "placed" ? "Save placement" : "Place route here"
                    primary: true
                    minWidth: 140
                    enabledLook: actionsRow.editable && (page.changed || page.lost > 0 || page.sel.state !== "placed")
                    onClicked: bridge.placeRoute(page.sel.session, page.sel.trial, placer.x0, placer.y0, placer.psi, placer.size, placer.pins)
                }
            }
        }
    }
    }
}
