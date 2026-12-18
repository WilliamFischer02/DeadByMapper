import QtQuick
import QtQuick.Controls.Basic

// Routes page (outside trials, entirely optional): watch a recorded trial back and put its route on
// the map, which teaches the app where the generators you worked on are.
// Left: recent trials (newest first, with who placed it; "Not saved" while edits are kept). Right: the trial's video
// and its map SIDE BY SIDE (stacked when narrow), one clock for both. The map is an EDITOR (M16, ui/route_editor.py):
// keyframes ("I was here" + drag), pieces between carries, one marker per generator, undo with words, guesses to pick,
// and "Help me place it" (one still at a time, the route hidden). Under the map: the selection's controls; under all:
// one line with what is wrong and what to do, and save / remove. Unsaved work is never thrown away: the bridge keeps
// each route's session while it holds changes (list reloads, other trials).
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
    // the trial list beside the work only on a wide window; below that it is one button away ("All trials"), so the
    // map gets the width (the owner's side screen: 1024 x 697)
    readonly property bool listDocked: wide && boxW >= theme.bpRoutesList
    property bool listOpen: false
    // "Large picture": the picture takes the wide column, the map the narrow one - remembered while the app runs
    property bool bigPicture: false
    // a window under 1000 px high gives the editor the whole height: no eyebrow here, and the dashboard drops its
    // subtitle and footer line while a route is open (DashboardWindow: routesFocus)
    readonly property bool roomy: Window.height <= 0 || Window.height >= theme.bpRoutesRoomy
    readonly property bool wantsRoom: sel !== null && !roomy
    // the work card needs this much to show video, map and both button rows (more when they wrap)
    readonly property int workMin: !body.wide ? body.stackNeed + 90 : wide ? 560 : 900
    readonly property real workH: wide ? Math.max(ps.height, workMin) : Math.max(ps.height - listH - gap, workMin)
    readonly property var rs: bridge.routes || ({})
    readonly property var items: rs.items || []
    readonly property bool busy: rs.busy === true
    property string selKey: ""
    readonly property var sel: {
        for (var i = 0; i < items.length; ++i)
            if (items[i].key === selKey) return items[i]
        for (i = 0; i < items.length; ++i) if (!items[i].rejected) return items[i]  // never opens on a rejected one
        return items.length ? items[0] : null
    }
    property var view: ({})
    readonly property var pb: bridge.playback || ({})
    readonly property bool pbMine: sel !== null && pb.key === sel.key
    readonly property var pbSel: pbMine ? pb : ({})

    // ---- the editor (ui/route_editor.py through bridge.routeEdit): ALL geometry is Python's; `ev` is what to draw
    property var ev: ({})
    property string evKey: ""
    property var later: null       // a drag's newest request: sent once per frame
    property bool hintOpen: false  // the three-step hint, opened again from Help
    readonly property var gd: ev.ok ? (ev.guide || ({})) : ({})
    readonly property bool blind: gd.blind === true
    readonly property bool rejected: sel !== null && sel.rejected === true
    readonly property int rejectedCount: items.filter(r => r.rejected).length
    readonly property bool editable: sel !== null && !rejected && ev.ok === true && placer.hasMap && !busy && ev.compare !== true
    readonly property bool dirty: ev.ok === true && ev.dirty === true
    readonly property var dirtyKeys: bridge.editDirty || []

    // ---- "What is this?" (learning/sights.py, SightsCard): a few kept pictures of this trial to name, in their own
    // collapsed card that only the player opens; never during a trial, never for a rejected trial, never while a
    // question of "Help me place it" is open. Open, it takes the picture's place (the wide column), the map stays.
    property bool sightsOpen: false
    readonly property var sv: bridge.sights || ({})
    readonly property bool sightsOffered: sel !== null && !rejected && !blind && gd.on !== true && bridge.playAllowed
                                          && sv.key === sel.key && sv.state === "ready" && (sv.count || 0) > 0
    readonly property bool sightsShown: sightsOffered && sightsOpen
    onSightsShownChanged: if (sightsShown && bridge.playing) bridge.togglePlaying()
    onSightsOfferedChanged: if (!sightsOffered) sightsOpen = false  // a trial, a rejection, a question: closed after it

    function open() {
        if (!sel) { ev = ({}); evKey = ""; sightsOpen = false; bridge.openSights("", 0); return }
        if (sel.key !== evKey) {
            view = bridge.routeMap(sel.mapId)
            placer.sel = ""
            placer.guidePick = null
            placer.fit()
            sightsOpen = false  // another trial: its pictures are offered, not opened
        }
        evKey = sel.key
        ev = bridge.routeEdit(sel.key, "open", sel)
        bridge.openPlayback(sel.session, sel.trial)
        bridge.openSights(sel.session, sel.trial)
    }
    onSelChanged: open()
    function edit(op, args, isLater) {
        if (!evKey || rejected) return  // a rejected route is looked at, not worked on
        if (isLater) { later = { op: op, args: args }; if (!frame.running) frame.start(); return }
        flush()
        take(bridge.routeEdit(evKey, op, args || ({})))
    }
    function flush() {
        if (later === null) return
        var l = later
        later = null
        take(bridge.routeEdit(evKey, l.op, l.args))
    }
    function take(v) {
        ev = v
        if (v.ok && (v.select || "") !== "") placer.sel = v.select
        if (v.ok && v.keyCount >= 2 && !bridge.routesHintDone) bridge.setRoutesHintDone(true)  // done once: not shown again
        if (selKey === "" && sel) selKey = sel.key  // the first route of the list is picked by nobody: now it is
    }
    Timer { id: frame; interval: 16; onTriggered: page.flush() }
    Connections {
        target: bridge
        // the session changed by itself (its timed route, its guesses, the next question arrived)
        function onEditSeqChanged() { if (page.evKey !== "" && page.later === null) page.ev = bridge.routeEdit(page.evKey, "view", ({})) }
        // a question's few seconds: playing past them goes back to their start
        function onPlayPosChanged() {
            if (page.blind && page.gd.to > 0 && bridge.playPos > page.gd.to + 0.05) {
                if (bridge.playing) bridge.togglePlaying()
                bridge.seekPlayback(page.gd.from)
            }
        }
    }
    // a new question: its moment on the video, paused, and no answer yet
    property real askedT: -1
    onGdChanged: {
        var t = gd.t === undefined ? -1 : gd.t
        if (t >= 0 && Math.abs(t - askedT) > 0.005) {
            askedT = t
            placer.guidePick = null
            if (bridge.playing) bridge.togglePlaying()
            bridge.seekPlayback(t)
        } else if (t < 0) askedT = -1
    }
    // "on screen" = this page is the one shown AND its window is not minimised or hidden: nothing is
    // decoded for a dashboard nobody can see
    readonly property bool onScreen: visible && Window.visibility !== Window.Hidden
                                     && Window.visibility !== Window.Minimized
    onOnScreenChanged: { bridge.setPlaybackActive(onScreen); if (onScreen) bridge.refreshRoutes() }
    Component.onCompleted: bridge.setPlaybackActive(onScreen)

    function keyframeHere() {
        if (!editable || blind) return
        if (bridge.playing) bridge.togglePlaying()
        edit("add_key", { t: bridge.playPos })
    }
    Shortcut { sequence: "K"; enabled: page.onScreen && page.editable && !page.blind && !placer.activeFocus; onActivated: page.keyframeHere() }
    Shortcut { sequences: [StandardKey.Undo]; enabled: page.onScreen && page.editable && !placer.activeFocus; onActivated: page.edit("undo") }
    Shortcut { sequences: [StandardKey.Redo]; enabled: page.onScreen && page.editable && !placer.activeFocus; onActivated: page.edit("redo") }

    // placed / not placed / not saved - in words, with a shape (PlacementTag)
    readonly property string placeState: !sel ? "" : rejected ? "rejected" : dirty ? "changed"
        : sel.state === "placed" ? "placed" : sel.state === "auto" ? "auto" : "waiting"

    readonly property string mapLearned: sel ? ((page.rs.progress || {})[sel.mapId] || "") : ""
    // moved generators the app could not find again (the trial was analysed anew): said once, gone with the next save
    readonly property int lost: sel !== null && sel.lostPins > 0 ? sel.lostPins : 0

    // why the path was off around the selected generator, or how many stretches were looked at: what the app
    // found in the recording once generators were moved and saved (learning/learners/leg_review.py); only while
    // the app is at it or about to be (a deleted recording is never looked at again)
    readonly property bool learning: {
        var lv = bridge.learn || ({})
        return lv.auto !== false && (lv.pending > 0 || lv.digestState === "digesting" || lv.digestState === "waiting")
    }
    function stretch(r) {
        return r.text + (r.footage ? " " + r.footage : r.look && learning ? " Looking at the footage\u2026" : "")
    }
    readonly property string reviewLine: {
        if (!sel || dirty) return ""
        var rv = sel.reviews || [], i
        if (sel.reviewPending === true)
            return learning ? "Looking for why the path was off between the generators you moved\u2026" : ""
        if (!rv.length) return ""
        var picked = placer.selObject !== null ? placer.selObject.visits : []
        for (var j = 0; j < picked.length; ++j) {
            for (i = 0; i < rv.length; ++i) if (Math.abs(rv[i].t1 - picked[j]) < 0.05) return stretch(rv[i])
            for (i = 0; i < rv.length; ++i) if (Math.abs(rv[i].t0 - picked[j]) < 0.05) return stretch(rv[i])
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
    // how the route came to be where it is, in words (a guess is always called a guess)
    function originLine() {
        if (!sel || !ev.ok) return ""
        if (ev.origin === "placed" && ev.savedGuess)
            return "Saved as the program's guess: it counts less until you move something."
        if (ev.origin === "placed") return "Placed by you. Saving again is the only thing that changes what the map learns."
        if (sel.state === "auto") return "Placed automatically. Correct it only if it is clearly off."
        if (ev.origin === "proposal") {
            var p = (ev.proposals || []).filter(q => q.active)[0]
            return "Guess " + (p ? (p.i + 1) + ", " + p.word : "") + (p && p.why ? ": " + p.why : ".")
                + (ev.accepted ? " You said it is right: Save teaches the map." : " Nothing is learned until you change it or say it is right.")
        }
        return "Starts in the middle of the map. Pause in a corner, press \u201cI was here\u201d, drag the point there."
    }
    // a trial nobody placed and nothing changed yet: "Help me place it" is the primary action, beside the guesses
    readonly property bool helpFirst: sel !== null && sel.state !== "placed" && !rejected && !dirty && ev.timed === true
                                      && gd.on !== true && !blind
    // ONE line under the map: what is wrong and what to do, else how it sits
    readonly property string summaryLine: {
        if (!sel) return ""
        if (busy) return "Saving and re-learning the map\u2026"
        if (rejected) return (rs.detail || "") !== "" ? rs.detail
            : "Rejected: the app no longer learns from it. \u201cUse again\u201d takes this back, but its video and pictures are the first to be deleted when space runs out."
        if (ev.ok === false && (ev.reason || "") !== "") return ev.reason
        if ((ev.message || "") !== "") return ev.message
        if ((rs.detail || "") !== "") return rs.detail
        if (blind) return gd.wait ? "Finding the moment that helps most\u2026" : "The route is hidden while you answer, so it cannot sway you."
        if (lost > 0 && !dirty) return (lost === 1 ? "One generator you moved is" : lost + " generators you moved are")
            + " back on the recorded path, because this trial was analysed again. Move it again if it is wrong, or just save."
        if (reviewLine !== "") return reviewLine
        if ((ev.guessLine || "") !== "") return ev.guessLine  // a guess nobody placed: one calm line, no warnings
        var iss = ev.issues || []
        if (iss.length) return "\u26a0 " + iss[0].text + (iss[0].advice ? " " + iss[0].advice : "")
            + (iss.length > 1 ? "  (" + (iss.length - 1) + " more, marked on the map)" : "")
        var chk = ev.check && (ev.check.line || "") !== "" ? ev.check.line + ((ev.scaleWords || "") !== "" ? " " + ev.scaleWords : "") : ""
        if (chk !== "" && ev.check.level === "warn") return chk
        if ((ev.sizeLine || "") !== "") return ev.sizeLine  // every piece strained alike: the trial's size, said once
        if (chk !== "") return chk
        return originLine()
    }
    readonly property bool summaryWarn: !busy && !rejected && ((ev.message || "") !== "" || (ev.issues || []).length > 0
                                                  || (rs.detail || "") !== "" || (lost > 0 && !dirty)
                                                  || (!!ev.check && ev.check.level === "warn" && (ev.guessLine || "") === ""))

    PageScroll {
        id: ps
        anchors.fill: parent
        contentMinHeight: page.wide ? page.workH : page.listH + page.gap + page.workH

    // ------------------------------------------------------------------ list of trials
    Card {
        id: listCard
        // even: crisp at 150 %
        // docked: a column beside the work; else, on a wide page, opened over it by "All trials" (closed by a pick)
        visible: !page.wide || page.listDocked || page.listOpen
        z: page.listDocked ? 0 : 2
        width: page.wide ? (page.listDocked ? Math.max(200, Math.min(260, 2 * Math.floor(page.boxW * 0.12))) : 300) : page.boxW
        height: page.wide ? page.workH : page.listH
        bodyNatural: 0
        eyebrow: "Recent trials"
        title: page.items.length ? (page.items.length - page.rejectedCount) + (page.items.length - page.rejectedCount === 1 ? " route" : " routes")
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
                        color: modelData.rejected ? theme.textMute : theme.text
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
                        tagState: !modelData.rejected && page.dirtyKeys.indexOf(modelData.key) >= 0 ? "changed" : modelData.state
                    }
                    HoverHandler { id: rowHover; cursorShape: Qt.PointingHandCursor }
                    TapHandler { onTapped: { page.selKey = modelData.key; page.listOpen = false; list.forceActiveFocus() } }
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
        x: page.wide && page.listDocked ? listCard.width + page.gap : 0
        y: page.wide ? 0 : listCard.height + page.gap
        width: 2 * Math.floor((page.boxW - x) / 2); height: page.workH
        bodyNatural: 0
        eyebrow: !page.roomy ? "" : page.blind ? "Where were you here?" : "Watch back and place"
        title: page.sel ? page.sel.mapName + " · " + page.sel.when : "Optional"
        actions: [
            Row {
                spacing: 8
                PlacementTag {
                    visible: page.sel !== null
                    tagState: page.placeState
                    long: true
                }
                ActionButton {
                    objectName: "rejectRecording"
                    visible: page.sel !== null && !page.blind
                    height: 28
                    pad: 12
                    text: page.rejected ? "Use again" : "Reject"
                    enabledLook: !page.busy && bridge.playAllowed
                    Accessible.name: page.rejected ? "Use this recording again: the app learns from it like before"
                        : "Reject this recording: nothing is learned from it any more. You can take this back."
                    onClicked: {
                        page.selKey = page.sel.key  // stays on it: the way back is the same button
                        bridge.rejectRoute(page.sel.session, page.sel.trial, !page.rejected)
                    }
                }
                ActionButton {
                    objectName: "allTrials"
                    visible: page.wide && !page.listDocked
                    height: 28
                    pad: 12
                    checked: page.listOpen
                    text: page.listOpen ? "Close the list" : "All trials (" + page.items.length + ")"
                    Accessible.name: "Show the list of recorded trials"
                    onClicked: page.listOpen = !page.listOpen
                }
            }
        ]

        Item {
            id: body
            anchors.fill: parent
            readonly property int gap: 16
            // the work area keeps its size while a press on the map lasts (a row that wraps when the route becomes
            // "changed" mid-drag would move the map under the mouse)
            readonly property int freeMainH: height
            property int heldMainH: 0
            onFreeMainHChanged: if (!placer.gestureOn) heldMainH = freeMainH
            Component.onCompleted: heldMainH = freeMainH
            readonly property int mainH: placer.gestureOn ? heldMainH : freeMainH
            // side by side while the map keeps 360 px beside the left column; narrower, stacked (the page scrolls):
            // side by side there, the map would be a strip
            readonly property bool wide: width >= leftMin + gap + 360
            // what the wide column holds (docs/UI_DESIGN.md "Routes"): the MAP while a route is edited (it is the work;
            // a small picture is enough to recognise a place), the picture when asked ("Large picture", a click on
            // it), both alike while a question is open (the picture to recognise, the map to click)
            readonly property string mode: page.blind || page.gd.on === true ? "guide" : page.sightsShown ? "sights"
                                         : page.bigPicture ? "picture" : "map"
            readonly property int captionH: 16 + 6
            readonly property int leftMin: 340
            readonly property int mapW: !wide ? width
                : mode === "guide" ? Math.floor((width - gap) / 2)
                : mode === "picture" || mode === "sights" ? Math.max(260, Math.floor((width - gap) * 0.4))
                : Math.max(260, Math.min(width - gap - leftMin, mainH - captionH))
            readonly property int leftW: wide ? width - gap - mapW : width
            // the left column, top to bottom: guesses and page actions, the picture with its timeline (and the
            // moments while there is room), the selection's controls or the question, one line of words, save
            readonly property int topH: topRow.visible ? topRow.height + 8 : 0
            // the pictures' card: a strip while closed (the playback keeps the rest), the picture's place while open
            readonly property int sightsH: page.sightsOffered && !page.sightsShown ? sightsCard.headH + 8 : 0
            readonly property int panelH: panel.height > 0 ? panel.height + 8 : 0
            readonly property int bottomH: summary.height + 8 + actionsRow.height
            // stacked (a narrow window, the page scrolls): picture, map, controls - every height from the width
            readonly property int stackVideoH: Math.round(width * playback.aspect) + 32 + 8 + 44 + 10
            // from the width only (the card's height follows from it; the rows' own heights would make a loop): the
            // guesses (two lines), the picture, the map, room for the controls, the words and Save
            readonly property int stackNeed: 72 + (page.sightsShown ? sightsCard.naturalOpenH : stackVideoH + sightsH)
                                             + 12 + width + captionH + 8 + 230

            // ---------------------------------------------------------- guesses and the page's own actions
            Flow {
                id: topRow
                objectName: "proposals"
                visible: page.sel !== null && !page.rejected && !page.blind && page.ev.ok === true && page.ev.timed === true
                         && !page.sightsShown
                width: body.leftW
                spacing: 4
                // on a trial nobody placed, the main way in: two good points per piece bring a guess from ~40 m
                // to a few metres (measured, M16 outlook)
                ActionButton {
                    objectName: "helpMePlaceTop"
                    visible: page.helpFirst
                    height: 28
                    pad: 12
                    primary: true
                    text: "Help me place it"
                    enabledLook: page.editable && page.gd.canStart === true
                    Accessible.name: "Help me place it: the app shows a moment and asks where you were"
                    onClicked: page.edit("guide_start")
                }
                Text {
                    objectName: "lookingForPlacement"
                    height: 28
                    verticalAlignment: Text.AlignVCenter
                    visible: page.ev.looking === true && (page.ev.proposals || []).length === 0
                    text: "Looking for the best placement\u2026"
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 12
                }
                Repeater {
                    model: (page.ev.proposals || []).slice(0, body.leftW >= 420 ? 3 : 2)
                    ActionButton {
                        objectName: "proposal" + index
                        height: 28
                        pad: 10
                        checked: modelData.active
                        text: (index + 1) + " · " + modelData.word
                        enabledLook: page.editable
                        Accessible.name: "Guess " + (index + 1) + ", " + modelData.word + ". " + (modelData.reasons || []).join(" ")
                        onClicked: page.edit("proposal", { i: modelData.i })
                    }
                }
                ActionButton {
                    // our own guess is never saved with one click: the player vouches for it first
                    objectName: "acceptGuess"
                    visible: page.ev.canAccept === true
                    height: 28
                    pad: 10
                    text: "This is right"
                    enabledLook: page.editable
                    Accessible.name: "This guess is right: allow saving it, which teaches the map"
                    onClicked: page.edit("accept")
                }
                ActionButton {
                    objectName: "bestFit"
                    visible: !page.helpFirst || page.ev.playerKeys >= 2
                    height: 28
                    pad: 10
                    text: "Fit to my keyframes"
                    enabledLook: page.editable && page.ev.playerKeys >= 2
                    Accessible.name: "Keep my keyframes and find the placement that fits them best"
                    onClicked: page.edit("best_fit")
                }
                ActionButton {
                    objectName: "helpMePlace"
                    visible: page.gd.on !== true && !page.helpFirst
                    height: 28
                    pad: 10
                    text: "Help me place it"
                    enabledLook: page.editable && page.gd.canStart === true
                    Accessible.name: "Help me place it: the app shows a moment and asks where you were"
                    onClicked: page.edit("guide_start")
                }
                IconButton {
                    objectName: "routesHelp"
                    width: 28; height: 28
                    glyph: "help"  // no vector glyph: the "?" below
                    label: "Show the three steps again"
                    enabledLook: page.sel !== null
                    onClicked: page.hintOpen = !page.hintOpen
                    Text { anchors.centerIn: parent; text: "?"; color: theme.text; font.family: theme.font; font.pixelSize: 14; font.weight: Font.DemiBold }
                }
                ActionButton {
                    objectName: "swapPicture"
                    visible: body.wide
                    height: 28
                    pad: 10
                    text: page.bigPicture ? "Large map" : "Large picture"
                    Accessible.name: page.bigPicture ? "Make the map large again" : "Make the picture large (the map gets small)"
                    onClicked: page.bigPicture = !page.bigPicture
                }
            }

            SightsCard {
                id: sightsCard
                visible: page.sightsOffered
                y: body.topH
                width: body.leftW
                // open beside the map: its own height, at most what the column has (the picture shrinks first)
                height: !page.sightsShown ? headH
                    : body.wide ? Math.min(naturalOpenH, Math.max(headH + 160, body.mainH - y - body.bottomH - 8))
                    : naturalOpenH
                sv: page.sv
                open: page.sightsShown
                enabledLook: !page.busy
                onToggled: {
                    page.sightsOpen = !page.sightsOpen
                    if (!page.sightsOpen) playback.forceActiveFocus()
                }
                onAnswered: (picture, what) => bridge.answerSight(picture, what)
                onTookBack: (picture) => bridge.takeBackSight(picture)
            }

            TrialPlayback {
                id: playback
                objectName: "trialPlayback"
                visible: page.sel !== null && !page.sightsShown
                y: body.topH + body.sightsH
                width: body.leftW
                // with the moments: all the height there is; without: the picture and its timeline, the question
                // right under it (the guided mode), Save in the corner
                readonly property int natural: Math.round(width * playback.aspect) + 32 + 8 + 44 + 10
                readonly property int room: Math.max(184, body.mainH - body.topH - body.sightsH - body.panelH - body.bottomH)
                height: !body.wide ? body.stackVideoH : showList ? room : Math.min(room, natural)
                pb: page.pbSel
                showList: body.wide && body.mode === "map" && inspector.what === ""
                keys: (page.ev.anchors || []).filter(a => !a.object && !a.handle && a.source !== "auto")
                canKey: page.editable && page.ev.timed === true && !page.blind
                winFrom: page.blind && page.gd.from >= 0 ? page.gd.from : -1
                winTo: page.blind && page.gd.to >= 0 ? page.gd.to : -1
                pickedKey: placer.selAnchor !== null ? placer.selAnchor.t : -1
                onKeyframeRequested: page.keyframeHere()
                onPictureTapped: if (body.wide && body.mode !== "guide") page.bigPicture = !page.bigPicture
                onKeyPicked: (t) => {
                    placer.sel = "anchor:" + t
                    bridge.seekPlayback(t)
                    if (placer.selAnchor !== null) placer.show(placer.selAnchor.x, placer.selAnchor.y)
                }
            }

            Item {
                id: mapCol
                visible: page.sel !== null
                x: body.wide ? body.leftW + body.gap : 0
                y: body.wide ? 0 : (page.sightsShown ? sightsCard.y + sightsCard.height : playback.y + playback.height) + 12
                width: body.mapW
                height: body.wide ? body.mainH : body.width + body.captionH

                RoutePlacer {
                    id: placer
                    objectName: "routePlacer"
                    readonly property real freeW: parent.width
                    readonly property real freeH: Math.max(120, parent.height - body.captionH)
                    onFreeWChanged: if (!gestureOn) heldW = freeW
                    onFreeHChanged: if (!gestureOn) heldH = freeH
                    onGestureOnChanged: if (!gestureOn) { heldW = freeW; heldH = freeH; body.heldMainH = body.freeMainH }
                    Component.onCompleted: { heldW = freeW; heldH = freeH }
                    width: gestureOn ? heldW : freeW  // the map keeps its scale while a press lasts
                    height: gestureOn ? heldH : freeH
                    ev: page.ev
                    view: page.view
                    pb: page.pbSel
                    cursor: page.pbMine ? bridge.playCursor : ({})
                    onEditRequested: (op, args, isLater) => page.edit(op, args, isLater)
                    onSeekRequested: (t) => bridge.seekPlayback(t)
                    onPlayToggleRequested: bridge.togglePlaying()
                    onKeyframeRequested: page.keyframeHere()
                    onCompareRequested: (on) => page.edit("compare", { on: on })
                    onGuideConfirm: if (placer.guidePick !== null) page.edit("guide_answer", placer.guidePick)
                }

                // first use: three steps, until done once (two keyframes) or put away; Help opens it again
                Rectangle {
                    id: hint
                    objectName: "routesHint"
                    visible: page.sel !== null && !page.rejected && page.ev.ok === true && page.ev.timed === true && !page.blind
                             && (page.hintOpen || !bridge.routesHintDone) && placer.height >= 200
                    x: placer.x + 8; y: placer.y + 8
                    width: Math.min(placer.width - 60, 340)
                    height: hintCol.height + 20
                    radius: theme.radiusSmall
                    color: theme.surface2
                    border.color: theme.hairlineStrong
                    border.width: 1
                    Column {
                        id: hintCol
                        x: 10; y: 10
                        width: parent.width - 20
                        spacing: 6
                        Repeater {
                            model: ["Pause the video where you know where you were, ideally in a corner of the map.",
                                    "Press “I was here” (K): a point appears on the route.",
                                    "Drag it to where you really were. Do the same in two or three places on each piece: the route falls into place."]
                            Row {
                                spacing: 8
                                Rectangle {
                                    width: 18; height: 18; radius: 9
                                    color: "transparent"
                                    border.color: theme.player
                                    border.width: 1.5
                                    Text { anchors.centerIn: parent; text: index + 1; color: theme.text; font.family: theme.font; font.pixelSize: 11; font.weight: Font.DemiBold }
                                }
                                Text {
                                    width: hintCol.width - 26
                                    wrapMode: Text.WordWrap
                                    text: modelData
                                    color: theme.text
                                    font.family: theme.font
                                    font.pixelSize: 12
                                    lineHeight: 1.15
                                }
                            }
                        }
                        Row {
                            spacing: 6
                            ActionButton { objectName: "hintDone"; text: "Got it"; pad: 14; height: 28; onClicked: { page.hintOpen = false; bridge.setRoutesHintDone(true) } }
                            ActionButton {
                                text: "Help me place it"
                                pad: 14; height: 28
                                enabledLook: page.editable && page.gd.canStart === true
                                onClicked: { page.hintOpen = false; bridge.setRoutesHintDone(true); page.edit("guide_start") }
                            }
                        }
                    }
                }

                // the map's clock, and what "you" means right now
                Text {
                    id: caption
                    objectName: "mapCaption"
                    y: placer.y + placer.height + 6
                    width: parent.width
                    height: 16
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    readonly property var cu: page.pbMine ? bridge.playCursor : ({})
                    text: page.blind ? page.fmt(bridge.playPos) + " · the program's route is hidden while you answer"
                        : page.rejected ? page.fmt(bridge.playPos) + " · You at this moment"
                        : page.ev.ok === true && page.ev.timed !== true ? "Keyframes can be added once the recorded path is loaded."
                        : !page.pbMine || page.pb.state !== "ready" ? page.originLine()
                        : page.fmt(bridge.playPos) + " · " + (cu.known === true && !placer.youInView
                            ? "You are off the view at this moment"
                            : (cu.note || "") !== "" ? cu.note + " — the camera is not yours, so the heading is not shown"
                            : page.ev.playerKeys > 0 ? "You at this moment · " + page.ev.playerKeys + " keyframe" + (page.ev.playerKeys > 1 ? "s" : "")
                            : "You at this moment. Pause in a corner and press “I was here”")
                    color: theme.textMute
                    font.family: theme.font
                    font.pixelSize: 11
                }

            }

            // ---------------------------------------------------------- the selection's controls, or the question
            Item {
                id: panel
                visible: page.sel !== null && !page.sightsShown
                x: 0
                y: body.wide ? playback.y + playback.height + 8 : mapCol.y + mapCol.height + 8
                width: body.leftW
                height: page.sel === null || page.sightsShown ? 0
                    : page.gd.on === true ? guide.implicitHeight : inspector.implicitHeight
                RouteInspector {
                    id: inspector
                    objectName: "routeInspector"
                    visible: page.gd.on !== true
                    width: parent.width
                    placer: placer
                    ev: page.ev
                    enabledLook: page.editable
                    onEdit: (op, args) => page.edit(op, args)
                }
                RouteGuide {
                    id: guide
                    objectName: "routeGuide"
                    visible: page.gd.on === true
                    width: parent.width
                    gd: page.gd
                    pick: placer.guidePick
                    enabledLook: !page.busy
                    onEdit: (op, args) => page.edit(op, args)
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

            // ---------------------------------------------------------- one line: what is wrong and what to do
            Text {
                id: summary
                objectName: "placementSummary"
                visible: page.sel !== null
                y: page.sightsShown && body.wide ? sightsCard.y + sightsCard.height + 8 : panel.y + body.panelH
                width: body.leftW
                height: Math.max(17, Math.min(implicitHeight, 52))
                verticalAlignment: Text.AlignVCenter
                wrapMode: Text.WordWrap
                maximumLineCount: 3
                elide: Text.ElideRight
                text: page.summaryLine
                color: page.summaryWarn ? theme.warn : theme.textDim
                font.family: theme.font
                font.pixelSize: 12
            }

            // ---------------------------------------------------------- actions
            Flow {
                id: actionsRow
                visible: page.sel !== null
                y: body.wide ? Math.max(summary.y + summary.height + 8, body.mainH - height) : summary.y + summary.height + 8
                width: body.leftW
                spacing: 6
                layoutDirection: Qt.RightToLeft  // Save stays in the corner; the rest wraps to its left
                ActionButton {
                    id: saveBtn
                    objectName: "placeRoute"
                    text: page.sel !== null && page.sel.state === "placed" ? "Save placement" : "Save — teaches the map"
                    primary: page.ev.canSave === true || page.lost > 0  // bright once there is something to save
                    minWidth: 140
                    // an untouched guess is never saved with one click (it would teach the map our own guess)
                    enabledLook: page.editable && !page.blind && (page.ev.canSave === true || page.lost > 0)
                    Accessible.name: "Save. Saving is the only thing that teaches the map."
                    onClicked: bridge.saveRoute(page.sel.key)
                }
                // hold to see the saved route (the C key on the map does the same)
                ActionButton {
                    id: cmpBtn
                    objectName: "compareSaved"
                    visible: page.sel !== null && page.sel.state === "placed" && page.dirty && !page.blind
                    text: "Hold: saved"
                    pad: 12
                    Accessible.name: "Hold to see the saved route"
                    MouseArea {
                        anchors.fill: parent
                        onPressed: page.edit("compare", { on: true })
                        onReleased: page.edit("compare", { on: false })
                        onCanceled: page.edit("compare", { on: false })
                    }
                }
                IconButton {
                    objectName: "redoPlacement"
                    glyph: "redo"
                    label: (page.ev.redoWords || "Redo") + " (Ctrl+Y)"
                    enabledLook: page.editable && page.ev.canRedo === true
                    onClicked: page.edit("redo")
                }
                IconButton {
                    objectName: "undoPlacement"
                    glyph: "undo"
                    label: (page.ev.undoWords || "Undo") + " (Ctrl+Z)"
                    enabledLook: page.editable && page.ev.canUndo === true
                    onClicked: page.edit("undo")
                }
                ActionButton {
                    objectName: "resetPlacement"
                    visible: !page.blind
                    text: placer.target === "" || placer.target === "route" ? "Reset" : "Reset this"
                    pad: 14
                    enabledLook: page.editable && page.dirty
                    Accessible.name: placer.target === "" ? "Back to the saved placement" : "Put the selection back as it was saved"
                    onClicked: page.edit("reset", { target: placer.target || "route" })
                }
                ActionButton {
                    objectName: "removeRoute"
                    visible: page.sel !== null && page.sel.state === "placed" && !page.blind
                    text: "Remove placement"
                    pad: 14
                    enabledLook: page.sel !== null && !page.busy
                    onClicked: bridge.unplaceRoute(page.sel.session, page.sel.trial)
                }
            }
        }
    }
    }
}
