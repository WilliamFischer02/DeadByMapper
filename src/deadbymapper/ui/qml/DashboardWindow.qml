import QtQuick
import QtQuick.Window
import QtQuick.Controls.Basic
import "components"

// Out-of-trial home: is the game linked, are the sensors healthy, what has learn mode learned, how
// see-through is the pane. Everything here answers "will the minimap work when I queue up?"
// An icon rail with five pages - Live, Routes, Learning, Calibrate, Maps - plus the minimap's own
// Auto / On / Off button at the bottom. Status badges on the icons (recording, routes waiting, turn
// rate still rough) say at a glance where a look is worth it. Tab / Up / Down walk the rail.
// Small windows (docs/UI_DESIGN.md "Small windows"; the owner keeps the dashboard on a small side
// screen): usable from theme.dashMinW x dashMinH up. Below bpRailCompact (or bpShort high) the rail
// keeps its icons only, the head shrinks to one line, the footer line goes, and every page lays its
// cards out by its own width and scrolls when it needs more height than the window has.
Window {
    id: dash
    width: theme.dashW
    height: theme.dashH
    minimumWidth: theme.dashMinW
    minimumHeight: theme.dashMinH
    readonly property bool isShort: height < theme.bpShort
    // the Routes editor on a window under bpRoutesRoomy: the map is the work, so the head drops its subtitle and the
    // footer line goes (the rail keeps its captions: that is width, which this does not need)
    readonly property bool routesFocus: page === "routes" && routesPage.wantsRoom
    readonly property bool slimFrame: isShort || routesFocus
    readonly property bool railCompact: width < theme.bpRailCompact || isShort
    readonly property int gutter: railCompact ? theme.gutterCompact : theme.gutter
    readonly property int gap: railCompact ? theme.gapCompact : theme.gap
    readonly property int sbGutter: theme.scrollBar + 8  // pages keep it free for their scrollbar
    color: theme.bg
    title: "DeadByMapper"

    // The dashboard's X means "quit DeadByMapper" - always, also while the minimap is showing (the
    // pane has no close button of its own in overlay mode and must never keep the app alive unseen).
    // With unsaved routes the app asks first, in its own style (the bar below), never with a system dialog.
    // Once the app is ending (bridge.quitting) the close is ALWAYS accepted: Qt asks every window before it quits and
    // cancels the quit if one refuses - refusing here while "Saving..." (quitAsk < 0) or with the question still up left
    // the app running with no way out (the owner's PC, 2026-12-17; tests/test_ui_quit.py).
    onClosing: function (close) {
        if (bridge.quitting) {
            close.accepted = true
            return
        }
        bridge.requestQuit()
        close.accepted = bridge.quitting || bridge.quitAsk === 0
    }

    property string page: "live"   // "live" | "routes" | "learning" | "calibrate" | "maps"
    // Maps page: the map whose diagram is shown (the current map, else the first one with a layout)
    property string mapSel: ""
    readonly property string mapShown: {
        if (mapSel !== "") return mapSel
        if (bridge.map.id) return bridge.map.id
        var maps = lib.maps || []
        for (var i = 0; i < maps.length; ++i)
            if (maps[i].status !== "stub") return maps[i].id
        return maps.length ? maps[0].id : ""
    }
    property var mapPreview: ({})
    function loadPreview() { if (page === "maps") mapPreview = mapShown ? bridge.routeMap(mapShown) : ({}) }
    onMapShownChanged: loadPreview()
    onPageChanged: loadPreview()

    readonly property var link: bridge.link
    readonly property var lib: bridge.library
    readonly property var counts: lib.counts || ({})
    // map library rows: a realm header before each realm's maps (the list is sorted by realm, name)
    readonly property var libRows: {
        var out = [], last = null, maps = lib.maps || []
        for (var i = 0; i < maps.length; ++i) {
            if (maps[i].realm !== last) {
                out.push({ header: true, label: maps[i].realm, name: "", status: "" })
                last = maps[i].realm
            }
            out.push({ header: false, label: "", id: maps[i].id, name: maps[i].name, status: maps[i].status, train: maps[i].train || ({}) })
        }
        return out
    }
    // ------------------------------------------------------------------ rail
    readonly property var cal: bridge.calibration || ({})
    readonly property int routesWaiting: (bridge.routes && bridge.routes.waiting) || 0
    function paneTip() {
        var pm = bridge.paneMode
        var key = bridge.paneHotkey ? " · " + bridge.paneHotkey + " in the game shows / hides it" : ""
        if (pm === "on") return "Minimap: always on · click to switch it off" + key
        if (pm === "off") return "Minimap: off · click for automatic (shown in trials)" + key
        return "Minimap: automatic, shown in trials · click to keep it always on" + key
    }
    Rectangle {
        id: rail
        objectName: "rail"
        width: dash.railCompact ? theme.railWCompact : theme.railW
        z: 2  // tooltips draw over the page
        anchors { top: parent.top; bottom: parent.bottom; left: parent.left }
        color: theme.rail
        Rectangle { width: 1; anchors { top: parent.top; bottom: parent.bottom; right: parent.right } color: theme.hairline }
        BrandMark { size: dash.railCompact ? 32 : 40; anchors.horizontalCenter: parent.horizontalCenter; y: dash.railCompact ? 12 : 20 }
        Column {
            x: dash.railCompact ? 6 : 8; y: dash.railCompact ? 56 : 84
            spacing: 4
            RailButton {
                id: navLive
                objectName: "navLive"
                compact: dash.railCompact
                kind: "live"; label: "Live"
                tip: "Live: game link, sensors and the minimap"
                current: dash.page === "live"
                onActivated: dash.page = "live"
                KeyNavigation.down: navRoutes
            }
            RailButton {
                id: navRoutes
                objectName: "navRoutes"
                compact: dash.railCompact
                kind: "routes"; label: "Routes"
                badge: dash.routesWaiting > 0 ? "count" : ""
                badgeCount: dash.routesWaiting
                tip: dash.routesWaiting > 0 ? "Routes: " + dash.routesWaiting + (dash.routesWaiting === 1 ? " trial" : " trials") + " to place on the map (optional)"
                                            : "Routes: put a trial's route on its map (optional)"
                current: dash.page === "routes"
                onActivated: dash.page = "routes"
                KeyNavigation.up: navLive; KeyNavigation.down: navLearn
            }
            RailButton {
                id: navLearn
                objectName: "navLearning"
                compact: dash.railCompact
                kind: "learning"; label: "Learning"
                badge: bridge.learn.recording === true ? "rec" : ""
                tip: bridge.learn.recording === true ? "Learning: recording this session" : "Learning: what DeadByMapper has learned"
                current: dash.page === "learning"
                onActivated: dash.page = "learning"
                KeyNavigation.up: navRoutes; KeyNavigation.down: navCal
            }
            RailButton {
                id: navCal
                objectName: "navCalibrate"
                compact: dash.railCompact
                kind: "calibrate"; label: "Calibrate"
                badge: dash.cal.rough === true ? "warn" : ""
                tip: dash.cal.rough === true ? "Calibrate: mouse turn rate still rough (it improves as you play)" : "Calibrate: mouse turn rate"
                current: dash.page === "calibrate"
                onActivated: dash.page = "calibrate"
                KeyNavigation.up: navLearn; KeyNavigation.down: navMaps
            }
            RailButton {
                id: navMaps
                objectName: "navMaps"
                compact: dash.railCompact
                kind: "maps"; label: "Maps"
                tip: "Maps: the live map pool and how well each is trained"
                current: dash.page === "maps"
                onActivated: dash.page = "maps"
                KeyNavigation.up: navCal; KeyNavigation.down: navPane
            }
        }
        // the minimap's own switch: Auto -> On -> Off. Caption = the state, crossed-out icon = hidden.
        RailButton {
            id: navPane
            objectName: "navPane"
            compact: dash.railCompact
            x: dash.railCompact ? 6 : 8
            anchors.bottom: railVersion.top
            anchors.bottomMargin: dash.railCompact ? 4 : 8
            kind: "pane"; label: "Minimap"
            caption: (bridge.paneMode || "auto").toUpperCase()
            off: !bridge.paneVisible
            tip: dash.paneTip()
            onActivated: bridge.cyclePaneMode()
            KeyNavigation.up: navMaps
        }
        // which build is this: the version on every page, quiet, at the foot of the rail - so it can be read off either
        // PC at a glance. An exe adds the commit it was built from on a second line; a run from source says the
        // version only. The accessible name says the same in words.
        Column {
            id: railVersion
            objectName: "railVersion"
            readonly property string version: dash.link.version || ""
            readonly property string build: dash.link.build || ""
            readonly property string words: "DeadByMapper " + version + (build !== "" ? " · build " + build : " · run from source")
            width: parent.width - 1
            anchors.bottom: parent.bottom
            anchors.bottomMargin: dash.railCompact ? 6 : 10
            Accessible.role: Accessible.StaticText
            Accessible.name: words
            Text {
                objectName: "railVersionText"
                width: parent.width
                height: 14
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: railVersion.version !== "" ? "v" + railVersion.version : ""
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 10
            }
            Text {
                objectName: "railBuildText"
                visible: railVersion.build !== ""
                width: parent.width
                height: 13
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: railVersion.build
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 10
            }
        }
    }

    // ------------------------------------------------------------------ content
    Item {
        id: content
        anchors { left: rail.right; right: parent.right; top: parent.top; bottom: parent.bottom
                  leftMargin: dash.gutter; rightMargin: dash.gutter - dash.sbGutter
                  topMargin: dash.railCompact || dash.slimFrame ? 12 : 24; bottomMargin: dash.railCompact || dash.slimFrame ? 12 : 20 }
        readonly property real inner: width - dash.sbGutter  // what the head and the footer line up with
        readonly property bool narrowHead: inner < 640

        Item {
            id: headBox
            width: content.inner
            height: Math.max(head.height, activity.height)
            Column {
                id: head
                spacing: 4
                width: headBox.width - activity.width - 16 - (demoBadge.visible ? demoBadge.width + 12 : 0)
                Text {
                    objectName: "pageTitle"
                    width: parent.width
                    elide: Text.ElideRight
                    text: ({ maps: "Map library", calibrate: "Calibration", routes: "Routes", learning: "Learning" })[dash.page] || "DeadByMapper"
                    color: theme.text
                    font.family: theme.fontDisplay
                    font.pixelSize: 22
                    font.weight: Font.DemiBold
                }
                Text {
                    visible: !dash.slimFrame
                    width: parent.width
                    elide: Text.ElideRight
                    text: dash.page === "maps" ? "Every map in the live pool and how well DeadByMapper knows it"
                        : dash.page === "calibrate" ? "How your mouse turns the camera — learned as you play, no wizard"
                        : dash.page === "routes" ? "Put a trial's route on its map — optional, and only ever outside a trial"
                        : dash.page === "learning" ? "What DeadByMapper learns from your own trials"
                        : "Glanceable minimap companion for Dead by Daylight"  // the version: the foot of the rail
                    color: theme.textMute
                    font.family: theme.font
                    font.pixelSize: 13
                }
            }
            ActivityPill {
                id: activity
                anchors { right: parent.right; top: parent.top }
                compact: dash.slimFrame || content.narrowHead
                maxWidth: Math.floor(headBox.width * 0.5)
            }
            Rectangle {
                id: demoBadge
                visible: bridge.isDemo && content.inner >= 720
                anchors { right: activity.left; rightMargin: 12; top: parent.top; topMargin: activity.compact ? 4 : 10 }
                width: demoTxt.implicitWidth + 20; height: 24; radius: 12
                color: theme.demoFill
                border.color: theme.demoStroke
                Text { id: demoTxt; anchors.centerIn: parent; text: "DEMO · simulated trial"; color: theme.gate; font.family: theme.font; font.pixelSize: 11; font.weight: Font.DemiBold; font.letterSpacing: 0.8 }
            }
        }

        // every page: under the head, above the footer line; the page's PageScroll owns its right gutter
        Item {
            id: pageArea
            anchors { left: parent.left; right: parent.right; top: headBox.bottom; bottom: foot.visible ? foot.top : parent.bottom
                      topMargin: dash.slimFrame ? 12 : 20; bottomMargin: foot.visible ? 16 : 0 }

            LivePage {
                objectName: "livePage"
                visible: dash.page === "live"
                anchors.fill: parent
                gap: dash.gap
            }
            MapsPage {
                objectName: "mapsPage"
                visible: dash.page === "maps"
                anchors.fill: parent
                mapShown: dash.mapShown
                mapPreview: dash.mapPreview
                libRows: dash.libRows
                counts: dash.counts
                onPick: (mapId) => dash.mapSel = mapId
            }
            RoutesPage {
                id: routesPage
                objectName: "routesPage"
                visible: dash.page === "routes"
                anchors.fill: parent
                gap: dash.gap
            }
            LearningPage {
                objectName: "learningPage"
                visible: dash.page === "learning"
                anchors.fill: parent
                onOpenRoute: (key) => { routesPage.selKey = key; dash.page = "routes" }
                gap: dash.gap
            }
            CalibratePage {
                objectName: "calibratePage"
                visible: dash.page === "calibrate"
                anchors.fill: parent
                gap: dash.gap
            }
        }

        Text {
            id: foot
            visible: !dash.slimFrame
            anchors { left: parent.left; bottom: parent.bottom }
            width: content.inner
            height: 16
            verticalAlignment: Text.AlignVCenter
            text: "Read-only by design: your screen, the audio you hear and your own keys and mouse. No memory reading, no injection, no automation."
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 11
            elide: Text.ElideRight
        }
    }

    // "Save 1 changed route?" - the one question the dashboard asks when it is closed with unsaved routes. Never
    // answered by default; Escape / "Keep open" go back. Saving writes them, then the app ends by itself.
    Rectangle {
        id: quitBar
        objectName: "quitQuestion"
        visible: bridge.quitAsk !== 0
        z: 100
        anchors.horizontalCenter: parent.horizontalCenter
        y: parent.height - height - 28
        width: Math.min(parent.width - 32, quitRow.width + 32)
        height: quitRow.height + 24
        radius: theme.radiusSmall
        color: theme.surface2
        border.color: theme.hairlineStrong
        border.width: 1
        focus: visible
        Keys.onEscapePressed: bridge.answerQuit("keep")
        onVisibleChanged: if (visible) forceActiveFocus()
        Row {
            id: quitRow
            x: 16; y: 12
            spacing: 8
            Text {
                height: 32
                verticalAlignment: Text.AlignVCenter
                text: bridge.quitAsk === -1 ? "Saving 1 route\u2026 DeadByMapper closes when it is written."
                    : bridge.quitAsk < 0 ? "Saving " + (-bridge.quitAsk) + " routes\u2026 DeadByMapper closes when they are written."
                    : bridge.quitAsk === 1 ? "Save 1 changed route?" : "Save " + bridge.quitAsk + " changed routes?"
                color: theme.text
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
            }
            ActionButton {
                objectName: "quitSave"
                visible: bridge.quitAsk > 0
                text: "Save"
                primary: true
                pad: 20
                onClicked: bridge.answerQuit("save")
            }
            ActionButton {
                objectName: "quitDiscard"
                visible: bridge.quitAsk > 0
                text: "Discard"
                pad: 20
                onClicked: bridge.answerQuit("discard")
            }
            ActionButton {
                objectName: "quitKeep"
                visible: bridge.quitAsk > 0
                text: "Keep open"
                pad: 20
                onClicked: bridge.answerQuit("keep")
            }
        }
    }
}
