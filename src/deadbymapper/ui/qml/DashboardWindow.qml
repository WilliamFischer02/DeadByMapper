import QtQuick
import QtQuick.Window
import QtQuick.Controls.Basic
import "components"

// Out-of-trial home: is the game linked, are the sensors healthy, what has learn mode learned, how
// see-through is the pane. Everything here answers "will the minimap work when I queue up?"
// An icon rail with five pages - Live, Routes, Learning, Calibrate, Maps - plus the minimap's own
// Auto / On / Off button at the bottom. Status badges on the icons (recording, routes waiting, turn
// rate still rough) say at a glance where a look is worth it. Tab / Up / Down walk the rail.
Window {
    id: dash
    width: 1080
    height: 720
    minimumWidth: 960
    minimumHeight: 680
    color: theme.bg
    title: "DeadByMapper"

    // The dashboard's X means "quit DeadByMapper" - always, also while the minimap is showing (the
    // pane has no close button of its own in overlay mode and must never keep the app alive unseen).
    onClosing: function (close) {
        close.accepted = true
        bridge.requestQuit()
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
    onMapShownChanged: {
        loadPreview()
        for (var i = 0; i < libRows.length; ++i)
            if (!libRows[i].header && libRows[i].id === mapShown) {
                libList.positionViewAtIndex(Math.max(0, i - 1), ListView.Contain)  // with its realm header
                break
            }
    }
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
            out.push({ header: false, label: "", id: maps[i].id, name: maps[i].name, status: maps[i].status })
        }
        return out
    }
    readonly property var hud: bridge.hud

    readonly property bool inTrial: bridge.mode === "match"
    readonly property bool loading: bridge.mode === "loading"
    readonly property string mapStatus: bridge.map.status || ""
    readonly property string outcome: hud.outcome || ""

    function clock(s) { return Math.floor((s || 0) / 60) + ":" + ("0" + ((s || 0) % 60)).slice(-2) }
    function heroTitle() {
        if (dash.loading) return "Loading into a trial" + (bridge.map.name ? " · " + bridge.map.name : "")
        if (dash.inTrial) return "In a trial · " + (bridge.map.name || "map not picked yet")
        if (bridge.mode === "review") return "Trial finished"
        if (!link.running) return "Waiting for Dead by Daylight"
        return ["Linked", link.platformLabel, link.resolution, link.displayLabel].filter(function (s) { return !!s }).join(" · ")
    }
    // ONE line: what the player should do next. Must fit beside the action area (~75 characters).
    function heroSub() {
        if (bridge.isDemo)
            return dash.inTrial || dash.loading ? "A simulated survivor is playing. Stop trial to see the idle dashboard."
                                                : "Demo paused. Start trial brings the pane back."
        if (dash.loading) return "The pane is up and follows the trial as soon as it starts."
        if (bridge.mode === "review") return "Trial over: the pane shows your route. The next trial is picked up by itself."
        if (link.running && link.display === "fullscreen")
            return "Exclusive fullscreen hides overlays. Switch to Windowed Fullscreen."
        if (dash.inTrial && !hud.trialManual) return "Trial detected and the pane is up. Stop trial if that is wrong."
        if (dash.inTrial && !bridge.map.id) return "Reading the map name from the intro. Pick it by hand only if it stays unknown."
        if (dash.inTrial && dash.mapStatus === "stub") return "No layout for this map yet: the pane follows your breadcrumb trail."
        if (dash.inTrial) return "The pane is up. Press Stop trial when you are back in the lobby."
        if (bridge.paneMode === "off") return "The minimap is switched off. The button at the bottom of the rail turns it back on" + (bridge.paneHotkey ? "; " + bridge.paneHotkey + " in the game shows it for one trial." : ".")
        if (!link.running) return "Start Dead by Daylight. The pane appears by itself when a trial loads."
        return "Ready. Trials, the map and your HUD are detected by themselves when a trial loads."
    }

    component Stat: Column {
        property string k
        property string v
        property color ink: theme.text
        spacing: 2
        Text { text: parent.k; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
        Text { text: parent.v; color: parent.ink; font.family: theme.font; font.pixelSize: 15; font.weight: Font.DemiBold }
    }

    component Para: Text {
        width: parent ? parent.width : 0
        wrapMode: Text.WordWrap
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 13
        lineHeight: 1.2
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
        width: 80
        z: 2  // tooltips draw over the page
        anchors { top: parent.top; bottom: parent.bottom; left: parent.left }
        color: theme.rail
        Rectangle { width: 1; anchors { top: parent.top; bottom: parent.bottom; right: parent.right } color: theme.hairline }
        BrandMark { size: 40; anchors.horizontalCenter: parent.horizontalCenter; y: 20 }
        Column {
            x: 8; y: 84
            spacing: 4
            RailButton {
                id: navLive
                objectName: "navLive"
                kind: "live"; label: "Live"
                tip: "Live: game link, sensors and the minimap"
                current: dash.page === "live"
                onActivated: dash.page = "live"
                KeyNavigation.down: navRoutes
            }
            RailButton {
                id: navRoutes
                objectName: "navRoutes"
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
                kind: "maps"; label: "Maps"
                tip: "Maps: the live map pool and what is known of each"
                current: dash.page === "maps"
                onActivated: dash.page = "maps"
                KeyNavigation.up: navCal; KeyNavigation.down: navPane
            }
        }
        // the minimap's own switch: Auto -> On -> Off. Caption = the state, crossed-out icon = hidden.
        RailButton {
            id: navPane
            objectName: "navPane"
            x: 8
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 16
            kind: "pane"; label: "Minimap"
            caption: (bridge.paneMode || "auto").toUpperCase()
            off: !bridge.paneVisible
            tip: dash.paneTip()
            onActivated: bridge.cyclePaneMode()
            KeyNavigation.up: navMaps
        }
    }

    // ------------------------------------------------------------------ content
    Item {
        id: content
        anchors { left: rail.right; right: parent.right; top: parent.top; bottom: parent.bottom; leftMargin: 28; rightMargin: 28; topMargin: 24; bottomMargin: 20 }

        Column {
            id: head
            spacing: 4
            Text {
                text: ({ maps: "Map library", calibrate: "Calibration", routes: "Routes", learning: "Learning" })[dash.page] || "DeadByMapper"
                color: theme.text
                font.family: theme.fontDisplay
                font.pixelSize: 22
                font.weight: Font.DemiBold
            }
            Text {
                text: dash.page === "maps" ? "Every map in the live pool and how much of its layout DeadByMapper knows"
                    : dash.page === "calibrate" ? "How your mouse turns the camera — learned as you play, no wizard"
                    : dash.page === "routes" ? "Put a trial's route on its map — optional, and only ever outside a trial"
                    : dash.page === "learning" ? "What DeadByMapper learns from your own trials"
                    : "Glanceable minimap companion for Dead by Daylight" + (link.version ? " · v" + link.version : "")
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 13
            }
        }
        ActivityPill { id: activity; anchors { right: parent.right; top: parent.top } }
        Rectangle {
            visible: bridge.isDemo
            anchors { right: activity.left; rightMargin: 12; top: parent.top; topMargin: 10 }
            width: demoTxt.implicitWidth + 20; height: 24; radius: 12
            color: theme.demoFill
            border.color: theme.demoStroke
            Text { id: demoTxt; anchors.centerIn: parent; text: "DEMO · simulated trial"; color: theme.gate; font.family: theme.font; font.pixelSize: 11; font.weight: Font.DemiBold; font.letterSpacing: 0.8 }
        }

        // ================================================================ LIVE
        Item {
            id: livePage
            visible: dash.page === "live"
            anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: foot.top; topMargin: 20; bottomMargin: 16 }

            // ---- hero: game link + sensors. The action area (map + trial) sits on the eyebrow line.
            Card {
                id: hero
                anchors { left: parent.left; right: parent.right; top: parent.top }
                height: 124 + sensors.height
                eyebrow: "Game link"
                title: dash.heroTitle()
                pipColor: link.running ? theme.ok : theme.warn
                pipPulse: !link.running
                actions: [
                    MapPicker {},
                    TrialControl {}
                ]

                Text {
                    id: heroLine
                    width: parent.width - hero.actionsWidth
                    height: 18
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    text: dash.heroSub()
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                }
                // Sensors: dot + name + the reason, so a failure is readable without hovering.
                Grid {
                    id: sensors
                    y: 36
                    width: parent.width
                    columns: 4
                    rowSpacing: 8
                    columnSpacing: 8
                    readonly property int cellW: Math.floor((width - (columns - 1) * columnSpacing) / columns)
                    Repeater {
                        model: bridge.chips
                        StatusChip {
                            width: sensors.cellW
                            label: modelData.label
                            status: modelData.status
                            detail: modelData.detail
                        }
                    }
                }
            }

            Item {
                id: row2
                anchors { left: parent.left; right: parent.right; top: hero.bottom; bottom: parent.bottom; topMargin: 16 }
                readonly property int gap: 16
                readonly property int learnW: Math.floor((width - 2 * gap) * 0.40)
                readonly property int colW: Math.floor((width - 2 * gap - learnW) / 2)

                LearnCard {
                    id: learnCard
                    x: 0; width: row2.learnW; height: parent.height
                }

                Card {
                    id: plan
                    x: row2.learnW + row2.gap; width: row2.colW; height: parent.height
                    readonly property bool live: dash.inTrial
                    readonly property bool hasLast: bridge.mode === "review" || dash.outcome !== "" || (dash.hud.elapsed || 0) > 0
                    eyebrow: live || dash.loading ? "Generator plan" : "Last trial"
                    title: dash.loading ? "Loading into the trial"
                         : live ? (dash.hud.gatesPowered ? "Exit gates powered"
                                   : dash.hud.gensRemaining >= 0 ? dash.hud.gensRemaining + (dash.hud.gensRemaining === 1 ? " generator to go" : " generators to go")
                                   : "Reading the HUD…")
                         : dash.outcome === "escaped" ? "You escaped"
                         : dash.outcome === "dead" ? "You died"
                         : hasLast ? "Trial finished" : "No trials yet"
                    pipColor: live && dash.hud.gatesPowered ? theme.gate : "transparent"
                    Column {
                        anchors.fill: parent
                        spacing: 12
                        Para {
                            text: dash.loading ? "The plan appears once the map is identified and the pane knows where you are."
                                : plan.live ? (dash.hud.gatesPowered ? "All generators are done. The gates are ringed on the pane: get to one."
                                               : dash.hud.next ? "Ringed on the pane: the gen that " + dash.hud.nextReason.replace(/3-gen/g, "3‑gen") + ". Clear the tight cluster early so the last gens are far apart."
                                               : "Waiting for a position lock to rank generators.")
                                : plan.hasLast ? ((bridge.learn.paused || "") !== "" && bridge.learn.enabled ? "The pane showed the route you took. Learn mode is paused (the drive is too full): this trial may not have been kept."
                                                  : bridge.learn.enabled ? "The pane showed the route you took. Learn mode keeps this trial and learns from it in the background."
                                                                       : "The pane showed the route you took. Switch to Learn mode to keep each trial and learn from it.")
                                : "After each trial you see your route, the generators you touched and where the heartbeat started."
                        }
                        Para {
                            visible: plan.live && dash.hud.gensConfirmed === false && !dash.hud.gatesPowered
                            text: "Counted from the trial's sounds; not yet read from your HUD."
                            color: theme.textMute
                            font.pixelSize: 11
                        }
                        Row {
                            visible: plan.live || plan.hasLast
                            spacing: 20
                            Stat {
                                visible: plan.live
                                k: "POSITION"
                                v: (bridge.player.status || "").replace("_", " ")
                            }
                            Stat {
                                visible: plan.live
                                k: "HEARTBEAT"
                                v: !bridge.terror.active ? "silent"
                                   : bridge.terror.chase ? "chase"
                                   : bridge.terror.calibrated === false ? "near"
                                   : Math.round(bridge.terror.inner) + "–" + Math.round(bridge.terror.outer) + " m"
                                ink: bridge.terror.active ? theme.danger : theme.text
                            }
                            Stat {
                                visible: !plan.live
                                k: "GENS LEFT"
                                v: dash.hud.gensRemaining >= 0 ? String(dash.hud.gensRemaining) : "–"
                            }
                            Stat {
                                visible: !plan.live && (dash.hud.survivorsLost || 0) > 0
                                k: "LOST"
                                v: String(dash.hud.survivorsLost || 0)
                            }
                            Stat { k: "TRIAL"; v: dash.clock(dash.hud.elapsed) }
                        }
                    }
                }

                PaneCard {
                    id: paneCard
                    x: plan.x + plan.width + row2.gap; width: row2.width - x; height: parent.height
                }
            }
        }

        // ================================================================ MAPS
        Card {
            id: library
            visible: dash.page === "maps"
            anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: foot.top; topMargin: 20; bottomMargin: 16 }
            eyebrow: "Live map pool"
            title: (dash.counts.total || 0) + " maps · " + (dash.counts.verified || 0) + " mapped · " + (dash.counts.partial || 0) + " partial"
            Item {
                anchors.fill: parent
                Rectangle {
                    id: libBar0
                    width: parent.width; height: 6; radius: 3
                    color: theme.surface2
                    Rectangle {
                        height: parent.height; radius: 3
                        width: parent.width * ((dash.counts.verified || 0) + 0.5 * (dash.counts.partial || 0)) / Math.max(1, dash.counts.total || 1)
                        color: theme.genDone
                    }
                }
                Item {
                    id: libListBox
                    y: 18
                    width: 2 * Math.floor(Math.min(340, parent.width * 0.42) / 2)
                    height: parent.height - y
                    ListView {
                        id: libList
                        objectName: "mapsList"
                        // Gutter: the scrollbar sits beside the rows, never over the badges.
                        width: parent.width - theme.scrollBar - 8
                        height: parent.height
                        clip: true
                        model: dash.libRows
                        boundsBehavior: Flickable.StopAtBounds
                        ScrollBar.vertical: libBar
                        delegate: Item {
                            width: ListView.view.width
                            height: modelData.header ? 36 : 32
                            readonly property bool picked: !modelData.header && modelData.id === dash.mapShown
                            Text {
                                visible: modelData.header
                                x: 8
                                height: parent.height
                                verticalAlignment: Text.AlignBottom
                                bottomPadding: 8
                                text: modelData.label.toUpperCase()
                                color: theme.textMute
                                font.family: theme.font
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                font.letterSpacing: 1.3
                            }
                            Rectangle {
                                visible: !modelData.header
                                anchors.fill: parent
                                radius: theme.radiusTiny
                                color: parent.picked ? theme.surfaceHover : rowHover.hovered ? theme.surface2 : "transparent"
                            }
                            // selected = filled row + a 3 px bar at its edge (shape, not only a fill)
                            Rectangle {
                                visible: parent.picked
                                x: 0; y: 6; width: 3; height: parent.height - 12; radius: 1.5
                                color: theme.player
                            }
                            Text {
                                visible: !modelData.header
                                x: 12
                                width: parent.width - libBadge.width - 28
                                height: parent.height
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                                text: modelData.name
                                color: theme.text
                                font.family: theme.font
                                font.pixelSize: 13
                                font.weight: parent.picked ? Font.DemiBold : Font.Normal
                            }
                            StatusBadge { id: libBadge; visible: !modelData.header; x: parent.width - width - 8; y: 6; status: modelData.status }
                            HoverHandler { id: rowHover; enabled: !modelData.header }
                            TapHandler { enabled: !modelData.header; onTapped: dash.mapSel = modelData.id }
                        }
                    }
                    ListFade { list: libList; width: libList.width; y: libList.height - height }
                    SlimScrollBar { id: libBar; x: parent.width - width; height: parent.height }
                }
                // the selected map's diagram, with the same detail the pane draws (MAP / TILES switches)
                Rectangle {
                    id: libPreview
                    objectName: "mapPreview"
                    x: libListBox.width + 16; y: 18
                    width: parent.width - x; height: parent.height - y
                    radius: theme.radiusSmall
                    color: theme.bg
                    border.width: 1
                    border.color: theme.hairline
                    MapCanvas {
                        id: libCanvas
                        anchors.fill: parent
                        anchors.margins: 2
                        anchors.bottomMargin: 32  // the learned line
                        live: false
                        glass: 1.0
                        mapData: dash.mapPreview && dash.mapPreview.map ? dash.mapPreview.map : ({})
                        under: dash.mapPreview && dash.mapPreview.underlay ? dash.mapPreview.underlay : ({})
                    }
                    // what play has taught about this map (bridge.library.learned)
                    Text {
                        objectName: "mapLearned"
                        anchors { left: parent.left; right: parent.right; bottom: parent.bottom; leftMargin: 14; rightMargin: 14; bottomMargin: 10 }
                        height: 16
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: (bridge.library.learned || {})[dash.mapShown] || "Not played with learn mode yet"
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 11
                    }
                    Text {
                        visible: !libCanvas.hasMap
                        anchors.centerIn: parent
                        width: parent.width - 48
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: "No layout for this map yet: the pane shows your route as a breadcrumb."
                        color: theme.textMute
                        font.family: theme.font
                        font.pixelSize: 13
                    }
                }
            }
        }

        // ================================================================ ROUTES / LEARNING / CALIBRATE
        RoutesPage {
            id: routesPage
            objectName: "routesPage"
            visible: dash.page === "routes"
            anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: foot.top; topMargin: 20; bottomMargin: 16 }
        }
        LearningPage {
            visible: dash.page === "learning"
            anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: foot.top; topMargin: 20; bottomMargin: 16 }
        }
        CalibratePage {
            objectName: "calibratePage"
            visible: dash.page === "calibrate"
            anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: foot.top; topMargin: 20; bottomMargin: 16 }
        }

        Text {
            id: foot
            anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
            height: 16
            verticalAlignment: Text.AlignVCenter
            text: "Read-only by design: your screen, the audio you hear and your own keys and mouse. No memory reading, no injection, no automation."
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 11
            elide: Text.ElideRight
        }
    }
}
