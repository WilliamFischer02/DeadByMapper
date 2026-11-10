import QtQuick
import QtQuick.Window
import QtQuick.Controls.Basic
import "components"

// Out-of-trial home: is the game linked, are the sensors healthy, what has learn mode learned, how
// see-through is the pane. Everything here answers "will the minimap work when I queue up?"
// Three pages on the rail (all real): Live, Maps, Calibrate. Tab walks every control in reading order.
Window {
    id: dash
    width: 1080
    height: 720
    minimumWidth: 960
    minimumHeight: 680
    color: theme.bg
    title: "DeadByMapper"

    property string page: "live"   // "live" | "maps" | "calibrate"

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
            out.push({ header: false, label: "", name: maps[i].name, status: maps[i].status })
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
        if (dash.inTrial && !bridge.map.id) return "Pick the map you loaded into so the pane can place you."
        if (dash.inTrial && dash.mapStatus === "stub") return "No layout for this map yet: the pane follows your breadcrumb trail."
        if (dash.inTrial) return "The pane is up. Press Stop trial when you are back in the lobby."
        if (!link.running) return "Start Dead by Daylight. The pane appears by itself when a trial loads."
        return "Ready. The pane appears when a trial loads and reads the map name from the intro. Start trial is only a fallback."
    }

    component NavItem: FocusScope {
        id: nav
        property string label
        property string kind
        readonly property bool current: dash.page === kind
        width: 60; height: 56
        activeFocusOnTab: true
        Accessible.role: Accessible.PageTab
        Accessible.name: label
        Keys.onSpacePressed: dash.page = kind
        Keys.onReturnPressed: dash.page = kind
        Rectangle {
            anchors.fill: parent
            radius: 10
            color: nav.current ? theme.surface2 : (h.hovered ? theme.surface : "transparent")
            border.width: nav.activeFocus ? 1 : 0
            border.color: theme.focusRing
            Behavior on color { ColorAnimation { duration: 150 } }
        }
        Column {
            anchors.centerIn: parent
            spacing: 6
            NavIcon {
                anchors.horizontalCenter: parent.horizontalCenter
                kind: nav.kind
                ink: nav.current ? theme.text : theme.textMute
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: nav.label
                color: nav.current ? theme.text : theme.textDim
                font.family: theme.font
                font.pixelSize: 11
                font.weight: nav.current ? Font.DemiBold : Font.Normal
            }
        }
        HoverHandler { id: h; cursorShape: Qt.PointingHandCursor }
        TapHandler { onTapped: dash.page = nav.kind }
    }

    component PrimaryButton: FocusScope {
        id: btn
        property string text
        property bool enabledLook: true
        signal clicked()
        width: Math.ceil(lbl.implicitWidth) + 28; height: 32
        activeFocusOnTab: enabledLook
        Accessible.role: Accessible.Button
        Accessible.name: text
        Keys.onSpacePressed: if (enabledLook) clicked()
        Keys.onReturnPressed: if (enabledLook) clicked()
        Rectangle {
            anchors.fill: parent
            radius: theme.radiusSmall
            color: !btn.enabledLook ? theme.surface2 : ma.pressed ? theme.pressed : (ma.containsMouse ? theme.white : theme.player)
            border.width: btn.activeFocus ? 2 : 0
            border.color: theme.focusRing
            Behavior on color { ColorAnimation { duration: 150 } }
        }
        Text {
            id: lbl
            anchors.centerIn: parent
            text: btn.text
            color: btn.enabledLook ? theme.onLight : theme.textMute
            font.family: theme.font
            font.pixelSize: 13
            font.weight: Font.DemiBold
        }
        MouseArea {
            id: ma
            anchors.fill: parent
            hoverEnabled: btn.enabledLook
            enabled: btn.enabledLook
            cursorShape: Qt.PointingHandCursor
            onClicked: btn.clicked()
        }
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
    Rectangle {
        id: rail
        width: 80
        anchors { top: parent.top; bottom: parent.bottom; left: parent.left }
        color: theme.rail
        Rectangle { width: 1; anchors { top: parent.top; bottom: parent.bottom; right: parent.right } color: theme.hairline }
        BrandMark { size: 40; anchors.horizontalCenter: parent.horizontalCenter; y: 24 }
        Column {
            y: 92
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: 8
            NavItem { label: "Live"; kind: "live" }
            NavItem { label: "Maps"; kind: "maps" }
            NavItem { label: "Calibrate"; kind: "calibrate" }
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
                text: dash.page === "maps" ? "Map library" : dash.page === "calibrate" ? "Calibration" : "DeadByMapper"
                color: theme.text
                font.family: theme.fontDisplay
                font.pixelSize: 22
                font.weight: Font.DemiBold
            }
            Text {
                text: dash.page === "maps" ? "Every map in the live pool and how much of its layout DeadByMapper knows"
                    : dash.page === "calibrate" ? "Teach DeadByMapper how your mouse turns the camera"
                    : "Glanceable minimap companion for Dead by Daylight" + (link.version ? " · v" + link.version : "")
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 13
            }
        }
        Rectangle {
            visible: bridge.isDemo
            anchors { right: parent.right; top: parent.top; topMargin: 4 }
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
                                : plan.hasLast ? (bridge.learn.enabled ? "The pane showed the route you took. Learn mode keeps this trial and learns from it in the background."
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
            Column {
                anchors.fill: parent
                spacing: 12
                Rectangle {
                    width: parent.width; height: 6; radius: 3
                    color: theme.surface2
                    Rectangle {
                        height: parent.height; radius: 3
                        width: parent.width * ((dash.counts.verified || 0) + 0.5 * (dash.counts.partial || 0)) / Math.max(1, dash.counts.total || 1)
                        color: theme.genDone
                    }
                }
                Item {
                    width: parent.width
                    height: parent.height - 18
                    ListView {
                        id: libList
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
                                color: rowHover.hovered ? theme.surface2 : "transparent"
                            }
                            Text {
                                visible: !modelData.header
                                x: 8
                                width: parent.width - libBadge.width - 24
                                height: parent.height
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                                text: modelData.name
                                color: theme.text
                                font.family: theme.font
                                font.pixelSize: 13
                            }
                            StatusBadge { id: libBadge; visible: !modelData.header; x: parent.width - width - 8; y: 6; status: modelData.status }
                            HoverHandler { id: rowHover; enabled: !modelData.header }
                        }
                    }
                    ListFade { list: libList; width: libList.width; y: libList.height - height }
                    SlimScrollBar { id: libBar; x: parent.width - width; height: parent.height }
                }
            }
        }

        // ================================================================ CALIBRATE
        Item {
            id: calibPage
            visible: dash.page === "calibrate"
            anchors { left: parent.left; right: parent.right; top: head.bottom; topMargin: 20 }
            height: 248
            readonly property int colW: Math.floor((width - 16) / 2)

            Card {
                id: calib
                width: calibPage.colW; height: parent.height
                eyebrow: "Mouse"
                title: bridge.isDemo ? "Using the demo's mouse value"
                     : dash.hud.calibrated ? "Mouse yaw calibrated" : "Mouse not calibrated"
                pipColor: bridge.isDemo ? "transparent" : dash.hud.calibrated ? theme.ok : theme.warn
                Column {
                    anchors.fill: parent
                    spacing: 12
                    Para { text: "One slow 360° spin in a custom game teaches DeadByMapper how far your camera turns per mouse count. Redo it after changing DPI or sensitivity." }
                    PrimaryButton { text: "Calibrate mouse"; enabledLook: false }
                    Para {
                        text: bridge.isDemo ? "Demo mode runs on the simulator's value, not your mouse. The wizard arrives in milestone M2."
                                            : "The wizard arrives in milestone M2."
                        color: theme.textMute
                        font.pixelSize: 11
                    }
                }
            }
            Card {
                x: calibPage.colW + 16; width: calibPage.width - x; height: parent.height
                eyebrow: "Hotkeys"
                title: "Mark moments without touching the pane"
                Column {
                    anchors.fill: parent
                    spacing: 10
                    Repeater {
                        model: [
                            { key: bridge.genHotkey, what: "I'm at a generator: places you and confirms it spawned" },
                            { key: bridge.gateHotkey, what: "I'm at an exit gate" },
                            { key: bridge.noteHotkey, what: "Note this moment, to find it again in a recording" }
                        ]
                        Row {
                            visible: !!modelData.key
                            spacing: 12
                            Rectangle {
                                width: 40; height: 24; radius: theme.radiusTiny
                                color: theme.surface2
                                border.color: theme.hairlineStrong
                                border.width: 1
                                Text { anchors.centerIn: parent; text: modelData.key; color: theme.text; font.family: theme.fontMono; font.pixelSize: 11; font.weight: Font.DemiBold }
                            }
                            Text {
                                width: calibPage.colW - 120
                                height: 24
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                                text: modelData.what
                                color: theme.textDim
                                font.family: theme.font
                                font.pixelSize: 13
                            }
                        }
                    }
                    Para {
                        text: "Hotkeys are only read while Dead by Daylight is the active window, and they still reach the game."
                        color: theme.textMute
                        font.pixelSize: 11
                    }
                }
            }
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
