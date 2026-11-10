import QtQuick
import QtQuick.Controls.Basic

// Routes page (outside trials, entirely optional): put a recorded trial's route on its map once,
// which teaches the app where the generators you worked on are. List on the left (newest first,
// with who placed it), the map with the draggable route on the right.
// Data: bridge.routes (from learning.placement.trial_routes, loaded off the Qt thread); a missing
// backend is an honest "nothing to place yet", never an error.
Item {
    id: page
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
    property bool dirty: false   // moved since it was last set

    function sync() {
        if (!sel) { loaded = ""; return }
        var sig = sel.key + "|" + JSON.stringify(sel.start) + "|" + sel.state
        if (sig === loaded) return
        if (loaded.split("|")[0] !== sel.key)
            view = bridge.routeMap(sel.mapId)
        loaded = sig
        placer.place(sel.start)
        dirty = false
    }
    onSelChanged: sync()
    onVisibleChanged: if (visible) bridge.refreshRoutes()

    function originLine() {
        if (!sel) return ""
        if (sel.state === "placed") return "Placed by you. Drag or turn it to correct it, then place it again."
        if (sel.state === "auto") return "Placed automatically — learning already uses it. Correct it only if it is clearly off."
        if (sel.origin === "suggestion") return "Pre-placed where the app thinks it fits (" + sel.confidenceWord + "). Drag to correct, turn with the handle or the wheel."
        return "Starts in the middle of the map. Drag it to where you played, turn it with the handle or the wheel."
    }

    // ------------------------------------------------------------------ list of trials
    Card {
        id: listCard
        width: Math.min(300, 2 * Math.floor(page.width * 0.16)); height: page.height  // even: crisp at 150 %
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
                height: parent.height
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
                        text: modelData.when + " · " + modelData.length + " · " + modelData.duration
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 11
                    }
                    // state tag: words + a shape (filled = placed by you, ring = automatic, hollow dashless = waiting)
                    Rectangle {
                        id: stateTag
                        x: parent.width - width - 12; y: 9
                        width: tagTxt.implicitWidth + 22; height: 18; radius: 9
                        color: modelData.state === "placed" ? theme.badgeVerified : modelData.state === "auto" ? theme.badgeSynthetic : "transparent"
                        border.width: modelData.state === "waiting" ? 1 : 0
                        border.color: theme.hairlineStrong
                        Rectangle {
                            x: 8; y: 6; width: 6; height: 6; radius: 3
                            color: modelData.state === "placed" ? theme.genDone : "transparent"
                            border.width: modelData.state === "placed" ? 0 : 1.5
                            border.color: modelData.state === "auto" ? theme.gate : theme.textDim
                        }
                        Text {
                            id: tagTxt
                            x: 18
                            height: parent.height
                            verticalAlignment: Text.AlignVCenter
                            text: modelData.state === "placed" ? "Yours" : modelData.state === "auto" ? "Auto" : "Waiting"
                            color: modelData.state === "waiting" ? theme.textDim : theme.text
                            font.family: theme.font
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }
                    }
                    HoverHandler { id: rowHover; cursorShape: Qt.PointingHandCursor }
                    TapHandler { onTapped: { page.selKey = modelData.key; list.forceActiveFocus() } }
                }
            }
            ListFade { list: list; visible: list.visible && !list.atYEnd; width: list.width; y: parent.height - height }
            SlimScrollBar { id: bar; x: parent.width - width; height: parent.height }

            // empty / unavailable / loading / error: honest words, never a dead end
            Column {
                visible: page.items.length === 0
                anchors.centerIn: parent
                width: parent.width - 16
                spacing: 6
                Text {
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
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
        }
    }

    // ------------------------------------------------------------------ the map
    Card {
        id: mapCard
        x: listCard.width + 16; width: 2 * Math.floor((page.width - x) / 2); height: page.height
        eyebrow: "Put the route on the map"
        title: page.sel ? page.sel.mapName + " · " + page.sel.when : "Optional"
        actions: [
            Text {
                visible: page.sel !== null
                height: 20
                verticalAlignment: Text.AlignVCenter
                text: page.sel ? page.sel.stateLabel : ""
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 11
            }
        ]

        Text {
            id: why
            width: parent.width
            wrapMode: Text.WordWrap
            text: "This teaches the app where the generators you worked on are. Once or twice per map is enough — after that it places routes by itself."
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 13
            lineHeight: 1.2
        }
        RoutePlacer {
            id: placer
            objectName: "routePlacer"
            y: why.height + 12
            width: parent.width
            height: parent.height - y - controls.height - origin.height - 24
            visible: page.sel !== null
            route: page.sel || ({})
            view: page.view
            onEdited: page.dirty = true
        }
        Text {
            visible: page.sel === null
            y: why.height + 12
            width: parent.width
            height: placer.height
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            wrapMode: Text.WordWrap
            text: "A trial's route appears here once there is one. Nothing here is ever needed to play."
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 13
        }
        Text {
            id: origin
            y: placer.y + placer.height + 8
            width: parent.width
            height: 16
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: page.busy ? "Saving and re-learning the map…"
                : (page.rs.detail || "") !== "" ? page.rs.detail
                : page.originLine()
            color: (page.rs.detail || "") !== "" && !page.busy ? theme.warn : theme.textMute
            font.family: theme.font
            font.pixelSize: 11
        }
        Item {
            id: controls
            y: origin.y + origin.height + 8
            width: parent.width
            height: 32
            readonly property bool on: page.sel !== null && placer.hasMap && !page.busy
            Row {
                spacing: 6
                ActionButton { text: "−90°"; minWidth: 52; enabledLook: controls.on; Accessible.name: "Turn 90 degrees left"; onClicked: placer.turnBy(-90) }
                ActionButton { text: "−5°"; minWidth: 48; enabledLook: controls.on; Accessible.name: "Turn 5 degrees left"; onClicked: placer.turnBy(-5) }
                ActionButton { text: "+5°"; minWidth: 48; enabledLook: controls.on; Accessible.name: "Turn 5 degrees right"; onClicked: placer.turnBy(5) }
                ActionButton { text: "+90°"; minWidth: 52; enabledLook: controls.on; Accessible.name: "Turn 90 degrees right"; onClicked: placer.turnBy(90) }
                ActionButton {
                    text: "Reset"
                    enabledLook: controls.on && page.dirty
                    onClicked: { page.loaded = ""; page.sync() }
                }
            }
        }
        Row {
            anchors.right: parent.right
            y: controls.y
            spacing: 6
            ActionButton {
                id: removeBtn
                objectName: "removeRoute"
                visible: page.sel !== null && page.sel.state === "placed"
                text: "Remove"
                enabledLook: controls.on
                onClicked: bridge.unplaceRoute(page.sel.session, page.sel.trial)
            }
            ActionButton {
                id: placeBtn
                objectName: "placeRoute"
                text: "Place route"
                primary: true
                minWidth: 112
                enabledLook: controls.on
                onClicked: bridge.placeRoute(page.sel.session, page.sel.trial, placer.x0, placer.y0, placer.psi)
            }
        }
    }
}
