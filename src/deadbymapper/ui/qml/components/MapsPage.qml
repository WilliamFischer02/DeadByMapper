import QtQuick
import QtQuick.Controls.Basic

// Maps page: the live map pool grouped by realm (status badge per map) and the selected map's diagram
// with the same detail the pane draws, plus what play has taught about it.
// Layout (docs/UI_DESIGN.md "Small windows"): list beside the diagram from bpTwoCol up; narrower, the
// list (a fixed height, it scrolls by itself) above the diagram, and the page scrolls.
Item {
    id: mp
    property string mapShown: ""
    property var mapPreview: ({})
    property var libRows: []
    property var counts: ({})
    signal pick(string mapId)

    readonly property real boxW: ps.box.width
    readonly property bool two: boxW >= theme.bpTwoCol
    readonly property int listH: 220
    readonly property int previewMin: 380

    function showSelected() {
        for (var i = 0; i < rows.length; ++i)
            if (!rows[i].header && rows[i].id === mapShown) {
                libList.positionViewAtIndex(Math.max(0, i - (order === 0 ? 1 : 0)), ListView.Contain)  // with its realm header
                break
            }
    }
    onMapShownChanged: { showSelected(); floor3d = 0; yaw3d = yawHome; load3d() }
    // the 3-D model of the map shown (docs/UI_DESIGN.md "3-D map"): built by the bridge when the map, the floor
    // or the view changes - never per frame
    property int floor3d: 0
    property var preview3d: ({})
    // the model turned by dragging left / right (3-D only; a double-click resets it): rebuilt at most every 30 ms.
    // It opens a third of a turn round (a three-quarter view: every wall shows); dragged to 0 it is the pane's view.
    readonly property real yawHome: 30
    property real yaw3d: yawHome
    function load3d() { preview3d = bridge.mapView === "3d" && mapShown ? bridge.map3dFor(mapShown, floor3d, yaw3d) : ({}) }
    onFloor3dChanged: load3d()
    onYaw3dChanged: turnTimer.start()
    Timer { id: turnTimer; interval: 30; onTriggered: mp.load3d() }
    Connections { target: bridge; function onMapDetailChanged() { mp.load3d() } }
    Component.onCompleted: load3d()
    onOrderChanged: Qt.callLater(showSelected)
    function entryOf(mapId) {
        var maps = bridge.library.maps || []
        for (var i = 0; i < maps.length; ++i)
            if (maps[i].id === mapId) return maps[i]
        return ({})
    }
    function trainOf(mapId) { return mp.entryOf(mapId).train || ({}) }
    // list order: by realm (headers) or best trained first (flat; ties by name). Not saved: a view choice.
    property int order: 0
    readonly property var rows: {
        if (mp.order === 0) return mp.libRows
        var out = []
        for (var i = 0; i < mp.libRows.length; ++i)
            if (!mp.libRows[i].header) out.push(mp.libRows[i])
        out.sort(function (a, b) {
            var d = Number((b.train || {}).score || 0) - Number((a.train || {}).score || 0)
            return d !== 0 ? d : a.name.localeCompare(b.name)
        })
        return out
    }

    PageScroll {
        id: ps
        anchors.fill: parent
        // one column: the card's header, the bar, the list, then the diagram at its minimum
        contentMinHeight: mp.two ? 420 : library.bodyTop + 18 + mp.listH + 16 + mp.previewMin + 20

        Card {
            id: library
            width: mp.boxW
            height: ps.box.height
            eyebrow: "Live map pool"
            title: (mp.counts.total || 0) + " maps · " + (mp.counts.verified || 0) + " verified · " + (mp.counts.partial || 0) + " partial"
            bodyNatural: 0  // sized by the page, never by its content
            actions: [
                SegmentedSwitch {
                    objectName: "mapsOrder"
                    accessibleName: "Order of the map list"
                    options: ["By realm", "Best trained"]
                    segW: 88
                    current: mp.order
                    onPicked: (i) => mp.order = i
                }
            ]
            Item {
                anchors.fill: parent
                Rectangle {
                    id: libBar0
                    width: parent.width; height: 6; radius: 3
                    color: theme.surface2
                    Rectangle {
                        height: parent.height; radius: 3
                        width: parent.width * ((mp.counts.verified || 0) + 0.5 * (mp.counts.partial || 0)) / Math.max(1, mp.counts.total || 1)
                        color: theme.genDone
                    }
                }
                Item {
                    id: libListBox
                    y: 18
                    width: mp.two ? 2 * Math.floor(Math.min(400, parent.width * 0.44) / 2) : parent.width
                    height: mp.two ? parent.height - y : mp.listH
                    ListView {
                        id: libList
                        objectName: "mapsList"
                        // Gutter: the scrollbar sits beside the rows, never over the badges.
                        width: parent.width - theme.scrollBar - 8
                        height: parent.height
                        clip: true
                        model: mp.rows
                        boundsBehavior: Flickable.StopAtBounds
                        ScrollBar.vertical: libBar
                        delegate: Item {
                            width: ListView.view.width
                            height: modelData.header ? 36 : 32
                            readonly property bool picked: !modelData.header && modelData.id === mp.mapShown
                            Text {
                                visible: modelData.header
                                x: 8
                                width: parent.width - 16
                                height: parent.height
                                verticalAlignment: Text.AlignBottom
                                bottomPadding: 8
                                elide: Text.ElideRight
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
                            // Row: name, then the training bar (up to 120 px) and its percent; the map-data
                            // status pill only where the row has room for all three (it is always on the
                            // map's own panel). Narrower rows shorten the bar first (thinner below 96 px).
                            readonly property int pctW: rowTrain.pctW
                            readonly property int room: width - 12 - 8 - 130            // after the name's minimum
                            readonly property bool pill: room >= 120 + 8 + pctW + 12 + 72
                            readonly property int barW: pill ? 120 : Math.max(0, Math.min(120, room - 8 - pctW - 12))
                            Text {
                                visible: !modelData.header
                                x: 12
                                width: (parent.pill ? libBadge.x : rowTrain.x) - x - 12
                                height: parent.height
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                                text: modelData.name
                                color: theme.text
                                font.family: theme.font
                                font.pixelSize: 13
                                font.weight: parent.picked ? Font.DemiBold : Font.Normal
                            }
                            StatusBadge {
                                id: libBadge
                                objectName: "rowStatus"
                                visible: !modelData.header && parent.pill
                                x: parent.width - width - 8; y: 6
                                status: modelData.status
                            }
                            // how well trained: the bar with its notches and the percent (the stage word is
                            // on the map's own panel)
                            TrainingBar {
                                id: rowTrain
                                objectName: "rowTraining"
                                visible: !modelData.header
                                showWord: false
                                barW: parent.barW >= 40 ? parent.barW : 0
                                barH: barW >= 96 ? 6 : 4
                                width: implicitWidth
                                height: parent.height
                                x: (parent.pill ? libBadge.x - 12 : parent.width - 8) - width
                                train: modelData.train || ({})
                            }
                            HoverHandler { id: rowHover; enabled: !modelData.header }
                            TapHandler { enabled: !modelData.header; onTapped: mp.pick(modelData.id) }
                        }
                    }
                    ListFade { list: libList; width: libList.width; y: libList.height - height }
                    SlimScrollBar { id: libBar; x: parent.width - width; height: parent.height }
                }
                // the selected map's diagram, with the same detail the pane draws (MAP / TILES switches)
                Rectangle {
                    id: libPreview
                    objectName: "mapPreview"
                    x: mp.two ? libListBox.width + 16 : 0
                    y: mp.two ? 18 : libListBox.y + libListBox.height + 16
                    width: parent.width - x; height: parent.height - y
                    radius: theme.radiusSmall
                    color: theme.bg
                    border.width: 1
                    border.color: theme.hairline
                    MapCanvas {
                        id: libCanvas
                        anchors.fill: parent
                        anchors.margins: 2
                        anchors.topMargin: 36  // the 2D | 3D switch sits above the map, never on it
                        anchors.bottomMargin: trainPanel.height + 12  // training + the learned line
                        live: false
                        glass: 1.0
                        m3d: mp.preview3d
                        mapData: mp.mapPreview && mp.mapPreview.map ? mp.mapPreview.map : ({})
                        under: mp.mapPreview && mp.mapPreview.underlay ? mp.mapPreview.underlay : ({})
                        // drag left / right turns the 3-D model about the map's middle; a double-click resets it
                        MouseArea {
                            objectName: "mapsTurnArea"
                            anchors.fill: parent
                            enabled: libCanvas.view3d
                            cursorShape: enabled ? (pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor) : Qt.ArrowCursor
                            property real x0: 0
                            property real yaw0: 0
                            onPressed: (mouse) => { x0 = mouse.x; yaw0 = mp.yaw3d }
                            onPositionChanged: (mouse) => {
                                if (pressed) mp.yaw3d = ((Math.round(yaw0 + (mouse.x - x0) * 0.5) % 360) + 360) % 360
                            }
                            onDoubleClicked: mp.yaw3d = mp.yawHome
                        }
                    }
                    // how well trained this map is, and what play has taught about it (bridge.library)
                    Column {
                        id: trainPanel
                        objectName: "mapTraining"
                        readonly property var train: mp.trainOf(mp.mapShown)
                        anchors { left: parent.left; right: parent.right; bottom: parent.bottom; leftMargin: 14; rightMargin: 14; bottomMargin: 10 }
                        spacing: 3
                        Item {
                            width: parent.width
                            height: 20
                            Text {
                                id: trainCap
                                height: 20
                                verticalAlignment: Text.AlignVCenter
                                text: "TRAINING"
                                color: theme.textMute
                                font.family: theme.font
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                font.letterSpacing: 1.3
                            }
                            TrainingBar {
                                objectName: "mapTrainingBar"
                                x: trainCap.implicitWidth + 12
                                width: (panelStatus.visible ? panelStatus.x - 12 : parent.width) - x
                                height: 20
                                barW: Math.max(48, Math.min(160, width - pctW - 18 - 74))
                                barH: 6
                                train: trainPanel.train
                            }
                            // the map data's status (stub / partial / verified) lives here; the list shows it
                            // only where a row has room
                            StatusBadge {
                                id: panelStatus
                                objectName: "mapStatus"
                                visible: status !== "" && parent.width >= 300
                                x: parent.width - width
                                status: mp.entryOf(mp.mapShown).status || ""
                            }
                        }
                        Text {
                            width: parent.width
                            visible: text !== ""
                            wrapMode: Text.WordWrap
                            maximumLineCount: 2
                            elide: Text.ElideRight
                            text: trainPanel.train.limit ? "Limited by: " + trainPanel.train.limit : ""
                            color: theme.text
                            font.family: theme.font
                            font.pixelSize: 11
                        }
                        Text {
                            width: parent.width
                            visible: text !== ""
                            wrapMode: Text.WordWrap
                            maximumLineCount: 2
                            elide: Text.ElideRight
                            text: trainPanel.train.left ? "Likely left: " + trainPanel.train.left
                                  + (trainPanel.train.basis ? " (" + trainPanel.train.basis + ")" : "") : ""
                            color: theme.textDim
                            font.family: theme.font
                            font.pixelSize: 11
                        }
                        Text {
                            objectName: "mapLearned"
                            width: parent.width
                            height: 16
                            verticalAlignment: Text.AlignVCenter
                            elide: Text.ElideRight
                            text: (bridge.library.learned || {})[mp.mapShown] || "Not played with learn mode yet"
                            color: theme.textDim
                            font.family: theme.font
                            font.pixelSize: 11
                        }
                    }
                    // which map this is: the selected row is often scrolled out of the list (at 1024 x 697 the
                    // diagram stood there without a name)
                    Text {
                        objectName: "mapPreviewName"
                        x: 14; y: 8
                        width: (viewCtl.visible ? viewCtl.x - 8 : parent.width - 14) - x
                        height: 24
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: mp.entryOf(mp.mapShown).name || ""
                        color: theme.text
                        font.family: theme.font
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                    }
                    // 2D | 3D (the same setting as the Minimap card's VIEW) and, in 3-D on a two-floor map, the
                    // floor shown
                    Row {
                        id: viewCtl
                        objectName: "mapViewControls"
                        visible: libCanvas.hasMap
                        anchors { top: parent.top; right: parent.right; margins: 8 }
                        spacing: 8
                        SegmentedSwitch {
                            objectName: "mapsFloorSwitch"
                            visible: bridge.mapView === "3d" && (mp.preview3d.floors || []).length > 1
                            accessibleName: "Floor shown"
                            height: 24
                            segW: 56
                            options: visible ? mp.preview3d.floors : ["-"]
                            current: Math.max(0, mp.floor3d)
                            onPicked: (i) => mp.floor3d = i
                        }
                        SegmentedSwitch {
                            objectName: "mapsViewSwitch"
                            accessibleName: "Map view: top-down or 3-D"
                            height: 24
                            segW: 40
                            options: ["2D", "3D"]
                            current: bridge.mapView === "3d" ? 1 : 0
                            onPicked: (i) => bridge.setMapView(i === 1 ? "3d" : "2d")
                        }
                    }
                    Text {
                        visible: !libCanvas.hasMap
                        anchors.centerIn: parent
                        width: parent.width - 48
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: "No layout for this map yet: in a trial the pane shows only your own trail."
                        color: theme.textMute
                        font.family: theme.font
                        font.pixelSize: 13
                    }
                }
            }
        }
    }
}
