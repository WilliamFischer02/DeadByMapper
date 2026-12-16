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
        for (var i = 0; i < libRows.length; ++i)
            if (!libRows[i].header && libRows[i].id === mapShown) {
                libList.positionViewAtIndex(Math.max(0, i - 1), ListView.Contain)  // with its realm header
                break
            }
    }
    onMapShownChanged: showSelected()
    function trainOf(mapId) {
        var maps = bridge.library.maps || []
        for (var i = 0; i < maps.length; ++i)
            if (maps[i].id === mapId) return maps[i].train || ({})
        return ({})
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
            title: (mp.counts.total || 0) + " maps · " + (mp.counts.verified || 0) + " mapped · " + (mp.counts.partial || 0) + " partial"
            bodyNatural: 0  // sized by the page, never by its content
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
                    width: mp.two ? 2 * Math.floor(Math.min(340, parent.width * 0.42) / 2) : parent.width
                    height: mp.two ? parent.height - y : mp.listH
                    ListView {
                        id: libList
                        objectName: "mapsList"
                        // Gutter: the scrollbar sits beside the rows, never over the badges.
                        width: parent.width - theme.scrollBar - 8
                        height: parent.height
                        clip: true
                        model: mp.libRows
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
                            Text {
                                visible: !modelData.header
                                x: 12
                                width: parent.width - libBadge.width - 28 - (rowTrain.visible ? rowTrain.width + 10 : 0)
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
                            // how well trained (the word is on the map's own panel; here the bar and its notches)
                            TrainingBar {
                                id: rowTrain
                                objectName: "rowTraining"
                                visible: !modelData.header && parent.width >= 220
                                showWord: false
                                barW: 40
                                width: barW
                                height: parent.height
                                x: libBadge.x - width - 10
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
                        anchors.bottomMargin: trainPanel.height + 12  // training + the learned line
                        live: false
                        glass: 1.0
                        mapData: mp.mapPreview && mp.mapPreview.map ? mp.mapPreview.map : ({})
                        under: mp.mapPreview && mp.mapPreview.underlay ? mp.mapPreview.underlay : ({})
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
                            height: 16
                            Text {
                                id: trainCap
                                height: 16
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
                                width: parent.width - x
                                height: 16
                                barW: Math.max(48, Math.min(160, Math.round((parent.width - x) * 0.45)))
                                train: trainPanel.train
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
    }
}
