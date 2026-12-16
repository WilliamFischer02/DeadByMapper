import QtQuick
import QtQuick.Controls.Basic

// Minimap pane settings that matter before a trial, all applied live and saved:
//   SHOW  Auto | On | Off      - when the pane appears (Auto: loading screen -> scoreboard)
//   AS    Overlay | Window     - on top of the game (click-through) or a normal window (other monitor)
//   TRIAL Dashboard stays | Minimap only - whether this dashboard stays open while a trial runs
//   CENTRE You | Map           - until a LOCKED dot: your own trail around you (map as an inset), or the map
//   MAP   Clock | Zones | Off  - callout labels on the map (clock numbers around the edge, 3 x 3 zones)
//   TILES On | Off             - the 16 m tile lattice + the reference layout (dashed, one arrangement)
//   OPACITY                    - how see-through the overlay is (a window is solid)
//   SIZE  S | M | L | XL | XXL - the overlay's size (0.75x - 1.75x, M = the default; a window is resized by hand)
// plus the fallback keys, worded as fallbacks: generators and gates are detected by themselves.
Card {
    id: pc
    readonly property string pm: bridge.paneMode || "auto"
    readonly property bool windowed: bridge.paneWindow === "window"
    eyebrow: "Minimap pane"
    title: pm === "off" ? "Off until you switch it on"
         : (windowed ? "Window" : "Overlay") + (pm === "on" ? " · always shown" : " · shown in trials")
    pipColor: pm === "off" ? theme.off : "transparent"
    // every switch must fit (`minHeight`); the notes take what is left. Stacked (small window): room for all
    readonly property real switchesH: sizeRow.y + sizeRow.height
    readonly property real minHeight: Math.ceil(bodyTop + switchesH + 20)
    bodyNatural: switchesH + 8 + 3 * 15 + 6 + 2 * 15

    function keys() {
        var out = []
        if (bridge.genHotkey) out.push(bridge.genHotkey + " generator")
        if (bridge.gateHotkey) out.push(bridge.gateHotkey + " exit gate")
        if (bridge.noteHotkey) out.push(bridge.noteHotkey + " note")
        var fallback = out.length ? "Fallback keys if detection misses one: " + out.join(" · ") : ""
        if (bridge.floorHotkey) fallback += (fallback ? ". " : "") + bridge.floorHotkey + " on stairs: you are changing floor"
        var toggle = bridge.paneHotkey ? bridge.paneHotkey + " in the game shows or hides the minimap. " : ""
        return toggle + fallback
    }

    component Label: Text {
        height: 16
        verticalAlignment: Text.AlignVCenter
        color: theme.textMute
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
        font.letterSpacing: 1.3
    }

    Column {
        id: col
        width: parent.width
        spacing: 6

        // label column + switch, one row each; a row too narrow for both stacks the label above the switch
        SettingRow {
            width: parent.width; label: "SHOW"; controlNatural: modeSw.naturalWidth
            SegmentedSwitch {
                id: modeSw
                objectName: "paneModeSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Show the minimap"
                segW: 46
                options: ["Auto", "On", "Off"]
                current: Math.max(0, ["auto", "on", "off"].indexOf(pc.pm))
                onPicked: (i) => bridge.setPaneMode(["auto", "on", "off"][i])
            }
        }
        SettingRow {
            width: parent.width; label: "AS"; controlNatural: formSw.naturalWidth
            SegmentedSwitch {
                id: formSw
                objectName: "paneWindowSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Minimap as overlay or window"
                segW: 69
                options: ["Overlay", "Window"]
                current: pc.windowed ? 1 : 0
                onPicked: (i) => bridge.setPaneWindow(i === 1 ? "window" : "overlay")
            }
        }
        // during a trial: this dashboard stays open (map picker, trial controls at hand) or only the
        // minimap remains (settings.ui.dashboard_in_trial; a trial never raises or focuses the dashboard)
        SettingRow {
            width: parent.width; label: "TRIAL"; controlNatural: trialSw.naturalWidth
            SegmentedSwitch {
                id: trialSw
                objectName: "dashboardInTrialSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "During a trial: keep this dashboard open, or show only the minimap"
                segW: 92
                options: ["Dashboard stays", "Minimap only"]
                current: bridge.dashboardInTrial === false ? 1 : 0
                onPicked: (i) => bridge.setDashboardInTrial(i === 0)
            }
        }
        // the map top-down or as a 3-D model (docs/UI_DESIGN.md "3-D map"; also the dashboard's Maps page)
        SettingRow {
            width: parent.width; label: "VIEW"; controlNatural: viewSw.naturalWidth
            SegmentedSwitch {
                id: viewSw
                objectName: "mapViewSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Map view: top-down or 3-D"
                segW: 46
                options: ["2D", "3D"]
                current: bridge.mapView === "3d" ? 1 : 0
                onPicked: (i) => bridge.setMapView(i === 1 ? "3d" : "2d")
            }
        }
        // in a trial without a LOCKED dot: your own trail around you (the map as an inset), or the map as before
        // (docs/UI_DESIGN.md "Around you"; settings.ui.pane_center). LOCKED always shows the map.
        SettingRow {
            width: parent.width; label: "CENTRE"; controlNatural: centerSw.naturalWidth
            SegmentedSwitch {
                id: centerSw
                objectName: "paneCenterSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Until you are located: centre the minimap on you, or show the map"
                segW: 52
                options: ["You", "Map"]
                current: bridge.paneCenter === "map" ? 1 : 0
                onPicked: (i) => bridge.setPaneCenter(i === 1 ? "map" : "you")
            }
        }
        // map detail, drawn from numbers: callout labels and the tile layer (also on the dashboard maps)
        SettingRow {
            width: parent.width; label: "MAP"; controlNatural: calloutSw.naturalWidth
            SegmentedSwitch {
                id: calloutSw
                objectName: "mapCalloutsSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Map labels: clock numbers, zone numbers or none"
                segW: 48
                options: ["Clock", "Zones", "Off"]
                current: Math.max(0, ["clock", "zones", "off"].indexOf(bridge.mapCallouts || "clock"))
                onPicked: (i) => bridge.setMapCallouts(["clock", "zones", "off"][i])
            }
        }
        SettingRow {
            width: parent.width; label: "TILES"; controlNatural: tilesSw.naturalWidth
            SegmentedSwitch {
                id: tilesSw
                objectName: "mapTilesSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Tile lattice and reference layout on the map"
                segW: 46
                options: ["On", "Off"]
                current: bridge.mapTiles === false ? 1 : 0
                onPicked: (i) => bridge.setMapTiles(i === 0)
            }
        }
        // zoom in a little while a LOCKED dot is shown (docs/UI_DESIGN.md "Zoom on lock")
        SettingRow {
            width: parent.width; label: "ZOOM"; controlNatural: zoomSw.naturalWidth
            SegmentedSwitch {
                id: zoomSw
                objectName: "lockZoomSwitch"
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Zoom in on the map while the position is locked"
                segW: 46
                options: ["On lock", "Off"]
                current: bridge.lockZoom === false ? 1 : 0
                onPicked: (i) => bridge.setLockZoom(i === 0)
            }
        }

        // opacity: label, slider and value on one row
        Item {
            width: parent.width
            height: 28
            Label { id: opacityLabel; height: 28; text: "OPACITY" }
            Text {
                id: opacityValue
                anchors.right: parent.right
                width: Math.max(40, Math.ceil(implicitWidth))
                height: 28
                horizontalAlignment: Text.AlignRight
                verticalAlignment: Text.AlignVCenter
                text: pc.windowed ? "Solid" : Math.round(bridge.paneOpacity * 100) + " %"
                color: pc.windowed ? theme.textMute : theme.text
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
            }
            Slider {
                id: slider
                objectName: "paneOpacitySlider"
                x: Math.max(48, Math.ceil(opacityLabel.implicitWidth) + 8)
                width: parent.width - x - opacityValue.width - 8
                y: 2
                height: 24
                padding: 0
                enabled: !pc.windowed
                from: bridge.paneOpacityMin
                to: bridge.paneOpacityMax
                stepSize: 0.05
                snapMode: Slider.SnapAlways
                value: bridge.paneOpacity
                activeFocusOnTab: !pc.windowed
                Accessible.name: "Pane opacity"
                onMoved: bridge.setPaneOpacity(value)
                background: Item {
                    x: slider.leftPadding
                    y: slider.topPadding + slider.availableHeight / 2 - 2
                    width: slider.availableWidth
                    height: 4
                    Rectangle { anchors.fill: parent; radius: 2; color: theme.surface2 }
                    Rectangle {
                        width: slider.visualPosition * parent.width
                        height: parent.height
                        radius: 2
                        color: slider.enabled ? theme.player : theme.textMute
                    }
                }
                handle: Rectangle {
                    x: slider.leftPadding + slider.visualPosition * (slider.availableWidth - width)
                    y: slider.topPadding + slider.availableHeight / 2 - height / 2
                    width: 16; height: 16; radius: 8
                    color: !slider.enabled ? theme.textMute : slider.pressed ? theme.pressed : (slider.hovered ? theme.white : theme.player)
                    border.width: slider.activeFocus ? 2 : 1
                    border.color: slider.activeFocus ? theme.focusRing : theme.onLight
                    Behavior on color { ColorAnimation { duration: 150 } }
                }
            }
        }
        // overlay size: five steps, words not pixels (a window is resized by dragging its edges)
        SettingRow {
            id: sizeRow
            width: parent.width; label: "SIZE"; controlNatural: sizeSw.naturalWidth
            SegmentedSwitch {
                id: sizeSw
                objectName: "paneSizeSwitch"
                readonly property var steps: bridge.paneSizeSteps || [270, 360, 450, 540, 630]
                x: parent.controlX; y: parent.controlY; fit: parent.controlFit
                height: 28
                accessibleName: "Overlay size, small to largest"
                segW: 28
                enabled: !pc.windowed
                opacity: pc.windowed ? 0.5 : 1.0
                activeFocusOnTab: !pc.windowed
                options: ["S", "M", "L", "XL", "XXL"]
                current: steps.indexOf(bridge.paneSize)
                onPicked: (i) => bridge.setPaneSize(steps[i])
            }
        }
        Item { width: 1; height: 2 }
        // Notes take only the lines that fit under the switches (15 px a line; the narrowest, shortest
        // dashboard is 960 x 680): the in-game key first, what the form does after it.
        Text {
            id: keysNote
            readonly property int room: Math.floor((col.parent.height - y) / 15)
            visible: text !== "" && room > 0
            width: parent.width
            wrapMode: Text.WordWrap
            maximumLineCount: Math.max(1, Math.min(3, room))  // the minimap key + the fallback keys: three lines in the real (wider) font
            elide: Text.ElideRight
            text: pc.keys()
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 11
            lineHeight: 1.2
        }
        Text {
            id: formNote
            readonly property int room: Math.floor((col.parent.height - y) / 15)
            visible: room >= 2  // a half sentence explains nothing
            width: parent.width
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            elide: Text.ElideRight
            text: pc.windowed ? "A normal window: drag it to another monitor and resize it. It stays out of the way of the game."
                : bridge.isDemo ? "On top; click-through is off in the demo so you can tap the map."
                : "On top of the game. In a trial clicks go through it; outside one, drag it by its header."
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 11
            lineHeight: 1.2
        }
    }
}
