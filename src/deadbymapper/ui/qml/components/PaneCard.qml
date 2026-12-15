import QtQuick
import QtQuick.Controls.Basic

// Minimap pane settings that matter before a trial, all applied live and saved:
//   SHOW  Auto | On | Off      - when the pane appears (Auto: loading screen -> scoreboard)
//   AS    Overlay | Window     - on top of the game (click-through) or a normal window (other monitor)
//   TRIAL Dashboard stays | Minimap only - whether this dashboard stays open while a trial runs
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

        // label column + switch, one row each (fits the narrowest dashboard)
        Row {
            spacing: 0
            Label { width: 48; height: 28; text: "SHOW" }
            SegmentedSwitch {
                objectName: "paneModeSwitch"
                height: 28
                accessibleName: "Show the minimap"
                segW: 46
                options: ["Auto", "On", "Off"]
                current: Math.max(0, ["auto", "on", "off"].indexOf(pc.pm))
                onPicked: (i) => bridge.setPaneMode(["auto", "on", "off"][i])
            }
        }
        Row {
            spacing: 0
            Label { width: 48; height: 28; text: "AS" }
            SegmentedSwitch {
                objectName: "paneWindowSwitch"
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
        Row {
            spacing: 0
            Label { width: 48; height: 28; text: "TRIAL" }
            SegmentedSwitch {
                objectName: "dashboardInTrialSwitch"
                height: 28
                accessibleName: "During a trial: keep this dashboard open, or show only the minimap"
                segW: 92
                options: ["Dashboard stays", "Minimap only"]
                current: bridge.dashboardInTrial === false ? 1 : 0
                onPicked: (i) => bridge.setDashboardInTrial(i === 0)
            }
        }
        // map detail, drawn from numbers: callout labels and the tile layer (also on the dashboard maps)
        Row {
            spacing: 0
            Label { width: 48; height: 28; text: "MAP" }
            SegmentedSwitch {
                objectName: "mapCalloutsSwitch"
                height: 28
                accessibleName: "Map labels: clock numbers, zone numbers or none"
                segW: 48
                options: ["Clock", "Zones", "Off"]
                current: Math.max(0, ["clock", "zones", "off"].indexOf(bridge.mapCallouts || "clock"))
                onPicked: (i) => bridge.setMapCallouts(["clock", "zones", "off"][i])
            }
        }
        Row {
            spacing: 0
            Label { width: 48; height: 28; text: "TILES" }
            SegmentedSwitch {
                objectName: "mapTilesSwitch"
                height: 28
                accessibleName: "Tile lattice and reference layout on the map"
                segW: 46
                options: ["On", "Off"]
                current: bridge.mapTiles === false ? 1 : 0
                onPicked: (i) => bridge.setMapTiles(i === 0)
            }
        }

        // opacity: label, slider and value on one row
        Item {
            width: parent.width
            height: 28
            Label { width: 48; height: 28; text: "OPACITY" }
            Text {
                id: opacityValue
                anchors.right: parent.right
                width: 40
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
                x: 56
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
        Row {
            spacing: 0
            Label { width: 48; height: 28; text: "SIZE" }
            SegmentedSwitch {
                objectName: "paneSizeSwitch"
                readonly property var steps: bridge.paneSizeSteps || [270, 360, 450, 540, 630]
                height: 28
                accessibleName: "Overlay size, small to largest"
                segW: 28  // five words in the width of the MAP row (the narrowest dashboard, 960 x 680)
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
