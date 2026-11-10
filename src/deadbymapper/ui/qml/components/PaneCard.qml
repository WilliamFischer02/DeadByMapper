import QtQuick
import QtQuick.Controls.Basic

// Minimap pane settings that matter before a trial: how see-through it is (applies live, saved),
// whether it lets clicks through to the game, and the hotkeys that work without touching it.
Card {
    id: pc
    eyebrow: "Minimap pane"
    title: bridge.paneOpacity >= 0.95 ? "Solid over the game"
         : bridge.paneOpacity >= 0.75 ? "Slightly see-through"
         : bridge.paneOpacity >= 0.55 ? "See-through" : "Very see-through"

    function keys() {
        var out = []
        if (bridge.genHotkey) out.push(bridge.genHotkey + " at a generator")
        if (bridge.gateHotkey) out.push(bridge.gateHotkey + " at an exit gate")
        if (bridge.noteHotkey) out.push(bridge.noteHotkey + " marks a moment")
        return out.join(" · ")
    }

    Column {
        width: parent.width
        spacing: 8

        Item {
            width: parent.width
            height: 16
            Text {
                height: 16
                verticalAlignment: Text.AlignVCenter
                text: "OPACITY"
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 11
                font.weight: Font.DemiBold
                font.letterSpacing: 1.3
            }
            Text {
                anchors.right: parent.right
                height: 16
                verticalAlignment: Text.AlignVCenter
                text: Math.round(bridge.paneOpacity * 100) + " %"
                color: theme.text
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
            }
        }
        Slider {
            id: slider
            objectName: "paneOpacitySlider"
            width: parent.width
            height: 24
            padding: 0
            from: bridge.paneOpacityMin
            to: bridge.paneOpacityMax
            stepSize: 0.05
            snapMode: Slider.SnapAlways
            value: bridge.paneOpacity
            activeFocusOnTab: true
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
                    color: theme.player
                }
            }
            handle: Rectangle {
                x: slider.leftPadding + slider.visualPosition * (slider.availableWidth - width)
                y: slider.topPadding + slider.availableHeight / 2 - height / 2
                width: 16; height: 16; radius: 8
                color: slider.pressed ? theme.pressed : (slider.hovered ? theme.white : theme.player)
                border.width: slider.activeFocus ? 2 : 1
                border.color: slider.activeFocus ? theme.focusRing : theme.onLight
                Behavior on color { ColorAnimation { duration: 150 } }
            }
        }
        Text {
            width: parent.width
            wrapMode: Text.WordWrap
            text: "Lower lets more of the game show through. Markers and text always stay solid."
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 11
            lineHeight: 1.2
        }
        Rectangle { width: parent.width; height: 1; color: theme.hairline }
        Text {
            width: parent.width
            wrapMode: Text.WordWrap
            text: bridge.clickThrough ? "Click-through is on: every click goes to the game."
                                      : bridge.isDemo ? "Click-through is off in the demo, so you can tap the map."
                                                      : "Click-through is off: the pane takes taps."
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 11
            lineHeight: 1.2
        }
        Text {
            visible: text !== ""
            width: parent.width
            wrapMode: Text.WordWrap
            text: pc.keys()
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 11
            lineHeight: 1.2
        }
    }
}
