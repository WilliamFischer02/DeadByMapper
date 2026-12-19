import QtQuick
import QtQuick.Controls.Basic

// Learning page: "How close are you?" (learning/forecast.py, docs/LEARNING.md "Forecast"). One plain answer,
// the chance that the next match lands on a map at each training stage, the three maps closest to the next
// stage with the one thing each lacks, and one action (place a route). What the estimate rests on is a small
// line with the whole text in a tooltip. Honest by construction: "Locks on" is never forecast as a number -
// it needs checked locks on real trials.
Card {
    id: fc
    readonly property var f: (bridge.library || {}).forecast || ({})
    readonly property var bars: fc.f.bars || []
    readonly property var closest: fc.f.closest || []
    readonly property var act: fc.f.action || ({})
    signal openRoute(string key)
    eyebrow: "How close are you?"
    title: ""

    function ink(stage) {
        return stage === "Locks on" ? theme.genDone : stage === "Finds areas" ? theme.gate
             : stage === "Learning" ? theme.warn : theme.textMute
    }
    function pct(v) {
        var p = v * 100
        return p > 0 && p < 1 ? "< 1 %" : Math.round(p) + " %"
    }

    Column {
        id: col
        width: parent.width
        spacing: 10

        Text {
            objectName: "forecastHeadline"
            width: parent.width
            wrapMode: Text.WordWrap
            text: fc.f.headline || "Nothing to forecast yet"
            color: theme.text
            font.family: theme.font
            font.pixelSize: 18
            font.weight: Font.DemiBold
            lineHeight: 1.1
        }
        Text {
            objectName: "forecastDetail"
            width: parent.width
            visible: text !== ""
            wrapMode: Text.WordWrap
            maximumLineCount: 3
            elide: Text.ElideRight
            text: fc.f.detail || ""
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 13
            lineHeight: 1.2
        }

        // ---- the next match: the chance it lands on a map at each stage
        Text { visible: fc.bars.length > 0; width: parent.width; height: 16; elide: Text.ElideRight; verticalAlignment: Text.AlignVCenter; text: width < 330 ? "YOUR NEXT MAP IS" : "YOUR NEXT MATCH LANDS ON A MAP THAT IS"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
        Column {
            width: parent.width
            spacing: 4
            Repeater {
                model: fc.bars
                Item {
                    width: parent.width
                    height: 16
                    Accessible.role: Accessible.ProgressBar
                    Accessible.name: modelData.stage + ": " + fc.pct(modelData.chance)
                    Text {
                        id: lab
                        width: 96
                        height: 16
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: modelData.stage
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 12
                    }
                    Rectangle {
                        id: track
                        x: lab.width + 8
                        y: 5
                        width: Math.max(40, Math.min(360, parent.width - x - 60))
                        height: 6
                        radius: 3
                        color: theme.surface2
                        border.width: 1
                        border.color: theme.hairline
                        Rectangle {
                            visible: modelData.chance > 0
                            width: Math.max(6, Math.round(modelData.chance * parent.width))
                            height: parent.height
                            radius: parent.radius
                            color: fc.ink(modelData.stage)
                        }
                    }
                    Text {
                        x: track.x + track.width + 8  // beside its bar: a wide card does not part a number from it
                        width: 52
                        height: 16
                        horizontalAlignment: Text.AlignRight
                        verticalAlignment: Text.AlignVCenter
                        text: fc.pct(modelData.chance)
                        color: theme.text
                        font.family: theme.font
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                }
            }
        }

        // ---- closest to the next stage
        Text { visible: fc.closest.length > 0; height: 16; verticalAlignment: Text.AlignVCenter; text: "CLOSEST TO FINDING YOUR AREA"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
        Column {
            width: parent.width
            spacing: 6
            Repeater {
                model: fc.closest
                Column {
                    width: parent.width
                    spacing: 1
                    Text {
                        width: parent.width
                        height: 17
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: modelData.name + "  ·  " + modelData.need
                        color: theme.text
                        font.family: theme.font
                        font.pixelSize: 13
                    }
                    Text {
                        width: parent.width
                        height: 15
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: modelData.lacks
                        color: theme.textMute
                        font.family: theme.font
                        font.pixelSize: 11
                    }
                }
            }
        }

        ActionButton {
            objectName: "forecastAction"
            visible: !!fc.act.key
            primary: true
            text: fc.act.text || ""
            onClicked: fc.openRoute(fc.act.key)
        }
        Text {
            objectName: "forecastWaiting"
            width: parent.width
            visible: text !== ""
            wrapMode: Text.WordWrap
            text: fc.f.waiting ? fc.f.waiting + (fc.act.key ? " on the Routes page. This one brings a map closest (estimate)." : " on the Routes page.") : ""
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 12
        }

        Text {
            id: basis
            objectName: "forecastBasis"
            width: parent.width
            wrapMode: Text.WordWrap
            maximumLineCount: 2  // the basis is what the forecast rests on: one line cut it off mid-sentence at 1024 px
            visible: text !== ""
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: fc.f.basis ? "Based on " + fc.f.basis : ""
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 11
            HoverHandler { id: bh }
            ToolTip.visible: bh.hovered && basis.truncated
            ToolTip.text: basis.text
            ToolTip.delay: 400
        }
    }
}
