import QtQuick
import QtQuick.Controls.Basic

// Learning page: how well each map played in learn mode is trained (bridge.library.training, best first;
// learning/readiness.py). One row per map: name, trials, the training bar with its stage word, and the
// one thing that limits it. Honest by construction: "Locks on" needs checked correct locks on real
// trials, and the card says when there are none.
Card {
    id: mt
    readonly property var rows: bridge.library.training || []
    readonly property int rowH: 44
    readonly property bool anyLocks: rows.some(function (r) { return r.stage === "Locks on" })
    readonly property int listMax: 6
    readonly property int listH: Math.min(rows.length, listMax) * rowH
    bodyNatural: intro.height + (rows.length > 0 ? 10 + listH : 0)
    eyebrow: "Map training"
    title: rows.length === 0 ? "No map played in learn mode yet"
         : rows.length + (rows.length === 1 ? " map played" : " maps played")

    Text {
        id: intro
        width: parent.width
        wrapMode: Text.WordWrap
        text: "Stages: No data · Outline only · Learning · Finds areas · Locks on. A map only reaches Locks on"
              + " when its automatic locks were checked on real trials"
              + (mt.anyLocks ? "." : " - no map has that yet.")
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 12
        lineHeight: 1.2
    }
    ListView {
        id: list
        objectName: "mapTrainingList"
        visible: mt.rows.length > 0
        y: intro.height + 10
        width: parent.width - (bar.visible ? theme.scrollBar + 8 : 0)
        height: Math.max(mt.listH, parent.height - y)
        clip: true
        model: mt.rows
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: bar
        delegate: Item {
            width: ListView.view.width
            height: mt.rowH
            Text {
                id: nm
                width: parent.width - tbar.width - 12
                height: 18
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: modelData.name + "  ·  " + modelData.trials + (modelData.trials === 1 ? " trial" : " trials")
                color: theme.text
                font.family: theme.font
                font.pixelSize: 13
            }
            TrainingBar {
                id: tbar
                x: parent.width - width
                width: Math.min(250, Math.round(parent.width * 0.55))
                barW: Math.max(40, Math.min(120, width - pctW - 18 - 74))
                height: 18
                train: modelData
            }
            Text {
                y: 20
                width: parent.width
                height: 16
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: (modelData.limit || "") + (modelData.left ? " · left: " + modelData.left : "")
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 11
            }
        }
    }
    SlimScrollBar { id: bar; visible: list.visible && list.contentHeight > list.height + 1; x: parent.width - width; y: list.y; height: list.height }
}
