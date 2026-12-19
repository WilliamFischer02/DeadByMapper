import QtQuick
import QtQuick.Controls.Basic

// Learn mode on the dashboard: the Learn / Normal switch, what is being recorded, what the digest is
// doing, and what has been learned so far (one row per topic, a level word + bar, never a percentage).
Card {
    id: lc
    readonly property var lv: bridge.learn
    readonly property bool on: lv.enabled === true
    readonly property bool rec: lv.recording === true
    readonly property var topics: lv.topics || []
    readonly property var gains: lv.lastGain || []
    readonly property string ds: lv.digestState || "idle"

    function fmtGb(gb) {
        if (!(gb > 0)) return "None"
        return gb < 1 ? Math.max(1, Math.round(gb * 1024)) + " MB" : gb.toFixed(1) + " GB"
    }
    readonly property bool paused: lc.on && (lv.paused || "") !== ""
    function fmtFree(gb) { return (gb || 0).toFixed(1).replace(/\.0$/, "") + " GB" }
    function recordLine() {
        // on, and nothing is kept: say so instead of "ready" (the drive is too full for learn mode)
        if (lc.paused) return "Paused: this drive has " + fmtFree(lv.freeGb) + " free, learn mode needs "
                              + fmtFree(lv.needGb) + ". It resumes by itself when space is freed."
        if (lc.rec) return "Recording picture and sound · " + (lv.recordedMin || 0).toFixed(1) + " min this session"
        if (lc.on) return bridge.isDemo ? "Demo mode has nothing real to learn from: live trials only."
                                        : "Ready: recording starts with the game. Nothing to do in game."
        return "Nothing is recorded. Switch to Learn to teach DeadByMapper from your own trials."
    }
    function digestLine() {
        if (lc.ds === "waiting") return "Waiting for the trial to end, then it learns in the background"
        if (lc.ds === "digesting") return lv.digestDetail || "Learning from the last session"
        if (lc.ds === "error") return "Could not learn from the last session: " + (lv.digestDetail || "unknown error")
        if ((lv.pending || 0) > 0) return (lv.pending) + (lv.pending === 1 ? " session" : " sessions") + " waiting to be learned"
        if ((lv.digested || 0) > 0) return "Up to date"
        return ""
    }

    bodyNatural: 0  // sized by its page (the topic list scrolls inside)
    eyebrow: "Learning"
    title: lc.paused ? "Learn mode paused" : lc.rec ? "Recording" : lc.on ? "Learn mode" : "Normal mode"
    pipColor: lc.paused ? theme.warn : lc.rec ? theme.rec : lc.on ? theme.ok : "transparent"
    pipPulse: lc.rec && !lc.paused
    actions: [
        SegmentedSwitch {
            objectName: "learnSwitch"
            accessibleName: "Learn mode"
            options: ["Normal", "Learn"]
            current: lc.on ? 1 : 0
            onPicked: (i) => bridge.setLearn(i === 1)
        }
    ]

    Column {
        id: top
        width: parent.width
        spacing: 4
        Text {
            width: parent.width
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            elide: Text.ElideRight
            lineHeight: 1.2
            text: lc.recordLine()
            color: lc.paused ? theme.warn : theme.textDim
            font.family: theme.font
            font.pixelSize: 13
        }
        Text {
            visible: text !== ""
            width: parent.width
            height: 16
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: lc.digestLine()
            color: lc.ds === "error" ? theme.warn : theme.textMute
            font.family: theme.font
            font.pixelSize: 11
        }
    }

    Flow {
        id: stats
        y: top.height + 12
        width: parent.width
        spacing: 24
        Repeater {
            model: [
                { k: "TRIALS LEARNED", v: String(lc.lv.trials || 0) },
                { k: "SESSIONS", v: (lc.lv.digested || 0) + ((lc.lv.pending || 0) > 0 ? " + " + lc.lv.pending + " waiting" : "") },
                { k: "STORAGE", v: lc.fmtGb(lc.lv.mediaGb || 0) }
            ]
            Column {
                spacing: 2
                Text { text: modelData.k; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                Text { text: modelData.v; color: theme.text; font.family: theme.font; font.pixelSize: 15; font.weight: Font.DemiBold }
            }
        }
    }

    Rectangle {
        id: rule
        y: stats.y + stats.height + 12
        width: parent.width; height: 1
        color: theme.hairline
    }

    // ---- what has been learned
    Item {
        id: area
        y: rule.y + 1
        width: parent.width
        height: parent.height - y

        Column {
            visible: lc.topics.length === 0
            anchors.centerIn: parent
            width: parent.width
            spacing: 4
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: "Nothing learned yet"
                color: theme.text
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
            }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: "Play a trial in learn mode — nothing to do in game."
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 13
            }
        }

        ListView {
            id: list
            visible: lc.topics.length > 0
            y: 4
            width: parent.width - theme.scrollBar - 8
            height: parent.height - y
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            model: lc.topics
            ScrollBar.vertical: bar
            // a narrow card (the Learning page beside the forecast at 1024 px) gives the words the whole row and puts
            // the meter under them: beside a 96 px meter the titles were cut to "Movement seen b..." and the details to
            // nothing
            readonly property bool narrow: width < 360
            delegate: Item {
                id: row
                readonly property bool narrow: list.narrow
                width: ListView.view.width
                height: narrow ? 78 : 44
                Text {
                    y: 6
                    width: row.narrow ? parent.width : parent.width - meter.width - 12
                    height: 18
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    text: modelData.title
                    color: theme.text
                    font.family: theme.font
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
                Text {
                    y: 24
                    width: row.narrow ? parent.width : parent.width - meter.width - 12
                    height: 16
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    text: modelData.detail
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 11
                }
                LevelMeter {
                    id: meter
                    x: parent.width - width
                    y: row.narrow ? 42 : 6
                    level: modelData.level
                    trend: modelData.trend
                }
            }
            footer: Column {
                width: ListView.view ? ListView.view.width : 0
                visible: lc.gains.length > 0
                height: visible ? implicitHeight + 8 : 0
                topPadding: 8
                spacing: 2
                Text {
                    height: 16
                    verticalAlignment: Text.AlignVCenter
                    text: "LAST DIGEST"
                    color: theme.textMute
                    font.family: theme.font
                    font.pixelSize: 11
                    font.weight: Font.DemiBold
                    font.letterSpacing: 1.3
                }
                Repeater {
                    model: lc.gains
                    Text {
                        width: parent.width
                        elide: Text.ElideRight
                        text: modelData
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 11
                    }
                }
            }
        }
        ListFade { list: list; visible: list.visible && !list.atYEnd; width: list.width; y: parent.height - height }
        SlimScrollBar { id: bar; x: parent.width - width; y: 4; height: parent.height - 4 }
    }
}
