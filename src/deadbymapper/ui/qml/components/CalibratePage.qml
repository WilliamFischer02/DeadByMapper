import QtQuick

// Calibrate page: the mouse turn rate, honestly. No wizard, no in-game ritual.
//   left   what the app uses (counts per full turn, degrees per count), where it comes from, how sure
//          it is in words + a meter (never a raw sigma), which game settings it belongs to, and what
//          improves it (just playing).
//   right  an optional number of your own (replaces the learned value; "Use learned value" undoes it)
//          and the fallback keys.
// Small windows (docs/UI_DESIGN.md "Small windows"): two columns from bpTwoCol up, stacked below it;
// every card at least its natural height, and the page scrolls when the window is shorter.
Item {
    id: page
    readonly property var cal: bridge.calibration || ({})
    readonly property string src: cal.source || "placeholder"
    readonly property bool inTrial: bridge.mode === "match" || bridge.mode === "loading"
    property int gap: theme.gap
    readonly property real boxW: ps.box.width
    readonly property bool two: boxW >= theme.bpTwoCol
    // even widths: card edges land on whole device pixels at 150 % too
    readonly property int leftW: two ? 2 * Math.floor((boxW - gap) * (boxW >= theme.bpThreeCol ? 0.28 : 0.45) / 2) : boxW
    readonly property real rightNeed: own.naturalHeight + gap + keys.naturalHeight
    readonly property real twoH: Math.max(ps.height, used.naturalHeight, rightNeed)
    property string unit: "turn"     // "turn" = counts per full turn, "deg" = degrees per count
    property string saved: ""        // feedback after Use / Use learned

    function grouped(n) {
        var s = String(Math.round(n || 0)), out = ""
        while (s.length > 3) { out = "," + s.slice(-3) + out; s = s.slice(0, -3) }
        return s + out
    }
    function title() {
        if (src === "learned") return "Learned from " + (cal.trials || 0) + ((cal.trials || 0) === 1 ? " trial" : " trials")
        if (src === "settings") return "Typed in by you"
        if (src === "simulator") return "The demo's simulated mouse"
        if (src === "carried") return "Carried over from other game settings"
        if (src === "seed") return "Starting value, not yet measured on this PC"
        return "Rough starting value"
    }
    function sourceLine() {
        if (src === "learned") return "Measured from your own trials: how far the picture turns for each mouse count."
        if (src === "settings") return "Your own number is used as it is. The app keeps learning in the background, but does not change it."
        if (src === "simulator") return "Demo mode drives a simulated survivor; your mouse is not used."
        if (src === "carried") return "Measured in your trials under other game settings and carried over with extra uncertainty. It tightens as you play with these settings."
        if (src === "seed") return "A value measured on earlier recordings at sensitivity 50, used until your own trials on this PC replace it."
        return "Nothing measured yet, so the breadcrumb's turns are only roughly right. It fixes itself as you play."
    }
    function settingsLine() {
        var parts = []
        if (cal.sensitivity) parts.push("mouse sensitivity " + cal.sensitivity)
        if (cal.fov) parts.push("field of view " + cal.fov)
        return parts.length ? "For your game's " + parts.join(" and ") + "." : "Your game's settings have not been read yet."
    }
    readonly property real preview: field.text.trim() === "" ? -1 : bridge.parseTurnRate(field.text, page.unit)

    PageScroll {
        id: ps
        anchors.fill: parent
        contentMinHeight: page.two ? page.twoH : used.naturalHeight + page.gap + page.rightNeed

    // ------------------------------------------------------------------ what the app uses
    Card {
        id: used
        width: page.leftW; height: page.two ? page.twoH : naturalHeight
        eyebrow: "Mouse turn rate"
        title: page.title()
        pipColor: page.cal.rough ? theme.warn : page.src === "settings" ? theme.gate : theme.ok
        Column {
            width: parent.width
            spacing: 16
            Flow {
                width: parent.width
                spacing: 16
                Column {
                    spacing: 2
                    Text { text: "COUNTS PER FULL TURN"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                    Text { objectName: "countsPerTurn"; text: page.grouped(page.cal.countsPerTurn); color: theme.text; font.family: theme.fontDisplay; font.pixelSize: 22; font.weight: Font.DemiBold }
                }
                Column {
                    spacing: 2
                    Text { text: "DEGREES PER COUNT"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                    Text { text: (page.cal.degPerCount || 0).toFixed(4) + "°"; color: theme.text; font.family: theme.fontDisplay; font.pixelSize: 22; font.weight: Font.DemiBold }
                }
            }
            Text {
                width: parent.width
                wrapMode: Text.WordWrap
                text: page.sourceLine()
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 13
                lineHeight: 1.2
            }
            Text {
                // where the number comes from and what was assumed (a transfer between settings)
                objectName: "calDetail"
                visible: (page.src === "carried" || page.src === "seed") && !!page.cal.detail
                width: parent.width
                wrapMode: Text.WordWrap
                text: page.cal.detail || ""
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 12
                lineHeight: 1.2
            }
            // how sure: a word and a bar (never a sigma). A typed-in number has no meter: it is yours.
            Column {
                width: parent.width
                spacing: 6
                Item {
                    width: parent.width
                    height: 16
                    Text { id: sureLabel; height: 16; verticalAlignment: Text.AlignVCenter; text: "HOW SURE"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                    Text {
                        objectName: "calibrationWord"
                        anchors.right: parent.right
                        width: Math.min(implicitWidth, parent.width - sureLabel.implicitWidth - 12)
                        horizontalAlignment: Text.AlignRight
                        elide: Text.ElideRight
                        height: 16
                        verticalAlignment: Text.AlignVCenter
                        text: page.cal.word || ""
                        color: page.cal.rough ? theme.warn : theme.text
                        font.family: theme.font
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                    }
                }
                Rectangle {
                    visible: (page.cal.level || 0) >= 0
                    width: parent.width; height: 6; radius: 3
                    color: theme.surface2
                    Rectangle {
                        width: Math.max(6, Math.round(parent.width * Math.max(0, Math.min(1, page.cal.level || 0))))
                        height: parent.height; radius: 3
                        color: page.cal.rough ? theme.warn : theme.gate
                    }
                }
            }
            Rectangle { width: parent.width; height: 1; color: theme.hairline }
            Column {
                width: parent.width
                spacing: 6
                Text { height: 16; verticalAlignment: Text.AlignVCenter; text: "BELONGS TO"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                Text {
                    width: parent.width
                    wrapMode: Text.WordWrap
                    text: page.settingsLine() + " Change either in game and a fresh value is learned for the new settings."
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                    lineHeight: 1.2
                }
            }
            Column {
                width: parent.width
                spacing: 6
                Text { height: 16; verticalAlignment: Text.AlignVCenter; text: "WHAT IMPROVES IT"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                Text {
                    width: parent.width
                    wrapMode: Text.WordWrap
                    text: "Just play — every trial tightens it. Looking all the way around once while standing still (for example while repairing) pins it down."
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                    lineHeight: 1.2
                }
            }
        }
    }

    // ------------------------------------------------------------------ your own number (optional)
    Card {
        id: own
        x: page.two ? page.leftW + page.gap : 0
        y: page.two ? 0 : used.height + page.gap
        width: page.two ? 2 * Math.floor((page.boxW - x) / 2) : page.boxW
        height: naturalHeight
        eyebrow: "Optional"
        title: "Use your own number"
        Column {
            width: parent.width
            spacing: 10
            Text {
                width: parent.width
                wrapMode: Text.WordWrap
                text: "Only if you know your exact turn rate. It replaces the learned value" + (page.inTrial ? " from the next trial." : ".")
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 13
                lineHeight: 1.2
            }
            SegmentedSwitch {
                objectName: "turnUnitSwitch"
                accessibleName: "Unit of the turn rate"
                segW: 64
                fit: parent.width
                options: ["Counts per turn", "Degrees per count"]
                current: page.unit === "deg" ? 1 : 0
                onPicked: (i) => { page.unit = i === 1 ? "deg" : "turn"; page.saved = "" }
            }
            Rectangle {
                width: parent.width
                height: 32
                radius: theme.radiusSmall
                color: theme.field
                border.color: field.activeFocus ? theme.focusRing : theme.hairlineStrong
                border.width: field.activeFocus ? 2 : 1
                TextInput {
                    id: field
                    objectName: "turnRateField"
                    x: 10
                    width: parent.width - 20
                    height: parent.height
                    verticalAlignment: TextInput.AlignVCenter
                    clip: true
                    color: theme.text
                    selectionColor: theme.selection
                    selectedTextColor: theme.text
                    selectByMouse: true
                    activeFocusOnTab: true
                    inputMethodHints: Qt.ImhFormattedNumbersOnly
                    font.family: theme.font
                    font.pixelSize: 13
                    Accessible.name: page.unit === "turn" ? "Mouse counts per full turn" : "Degrees per mouse count"
                    onTextChanged: page.saved = ""
                    Keys.onReturnPressed: useBtn.clicked()
                    Keys.onEnterPressed: useBtn.clicked()
                }
                Text {
                    x: 10
                    height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    visible: field.text === ""
                    text: page.unit === "turn" ? "e.g. 7,200 counts for 360°" : "e.g. 0.05° per count"
                    color: theme.textMute
                    font.family: theme.font
                    font.pixelSize: 13
                }
            }
            Text {
                width: parent.width
                height: 16
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: page.saved !== "" ? page.saved
                    : field.text.trim() === "" ? ""
                    : page.preview < 0 ? "That does not look like a turn rate."
                    : page.unit === "turn" ? "= " + page.preview.toFixed(4) + "° per count"
                    : "= " + page.grouped(360 / page.preview) + " counts per full turn"
                color: page.saved !== "" ? theme.ok : page.preview < 0 ? theme.warn : theme.textMute
                font.family: theme.font
                font.pixelSize: 11
            }
            Row {
                spacing: 8
                ActionButton {
                    id: useBtn
                    objectName: "useTurnRate"
                    text: "Use this value"
                    primary: true
                    enabledLook: page.preview > 0
                    onClicked: {
                        if (bridge.setTurnRate(field.text, page.unit))
                            page.saved = page.inTrial ? "Saved — used from the next trial." : "Saved — in use now."
                    }
                }
                ActionButton {
                    objectName: "useLearned"
                    visible: page.src === "settings"
                    text: "Use learned value"
                    onClicked: { bridge.clearTurnRate(); field.text = ""; page.saved = "Back to the learned value." }
                }
            }
        }
    }

    // ------------------------------------------------------------------ fallback keys
    Card {
        id: keys
        x: own.x; width: own.width
        y: own.y + own.height + page.gap
        height: page.two ? Math.max(naturalHeight, page.twoH - y) : naturalHeight
        eyebrow: "Keys in the game"
        title: "Minimap key and fallbacks"
        Column {
            width: parent.width
            spacing: 8
            Repeater {
                model: [
                    { key: bridge.paneHotkey, what: "Show or hide the minimap" },
                    { key: bridge.genHotkey, what: "I'm at a generator (if detection misses it)" },
                    { key: bridge.gateHotkey, what: "I'm at an exit gate (if detection misses it)" },
                    { key: bridge.noteHotkey, what: "Note this moment (find it in a recording)" },
                    { key: bridge.floorHotkey, what: "I'm changing floor here (on stairs or at a drop)" }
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
                        width: keys.width - 40 - 40 - 12
                        wrapMode: Text.WordWrap
                        maximumLineCount: 2
                        height: Math.max(24, Math.ceil(contentHeight))
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        text: modelData.what
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 13
                    }
                }
            }
            Text {
                width: parent.width
                wrapMode: Text.WordWrap
                text: "Generators and exit gates are logged by themselves when you work on them. Keys are only read while the game is the active window, and still reach the game."
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 11
                lineHeight: 1.2
            }
        }
    }
    }
}
