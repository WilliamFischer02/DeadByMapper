import QtQuick

// "What is this?" (Routes page, learning/sights.py; docs/UI_DESIGN.md "Routes"): a few of the selected trial's KEPT
// pictures, one question each - Main building / Shack / Neither / Can't tell. Collapsed until the player opens it: it
// never opens by itself, never interrupts an edit and is not there during a trial (the page hides it). The picture is
// the kept picture as stored (the player's own trial picture, names blacked out when it was made), shown at most at
// its own pixel size. HOW a picture was chosen is never shown: "you were near the main building here" would sway the
// answer. Keys while it has focus (the dashboard's own key handling, nothing global): 1-4 answer, Left / Right page,
// Esc closes.
FocusScope {
    id: card
    objectName: "sightsCard"
    property var sv: ({})
    property bool open: false
    property bool enabledLook: true
    property int idx: 0
    signal toggled()
    signal answered(string picture, string what)
    signal tookBack(string picture)

    readonly property var items: sv.items || []
    readonly property int count: items.length
    readonly property int done: sv.answered || 0
    readonly property var cur: idx >= 0 && idx < count ? items[idx] : null
    readonly property real aspect: sv.aspect > 0 ? sv.aspect : 0.5625
    readonly property var whats: [
        { k: "main_building", w: "Main building" },
        { k: "shack", w: "Shack" },
        { k: "neither", w: "Neither" },
        { k: "unsure", w: "Can't tell" }
    ]

    // ---- sizes (whole pixels): collapsed = the header strip; open = the parent's height, or `naturalOpenH`
    readonly property int pad: 10
    readonly property int headH: 40
    readonly property int innerW: Math.max(0, width - 2 * pad)
    readonly property int qH: 32
    readonly property int naturalPicH: Math.round(Math.min(innerW, 640) * aspect)
    readonly property int chromeH: headH + copy.height + 6 + 8 + qH + 6 + answers.height
                                   + (detail.visible ? detail.height + 6 : 0) + pad
    readonly property int naturalOpenH: chromeH + naturalPicH
    readonly property int picH: Math.max(48, Math.min(naturalPicH, height - chromeH))

    function firstOpen() {
        for (var i = 0; i < count; ++i) if (items[i].what === "") return i
        return 0
    }
    onOpenChanged: if (open) { idx = firstOpen(); forceActiveFocus() }
    onCountChanged: if (idx >= count) idx = Math.max(0, count - 1)
    function go(d) { if (count) idx = (idx + d + count) % count }
    function pick(k) {
        if (!open || cur === null || !enabledLook) return
        var was = idx
        answered(cur.picture, k)  // the bridge shows the answer at once (items are updated before this returns)
        for (var i = 1; i <= count; ++i) {
            var j = (was + i) % count
            if (items[j].what === "") { idx = j; return }
        }
    }

    Keys.onPressed: (e) => {
        if (!open) return
        var n = e.key - Qt.Key_1
        if (n >= 0 && n < 4 && !(e.modifiers & (Qt.ControlModifier | Qt.AltModifier))) { pick(whats[n].k); e.accepted = true }
        else if (e.key === Qt.Key_Left) { go(-1); e.accepted = true }
        else if (e.key === Qt.Key_Right) { go(1); e.accepted = true }
        else if (e.key === Qt.Key_Escape) { toggled(); e.accepted = true }
    }

    Rectangle {
        anchors.fill: parent
        radius: theme.radiusSmall
        color: theme.surface2
        border.width: card.activeFocus && card.open ? 2 : 1
        border.color: card.activeFocus && card.open ? theme.focusRing : theme.hairlineStrong
    }

    // ---- header: what it is and how far, and the one way to open / close it
    Item {
        id: head
        width: parent.width
        height: card.headH
        Text {
            id: headTitle
            objectName: "sightsTitle"
            x: card.pad
            width: headBtn.x - x - 8
            height: parent.height
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: "Help it learn this map: " + (card.done === 0 ? card.count + (card.count === 1 ? " picture" : " pictures")
                  : card.done < card.count ? card.done + " of " + card.count + " answered"
                  : "all " + card.count + " answered")
            color: theme.text
            font.family: theme.font
            font.pixelSize: 13
            font.weight: Font.DemiBold
        }
        TapHandler { onTapped: card.toggled() }
        HoverHandler { cursorShape: Qt.PointingHandCursor }
        ActionButton {
            id: headBtn
            objectName: "sightsToggle"
            x: parent.width - width - 6
            y: Math.round((parent.height - height) / 2)
            height: 28
            pad: 14
            text: !card.open ? (card.done < card.count ? "Open" : "Change")
                : card.done < card.count ? "Skip the rest" : "Done"
            Accessible.name: !card.open ? "Open the pictures: say what a few pictures of this trial show"
                : "Close the pictures. Answers given so far are kept."
            onClicked: card.toggled()
        }
    }

    // ---- open: what it is for, the picture, the question
    Item {
        id: body
        visible: card.open
        y: card.headH
        width: parent.width
        height: parent.height - y

        Text {
            id: copy
            x: card.pad
            width: card.innerW
            wrapMode: Text.WordWrap
            text: "Tells DeadByMapper what this map's fixed buildings look like."
            color: theme.textDim
            font.family: theme.font
            font.pixelSize: 12
            lineHeight: 1.15
        }

        Item {
            id: picBox
            objectName: "sightsPicture"
            x: card.pad
            y: copy.height + 6
            width: card.innerW
            height: card.picH
            Rectangle { anchors.fill: parent; radius: theme.radiusTiny; color: theme.field }
            Image {
                id: pic
                objectName: "sightsImage"
                source: card.open && card.cur !== null && card.cur.url ? card.cur.url : ""
                // never larger than the picture itself in DEVICE pixels (a 640 px picture is 320 logical px at 200 %);
                // whole pixels, centred
                readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
                readonly property real k: implicitWidth > 0 && implicitHeight > 0
                    ? Math.min(1 / dpr, picBox.width / implicitWidth, picBox.height / implicitHeight) : 0
                width: Math.floor(implicitWidth * k)
                height: Math.floor(implicitHeight * k)
                x: Math.round((picBox.width - width) / 2)
                y: Math.round((picBox.height - height) / 2)
                smooth: true
                Accessible.role: Accessible.Graphic
                Accessible.name: "Picture " + (card.idx + 1) + " of " + card.count + " from this trial"
            }
            Text {
                visible: card.cur !== null && !card.cur.url
                anchors.centerIn: parent
                width: parent.width - 24
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: "This picture was deleted to save space. Your answer is kept."
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: 12
            }
        }

        // the question, and where in the list it is
        Item {
            id: qRow
            x: card.pad
            y: picBox.y + picBox.height + 8
            width: card.innerW
            height: card.qH
            Text {
                width: parent.width - pager.width - 8
                height: parent.height
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: card.cur !== null && card.cur.what !== "" ? "You said: " + card.cur.word + ". Change it?"
                    : card.done >= card.count && card.count > 0 ? "All answered. Thank you."
                    : "What does this picture show?"
                color: theme.text
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
            }
            Row {
                id: pager
                x: parent.width - width
                spacing: 4
                IconButton {
                    objectName: "sightsPrev"
                    glyph: "left"
                    label: "Previous picture (Left)"
                    enabledLook: card.count > 1
                    onClicked: card.go(-1)
                }
                Text {
                    objectName: "sightsCount"
                    width: 54
                    height: 32
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    text: (card.idx + 1) + " of " + card.count
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 12
                }
                IconButton {
                    objectName: "sightsNext"
                    glyph: "right"
                    label: "Next picture (Right)"
                    enabledLook: card.count > 1
                    onClicked: card.go(1)
                }
            }
        }

        // the four answers (1-4), the chosen one checked (an underline: a shape, not only a colour), and take back
        Flow {
            id: answers
            objectName: "sightsAnswers"
            x: card.pad
            y: qRow.y + qRow.height + 6
            width: card.innerW
            spacing: 6
            Repeater {
                model: card.whats
                ActionButton {
                    objectName: "sightsAnswer_" + modelData.k
                    height: 30
                    pad: 14
                    text: (index + 1) + "  " + modelData.w
                    checked: card.cur !== null && card.cur.what === modelData.k
                    enabledLook: card.enabledLook && card.cur !== null
                    Accessible.name: modelData.w + " (key " + (index + 1) + ")"
                    onClicked: card.pick(modelData.k)
                }
            }
            ActionButton {
                objectName: "sightsTakeBack"
                visible: card.cur !== null && card.cur.what !== ""
                height: 30
                pad: 14
                text: "Take back"
                enabledLook: card.enabledLook
                Accessible.name: "Take this answer back: the picture is asked again"
                onClicked: if (card.cur !== null) card.tookBack(card.cur.picture)
            }
        }

        Text {
            id: detail
            objectName: "sightsDetail"
            visible: (card.sv.detail || "") !== ""
            x: card.pad
            y: answers.y + answers.height + 6
            width: card.innerW
            wrapMode: Text.WordWrap
            text: card.sv.detail || ""
            color: theme.warn
            font.family: theme.font
            font.pixelSize: 12
        }
    }
}
