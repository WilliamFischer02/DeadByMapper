import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Window

// Watch a trial back (Routes page): the stored learn video of the TRIAL SPAN only (the bridge never
// decodes a lobby or scoreboard frame), the trial time, play / pause, 1x 2x 4x 8x, previous / next
// event, the timeline, and the list of moments. The map beside it moves its "you" marker with the
// same clock (bridge.playCursor). Frames come from `image://routeframe/<n>` (ui/playback.py); a
// frame is shown at most at its own pixel size - never upscaled.
// A trial whose video was deleted (footage budget) still opens: the box says so, and scrubbing moves
// the marker along the route from the stored events alone.
// The editor (M16): "I was here" (K) adds a keyframe at the playhead; the list has a Keyframes tab (jump, miss, lock)
// and the timeline a keyframe lane. During a question ("Help me place it") only its few seconds can be scrubbed.
Item {
    id: tp
    property var pb: ({})
    property bool showList: true
    property var keys: []            // the editor's keyframes (ev.anchors without generators / gates)
    property bool canKey: false      // "I was here" can add one now
    property real winFrom: -1        // a question's window (-1: the whole trial)
    property real winTo: -1
    property real pickedKey: -1
    readonly property bool windowed: winFrom >= 0 && winTo > winFrom
    property int tab: 0              // 0 moments, 1 keyframes
    property int minVideo: 100       // the list of moments shows only while the picture keeps at least this height
    signal keyframeRequested()
    signal pictureTapped()           // a click on the picture (the Routes page swaps picture and map)
    signal keyPicked(real t)
    readonly property bool ready: pb.state === "ready"
    readonly property real duration: ready ? Number(pb.duration || 0) : 0
    readonly property real pos: bridge.playPos
    readonly property bool canPlay: ready && bridge.playAllowed && duration > 0
    readonly property real aspect: ready && pb.aspect > 0 ? pb.aspect : 0.625
    // no picture at this moment (pb.hidden): said in words - the last frame left standing looks like a frozen recording
    readonly property var gap: {
        var h = ready ? (pb.hidden || []) : []
        for (var i = 0; i < h.length; ++i) if (pos >= h[i].t0 && pos < h[i].t1) return h[i]
        return null
    }
    readonly property var ticks: ready ? (pb.ticks || []) : []
    readonly property bool listOn: showList && !windowed && height - 32 - 8 - 44 - 10 - 102 >= minVideo
    readonly property int videoH: Math.max(90, Math.min(Math.round(width * aspect), height - 32 - 8 - 44 - 10 - (listOn ? 102 : 0)))
    function fmt(t) { var s = Math.max(0, Math.floor(t)); return Math.floor(s / 60) + ":" + (s % 60 < 10 ? "0" : "") + (s % 60) }
    // the last moment at or before the playhead (highlighted in the list)
    readonly property int currentTick: {
        var c = -1
        for (var i = 0; i < ticks.length; ++i) {
            if (ticks[i].t <= pos + 0.05) c = i
            else break
        }
        return c
    }

    // ------------------------------------------------------------------ the video
    Rectangle {
        id: box
        objectName: "playbackVideo"
        width: tp.width
        height: tp.videoH
        radius: theme.radiusSmall
        color: theme.bg
        border.color: theme.hairline
        border.width: 1
        clip: true
        TapHandler { onTapped: tp.pictureTapped() }

        Image {
            id: frame
            objectName: "playbackFrame"
            readonly property real dpr: Screen.devicePixelRatio > 0 ? Screen.devicePixelRatio : 1
            // never larger than the frame's own pixels: a stored 1280 px frame is not blown up
            // the frame's own width comes from the playback data, never from the Image's implicit size: with
            // PreserveAspectFit that follows the item's own width (the "fitW" binding loop of the installed build)
            readonly property real natW: tp.pb.frameW > 0 ? tp.pb.frameW / dpr : box.width
            readonly property real fitW: Math.min(box.width - 2, (box.height - 2) / tp.aspect, natW)
            width: Math.floor(fitW)
            height: Math.floor(fitW * tp.aspect)
            x: Math.round((box.width - width) / 2)
            y: Math.round((box.height - height) / 2)
            visible: source !== "" && tp.ready && tp.pb.hasVideo === true && tp.gap === null
            source: bridge.frameProvider && bridge.playFrame > 0 ? "image://routeframe/" + bridge.playFrame : ""
            cache: false
            asynchronous: false
            smooth: true
            fillMode: Image.PreserveAspectFit
        }

        // no video (yet): honest words, and what still works
        Column {
            visible: !frame.visible
            anchors.centerIn: parent
            width: parent.width - 32
            spacing: 6
            Text {
                objectName: "playbackNoPicture"
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: !bridge.playAllowed ? "Watching back waits until the trial is over"
                    : tp.pb.state === "loading" ? "Opening the trial…"
                    : tp.pb.state === "unavailable" ? (tp.pb.detail || "This trial cannot be watched back")
                    : !tp.ready ? "Pick a trial to watch it back"
                    : tp.pb.hasVideo !== true ? (tp.pb.videoNote || "No video was kept for this trial")
                    : tp.gap !== null ? (tp.gap.why === "private"
                        ? "Picture hidden until " + tp.fmt(tp.gap.t1) + ": a menu was on screen, and other players' names could be too"
                        : "No picture was recorded until " + tp.fmt(tp.gap.t1))
                    : "Opening the recording…"
                color: theme.text
                font.family: theme.font
                font.pixelSize: 13
                font.weight: Font.DemiBold
            }
            Text {
                visible: tp.ready && (tp.pb.hasVideo !== true || tp.gap !== null)
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: tp.gap !== null ? "The recording goes on: the marker keeps moving on the map."
                    : "The timeline still moves the marker along the route, so you can place it from its events."
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 12
                lineHeight: 1.2
            }
        }

        // trial time, on a dark backing (reads over any frame)
        Rectangle {
            visible: tp.ready
            x: 8; y: box.height - height - 8
            height: 22
            width: timeTxt.implicitWidth + 16
            radius: theme.radiusTiny
            color: theme.mapLabelBack
            Text {
                id: timeTxt
                objectName: "playbackTime"
                anchors.centerIn: parent
                text: tp.fmt(tp.pos) + " / " + tp.fmt(tp.duration)
                color: theme.text
                font.family: theme.font
                font.pixelSize: 12
                font.weight: Font.DemiBold
                font.features: { "tnum": 1 }
            }
        }
        // a part of the trial that is still in the video file but could not be read (rare)
        Rectangle {
            visible: tp.ready && tp.pb.hasVideo === true && (tp.pb.videoNote || "") !== ""
            anchors.right: parent.right; anchors.rightMargin: 8
            y: 8
            height: 22
            width: noteTxt.implicitWidth + 16
            radius: theme.radiusTiny
            color: theme.mapLabelBack
            Text {
                id: noteTxt
                anchors.centerIn: parent
                text: tp.pb.videoNote || ""
                color: theme.warn
                font.family: theme.font
                font.pixelSize: 11
            }
        }
    }

    // ------------------------------------------------------------------ transport
    Item {
        id: transport
        y: box.height + 8
        width: tp.width
        height: 32
        Row {
            spacing: 6
            IconButton {
                objectName: "playButton"
                glyph: bridge.playing ? "pause" : "play"
                label: bridge.playing ? "Pause" : "Play"
                primary: true
                enabledLook: tp.canPlay
                onClicked: bridge.togglePlaying()
            }
            IconButton {
                glyph: "prev"; label: "To the previous event"
                enabledLook: tp.canPlay
                onClicked: bridge.stepPlayback(-1)
            }
            IconButton {
                glyph: "next"; label: "To the next event"
                visible: !tp.windowed
                enabledLook: tp.canPlay
                onClicked: bridge.stepPlayback(1)
            }
            ActionButton {
                id: hereBtn
                objectName: "iWasHere"
                visible: !tp.windowed
                text: tp.width >= 380 ? "I was here (K)" : "I was here"
                pad: 14
                enabledLook: tp.canPlay && tp.canKey
                Accessible.name: "I was here: add a keyframe at this moment, then drag it on the map to where you really were"
                onClicked: tp.keyframeRequested()
            }
        }
        SegmentedSwitch {
            objectName: "speedSwitch"
            visible: tp.width >= 300 + (hereBtn.visible ? hereBtn.width : 0)
            anchors.right: parent.right
            options: ["1x", "2x", "4x", "8x"]
            segW: 34
            accessibleName: "Playback speed"
            current: Math.max(0, [1, 2, 4, 8].indexOf(bridge.playSpeed))
            onPicked: (i) => bridge.setPlaySpeed([1, 2, 4, 8][i])
        }
    }

    // ------------------------------------------------------------------ timeline
    PlayScrubber {
        id: scrub
        objectName: "playScrubber"
        y: transport.y + transport.height + 10
        width: tp.width
        from: tp.windowed ? tp.winFrom : 0
        duration: tp.windowed ? tp.winTo - tp.winFrom : tp.duration
        pos: tp.pos
        ticks: tp.ticks
        keys: tp.windowed ? [] : tp.keys
        onKeyPicked: (t) => tp.keyPicked(t)
        spans: tp.ready ? (tp.pb.spans || []) : []
        enabledLook: tp.canPlay
        onSeek: (t) => bridge.seekPlayback(t)
        onToggle: bridge.togglePlaying()
    }

    // ------------------------------------------------------------------ the moments, in order
    SegmentedSwitch {
        id: tabs
        objectName: "playbackTabs"
        visible: listBox.visible
        y: scrub.y + scrub.height + 8
        options: ["Moments", "Keyframes" + (tp.keys.length ? " (" + tp.keys.length + ")" : "")]
        segW: 96
        accessibleName: "Show the trial's moments or your keyframes"
        current: tp.tab
        onPicked: (i) => tp.tab = i
    }
    Item {
        id: listBox
        visible: tp.listOn && height >= 48
        y: scrub.y + scrub.height + 8 + 32 + 6
        width: tp.width
        height: tp.height - y
        // your keyframes, in time order: click = watch from there and select it on the map
        ListView {
            id: keyList
            objectName: "keyframeList"
            visible: tp.tab === 1
            width: parent.width - theme.scrollBar - 8
            height: parent.height
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            model: tp.keys
            ScrollBar.vertical: keyBar
            delegate: Item {
                id: kr
                width: ListView.view.width
                height: 24
                readonly property bool current: Math.abs(modelData.t - tp.pickedKey) < 0.005
                Accessible.role: Accessible.ListItem
                Accessible.name: modelData.label + (modelData.miss >= 1 ? ", " + modelData.missWord : "") + (modelData.locked ? ", locked" : "")
                Rectangle {
                    anchors.fill: parent
                    radius: theme.radiusTiny
                    color: kr.current ? theme.surface2 : krHover.hovered ? theme.surfaceHover : "transparent"
                }
                Rectangle {
                    x: 9; y: 7; width: 10; height: 10; radius: modelData.kind === "corner" ? 1 : 5
                    color: "transparent"
                    border.color: modelData.source === "auto" ? theme.textDim : theme.player
                    border.width: 1.5
                }
                Rectangle { visible: modelData.locked; x: 9; y: 19; width: 10; height: 2; color: theme.text }
                Text {
                    x: 26; width: 40; height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    text: tp.fmt(modelData.t)
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 12
                    font.features: { "tnum": 1 }
                }
                Text {
                    x: 68; width: parent.width - 76; height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    text: modelData.label.split(" · ")[0] + (modelData.exact ? "" : ", about here")
                          + (modelData.blind ? ", answered" : "") + (modelData.miss >= 1 ? " · " + modelData.missWord : "")
                    color: modelData.miss >= 3 ? theme.warn : kr.current ? theme.text : theme.textDim
                    font.family: theme.font
                    font.pixelSize: 12
                }
                HoverHandler { id: krHover; cursorShape: Qt.PointingHandCursor }
                TapHandler { onTapped: tp.keyPicked(modelData.t) }
            }
        }
        SlimScrollBar { id: keyBar; visible: keyList.visible; x: parent.width - width; height: parent.height }
        Text {
            visible: tp.tab === 1 && tp.keys.length === 0
            anchors.centerIn: parent
            width: parent.width - 16
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            text: "No keyframes yet. Pause where you know where you were, press “I was here”, and drag the point on the map."
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 12
        }
        ListView {
            id: events
            visible: tp.tab === 0
            objectName: "playbackEvents"
            width: parent.width - theme.scrollBar - 8
            height: parent.height
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            model: tp.ticks
            ScrollBar.vertical: evBar
            readonly property int cur: tp.currentTick
            onCurChanged: if (cur >= 0 && !moving) positionViewAtIndex(cur, ListView.Contain)
            delegate: Item {
                id: ev
                width: ListView.view.width
                height: 24
                readonly property bool current: index === tp.currentTick
                Accessible.role: Accessible.ListItem
                Accessible.name: tp.fmt(modelData.t) + ", " + modelData.label
                Rectangle {
                    anchors.fill: parent
                    radius: theme.radiusTiny
                    color: ev.current ? theme.surface2 : evHover.hovered ? theme.surfaceHover : "transparent"
                    Behavior on color { ColorAnimation { duration: 150 } }
                }
                // vector glyphs only on rows inside the list (a Shape is not clipped by every backend)
                TickGlyph {
                    x: 8; y: 7; g: 10; kind: modelData.kind
                    visible: ev.y + y >= events.contentY && ev.y + y + g <= events.contentY + events.height
                }
                Text {
                    x: 26; width: 40; height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    text: tp.fmt(modelData.t)
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 12
                    font.features: { "tnum": 1 }
                }
                Text {
                    x: 68; width: parent.width - 76; height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    text: modelData.label + (modelData.n > 0 ? "  (" + modelData.n + ")" : "")
                    color: ev.current ? theme.text : theme.textDim
                    font.family: theme.font
                    font.pixelSize: 12
                }
                HoverHandler { id: evHover; cursorShape: Qt.PointingHandCursor; enabled: tp.canPlay }
                TapHandler { enabled: tp.canPlay; onTapped: bridge.seekPlayback(modelData.t) }
            }
        }
        SlimScrollBar { id: evBar; visible: events.visible; x: parent.width - width; height: parent.height }
        Text {
            visible: tp.tab === 0 && tp.ready && tp.ticks.length === 0
            anchors.centerIn: parent
            text: "Nothing marked in this trial"
            color: theme.textMute
            font.family: theme.font
            font.pixelSize: 12
        }
    }
}
