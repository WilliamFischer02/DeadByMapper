import QtQuick
import QtQuick.Window
import "components"

// The in-trial pane. Glance budget: < 1 s to answer "where am I / where's the next gen / how close
// is the killer". One number (gens left), one line of guidance, zero dialogs. Never takes focus.
//
// Two forms (settings.ui.pane_window; flags + geometry live in ui/pane_window.py):
//   overlay - see-through "glass": the frame (header, footer, side rails) is `paneBase` at
//             bridge.paneOpacity, the map viewport lighter still (x paneViewportK), so the game picture
//             shows through. Markers and text are always fully opaque. Flat alpha: no blur, no acrylic.
//   window  - a normal, resizable window (another monitor): solid, square corners, and the chrome
//             scales by `k` (quarter steps, text re-laid out at the new size - never a bitmap zoom)
//             while the map fills the rest.
// Overlay size (settings.ui.pane_size, the dashboard's SIZE switch): the controller sets the window to
// one of five quarter steps (0.75x - 1.75x of 380 x 452) and `k` follows the window's own width, so
// everything scales through u(). Boxes off 1x land on EVEN logical px (whole device px at 150 / 200 %).
// Text never goes below 10 px; the smallest step (0.75x) drops what would not stay legible: the map's
// callout numbers / words and tile letters, and the footer's reference legend and "noted" tally.
Window {
    id: pane
    width: theme.paneW
    height: theme.paneH
    color: windowed ? theme.paneBase : "transparent"
    title: "DeadByMapper - Minimap"
    // Initial flags only (no bindings): ui/pane_window.py owns them from here on.
    flags: Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
           | Qt.WindowTransparentForInput

    // Closing the WINDOW hides it until the next trial (bridge.dismissPane), never quits the app.
    // EXCEPT while the app itself is quitting (dashboard closed, exit requested): Qt cancels an
    // application quit if any visible window refuses its close event - the app would live on unseen.
    onClosing: function (close) {
        if (bridge.quitting) {
            close.accepted = true
            return
        }
        close.accepted = false
        bridge.dismissPane()
    }

    readonly property bool windowed: bridge.paneWindow === "window"
    readonly property real k: windowed ? Math.max(1, Math.min(3, Math.floor(Math.min(width / theme.paneW, height / theme.paneH) * 4) / 4))
                                       : Math.max(0.75, Math.min(1.75, Math.round(width / theme.paneW * 4) / 4))
    function u(v) { return k === 1 ? v : 2 * Math.round(v * k / 2) }
    function tu(v) { return Math.max(u(v), 10) }  // text: never below 10 px
    readonly property bool small: k < 1

    readonly property var pl: bridge.player
    readonly property var hud: bridge.hud
    readonly property var terror: bridge.terror
    readonly property var quality: bridge.quality || ({})
    // (not in "around you": the bars rate the MAP position, which that view does not claim - the inset says it in words)
    readonly property bool qualityShown: !loading && !over && !idle && !aroundOn
    // the pane's short form of what the position rests on: "2 checkpoints · 1 min ago · map learning"
    function qualityLine() {
        var n = quality.checkpoints || 0
        var parts = [n > 0 ? n + (n === 1 ? " checkpoint" : " checkpoints") : "no checkpoint"]
        if ((quality.since || "") !== "") parts.push(quality.since)
        if ((quality.training || "") !== "" && !small) parts.push("map " + quality.training.toLowerCase())
        return parts.join(" · ")
    }
    readonly property string st: pl.status || "no_map"
    // What the localizer lets the pane draw ("" = not governed: the status decides, as before). "area"
    // and "none" never look or read like LOCKED, whatever the status says.
    readonly property string disp: pl.display || ""
    readonly property bool lockedShown: st === "locked" && (disp === "" || disp === "dot")
    readonly property bool loading: bridge.mode === "loading"
    readonly property bool review: bridge.mode === "review"
    readonly property bool idle: bridge.mode === "idle"
    readonly property string outcome: hud.outcome || ""
    readonly property bool over: review || outcome !== ""
    readonly property bool gates: hud.gatesPowered === true && !over
    readonly property bool busy: loading || (!over && !idle && (st === "no_fix" || st === "searching" || st === "converging" || st === "lost"
                                                               || disp === "area" || disp === "none"))
    // an exit gate the player saw or touched this trial, placed on what the pane draws
    readonly property bool rememberedGate: {
        var d = bridge.discovered
        if (!d || d.frame === "none") return false
        var items = d.items || []
        for (var i = 0; i < items.length; ++i)
            if (items[i].kind === "exit_gate") return true
        return false
    }

    // glass (window mode is solid: there is no game behind a window on another monitor)
    readonly property real glass: windowed ? 1.0 : bridge.paneOpacity
    readonly property color base: theme.paneBase
    readonly property color frameFill: Qt.rgba(base.r, base.g, base.b, glass)
    readonly property color viewFill: Qt.rgba(base.r, base.g, base.b, windowed ? 1.0 : glass * theme.paneViewportK)
    readonly property int corner: windowed ? 0 : theme.radius
    // viewport rectangle (4 px grid, so edges land on whole device pixels at 100-200 %)
    readonly property int vx: u(8)
    readonly property int vy: u(64)
    readonly property int vw: width - 2 * vx
    // the key strip (lowest row) takes its own height from the map, nothing else moves relative to the map
    readonly property int stripH: keyStrip.shown ? u(12) : 0
    readonly property int vh: height - u(36) - stripH - vy
    // "around you" (docs/UI_DESIGN.md): in a trial without a LOCKED dot the view centres on the player in the route
    // frame and the published map shrinks to an inset in the bottom-right corner (hysteresis in the bridge)
    readonly property bool aroundOn: bridge.aroundOn === true && !loading && !over && !idle
    // the trial is over and was not LOCKED: the whole trial's own route in the route frame (never on the map); the
    // map comes along as the inset only when it holds an area
    readonly property bool reviewRoute: over && !lockedShown && ((bridge.aroundReview || {}).segs || []).length > 0
    readonly property bool aroundShown: aroundOn || reviewRoute
    readonly property bool insetShown: aroundOn || (reviewRoute && disp === "area")
    // the inset is small while it has nothing to say but the outline ("no position yet": ~60 %), normal with an area
    readonly property string insetCaption: disp === "area" ? "rough area" : (disp === "dot" || disp === "") && st !== "no_fix" && st !== "no_map" ? "estimate" : "no position yet"
    readonly property real insetFrac: insetCaption === "no position yet" ? 0.13 : 0.21
    readonly property int insetW: 2 * Math.round(Math.max(insetFrac * Math.min(vw, vh * 1.15), (insetCapMetrics.width + u(14)) / 2))
    TextMetrics { id: insetCapMetrics; font.family: theme.font; font.pixelSize: pane.tu(10); text: pane.insetCaption }
    readonly property int insetMapH: 2 * Math.round(insetW * 0.4)
    readonly property int insetCapH: u(16)
    readonly property int insetM: u(6)
    readonly property int insetX: vx + vw - insetW - insetM
    readonly property int insetY: vy + vh - insetMapH - insetCapH - insetM

    function statusText() {
        if (loading) return "LOADING"
        if (outcome === "escaped") return "ESCAPED"
        if (outcome === "dead") return "DIED"
        if (review) return "TRIAL OVER"
        if (idle) return "NOT IN A TRIAL"
        if (aroundOn) return "AROUND YOU"
        if (disp === "none" && st !== "no_map") return "NO FIX YET"
        if (disp === "area") return "ESTIMATE"
        switch (st) {
        case "locked": return "LOCKED"
        case "converging": return "LOCATING"
        case "searching": return "ESTIMATE"
        case "no_fix": return "NO FIX YET"
        case "lost": return "RE-LOCATING"
        default: return "BREADCRUMB"
        }
    }
    function hint() {
        if (loading) return bridge.map.name ? "Loading into " + bridge.map.name + " — the pane is ready"
                                            : "Loading into a trial — the map appears once it is identified"
        // "this was your route" only where a route is drawn (the own route, or the map's under a lock)
        var route = reviewRoute || lockedShown
        if (outcome === "escaped") return route ? "You escaped — this was your route" : ""
        if (outcome === "dead") return route ? "You died — this was your route" : ""
        if (review) return route ? "Trial over — this was your route" : ""
        if (idle) return "Shown by hand — the trial appears here by itself"
        // A distance is only ever stated for a calibrated heartbeat model; otherwise "near" is the truth.
        var near = terror.calibrated === false ? "Heartbeat — the killer is near"
                                               : "Heartbeat — killer within " + Math.round(terror.outer) + " m"
        if (terror.active && terror.chase) return terror.calibrated === false ? "Chase" : "Chase — killer inside " + Math.round(terror.outer) + " m"
        if (gates) return rememberedGate ? "Exit gates powered — head to the gate you found"
                                         : "Exit gates powered — get to a gate"
        if (aroundOn && !(terror.active && (terror.tier >= 2 || terror.calibrated === false))) return aroundHint()
        if (!bridge.map.id) return terror.active ? near : "Reading the map name — it shows as the trial starts"
        if (bridge.map.status === "stub")
            return terror.active && terror.tier >= 2 ? near : "No layout data for this map yet — breadcrumb only"
        if (terror.active && (terror.tier >= 2 || terror.calibrated === false) && !lockedShown) return near
        // Little or nothing drawn: the localizer's own one-line reason ("waiting for a generator").
        if ((disp === "none" || disp === "area") && st !== "no_map") {
            var why = pl.reason || ""
            if (why !== "") return why.charAt(0).toUpperCase() + why.slice(1)
            if (disp === "area") return "Rough area — it narrows down as you play"
            if (disp === "none") return "No position yet — it appears once your route narrows it down"
        }
        // Locating never asks for anything in game: the route itself narrows it down.
        if (st === "no_fix") return "No position yet — an estimate appears at your first generator"
        if (st === "searching") return (quality.improve || "") !== "" ? "Rough estimate — helps: " + quality.improve
                                                                      : "Rough estimate — it corrects itself as you play"
        if (st === "converging") return (quality.improve || "") !== "" ? "Narrowing down — helps: " + quality.improve
                                                                       : "Narrowing down — every turn and generator helps"
        if (st === "lost") return "Uncertain again — re-locating from your route"
        if (hud.next) return "Next gen ringed — " + hud.nextReason
        return ""
    }

    // "around you": what it is, in a few words, and the nearest unfinished generator's rough distance (never on
    // the map, never finer than 5 m: ui/around.py)
    function aroundHint() {
        var at = bridge.aroundAt || ({})
        var arr = bridge.aroundArrows || []
        var first = arr.length > 0 && arr[0].first === true ? arr[0] : null
        var since = { carry: " since the carry", hook: " since the hook", unhook: " since the hook" }[(bridge.around || {}).cause || ""] || ""
        // the distance only while the find's own error is under half of it (ui/around.py arrows_view "sure")
        if (first && first.sure === true) return "Generator ~" + first.label + " — your own trail" + since
        // a map without a layout (status stub): there is no map inset, so the view would only show a trail on an empty
        // grid without saying why (three of the owner's six trials of 2026-12-18 were on such maps)
        if (bridge.map.id && bridge.map.status === "stub") return "No layout for this map yet — your own trail" + since
        // the turn rate is still a guess or wide: the trail's shape is rough - one quiet line (the urgent lines
        // come before this function is asked)
        var cal = bridge.calibration || ({})
        if (cal.rough === true)
            return (cal.source === "learned" ? "Turn rate still being learned" : "Turn rate not learned yet") + " — the trail's shape is rough"
        return since !== "" ? "Your own trail" + since : "Around you — your own trail"
    }

    Item {
        id: card
        anchors.fill: parent

        // ---- glass: frame at paneOpacity around a lighter viewport (abutting, never overlapping)
        Rectangle {
            x: 0; y: 0; width: pane.width; height: pane.vy
            topLeftRadius: pane.corner; topRightRadius: pane.corner
            color: pane.frameFill
        }
        Rectangle {
            x: 0; y: pane.vy + pane.vh; width: pane.width; height: pane.height - y
            bottomLeftRadius: pane.corner; bottomRightRadius: pane.corner
            color: pane.frameFill
        }
        Rectangle { x: 0; y: pane.vy; width: pane.vx; height: pane.vh; color: pane.frameFill }
        Rectangle { x: pane.vx + pane.vw; y: pane.vy; width: pane.width - x; height: pane.vh; color: pane.frameFill }
        Rectangle { x: pane.vx; y: pane.vy; width: pane.vw; height: pane.vh; color: pane.viewFill }
        // hairline border; turns gate blue once the exit gates are powered (a window has its own frame)
        Rectangle {
            visible: !pane.windowed || pane.gates
            anchors.fill: parent
            radius: pane.corner
            color: "transparent"
            border.color: pane.gates ? theme.gateEdge : theme.hairline
            border.width: pane.windowed ? 2 : 1
        }

        // Every box sits on the 4 px grid, so at 125/150/175 % edges still land on whole device pixels.
        Item {
            id: header
            anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: pane.u(16); rightMargin: pane.u(16); topMargin: pane.u(12) }
            height: pane.u(40)

            Text {
                id: mapName
                y: 0
                width: header.width - counter.width - pane.u(16)
                height: pane.u(18)
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: (bridge.map.name || (pane.loading ? "Loading into trial" : "Map unknown")).toUpperCase()
                color: theme.text
                font.family: theme.font
                font.pixelSize: pane.tu(12)
                font.weight: Font.DemiBold
                font.letterSpacing: 1.1 * pane.k
            }
            // learn mode: one tiny dot while picture + sound are being recorded
            Rectangle {
                visible: bridge.learn.recording === true
                x: Math.min(mapName.contentWidth, mapName.width) + pane.u(8)
                y: pane.u(6)
                width: pane.u(6); height: width; radius: width / 2
                color: theme.rec
            }
            Rectangle {
                id: pip
                x: 0; y: pane.u(26)
                width: pane.u(8); height: width; radius: width / 2
                color: (pane.lockedShown && !pane.loading) || pane.outcome === "escaped" ? theme.player : "transparent"
                border.color: (pane.lockedShown && !pane.loading) || pane.outcome === "escaped" ? theme.player : theme.textDim
                border.width: 1.5 * pane.k
                // busy (searching, narrowing down, loading ...): 3 pulses when the status word changes, then a still
                // hollow pip - nothing animates while nothing changes (a whole trial at 165 Hz before)
                readonly property string pulseKey: pane.busy ? statusWord.text : ""
                onPulseKeyChanged: pulseKey !== "" ? pipPulse.restart() : pipPulse.stop()
                Component.onCompleted: if (pulseKey !== "") pipPulse.restart()
                SequentialAnimation on opacity {
                    id: pipPulse
                    running: false
                    loops: 3
                    NumberAnimation { to: 0.25; duration: 700; easing.type: Easing.InOutSine }
                    NumberAnimation { to: 1.0; duration: 700; easing.type: Easing.InOutSine }
                    onStopped: pip.opacity = 1
                }
            }
            Text {
                id: statusWord
                objectName: "paneStatus"
                x: pane.u(16); y: pane.u(22)
                height: pane.u(16)
                verticalAlignment: Text.AlignVCenter
                text: pane.statusText()
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: pane.tu(11)
                font.letterSpacing: 0.8 * pane.k
            }
            // data quality, always in a trial (ui/quality.py): a 3-bar meter, then what it rests on
            // (checkpoints, the last one's age, the map's training) - elided first, the meter never
            QualityMeter {
                id: qMeter
                objectName: "paneQuality"
                visible: pane.qualityShown
                x: Math.ceil(statusWord.x + statusWord.contentWidth) + pane.u(8)
                y: pane.u(25)
                k: pane.k
                height: pane.u(10)
                level: pane.quality.level || 0
            }
            Text {
                id: qBasis
                objectName: "paneQualityBasis"
                visible: pane.qualityShown && width >= pane.u(40)
                x: qMeter.x + qMeter.width + pane.u(6)
                y: pane.u(22)
                width: (survivorRow.visible ? survivorRow.x - pane.u(8) : header.width - counter.width - pane.u(12)) - x
                height: pane.u(16)
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: pane.qualityLine()
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: pane.tu(10)
            }
            // "around you" on a map without a layout: no inset can say "no position yet", so the status row says why
            // there is no map - it stays when the hint line is taken by a generator's distance or the heartbeat
            Text {
                objectName: "paneNoLayout"
                visible: pane.aroundOn && !!bridge.map.id && bridge.map.status === "stub" && width >= pane.u(40)
                x: Math.ceil(statusWord.x + statusWord.contentWidth) + pane.u(8)
                y: pane.u(22)
                width: (survivorRow.visible ? survivorRow.x - pane.u(8) : header.width - counter.width - pane.u(12)) - x
                height: pane.u(16)
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: "· no map layout"
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: pane.tu(10)
            }
            // survivors: 4 pips, a hollow ring per survivor lost. Only once someone is lost (calm).
            Row {
                id: survivorRow
                visible: (pane.hud.survivorsLost || 0) > 0 && !pane.loading
                x: header.width - counter.width - pane.u(12) - width
                y: pane.u(27)
                spacing: pane.u(4)
                Repeater {
                    model: 4
                    Rectangle {
                        width: pane.u(6); height: width; radius: width / 2
                        readonly property bool lost: index >= 4 - (pane.hud.survivorsLost || 0)
                        color: lost ? "transparent" : theme.textDim
                        border.color: lost ? theme.textMute : theme.textDim
                        border.width: 1
                    }
                }
            }
            GenCounter {
                id: counter
                anchors.right: parent.right
                y: pane.u(4)
                k: pane.k
                visible: !pane.loading && !pane.idle
                count: pane.hud.gensRemaining === undefined ? -1 : pane.hud.gensRemaining
                confirmed: pane.hud.gensConfirmed !== false
                gates: pane.gates
            }
            DragHandler {
                target: null
                onActiveChanged: if (active) pane.startSystemMove()
            }
        }

        // heartbeat tier without a dot: 3 segments under the header (hidden while silent)
        TerrorMeter {
            x: pane.u(16); y: pane.u(56)
            width: pane.width - 2 * pane.u(16)
            height: pane.u(4)
            active: pane.terror.active === true && !pane.over && !pane.loading
            tier: pane.terror.tier || 0
            chase: pane.terror.chase === true
            bpm: pane.terror.bpm || 0
            calibrated: pane.terror.calibrated !== false
        }

        AroundView {
            id: aroundView
            objectName: "aroundView"
            x: pane.vx; y: pane.vy; width: pane.vw; height: pane.vh
            k: pane.k
            small: pane.small
            review: pane.reviewRoute
            opacity: pane.aroundShown ? 1 : 0
            visible: opacity > 0 && !qaHide
            Behavior on opacity { NumberAnimation { duration: 250; easing.type: Easing.InOutQuad } }
            keepOut: insetFrame.visible ? { x: insetFrame.x - pane.vx, y: insetFrame.y - pane.vy, w: insetFrame.width, h: insetFrame.height } : null
        }

        // the published map as a small inset while "around you" is shown: its frame and what it says in words
        Rectangle {
            id: insetFrame
            objectName: "paneInset"
            visible: pane.insetShown && canvas.hasMap
            x: pane.insetX; y: pane.insetY
            width: pane.insetW; height: pane.insetMapH + pane.insetCapH
            radius: 4
            color: Qt.rgba(pane.base.r, pane.base.g, pane.base.b, Math.max(0.8, pane.glass))
            border.width: 1
            border.color: theme.hairlineStrong
            Text {
                objectName: "paneInsetCaption"
                anchors { left: parent.left; right: parent.right; bottom: parent.bottom; leftMargin: pane.u(6); rightMargin: pane.u(4) }
                height: pane.insetCapH
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: pane.insetCaption
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: pane.tu(10)
            }
        }

        MapCanvas {
            id: canvas
            objectName: "mapCanvas"
            x: pane.insetShown ? pane.insetX + 1 : pane.vx
            y: pane.insetShown ? pane.insetY + 1 : pane.vy
            width: pane.insetShown ? pane.insetW - 2 : pane.vw
            height: pane.insetShown ? pane.insetMapH : pane.vh
            Behavior on x { NumberAnimation { duration: 250; easing.type: Easing.InOutQuad } }
            Behavior on y { NumberAnimation { duration: 250; easing.type: Easing.InOutQuad } }
            Behavior on width { NumberAnimation { duration: 250; easing.type: Easing.InOutQuad } }
            Behavior on height { NumberAnimation { duration: 250; easing.type: Easing.InOutQuad } }
            visible: pane.insetShown ? hasMap : !pane.aroundShown
            inset: pane.insetShown
            k: pane.insetShown ? 0.75 * pane.k : pane.k
            small: pane.small || pane.insetShown
            callouts: pane.small || pane.insetShown ? "off" : (bridge.mapCallouts || "clock")
            glass: pane.glass
            opacity: pane.loading ? 0.6 : 1.0
        }

        // F9 / F10 / F8 answered WHERE THE EYE IS: a pill over the bottom of the map (above the scale-bar
        // row) for bridge.markFlashMs - instant, fading out over the last 400 ms. Every press restarts it and
        // pops the glyph, so five presses read as "it heard me". It never covers the drawn player dot: with
        // the dot under it, it sits at the top of the map instead. It is not a place: centred on the view,
        // and the "where" clause stays in the footer line.
        Item {
            id: toast
            objectName: "paneToast"
            readonly property string flash: pane.hud.markFlash || ""
            readonly property int seq: pane.hud.markSeq || 0
            property string kind: ""
            property int starts: 0          // presses answered (tests: a second press restarts it)
            readonly property int pad: pane.u(12)
            readonly property real mapBottom: canvas.hasMap ? canvas.oy + canvas.mapH * canvas.s : canvas.height
            readonly property real lowY: Math.round(Math.min(mapBottom - pane.u(28), canvas.height - pane.u(8)) - height)
            readonly property real highY: Math.round(Math.max(canvas.oy, 0) + pane.u(12))
            // the drawn dot inside the low spot (with a margin): go to the top
            readonly property bool atTop: canvas.playerDrawn
                                          && canvas.ppx > x - canvas.x - pane.u(14) && canvas.ppx < x - canvas.x + width + pane.u(14)
                                          && canvas.ppy > lowY - pane.u(14) && canvas.ppy < lowY + height + pane.u(14)
            visible: kind !== "" && opacity > 0 && !pane.loading
            opacity: 0
            width: toastRow.width + 2 * pad
            height: pane.u(32)
            x: Math.round(pane.aroundOn ? pane.vx + (pane.vw - width) / 2 : canvas.x + (canvas.width - width) / 2)
            // around you: at the top of the view (the inset holds the bottom corner, the dot the middle)
            y: pane.aroundOn ? pane.vy + pane.u(12) : canvas.y + (atTop ? highY : lowY)

            function answer() {
                var f = pane.hud.markFlash || ""  // the hud itself: `flash` may not be re-evaluated yet
                if (f === "") return
                kind = f
                starts += 1
                toastLife.stop()
                opacity = 1
                toastLife.restart()
                toastPop.restart()
            }
            onSeqChanged: answer()
            // a trial that ends (or a cleared flash) takes the toast with it at once
            onFlashChanged: if (flash === "" && !toastLife.running) { opacity = 0; kind = "" }

            SequentialAnimation {
                id: toastLife
                PauseAnimation { duration: Math.max(0, bridge.markFlashMs - 400) }
                NumberAnimation { target: toast; property: "opacity"; to: 0; duration: 400; easing.type: Easing.InQuad }
                ScriptAction { script: toast.kind = "" }
            }

            Rectangle {
                anchors.fill: parent
                radius: height / 2
                color: theme.toastBack
                border.color: theme.hairlineStrong
                border.width: 1
            }
            Row {
                id: toastRow
                x: toast.pad
                anchors.verticalCenter: parent.verticalCenter
                spacing: pane.u(8)
                MarkGlyph {
                    id: toastGlyph
                    kind: toast.kind || "note"
                    g: pane.u(13)
                    anchors.verticalCenter: parent.verticalCenter
                    transformOrigin: Item.Center
                    SequentialAnimation {
                        id: toastPop
                        NumberAnimation { target: toastGlyph; property: "scale"; from: 1.0; to: 1.35; duration: 90; easing.type: Easing.OutQuad }
                        NumberAnimation { target: toastGlyph; property: "scale"; to: 1.0; duration: 150; easing.type: Easing.InOutQuad }
                    }
                }
                Text {
                    objectName: "paneToastText"
                    anchors.verticalCenter: parent.verticalCenter
                    text: toast.kind === "generator" ? "Generator noted"
                        : toast.kind === "exit_gate" ? "Exit gate noted"
                        : toast.kind === "note" ? "Moment noted"
                        : toast.kind === "floor_change" ? "Floor change noted" : ""
                    color: theme.text
                    font.family: theme.font
                    font.pixelSize: pane.u(15)
                    font.weight: Font.DemiBold
                }
            }
        }

        // the map shows reference material (tiles switch): its legend sits at the end of the hint line,
        // in the chrome - the 360 px map has no free corner for it
        RefLegend {
            id: legend
            objectName: "paneRefLegend"
            // (not under "around you": the reference is the inset's, and the line is the guidance's)
            visible: canvas.refShown && !pane.loading && !markChip.visible && !pane.small && !pane.aroundShown
            k: pane.k
            anchors { right: parent.right; rightMargin: pane.u(16); verticalCenter: footer.verticalCenter }
        }

        // finds of this trial that are not drawn (no position earned yet): one glyph each + "noted", at the
        // end of the hint line like the reference legend - never on the map, never a place
        NotedTally {
            id: tally
            objectName: "paneNoted"
            readonly property var n: bridge.noted || ({})
            gens: n.generator || 0
            gates: n.exit_gate || 0
            pallets: n.pallet || 0
            word: n.word || "noted"
            k: pane.k
            compact: pane.aroundShown  // "7 ◆ before the hook": a count per kind, short enough to share the line
            // one line, one message: the hint is the guidance; the tally joins it only when it fits beside it
            // whole, and never next to an urgent line (heartbeat, chase, gates)
            readonly property bool urgent: pane.terror.active === true || pane.gates
            readonly property bool fits: hintMetrics.width + width + pane.u(16) + pane.u(12) + pane.u(16) <= pane.width
            // (none under the review route: it draws every find of the trial)
            visible: gens + gates + pallets > 0 && !pane.loading && !pane.idle && !markChip.visible && !pane.small
                     && !pane.reviewRoute && (!pane.aroundShown || (fits && !urgent))
            anchors { right: legend.visible ? legend.left : parent.right; verticalCenter: footer.verticalCenter
                      rightMargin: legend.visible ? pane.u(12) : pane.u(16) }
        }

        // what the player did at places, while such a marker is DRAWN: its glyph + a word, right of the hint -
        // only when the hint keeps enough room (the guidance line wins; on a full footer this gives way first)
        PlaceLegend {
            id: placeLegend
            objectName: "panePlaceLegend"
            readonly property Item rightOf: tally.visible ? tally : legend.visible ? legend : null
            readonly property real room: (rightOf ? rightOf.x : pane.width - pane.u(16)) - pane.u(16) - pane.u(12)
            kinds: canvas.placesShown
            k: pane.k
            visible: kinds.length > 0 && !pane.loading && !pane.idle && !markChip.visible && !pane.small
                     && room - width - pane.u(12) >= pane.u(170)
            anchors { right: rightOf ? rightOf.left : parent.right; verticalCenter: footer.verticalCenter
                      rightMargin: rightOf ? pane.u(12) : pane.u(16) }
        }

        TextMetrics { id: hintMetrics; font: footer.font; text: footer.text }
        Text {
            id: footer
            objectName: "paneHint"
            anchors { left: parent.left
                      right: placeLegend.visible ? placeLegend.left : tally.visible ? tally.left : legend.visible ? legend.left : parent.right
                      bottom: parent.bottom; leftMargin: pane.u(16)
                      rightMargin: placeLegend.visible || tally.visible || legend.visible ? pane.u(12) : pane.u(16)
                      bottomMargin: pane.u(10) + pane.stripH }
            height: pane.u(16)
            visible: !markChip.visible  // one line: a key's confirmation takes it for a moment
            verticalAlignment: Text.AlignVCenter
            text: pane.hint()
            color: pane.gates ? theme.gate : theme.textDim
            font.family: theme.font
            font.pixelSize: pane.tu(11)
            font.weight: pane.gates ? Font.DemiBold : Font.Normal
            elide: Text.ElideRight
        }

        // F9 / F10 / F8 answered at once, for ~2 s (bridge.hud.markFlash): which key it was, in the marker's
        // shape, and where the find is shown - "on the map", or "shown once you're located" while the pane
        // shows no dot. It replaces the hint line for that moment; the glyph pops once per press.
        Item {
            id: markChip
            objectName: "paneMark"
            readonly property string kind: pane.hud.markFlash || ""
            readonly property string where: pane.hud.markWhere || ""
            readonly property int seq: pane.hud.markSeq || 0
            visible: kind !== "" && !pane.loading
            anchors { left: footer.left; right: footer.right; verticalCenter: footer.verticalCenter }
            height: footer.height
            onSeqChanged: if (visible) markPop.restart()
            onVisibleChanged: if (visible) markPop.restart()

            MarkGlyph {
                id: markGlyph
                kind: markChip.kind || "note"
                g: pane.u(10)
                anchors.verticalCenter: parent.verticalCenter
                transformOrigin: Item.Center
                SequentialAnimation {
                    id: markPop
                    NumberAnimation { target: markGlyph; property: "scale"; from: 1.0; to: 1.35; duration: 90; easing.type: Easing.OutQuad }
                    NumberAnimation { target: markGlyph; property: "scale"; to: 1.0; duration: 150; easing.type: Easing.InOutQuad }
                }
            }
            Text {
                id: markText
                objectName: "paneMarkText"
                x: markGlyph.width + pane.u(8)
                height: parent.height
                verticalAlignment: Text.AlignVCenter
                text: markChip.kind === "generator" ? "Generator noted"
                    : markChip.kind === "exit_gate" ? "Exit gate noted"
                    : markChip.kind === "note" ? "Moment noted"
                        : markChip.kind === "floor_change" ? "Floor change noted" : ""
                color: theme.text
                font.family: theme.font
                font.pixelSize: pane.tu(11)
                font.weight: Font.DemiBold
            }
            Text {
                objectName: "paneMarkDetail"
                x: Math.ceil(markText.x + markText.contentWidth)
                width: Math.max(0, markChip.width - x)
                height: parent.height
                verticalAlignment: Text.AlignVCenter
                text: markChip.where === "map" ? " — on the map"
                    : markChip.where === "route" ? " — on your route"
                    : markChip.where === "later" ? " — shown once you're located"
                    : markChip.where === "unknown" ? " — counted, no position for it" : ""
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: pane.tu(11)
                elide: Text.ElideRight
            }
        }

        // The app's own keys, the lowest row: |glyph F6|glyph F7|... - the glyph is the one on the map and in the
        // pill. Keys from the live keymap (bridge.paneKeys), in key order. Quiet: no fill, `textMute`, smaller than
        // the hint; a pressed key's cell lights (to the hint's ink, never brighter) for the pill's 2 s. Too narrow:
        // the spacing goes first, then the strip.
        Item {
            id: keyStrip
            objectName: "paneKeyStrip"
            readonly property var keys: bridge.paneKeys || []
            readonly property int textPx: Math.max(10, Math.round(pane.tu(11) * 0.85))
            readonly property int g: pane.u(8)
            readonly property real avail: pane.width - 2 * pane.u(16)
            function widthAt(pad, gap) {
                // keyFm.height is read so that a new text size (the SIZE switch) re-measures: advanceWidth() alone is a
                // call, not a property, and left the cells measured at the old size (text wider than its cell from L up)
                var w = keys.length + 1 + 0 * keyFm.height  // 1 px separators, one before each cell and one at the end
                for (var i = 0; i < keys.length; ++i)
                    w += 2 * pad + g + gap + Math.ceil(keyFm.advanceWidth(keys[i].key))
                return w
            }
            readonly property bool roomy: widthAt(pane.u(8), pane.u(4)) <= avail
            readonly property int pad: roomy ? pane.u(8) : pane.u(4)
            readonly property int gap: roomy ? pane.u(4) : pane.u(2)
            readonly property bool shown: keys.length > 0 && widthAt(pad, gap) <= avail
            visible: shown
            x: pane.u(16)
            y: pane.height - pane.u(4) - height
            width: keyRow.width
            height: pane.u(12)

            FontMetrics {
                id: keyFm
                font.family: theme.font
                font.pixelSize: keyStrip.textPx
            }
            Row {
                id: keyRow
                height: parent.height
                Repeater {
                    model: keyStrip.keys
                    Item {
                        id: cell
                        objectName: "keyCell"
                        readonly property string key: modelData.key
                        readonly property bool lit: modelData.kind === (pane.hud.markFlash || "")
                        width: 1 + 2 * keyStrip.pad + keyStrip.g + keyStrip.gap + keyText.width
                        height: keyRow.height
                        Rectangle { x: 0; y: Math.round((parent.height - height) / 2); width: 1; height: pane.u(10); color: theme.hairline }
                        MarkGlyph {
                            x: 1 + keyStrip.pad
                            anchors.verticalCenter: parent.verticalCenter
                            kind: modelData.kind
                            g: keyStrip.g
                            opacity: cell.lit ? 1.0 : 0.55
                        }
                        Text {
                            id: keyText
                            x: 1 + keyStrip.pad + keyStrip.g + keyStrip.gap
                            width: Math.ceil(implicitWidth)
                            height: parent.height
                            verticalAlignment: Text.AlignVCenter
                            text: modelData.key
                            color: cell.lit ? theme.textDim : theme.textMute
                            font.family: theme.font
                            font.pixelSize: keyStrip.textPx
                        }
                    }
                }
                Rectangle { y: Math.round((parent.height - height) / 2); width: 1; height: pane.u(10); color: theme.hairline }
            }
        }
    }
}
