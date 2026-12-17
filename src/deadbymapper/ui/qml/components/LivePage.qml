import QtQuick

// Live page: the game link (map picker, trial control, sensor chips) and, under it, Learning, the
// generator plan / last trial and the minimap's settings.
// Layout (docs/UI_DESIGN.md "Small windows"), from the page's own width:
//   >= bpThreeCol  hero over three cards side by side, filling the height
//   >= bpTwoCol    hero, then plan | pane, then the Learning card across
//   narrower       everything stacked at its natural height
// The page scrolls (PageScroll) when the window is shorter than what that needs.
Item {
    id: live
    property int gap: theme.gap
    readonly property real boxW: ps.box.width
    readonly property int cols: boxW >= theme.bpThreeCol ? 3 : boxW >= theme.bpTwoCol ? 2 : 1

    readonly property var link: bridge.link
    readonly property var hud: bridge.hud
    readonly property bool inTrial: bridge.mode === "match"
    readonly property bool loading: bridge.mode === "loading"
    readonly property string mapStatus: bridge.map.status || ""
    readonly property string outcome: hud.outcome || ""

    function clock(s) { return Math.floor((s || 0) / 60) + ":" + ("0" + ((s || 0) % 60)).slice(-2) }
    function heroTitle() {
        if (live.loading) return "Loading into a trial" + (bridge.map.name ? " · " + bridge.map.name : "")
        if (live.inTrial) return "In a trial · " + (bridge.map.name || "map not picked yet")
        if (bridge.mode === "review") return "Trial finished"
        if (!link.running) return "Waiting for Dead by Daylight"
        return ["Linked", link.platformLabel, link.resolution, link.displayLabel].filter(function (s) { return !!s }).join(" · ")
    }
    // ONE line: what the player should do next (it wraps to two on a narrow card, never more)
    function heroSub() {
        if (bridge.isDemo)
            return live.inTrial || live.loading ? "A simulated survivor is playing. Stop trial to see the idle dashboard."
                                                : "Demo paused. Start trial brings the pane back."
        if (live.loading) return "The pane is up and follows the trial as soon as it starts."
        if (bridge.mode === "review") return "Trial over: the pane shows your route. The next trial is picked up by itself."
        if (link.running && link.display === "fullscreen")
            return "Exclusive fullscreen hides overlays. Switch to Windowed Fullscreen."
        if (live.inTrial && !hud.trialManual) return "Trial detected and the pane is up. Stop trial if that is wrong."
        if (live.inTrial && !bridge.map.id) return "Reading the map name from the intro. Pick it by hand only if it stays unknown."
        if (live.inTrial && live.mapStatus === "stub") return "No layout for this map yet: the pane follows your breadcrumb trail."
        if (live.inTrial) return "The pane is up. Press Stop trial when you are back in the lobby."
        if (bridge.paneMode === "off") return "The minimap is switched off. The button at the bottom of the rail turns it back on" + (bridge.paneHotkey ? "; " + bridge.paneHotkey + " in the game shows it for one trial." : ".")
        if (!link.running) return "Start Dead by Daylight. The pane appears by itself when a trial loads."
        return "Ready. Trials, the map and your HUD are detected by themselves when a trial loads."
    }

    component Stat: Column {
        property string k
        property string v
        property color ink: theme.text
        spacing: 2
        Text { text: parent.k; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
        Text { text: parent.v; color: parent.ink; font.family: theme.font; font.pixelSize: 15; font.weight: Font.DemiBold }
    }
    component Para: Text {
        width: parent ? parent.width : 0
        wrapMode: Text.WordWrap
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: 13
        lineHeight: 1.2
    }

    // ---- where each card goes (pure numbers: the cards bind to these)
    // the live scan sits right under the hero (compact outside a trial); everything else moves down with it
    readonly property real rowY: scanCard.y + scanCard.height + gap
    // In a trial with the scan on, the scan IS the page: the game link shrinks to its title line (problem chips still
    // show) and the scan takes the rest of the visible height (docs/UI_DESIGN.md "Live scan").
    readonly property bool scanBig: bridge.scanSwitch === "on" && live.inTrial
    readonly property var problemChips: (bridge.chips || []).filter(function (c) { return c.status === "degraded" || c.status === "down" })
    readonly property real fill3: Math.max(ps.height - rowY, plan.naturalHeight, paneCard.minHeight, 300)
    readonly property real rowA: Math.max(plan.naturalHeight, paneCard.minHeight)
    readonly property real learnH2: Math.max(ps.height - (rowY + rowA + gap), 320)
    readonly property real need: cols === 3 ? rowY + fill3
                               : cols === 2 ? rowY + rowA + gap + learnH2
                               : rowY + plan.naturalHeight + gap + paneCard.naturalHeight + gap + 320

    PageScroll {
        id: ps
        anchors.fill: parent
        contentMinHeight: live.need

        // ---- hero: game link + sensors. The action area (map + trial) sits on the eyebrow line, or
        // under the title on a narrow card.
        Card {
            id: hero
            objectName: "heroCard"
            width: live.boxW
            height: naturalHeight
            eyebrow: "Game link"
            title: live.heroTitle()
            pipColor: live.link.running ? theme.ok : theme.warn
            pipPulse: !live.link.running
            minTitleW: 220
            actions: [
                MapPicker { fieldWidth: Math.max(150, Math.min(248, hero.width - 40 - 112 - 12)) },
                TrialControl {}
            ]

            Text {
                id: heroLine
                width: parent.width - (hero.actionsReach > 0 ? hero.actionsWidth : 0)
                visible: !live.scanBig
                height: live.scanBig ? 0 : Math.max(18, Math.min(36, contentHeight))
                verticalAlignment: Text.AlignVCenter
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                elide: Text.ElideRight
                text: live.heroSub()
                color: theme.textDim
                font.family: theme.font
                font.pixelSize: 13
            }
            // Sensors: dot + name + the reason, so a failure is readable without hovering.
            Grid {
                id: sensors
                y: live.scanBig ? Math.max(0, hero.actionsReach + (live.problemChips.length ? 12 : 0))
                                : Math.max(heroLine.height + 18, hero.actionsReach + 12)
                width: parent.width
                columns: width >= 760 ? 4 : width >= 520 ? 3 : width >= 300 ? 2 : 1
                rowSpacing: 8
                columnSpacing: 8
                readonly property int cellW: Math.floor((width - (columns - 1) * columnSpacing) / columns)
                Repeater {
                    model: live.scanBig ? live.problemChips : bridge.chips
                    StatusChip {
                        width: sensors.cellW
                        label: modelData.label
                        status: modelData.status
                        detail: modelData.detail
                    }
                }
            }
        }

        ScanCard {
            id: scanCard
            visible: !live.scanBig
            y: hero.height + live.gap
            width: live.boxW
            height: live.scanBig ? Math.max(200, ps.height - y) : naturalHeight
        }
        ScanView {
            visible: live.scanBig
            x: 0; y: scanCard.y
            width: live.boxW
            height: live.scanBig ? scanCard.height : 0
        }

        LearnCard {
            id: learnCard
            x: live.cols === 3 ? 0 : 0
            y: live.cols === 3 ? live.rowY
             : live.cols === 2 ? live.rowY + live.rowA + live.gap
             : paneCard.y + paneCard.height + live.gap
            width: live.cols === 3 ? Math.floor((live.boxW - 2 * live.gap) * 0.40) : live.boxW
            height: live.cols === 3 ? live.fill3 : live.cols === 2 ? live.learnH2 : 320
        }

        Card {
            id: plan
            objectName: "planCard"
            readonly property bool live_: live.inTrial
            readonly property bool hasLast: bridge.mode === "review" || live.outcome !== "" || (live.hud.elapsed || 0) > 0
            x: live.cols === 3 ? learnCard.width + live.gap : 0
            y: live.rowY
            width: live.cols === 3 ? Math.floor((live.boxW - 2 * live.gap - learnCard.width) / 2)
                 : live.cols === 2 ? Math.floor((live.boxW - live.gap) / 2) : live.boxW
            height: live.cols === 3 ? live.fill3 : live.cols === 2 ? live.rowA : naturalHeight
            eyebrow: live_ || live.loading ? "Generator plan" : "Last trial"
            title: live.loading ? "Loading into the trial"
                 : live_ ? (live.hud.gatesPowered ? "Exit gates powered"
                           : live.hud.gensRemaining >= 0 ? live.hud.gensRemaining + (live.hud.gensRemaining === 1 ? " generator to go" : " generators to go")
                           : "Reading the HUD…")
                 : live.outcome === "escaped" ? "You escaped"
                 : live.outcome === "dead" ? "You died"
                 : hasLast ? "Trial finished" : "No trials yet"
            pipColor: live_ && live.hud.gatesPowered ? theme.gate : "transparent"
            Column {
                width: parent.width
                spacing: 12
                Para {
                    text: live.loading ? "The plan appears once the map is identified and the pane knows where you are."
                        : plan.live_ ? (live.hud.gatesPowered ? "All generators are done. The gates are ringed on the pane: get to one."
                                       : live.hud.next ? "Ringed on the pane: the gen that " + live.hud.nextReason.replace(/3-gen/g, "3‑gen") + ". Clear the tight cluster early so the last gens are far apart."
                                       : "Waiting for a position lock to rank generators.")
                        : plan.hasLast ? ((bridge.learn.paused || "") !== "" && bridge.learn.enabled ? "The pane showed the route you took. Learn mode is paused (the drive is too full): this trial may not have been kept."
                                          : bridge.learn.enabled ? "The pane showed the route you took. Learn mode keeps this trial and learns from it in the background."
                                                               : "The pane showed the route you took. Switch to Learn mode to keep each trial and learn from it.")
                        : "After each trial you see your route, the generators you touched and where the heartbeat started."
                }
                // how good the position and its data are - always during a trial, not only when unsure
                Column {
                    id: qualityBlock
                    objectName: "liveQuality"
                    visible: plan.live_ || live.loading
                    width: parent.width
                    spacing: 4
                    readonly property var q: bridge.quality || ({})
                    Item {
                        width: parent.width
                        height: 18
                        Text {
                            id: posCap
                            height: 18
                            verticalAlignment: Text.AlignVCenter
                            text: "POSITION"
                            color: theme.textMute
                            font.family: theme.font
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            font.letterSpacing: 1.3
                        }
                        QualityMeter {
                            id: posMeter
                            x: posCap.implicitWidth + 10
                            y: 4
                            level: qualityBlock.q.level || 0
                        }
                        Text {
                            x: posMeter.x + posMeter.width + 8
                            width: parent.width - x
                            height: 18
                            verticalAlignment: Text.AlignVCenter
                            elide: Text.ElideRight
                            // status, then the confidence in one word ("estimate · low")
                            text: (qualityBlock.q.status || "no position") + " · " + (qualityBlock.q.word || "none") + " confidence"
                            color: theme.text
                            font.family: theme.font
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                    }
                    Para {
                        visible: text !== ""
                        text: (qualityBlock.q.basis || "") !== "" ? "Based on " + qualityBlock.q.basis + "." : ""
                        font.pixelSize: 12
                    }
                    Para {
                        visible: text !== ""
                        text: (qualityBlock.q.improve || "") !== "" ? "Helps now: " + qualityBlock.q.improve + "." : ""
                        color: theme.textMute
                        font.pixelSize: 12
                    }
                }
                Para {
                    visible: plan.live_ && live.hud.gensConfirmed === false && !live.hud.gatesPowered
                    text: "Counted from the trial's sounds; not yet read from your HUD."
                    color: theme.textMute
                    font.pixelSize: 11
                }
                Flow {
                    visible: plan.live_ || plan.hasLast
                    width: parent.width
                    spacing: 20
                    Stat {
                        visible: plan.live_
                        k: "HEARTBEAT"
                        v: !bridge.terror.active ? "silent"
                           : bridge.terror.chase ? "chase"
                           : bridge.terror.calibrated === false ? "near"
                           : Math.round(bridge.terror.inner) + "–" + Math.round(bridge.terror.outer) + " m"
                        ink: bridge.terror.active ? theme.danger : theme.text
                    }
                    Stat {
                        visible: !plan.live_
                        k: "GENS LEFT"
                        v: live.hud.gensRemaining >= 0 ? String(live.hud.gensRemaining) : "–"
                    }
                    Stat {
                        visible: !plan.live_ && (live.hud.survivorsLost || 0) > 0
                        k: "LOST"
                        v: String(live.hud.survivorsLost || 0)
                    }
                    Stat { k: "TRIAL"; v: live.clock(live.hud.elapsed) }
                }
            }
        }

        PaneCard {
            id: paneCard
            x: live.cols === 3 ? plan.x + plan.width + live.gap : live.cols === 2 ? plan.width + live.gap : 0
            y: live.cols === 1 ? plan.y + plan.height + live.gap : live.rowY
            width: live.cols === 1 ? live.boxW : live.boxW - x
            height: live.cols === 3 ? live.fill3 : live.cols === 2 ? live.rowA : naturalHeight
        }
    }
}
