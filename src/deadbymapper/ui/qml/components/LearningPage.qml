import QtQuick

// Learning page: the Learning card at full height (switch, recording, digest, every learned topic)
// and, beside it, how well each played map is trained and what learn mode does and does not do.
// Small windows (docs/UI_DESIGN.md "Small windows"): side by side from bpTwoCol up, stacked below it;
// the page scrolls when the window is shorter than the cards need.
Item {
    id: page
    readonly property var lv: bridge.learn || ({})
    property int gap: theme.gap
    readonly property real boxW: ps.box.width
    readonly property bool two: boxW >= theme.bpTwoCol
    readonly property int learnMin: 420
    readonly property real rightNeed: fcast.naturalHeight + gap + how.naturalHeight + gap + training.naturalHeight
    signal openRoute(string key)  // the forecast's action: the dashboard opens Routes on that trial
    readonly property real sideH: Math.max(ps.height, rightNeed, learnMin)

    PageScroll {
        id: ps
        anchors.fill: parent
        contentMinHeight: page.two ? page.sideH : page.learnMin + page.gap + page.rightNeed

    LearnCard {
        id: card
        // even widths: crisp at 150 %
        width: page.two ? 2 * Math.floor((page.boxW - page.gap) * (page.boxW >= theme.bpThreeCol ? 0.28 : 0.42) / 2) : page.boxW
        height: page.two ? page.sideH : page.learnMin
    }

    Card {
        id: how
        x: page.two ? card.width + page.gap : 0
        y: training.y + training.height + page.gap
        width: page.two ? 2 * Math.floor((page.boxW - x) / 2) : page.boxW
        height: page.two ? Math.max(naturalHeight, page.sideH - y) : naturalHeight
        eyebrow: "How it learns"
        title: "Nothing to do in game"
        Column {
            width: parent.width
            spacing: 14
            Repeater {
                model: [
                    { k: "WHAT IT KEEPS", v: "In learn mode, the picture and the game's own sound of your trials, on this PC only. Other apps' sound and your typing elsewhere are never recorded." },
                    { k: "WHEN IT LEARNS", v: "Between trials, in the background. A trial in progress always comes first." },
                    { k: "WHAT GETS BETTER", v: "Generator and gate sounds, the heartbeat, your HUD, map names, your mouse turn rate and where generators are on each map." },
                    { k: "OPTIONAL", v: "Putting a route on its map (Routes) teaches generator spots faster. Once or twice per map is enough. You can watch a trial back there while its video is kept." }
                ]
                Column {
                    width: parent.width
                    spacing: 4
                    Text { height: 16; verticalAlignment: Text.AlignVCenter; text: modelData.k; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                    Text {
                        width: parent.width
                        wrapMode: Text.WordWrap
                        text: modelData.v
                        color: theme.textDim
                        font.family: theme.font
                        font.pixelSize: 13
                        lineHeight: 1.2
                    }
                }
            }

            // ---- what the player said kept pictures show (Routes, "Help it learn this map"; learning/sights.py):
            // a count, never a promise of what it will do
            Column {
                objectName: "sightsLearned"
                width: parent.width
                spacing: 4
                visible: (bridge.sightsLine || "") !== ""
                Text { height: 16; verticalAlignment: Text.AlignVCenter; text: "BUILDINGS YOU NAMED"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                Text {
                    objectName: "sightsLine"
                    width: parent.width
                    wrapMode: Text.WordWrap
                    text: bridge.sightsLine || ""
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                    lineHeight: 1.2
                }
            }

            // ---- footage budget: settings.learn.keep_media_gb, saved by the app
            Column {
                objectName: "footageBudget"
                width: parent.width
                spacing: 8
                readonly property var opts: bridge.footageOptions || [10, 20, 30, 50]
                function gb(v) { return (v >= 10 ? Math.round(v) : Math.round(v * 10) / 10) + " GB" }
                Text { height: 16; verticalAlignment: Text.AlignVCenter; text: "FOOTAGE KEPT"; color: theme.textMute; font.family: theme.font; font.pixelSize: 11; font.letterSpacing: 1.3; font.weight: Font.DemiBold }
                SegmentedSwitch {
                    objectName: "footageSwitch"
                    options: parent.opts.map(function (v) { return parent.gb(v) })
                    segW: 64
                    fit: parent.width
                    accessibleName: "Footage kept on this PC"
                    current: parent.opts.indexOf(bridge.keepMediaGb)
                    onPicked: (i) => bridge.setKeepMediaGb(parent.opts[i])
                }
                Text {
                    width: parent.width
                    wrapMode: Text.WordWrap
                    text: "Video only: " + parent.gb(page.lv.mediaGb || 0) + " of " + parent.gb(bridge.keepMediaGb)
                          + " used. Above this, video is deleted after your next trial: placed trials first,"
                          + " oldest first, then ones you have not placed. Routes, map data, motion and small"
                          + " pictures stay (" + parent.gb(page.lv.extractedGb || 0) + " so far)."
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                    lineHeight: 1.2
                }
            }
        }
    }

    // how well each played map is trained (learning/readiness.py), best first
    // how close the player is to a match on a map the app can follow (learning/forecast.py)
    ForecastCard {
        id: fcast
        objectName: "forecastCard"
        x: how.x
        y: page.two ? 0 : card.height + page.gap
        width: how.width
        height: naturalHeight
        onOpenRoute: (key) => page.openRoute(key)
    }

    MapTrainingCard {
        id: training
        x: how.x
        y: fcast.y + fcast.height + page.gap
        width: how.width
        height: naturalHeight
    }
    }
}
