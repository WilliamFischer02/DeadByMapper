import QtQuick

// Learning page: the Learning card at full height (switch, recording, digest, every learned topic)
// and, beside it, what learn mode does and does not do - in the player's words.
Item {
    id: page
    readonly property var lv: bridge.learn || ({})
    readonly property int gap: 16

    LearnCard {
        id: card
        width: 2 * Math.floor((page.width - page.gap) * 0.28); height: page.height  // even: crisp at 150 %
    }

    Card {
        x: card.width + page.gap; width: 2 * Math.floor((page.width - x) / 2); height: page.height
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
                    accessibleName: "Footage kept on this PC"
                    current: parent.opts.indexOf(bridge.keepMediaGb)
                    onPicked: (i) => bridge.setKeepMediaGb(parent.opts[i])
                }
                Text {
                    width: parent.width
                    wrapMode: Text.WordWrap
                    text: "Above this, the oldest trials' video is deleted for good after your next trial"
                          + " — also of trials you have not watched or placed yet. What was learned from"
                          + " them stays. Using " + parent.gb(page.lv.mediaGb || 0) + " of "
                          + parent.gb(bridge.keepMediaGb) + " now."
                    color: theme.textDim
                    font.family: theme.font
                    font.pixelSize: 13
                    lineHeight: 1.2
                }
            }
        }
    }
}
