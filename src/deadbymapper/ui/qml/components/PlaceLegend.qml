import QtQuick

// The legend for what the player did at places, one entry per kind DRAWN right now: the marker's own glyph
// (PlaceGlyph, exactly as on the map) + a word. A vault is "vault" - a window or a fallen pallet, never
// called a pallet. Used in the pane's footer (when it fits beside the hint) and inside the dashboard maps.
Row {
    id: pl
    property var kinds: []        // subset of ["pallet", "vault", "basement"], in that order
    property real k: 1
    property int px: Math.round(10 * k)
    readonly property var words: ({ pallet: "pallet down", vault: "vault", basement: "basement" })
    spacing: Math.round(8 * k)
    height: Math.round(16 * k)

    Repeater {
        model: ["pallet", "vault", "basement"].filter(function (kd) { return pl.kinds.indexOf(kd) >= 0 })
        Row {
            spacing: Math.round(4 * pl.k)
            height: pl.height
            PlaceGlyph {
                anchors.verticalCenter: parent.verticalCenter
                kind: modelData
                g: modelData === "vault" ? 2 * Math.round(4 * pl.k) : 2 * Math.round(5 * pl.k)
            }
            Text {
                height: pl.height
                verticalAlignment: Text.AlignVCenter
                text: pl.words[modelData] || modelData
                color: theme.textMute
                font.family: theme.font
                font.pixelSize: pl.px
            }
        }
    }
}
