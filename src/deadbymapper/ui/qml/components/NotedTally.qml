import QtQuick

// What was found or marked this trial but is NOT on the map (no position earned yet): one glyph per find,
// in the pane's footer - "◆◆◆ ▬ ▭▭ noted". Counted by repetition, never a second number (one number per
// pane: gens left), and it never says where anything is. bridge.noted = {generator: n, exit_gate: m,
// pallet: p}. Generators and gates come first and keep their room; the pallets the player dropped follow,
// and only as many as fit in what is left of a small budget (the rest folds into the "+").
Row {
    id: nt
    property int gens: 0
    property int gates: 0
    property int pallets: 0
    property real k: 1
    property string word: "noted"  // "around you" with finds of earlier segments: "before the hook"
    readonly property int g: Math.round(9 * k)
    readonly property int maxEach: 7
    readonly property int maxPallets: 3
    readonly property int budget: 9      // glyphs in all before the pallets give way to "+"
    readonly property int shownGens: Math.min(gens, maxEach)
    readonly property int shownGates: Math.min(gates, maxEach)
    readonly property int shownPallets: Math.max(0, Math.min(pallets, maxPallets, budget - shownGens - shownGates))
    readonly property bool more: gens > shownGens || gates > shownGates || pallets > shownPallets
    spacing: Math.round(6 * k)
    height: Math.round(16 * k)

    Row {
        visible: nt.shownGens > 0
        spacing: Math.round(3 * nt.k)
        anchors.verticalCenter: parent.verticalCenter
        Repeater {
            model: nt.shownGens
            MarkGlyph { kind: "generator"; g: nt.g }
        }
    }
    Row {
        visible: nt.shownGates > 0
        spacing: Math.round(3 * nt.k)
        anchors.verticalCenter: parent.verticalCenter
        Repeater {
            model: nt.shownGates
            MarkGlyph { kind: "exit_gate"; g: Math.round(12 * nt.k) }
        }
    }
    Row {
        objectName: "notedPallets"
        visible: nt.shownPallets > 0
        spacing: Math.round(3 * nt.k)
        anchors.verticalCenter: parent.verticalCenter
        Repeater {
            model: nt.shownPallets
            PlaceGlyph { kind: "pallet"; g: 2 * Math.round(5 * nt.k) }
        }
    }
    Text {
        height: nt.height
        verticalAlignment: Text.AlignVCenter
        text: (nt.more ? "+ " : "") + nt.word
        color: theme.textDim
        font.family: theme.font
        font.pixelSize: Math.round(11 * nt.k)
    }
}
