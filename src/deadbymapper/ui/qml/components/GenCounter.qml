import QtQuick
import QtQuick.Shapes

// The ONE number on the pane: generators remaining.
//   solid diamond  = the count was read from your HUD (confirmed)
//   hollow diamond = counted down from 5 by the trial's sounds, not yet confirmed by the HUD
//   gate glyph     = exit gates powered: the number gives way to the word GATES in `gate` blue
//                    (an unmistakable state change; "0" next to a bar read like "-0")
// When the count drops, the number pops once (240 ms) - the only motion, and only on change.
Row {
    id: counter
    property int count: -1
    property bool confirmed: true
    property bool gates: false
    property int _prev: -1
    property real k: 1  // window mode: the pane's chrome scale (quarter steps)
    spacing: Math.round(8 * k)
    height: Math.round(32 * k)

    onCountChanged: {
        if (_prev >= 0 && count >= 0 && count < _prev)
            pop.restart()
        _prev = count
    }

    Item {
        width: Math.round(16 * counter.k)
        height: Math.round(32 * counter.k)
        // glyphs are vector shapes: scaling them stays crisp (text is re-laid out, never scaled)
        Shape {
            visible: !counter.gates
            x: 2 * counter.k; y: 10 * counter.k
            scale: counter.k
            transformOrigin: Item.TopLeft
            width: 12; height: 12
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: counter.confirmed ? theme.onLight : theme.gen
                strokeWidth: counter.confirmed ? 1 : 1.5
                fillColor: counter.confirmed ? theme.gen : "transparent"
                joinStyle: ShapePath.MiterJoin
                startX: 6; startY: 0.75
                PathLine { x: 11.25; y: 6 }
                PathLine { x: 6; y: 11.25 }
                PathLine { x: 0.75; y: 6 }
                PathLine { x: 6; y: 0.75 }
            }
        }
        // gate glyph: two posts and the bar between them (vector, shape-coded like the map marker)
        Shape {
            visible: counter.gates
            x: 0; y: 9 * counter.k
            scale: counter.k
            transformOrigin: Item.TopLeft
            width: 16; height: 14
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: theme.onLight
                strokeWidth: 1
                fillColor: theme.gate
                joinStyle: ShapePath.MiterJoin
                startX: 0.5; startY: 0.5
                PathLine { x: 3.5; y: 0.5 }
                PathLine { x: 3.5; y: 4.5 }
                PathLine { x: 12.5; y: 4.5 }
                PathLine { x: 12.5; y: 0.5 }
                PathLine { x: 15.5; y: 0.5 }
                PathLine { x: 15.5; y: 13.5 }
                PathLine { x: 12.5; y: 13.5 }
                PathLine { x: 12.5; y: 8.5 }
                PathLine { x: 3.5; y: 8.5 }
                PathLine { x: 3.5; y: 13.5 }
                PathLine { x: 0.5; y: 13.5 }
                PathLine { x: 0.5; y: 0.5 }
            }
        }
    }
    Text {
        id: num
        height: Math.round(32 * counter.k)
        verticalAlignment: Text.AlignVCenter
        text: counter.gates ? "GATES" : counter.count >= 0 ? counter.count : "–"
        color: counter.gates || counter.count === 0 ? theme.gate : counter.confirmed ? theme.text : theme.textDim
        font.family: theme.fontDisplay
        font.pixelSize: Math.round((counter.gates ? 15 : 24) * counter.k)
        font.letterSpacing: counter.gates ? 1.2 * counter.k : 0
        font.weight: Font.DemiBold
        transformOrigin: Item.Center
        SequentialAnimation {
            id: pop
            NumberAnimation { target: num; property: "scale"; to: 1.22; duration: 90; easing.type: Easing.OutQuad }
            NumberAnimation { target: num; property: "scale"; to: 1.0; duration: 150; easing.type: Easing.InOutQuad }
        }
    }
}
