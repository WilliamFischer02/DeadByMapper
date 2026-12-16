import QtQuick
import QtQuick.Window
import QtQuick.Controls.Basic

// A dashboard page's body (docs/UI_DESIGN.md "Small windows"): the page lays its cards out in a box of
// `contentMinHeight` or the visible height, whichever is larger. When the window is shorter than what the
// page needs, the box scrolls vertically (wheel, drag, the slim bar on the right) - never a horizontal
// scroll, never a card cut off. A constant gutter on the right keeps the bar beside the cards, not on them
// (constant: a gutter that came and went with scrolling would change the width the cards lay out in, and
// with it their height and whether the page scrolls - a binding loop).
Flickable {
    id: ps
    objectName: "pageScroll"
    default property alias content: box.data
    property real contentMinHeight: 0
    readonly property bool scrolls: contentMinHeight > height + 0.5
    readonly property int gutter: theme.scrollBar + 8
    readonly property alias box: box

    clip: true
    contentWidth: width
    contentHeight: Math.max(height, Math.ceil(contentMinHeight))
    boundsBehavior: Flickable.StopAtBounds
    flickableDirection: Flickable.VerticalFlick
    interactive: scrolls
    ScrollBar.vertical: SlimScrollBar {}

    Item {
        id: box
        width: ps.width - ps.gutter
        height: ps.contentHeight
        // The software scene graph (offscreen QA, tests, a PC without a GPU) does not clip a Shape to the
        // Flickable: map glyphs of a scrolled page were drawn over the page title. There - and only while
        // the page scrolls - the page is drawn through one layer at 1:1, which is clipped. The GPU backend
        // clips every node itself and never pays for the layer. Not above 100 %: a software layer at a
        // device pixel ratio above 1 comes out empty (Qt 6, measured 150 % / 200 %), so software renders
        // at those scales still show stray glyphs of a scrolled page - a QA artefact, not the app's look.
        layer.enabled: ps.scrolls && GraphicsInfo.api === GraphicsInfo.Software && Screen.devicePixelRatio === 1
    }
}
