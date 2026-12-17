import QtQuick

// Where a route stands, in words + a shape (never colour alone):
//   placed   filled round dot   "Yours" / "Placed by you"
//   auto     ring               "Auto" / "Placed automatically"
//   waiting  hollow dim ring    "Waiting" / "Not placed yet"
//   changed  filled square      "Not saved" / "Changed — not saved"
//   rejected a short bar        "Rejected" / "Rejected"
// `long`: the card-header wording; short: the list's.
Rectangle {
    id: tag
    property string tagState: "waiting"
    property bool long: false
    readonly property string word: long
        ? ({ placed: "Placed by you", auto: "Placed automatically", waiting: "Not placed yet", changed: "Changed — not saved", rejected: "Rejected" })[tagState] || ""
        : ({ placed: "Yours", auto: "Auto", waiting: "Waiting", changed: "Not saved", rejected: "Rejected" })[tagState] || ""
    width: tagTxt.implicitWidth + 24; height: 20; radius: 10
    color: tagState === "placed" ? theme.badgeVerified
         : tagState === "auto" ? theme.badgeSynthetic
         : tagState === "changed" ? theme.badgePartial : "transparent"
    border.width: tagState === "waiting" || tagState === "rejected" ? 1 : 0
    border.color: theme.hairlineStrong
    Accessible.role: Accessible.StaticText
    Accessible.name: word

    Rectangle {
        readonly property bool bar: tag.tagState === "rejected"
        x: 8; y: bar ? 9 : 7; width: 6; height: bar ? 2 : 6
        radius: bar ? 0 : tag.tagState === "changed" ? 1 : 3
        color: tag.tagState === "placed" ? theme.genDone : tag.tagState === "changed" ? theme.warn : bar ? theme.textDim : "transparent"
        border.width: tag.tagState === "placed" || tag.tagState === "changed" || bar ? 0 : 1.5
        border.color: tag.tagState === "auto" ? theme.gate : theme.textDim
    }
    Text {
        id: tagTxt
        x: 18
        height: parent.height
        verticalAlignment: Text.AlignVCenter
        text: tag.word
        color: tag.tagState === "waiting" || tag.tagState === "rejected" ? theme.textDim : theme.text
        font.family: theme.font
        font.pixelSize: 11
        font.weight: Font.DemiBold
    }
}
