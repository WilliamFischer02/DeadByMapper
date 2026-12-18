"""'What is this?' on the Routes page through the REAL bridge and the REAL QML (offscreen): the collapsed card, opened
by the player; answers by click and by key; skip the rest; come back and change an answer, take one back; nothing
asked during a trial; the Learning page's line. GUI waits are for a RESULT, never a number of pumps."""

from __future__ import annotations

import time

import pytest

from deadbymapper.learning import sights
from test_sights import write_pictures
from test_ui_routes_playback import (
    SID,
    _wait,
    _window,
    _write_knowledge,
    _write_session,
    live,  # noqa: F401
    qt,  # noqa: F401
)


def _answers(store) -> dict[str, str]:
    return {k: v["what"] for k, v in sights.trial_answers(store, SID, 0).items()}


@pytest.mark.gui
def test_naming_pictures_on_the_page_by_click_and_key_skip_and_change(qt, live):  # noqa: F811
    from PySide6.QtCore import QMetaObject, QObject, Qt, QUrl
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtTest import QTest

    from deadbymapper.config.paths import qml_dir, recordings_dir
    from deadbymapper.core.events import MatchState, MatchStateChanged
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    _write_knowledge(live.knowledge)
    _write_session(recordings_dir())
    names = write_pictures(live.knowledge, SID)
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        assert engine.rootObjects(), warnings
        assert _wait(qt, bridge, lambda: bridge.routes.get("state") == "ready")
        dash = _window(qt, "DeadByMapper")
        dash.resize(1024, 697)  # the owner's side screen
        dash.setProperty("page", "routes")
        part = lambda name: dash.findChild(QObject, name)  # noqa: E731

        def answer(k: str) -> QObject:  # a Repeater's delegates are found among the visual children, not by findChild
            return next(c for c in part("sightsAnswers").childItems() if c.objectName() == "sightsAnswer_" + k)

        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "ready" and bridge.sights["count"] == 8, 15.0)
        card = part("sightsCard")
        assert _wait(qt, bridge, lambda: card.property("visible") is True)
        # collapsed until the player opens it; the playback keeps its place under it
        assert card.property("open") is False and card.property("height") == card.property("headH")
        assert part("sightsTitle").property("text") == "Help it learn this map: 8 pictures"
        assert part("trialPlayback").property("visible") is True
        assert all(i["url"].startswith("image://sights/") for i in bridge.sights["items"])
        assert "picked" not in bridge.sights["items"][0]  # how a picture was chosen never reaches the page

        toggle = part("sightsToggle")
        QMetaObject.invokeMethod(toggle, "clicked")
        assert _wait(qt, bridge, lambda: card.property("open") is True)
        image = part("sightsImage")
        # the kept picture, as stored (the drawn test pictures are 64 x 36; the provider's "nothing" is 2 x 2)
        assert _wait(qt, bridge, lambda: image.property("implicitWidth") == 64)
        assert image.property("width") <= image.property("implicitWidth")  # never upscaled
        assert part("trialPlayback").property("visible") is False  # the picture's place, the map stays
        assert part("routePlacer").property("visible") is True
        first = bridge.sights["items"][0]["picture"]

        # a click
        QMetaObject.invokeMethod(answer("main_building"), "clicked")
        assert _wait(qt, bridge, lambda: _answers(live.knowledge) == {first: "main_building"})
        assert part("sightsCount").property("text") == "2 of 8"  # on to the next one
        assert _wait(qt, bridge, lambda: bridge.sightsLine.startswith("You confirmed 1 picture"))
        # a key (the dashboard's own key handling: the card has the focus)
        second = bridge.sights["items"][1]["picture"]
        card.forceActiveFocus()
        QTest.keyClick(dash, Qt.Key_2)
        assert _wait(qt, bridge, lambda: _answers(live.knowledge).get(second) == "shack")
        assert part("sightsCount").property("text") == "3 of 8"
        stored = sights.trial_answers(live.knowledge, SID, 0)
        assert {stored[first]["picked"], stored[second]["picked"]} <= set(sights.PICKED)
        assert stored[first]["t_ns"] > 0 and stored[first]["map_id"] == "test_realm.test_arena"

        # skip the rest: closed, the answers stay, the strip says how far
        assert toggle.property("text") == "Skip the rest"
        QMetaObject.invokeMethod(toggle, "clicked")
        assert _wait(qt, bridge, lambda: card.property("open") is False)
        assert part("sightsTitle").property("text") == "Help it learn this map: 2 of 8 answered"
        assert part("trialPlayback").property("visible") is True
        assert len(_answers(live.knowledge)) == 2

        # come back: it opens on the first picture not answered; page back and change an answer
        QMetaObject.invokeMethod(toggle, "clicked")
        assert _wait(qt, bridge, lambda: card.property("open") is True)
        assert part("sightsCount").property("text") == "3 of 8"
        card.forceActiveFocus()
        QTest.keyClick(dash, Qt.Key_Left)
        QTest.keyClick(dash, Qt.Key_Left)
        assert part("sightsCount").property("text") == "1 of 8"
        assert answer("main_building").property("checked") is True
        QMetaObject.invokeMethod(answer("neither"), "clicked")
        assert _wait(qt, bridge, lambda: _answers(live.knowledge).get(first) == "neither")
        assert len(_answers(live.knowledge)) == 2  # changed, not added
        assert part("sightsCount").property("text") == "3 of 8"  # on to the first one not answered
        # take one back: it is asked again
        QTest.keyClick(dash, Qt.Key_Left)
        assert part("sightsCount").property("text") == "2 of 8"
        take = part("sightsTakeBack")
        assert take.property("visible") is True
        QMetaObject.invokeMethod(take, "clicked")
        assert _wait(qt, bridge, lambda: second not in _answers(live.knowledge))
        assert _wait(qt, bridge, lambda: bridge.sightsLine.startswith("No main building"))

        # a trial begins: nothing is asked, nothing is shown, no answer is taken
        live.bus.publish(MatchStateChanged(ts_ns=time.monotonic_ns(), state=MatchState.IN_MATCH))
        assert _wait(qt, bridge, lambda: not bridge.playAllowed, 8.0)
        assert _wait(qt, bridge, lambda: bridge.sights["state"] == "waiting" and card.property("visible") is False)
        bridge.answerSight(names[-1], "shack")
        assert names[-1] not in _answers(live.knowledge)
        live.bus.publish(MatchStateChanged(ts_ns=time.monotonic_ns(), state=MatchState.MENU))
        assert _wait(qt, bridge, lambda: bridge.sights["state"] == "ready", 15.0)
        assert _wait(qt, bridge, lambda: card.property("visible") is True and card.property("open") is False)
        assert warnings == []
    finally:
        bridge.flush()
        del engine


@pytest.mark.gui
def test_a_trial_without_kept_pictures_or_rejected_asks_nothing(qt, live):  # noqa: F811
    from deadbymapper.config.paths import recordings_dir
    from deadbymapper.learning import rejected
    from deadbymapper.ui.bridge import AppBridge

    _write_knowledge(live.knowledge)
    _write_session(recordings_dir())
    bridge = AppBridge(live)
    try:
        bridge.openSights(SID, 0)
        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "none", 10.0)
        assert bridge.sights["items"] == [] and bridge.sights["key"] == f"{SID}#0"
        write_pictures(live.knowledge, SID)
        rejected.set_rejected(live.knowledge, SID, 0, True)
        bridge.openSights(SID, 0)
        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "none", 10.0)
        rejected.set_rejected(live.knowledge, SID, 0, False)
        bridge.openSights(SID, 0)
        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "ready", 10.0)
        # the image provider serves only what was offered, for the trial shown
        pics = bridge.sight_pictures
        assert pics.picture(f"{pics.seq}/0") is not None
        assert pics.picture(f"{pics.seq}/99") is None and pics.picture(f"{pics.seq - 1}/0") is None
        assert pics.picture("../0") is None
        # another trial is asked for: while its pictures are picked, nothing of this one is served or answerable
        # (picture names repeat from trial to trial - review of M20)
        name = bridge.sights["items"][0]["picture"]
        bridge.openSights("2026-12-02_090000", 0)
        assert bridge.sights["state"] == "loading" and pics.picture(f"{pics.seq}/0") is None
        bridge.answerSight(name, "shack")
        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "none", 10.0)
        assert sights.trial_answers(live.knowledge, SID, 0) == {}
        assert sights.trial_answers(live.knowledge, "2026-12-02_090000", 0) == {}
        # rejected on the page: its pictures are gone at once, before the rejection is even written, and stay gone
        bridge.openSights(SID, 0)
        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "ready", 10.0)
        name = bridge.sights["items"][0]["picture"]
        bridge.rejectRoute(SID, 0, True)
        assert bridge.sights["state"] == "none" and pics.picture(f"{pics.seq}/0") is None
        bridge.answerSight(name, "shack")
        bridge.openSights(SID, 0)
        assert bridge.sights["state"] == "none"
        assert _wait(qt, bridge, lambda: rejected.whole(live.knowledge, SID) and not bridge.routes.get("busy"), 10.0)
        assert sights.trial_answers(live.knowledge, SID, 0) == {}
        bridge.rejectRoute(SID, 0, False)
        assert _wait(
            qt, bridge, lambda: not rejected.whole(live.knowledge, SID) and not bridge.routes.get("busy"), 10.0
        )
        bridge.openSights(SID, 0)
        assert _wait(qt, bridge, lambda: bridge.sights.get("state") == "ready", 10.0)
    finally:
        bridge.flush()
