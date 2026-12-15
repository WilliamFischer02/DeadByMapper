"""Live-trial UI states through the bridge (M3 ui-live lane).

Covers: zero QML warnings in a LIVE stub-map trial (the state the demo never reaches), the
LOADING -> IN_MATCH -> POST_MATCH pane, trial cues (gens count down, gates powered, sacrifices,
own escape/death), the heartbeat tier without a position fix, the pane opacity setting, the
reference-image underlay and the learn-mode card + switch.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.gui


def _stub_map_id() -> str:
    """A real map that still has no layout (which maps are stubs changes as layouts are added)."""
    from deadbymapper.world.map_registry import MapRegistry

    return next(m.id for m in MapRegistry.load().available() if m.status == "stub")


@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


@pytest.fixture
def live(monkeypatch):
    import deadbymapper.app as app_mod
    from deadbymapper.config.settings import Settings

    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)  # no Win32 sensors in CI
    app = app_mod.App("live", Settings())
    app.start()
    yield app
    app.stop()


def _load(bridge):
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.theme import theme

    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    assert engine.rootObjects(), warnings
    return engine, warnings


def _pump(qapp, bridge, n: int = 10) -> None:
    for _ in range(n):
        qapp.processEvents()
        bridge.refresh()
        time.sleep(0.03)


def _publish(app, *events) -> None:
    """Publish and WAIT until the dispatcher has handled the last of them. A fixed sleep loses the race
    whenever one handler is slow (setting the map takes 0.15-0.25 s, more while the game runs) - and a
    GUI test that fails leaves its windows behind, which fails the tests after it."""
    import threading

    if not events:
        return
    done = threading.Event()
    last = events[-1]
    # a handler for every event runs AFTER the typed ones: when it sees the last event, all are handled
    unsubscribe = app.bus.subscribe(None, lambda e: done.set() if e is last else None)
    try:
        for e in events:
            app.bus.publish(e)
        assert done.wait(15.0), "the bus dispatcher did not get through the published events"
    finally:
        unsubscribe()
    end = time.monotonic() + 1.0  # what the handlers published in turn
    while not app.bus._queue.empty() and time.monotonic() < end:
        time.sleep(0.005)
    time.sleep(0.01)


def _now(app) -> int:
    return app.clock.now_ns()


def test_live_stub_map_trial_has_no_qml_warnings(qt, live):
    """Regression: a hand-picked stub map (no size, no bounds) + manual trial + relative pose with
    numpy / NaN values used to log 'Unable to assign PySide::PyObjectWrapper to double' each second."""
    from deadbymapper.core.events import (
        PoseEstimate,
        PoseStatus,
        TerrorRadiusObserved,
        UserMapOverride,
        UserTrialControl,
    )
    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    _publish(
        app,
        UserMapOverride(ts_ns=_now(app), map_id=_stub_map_id()),
        UserTrialControl(ts_ns=_now(app), action="start"),
    )
    _pump(qt, bridge)
    assert bridge.mode == "match" and bridge.map["status"] == "stub"
    _publish(
        app,
        PoseEstimate(
            ts_ns=_now(app),
            status=PoseStatus.NO_MAP,
            x=np.float64(1.5),
            y=np.float32(-2.0),
            heading_deg=np.float64(45.0),
            sigma_m=float("nan"),
            heading_sigma_deg=np.float64(10.0),
            confidence=np.float64(0.2),
            relative=True,
        ),
        TerrorRadiusObserved(ts_ns=_now(app), tier=np.int64(2), bpm=np.float64(96.0)),
    )
    _pump(qt, bridge, 40)
    t = bridge.terror
    assert t["active"] is True and t["tier"] == 2
    assert all(type(v) in (bool, int, float) for k, v in t.items()), t
    assert all(type(v) in (bool, int, float, str) for v in bridge.player.values()), bridge.player
    assert warnings == []
    del engine
    del bridge


def _window(qapp, title):
    # the NEWEST window of that title: a test that failed earlier may have left its windows behind
    return [w for w in qapp.topLevelWindows() if w.title() == title][-1]


def test_trial_timeline_drives_mode_hud_and_pane(qt, live):
    """LOADING shows the pane; cues count gens down (unconfirmed until the HUD agrees), power the
    gates, count sacrifices; the player's escape and POST_MATCH end it with the whole route."""
    from deadbymapper.core.events import (
        GenCounterObserved,
        MapIdentified,
        MapSource,
        MatchState,
        MatchStateChanged,
        PlayerStatus,
        PlayerStatusObserved,
        PoseEstimate,
        PoseStatus,
        Role,
        TrialCue,
        TrialCueObserved,
    )
    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    pane_title, dash_title = "DeadByMapper - Minimap", "DeadByMapper"

    _publish(app, MatchStateChanged(ts_ns=_now(app), state=MatchState.LOADING))
    _pump(qt, bridge)
    assert bridge.mode == "loading"
    # the dashboard stays open during a detected trial (settings.ui.dashboard_in_trial, default since
    # 2026-12-14); "only the minimap" is tests/test_ui_controls.py
    assert _window(qt, pane_title).isVisible() and _window(qt, dash_title).isVisible()
    _publish(app, MapIdentified(ts_ns=_now(app), map_id="test_realm.test_arena", confidence=1.0, source=MapSource.DEMO))
    _pump(qt, bridge)
    assert bridge.map["name"] == "Test Arena"  # named while still loading

    _publish(app, MatchStateChanged(ts_ns=_now(app), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    _pump(qt, bridge)
    hud = bridge.hud
    assert bridge.mode == "match" and hud["gensRemaining"] == 5 and hud["gensConfirmed"] is False
    seq0 = hud["cueSeq"]
    late = 20_000_000_000  # sounds in the first seconds of a trial announce nothing (TRIAL_OPENING_S)
    _publish(app, TrialCueObserved(ts_ns=_now(app) + late, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    _pump(qt, bridge)
    assert bridge.hud["gensRemaining"] == 4 and bridge.hud["gensConfirmed"] is False
    assert bridge.hud["lastCue"] == "generator_completed" and bridge.hud["cueSeq"] == seq0 + 1
    _publish(app, GenCounterObserved(ts_ns=_now(app), remaining=4))
    _pump(qt, bridge)
    assert bridge.hud["gensRemaining"] == 4 and bridge.hud["gensConfirmed"] is True  # same gen, now confirmed

    t = _now(app)
    for i in range(12):  # a locked walk -> the route
        app.bus.publish(
            PoseEstimate(ts_ns=t + i * 400_000_000, status=PoseStatus.LOCKED, x=20.0 + i, y=30.0, sigma_m=1.0)
        )
    _publish(app, TrialCueObserved(ts_ns=_now(app) + late, cue=TrialCue.SURVIVOR_SACRIFICED))
    _publish(app, TrialCueObserved(ts_ns=_now(app), cue=TrialCue.EXIT_GATES_POWERED, source="hud"))
    _pump(qt, bridge)
    hud = bridge.hud
    assert hud["gatesPowered"] is True and hud["gensRemaining"] == 0 and hud["survivorsLost"] == 1
    assert all(g["state"] == "powered" for g in bridge.gates)

    _publish(app, PlayerStatusObserved(ts_ns=_now(app), status=PlayerStatus.ESCAPED))
    _publish(app, MatchStateChanged(ts_ns=_now(app), state=MatchState.POST_MATCH))
    _pump(qt, bridge)
    assert bridge.mode == "review" and bridge.hud["outcome"] == "escaped"
    assert len(bridge.trail) >= 10  # the whole trial's route, not just the live trail
    assert _window(qt, pane_title).isVisible() and _window(qt, dash_title).isVisible()
    assert warnings == []
    del engine
    del bridge


def test_heartbeat_tier_is_exposed_without_a_position_fix(qt, live):
    from deadbymapper.core.events import (
        MatchState,
        MatchStateChanged,
        PoseEstimate,
        PoseStatus,
        TerrorRadiusObserved,
        UserMapOverride,
    )
    from deadbymapper.ui.bridge import AppBridge

    app = live
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    _publish(
        app,
        UserMapOverride(ts_ns=_now(app), map_id="test_realm.test_arena"),
        MatchStateChanged(ts_ns=_now(app), state=MatchState.IN_MATCH),
        PoseEstimate(ts_ns=_now(app), status=PoseStatus.NO_FIX, relative=True),
        TerrorRadiusObserved(ts_ns=_now(app), tier=3, bpm=125.0, in_chase=True),
    )
    _pump(qt, bridge)
    assert bridge.player["status"] == "no_fix" and bridge.player["relative"] is True
    t = bridge.terror
    assert t["active"] and t["tier"] == 3 and t["chase"] and t["bpm"] == 125.0
    assert warnings == []
    del engine
    del bridge


def test_pane_opacity_setting_drives_the_pane_and_persists(qt, live):
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import PANE_OPACITY_MIN, AppBridge

    app = live
    app.settings.ui.pane_opacity = 0.7
    bridge = AppBridge(app)
    assert bridge.paneOpacity == pytest.approx(0.7)
    engine, warnings = _load(bridge)
    bridge.startTrial()
    _pump(qt, bridge)
    pane = _window(qt, "DeadByMapper - Minimap")
    assert pane.property("frameFill").alphaF() == pytest.approx(0.7, abs=0.01)
    bridge.setPaneOpacity(0.55)
    _pump(qt, bridge, 3)
    assert pane.property("frameFill").alphaF() == pytest.approx(0.55, abs=0.01)  # live, no restart
    assert pane.property("viewFill").alphaF() < 0.55  # the map viewport is lighter still
    bridge.setPaneOpacity(0.05)
    assert bridge.paneOpacity == PANE_OPACITY_MIN  # clamped: the header stays readable
    bridge.flush()
    assert load_settings().ui.pane_opacity == PANE_OPACITY_MIN
    assert warnings == []
    del engine
    del bridge


def test_reference_underlay_present_only_when_the_file_exists(qt, live):
    from PySide6.QtCore import QObject

    from deadbymapper.config.paths import overlays_dir
    from deadbymapper.core.events import UserMapOverride, UserTrialControl
    from deadbymapper.ui.bridge import AppBridge, overlay_view
    from deadbymapper.ui.qa_scenes import make_reference_image
    from deadbymapper.world.map_model import Overlay

    app = live
    map_id = "test_realm.test_arena"
    m = app.registry.get(map_id)
    ov = Overlay(image="arena_ref.png", px_to_m=(0.2, 0.0, 0.0, 0.0, 0.2, 0.0), opacity=0.5)
    app.registry._maps[map_id] = m.model_copy(update={"overlay": ov})
    assert overlay_view(app.registry.get(map_id), overlays_dir()) == {}  # no file yet: silently nothing

    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    _publish(app, UserMapOverride(ts_ns=_now(app), map_id=map_id), UserTrialControl(ts_ns=_now(app), action="start"))
    _pump(qt, bridge)
    assert bridge.underlay == {}
    make_reference_image(overlays_dir() / "arena_ref.png", 480, 480)
    _pump(qt, bridge, 40)  # re-checked about once a second
    u = bridge.underlay
    assert u["url"].endswith("arena_ref.png") and u["a"] == 0.2 and u["e"] == 0.2 and u["opacity"] == 0.5
    pane = _window(qt, "DeadByMapper - Minimap")
    img = pane.findChild(QObject, "underlayImage")
    assert img is not None and img.property("source").toString().endswith("arena_ref.png")
    # map data can only name a FILE in the overlays folder, never a path elsewhere
    evil = Overlay(image="../settings.json", px_to_m=(1, 0, 0, 0, 1, 0))
    assert overlay_view(m.model_copy(update={"overlay": evil}), overlays_dir()) == {}
    assert warnings == []
    del engine
    del bridge


def test_learn_card_reflects_the_view_and_the_switch_calls_set_learn(qt, live):
    import threading

    from deadbymapper.learning.view import LearnTopic, LearnView
    from deadbymapper.ui.bridge import AppBridge

    app = live
    called: list[bool] = []
    done = threading.Event()

    def fake_set_learn(on: bool) -> None:
        called.append(on)
        done.set()

    app.set_learn = fake_set_learn
    bridge = AppBridge(app)
    engine, warnings = _load(bridge)
    _pump(qt, bridge, 3)
    assert bridge.learn["enabled"] is False and bridge.learn["topics"] == []  # honest empty state
    bridge.setLearn(True)
    assert done.wait(2.0) and called == [True]

    view = LearnView(
        enabled=True,
        recording=True,
        session="s1",
        recorded_min=3.25,
        media_gb=1.5,
        sessions_digested=2,
        sessions_pending=1,
        trials_learned=3,
        digest_state="waiting",
        topics=(LearnTopic("gen", "Generator sounds", "4 examples", 1.7, 0.1),),
        last_gain=("+4 generator sound examples",),
    )
    app.learn_view = lambda: view
    _pump(qt, bridge, 5)
    lv = bridge.learn
    assert lv["recording"] is True and lv["recordedMin"] in (3.2, 3.3)
    assert lv["topics"][0]["title"] == "Generator sounds" and lv["topics"][0]["level"] == 1.0  # clamped
    assert lv["lastGain"] == ["+4 generator sound examples"] and lv["pending"] == 1
    assert lv["paused"] == ""
    # on, but the drive is too full: the card says so (it used to read "Ready: recording starts ...")
    import dataclasses

    view = dataclasses.replace(view, recording=False, paused="disk", free_gb=4.5, need_gb=5.0)
    _pump(qt, bridge, 5)
    lv = bridge.learn
    assert (lv["paused"], lv["freeGb"], lv["needGb"], lv["recording"]) == ("disk", 4.5, 5.0, False)
    assert warnings == []
    del engine
    del bridge


def test_dashboard_pages_render_without_warnings(qt, live):
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)
    engine, warnings = _load(bridge)
    dash = _window(qt, "DeadByMapper")
    for page in ("maps", "calibrate", "live"):
        dash.setProperty("page", page)
        _pump(qt, bridge, 3)
        assert dash.property("page") == page
    assert warnings == []
    del engine
    del bridge


def test_disabled_log_sensor_has_no_tile(qt, live):
    from deadbymapper.core.events import ServiceHealth
    from deadbymapper.ui.bridge import AppBridge

    app = live
    _publish(
        app,
        ServiceHealth(
            ts_ns=_now(app),
            service="gamelink.log",
            status="disabled",
            detail="The game encrypts its log, so it is not used (the screen is read instead)",
        ),
    )
    bridge = AppBridge(app)
    assert "Log" not in [c["label"] for c in bridge.chips]
    del bridge


def test_demo_stages_loading_cues_and_escape():
    from deadbymapper.core.events import (
        GenCounterObserved,
        MapIdentified,
        MatchState,
        MatchStateChanged,
        PlayerStatus,
        PlayerStatusObserved,
        TrialCue,
        TrialCueObserved,
    )
    from deadbymapper.sim.demo import stage_trial

    raw = [
        MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH),
        GenCounterObserved(ts_ns=0, remaining=2),
        GenCounterObserved(ts_ns=10_000_000_000, remaining=1),
        GenCounterObserved(ts_ns=20_000_000_000, remaining=0),
    ]
    out = stage_trial(raw, "test_realm.test_arena", loading_s=3.0)
    assert [e.ts_ns for e in out] == sorted(e.ts_ns for e in out)
    assert isinstance(out[0], MatchStateChanged) and out[0].state == MatchState.LOADING
    ident = next(e for e in out if isinstance(e, MapIdentified))
    start = next(e for e in out if isinstance(e, MatchStateChanged) and e.state == MatchState.IN_MATCH)
    assert ident.ts_ns < start.ts_ns == 3_000_000_000
    cues = [e for e in out if isinstance(e, TrialCueObserved)]
    gens = [c for c in cues if c.cue == TrialCue.GENERATOR_COMPLETED]
    assert len(gens) == 2 and all(c.source == "sim" for c in cues)
    assert [c.cue for c in cues].count(TrialCue.EXIT_GATES_POWERED) == 1
    assert [c.cue for c in cues].count(TrialCue.SURVIVOR_SACRIFICED) == 1
    esc = out[-1]
    assert isinstance(esc, PlayerStatusObserved) and esc.status == PlayerStatus.ESCAPED
