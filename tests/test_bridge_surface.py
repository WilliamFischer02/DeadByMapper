"""Characterisation of the bridge's QML surface (m14 bridge split): what QML sees must not change when
``ui/bridge.py`` is split into modules.

Pinned in ``tests/fixtures/bridge_surface.json``:
    * every Property (name, type, notify signal, constant), every Signal and every Slot signature, read through
      the QMetaObject of an AppBridge built on a DEMO app and on a hand-made AppSnapshot (both must agree);
    * the value of every property for six fixed snapshots (menu, estimate, lock, "around you", area, review), and
      the results of the pure slots (routeMap, map3dFor, parseTurnRate, checkPlacement, bendRoute) - as a SHA-256
      of their canonical JSON (timings, the ``ms`` keys, left out).

The fake app is deterministic: a manual clock, a frozen snapshot, a localizer and model that only hand back fixed
paths. Map data changes (data/maps) change the hashes too: regenerate with ``DBM_WRITE_BRIDGE_GOLDEN=1`` only when
the change is meant, never to make a refactor pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.gui

GOLDEN = Path(__file__).parent / "fixtures" / "bridge_surface.json"
ARENA = "test_realm.test_arena"
THOMPSON = "coldwind_farm.thompson_house"
S = 1_000_000_000


@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


# ---------------------------------------------------------------------------------------------- the surface
def _surface(obj: Any) -> dict[str, Any]:
    mo = obj.metaObject()
    props = {}
    for i in range(mo.propertyOffset(), mo.propertyCount()):
        p = mo.property(i)
        props[p.name()] = {
            "type": p.typeName(),
            "notify": bytes(p.notifySignal().methodSignature()).decode() if p.hasNotifySignal() else "",
            "constant": bool(p.isConstant()),
            "writable": bool(p.isWritable()),
        }
    methods = []
    for i in range(mo.methodOffset(), mo.methodCount()):
        m = mo.method(i)
        methods.append(
            {
                "sig": bytes(m.methodSignature()).decode(),
                "kind": m.methodType().name,
                "returns": m.typeName(),
                "access": m.access().name,
            }
        )
    return {"class": mo.className(), "properties": props, "methods": methods}


# ---------------------------------------------------------------------------------------------- fixed snapshots
def _strip(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _strip(x) for k, x in v.items() if k != "ms"}
    if isinstance(v, (list, tuple)):
        return [_strip(x) for x in v]
    return v


def _digest(v: Any) -> str:
    text = json.dumps(_strip(v), sort_keys=True, default=repr, ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class _FakeApp:
    """What AppBridge reads of the App, frozen."""

    def __init__(self, snap: Any, settings: Any, *, mode: str = "live", rel_path=(), route=(), full=()) -> None:
        from deadbymapper.core.clock import ManualClock
        from deadbymapper.input.keymap import KeyMap
        from deadbymapper.learning.store import KnowledgeStore
        from deadbymapper.world.map_registry import MapRegistry

        self.mode = mode
        self.settings = settings
        self._snap = snap
        self.registry = MapRegistry.load()
        self.knowledge = KnowledgeStore()
        self.keymap = KeyMap.load()
        self.clock = ManualClock(500 * S)
        self.bus = SimpleNamespace(publish=lambda e: None)
        self.localizer = SimpleNamespace(rel_path=list(rel_path), route_points=lambda: list(route))
        self.model = SimpleNamespace(full_path=lambda: list(full))
        self.digest = None

    def snapshot(self) -> Any:
        return self._snap

    def set_turn_rate_override(self, _dpc: Any) -> None:
        pass

    def set_learn(self, _on: bool) -> None:
        pass


def _base_snapshot(match: Any, **kw: Any) -> Any:
    from deadbymapper.app import AppSnapshot, CalibrationView
    from deadbymapper.learning.readiness import ReadinessInput
    from deadbymapper.learning.view import LearnTopic, LearnView, MapProgress

    learn = LearnView(
        enabled=True,
        recording=False,
        session="2026-12-14_164517",
        recorded_min=12.25,
        media_gb=1.234,
        sessions_digested=11,
        sessions_pending=2,
        trials_learned=13,
        digest_state="digesting",
        digest_detail="Putting it together",
        topics=(
            LearnTopic("mouse_yaw", "Turn rate", "11 trials", 0.71, 0.02),
            LearnTopic("audio_cues", "Generator sounds", "14 examples", 1.4, -0.1),
        ),
        maps=(
            MapProgress(THOMPSON, trials=3, placed=1, spots=2, confirmed=1, basis=ReadinessInput(map_id=THOMPSON)),
            MapProgress("autohaven_wreckers.gas_heaven", trials=1, waiting_for=""),
        ),
        last_gain=("+2 generator spots on Thompson House",),
    )
    calib = CalibrationView(
        source="learned",
        deg_per_count=0.1087,
        counts_per_turn=3312.0,
        rel_sigma=0.071,
        settled=False,
        trials=11,
        game_sensitivity="50",
        game_fov="95",
        detail="Learned from 11 trials",
    )
    args: dict[str, Any] = {
        "version": "0.0.0-test",
        "mode": "live",
        "game_running": True,
        "platform": "steam",
        "window": (0, 0, 1920, 1080),
        "display_mode": "windowed_fullscreen",
        "health": {
            "gamelink.process": ("ok", ""),
            "gamelink.window": ("ok", ""),
            "gamelink.log": ("disabled", ""),
            "input.raw": ("degraded", "Focus lost"),
            "capture.wgc": ("ok", ""),
            "ticker": ("ok", ""),
        },
        "match": match,
        "calibrated": True,
        "ambiguous_maps": (),
        "map_counts": {"partial": 40, "stub": 7},
        "learn": learn,
        "calibration": calib,
        "pane_toggles": 0,
    }
    args.update(kw)
    return AppSnapshot(**args)


def _trail(n: int, *, start: float = 0.0) -> tuple[tuple[float, float, float], ...]:
    return tuple((10.0 + 0.4 * i, 20.0 + 0.15 * i + (i % 7) * 0.05, start + 0.5 * i) for i in range(n))


def _scenarios(registry: Any) -> dict[str, tuple[Any, dict[str, Any], dict[str, Any]]]:
    """name -> (snapshot, settings.ui overrides, fake-app paths)."""
    from deadbymapper.core.events import InteractionKind, MatchState, PlayerStatus, PoseEstimate, PoseStatus, Role
    from deadbymapper.world.gen_strategy import StrategyReport, Suggestion
    from deadbymapper.world.match_model import CueView, DiscoveredView, GateView, GenView, MatchSnapshot, TerrorView

    arena = registry.get(ARENA)
    thompson = registry.get(THOMPSON)
    gens = (
        GenView("g01", 12.0, 10.0, 2.0, True, "completed"),
        GenView("g02", 48.0, 8.0, 2.0, True, "spawned", recommended_rank=1),
        GenView("g03", 84.0, 12.0, 2.0, True, "candidate", recommended_rank=2),
        GenView("g04", 10.0, 46.0, 2.0, True, "not_spawned"),
        GenView("learned_7", 60.0, 60.0, 3.5, False, "candidate"),
        GenView("g05", 70.0, 50.0, float("nan"), True, "regressing"),
    )
    gates = (GateView("e01", 24.0, 0.8, 0.0, "found"), GateView("learned_e2", 72.0, 0.8, None, "candidate"))
    disc = (
        DiscoveredView("generator", 1.0, 2.0, "touched", 2, 10 * S, 30 * S, mx=12.5, my=10.4, pin=2, marked=True),
        DiscoveredView("generator", 5.0, 6.0, "seen", 1, 40 * S, 40 * S),
        DiscoveredView("exit_gate", 8.0, -3.0, "touched", 1, 60 * S, 70 * S, mx=23.0, my=2.0, pin=2),
        DiscoveredView("pallet", 3.0, 3.0, "dropped", 1, 80 * S, 80 * S, mx=30.0, my=30.0, pin=1),
        DiscoveredView("vault", 4.0, 3.0, "stood", 1, 85 * S, 85 * S, mx=31.0, my=30.0, pin=1),
        DiscoveredView("basement", 9.0, 9.0, "stood", 1, 90 * S, 90 * S, mx=50.0, my=50.0, pin=2),
        DiscoveredView("generator", 0.0, 0.0, "touched", 1, 95 * S, 95 * S, located=False, marked=True),
        DiscoveredView("hook", 2.0, 8.0, "seen", 1, 99 * S, 99 * S, mx=40.0, my=41.0, pin=1),
    )
    seg_disc = (
        DiscoveredView(
            "generator", 14.0, 22.0, "touched", 2, 10 * S, 30 * S, segment=1, first_walked_m=8.0, last_walked_m=30.0
        ),
        DiscoveredView(
            "exit_gate", 30.0, 26.0, "seen", 1, 40 * S, 40 * S, segment=1, first_walked_m=50.0, last_walked_m=50.0
        ),
        DiscoveredView("pallet", 20.0, 24.0, "dropped", 1, 45 * S, 45 * S, segment=1, last_walked_m=60.0),
        DiscoveredView("generator", 1.0, 1.0, "completed", 1, 5 * S, 6 * S, segment=0, last_walked_m=4.0),
        DiscoveredView(
            "generator",
            2.0,
            3.0,
            "touched",
            1,
            7 * S,
            8 * S,
            segment=0,
            last_walked_m=5.0,
            ax=12.0,
            ay=21.0,
            link_spread_m=3.0,
            link_walked_m=40.0,
        ),
    )
    strategy = StrategyReport(
        tightest=None, tight_triples=(), ranking=(Suggestion("g02", 0.8, ("breaks the tightest 3-gen",)),)
    )
    cues = (CueView("generator_completed", 100 * S, "hud"), CueView("survivor_sacrificed", 120 * S, "hud"))
    terror = TerrorView(tier=2, inner_m=8.0, outer_m=24.0, in_chase=False, bpm=None, age_s=1.0, lullaby=False)
    chase = TerrorView(tier=3, inner_m=0.0, outer_m=8.0, in_chase=True, bpm=140.0, age_s=0.5, lullaby=True)
    estimate = PoseEstimate(
        ts_ns=400 * S,
        status=PoseStatus.SEARCHING,
        x=40.0,
        y=42.0,
        heading_deg=95.0,
        sigma_m=6.5,
        heading_sigma_deg=20.0,
        confidence=0.31,
        hypotheses=((40.0, 42.0, 0.31), (70.0, 20.0, 0.2), (10.0, 80.0, 0.05), (5.0, 5.0, 0.1)),
        psi_deg=30.0,
        rel_xy=(2.0, 3.0),
        display="dot",
        switch_seq=2,
        reason="Rough estimate",
    )
    locked = PoseEstimate(
        ts_ns=400 * S,
        status=PoseStatus.LOCKED,
        x=56.0,
        y=50.0,
        heading_deg=200.0,
        sigma_m=1.5,
        heading_sigma_deg=8.0,
        confidence=0.9,
        psi_deg=-15.0,
        rel_xy=(1.0, 1.0),
        display="dot",
    )
    relative = PoseEstimate(
        ts_ns=400 * S,
        status=PoseStatus.NO_FIX,
        x=36.0,
        y=31.0,
        heading_deg=33.0,
        heading_sigma_deg=5.0,
        relative=True,
        display="none",
        reason="Waiting for a generator",
    )
    area = PoseEstimate(
        ts_ns=400 * S,
        status=PoseStatus.SEARCHING,
        x=40.0,
        y=40.0,
        heading_deg=10.0,
        psi_deg=5.0,
        rel_xy=(0.0, 0.0),
        display="area",
        regions=((30.0, 30.0, 12.0, 0.4), (80.0, 70.0, 9.0, 0.25), (float("nan"), 1.0, 2.0, 0.1)),
        reason="Two places look alike",
    )
    in_match = {"match_state": MatchState.IN_MATCH, "role": Role.SURVIVOR, "match_elapsed_s": 321.7}
    rel_path = [(i * 0.1, 0.3 * i, 0.1 * i * i / 50.0) for i in range(420)]
    route = [(20.0 + i, 30.0 + 0.5 * i) for i in range(40)]
    full = [(i * 0.1, 0.25 * i, 10.0 + 0.01 * i * i) for i in range(1000)]
    return {
        "menu": (_base_snapshot(MatchSnapshot()), {"map_view": "2d"}, {}),
        "estimate_2d": (
            _base_snapshot(
                MatchSnapshot(
                    **in_match,
                    map=arena,
                    pose=estimate,
                    player_status=PlayerStatus.INJURED,
                    gens=gens,
                    gates=gates,
                    gens_remaining=4,
                    gens_counter_seen=True,
                    survivors_lost=1,
                    cues=cues,
                    terror=terror,
                    strategy=strategy,
                    active_interaction=InteractionKind.GENERATOR,
                    discovered=disc,
                ),
                ambiguous_maps=("a.one", "b.two"),
            ),
            {"map_view": "2d", "pane_center": "map", "map_callouts": "zones", "map_tiles": True},
            {"rel_path": rel_path},
        ),
        "locked_3d": (
            _base_snapshot(
                MatchSnapshot(
                    **in_match,
                    map=thompson,
                    pose=locked,
                    player_status=PlayerStatus.HEALTHY,
                    gens=gens,
                    gates=gates,
                    gens_remaining=2,
                    gates_powered=False,
                    terror=chase,
                    discovered=disc,
                    manual_trial=True,
                )
            ),
            {"map_view": "3d", "pane_center": "map"},
            {"rel_path": rel_path, "route": route},
        ),
        "around_3d": (
            _base_snapshot(
                MatchSnapshot(
                    **in_match,
                    map=thompson,
                    pose=relative,
                    player_status=PlayerStatus.INJURED,
                    gens_remaining=5,
                    discovered=seg_disc,
                    segment=1,
                    segment_cause="carry",
                    walked_m=120.0,
                    seg_trail=_trail(200, start=20.0),
                    past_trails=((0, _trail(30)),),
                    linked_trails=((0, 3.0, 40.0, _trail(30)),),
                )
            ),
            {"map_view": "3d", "pane_center": "you"},
            {"rel_path": rel_path},
        ),
        "area_2d": (
            _base_snapshot(
                MatchSnapshot(
                    **in_match,
                    map=thompson,
                    pose=area,
                    gens_remaining=3,
                    discovered=seg_disc,
                    segment=1,
                    walked_m=80.0,
                    seg_trail=_trail(120),
                )
            ),
            {"map_view": "2d", "pane_center": "you"},
            {},
        ),
        "review_3d": (
            _base_snapshot(
                MatchSnapshot(
                    match_state=MatchState.POST_MATCH,
                    role=Role.SURVIVOR,
                    map=thompson,
                    pose=locked,
                    outcome="escaped",
                    player_status=PlayerStatus.ESCAPED,
                    gens_remaining=0,
                    gates_powered=True,
                    discovered=seg_disc,
                    segment=1,
                    walked_m=160.0,
                    seg_trail=_trail(150, start=40.0),
                    past_trails=((0, _trail(60)),),
                )
            ),
            {"map_view": "3d"},
            {"full": full},
        ),
    }


def _build(snap: Any, ui: dict[str, Any], paths: dict[str, Any]) -> Any:
    from deadbymapper.config.settings import Settings
    from deadbymapper.ui.bridge import AppBridge

    settings = Settings()
    for k, v in ui.items():
        setattr(settings.ui, k, v)
    app = _FakeApp(snap, settings, **paths)
    bridge = AppBridge(app)
    bridge._timer.stop()
    return bridge


def _settle(qt: Any, bridge: Any) -> None:
    """Every periodic part of refresh (every 3rd, 6th, 30th tick) has run on the frozen snapshot, and the
    routes job (a worker thread) has handed its result over."""
    end = time.monotonic() + 20.0
    n = 0
    while n < 61 or (bridge.routes.get("state") == "idle" and time.monotonic() < end):
        bridge.refresh()
        qt.processEvents()
        n += 1
        if n >= 61:
            time.sleep(0.01)
    assert bridge.routes.get("state") != "idle"


def _values(bridge: Any, names: list[str]) -> dict[str, str]:
    return {name: _digest(bridge.property(name)) for name in names}


def _slot_results(bridge: Any) -> dict[str, str]:
    out = {
        "routeMap(thompson)": bridge.routeMap(THOMPSON),
        "routeMap(arena)": bridge.routeMap(ARENA),
        "routeMap(none)": bridge.routeMap("nope"),
        "map3dFor(thompson,-1,30)": bridge.map3dFor(THOMPSON, -1, 30.0),
        "map3dFor(arena,0,0)": bridge.map3dFor(ARENA, 0, 0.0),
        "map3dFor(none)": bridge.map3dFor("nope", 0, 0.0),
        "parseTurnRate": [
            bridge.parseTurnRate("7,200", "turn"),
            bridge.parseTurnRate("0,05", "deg"),
            bridge.parseTurnRate("abc", "turn"),
            bridge.parseTurnRate("9", "deg"),
        ],
        "checkPlacement(unknown)": bridge.checkPlacement("x#1", 0.0, 0.0, 0.0),
        "bendRoute(unknown)": bridge.bendRoute("x#1", 0.0, 0.0, 0.0, 1.0, []),
    }
    return {k: _digest(v) for k, v in out.items()}


def _record(qt: Any, registry: Any) -> dict[str, Any]:
    from deadbymapper.app import App
    from deadbymapper.config.settings import Settings
    from deadbymapper.ui.bridge import AppBridge

    demo = App("demo", Settings())
    demo.start()
    try:
        dbridge = AppBridge(demo)
        dbridge._timer.stop()
        demo_surface = _surface(dbridge)
        constants = [n for n, p in demo_surface["properties"].items() if p["constant"]]
        demo_constants = _values(dbridge, constants)
        dbridge.flush()
    finally:
        demo.stop()

    values: dict[str, Any] = {}
    surface = None
    for name, (snap, ui, paths) in _scenarios(registry).items():
        bridge = _build(snap, ui, paths)
        try:
            surface = surface or _surface(bridge)
            _settle(qt, bridge)
            values[name] = _values(bridge, list(surface["properties"]))
            if name == "estimate_2d":
                values["slots"] = _slot_results(bridge)
        finally:
            bridge.flush()
    return {"surface": demo_surface, "surface_fake": surface, "demo_constants": demo_constants, "values": values}


def test_the_bridge_surface_and_its_values_are_unchanged(qt, registry):
    got = _record(qt, registry)
    assert got["surface"] == got["surface_fake"]  # the class is the class, whatever app it is built on
    got.pop("surface_fake")
    if os.environ.get("DBM_WRITE_BRIDGE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip("golden written")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert got["surface"] == want["surface"]
    assert got["demo_constants"] == want["demo_constants"]
    for scenario, props in want["values"].items():
        diff = {k: (v, got["values"].get(scenario, {}).get(k)) for k, v in props.items()}
        diff = {k: ab for k, ab in diff.items() if ab[0] != ab[1]}
        assert not diff, f"{scenario}: changed {sorted(diff)}"
    assert got["values"].keys() == want["values"].keys()
