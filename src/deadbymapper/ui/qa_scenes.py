"""Deterministic visual QA: render the pane and dashboard in named trial states, offscreen.

    uv run python -m deadbymapper.ui.qa_scenes --out qa/screens/1
    uv run python -m deadbymapper.ui.qa_scenes --out qa/screens/1 --frames shot1.png shot2.png

The demo (``--demo --screenshot``) only shows whatever moment the simulator happens to be in; this
drives one scripted trial through the bus instead (loading -> no fix + heartbeat -> locked, with a
generator worked on and an exit gate seen -> gates powered -> post-match), then every dashboard
page on the icon rail (Live with badges, Routes waiting / suggested / placed through a FAKE
placement backend, Learning, Calibrate placeholder / learned-rough / typed-in, Maps), the
underlay, the pane as a resizable window, and a breadcrumb trial with things found; then the map
detail (clock / zones / off), the governed position display (dot / none / one to three regions, a
switch caught mid cross-fade and after it, the window form), the Routes and Maps pages with the
detail, and the 960 x 680 dashboard - so every state is reviewed at every scale. Set
``QT_SCALE_FACTOR`` (1 / 1.5 / 2) before running, one process per scale.

``--frames``: composite the pane over real game screenshots (top-right, as on a 1080p screen) to
check the see-through surface. Composites are written next to the PNGs - keep them out of git
(qa/ is ignored): they are the player's private screen.

Always offscreen: this never opens a window on the desktop. User state goes to a temporary folder
unless DBM_USER_DIR is set, so the real settings, recordings and overlays are never touched.
"""

from __future__ import annotations

import argparse
import atexit
import itertools
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

SCENES = (
    "loading",
    "nofix",
    "estimate",
    "locked",
    "gates",
    "post",
    "learn_empty",
    "learn",
    "live",
    "routes_waiting",
    "routes_suggested",
    "routes_placed",
    "learning",
    "calibrate",
    "calibrate_learned",
    "calibrate_typed",
    "maps",
    "underlay",
    "window",
    "crumbs",
    # map detail and the governed position display (m10): the Test Arena carries synthetic callouts,
    # a tile grid and a reference structure
    "detail_clock",
    "detail_zones",
    "detail_off",
    "dot",
    "none",
    "area1",
    "area2",
    "area3",
    "switch_mid",
    "switch_after",
    "window_area",
    # F9 / F10 answered on the pane (m10/mark-feedback): an outline-only map under an AREA display - the
    # confirmation of the last press, then the tally of what is noted but not drawn; and a dot with the
    # marked finds drawn
    "area_marks",
    "area_tally",
    "dot_marks",
    "routes_detail",
    "maps_arena",
    "maps_partial",
    "live_min",
)
ARENA = "test_realm.test_arena"
THOMPSON = "coldwind_farm.thompson_house"  # a real outline-only map: no generator / gate spots
# route frame -> map for the scripted routes: map = R(35 deg) @ r + (20, 75)
ROUTE_TRUE = (20.0, 75.0, 35.0)
PANE_TITLE = "DeadByMapper - Minimap"
DASH_TITLE = "DeadByMapper"


def _env() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"  # never a real window on the player's desktop
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    if sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "Fonts"))
    if not os.environ.get("DBM_USER_DIR"):
        # a throw-away user folder, removed again when the run ends (it used to pile up in %TEMP%)
        scratch = tempfile.mkdtemp(prefix="dbm_qa_")
        atexit.register(shutil.rmtree, scratch, ignore_errors=True)
        os.environ["DBM_USER_DIR"] = scratch


def make_reference_image(path: Path, w: int = 480, h: int = 480) -> None:
    """A generated stand-in for a personal overhead image (our own drawing, never third-party art)."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen

    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(QColor(58, 66, 52))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    for i, (x, y, r, c) in enumerate(
        [(0.2, 0.25, 0.12, (84, 92, 70)), (0.7, 0.3, 0.16, (70, 78, 62)), (0.45, 0.7, 0.2, (96, 88, 70))]
    ):
        p.setBrush(QColor(*c))
        p.drawEllipse(QRectF((x - r) * w, (y - r) * h, 2 * r * w, 2 * r * h))
        _ = i
    p.setPen(QPen(QColor(120, 112, 96), 6))
    p.drawLine(0, int(h * 0.55), w, int(h * 0.45))
    p.end()
    img.save(str(path))


def _rot(x: float, y: float, deg: float) -> tuple[float, float]:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * x - s * y, s * x + c * y)


def scripted_routes(now: float) -> list[Any]:
    """Three Test Arena trials (waiting / suggested / placed) and one automatic on Blood Lodge,
    built from a known true placement so a correct drag is checkable by eye."""
    from deadbymapper.learning.placement import RouteStop, TrialRoute

    x0, y0, psi = ROUTE_TRUE
    world = [(20.0, 75.0), (26.0, 62.0), (34.0, 50.0), (42.0, 32.0), (52.0, 38.0), (60.0, 44.0), (70.0, 40.0)]
    world += [(80.0, 34.0), (90.0, 30.0), (93.0, 30.0)]
    route = tuple(_rot(x - x0, y - y0, -psi) for x, y in world)
    stop_at = {1: "generator", 3: "generator", 5: "generator", 9: "exit_gate"}
    stops = tuple(RouteStop(route[i][0], route[i][1], what, 40.0 * i) for i, what in stop_at.items())
    length = sum(math.dist(a, b) for a, b in itertools.pairwise(route))
    base = {"map_id": ARENA, "route": route, "stops": stops, "length_m": length}
    return [
        TrialRoute(session="2026-11-10_221500", trial=0, started_unix=now - 600, duration_s=412.0, **base),
        TrialRoute(
            session="2026-11-10_213000",
            trial=0,
            started_unix=now - 3600,
            duration_s=538.0,
            suggestion=(x0 + 4.0, y0 - 3.0, psi - 9.0),
            suggestion_confidence=0.55,
            **base,
        ),
        TrialRoute(
            session="2026-11-09_224000",
            trial=1,
            started_unix=now - 86400,
            duration_s=605.0,
            placed=ROUTE_TRUE,
            **base,
        ),
        TrialRoute(
            session="2026-11-08_201000",
            trial=0,
            map_id="autohaven_wreckers.blood_lodge",
            started_unix=now - 3 * 86400,
            duration_s=377.0,
            length_m=286.0,
            route=((0.0, 0.0), (12.0, -8.0), (20.0, -30.0), (34.0, -36.0)),
            stops=(),
            suggestion=(40.0, 80.0, 0.0),
            suggestion_confidence=0.82,
            auto_placed=True,
        ),
    ]


def install_fake_placement(routes: list[Any]) -> list[tuple[str, int, Any]]:
    """Point learning.placement at an in-memory backend (QA only; the real one is map learning)."""
    import dataclasses

    from deadbymapper.learning import placement

    calls: list[tuple[str, int, Any]] = []

    def trial_routes(_store: Any, _registry: Any, *, limit: int = 20) -> list[Any]:
        return list(routes[:limit])

    def place_trial(
        _store: Any, session: str, trial: int, x0: float, y0: float, psi: float, *, scale: float = 1.0, dpc: Any = None
    ) -> None:
        calls.append((session, trial, (x0, y0, psi)))
        for i, r in enumerate(routes):
            if (r.session, r.trial) == (session, trial):
                routes[i] = dataclasses.replace(r, placed=(x0, y0, psi % 360.0), scale=scale)

    def unplace_trial(_store: Any, session: str, trial: int) -> None:
        calls.append((session, trial, None))
        for i, r in enumerate(routes):
            if (r.session, r.trial) == (session, trial):
                routes[i] = dataclasses.replace(r, placed=None)

    placement.trial_routes = trial_routes  # type: ignore[assignment]
    placement.place_trial = place_trial  # type: ignore[assignment]
    placement.unplace_trial = unplace_trial  # type: ignore[assignment]
    return calls


def bridge_class() -> Any:
    """The bridge to render with. Until the display-governor lane exposes ``player.display`` /
    ``switchSeq`` / ``reason`` and ``bridge.regions`` (contract of 2026-12-14, commit 54220fd), a
    stand-in adds exactly those keys from the PoseEstimate, so the QML can be reviewed and tested; once
    AppBridge has ``regions`` the real one is used."""
    from PySide6.QtCore import Property, Signal

    from deadbymapper.ui.bridge import AppBridge

    if hasattr(AppBridge, "regions"):
        return AppBridge

    class GovernedBridge(AppBridge):  # QA / tests only
        regionsChanged = Signal()

        def _player(self, snap: Any) -> dict[str, Any]:
            d = super()._player(snap)
            p = snap.match.pose
            if p is not None:
                d.update(display=str(p.display or ""), switchSeq=int(p.switch_seq), reason=str(p.reason or ""))
            return d

        def refresh(self) -> None:
            super().refresh()
            p = self._app.snapshot().match.pose
            regs = (
                [{"x": float(x), "y": float(y), "r": float(r), "w": float(w)} for x, y, r, w in p.regions]
                if p is not None and p.display == "area"
                else []
            )
            if regs != getattr(self, "_regions", []):
                self._regions = regs
                self.regionsChanged.emit()

        regions = Property("QVariantList", lambda self: getattr(self, "_regions", []), notify=regionsChanged)

    return GovernedBridge


def _build_app() -> Any:
    import deadbymapper.app as app_mod
    from deadbymapper.config.settings import Settings

    app_mod.App._build_live = lambda self: None  # type: ignore[method-assign]  # no real sensors in QA
    app = app_mod.App("live", Settings())
    app.start()
    return app


class Director:
    """Publishes the events of one scripted trial and freezes app-side views for the camera."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.t = app.clock.now_ns()
        self.map_id = "test_realm.test_arena"
        self._arena = app.registry.get(self.map_id)  # without the underlay the underlay scene adds
        self._learn: Any = None
        orig = app.learn_view
        app.learn_view = lambda: self._learn if self._learn is not None else orig()

    def now(self) -> int:
        self.t = max(self.t + 1_000_000, self.app.clock.now_ns())
        return self.t

    def pub(self, *events: Any) -> None:
        for e in events:
            self.app.bus.publish(e)
        time.sleep(0.08)

    # ---------------------------------------------------------------- trial states
    def loading(self) -> None:
        from deadbymapper.core.events import MapIdentified, MapSource, MatchState, MatchStateChanged

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.LOADING))
        self.pub(MapIdentified(ts_ns=self.now(), map_id=self.map_id, confidence=1.0, source=MapSource.DEMO))

    def nofix(self) -> None:
        from deadbymapper.core.events import (
            MatchState,
            MatchStateChanged,
            PoseEstimate,
            PoseStatus,
            Role,
        )

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(PoseEstimate(ts_ns=self.now(), status=PoseStatus.NO_FIX, relative=True, heading_deg=30.0))
        self.terror(tier=2, bpm=95.0)

    def estimate(self) -> None:
        """From the first generator the best placement is shown as an ESTIMATE: a wide halo, the
        generator marked through the same placement, alternatives as ghost rings."""
        from deadbymapper.core.events import (
            InteractionKind,
            MatchState,
            MatchStateChanged,
            PoseEstimate,
            PoseStatus,
            Role,
        )

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))  # a fresh trial: nothing found yet
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))

        def at(x: float, y: float, hd: float) -> None:
            self.pub(
                PoseEstimate(
                    ts_ns=self.now(),
                    status=PoseStatus.SEARCHING,
                    x=x,
                    y=y,
                    heading_deg=hd,
                    heading_sigma_deg=30.0,
                    sigma_m=22.0,
                    confidence=0.04,
                    psi_deg=0.0,
                    rel_xy=(x - 10.0, y - 60.0),  # the route frame is the map shifted by (-10, -60)
                    hypotheses=((x, y, 0.04), (72.0, 28.0, 0.09), (24.0, 76.0, 0.07)),
                )
            )

        at(38.0, 60.0, 90.0)
        self.interact(InteractionKind.GENERATOR, True)
        self.interact(InteractionKind.GENERATOR, False)
        at(50.0, 48.0, 40.0)

    def terror(self, tier: int, bpm: float, chase: bool = False) -> None:
        from deadbymapper.core.events import TerrorRadiusObserved

        self.pub(TerrorRadiusObserved(ts_ns=self.now(), tier=tier, bpm=bpm, in_chase=chase))

    def walk(self, pts: list[tuple[float, float]], status: Any = None, heading: float | None = None) -> None:
        """Locked poses along ``pts``. The route frame is the map shifted by (-10, -60) (psi 0), so
        discoveries logged in route coordinates land back on the map where they happened."""
        from deadbymapper.core.events import PoseEstimate, PoseStatus

        status = status or PoseStatus.LOCKED
        for i, (x, y) in enumerate(pts):
            nx, ny = pts[min(i + 1, len(pts) - 1)]
            hd = math.degrees(math.atan2(nx - x, -(ny - y))) % 360 if (nx, ny) != (x, y) else 0.0
            self.app.bus.publish(
                PoseEstimate(
                    ts_ns=self.now() + i * 300_000_000,
                    status=status,
                    x=x,
                    y=y,
                    heading_deg=heading if heading is not None and i == len(pts) - 1 else hd,
                    heading_sigma_deg=12.0,
                    sigma_m=1.6,
                    confidence=0.9,
                    psi_deg=0.0,
                    rel_xy=(x - 10.0, y - 60.0),
                )
            )
        self.t += len(pts) * 300_000_000
        time.sleep(0.15)

    def interact(self, kind: Any, active: bool) -> None:
        from deadbymapper.core.events import InteractionObserved

        self.pub(InteractionObserved(ts_ns=self.now(), kind=kind, active=active))

    def locked(self) -> None:
        from deadbymapper.core.events import (
            GenCounterObserved,
            InteractionKind,
            ObjectSighted,
            TrialCue,
            TrialCueObserved,
        )

        m = self.app.registry.get(self.map_id)
        g = m.generators
        # a chest on the way, then the generator at (42, 30) worked on until it pops
        self.walk([(20.0 + i * 1.2, 70.0 - i * 2.0) for i in range(8)])
        self.interact(InteractionKind.CHEST, True)
        self.interact(InteractionKind.CHEST, False)
        self.walk([(29.6 + i * 1.6, 56.0 - i * 3.25) for i in range(9)])
        self.interact(InteractionKind.GENERATOR, True)
        # one generator done, heard first (unconfirmed), then read from the HUD
        self.pub(TrialCueObserved(ts_ns=self.now(), cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
        self.pub(GenCounterObserved(ts_ns=self.now(), remaining=4))
        self.interact(InteractionKind.GENERATOR, False)
        # east: the exit gate at (95, 30) seen in passing (15 m straight ahead), then back to (60, 44)
        self.walk([(42.0 + i * 4.0, 30.0) for i in range(10)], heading=90.0)
        self.pub(ObjectSighted(ts_ns=self.now(), kind="exit_gate", bearing_deg=0.0, range_m=15.0, confidence=0.9))
        self.walk([(78.0 - i * 2.25, 30.0 + i * 1.75) for i in range(9)])
        self.interact(InteractionKind.GENERATOR, True)
        from deadbymapper.core.events import UserMarkGenerator

        if len(g) > 2:
            self.pub(UserMarkGenerator(ts_ns=self.now(), gen_id=g[0].id, state="completed"))
            self.pub(UserMarkGenerator(ts_ns=self.now(), gen_id=g[1].id, state="spawned"))
        self.terror(tier=1, bpm=70.0)

    def gates(self) -> None:
        from deadbymapper.core.events import TrialCue, TrialCueObserved

        self.walk([(50.0 + i * 1.4, 46.0 - i * 0.8) for i in range(16)])
        self.pub(TrialCueObserved(ts_ns=self.now(), cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
        self.t += 5_000_000_000
        self.pub(TrialCueObserved(ts_ns=self.now(), cue=TrialCue.EXIT_GATES_POWERED, source="hud"))
        self.terror(tier=3, bpm=125.0)

    def post(self) -> None:
        from deadbymapper.core.events import MatchState, MatchStateChanged, PlayerStatus, PlayerStatusObserved

        self.walk([(72.0 + i * 0.9, 34.0 - i * 1.3) for i in range(14)])
        self.pub(PlayerStatusObserved(ts_ns=self.now(), status=PlayerStatus.ESCAPED))
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.POST_MATCH))

    def learn_empty(self) -> None:
        from deadbymapper.core.events import MatchState, MatchStateChanged
        from deadbymapper.learning.view import LearnView

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))
        self._learn = LearnView(enabled=False)

    def learn(self) -> None:
        from deadbymapper.learning.view import LearnTopic, LearnView

        self._learn = LearnView(
            enabled=True,
            recording=True,
            session="2026-11-09_222643",
            recorded_min=18.4,
            media_gb=2.31,
            sessions_digested=4,
            sessions_pending=1,
            trials_learned=6,
            digest_state="waiting",
            digest_detail="",
            topics=(
                LearnTopic("gen_sounds", "Generator sounds", "14 examples from 4 trials", 0.72, 0.08),
                LearnTopic("heartbeat", "Heartbeat levels", "3 trials, 2 killers", 0.41, 0.05),
                LearnTopic("hud", "Your HUD layout", "Gen counter found at 100 % HUD scale", 0.88, 0.0),
                LearnTopic("maps", "Map names", "2 of 47 maps seen", 0.12, 0.02),
                LearnTopic("loading", "Loading screens", "6 seen", 0.55, -0.03),
            ),
            last_gain=("+2 generator sound examples", "Heartbeat: middle layer now recognised"),
        )

    def calibration(self, kind: str) -> None:
        from deadbymapper.app import CalibrationView

        views = {
            "placeholder": CalibrationView("placeholder", 0.044, 360 / 0.044, None, False, 0, "50", "87"),
            "learned": CalibrationView("learned", 0.0512, 360 / 0.0512, 0.14, False, 2, "50", "87"),
            "typed": CalibrationView("settings", 0.05, 7200.0, None, True, 0, "50", "87"),
        }
        self.app._calibration = views[kind]

    def window_mode(self) -> None:
        """The underlay trial, shown as a window: a generator worked on where the player stands."""
        from deadbymapper.core.events import InteractionKind, TrialCue, TrialCueObserved

        self.walk([(56.0 - i * 2.0, 26.0 + i * 0.5) for i in range(6)])
        self.interact(InteractionKind.GENERATOR, True)
        self.pub(TrialCueObserved(ts_ns=self.now(), cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
        self.interact(InteractionKind.GENERATOR, False)
        self.walk([(46.0 + i * 1.5, 28.5 + i * 2.0) for i in range(6)])

    def crumbs(self) -> None:
        """A map without a layout: breadcrumb view, with a generator worked on and a gate touched."""
        from deadbymapper.core.events import (
            InteractionKind,
            MatchState,
            MatchStateChanged,
            PoseEstimate,
            PoseStatus,
            Role,
            UserMapOverride,
        )

        stub = next(m.id for m in self.app.registry.available() if m.status == "stub")
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))  # a fresh trial: nothing found yet
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(UserMapOverride(ts_ns=self.now(), map_id=stub))

        def at(x: float, y: float, hd: float) -> None:
            self.pub(PoseEstimate(ts_ns=self.now(), status=PoseStatus.NO_MAP, x=x, y=y, heading_deg=hd, relative=True))

        at(-14.0, 10.0, 0.0)
        self.interact(InteractionKind.GENERATOR, True)
        self.interact(InteractionKind.GENERATOR, False)
        at(12.0, -18.0, 45.0)
        self.interact(InteractionKind.EXIT_GATE, True)
        self.interact(InteractionKind.EXIT_GATE, False)
        at(0.0, 0.0, 300.0)

    # ---------------------------------------------------------------- map detail + governed display
    def arena_trial(self) -> None:
        """A fresh trial on the plain Test Arena (no underlay): nothing found yet."""
        from deadbymapper.core.events import MatchState, MatchStateChanged, Role, UserMapOverride

        self.app.registry._maps[self.map_id] = self._arena
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(UserMapOverride(ts_ns=self.now(), map_id=self.map_id))

    def governed(
        self,
        display: str,
        x: float,
        y: float,
        *,
        regions: tuple[tuple[float, float, float, float], ...] = (),
        seq: int = 0,
        reason: str = "",
        locked: bool = False,
        heading: float = 60.0,
    ) -> None:
        from deadbymapper.core.events import PoseEstimate, PoseStatus

        self.pub(
            PoseEstimate(
                ts_ns=self.now(),
                status=PoseStatus.LOCKED if locked else PoseStatus.SEARCHING,
                x=x,
                y=y,
                heading_deg=heading,
                heading_sigma_deg=12.0 if locked else 30.0,
                sigma_m=1.6 if locked else 14.0,
                confidence=0.9 if locked else 0.2,
                psi_deg=0.0,
                rel_xy=(x - 10.0, y - 60.0),
                display=display,
                regions=regions,
                switch_seq=seq,
                reason=reason,
            )
        )

    def marks(self, map_id: str, display: str, spots: list[tuple[str, float, float]], **kw: Any) -> None:
        """A fresh trial on ``map_id``; at each spot the pose of the moment (``display``) and the player's
        key: ("generator" | "exit_gate" | "note", x, y). An exit gate is pressed five times, as the owner did."""
        from deadbymapper.core.events import MatchState, MatchStateChanged, Role, UserMapOverride, UserMark

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(UserMapOverride(ts_ns=self.now(), map_id=map_id))
        for kind, x, y in spots:
            self.governed(display, x, y, **kw)
            for _ in range(5 if kind == "exit_gate" else 1):
                self.app.bus.publish(UserMark(ts_ns=self.now(), kind=kind))
            time.sleep(0.05)

    def underlay(self) -> None:
        from deadbymapper.config.paths import overlays_dir
        from deadbymapper.core.events import (
            MatchState,
            MatchStateChanged,
            Role,
            UserMapOverride,
        )
        from deadbymapper.world.map_model import Overlay

        m = self.app.registry.get(self.map_id)
        img = overlays_dir() / "qa_reference.png"
        make_reference_image(img)
        w, h = m.width_m or 96.0, m.height_m or 96.0
        ov = Overlay(image=img.name, px_to_m=(w / 480, 0.0, 0.0, 0.0, h / 480, 0.0), opacity=0.85)
        self.app.registry._maps[self.map_id] = m.model_copy(update={"overlay": ov})
        self._learn = None
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(UserMapOverride(ts_ns=self.now(), map_id=self.map_id))
        self.walk([(40.0 + i, 40.0 + i * 0.5) for i in range(8)])


def _grab(qapp: Any, out: Path, scene: str, windows: tuple[str, ...]) -> list[Path]:
    from PySide6.QtQuick import QQuickWindow

    saved = []
    names = {PANE_TITLE: "pane", DASH_TITLE: "dashboard"}
    for win in qapp.topLevelWindows():
        name = names.get(win.title())
        if name in windows and isinstance(win, QQuickWindow) and win.isVisible():
            img = win.grabWindow()
            path = out / f"{scene}_{name}.png"
            img.save(str(path))
            saved.append(path)
    return saved


def composite(pane_png: Path, frame: Path, dest: Path, scale: float) -> None:
    """Pane over a game frame, top-right like on a 1080p screen (frame scaled to 1920x1080 x scale)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QImage, QPainter

    pane = QImage(str(pane_png))
    bg = QImage(str(frame)).convertToFormat(QImage.Format.Format_ARGB32)
    W, H = round(1920 * scale), round(1080 * scale)
    bg = bg.scaled(W, H, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    pane.setDevicePixelRatio(1.0)
    x, y = W - pane.width() - round(24 * scale), round(72 * scale)
    p = QPainter(bg)
    p.drawImage(QPoint(x, y), pane)
    p.end()
    m = round(40 * scale)
    bg.copy(x - m, max(0, y - m), pane.width() + m + round(24 * scale), pane.height() + 2 * m).save(str(dest))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", nargs="*", default=list(SCENES), choices=SCENES)
    ap.add_argument("--frames", nargs="*", type=Path, default=[], help="game screenshots for see-through composites")
    ap.add_argument("--opacity", type=float, default=None, help="override settings.ui.pane_opacity")
    ap.add_argument("--pane-size", type=int, default=None, help="override settings.ui.pane_size (270 ... 630)")
    args = ap.parse_args(argv)
    _env()

    from PySide6.QtCore import Qt, QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickWindow

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.theme import theme

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QQuickWindow.setTextRenderType(QQuickWindow.TextRenderType.NativeTextRendering)
    qapp = QGuiApplication.instance() or QGuiApplication(sys.argv)
    install_fake_placement(scripted_routes(time.time()))
    app = _build_app()
    director = Director(app)
    bridge = bridge_class()(app)
    if args.opacity is not None:
        bridge.setPaneOpacity(args.opacity)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    if not engine.rootObjects():
        print("\n".join(warnings), file=sys.stderr)
        return 1
    from deadbymapper.ui.pane_window import install_pane_window

    pane_ctl = install_pane_window(qapp, bridge, app.settings.ui)
    if args.pane_size is not None:
        bridge.setPaneSize(args.pane_size)  # the overlay takes it at once (pane_window.resize)

    def pump(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            qapp.processEvents()
            bridge.refresh()
            time.sleep(1 / 60)

    args.out.mkdir(parents=True, exist_ok=True)
    scale = float(os.environ.get("QT_SCALE_FACTOR", "1") or 1)

    def page(name: str) -> Callable[[], None]:
        def go() -> None:
            for win in qapp.topLevelWindows():
                if win.title() == DASH_TITLE:
                    win.setProperty("page", name)

        return go

    def route(key: str) -> Callable[[], None]:
        from PySide6.QtCore import QObject

        def go() -> None:
            page("routes")()
            pump(0.4)  # the page asks for the routes as it opens (off the Qt thread)
            for win in qapp.topLevelWindows():
                if win.title() == DASH_TITLE:
                    rp = win.findChild(QObject, "routesPage")
                    if rp is not None:
                        rp.setProperty("selKey", key)

        return go

    def calib(kind: str) -> Callable[[], None]:
        def go() -> None:
            director.calibration(kind)
            page("calibrate")()

        return go

    def window_mode() -> None:
        bridge.setPaneWindow("window")
        bridge.setPaneMode("on")
        if pane_ctl is not None:
            pane_ctl.pane.resize(570, 678)  # k = 1.5: the chrome re-lays out, the map fills the rest
        director.window_mode()

    def crumbs() -> None:
        bridge.setPaneWindow("overlay")
        bridge.setPaneMode("auto")
        director.crumbs()

    def detail(callouts: str, tiles: bool) -> Callable[[], None]:
        def go() -> None:
            bridge.setPaneWindow("overlay")
            bridge.setPaneMode("auto")
            bridge.setMapCallouts(callouts)
            bridge.setMapTiles(tiles)
            director.arena_trial()
            director.walk([(20.0 + i * 1.5, 70.0 - i * 2.0) for i in range(10)])

        return go

    def gov(display: str, **kw: Any) -> Callable[[], None]:
        def go() -> None:
            bridge.setMapCallouts(kw.pop("callouts", "clock"))
            bridge.setMapTiles(True)
            director.governed(display, **kw)

        return go

    def switch_mid() -> None:
        bridge.setMapCallouts("clock")
        director.governed("dot", 28.0, 66.0, seq=4, heading=30.0)
        pump(1.0)
        director.governed("dot", 74.0, 24.0, seq=5, heading=200.0)  # another placement: cross-fade

    def window_area() -> None:
        bridge.setPaneWindow("window")
        bridge.setPaneMode("on")
        bridge.setMapCallouts("zones")
        if pane_ctl is not None:
            pane_ctl.pane.resize(570, 678)
        director.governed("area", 40.0, 62.0, regions=((40.0, 62.0, 10.0, 0.5), (78.0, 22.0, 14.0, 0.3)))

    def marks(map_id: str, display: str, spots: list[tuple[str, float, float]], **kw: Any) -> Callable[[], None]:
        def go() -> None:
            bridge.setPaneWindow("overlay")
            bridge.setPaneMode("auto")
            bridge.setMapCallouts("clock")
            director.marks(map_id, display, spots, **kw)

        return go

    def routes_detail() -> None:
        from deadbymapper.core.events import MatchState, MatchStateChanged

        bridge.setPaneWindow("overlay")
        bridge.setPaneMode("auto")
        bridge.setMapCallouts("clock")
        director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.MENU))  # the dashboard is back
        route("2026-11-09_224000#1")()

    def maps_sel(map_id: str) -> Callable[[], None]:
        def go() -> None:
            page("maps")()
            for win in qapp.topLevelWindows():
                if win.title() == DASH_TITLE:
                    win.setProperty("mapSel", map_id)

        return go

    def live_min() -> None:
        """The narrowest, shortest dashboard (960 x 680): every pane switch still fits."""
        page("live")()
        for win in qapp.topLevelWindows():
            if win.title() == DASH_TITLE:
                win.resize(960, 680)

    two = ((30.0, 66.0, 9.0, 0.45), (74.0, 26.0, 12.0, 0.3))
    three = ((30.0, 66.0, 9.0, 0.4), (74.0, 26.0, 12.0, 0.25), (62.0, 80.0, 22.0, 0.12))
    steps: dict[str, tuple[Callable[[], None], tuple[str, ...]]] = {
        "loading": (director.loading, ("pane",)),
        "nofix": (director.nofix, ("pane",)),
        "estimate": (director.estimate, ("pane",)),
        "locked": (director.locked, ("pane",)),
        "gates": (director.gates, ("pane",)),
        "post": (director.post, ("pane", "dashboard")),
        "learn_empty": (director.learn_empty, ("dashboard",)),
        "learn": (director.learn, ("dashboard",)),
        "live": (page("live"), ("dashboard",)),
        "routes_waiting": (route("2026-11-10_221500#0"), ("dashboard",)),
        "routes_suggested": (route("2026-11-10_213000#0"), ("dashboard",)),
        "routes_placed": (route("2026-11-09_224000#1"), ("dashboard",)),
        "learning": (page("learning"), ("dashboard",)),
        "calibrate": (calib("placeholder"), ("dashboard",)),
        "calibrate_learned": (calib("learned"), ("dashboard",)),
        "calibrate_typed": (calib("typed"), ("dashboard",)),
        "maps": (page("maps"), ("dashboard",)),
        "underlay": (lambda: (page("live")(), director.underlay()), ("pane",)),
        "window": (window_mode, ("pane",)),
        "crumbs": (crumbs, ("pane",)),
        "detail_clock": (detail("clock", True), ("pane",)),
        "detail_zones": (detail("zones", True), ("pane",)),
        "detail_off": (detail("off", False), ("pane",)),
        "dot": (gov("dot", x=36.0, y=60.0), ("pane",)),
        "none": (gov("none", x=36.0, y=60.0, reason="waiting for a generator"), ("pane",)),
        "area1": (gov("area", x=34.0, y=64.0, regions=((34.0, 64.0, 11.0, 0.6),), reason="rough area"), ("pane",)),
        "area2": (gov("area", x=30.0, y=66.0, regions=two, reason="two places look alike"), ("pane",)),
        "area3": (gov("area", x=30.0, y=66.0, regions=three, reason="", callouts="zones"), ("pane",)),
        "switch_mid": (switch_mid, ("pane",)),
        "switch_after": (lambda: None, ("pane",)),
        "window_area": (window_area, ("pane",)),
        "area_marks": (
            marks(
                THOMPSON,
                "area",
                [
                    ("generator", 30.0, 90.0),
                    ("generator", 52.0, 60.0),
                    ("generator", 88.0, 96.0),
                    ("exit_gate", 70.0, 16.0),
                ],
                regions=((70.0, 20.0, 14.0, 0.5), (36.0, 70.0, 18.0, 0.3)),
                reason="not sure yet",
            ),
            ("pane",),
        ),
        "area_tally": (lambda: None, ("pane",)),
        "dot_marks": (
            marks(ARENA, "dot", [("generator", 42.0, 30.0), ("exit_gate", 92.0, 30.0)], locked=True, heading=90.0),
            ("pane",),
        ),
        "routes_detail": (routes_detail, ("dashboard",)),
        "maps_arena": (maps_sel(ARENA), ("dashboard",)),
        # a real outline-only map with the layout diagram's (unverified) buildings: reference styling
        "maps_partial": (maps_sel("crotus_prenn_asylum.father_campbells_chapel"), ("dashboard",)),
        "live_min": (live_min, ("dashboard",)),
    }
    delays = {"switch_mid": 0.18, "area_marks": 0.6, "area_tally": 2.0, "dot_marks": 0.6}
    try:
        for name in SCENES:  # fixed order: the scenes are one trial's timeline
            step, wins = steps[name]
            step()
            pump(delays.get(name, 1.2))
            if name not in args.scenes:
                continue
            for path in _grab(qapp, args.out, name, wins):
                print(path)
                if path.name.endswith("_pane.png"):
                    for k, frame in enumerate(args.frames):
                        dest = args.out / f"composite_{name}_{k}.png"
                        composite(path, frame, dest, scale)
                        print(dest)
    finally:
        pane_ctl = None  # release the controller before the engine
        del engine
        bridge.deleteLater()
        app.stop()
    if warnings:
        print("QML warnings:\n" + "\n".join(warnings), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
