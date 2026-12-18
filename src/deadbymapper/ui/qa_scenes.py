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
    "locked_zoom",  # the same lock held 3 s: the pane has zoomed in on the player (ui.lock_zoom)
    "locked_hint",  # zoomed, walked to the corner farthest from the next generator: the edge hint points to it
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
    # what the player did at places (m12/places-ui): pallets dropped, vault spots (window or pallet), the
    # basement area - under a lock, under an estimate (dimmed), under an area display (not drawn, the pallets
    # counted in the footer), in the breadcrumb view, and on the Routes page's watched route + timeline
    "places",
    "places_estimate",
    "places_area",
    "places_crumbs",
    "routes_places",
    # the 3-D map (m14/ui, docs/UI_DESIGN.md "3-D map"): the pane under a lock with the finds as models, under an
    # estimate, under an area (soft ground patches, no dot, no models through it), synthetic observed walls at
    # map position (dot) and in the "around you" inset (area); the Maps page in 3-D on an outline map, the Test
    # Arena and a two-floor map
    "places_3d",
    "walls_3d",
    "places_3d_estimate",
    "area_3d",
    "walls_inset",
    "maps_3d",
    "maps_3d_arena",
    "maps_3d_midwich",
    # 2-D and 3-D side by side (docs/UI_DESIGN.md "3-D map"): the same moment in both views - the Test Arena locked
    # (lock zoom off, then on), The Thompson House under an area, Midwich (two floors) under an area; the Maps page
    # on the three maps (the model opens turned a third round), and the Test Arena's model dragged back to north-up
    "cmp_arena_2d",
    "cmp_arena_3d",
    "cmp_arena_zoom_2d",
    "cmp_arena_zoom_3d",
    "cmp_thompson_2d",
    "cmp_thompson_3d",
    "cmp_midwich_2d",
    "cmp_midwich_3d",
    "cmp_maps_arena_2d",
    "cmp_maps_arena_3d",
    "cmp_maps_thompson_2d",
    "cmp_maps_thompson_3d",
    "cmp_maps_midwich_2d",
    "cmp_maps_midwich_3d",
    "cmp_maps_arena_north",
    "around_start",  # "around you": a trial's first second, no pose yet - the dot, the map as an inset
    "around_2d",  # three generators along a 150 m walk, a gate seen, pallets: a pointer, fading, soft bases
    "around_3d",
    "around_area_3d",  # the same while the map shows a rough area (the inset's caption)
    "around_hook_2d",  # after a hook: a new segment, the earlier finds only counted
    "around_footer",  # after a hook with a heartbeat at 360 px: one line, the urgent hint wins
    "around_relink_2d",  # the first segment recognised again after the hook: its trail and finds come back
    "around_relink_3d",
    "around_review_2d",  # escaped after a hook: the whole trial's own route, broken at the hook, start and end
    "around_review_3d",
    "routes_sights",  # Routes: "Help it learn this map" collapsed above the playback (drawn pictures, never a game's)
    "routes_sights_open",  # ... opened: the picture's place, the four answers, the map beside it
    "routes_sights_answered",  # ... paged back to an answered picture: "You said ...", the answer checked, Take back
    "learning_sights",  # the Learning page's line: how many building pictures were confirmed, on how many maps
)
ARENA = "test_realm.test_arena"
THOMPSON = "coldwind_farm.thompson_house"  # a real outline-only map: no generator / gate spots
MIDWICH = "silent_hill.midwich_elementary_school"  # two floors in one frame: an area at most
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


PLACES_SID = "2026-12-15_201500"  # the watched trial of the routes_places scene (written into the QA user folder)
PLACES_START_NS = 5_000_000_000_000
PLACES_DUR_S = 74.0


def write_places_trial(knowledge: Any, recordings: Path) -> Any:
    """A learned trial to watch back on the Routes page, written into the THROW-AWAY QA folders: a walked
    track (up, right, down, left back to the start), its timeline, and a session events file holding the
    player's place acts (two pallet drops, a vault back over the first pallet, four other vaults, the basement).
    Returns its TrialRoute for the fake placement backend. Everything is synthesised; no video."""
    import json

    import numpy as np

    from deadbymapper.learning.placement import RouteStop, TrialRoute
    from deadbymapper.localization.track import K_CONTROL, K_FWD, TrackSamples

    t_ms = np.arange(0, int(PLACES_DUR_S * 1000) + 1, 50, dtype=np.int64)
    turns = ((16_000, 900), (36_000, 900), (52_000, 900))  # (ms, counts): 90 degrees right at 0.1 deg/count
    yaw = np.zeros(len(t_ms), dtype=np.int64)
    for at_ms, counts in turns:
        yaw += np.clip((t_ms - at_ms) * counts // 1000, 0, counts)
    keys = np.full(len(t_ms), K_CONTROL | K_FWD, dtype=np.int64)
    start, end = PLACES_START_NS, PLACES_START_NS + int(PLACES_DUR_S * 1e9)
    knowledge.write_evidence(
        "trial_tracks",
        PLACES_SID,
        3,
        [
            {
                "kind": "track",
                "trial": 0,
                "map_id": ARENA,
                "start_ns": start,
                "end_ns": end,
                "duration_s": PLACES_DUR_S,
                "hz": 20.0,
                "samples": TrackSamples(t_ms, yaw, keys).to_json(),
                "stops": [{"t0_s": 26.0, "t1_s": 26.5, "what": "generator", "conf": 0.9}],
                "statuses": [{"t_s": 1.0, "status": "healthy"}],
                "settings": "",
                "dpc_used": 0.1,
                "dpc_source": "learned",
            }
        ],
    )
    knowledge.write_evidence(
        "trial_timeline",
        PLACES_SID,
        3,
        [
            {"kind": "state", "t_ns": start - 20_000_000_000, "state": "loading", "conf": 0.9},
            {"kind": "state", "t_ns": start, "state": "in_match", "conf": 0.9},
            {"kind": "state", "t_ns": end - 1_000_000_000, "state": "post_match", "conf": 0.9},
        ],
    )
    d = recordings / PLACES_SID
    d.mkdir(parents=True, exist_ok=True)
    acts = [
        (1.0, "pallet_dropped", "stun"),
        (72.0, "vaulted", ""),  # back at the first pallet: a visit to it, not a vault spot
        (12.0, "vaulted", "fast"),
        (22.0, "vaulted", ""),
        (30.0, "pallet_dropped", ""),
        (41.0, "vaulted", ""),
        (47.5, "basement_exit", ""),
        (58.0, "vaulted", ""),
    ]
    with (d / "events.jsonl").open("w", encoding="utf-8") as fh:
        for act_s, kind, detail in acts:
            act = start + int(act_s * 1e9)
            fh.write(
                json.dumps(
                    {"type": "PlaceObserved", "ts_ns": act + 900_000_000, "kind": kind, "act_ns": act, "detail": detail}
                )
                + "\n"
            )
    return TrialRoute(
        session=PLACES_SID,
        trial=0,
        map_id=ARENA,
        started_unix=time.time() - 300,
        duration_s=PLACES_DUR_S,
        length_m=150.0,
        route=((0.0, 0.0), (0.0, -36.0), (40.0, -36.0)),
        stops=(RouteStop(0.0, -20.0, "generator", 26.0),),
        placed=(22.0, 80.0, 0.0),
    )


def draw_sight(k: int, w: int = 640, h: int = 360) -> Any:
    """A DRAWN stand-in for a kept trial picture (vector shapes only; never game art): a sky, the ground, and by turns a
    big house, a small shed, trees or nothing - so a render shows what the card looks like with a picture in it."""
    import cv2
    import numpy as np

    img = np.zeros((h, w, 3), np.uint8)
    horizon = int(h * (0.52 + 0.04 * math.sin(k)))
    for y in range(horizon):
        img[y, :] = (70 + y * 50 // max(1, horizon), 58 + y * 30 // max(1, horizon), 48)
    img[horizon:, :] = (40, 62, 52)
    kind = k % 4
    cx = int(w * (0.3 + 0.4 * ((k * 37) % 10) / 10))
    if kind == 0:  # a big house with a roof and windows
        x0, x1, top = cx - 150, cx + 150, horizon - 120
        cv2.rectangle(img, (x0, top), (x1, horizon + 10), (92, 96, 104), -1)
        cv2.fillPoly(img, [np.array([[x0 - 14, top], [cx, top - 70], [x1 + 14, top]], np.int32)], (60, 58, 66))
        for i in range(5):
            wx = x0 + 22 + i * 56
            cv2.rectangle(img, (wx, top + 26), (wx + 26, top + 62), (40, 120, 150), -1)
    elif kind == 1:  # a small shed
        cv2.rectangle(img, (cx - 46, horizon - 64), (cx + 46, horizon + 6), (70, 84, 96), -1)
        cv2.rectangle(img, (cx - 12, horizon - 40), (cx + 12, horizon + 6), (36, 40, 46), -1)
    elif kind == 2:  # trees
        for i in range(6):
            tx = int(w * (0.1 + 0.15 * i)) + (k * 13) % 30
            cv2.fillPoly(img, [np.array([[tx - 26, horizon + 8], [tx, horizon - 110 - 12 * (i % 3)],
                                         [tx + 26, horizon + 8]], np.int32)], (38, 82, 46))  # fmt: skip
    cv2.rectangle(img, (w // 2 - 12, h - 120), (w // 2 + 12, h - 30), (30, 30, 34), -1)  # the own character, a block
    return img


def write_sight_pictures(knowledge: Any, session: str, start_ns: int, dur_s: float, map_id: str) -> int:
    """Kept pictures for one trial in the QA user folder, as ``trial_pictures`` writes them: one every 2 s, drawn."""
    import zipfile

    import cv2

    from deadbymapper.learning.learners import trial_pictures as tp

    path = knowledge.evidence_dir(tp.NAME, session) / "trial_00.zip"
    n = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for k, t in enumerate(range(2, int(dur_s) - 4, 2)):
            ok, buf = cv2.imencode(".webp", draw_sight(k), [cv2.IMWRITE_WEBP_QUALITY, 80])
            if ok:
                z.writestr(f"{t * 1000:08d}.webp", buf.tobytes())
                n += 1
    item = {"kind": "pictures", "trial": 0, "map_id": map_id, "start_ns": start_ns, "hfov": 87.0, "n": n,
            "bytes": path.stat().st_size, "file": path.name}  # fmt: skip
    knowledge.write_evidence(tp.NAME, session, 1, [item])
    return n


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

    def reject_trial(_store: Any, session: str, trial: int, on: bool = True) -> None:
        for i, r in enumerate(routes):
            if (r.session, r.trial) == (session, trial):
                routes[i] = dataclasses.replace(r, rejected=on)

    placement.reject_trial = reject_trial  # type: ignore[assignment]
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

    # ---------------------------------------------------------------- what the player did at places (m12)
    def places(
        self,
        map_id: str,
        route: list[tuple[float, float]],
        acts: dict[int, str],
        *,
        display: str = "dot",
        locked: bool = True,
        regions: tuple[tuple[float, float, float, float], ...] = (),
        reason: str = "",
        relative: bool = False,
    ) -> None:
        """A fresh trial on ``map_id``: the player walks ``route`` (map metres; the route frame is the map
        shifted by (-10, -60)) under the pose of ``display`` and, at the route points named in ``acts``, drops a
        pallet / vaults / comes up from the basement (``PlaceObserved``, published ~1 s after the act, as the
        detector does). ``relative``: a map without a layout (breadcrumb, route coordinates)."""
        from deadbymapper.core.events import (
            MatchState,
            MatchStateChanged,
            PlaceObserved,
            PoseEstimate,
            PoseStatus,
            Role,
            UserMapOverride,
        )

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))  # a fresh trial: nothing found yet
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.LOADING))
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(UserMapOverride(ts_ns=self.now(), map_id=map_id))
        stamps: list[int] = []
        for i, (x, y) in enumerate(route):
            nx, ny = route[min(i + 1, len(route) - 1)]
            hd = math.degrees(math.atan2(nx - x, -(ny - y))) % 360 if (nx, ny) != (x, y) else 0.0
            ts = self.now() + 300_000_000
            self.t = ts
            stamps.append(ts)
            if relative:
                pose = PoseEstimate(ts_ns=ts, status=PoseStatus.NO_MAP, x=x, y=y, heading_deg=hd, relative=True)
            else:
                pose = PoseEstimate(
                    ts_ns=ts,
                    status=PoseStatus.LOCKED if locked else PoseStatus.SEARCHING,
                    x=x,
                    y=y,
                    heading_deg=hd,
                    heading_sigma_deg=12.0 if locked else 30.0,
                    sigma_m=1.6 if locked else 12.0,
                    confidence=0.9 if locked else 0.2,
                    psi_deg=0.0,
                    rel_xy=(x - 10.0, y - 60.0),
                    display=display,
                    regions=regions,
                    reason=reason,
                )
            self.app.bus.publish(pose)
            for j, kind in acts.items():
                if j == i - 3:  # the detector reports ~1 s after the act (three route points later)
                    self.app.bus.publish(PlaceObserved(ts_ns=ts, kind=kind, act_ns=stamps[j], source="qa"))
        time.sleep(0.3)

    def around(
        self,
        map_id: str,
        *,
        hook: bool = False,
        area: bool = False,
        walk: bool = True,
        relink: bool = False,
        escape: bool = False,
        heartbeat: bool = False,
    ) -> None:
        """A fresh trial for the "around you" view: route-frame poses only (relative, NO FIX) or an AREA pose;
        generators worked on along a winding 150 m walk, an exit gate stood at, a pallet dropped; ``hook``: then
        carried and hooked, unhooked, a little walk and one generator; ``relink``: the place of the first segment is
        recognised again (turn 30 deg, the old trail comes back beside the player); ``escape``: then the player
        escapes (the review); ``heartbeat``: the killer's heartbeat at the end."""
        from deadbymapper.core.events import (
            CheckpointObserved,
            MatchState,
            MatchStateChanged,
            PlaceObserved,
            PlayerStatus,
            PlayerStatusObserved,
            PoseEstimate,
            PoseStatus,
            Role,
            UserMapOverride,
        )

        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.MENU))
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.LOADING))
        self.pub(MatchStateChanged(ts_ns=self.now(), state=MatchState.IN_MATCH, role=Role.SURVIVOR))
        self.pub(UserMapOverride(ts_ns=self.now(), map_id=map_id))
        if not walk:
            return
        pts = [(0.0, 0.0)]
        hd = 0.0
        for i in range(300):  # 0.5 m steps, a slow turn and a wiggle
            hd += 2.4 if i < 120 else (-3.0 if i < 200 else 1.5)
            r = math.radians(hd)
            pts.append((pts[-1][0] + 0.5 * math.sin(r), pts[-1][1] - 0.5 * math.cos(r)))
        events = {
            20: ("cp", "generator"),
            110: ("cp", "generator"),
            170: ("place", "pallet_dropped"),
            215: ("cp", "exit_gate"),
            280: ("cp", "generator"),
        }

        def pose(ts: int, x: float, y: float, h: float) -> Any:
            if area:
                return PoseEstimate(
                    ts_ns=ts,
                    status=PoseStatus.SEARCHING,
                    x=x + 40.0,
                    y=y + 60.0,
                    heading_deg=h,
                    heading_sigma_deg=30.0,
                    sigma_m=14.0,
                    confidence=0.2,
                    psi_deg=0.0,
                    rel_xy=(x, y),
                    display="area",
                    regions=((x + 40.0, y + 60.0, 16.0, 0.5), (x + 70.0, y + 30.0, 12.0, 0.25)),
                )
            return PoseEstimate(ts_ns=ts, status=PoseStatus.NO_FIX, x=x, y=y, heading_deg=h, relative=True)

        for i, (x, y) in enumerate(pts):
            nx, ny = pts[min(i + 1, len(pts) - 1)]
            h = math.degrees(math.atan2(nx - x, -(ny - y))) % 360
            ts = self.now() + 120_000_000
            self.t = ts
            self.app.bus.publish(pose(ts, x, y, h))
            ev = events.get(i)
            if ev and ev[0] == "cp":
                self.app.bus.publish(CheckpointObserved(ts_ns=ts + 1, kind=ev[1], source="label", confidence=0.9))
            elif ev:
                self.app.bus.publish(PlaceObserved(ts_ns=ts + 1, kind=ev[1], act_ns=ts, source="qa"))
            if i % 50 == 0:
                time.sleep(0.02)
        if hook:
            for st in (PlayerStatus.DOWNED, PlayerStatus.CARRIED, PlayerStatus.HOOKED, PlayerStatus.INJURED):
                self.pub(PlayerStatusObserved(ts_ns=self.now(), status=st))
            x, y = pts[-1]
            for i in range(40):
                ts = self.now() + 120_000_000
                self.t = ts
                self.app.bus.publish(pose(ts, x - 0.5 * i, y + 0.2 * i, 250.0))
                if i == 10:
                    self.app.bus.publish(CheckpointObserved(ts_ns=ts + 1, kind="generator", source="label"))
        time.sleep(0.3)
        if relink:
            from deadbymapper.world.match_model import link_apply

            snap = self.app.model.snapshot()
            q = snap.seg_trail[-1]
            p_old = pts[150]
            target = (q[0] + 9.0, q[1] - 7.0)
            turned = link_apply((30.0, 0.0, 0.0), p_old[0], p_old[1])
            self.app.model.relink(0, snap.segment, 30.0, (target[0] - turned[0], target[1] - turned[1]), 4.0)
            time.sleep(0.2)
        if heartbeat:
            self.terror(2, 110.0)
        if escape:
            self.pub(PlayerStatusObserved(ts_ns=self.now(), status=PlayerStatus.ESCAPED))
        time.sleep(0.2)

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


def _fresh_grab(qapp: Any, win: Any) -> Any:
    """The window as the scene is NOW: the software scene graph repaints only what changed and its grab returns
    that backing store, so a shape once drawn past its clip stayed in the PNG scenes later. A 1 px resize round
    trip gives a new, cleared backing store and a full repaint."""
    w0, h0 = win.width(), win.height()
    win.resize(w0 + 1, h0)
    qapp.processEvents()
    win.resize(w0, h0)
    for _ in range(3):
        qapp.processEvents()
    return win.grabWindow()


def around_bleed(qapp: Any) -> int | None:
    """Pixels the "around you" view changes OUTSIDE its own canvas on the pane (header, footer, borders, corners):
    the pane grabbed with and without the view, compared outside the canvas rectangle (+1 device px). None when
    the view is not on the pane. The view cuts its own geometry; this proves it at the scale it runs at."""
    from PySide6.QtCore import QObject, QPointF
    from PySide6.QtQuick import QQuickItem, QQuickWindow

    win = next((w for w in qapp.topLevelWindows() if w.title() == PANE_TITLE and isinstance(w, QQuickWindow)), None)
    av = win.findChild(QObject, "aroundView") if win is not None else None
    if not isinstance(av, QQuickItem) or not av.isVisible():
        return None
    # with, without, without, with: what changes between two grabs of the SAME state is an animation (the busy
    # pip's pulse) and is left out
    with_view = _fresh_grab(qapp, win)
    av.setProperty("qaHide", True)
    without = _fresh_grab(qapp, win)
    without2 = _fresh_grab(qapp, win)
    av.setProperty("qaHide", False)
    with2 = _fresh_grab(qapp, win)
    qapp.processEvents()
    dpr = win.devicePixelRatio()
    tl = av.mapToScene(QPointF(0, 0))
    x0, y0 = int(tl.x() * dpr) - 1, int(tl.y() * dpr) - 1
    x1, y1 = int((tl.x() + av.width()) * dpr) + 1, int((tl.y() + av.height()) * dpr) + 1
    import numpy as np

    def arr(img: Any) -> Any:
        img = img.convertToFormat(img.Format.Format_ARGB32)
        raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.sizeInBytes())
        rows = raw.reshape(img.height(), img.bytesPerLine())[:, : 4 * img.width()]
        return rows.reshape(img.height(), img.width(), 4).copy()  # a copy: the converted image dies with this call

    a, b, a2, b2 = arr(with_view), arr(without), arr(with2), arr(without2)
    h = min(m.shape[0] for m in (a, b, a2, b2))
    w = min(m.shape[1] for m in (a, b, a2, b2))

    def ne(p: Any, q: Any) -> Any:
        return np.any(p[:h, :w] != q[:h, :w], axis=2)

    moving = ne(a, a2) | ne(b, b2)
    if moving.any():  # widen by a few px: an animation's edge may be still in one pair and not in the other
        ys, xs = np.nonzero(moving)
        for yy, xx in zip(ys.tolist(), xs.tolist(), strict=True):
            moving[max(0, yy - 4) : yy + 5, max(0, xx - 4) : xx + 5] = True
    diff = ne(a, b) & ~moving
    diff[max(0, y0) : max(0, y1 + 1), max(0, x0) : max(0, x1 + 1)] = False
    if diff.any() and os.environ.get("DBM_QA_BLEED_DEBUG"):
        ys, xs = np.nonzero(diff)
        print(
            "bleed px (x, y) e.g.", list(zip(xs[:12].tolist(), ys[:12].tolist(), strict=True)), "rect", (x0, y0, x1, y1)
        )
    return int(diff.sum())


def _grab(qapp: Any, out: Path, scene: str, windows: tuple[str, ...]) -> list[Path]:
    from PySide6.QtQuick import QQuickWindow

    saved = []
    names = {PANE_TITLE: "pane", DASH_TITLE: "dashboard"}
    for win in qapp.topLevelWindows():
        name = names.get(win.title())
        if name in windows and isinstance(win, QQuickWindow) and win.isVisible():
            img = _fresh_grab(qapp, win)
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
    ap.add_argument("--dash-size", default=None, help="the dashboard's size, WxH (e.g. 960x680)")
    ap.add_argument(
        "--around-bleed", action="store_true", help="fail (exit 3) when the around-you view draws outside its canvas"
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="run only the steps of the scenes asked for (self-contained scenes, e.g. cmp_*), not the whole timeline",
    )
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
    fake_routes = scripted_routes(time.time())
    install_fake_placement(fake_routes)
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
    bridge.install_frame_provider(engine)  # as the app does (qt_app.py): playback frames, the scan, kept pictures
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

    def locked_hint() -> None:
        nxt = next((g for g in bridge.gens if g.get("rank") == 1), None)
        if nxt is None:
            return
        cx = 8.0 if nxt["x"] > 48 else 88.0
        cy = 8.0 if nxt["y"] > 48 else 88.0
        x0, y0 = 60.0, 44.0
        director.walk([(x0 + (cx - x0) * i / 12, y0 + (cy - y0) * i / 12) for i in range(13)])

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

    # a loop through the arena: 2 m steps, out east along the south, north, back west along the north
    loop = [(14.0 + 2.0 * i, 78.0) for i in range(30)]
    loop += [(72.0, 78.0 - 2.0 * i) for i in range(1, 26)]
    loop += [(72.0 - 2.0 * i, 28.0) for i in range(1, 22)]
    loop += [(30.0, 28.0 + 2.0 * i) for i in range(1, 8)]
    loop_acts = {
        6: "pallet_dropped",
        12: "vaulted",
        17: "vaulted",
        22: "vaulted",
        27: "vaulted",
        33: "vaulted",
        38: "pallet_dropped",
        44: "vaulted",
        49: "vaulted",
        52: "basement_exit",
        58: "vaulted",
        63: "vaulted",
        66: "pallet_dropped",
        70: "vaulted",
        74: "vaulted",
        77: "vaulted",
    }

    def places(map_id: str, **kw: Any) -> Callable[[], None]:
        def go() -> None:
            bridge.setPaneWindow("overlay")
            bridge.setPaneMode("auto")
            bridge.setMapCallouts("clock")
            bridge.setMapTiles(True)
            director.places(map_id, loop, loop_acts, **kw)

        return go

    def places_crumbs() -> None:
        stub = next(m.id for m in app.registry.available() if m.status == "stub")
        crumb_route = [(-20.0 + 1.5 * i, 14.0 - 0.6 * i) for i in range(24)] + [
            (16.0, 0.0 - 1.5 * i) for i in range(1, 8)
        ]
        director.places(
            stub, crumb_route, {4: "pallet_dropped", 12: "vaulted", 18: "basement_exit", 26: "vaulted"}, relative=True
        )

    def view3d(step: Callable[[], None]) -> Callable[[], None]:
        def go() -> None:
            bridge.setMapView("3d")
            step()

        return go

    def synthetic_walls(seq: int, around: tuple[float, float] = (30.0, 42.0)) -> Any:
        """Walls as the depth lane would report them (ROUTE frame = map - (10, 60) in these scenes): a corner
        north-east of the player, a long wall to the west and a short one being confirmed (low confidence)."""
        from deadbymapper.ui.map3d.live import ObservedMap, ObservedWall

        ax, ay = around

        def r(pts: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
            return tuple((ax + x - 10.0, ay + y - 60.0) for x, y in pts)

        walls = (
            ObservedWall(r([(3.0, -8.0), (9.0, -8.0), (9.0, -2.0)]), 0.9),
            ObservedWall(r([(-6.0, -9.0), (-6.0, 5.0)]), 0.75, 2.6),
            ObservedWall(r([(2.0, 4.0), (6.0, 6.0)]), 0.35),
        )
        cells = tuple((ax + x - 10.0, ay + y - 60.0, c) for x, y, c in ((-2.0, -5.0, 0.8), (-1.0, -5.0, 0.6)))
        return ObservedMap(seq=seq, walls=walls, cells=cells, cell_m=1.0)

    def walls_3d() -> None:
        bridge.set_observed(synthetic_walls(1))

    def walls_inset() -> None:
        bridge.setMapView("3d")
        director.places(ARENA, loop, loop_acts, display="area", regions=((32.0, 44.0, 12.0, 0.6),), reason="rough")
        bridge.set_observed(synthetic_walls(2))

    def area_3d() -> None:
        bridge.set_observed(None)
        director.places(
            THOMPSON, loop, loop_acts, display="area", locked=False, regions=((60.0, 40.0, 14.0, 0.5),), reason="?"
        )

    def maps_3d(map_id: str) -> Callable[[], None]:
        def go() -> None:
            from deadbymapper.core.events import MatchState, MatchStateChanged

            bridge.set_observed(None)
            director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.MENU))
            bridge.setMapView("3d")
            maps_sel(map_id)()

        return go

    def cmp_arena(view: str, zoom: bool) -> Callable[[], None]:
        def go() -> None:
            from deadbymapper.core.events import MatchState, MatchStateChanged

            bridge.set_observed(None)
            bridge.setPaneWindow("overlay")
            bridge.setPaneMode("auto")
            bridge.setMapCallouts("clock")
            bridge.setMapTiles(True)
            bridge.setLockZoom(zoom)
            bridge.setMapView(view)
            director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.LOADING))
            director.arena_trial()
            director.locked()

        return go

    def cmp_area(map_id: str, view: str, region: tuple[float, float, float, float]) -> Callable[[], None]:
        def go() -> None:
            bridge.set_observed(None)
            bridge.setLockZoom(True)
            bridge.setMapView(view)
            places(map_id, display="area", locked=False, regions=(region,), reason="not sure yet")()

        return go

    def around(view: str, **kw: Any) -> Callable[[], None]:
        def go() -> None:
            bridge.set_observed(None)
            bridge.setPaneWindow("overlay")
            bridge.setPaneMode("auto")
            bridge.setPaneCenter("you")
            bridge.setMapView(view)
            director.around(THOMPSON, **kw)

        return go

    def cmp_maps(map_id: str, view: str, yaw: float | None = None) -> Callable[[], None]:
        def go() -> None:
            from PySide6.QtCore import QObject

            from deadbymapper.core.events import MatchState, MatchStateChanged

            bridge.set_observed(None)
            director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.MENU))
            bridge.setMapView(view)
            maps_sel(map_id)()
            pump(0.4)
            for win in qapp.topLevelWindows():
                if win.title() == DASH_TITLE:
                    mp = win.findChild(QObject, "mapsPage")
                    if mp is not None and yaw is not None:
                        mp.setProperty("yaw3d", yaw)

        return go

    def routes_places() -> None:
        from deadbymapper.config.paths import recordings_dir
        from deadbymapper.core.events import MatchState, MatchStateChanged

        director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.MENU))  # the dashboard is back
        fake_routes.insert(0, write_places_trial(app.knowledge, recordings_dir()))
        page("live")()
        pump(0.3)
        route(f"{PLACES_SID}#0")()
        pump(1.5)  # the trial opens off the Qt thread
        bridge.seekPlayback(50.0)  # after the basement, before the last two vaults (those are dim)

    def routes_page() -> Any:
        from PySide6.QtCore import QObject

        for win in qapp.topLevelWindows():
            if win.title() == DASH_TITLE:
                return win.findChild(QObject, "routesPage")
        return None

    def routes_sights() -> None:
        from deadbymapper.config.paths import recordings_dir
        from deadbymapper.core.events import MatchState, MatchStateChanged

        director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.MENU))
        if not any(r.session == PLACES_SID for r in fake_routes):
            fake_routes.insert(0, write_places_trial(app.knowledge, recordings_dir()))
        write_sight_pictures(app.knowledge, PLACES_SID, PLACES_START_NS, PLACES_DUR_S, ARENA)
        page("live")()
        pump(0.3)
        route(f"{PLACES_SID}#0")()
        pump(1.5)
        rp = routes_page()
        if rp is not None:
            rp.setProperty("sightsOpen", False)

    def sights_open() -> None:
        rp = routes_page()
        if rp is not None:
            rp.setProperty("sightsOpen", True)

    def sights_answered() -> None:
        items = (bridge.sights or {}).get("items") or []
        if len(items) >= 2:
            bridge.answerSight(items[0]["picture"], "main_building")
            bridge.answerSight(items[1]["picture"], "neither")
        pump(0.5)
        from PySide6.QtCore import QObject

        rp = routes_page()
        card = rp.findChild(QObject, "sightsCard") if rp is not None else None
        if card is not None:
            card.setProperty("idx", 0)

    two = ((30.0, 66.0, 9.0, 0.45), (74.0, 26.0, 12.0, 0.3))
    three = ((30.0, 66.0, 9.0, 0.4), (74.0, 26.0, 12.0, 0.25), (62.0, 80.0, 22.0, 0.12))
    steps: dict[str, tuple[Callable[[], None], tuple[str, ...]]] = {
        "loading": (director.loading, ("pane",)),
        "nofix": (director.nofix, ("pane",)),
        "estimate": (director.estimate, ("pane", "dashboard")),  # + the Live page's quality block
        "locked": (director.locked, ("pane", "dashboard")),
        "locked_zoom": (lambda: None, ("pane",)),
        "locked_hint": (locked_hint, ("pane",)),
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
        "places": (places(ARENA), ("pane",)),
        "places_estimate": (places(THOMPSON, locked=False), ("pane",)),
        "places_area": (
            places(THOMPSON, display="area", locked=False, regions=((60.0, 40.0, 14.0, 0.5),), reason="not sure yet"),
            ("pane",),
        ),
        "places_crumbs": (places_crumbs, ("pane",)),
        "routes_places": (routes_places, ("dashboard",)),
        "places_3d": (view3d(places(ARENA)), ("pane",)),
        "walls_3d": (walls_3d, ("pane",)),
        "places_3d_estimate": (view3d(places(THOMPSON, locked=False)), ("pane",)),
        "area_3d": (area_3d, ("pane",)),
        "walls_inset": (walls_inset, ("pane",)),
        "maps_3d": (maps_3d(THOMPSON), ("dashboard",)),
        "maps_3d_arena": (maps_3d(ARENA), ("dashboard",)),
        "maps_3d_midwich": (maps_3d("silent_hill.midwich_elementary_school"), ("dashboard",)),
        "cmp_arena_2d": (cmp_arena("2d", False), ("pane",)),
        "cmp_arena_3d": (cmp_arena("3d", False), ("pane",)),
        "cmp_arena_zoom_2d": (cmp_arena("2d", True), ("pane",)),
        "cmp_arena_zoom_3d": (cmp_arena("3d", True), ("pane",)),
        "cmp_thompson_2d": (cmp_area(THOMPSON, "2d", (60.0, 40.0, 14.0, 0.5)), ("pane",)),
        "cmp_thompson_3d": (cmp_area(THOMPSON, "3d", (60.0, 40.0, 14.0, 0.5)), ("pane",)),
        "cmp_midwich_2d": (cmp_area(MIDWICH, "2d", (40.0, 50.0, 14.0, 0.5)), ("pane",)),
        "cmp_midwich_3d": (cmp_area(MIDWICH, "3d", (40.0, 50.0, 14.0, 0.5)), ("pane",)),
        "cmp_maps_arena_2d": (cmp_maps(ARENA, "2d"), ("dashboard",)),
        "cmp_maps_arena_3d": (cmp_maps(ARENA, "3d"), ("dashboard",)),
        "cmp_maps_thompson_2d": (cmp_maps(THOMPSON, "2d"), ("dashboard",)),
        "cmp_maps_thompson_3d": (cmp_maps(THOMPSON, "3d"), ("dashboard",)),
        "cmp_maps_midwich_2d": (cmp_maps(MIDWICH, "2d"), ("dashboard",)),
        "cmp_maps_midwich_3d": (cmp_maps(MIDWICH, "3d"), ("dashboard",)),
        "cmp_maps_arena_north": (cmp_maps(ARENA, "3d", 0.0), ("dashboard",)),
        "around_start": (around("2d", walk=False), ("pane",)),
        "around_2d": (around("2d"), ("pane",)),
        "around_3d": (around("3d"), ("pane",)),
        "around_area_3d": (around("3d", area=True), ("pane",)),
        "around_hook_2d": (around("2d", hook=True), ("pane",)),
        "around_footer": (around("2d", hook=True, heartbeat=True), ("pane",)),
        "around_relink_2d": (around("2d", hook=True, relink=True), ("pane",)),
        "around_relink_3d": (around("3d", hook=True, relink=True), ("pane",)),
        "around_review_2d": (around("2d", hook=True, relink=True, escape=True), ("pane",)),
        "around_review_3d": (around("3d", hook=True, escape=True, area=True), ("pane",)),
        "routes_sights": (routes_sights, ("dashboard",)),
        "routes_sights_open": (sights_open, ("dashboard",)),
        "routes_sights_answered": (sights_answered, ("dashboard",)),
        "learning_sights": (page("learning"), ("dashboard",)),
    }
    delays = {
        "switch_mid": 0.18,
        "area_marks": 0.6,
        "area_tally": 2.0,
        "dot_marks": 0.6,
        "locked_zoom": 3.0,
        "locked_hint": 2.0,
        "cmp_arena_zoom_2d": 3.6,
        "cmp_arena_zoom_3d": 3.6,
    }
    if args.dash_size:
        dw, dh = (int(v) for v in args.dash_size.lower().split("x"))
        for win in qapp.topLevelWindows():
            if win.title() == DASH_TITLE:
                win.resize(dw, dh)
    bleed = False
    try:
        for name in SCENES:  # fixed order: the scenes are one trial's timeline
            if args.fast and name not in args.scenes:
                continue
            step, wins = steps[name]
            step()
            pump(delays.get(name, 1.2))
            if name not in args.scenes:
                continue
            if args.around_bleed and name.startswith("around"):
                n = around_bleed(qapp)
                print(f"bleed {name}: {n}")
                bleed = bleed or bool(n)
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
    return 3 if bleed else 0


if __name__ == "__main__":
    raise SystemExit(main())
