"""QObject view-model between the App and QML.

Performance rules
    * One signal per property group, emitted ONLY when the value changed - so QML Repeaters do not
      rebuild delegates every frame.
    * Fast-moving data (player pose) refreshes at 30 Hz; QML smooths it with short animations.
    * Slow data (map geometry, generators, chips) is compared and only re-emitted on change.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, QTimer, QUrl, Signal, Slot

from ..app import TEST_MAP_ID, App, AppSnapshot
from ..config.paths import overlays_dir
from ..core.events import (
    MatchState,
    PlayerStatus,
    PoseStatus,
    Role,
    UserFix,
    UserHeadingFix,
    UserMapOverride,
    UserMarkGenerator,
    UserTrialControl,
)
from ..learning.view import LearnView
from ..world.map_model import MapData

log = logging.getLogger(__name__)

# Sensor chips in reading order (left to right, top to bottom on the dashboard). Keys are the
# ``Service.name`` strings. "Demo" only appears in demo mode; "Map data" is always appended last.
CHIP_LABELS: list[tuple[str, str]] = [
    ("gamelink.process", "Process"),
    ("gamelink.window", "Window"),
    ("gamelink.log", "Log"),
    ("input.raw", "Input"),
    ("capture.wgc", "Capture"),
    ("audio.heartbeat", "Audio"),
    ("demo", "Demo"),
    ("ticker", "Clock"),
]
# Internal plumbing: no chip while healthy, a chip only when it fails (the user can do nothing about it
# otherwise, and a healthy clock is noise).
QUIET_UNLESS_FAILING = frozenset({"ticker"})
# Sensors that are switched off BY DESIGN on some installs: no tile at all while "disabled" (the game
# encrypts its log, so the log sensor stands down and the screen is read instead).
HIDDEN_WHEN_DISABLED = frozenset({"gamelink.log"})
# Plain-language detail for services that report "ok" without one.
OK_DETAIL = {
    "gamelink.log": "Following the game log",
    "input.raw": "Keyboard + mouse, read-only",
    "capture.wgc": "Capturing the game window",
    "audio.heartbeat": "Listening for the heartbeat",
    "demo": "Simulated survivor on the Test Arena",
    "ticker": "Running",
}
MAP_STATUS_DETAIL = {
    "synthetic": "test layout",
    "verified": "verified layout",
    "partial": "partial layout",
    "stub": "no layout yet",
}
TEST_GROUP = "TEST"
# Player-facing words for ids that come from the game link (never show raw ids).
PLATFORM_LABEL = {"steam": "Steam", "epic": "Epic Games", "msstore": "Microsoft Store", "simulated": "Simulated"}
DISPLAY_LABEL = {
    "fullscreen": "Exclusive fullscreen",
    "windowed_fullscreen": "Windowed fullscreen",
    "windowed": "Windowed",
}


# Pane see-through range. Below 40 % the header text loses contrast over bright scenes (QA composites
# over real game frames); 100 % is the old solid card.
PANE_OPACITY_MIN = 0.4
PANE_OPACITY_MAX = 1.0
SETTINGS_SAVE_DELAY_MS = 600  # slider drags write settings.json once, after the hand stops
ROUTE_POINTS = 360  # post-match route: enough for a smooth polyline, cheap for the scene graph
MODE_BY_STATE = {
    MatchState.LOADING: "loading",
    MatchState.IN_MATCH: "match",
    MatchState.POST_MATCH: "review",
}


def clamp_opacity(v: float) -> float:
    if not math.isfinite(v):
        return PANE_OPACITY_MAX
    return round(min(max(float(v), PANE_OPACITY_MIN), PANE_OPACITY_MAX), 2)


def overlay_view(mp: MapData | None, folder: Path) -> dict[str, Any]:
    """What MapCanvas needs to draw the player's own reference image under the vector layer.

    Empty when the map has no overlay or the file is not in the overlays folder (silently: the
    image is personal and optional). Only the FILE NAME from the map data is used, so map JSON can
    never point the UI outside the overlays folder.
    """
    ov = getattr(mp, "overlay", None) if mp is not None else None
    if ov is None:
        return {}
    name = Path(str(ov.image)).name
    path = folder / name
    if not name or not path.is_file():
        return {}
    a, b, c, d, e, f = (float(v) for v in ov.px_to_m)
    if not all(math.isfinite(v) for v in (a, b, c, d, e, f)) or abs(a * e - b * d) < 1e-12:
        return {}  # degenerate affine: nothing sensible to draw
    return {
        "mapId": mp.id if mp is not None else "",
        "url": QUrl.fromLocalFile(str(path)).toString(),
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "e": e,
        "f": f,
        "opacity": min(max(float(ov.opacity), 0.0), 1.0),
        "calibrated": bool(getattr(ov, "calibrated", True)),
        "source": str(getattr(ov, "source", None) or ""),
    }


def learn_view_dict(lv: LearnView) -> dict[str, Any]:
    return {
        "enabled": lv.enabled,
        "recording": lv.recording,
        "session": lv.session,
        "recordedMin": round(lv.recorded_min, 1),
        "mediaGb": round(lv.media_gb, 2),
        "digested": lv.sessions_digested,
        "pending": lv.sessions_pending,
        "trials": lv.trials_learned,
        "digestState": lv.digest_state,
        "digestDetail": lv.digest_detail,
        "topics": [
            {
                "key": t.key,
                "title": t.title,
                "detail": t.detail,
                "level": round(min(max(t.level, 0.0), 1.0), 3),
                "trend": round(t.trend, 3),
            }
            for t in lv.topics
        ],
        "lastGain": list(lv.last_gain),
    }


def _realm_key(realm: str) -> str:
    return realm.removeprefix("The ").casefold()


def _r(v: float, q: float = 0.05) -> float:
    v = _f(v, -1.0)
    return round(v / q) * q if v != -1.0 else -1.0


def _f(v: Any, default: float = 0.0, nd: int | None = None) -> float:
    """A plain, finite Python float for QML. Sensors may hand us numpy scalars (QML cannot convert a
    PyObjectWrapper to double), None or NaN; all of those become ``default``."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return round(x, nd) if nd is not None else x


def _i(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return default


class AppBridge(QObject):
    modeChanged = Signal()
    linkChanged = Signal()
    chipsChanged = Signal()
    mapChanged = Signal()
    gensChanged = Signal()
    gatesChanged = Signal()
    playerChanged = Signal()
    trailChanged = Signal()
    crumbsChanged = Signal()
    hypothesesChanged = Signal()
    terrorChanged = Signal()
    hudChanged = Signal()
    libraryChanged = Signal()
    uiChanged = Signal()
    underlayChanged = Signal()
    learnChanged = Signal()
    paneOpacityChanged = Signal()

    def __init__(self, app: App, *, refresh_hz: float = 30.0) -> None:
        super().__init__()
        self._app = app
        self._s: dict[str, Any] = {
            "mode": "idle",
            "link": {},
            "chips": [],
            "map": {},
            "gens": [],
            "gates": [],
            "player": {},
            "trail": [],
            "crumbs": [],
            "hyp": [],
            "terror": {},
            "hud": {},
            "library": {},
            "underlay": {},
            "learn": {},
        }
        self._click_through = app.mode != "demo" and app.settings.ui.click_through
        self._pane_opacity = clamp_opacity(app.settings.ui.pane_opacity)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SETTINGS_SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self._save_settings)
        self._last_elapsed = 0
        self._route_key: tuple[int, float] = (-1, -1.0)
        self._route: list[dict[str, float]] = []
        self._cue_key: tuple[str, int] | None = None
        self._cue_seq = 0
        self._underlay_map = "\0"  # map id the underlay was last resolved for (never a real id)
        self._pickable_maps = self._pickable()  # the registry is static for the app's lifetime
        self._tick = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(int(1000 / refresh_hz))
        self.refresh()

    # ------------------------------------------------------------------ refresh
    def _set(self, key: str, value: Any, signal: Signal) -> None:  # type: ignore[valid-type]
        if self._s.get(key) != value:
            self._s[key] = value
            signal.emit()  # type: ignore[attr-defined]

    @Slot()
    def refresh(self) -> None:
        snap = self._app.snapshot()
        self._tick += 1
        m = snap.match
        mode = MODE_BY_STATE.get(m.match_state, "idle")
        self._set("mode", mode, self.modeChanged)
        self._set("learn", learn_view_dict(snap.learn), self.learnChanged)
        self._set("link", self._link(snap), self.linkChanged)
        self._set("chips", self._chips(snap), self.chipsChanged)
        self._set("map", self._map(snap), self.mapChanged)
        self._set(
            "gens",
            [
                {
                    "id": g.id,
                    "x": _f(g.x),
                    "y": _f(g.y),
                    "state": g.state,
                    "sigma": _f(g.sigma_m, -1.0),
                    "fixed": bool(g.fixed),
                    "rank": _i(g.recommended_rank or 0),
                }
                for g in m.gens
            ],
            self.gensChanged,
        )
        self._set(
            "gates",
            [
                {
                    "id": g.id,
                    "x": _f(g.x),
                    "y": _f(g.y),
                    "state": g.state,
                    "facing": _f(g.facing_deg, -1.0),
                }
                for g in m.gates
            ],
            self.gatesChanged,
        )
        self._set("player", self._player(snap), self.playerChanged)
        if self._tick % 3 == 0:
            self._set("trail", self._route_view() if mode == "review" else self._trail(m), self.trailChanged)
            pose = m.pose
            if pose is not None and pose.relative:
                path = list(self._app.localizer.rel_path[-300:])  # slice copy: safe across threads (GIL)
                self._set("crumbs", [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for _t, x, y in path], self.crumbsChanged)
            elif self._s["crumbs"]:
                self._set("crumbs", [], self.crumbsChanged)
        if self._tick % 6 == 0:
            p = m.pose
            hyp = []
            if p is not None and p.status in (PoseStatus.SEARCHING, PoseStatus.CONVERGING, PoseStatus.LOST):
                hyp = [
                    {"x": _r(x, 0.5), "y": _r(y, 0.5), "w": _f(w, 0.0, 2)}
                    for x, y, w in p.hypotheses[1:]
                    if _f(w) > 0.06 and _f(x, -1.0) != -1.0 and _f(y, -1.0) != -1.0
                ]
            self._set("hyp", hyp, self.hypothesesChanged)
        t = m.terror
        terror = (
            {
                "active": True,
                "tier": max(0, min(3, _i(t.tier))),
                "inner": _f(t.inner_m, 0.0, 2),
                "outer": _f(t.outer_m, 0.0, 2),
                "chase": bool(t.in_chase),
                "bpm": _f(t.bpm, 0.0, 1),
                "lullaby": bool(t.lullaby),
                # False: presence/intensity only - never show a distance in metres for it
                "calibrated": bool(getattr(t, "calibrated", False)),
            }
            if t is not None and _f(t.age_s, 99.0) < 3.0
            else {"active": False}
        )
        self._set("terror", terror, self.terrorChanged)
        top = m.strategy.ranking[0] if m.strategy and m.strategy.ranking else None
        if m.match_state == MatchState.IN_MATCH:
            self._last_elapsed = _i(_f(m.match_elapsed_s))  # kept after the trial for the "Last trial" card
        last = m.cues[-1] if m.cues else None
        if last is not None and (last.cue, last.ts_ns) != self._cue_key:
            self._cue_key = (last.cue, last.ts_ns)
            self._cue_seq += 1
        self._set(
            "hud",
            {
                "gensRemaining": _i(m.gens_remaining, -1) if m.gens_remaining is not None else -1,
                # False: counted down from 5 by trial sounds; the HUD counter has not confirmed it yet
                "gensConfirmed": bool(m.gens_counter_seen),
                "gatesPowered": bool(m.gates_powered),
                "survivorsLost": _i(m.survivors_lost),
                "outcome": m.outcome,
                "playerStatus": m.player_status.value if m.player_status != PlayerStatus.UNKNOWN else "",
                "lastCue": last.cue if last is not None else "",
                "cueSeq": self._cue_seq,
                "gensDone": sum(1 for g in m.gens if g.state == "completed"),
                "elapsed": self._last_elapsed,
                "next": top.gen_id if top else "",
                "nextReason": top.reasons[0] if top else "",
                "interaction": m.active_interaction.value if m.active_interaction else "",
                "calibrated": bool(snap.calibrated),
                "ambiguous": list(snap.ambiguous_maps),
                "trialManual": bool(m.manual_trial),
                "inTrial": m.match_state == MatchState.IN_MATCH,
            },
            self.hudChanged,
        )
        map_id = m.map.id if m.map is not None else ""
        if self._tick % 30 == 1 or map_id != self._underlay_map:
            self._underlay_map = map_id
            # On a map change at once; otherwise once a second (the player may drop their reference
            # image into the overlays folder at any time). A missing file is silently no underlay.
            self._set("underlay", overlay_view(m.map, overlays_dir()), self.underlayChanged)
        if self._tick % 30 == 1:
            self._set("library", self._library(snap), self.libraryChanged)

    def _route_view(self) -> list[dict[str, float]]:
        """Post-match: the whole route of the trial (downsampled), not just the last 40 s."""
        path = self._app.model.full_path()
        key = (len(path), path[-1][0] if path else -1.0)
        if key != self._route_key:
            self._route_key = key
            step = max(1, math.ceil(len(path) / ROUTE_POINTS))
            pts = path[::step]
            if path and pts[-1] != path[-1]:
                pts.append(path[-1])
            self._route = [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for _t, x, y in pts] if len(pts) > 1 else []
        return self._route

    def _trail(self, m: Any) -> list[dict[str, float]]:
        """Recent route = the dead-reckoned breadcrumb mapped through the CURRENT hypothesis.
        Smooth by construction (no estimator jitter) and it snaps as a whole if the lock changes."""
        p = m.pose
        if (
            p is None
            or p.relative
            or p.psi_deg is None
            or p.rel_xy is None
            or p.status not in (PoseStatus.LOCKED, PoseStatus.CONVERGING, PoseStatus.LOST)
        ):
            return []
        path = list(self._app.localizer.rel_path[-400:])  # ~40 s of movement at 10 Hz
        if len(path) < 2:
            return []
        psi = math.radians(_f(p.psi_deg))
        c, s = math.cos(psi), math.sin(psi)
        rx, ry = _f(p.rel_xy[0]), _f(p.rel_xy[1])
        px, py = _f(p.x, float("nan")), _f(p.y, float("nan"))
        if not (math.isfinite(px) and math.isfinite(py)):
            return []
        step = max(1, len(path) // 160)
        out = [
            {"x": _f(c * (x - rx) - s * (y - ry) + px, 0.0, 2), "y": _f(s * (x - rx) + c * (y - ry) + py, 0.0, 2)}
            for _t, x, y in path[::step]
        ]
        out.append({"x": round(px, 2), "y": round(py, 2)})
        return out

    def _link(self, snap: AppSnapshot) -> dict[str, Any]:
        w = snap.window
        return {
            "running": snap.game_running,
            "platform": snap.platform or "",
            "platformLabel": PLATFORM_LABEL.get(snap.platform or "", ""),
            "mode": snap.mode,
            "resolution": f"{w[2]}×{w[3]}" if w else "",
            "display": snap.display_mode,
            "displayLabel": DISPLAY_LABEL.get(snap.display_mode, ""),
            "version": snap.version,
        }

    def _chips(self, snap: AppSnapshot) -> list[dict[str, str]]:
        """One chip per sensor with a human-readable reason, so a failure is visible at a glance."""
        out = []
        demo = snap.mode == "demo"
        for key, label in CHIP_LABELS:
            if key == "demo" and not demo:
                continue
            if key in snap.health:
                status, detail = snap.health[key]
                if key in QUIET_UNLESS_FAILING and status in ("ok", "disabled"):
                    continue
                if key in HIDDEN_WHEN_DISABLED and status == "disabled":
                    continue  # by design, not a fault: no tile (the dashboard stays calm)
                detail = detail or self._default_detail(key, status, snap)
            elif key in QUIET_UNLESS_FAILING:
                continue
            else:
                status, detail = "off", "Not used in demo mode" if demo else "Not started"
            out.append({"key": key, "label": label, "status": status, "detail": detail})
        mp = snap.match.map
        if mp is None:
            status, detail = "off", "No map picked yet"
        else:
            status = "ok" if mp.status in ("verified", "synthetic") else "degraded"
            detail = f"{mp.name} · {MAP_STATUS_DETAIL.get(mp.status, mp.status)}"
        out.append({"key": "map", "label": "Map data", "status": status, "detail": detail})
        return out

    @staticmethod
    def _default_detail(key: str, status: str, snap: AppSnapshot) -> str:
        if status == "down":
            return "Stopped"
        if status == "degraded":
            return "Degraded"
        if status == "disabled":
            return "Disabled"
        if key == "gamelink.process":
            if not snap.game_running:
                return "Game not running"
            platform = PLATFORM_LABEL.get(snap.platform or "", "")
            return f"Game running · {platform}" if platform else "Game running"
        if key == "gamelink.window":
            w = snap.window
            if not w:
                return "No game window yet"
            mode = DISPLAY_LABEL.get(snap.display_mode, "")
            return f"{w[2]}×{w[3]} · {mode}" if mode else f"{w[2]}×{w[3]}"
        return OK_DETAIL.get(key, "Running")

    def _pickable(self) -> list[dict[str, str]]:
        """Maps the player can pick by hand: the Test Arena first (the only map with layout data
        today), then every live map sorted by realm and name."""
        reg = self._app.registry
        out = []
        if TEST_MAP_ID in reg:
            t = reg.get(TEST_MAP_ID)
            out.append({"id": t.id, "name": t.name, "realm": t.realm, "status": t.status, "group": TEST_GROUP})
        for m in sorted(reg.available(), key=lambda m: (_realm_key(m.realm), m.name.casefold())):
            if m.id != TEST_MAP_ID:
                out.append({"id": m.id, "name": m.name, "realm": m.realm, "status": m.status, "group": m.realm})
        return out

    def _map(self, snap: AppSnapshot) -> dict[str, Any]:
        mp = snap.match.map
        if mp is None:
            return {"id": "", "name": "", "realm": "", "status": "", "w": 0.0, "h": 0.0, "bounds": [], "structures": []}
        return {
            "id": mp.id,
            "name": mp.name,
            "realm": mp.realm,
            "status": mp.status,
            "w": _f(mp.width_m),
            "h": _f(mp.height_m),
            "bounds": [{"x": _f(x), "y": _f(y)} for x, y in (mp.bounds_polygon_m or [])],
            "structures": [
                {
                    "type": s.type,
                    "solid": bool(s.solid),
                    "name": s.name or "",
                    "points": [{"x": _f(x), "y": _f(y)} for x, y in s.polygon_m],
                }
                for s in mp.structures
                if s.floor == "ground"
            ],
        }

    def _player(self, snap: AppSnapshot) -> dict[str, Any]:
        p = snap.match.pose
        if p is None:
            return {
                "status": "no_map",
                "x": 0.0,
                "y": 0.0,
                "heading": -1.0,
                "sigma": -1.0,
                "conf": 0.0,
                "relative": True,
            }
        x, y = _f(p.x, float("nan")), _f(p.y, float("nan"))
        relative = bool(p.relative) or not (math.isfinite(x) and math.isfinite(y))  # no usable fix: breadcrumb
        heading = _f(p.heading_deg, -1.0)
        return {
            "status": p.status.value,
            "x": round(x, 2) if math.isfinite(x) else 0.0,
            "y": round(y, 2) if math.isfinite(y) else 0.0,
            "heading": round(heading % 360.0, 1) if heading >= 0 and _f(p.heading_sigma_deg, 180.0) < 60 else -1.0,
            "sigma": _f(p.sigma_m, -1.0, 2),
            "conf": _f(p.confidence, 0.0, 2),
            "relative": relative,
        }

    def _library(self, snap: AppSnapshot) -> dict[str, Any]:
        reg = self._app.registry
        maps = sorted(reg.available(), key=lambda m: (m.realm, m.name))
        return {
            "counts": snap.map_counts,
            "maps": [{"id": m.id, "name": m.name, "realm": m.realm, "status": m.status} for m in maps],
        }

    # ------------------------------------------------------------------ properties
    mode = Property(str, lambda self: self._s["mode"], notify=modeChanged)
    link = Property("QVariantMap", lambda self: self._s["link"], notify=linkChanged)
    chips = Property("QVariantList", lambda self: self._s["chips"], notify=chipsChanged)
    map = Property("QVariantMap", lambda self: self._s["map"], notify=mapChanged)
    gens = Property("QVariantList", lambda self: self._s["gens"], notify=gensChanged)
    gates = Property("QVariantList", lambda self: self._s["gates"], notify=gatesChanged)
    player = Property("QVariantMap", lambda self: self._s["player"], notify=playerChanged)
    trail = Property("QVariantList", lambda self: self._s["trail"], notify=trailChanged)
    crumbs = Property("QVariantList", lambda self: self._s["crumbs"], notify=crumbsChanged)
    hypotheses = Property("QVariantList", lambda self: self._s["hyp"], notify=hypothesesChanged)
    terror = Property("QVariantMap", lambda self: self._s["terror"], notify=terrorChanged)
    hud = Property("QVariantMap", lambda self: self._s["hud"], notify=hudChanged)
    library = Property("QVariantMap", lambda self: self._s["library"], notify=libraryChanged)
    underlay = Property("QVariantMap", lambda self: self._s["underlay"], notify=underlayChanged)
    learn = Property("QVariantMap", lambda self: self._s["learn"], notify=learnChanged)
    paneOpacity = Property(float, lambda self: self._pane_opacity, notify=paneOpacityChanged)
    paneOpacityMin = Property(float, lambda self: PANE_OPACITY_MIN, constant=True)
    paneOpacityMax = Property(float, lambda self: PANE_OPACITY_MAX, constant=True)
    pickableMaps = Property("QVariantList", lambda self: self._pickable_maps, constant=True)
    clickThrough = Property(bool, lambda self: self._click_through, notify=uiChanged)
    isDemo = Property(bool, lambda self: self._app.mode == "demo", constant=True)
    # The dashboard stays up during demo trials and during trials the player started by hand
    # (that is where the Stop button lives); detected trials hide it so only the pane remains.
    showDashboardInMatch = Property(
        bool, lambda self: self._app.mode == "demo" or bool(self._s["hud"].get("trialManual")), notify=hudChanged
    )
    genHotkey = Property(str, lambda self: self._hotkey_name("generator"), constant=True)
    gateHotkey = Property(str, lambda self: self._hotkey_name("exit_gate"), constant=True)
    noteHotkey = Property(str, lambda self: self._hotkey_name("note"), constant=True)

    def _hotkey_name(self, kind: str) -> str:
        from ..input.keymap import VK_NAME

        for vk, k in self._app.keymap.hotkeys.items():
            if k == kind:
                return VK_NAME.get(vk, f"0x{vk:02X}")
        return ""

    # ------------------------------------------------------------------ intents (QML -> app)
    def _now(self) -> int:
        return self._app.clock.now_ns()

    @Slot(float, float)
    def tapMap(self, x_m: float, y_m: float) -> None:
        self._app.bus.publish(UserFix(ts_ns=self._now(), pos_m=(float(x_m), float(y_m)), radius_m=3.0))

    @Slot(float)
    def setHeading(self, heading_deg: float) -> None:
        self._app.bus.publish(UserHeadingFix(ts_ns=self._now(), heading_deg=float(heading_deg) % 360.0))

    @Slot(str)
    def confirmMap(self, map_id: str) -> None:
        self._app.bus.publish(UserMapOverride(ts_ns=self._now(), map_id=map_id))

    @Slot()
    def startTrial(self) -> None:
        """Dashboard "Start trial": the pane appears now, before automatic detection exists (M3)."""
        self._app.bus.publish(UserTrialControl(ts_ns=self._now(), action="start", role=Role.SURVIVOR))

    @Slot()
    def stopTrial(self) -> None:
        self._app.bus.publish(UserTrialControl(ts_ns=self._now(), action="stop"))

    @Slot(str, str)
    def markGen(self, gen_id: str, state: str) -> None:
        self._app.bus.publish(UserMarkGenerator(ts_ns=self._now(), gen_id=gen_id, state=state))

    @Slot(bool)
    def setClickThrough(self, on: bool) -> None:
        if on != self._click_through:
            self._click_through = on
            self.uiChanged.emit()

    @Slot(float)
    def setPaneOpacity(self, value: float) -> None:
        """Dashboard slider: applies to the pane at once, persists to settings.json shortly after."""
        v = clamp_opacity(value)
        if v == self._pane_opacity:
            return
        self._pane_opacity = v
        self._app.settings.ui.pane_opacity = v
        self.paneOpacityChanged.emit()
        self._save_timer.start()  # restarts while the slider moves: one write per drag

    @Slot()
    def _save_settings(self) -> None:
        from ..config.settings import save_settings

        try:
            save_settings(self._app.settings)
        except OSError:
            log.exception("could not save the pane opacity")

    def flush(self) -> None:
        """Write pending settings now (app shutdown)."""
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._save_settings()

    @Slot(bool)
    def setLearn(self, on: bool) -> None:
        """Learn / Normal switch. ``App.set_learn`` saves settings and opens or closes the media
        recorder (file I/O, thread joins), so it runs off the Qt thread; the card follows the
        snapshot on the next refresh."""
        threading.Thread(target=self._app.set_learn, args=(bool(on),), name="ui.set_learn", daemon=True).start()
