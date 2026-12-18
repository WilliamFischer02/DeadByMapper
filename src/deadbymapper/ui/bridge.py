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
import time
from typing import Any

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot

from ..app import App, AppSnapshot
from ..config.paths import overlays_dir, user_dir
from ..core.events import (
    MatchState,
    Role,
    UserFix,
    UserHeadingFix,
    UserMapOverride,
    UserMarkGenerator,
    UserTrialControl,
)
from ..localization.old_labels import pins_from
from ..world.map_model import MapData
from . import around as ar
from .pane_window import PANE_SIZE_STEPS, snap_pane_size
from .playback import (
    FrameStore,
    PlaybackData,
    PlaybackLoader,
    TrialPlayer,
    cursor_at,
    exit_from,
    make_frame_provider,
    outline_of,
    placement_check,
    playback_view,
    step_target,
)
from .quality import checkpoints_of, quality_view
from .route_editor import (
    EditSession,
    ProposalJob,
    QuestionJob,
    asker_available,
    draft_of,
    edit_from_start,
    input_from_playback,
    input_from_points,
    proposals_from_suggestions,
    read_drafts,
    save_args_of_draft,
    showable_from,
    write_drafts,
)
from .scan.control import ScanControl, norm_scan
from .views.around_you import EMPTY_AROUND, around_at, around_content, review_for_view
from .views.calibration import DPC_MAX, DPC_MIN, calibration_view_dict, parse_turn_rate
from .views.common import _f, _i, _plain
from .views.finds import (
    MAPPED_STATUSES,
    NOTED_KINDS,
    discovered_view,
    drawn_finds,
    mark_where,
    noted_view,
    regions_view,
    route_to_map,
)
from .views.health import chips_view, link_view
from .views.learning import (
    FOOTAGE_GB,
    activity_view,
    forecast_stamp,
    learn_view_dict,
    map_forecast,
    map_training,
    route_sources,
)
from .views.library import TEST_GROUP, library_view, pickable_maps
from .views.live import (
    beat_at,
    crumbs_view,
    gates_view,
    gens_view,
    hud_view,
    hyp_view,
    player_view,
    route_points_view,
    terror_view,
    trail_view,
)
from .views.map3d_layers import (
    EMPTY_MAP3D,
    _inside,
    map3d_dot,
    map3d_finds,
    map3d_spots,
    page_map3d,
)
from .views.maps import (
    EMPTY_MAP_VIEW,
    clip_to_polygon,
    map_view,
    overlay_view,
    route_map_view,
    tile_view,
    zone_dividers,
)
from .views.pane import (
    PANE_MODES,
    PANE_OPACITY_MAX,
    PANE_OPACITY_MIN,
    clamp_opacity,
    norm_map_callouts,
    norm_map_view,
    norm_pane_mode,
    norm_pane_window,
    pane_keys,
    pane_visible,
)
from .views.routes import RoutesJob, route_view, when_label
from .views.sights import SightPictures, SightsJob, make_sight_provider, sights_view

# What other modules and the tests import from here. The view builders live in ui/views/ (one module per topic);
# the names below stay importable from ui.bridge so that no importer has to change with the split.
__all__ = [
    "EMPTY_MAP_VIEW",
    "FOOTAGE_GB",
    "MAPPED_STATUSES",
    "PANE_OPACITY_MIN",
    "TEST_GROUP",
    "AppBridge",
    "RoutesJob",
    "activity_view",
    "calibration_view_dict",
    "clip_to_polygon",
    "discovered_view",
    "drawn_finds",
    "map3d_dot",
    "map3d_finds",
    "map3d_spots",
    "map_training",
    "map_view",
    "mark_where",
    "norm_map_callouts",
    "norm_map_view",
    "norm_pane_mode",
    "norm_pane_window",
    "noted_view",
    "overlay_view",
    "pane_keys",
    "pane_visible",
    "parse_turn_rate",
    "regions_view",
    "route_to_map",
    "route_view",
    "tile_view",
    "when_label",
    "zone_dividers",
]

log = logging.getLogger(__name__)
# the forecast card re-checks its label files and kept videos (stats only) at most this often
FORECAST_STAMP_S = 5.0


SETTINGS_SAVE_DELAY_MS = 600  # slider drags write settings.json once, after the hand stops
# A quit that Qt cancelled (a window refused its close: the owner's freeze of 2026-12-17) is ended anyway this long
# after it was asked for - leaving the event loop directly, without asking the windows again.
QUIT_FALLBACK_S = 3.0
# Save in the quit question: the app ends when the saves are written - or this long after, whatever the job is doing
# (each route's draft is on disk before its save starts: nothing is lost, the next start offers it again).
QUIT_SAVE_WAIT_S = 30.0
MODE_BY_STATE = {
    MatchState.LOADING: "loading",
    MatchState.IN_MATCH: "match",
    MatchState.POST_MATCH: "review",
}


# The bridge's own timings stay in this module: AppBridge reads them as module globals and tests set them here
# (monkeypatch on ui.bridge) - moved to ui/views they would no longer reach the bridge.
# F9 / F10 / F8: how long the pane confirms a press ("Generator noted"), long enough for one glance.
MARK_FLASH_S = 2.0
AROUND_FADE_S = 0.3  # the "around you" view's fade-out (250 ms in QML) and a little: its content stays that long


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
    regionsChanged = Signal()
    map3dChanged = Signal()
    map3dAtChanged = Signal()
    terrorChanged = Signal()
    hudChanged = Signal()
    libraryChanged = Signal()
    uiChanged = Signal()
    quittingChanged = Signal()
    quitAskChanged = Signal()
    underlayChanged = Signal()
    learnChanged = Signal()
    activityChanged = Signal()
    paneOpacityChanged = Signal()
    paneSizeChanged = Signal()  # settings.ui.pane_size (overlay size step)
    paneChanged = Signal()  # paneMode / paneWindow / paneVisible
    dashboardChanged = Signal()
    calibrationChanged = Signal()
    discoveredChanged = Signal()
    notedChanged = Signal()
    routesChanged = Signal()
    mapDetailChanged = Signal()  # mapCallouts / mapTiles
    # watching a trial back (Routes page): the loaded trial, the playhead, play state, frame, cursor
    playbackChanged = Signal()
    playPosChanged = Signal()
    playStateChanged = Signal()  # playing / playSpeed / playAllowed
    playFrameChanged = Signal()
    playCursorChanged = Signal()
    keepMediaChanged = Signal()
    sightsChanged = Signal()  # "What is this?" on the Routes page (learning/sights.py) and the Learning page's line
    qualityChanged = Signal()
    aroundChanged = Signal()
    aroundAtChanged = Signal()
    scanViewChanged = Signal()  # the Live page's scan (ui/scan/)
    aroundOnChanged = Signal()
    aroundLinkedChanged = Signal()
    heartBeatChanged = Signal()
    aroundHeadChanged = Signal()
    aroundArrowsChanged = Signal()
    aroundReviewChanged = Signal()
    # the Routes page's editor: something changed a route session by itself (its timed route or its guesses arrived),
    # or which routes hold unsaved work
    editSeqChanged = Signal()
    routesHintChanged = Signal()

    def __init__(self, app: App, *, refresh_hz: float = 30.0) -> None:
        super().__init__()
        self._app = app
        ui = app.settings.ui
        self._pane_mode = norm_pane_mode(ui.pane_mode)
        self._pane_window = norm_pane_window(ui.pane_window)
        self._map_callouts = norm_map_callouts(ui.map_callouts)
        self._map_tiles = bool(ui.map_tiles)
        # Zoom on lock (docs/UI_DESIGN.md "Zoom on lock"): on by default, saved in `ui.lock_zoom`.
        self._lock_zoom = bool(ui.lock_zoom)
        # 2-D or 3-D map (docs/UI_DESIGN.md "3-D map"), saved in `ui.map_view`; anything else is 3-D (the default).
        self._map_view = norm_map_view(ui.map_view)
        # What the pane centres on while not LOCKED (docs/UI_DESIGN.md "Around you"), saved in `ui.pane_center`.
        self._pane_center = ar.norm_center(getattr(ui, "pane_center", "you"))
        self._around_switch = ar.AroundSwitch()
        self._around_radius: float | None = None
        self._around_models: dict[str, list] = {}
        self._around_split: tuple[int, float] = (0, -1.0)  # (segment, walked at the end of its last closed piece)
        self._around_drawn: set[int] | None = None  # indices of the finds the "around you" view draws (None: off)
        self._around_chunks: tuple[object, tuple[list, float]] = (None, ([], -1.0))  # trail pieces, cached by key
        self._around_off_at: float | None = None  # when the view went off (its content stays through the fade-out)
        self._around_linked_key: object = None  # the match model's linked_trails the view was built from
        self._around_review_key: object = None  # ... and what the review route was built from
        self._map3d_keys: dict[str, Any] = {}
        self._observed: Any = None
        self._map_cache: tuple[Any, dict[str, Any]] = (None, map_view(None))
        self._dismissed = False  # window mode closed by the player: hidden until the next trial
        # The in-game key's wish for NOW (True shown / False hidden / None: follow the mode). Never
        # saved and forgotten when a trial starts or ends: a key press must not switch the minimap off
        # for good (2026-11-10: the owner played six trials without it after one F7).
        self._key_show: bool | None = None
        self._dash_forced = False  # the player started the app again during a trial: dashboard up
        self._pane_visible = False
        self._pane_toggles_seen = app.snapshot().pane_toggles  # in-game minimap key: act on NEW presses only
        self._prev_mode = "idle"
        self._routes = RoutesJob(app.knowledge, app.registry)
        # Route editor sessions (ui/route_editor.py, plain objects): one per route, kept while it holds unsaved work -
        # a reload of the list or a visit to another trial never throws the player's work away.
        self._editors: dict[str, EditSession] = {}
        # unsaved routes of an earlier run that was ended without asking (quit.request, recorder hand-over): offered
        # again when their trial is opened, tagged "Not saved" in the list until then
        self._drafts: dict[str, dict[str, Any]] = read_drafts(user_dir())
        self._drafts_open: set[str] = set()  # drafts handed to a session this run (on disk until saved / discarded)
        self._quit_ask = 0  # > 0: the dashboard asks "Save N changed routes?"; -N: saving them, then quitting
        self._quit_after_save = False
        self._quit_save_t0 = 0.0
        self._quit_fallback: QTimer | None = None  # _end_app: ends a quit that Qt cancelled
        # saves on their way, per route: (saved, origin) of the session before it, and its draft - kept on disk until
        # place_trial has returned (review 13: a failed or refused save lost the work)
        self._saving: dict[str, list[tuple[Any, str, dict[str, Any]]]] = {}
        self._edit_seq = 0
        self._proposals = ProposalJob()
        self._questions = QuestionJob()  # "Help me place it": lane placer's ask_next, off the Qt thread
        self._asked: dict[str, int] = {}  # per route: the question number the asker is working on
        self._digest_ran = False
        # Watching a trial back: plain objects only (workers never hold this QObject). The decoder runs
        # only while the Routes page is visible, a trial is loaded and no trial is being played.
        self.frame_store = FrameStore()
        self._trial_player = TrialPlayer(self.frame_store)
        self._pb_loader = PlaybackLoader(app.knowledge)
        self._pb_key = ""
        self._pb_data: PlaybackData | None = None
        self._pb_path_t: Any = None
        self._pb_active = False  # the Routes page is on screen
        self._play_pos = 0.0
        self._playing = False
        self._play_speed = 1.0
        self._play_frame = 0
        self._play_allowed = True
        self._pb_wanted: tuple[str, int] | None = None  # a trial asked for while watching back was not allowed
        self._frame_provider = False
        self._check_geo: dict[str, Any] = {}
        self._keep_media = _f(app.settings.learn.keep_media_gb, 10.0)
        self._scan = ScanControl(app)  # live scan: gating + its worker (plain objects)
        # "What is this?" (Routes page): plain objects only - the job's thread and the image provider never hold this
        self._sights_job = SightsJob(app.knowledge, app.registry)
        self.sight_pictures = SightPictures()
        self._sights_want: tuple[str, int] | None = None  # the trial the page shows (asked again after a trial)
        self._sights_rows: list[dict[str, Any]] = []  # the trial's picked pictures, with how they were picked
        self._sights_map = ""
        self._sights_seq = 0  # which "open" request is the newest
        self._sights_off: set[str] = set()  # trials rejected on the page just now (written in the background)
        self._sights_aspect = 0.5625
        self._sights_detail = ""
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
            "regions": [],
            "map3d": dict(EMPTY_MAP3D),
            "map3dAt": {},
            "around": dict(EMPTY_AROUND),
            "aroundAt": {},
            "scanView": {"state": "off", "seq": 0, "source": "ground"},
            "aroundOn": False,
            "aroundLinked": [],
            "heartBeat": 1.0,
            "aroundHead": [],
            "aroundArrows": [],
            "aroundReview": {},
            "terror": {},
            "hud": {},
            "library": {},
            "underlay": {},
            "learn": {},
            "activity": {},
            "calibration": {},
            "discovered": {"frame": "none", "items": []},
            "quality": quality_view(
                mode="idle",
                player={},
                map_status="",
                map_known=False,
                multi_floor=False,
                checkpoints=0,
                last_checkpoint_ns=0,
                now_ns=0,
            ),
            "noted": dict.fromkeys(NOTED_KINDS, 0),
            "routes": {"state": "idle", "items": [], "waiting": 0, "detail": ""},
            "playback": {"state": "none", "key": ""},
            "playCursor": {},
            "sights": sights_view("", "none", [], 0),
            "sightsLine": "",
        }
        self._click_through = app.mode != "demo" and app.settings.ui.click_through
        self._ct = False  # effective click-through (see _update_click_through)
        self._pane_opacity = clamp_opacity(app.settings.ui.pane_opacity)
        self._pane_size = snap_pane_size(app.settings.ui.pane_size)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SETTINGS_SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self._save_settings)
        self._last_elapsed = 0
        self._route_key: tuple[int, float] = (-1, -1.0)
        self._route: list[dict[str, float]] = []
        self._cue_key: tuple[str, int] | None = None
        self._cue_seq = 0
        # hotkey marks: confirm only presses made while this bridge runs (never one from before it)
        self._mark_seen = app.snapshot().match.mark_seq
        self._mark_until = 0.0
        self._drawn: set[int] = set()
        self._underlay_map = "\0"  # map id the underlay was last resolved for (never a real id)
        self._pickable_maps = pickable_maps(app.registry)  # the registry is static for the app's lifetime
        self._tick = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(int(1000 / refresh_hz))
        self.refresh()
        if app.mode != "demo":
            self.refreshRoutes()  # the Routes page and its rail badge (file I/O: off the Qt thread)
            self._sights_job.submit(kind="totals")  # the Learning page's line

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
        prev, self._prev_mode = self._prev_mode, mode
        if mode in ("loading", "match") and prev not in ("loading", "match"):
            self._dismissed = False  # a new trial: a pane closed last time comes back
            self._key_show = None  # ... and so does one hidden with the key
        if mode == "idle" and prev != "idle":
            self._key_show = None  # back in the menus: a pane shown with the key for that trial goes
        if mode != prev:
            # In the log on purpose: without it nobody can tell afterwards why the pane was up or the
            # dashboard hidden (2026-11-10). Menu <-> lobby flapping is all "idle": a few lines a trial.
            log.info("ui mode: %s -> %s (minimap %s)", prev, mode, self._pane_mode)
        if mode == "idle" and prev != "idle" and self._dash_forced:
            self._dash_forced = False  # back in the menus the dashboard shows anyway
            self.dashboardChanged.emit()
        if mode == "idle" and prev != "idle" and self._app.mode != "demo":
            self.refreshRoutes()  # back in the menus: the trial just played may be placeable now
        self._set("mode", mode, self.modeChanged)
        self._update_pane_visible()
        self._set("scanView", self._scan.tick(m, mode)[0], self.scanViewChanged)
        presses = snap.pane_toggles - self._pane_toggles_seen
        if presses:  # the in-game minimap key, counted on the bus thread, applied here on the Qt thread
            self._pane_toggles_seen = snap.pane_toggles
            if presses % 2:  # two presses inside one tick cancel out
                self.togglePane()
        self._update_click_through()
        self._set("learn", learn_view_dict(snap.learn), self.learnChanged)
        self._set(
            "activity",
            activity_view(
                mode,
                app_mode=snap.mode,
                game_running=snap.game_running,
                learn=snap.learn,
                saving=self._routes.saving,
            ),
            self.activityChanged,
        )
        self._set("calibration", calibration_view_dict(snap.calibration), self.calibrationChanged)
        self._take_saves()
        if self._quit_after_save and (
            (not self._routes.saving and not self._saving) or time.monotonic() - self._quit_save_t0 > QUIT_SAVE_WAIT_S
        ):
            self._quit_after_save = False
            if self._saving:  # still not written: the drafts stay on disk, offered at the next start
                log.warning("quit: %d route save(s) not written after %.0f s - leaving them as drafts",
                            len(self._saving), QUIT_SAVE_WAIT_S)  # fmt: skip
                write_drafts(user_dir(), self._disk_drafts())
            self._end_app()
            return
        routes = self._routes.take()
        if routes is not None:
            self._check_geo.clear()  # the placement check reads the routes' stops
            self._set("routes", routes, self.routesChanged)
        self._poll_playback(mode)
        self._poll_sights()
        self._poll_proposals()
        self._refresh_after_digest(snap.learn.digest_state)
        self._set("link", link_view(snap), self.linkChanged)
        self._set("chips", chips_view(snap), self.chipsChanged)
        self._set("map", self._map(snap), self.mapChanged)
        self._set("gens", gens_view(m.gens), self.gensChanged)
        self._set("gates", gates_view(m.gates), self.gatesChanged)
        self._set("player", self._player(snap), self.playerChanged)
        self._set("regions", regions_view(m.pose), self.regionsChanged)
        self._refresh_around(snap, mode)
        if self._map_view == "3d":
            # the 3-D layers rebuild only when what they show changed (keys inside _map3d)
            if self._tick % 3 == 0 or self._s["map3d"].get("id") != (snap.match.map.id if snap.match.map else ""):
                self._set("map3d", self._map3d(snap, mode), self.map3dChanged)
            self._set("map3dAt", self._map3d_at(snap.match.pose), self.map3dAtChanged)
        elif self._s["map3d"].get("on"):
            self._map3d_keys = {}
            self._set("map3d", dict(EMPTY_MAP3D), self.map3dChanged)
        if self._tick % 3 == 0:
            self._set("quality", self._quality(snap), self.qualityChanged)
        new_mark = m.mark_seq != self._mark_seen
        if new_mark:
            self._mark_seen = m.mark_seq
            self._mark_until = time.monotonic() + MARK_FLASH_S
        if self._tick % 3 == 0 or new_mark:
            trail = self._route_view() if mode == "review" else trail_view(m.pose, self._app.localizer)
            self._set("trail", trail, self.trailChanged)
            pose = m.pose
            if pose is not None and pose.relative:
                path = list(self._app.localizer.rel_path[-300:])  # slice copy: safe across threads (GIL)
                self._set("crumbs", crumbs_view(path), self.crumbsChanged)
            elif self._s["crumbs"]:
                self._set("crumbs", [], self.crumbsChanged)
            view = discovered_view(m.discovered, pose, m.gens, m.gates)
            self._set("discovered", view, self.discoveredChanged)
            self._drawn = drawn_finds(view, bool(self._s["map"].get("w")) and bool(self._s["map"].get("h")))
            noted: dict[str, Any] = {}
            if self._around_drawn is not None:
                # "around you": what it draws is drawn; the rest (earlier segments, faded) is counted - never placed
                self._drawn = self._around_drawn
                noted["word"] = ar.tally_word(m.discovered, self._drawn, _i(m.segment), m.segment_cause)
            self._set("noted", {**noted_view(m.discovered, self._drawn), **noted}, self.notedChanged)
        if self._tick % 6 == 0:
            self._set("hyp", hyp_view(m.pose), self.hypothesesChanged)
        terror = terror_view(m.terror)
        self._set("terror", terror, self.terrorChanged)
        # the heartbeat's beat, stepped at 10 Hz IN this refresh: it lands in the same frame as everything else the
        # tick changes, so the pane still repaints at most 30 times a second (a QML tween or timer would add its own)
        if self._tick % 3 == 0:
            bpm = _f(terror.get("bpm"), 0.0) if terror.get("active") and not terror.get("chase") else 0.0
            self._set("heartBeat", beat_at(time.monotonic() * 1000.0, bpm) if bpm > 0 else 1.0, self.heartBeatChanged)
        flashing = time.monotonic() < self._mark_until and m.match_state == MatchState.IN_MATCH
        if m.match_state == MatchState.IN_MATCH:
            self._last_elapsed = _i(_f(m.match_elapsed_s))  # kept after the trial for the "Last trial" card
        last = m.cues[-1] if m.cues else None
        if last is not None and (last.cue, last.ts_ns) != self._cue_key:
            self._cue_key = (last.cue, last.ts_ns)
            self._cue_seq += 1
        hud = hud_view(
            m,
            snap,
            cue_seq=self._cue_seq,
            elapsed=self._last_elapsed,
            flashing=flashing,
            drawn=self._drawn,
            frame=self._s["discovered"]["frame"],
        )
        self._set("hud", hud, self.hudChanged)
        map_id = m.map.id if m.map is not None else ""
        if self._tick % 30 == 1 or map_id != self._underlay_map:
            self._underlay_map = map_id
            # On a map change at once; otherwise once a second (the player may drop their reference
            # image into the overlays folder at any time). A missing file is silently no underlay.
            self._set("underlay", overlay_view(m.map, overlays_dir()), self.underlayChanged)
        if self._tick % 30 == 1:
            self._set("library", self._library(snap), self.libraryChanged)
        if self._tick % 900 == 0 and mode == "idle" and self._app.mode != "demo":
            # the digest finishes in the background: new routes appear by themselves - read only when the knowledge
            # folder has changed (the check itself runs on the job's thread)
            self._routes_job(None, if_changed=True)

    def _route_view(self) -> list[dict[str, float]]:
        """Post-match: the whole route of the trial (downsampled), not just the last 40 s."""
        path = self._app.model.full_path()
        key = (len(path), path[-1][0] if path else -1.0)
        if key != self._route_key:
            self._route_key = key
            self._route = route_points_view(path)
        return self._route

    def _map(self, snap: AppSnapshot) -> dict[str, Any]:
        # 30 times a second: rebuilt only when the map object changes (the detail layer has hundreds
        # of numbers), and the same dict is handed back so the change test is an identity hit
        mp = snap.match.map
        if mp is not self._map_cache[0]:
            self._map_cache = (mp, map_view(mp))
        return self._map_cache[1]

    def _update_click_through(self) -> None:
        ct = self._click_through and self._pane_window == "overlay" and self._s["mode"] != "idle"
        if ct != self._ct:
            self._ct = ct
            self.uiChanged.emit()

    def _update_pane_visible(self) -> None:
        v = pane_visible(self._pane_mode, self._s["mode"], dismissed=self._dismissed)
        if self._key_show is not None:
            v = self._key_show
        if v != self._pane_visible:
            self._pane_visible = v
            self.paneChanged.emit()

    def _quality(self, snap: AppSnapshot) -> dict[str, Any]:
        """How good the position and data are right now (ui/quality.py), for the pane and the Live page."""
        map_id = str(self._s["map"].get("id") or "")
        md = self._registry_map(map_id)
        n, last = checkpoints_of(snap.match.discovered)
        train = getattr(self, "_training", {}).get(map_id, {})
        return quality_view(
            mode=str(self._s["mode"]),
            player=self._s["player"],
            map_status=str(md.status) if md is not None else str(self._s["map"].get("status") or ""),
            map_known=bool(map_id),
            multi_floor=bool(md is not None and md.is_multi_floor),
            checkpoints=n,
            last_checkpoint_ns=last,
            now_ns=int(self._app.clock.now_ns()),
            training_stage=str(train.get("stage") or ""),
            turn_rough=bool(self._s["calibration"].get("rough", False)),
        )

    # ---- the 3-D map (docs/UI_DESIGN.md "3-D map")
    def set_observed(self, obs: Any) -> None:
        """Walls the depth lane observed (``ui.map3d.live.ObservedMap``, ROUTE frame) - None clears them. Qt thread
        only; the app side (lead) feeds it once the depth lane is wired; QA scenes feed synthetic data."""
        self._observed = obs

    def _refresh_around(self, snap: AppSnapshot, mode: str) -> None:
        """The "around you" view (ui/around.py): which view the pane shows (with hysteresis), the current
        segment's finds and trail (changes only), and where the player is (every tick, change-only). ROUTE frame
        only: nothing here is converted to or from the map frame."""
        m = snap.match
        now = time.monotonic()
        on = self._around_switch.update(
            enabled=self._pane_center == "you",
            # the player's OWN trial, still running: never a spectated camera (review 16), never after the own end
            in_trial=mode == "match" and bool(getattr(m, "own_trial", True)) and not m.outcome,
            locked=ar.pose_locked(m.pose),
            now=now,
        )
        self._set("aroundOn", on, self.aroundOnChanged)
        self._refresh_review(snap, mode)
        if not on:
            self._around_radius = None
            self._around_drawn = None  # the tally counts as the map view does at once
            if self._around_off_at is None:
                self._around_off_at = now
            # what the view showed stays until its fade-out (250 ms in QML) has ended: no jump while it fades
            if self._s["aroundAt"] and now - self._around_off_at >= AROUND_FADE_S:
                self._set("around", dict(EMPTY_AROUND), self.aroundChanged)
                self._set("aroundAt", {}, self.aroundAtChanged)
                self._set("aroundHead", [], self.aroundHeadChanged)
                self._set("aroundArrows", [], self.aroundArrowsChanged)
                self._around_chunks = (None, ([], -1.0))
                self._set("aroundLinked", [], self.aroundLinkedChanged)
                self._around_linked_key = None
            return
        self._around_off_at = None
        if m.linked_trails is not self._around_linked_key:  # a relink (or a new segment): rarely
            self._around_linked_key = m.linked_trails
            self._set("aroundLinked", ar.linked_view(m.linked_trails), self.aroundLinkedChanged)
        walked = _f(m.walked_m, 0.0)
        seg = _i(m.segment)
        finds, before, faded = ar.current_finds(m.discovered, seg, walked)
        if self._tick % 3 == 0 or not self._s["aroundAt"]:
            trail = m.seg_trail
            key = (seg, len(trail), trail[-1][2] if trail else -1.0, math.floor(walked))
            if self._around_chunks[0] != key:  # the pieces change only when the trail grows: not per tick
                closed, cur = ar.trail_chunks(trail, walked)
                split = trail[-len(cur)][2] if cur and len(cur) < len(trail) else -1.0
                self._around_chunks = (key, (closed, split))
            closed, split = self._around_chunks[1]
            self._around_split = (seg, split)
            models = self._around_model_faces() if self._map_view == "3d" else None
            content = around_content(m, seg, before, faded, finds, walked, closed, models)
            self._set("around", content, self.aroundChanged)
        rp = ar.route_pose(m.pose)
        # no pose yet: the route's origin, looking "up" - the route frame's up IS the way the player looks at the start
        x, y, heading = rp if rp is not None else (0.0, 0.0, 0.0)
        # (the heading in the ROUTE frame is the counted turn since the start: no world-heading sigma applies)
        radius = self._around_radius or ar.RADIUS_MIN_M
        arrows, nearest = ar.arrows_view(finds, (x, y), walked, radius)
        shown = {id(d) for d in ar.on_screen(finds, (x, y), radius, arrows)}
        self._around_drawn = {n for n, d in enumerate(m.discovered) if id(d) in shown}
        self._around_radius = ar.next_radius(self._around_radius, nearest)
        # the open piece of trail and the pointers are their OWN properties, emitted only when they change: a Shape
        # whose path is handed a new list re-tessellates and costs a second frame, so nothing drawn as a path rides on
        # the per-tick position (the last leg from the open piece to the dot is a plain line in QML)
        head = ar.trail_head(m.seg_trail, self._around_split[1] if self._around_split[0] == seg else -1.0)
        self._set("aroundHead", head, self.aroundHeadChanged)
        self._set("aroundArrows", arrows, self.aroundArrowsChanged)
        at = around_at(x, y, heading, walked, self._around_radius, rp is not None)
        self._set("aroundAt", at, self.aroundAtChanged)

    def _refresh_review(self, snap: AppSnapshot, mode: str) -> None:
        """The whole trial's own route once it is over (escaped / died / the trial ended): ui/around.review_view.
        Built only when what it reads changed; empty in a trial and without a route."""
        m = snap.match
        if mode != "review" and not m.outcome:
            if self._s["aroundReview"]:
                self._set("aroundReview", {}, self.aroundReviewChanged)
            self._around_review_key = None
            return
        key = (m.past_trails, m.seg_trail, m.discovered, m.linked_trails, self._map_view)
        if self._around_review_key is not None and all(
            a is b for a, b in zip(key, self._around_review_key, strict=True)
        ):
            return
        self._around_review_key = key
        models = self._around_model_faces() if self._map_view == "3d" else None
        view = review_for_view(ar.review_view(m, models), models)
        self._set("aroundReview", view, self.aroundReviewChanged)

    def _around_model_faces(self) -> dict[str, list]:
        """3-D models per (kind, state) for the "around you" view - built once (theme tokens are constant)."""
        if not self._around_models:
            from .map3d import live

            th = self._theme3d()
            for kind in ("generator", "exit_gate", "pallet", "vault"):
                for state in ("", "completed") if kind == "generator" else ("",):
                    self._around_models[ar.model_key(kind, state)] = live.find_model(kind, state, th)
        return self._around_models

    def _map3d(self, snap: AppSnapshot, mode: str) -> dict[str, Any]:
        from .map3d import live

        mp = snap.match.map
        if mp is None or not mp.floors:
            self._map3d_keys = {}
            return dict(EMPTY_MAP3D)
        th = self._theme3d()
        pose = snap.match.pose
        dot = map3d_dot(pose)
        keys = self._map3d_keys
        out = dict(self._s["map3d"]) if self._s["map3d"].get("id") == mp.id else dict(EMPTY_MAP3D)
        t0 = time.perf_counter()
        changed = []
        # the map: its roof comes off the building the dot is in (only with a dot; an area is not a place)
        pos = (float(pose.x), float(pose.y)) if dot and pose is not None and not mp.is_multi_floor else None
        home = next((st.id for st in mp.structures if pos is not None and _inside(pos, st.polygon_m)), "")
        kb = (id(mp), self._map_tiles, home)
        if keys.get("base") != kb:
            keys["base"] = kb
            out["zReserve"] = live.z_reserve(mp)
            out["base"] = live.base_layer(mp, th, level=None, reference=self._map_tiles, pos_m=pos if home else None)
            changed.append("base")
        # spots and the finds with a pin: the same lists the 2-D layers draw from
        spots = map3d_spots(self._s["gens"], self._s["gates"])
        disc = self._s["discovered"] or {}
        finds = (
            map3d_finds(disc.get("items") or [])
            if disc.get("frame") == "map" and not (pose is not None and pose.relative) and mode != "loading"
            else []
        )
        ko = (id(mp), tuple(spots), tuple(finds))
        if keys.get("objects") != ko:
            keys["objects"] = ko
            out["objects"] = live.object_layer(mp, th, spots, finds)
            # the generators standing as models: their 2-D badge stands on the model's top
            out["models"] = [sp.id for sp in spots if sp.kind == "generator"]
            changed.append("objects")
        # observed walls: on the map only with a dot, else in the inset in the route frame
        obs = getattr(self, "_observed", None)
        at, xf_key = "", None
        if obs is not None and (obs.walls or obs.cells):
            if dot and pose is not None and route_to_map(0.0, 0.0, pose) is not None:
                o, ux = route_to_map(0.0, 0.0, pose), route_to_map(1.0, 0.0, pose)
                at = "map"
                xf_key = (round(o[0] * 4), round(o[1] * 4), round(math.degrees(math.atan2(ux[1] - o[1], ux[0] - o[0]))))  # type: ignore[index]
            else:
                at = "inset"
        kw = (getattr(obs, "seq", None), at, xf_key)
        if keys.get("walls") != kw:
            keys["walls"] = kw
            if at == "map":
                out["walls"], out["inset"] = live.wall_layer(obs, th, lambda x, y: route_to_map(x, y, pose)), []
            elif at == "inset":
                out["walls"], out["inset"] = [], live.wall_layer(obs, th, None)
            else:
                out["walls"], out["inset"] = [], []
            changed.append("walls")
        if not changed and out.get("id") == mp.id:
            return self._s["map3d"]
        ms = (time.perf_counter() - t0) * 1000.0
        out.update(
            {
                "on": True,
                "id": mp.id,
                **live.view_params(),
                "w": float(mp.width_m or 96.0),
                "h": float(mp.height_m or 96.0),
                "floors": live.floors_of(mp),
                "wallsAt": at,
                "ms": round(ms, 2),
            }
        )
        log.debug("map3d rebuilt %s in %.1f ms", "+".join(changed), ms)
        return out

    def _map3d_at(self, pose: Any) -> dict[str, Any]:
        """Where the player is in the ROUTE frame, and facing where (for the inset). Empty without walls."""
        obs = getattr(self, "_observed", None)
        if obs is None or pose is None or self._s["map3d"].get("wallsAt") != "inset":
            return {}
        if pose.relative:
            rx, ry = _f(pose.x), _f(pose.y)
            hd = _f(pose.heading_deg)
        elif pose.rel_xy is not None:
            rx, ry = _f(pose.rel_xy[0]), _f(pose.rel_xy[1])
            hd = (_f(pose.heading_deg) - _f(pose.psi_deg)) % 360.0
        else:
            return {}
        return {"x": round(rx, 2), "y": round(ry, 2), "heading": round(hd, 1)}

    def _theme3d(self) -> dict[str, object]:
        th = getattr(self, "_theme_cache", None)
        if th is None:
            from .theme import theme

            th = self._theme_cache = theme(self._app.settings.ui.palette)
        return th

    @Slot(str, int, float, result="QVariantMap")
    def map3dFor(self, map_id: str, level: int, yaw: float = 0.0) -> dict[str, Any]:
        """The 3-D map of any map for the Maps page: the map with its reference layout and the spots learned from
        the player's trials. ``level``: the floor shown on a two-floor map (-1 = not chosen: every floor a ghost).
        ``yaw``: the page's turn (degrees; dragging turns the model, a double-click resets it to 0)."""
        reg = getattr(self._app, "maps", None) or self._app.registry
        try:
            mp = reg.get(map_id) if map_id and map_id in reg else None
        except Exception:
            mp = None
        if mp is None or not mp.floors:
            return dict(EMPTY_MAP3D)
        th = self._theme3d()
        t0 = time.perf_counter()
        return page_map3d(mp, th, level, yaw, t0)

    def _registry_map(self, map_id: str) -> MapData | None:
        reg = self._app.registry
        try:
            return reg.get(map_id) if map_id and map_id in reg else None
        except Exception:
            return None

    def _player(self, snap: AppSnapshot) -> dict[str, Any]:
        # a method on purpose: tests call it on a stand-in with ``_s``, and qa_scenes' bridge overrides it
        return player_view(snap.match.pose, self._s["map"].get("w"))

    def _library(self, snap: AppSnapshot) -> dict[str, Any]:
        reg = self._app.registry
        maps = sorted(reg.available(), key=lambda m: (m.realm, m.name))
        rough = bool(calibration_view_dict(snap.calibration).get("rough", True))
        now = time.monotonic()
        if now - getattr(self, "_forecast_stamp_t", -1e9) >= FORECAST_STAMP_S:  # a stat round every few seconds
            self._forecast_stamp_t = now
            try:
                from ..config.paths import knowledge_dir, recordings_dir

                self._forecast_stamp = forecast_stamp(snap.learn.maps, knowledge_dir() / "labels", recordings_dir())
            except Exception:
                self._forecast_stamp = ()
        stamp = getattr(self, "_forecast_stamp", ())
        key = (tuple((p, p.basis) for p in snap.learn.maps), rough, len(maps), stamp)
        if getattr(self, "_training_key", None) != key:  # only when what it is built from changed
            self._training_key = key
            self._training = map_training(maps, snap.learn.maps, rough)
            try:  # the "How close are you?" card (learning/forecast.py): never costs the page its library
                from ..config.paths import knowledge_dir, recordings_dir

                pts, wait = route_sources(snap.learn.maps, knowledge_dir() / "labels", recordings_dir())
                self._forecast = map_forecast(maps, snap.learn.maps, rough, points=pts, waiting=wait)
            except Exception:
                log.exception("forecast failed")
                self._forecast = {}
        lib = library_view(snap, maps, self._training)
        lib["forecast"] = getattr(self, "_forecast", {})
        return lib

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
    regions = Property("QVariantList", lambda self: self._s["regions"], notify=regionsChanged)
    terror = Property("QVariantMap", lambda self: self._s["terror"], notify=terrorChanged)
    hud = Property("QVariantMap", lambda self: self._s["hud"], notify=hudChanged)
    library = Property("QVariantMap", lambda self: self._s["library"], notify=libraryChanged)
    underlay = Property("QVariantMap", lambda self: self._s["underlay"], notify=underlayChanged)
    activity = Property("QVariantMap", lambda self: self._s["activity"], notify=activityChanged)
    learn = Property("QVariantMap", lambda self: self._s["learn"], notify=learnChanged)
    paneOpacity = Property(float, lambda self: self._pane_opacity, notify=paneOpacityChanged)
    paneOpacityMin = Property(float, lambda self: PANE_OPACITY_MIN, constant=True)
    paneOpacityMax = Property(float, lambda self: PANE_OPACITY_MAX, constant=True)
    paneSize = Property(int, lambda self: self._pane_size, notify=paneSizeChanged)
    paneSizeSteps = Property("QVariantList", lambda self: list(PANE_SIZE_STEPS), constant=True)
    pickableMaps = Property("QVariantList", lambda self: self._pickable_maps, constant=True)
    # Window mode is a normal window: interactions are simply on (click-through is an overlay thing).
    # Click-through is an overlay-in-a-trial thing: a window simply takes clicks, and outside trials
    # the overlay takes them too (drag it by its header to position it).
    clickThrough = Property(bool, lambda self: self._ct, notify=uiChanged)
    paneMode = Property(str, lambda self: self._pane_mode, notify=paneChanged)
    paneWindow = Property(str, lambda self: self._pane_window, notify=paneChanged)
    paneVisible = Property(bool, lambda self: self._pane_visible, notify=paneChanged)
    mapCallouts = Property(str, lambda self: self._map_callouts, notify=mapDetailChanged)  # clock | zones | off
    mapTiles = Property(bool, lambda self: self._map_tiles, notify=mapDetailChanged)
    lockZoom = Property(bool, lambda self: self._lock_zoom, notify=mapDetailChanged)
    mapView = Property(str, lambda self: self._map_view, notify=mapDetailChanged)  # 2d | 3d
    paneCenter = Property(str, lambda self: self._pane_center, notify=mapDetailChanged)  # you | map
    around = Property("QVariantMap", lambda self: self._s["around"], notify=aroundChanged)
    aroundAt = Property("QVariantMap", lambda self: self._s["aroundAt"], notify=aroundAtChanged)
    scanView = Property("QVariantMap", lambda self: self._s["scanView"], notify=scanViewChanged)
    scanSwitch = Property(str, lambda self: norm_scan(self._app.settings.ui.scan_view), notify=scanViewChanged)
    aroundOn = Property(bool, lambda self: self._s["aroundOn"], notify=aroundOnChanged)
    # earlier segments' trails a relink brought back (route frame of the current segment), and the whole trial's own
    # route after it ended (ui/around.py linked_view / review_view)
    # 1.0 = between beats .. 0.45 = the low of a beat (10 Hz steps while a heartbeat is heard, else 1.0)
    heartBeat = Property(float, lambda self: self._s["heartBeat"], notify=heartBeatChanged)
    # the open piece of the segment's trail (to the dot, which QML joins with a line) and the edge pointers
    aroundHead = Property("QVariantList", lambda self: self._s["aroundHead"], notify=aroundHeadChanged)
    aroundArrows = Property("QVariantList", lambda self: self._s["aroundArrows"], notify=aroundArrowsChanged)
    aroundLinked = Property("QVariantList", lambda self: self._s["aroundLinked"], notify=aroundLinkedChanged)
    aroundReview = Property("QVariantMap", lambda self: self._s["aroundReview"], notify=aroundReviewChanged)
    # the 3-D map's layers for the pane (ui/map3d/live.py), rebuilt on change only; and where the player is in
    # the ROUTE frame (the "around you" inset moves its content, it never rebuilds it per frame)
    map3d = Property("QVariantMap", lambda self: self._s["map3d"], notify=map3dChanged)
    map3dAt = Property("QVariantMap", lambda self: self._s["map3dAt"], notify=map3dAtChanged)
    quitting = Property(bool, lambda self: getattr(self, "_quitting", False), notify=quittingChanged)
    calibration = Property("QVariantMap", lambda self: self._s["calibration"], notify=calibrationChanged)
    discovered = Property("QVariantMap", lambda self: self._s["discovered"], notify=discoveredChanged)
    # how good the position and data are, always (ui/quality.py): level 0-3, words, basis, what helps now
    quality = Property("QVariantMap", lambda self: self._s["quality"], notify=qualityChanged)
    # finds of this trial the pane does NOT draw (no position earned yet): {"generator": n, "exit_gate": m}
    noted = Property("QVariantMap", lambda self: self._s["noted"], notify=notedChanged)
    routes = Property("QVariantMap", lambda self: self._s["routes"], notify=routesChanged)
    playback = Property("QVariantMap", lambda self: self._s["playback"], notify=playbackChanged)
    sights = Property("QVariantMap", lambda self: self._s["sights"], notify=sightsChanged)
    sightsLine = Property(str, lambda self: self._s["sightsLine"], notify=sightsChanged)
    playPos = Property(float, lambda self: self._play_pos, notify=playPosChanged)
    playing = Property(bool, lambda self: self._playing, notify=playStateChanged)
    playSpeed = Property(float, lambda self: self._play_speed, notify=playStateChanged)
    # False while a trial is loading or running: watching back waits (Routes is only ever outside a trial)
    playAllowed = Property(bool, lambda self: self._play_allowed, notify=playStateChanged)
    playFrame = Property(int, lambda self: self._play_frame, notify=playFrameChanged)  # 0 = no frame
    playCursor = Property("QVariantMap", lambda self: self._s["playCursor"], notify=playCursorChanged)
    frameProvider = Property(bool, lambda self: self._frame_provider, notify=playFrameChanged)
    # the route editor: bumped when a session changed by itself (ask routeEdit(key, "view") again), and the keys of
    # the routes with unsaved work (the list tags them "Not saved")
    editSeq = Property(int, lambda self: self._edit_seq, notify=editSeqChanged)
    editDirty = Property("QVariantList", lambda self: self._unsaved(), notify=editSeqChanged)
    # closing with unsaved routes: N = the question is up ("Save N changed routes?"), -1 = saving them, then quitting
    quitAsk = Property(int, lambda self: self._quit_ask, notify=quitAskChanged)
    routesHintDone = Property(bool, lambda self: bool(self._app.settings.ui.routes_hint_done), notify=routesHintChanged)
    keepMediaGb = Property(float, lambda self: self._keep_media, notify=keepMediaChanged)
    footageOptions = Property("QVariantList", lambda self: list(FOOTAGE_GB), constant=True)
    dpcMin = Property(float, lambda self: DPC_MIN, constant=True)
    dpcMax = Property(float, lambda self: DPC_MAX, constant=True)
    isDemo = Property(bool, lambda self: self._app.mode == "demo", constant=True)
    # The dashboard stays up during a trial (settings.ui.dashboard_in_trial, the default since
    # 2026-12-14: the map picker and the trial controls are there). With the setting off a detected trial
    # hides it so only the pane remains - except demo trials and trials started by hand (the Stop button).
    showDashboardInMatch = Property(
        bool,
        lambda self: (
            bool(self._app.settings.ui.dashboard_in_trial)
            or self._app.mode == "demo"
            or bool(self._s["hud"].get("trialManual"))
        ),
        notify=hudChanged,
    )
    dashboardInTrial = Property(bool, lambda self: bool(self._app.settings.ui.dashboard_in_trial), notify=hudChanged)
    # ... and when the player starts the app a second time: that launch only asks this copy for its
    # dashboard (core/single_instance.py). Until the trial is over; afterwards it shows anyway.
    dashboardForced = Property(bool, lambda self: self._dash_forced, notify=dashboardChanged)
    genHotkey = Property(str, lambda self: self._hotkey_name("generator"), constant=True)
    gateHotkey = Property(str, lambda self: self._hotkey_name("exit_gate"), constant=True)
    noteHotkey = Property(str, lambda self: self._hotkey_name("note"), constant=True)
    floorHotkey = Property(str, lambda self: self._hotkey_name("floor_change"), constant=True)
    # how long a key's confirmation stays (the pane's toast fades out over its last 400 ms)
    markFlashMs = Property(int, lambda self: int(MARK_FLASH_S * 1000), constant=True)
    paneHotkey = Property(str, lambda self: self._hotkey_name("minimap"), constant=True)  # show / hide the minimap
    # the pane's key strip: [{key, kind}] in key order, from the live keymap (read once, like the names above)
    paneKeys = Property("QVariantList", lambda self: pane_keys(self._app.keymap.hotkeys), constant=True)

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
        self._click_through = bool(on)
        self._update_click_through()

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

    @Slot(int)
    def setPaneSize(self, value: int) -> None:
        """Dashboard size switch: snaps to a step, the overlay takes it at once (ui/pane_window.py
        keeps its anchored corner on the screen), saved to settings.json shortly after by the app."""
        v = snap_pane_size(value)
        if v == self._pane_size:
            return
        self._pane_size = v
        self._app.settings.ui.pane_size = v
        self.paneSizeChanged.emit()
        self._save_timer.start()

    # ---- the pane: when it is shown and as what
    @Slot(str)
    def setPaneMode(self, value: str) -> None:
        """Auto | On | Off (dashboard pane card and rail). Applies at once, saved shortly after."""
        v = norm_pane_mode(value)
        self._dismissed = False  # an explicit choice always wins over a closed window
        self._key_show = None  # ... and over the key
        if v != self._pane_mode:
            log.info("minimap: %s -> %s (ui mode %s)", self._pane_mode, v, self._s["mode"])
            self._pane_mode = v
            self._app.settings.ui.pane_mode = v
            self.request_save()
            self.paneChanged.emit()
        self._update_pane_visible()

    @Slot()
    def cyclePaneMode(self) -> None:
        """Rail button: Auto -> On -> Off -> Auto."""
        self.setPaneMode(PANE_MODES[(PANE_MODES.index(self._pane_mode) + 1) % len(PANE_MODES)])

    @Slot()
    def togglePane(self) -> None:
        """The in-game minimap key (F7 by default): show or hide the pane NOW. It never changes the
        saved Auto / On / Off choice (that is the dashboard's switch): the wish lasts until the next
        press, the start of the next trial or the return to the menus. As a shortcut to the switch it
        left the minimap Off for good after one press, with the dashboard hidden during trials."""
        want = not self._pane_visible
        by_mode = pane_visible(self._pane_mode, self._s["mode"])
        self._dismissed = False
        self._key_show = None if want == by_mode else want
        log.info(
            "minimap key: %s for now (saved choice %s, ui mode %s)",
            "shown" if want else "hidden",
            self._pane_mode,
            self._s["mode"],
        )
        self._update_pane_visible()

    @Slot(str)
    def setPaneWindow(self, value: str) -> None:
        """Overlay | Window. The window controller re-creates the window styles live (no restart)."""
        v = norm_pane_window(value)
        if v == self._pane_window:
            return
        self._pane_window = v
        self._app.settings.ui.pane_window = v
        self.request_save()
        self._update_click_through()  # first: a window is never click-through, the switch reads it
        self.paneChanged.emit()

    # ---- map detail: callout labels and the tile layer (pane + dashboard maps), applied live, saved
    @Slot(str)
    def setMapCallouts(self, value: str) -> None:
        v = norm_map_callouts(value)
        if v == self._map_callouts:
            return
        self._map_callouts = v
        self._app.settings.ui.map_callouts = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(bool)
    def setMapTiles(self, on: bool) -> None:
        v = bool(on)
        if v == self._map_tiles:
            return
        self._map_tiles = v
        self._app.settings.ui.map_tiles = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(bool)
    def setLockZoom(self, on: bool) -> None:
        """The pane zooms in a little while a LOCKED dot is shown (True) or never (False)."""
        v = bool(on)
        if v == self._lock_zoom:
            return
        self._lock_zoom = v
        self._app.settings.ui.lock_zoom = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(str)
    def setMapView(self, view: str) -> None:
        """The map drawn top-down ("2d") or oblique ("3d") on the Maps page and the pane."""
        v = norm_map_view(view)
        if v == self._map_view:
            return
        self._map_view = v
        self._app.settings.ui.map_view = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(str)
    def setPaneCenter(self, center: str) -> None:
        """In a trial without a LOCKED dot the pane centres on the player ("you") or shows the map ("map")."""
        v = ar.norm_center(center)
        if v == self._pane_center:
            return
        self._pane_center = v
        self._app.settings.ui.pane_center = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(str)
    def setScanView(self, v: str) -> None:
        """The Live page's scan on / off (``ui.scan_view``); off drops its memory at the next tick."""
        v = norm_scan(v)
        if v == norm_scan(self._app.settings.ui.scan_view):
            return
        self._app.settings.ui.scan_view = v
        self.request_save()
        self.scanViewChanged.emit()

    @Slot(bool, int, int)
    def setScanShown(self, shown: bool, w: int, h: int) -> None:
        """From the Live page: the scan is on screen (page visible, window not minimised) at w x h device px."""
        self._scan.shown = bool(shown)
        self._scan.size = (max(1, int(w)), max(1, int(h)))

    @Slot(bool)
    def setDashboardInTrial(self, on: bool) -> None:
        """Keep the dashboard open during detected trials (True) or leave only the minimap (False)."""
        if bool(on) == bool(self._app.settings.ui.dashboard_in_trial):
            return
        self._app.settings.ui.dashboard_in_trial = bool(on)
        self.request_save()
        self.hudChanged.emit()

    @Slot()
    def showDashboard(self) -> None:
        """Show the dashboard even though a detected trial hides it (a second launch asked for it).
        Only DURING a trial is there anything to override: asked for in the menus, the flag would
        stay set and keep the dashboard up through the whole next trial (review 5)."""
        if self._s["mode"] in ("loading", "match") and not self._dash_forced:
            self._dash_forced = True
            self.dashboardChanged.emit()

    def _unsaved(self) -> list[str]:
        """Routes with work nobody saved: open sessions that changed, and drafts of an earlier run not opened yet."""
        return sorted({k for k, e in self._editors.items() if e.dirty} | set(self._drafts))

    def _disk_drafts(self) -> dict[str, dict[str, Any]]:
        drafts = {k: v for k, v in self._drafts.items() if k not in self._editors or k in self._saving}
        drafts.update({k: draft_of(e) for k, e in self._editors.items() if e.dirty})
        return drafts

    @Slot()
    def requestQuit(self) -> None:
        """The PLAYER ends the app (the dashboard's X): with unsaved routes the dashboard asks once, in its own style
        ("Save 1 changed route?  Save / Discard / Keep open" - ``answerQuit``), never through a system dialog."""
        if self._quit_ask != 0:
            return  # already asking / saving
        n = len(self._unsaved())
        if n and not getattr(self, "_quitting", False):
            self._quit_ask = n
            self.quitAskChanged.emit()
            return
        self.quitNow()

    @Slot(str)
    def answerQuit(self, choice: str) -> None:
        """The answer to "Save N changed routes?": "save" (all of them, then quit), "discard" (quit without them),
        "keep" (back to the app)."""
        if self._quit_ask <= 0:
            return
        if choice == "keep":
            self._quit_ask = 0
            self.quitAskChanged.emit()
            return
        if choice not in ("save", "discard"):
            return
        if choice == "save":
            if not self._play_allowed:  # a trial: nothing is saved (or re-learned) now - all of it stays a draft
                write_drafts(user_dir(), self._disk_drafts())
                self._end_app()
                return
            n = len(self._unsaved())
            for k in self._unsaved():
                self._save_unsaved(k)
            # quit once the saves are written (refresh); -N: the bar says "Saving N routes..."
            self._quit_ask, self._quit_after_save, self._quit_save_t0 = -max(1, n), True, time.monotonic()
            self.quitAskChanged.emit()
            return
        for k in self._unsaved():
            self._editors.pop(k, None)
        self._drafts.clear()
        self._drafts_open.clear()
        write_drafts(user_dir(), {})
        self._end_app()

    def _save_unsaved(self, key: str) -> None:
        sess = self._editors.get(key)
        if sess is not None:
            if sess.dirty:
                self.saveRoute(key)
            return
        draft = self._drafts.get(key)
        if draft is None or "#" not in key:
            return
        session, trial = key.rsplit("#", 1)
        a = save_args_of_draft(draft)
        self._saving.setdefault(key, []).append((None, "", False, draft))  # the draft stays in _drafts until written
        self._place(session, int(trial), (a["x0"], a["y0"], a["psi"]), a["scale"], a["pins"], _extra(a), key=key)

    def quitNow(self) -> None:
        """End the app WITHOUT asking (the quit.request file, the recorder's hand-over, a finished screenshot run):
        unsaved routes are kept on disk as drafts and offered at the next start."""
        drafts = self._disk_drafts()
        if drafts or self._drafts_open:
            write_drafts(user_dir(), drafts)
        self._end_app()

    def _end_app(self) -> None:
        """Marks the app as quitting first, so the pane window (which otherwise answers a close by hiding) lets go -
        a vetoed close would cancel the quit and leave the process running with no window to close it from.
        The quit watch starts here (core/hang_watch.py: stacks of every thread if the teardown hangs), and if Qt still
        cancels the quit, ``_quit_anyway`` leaves the event loop ``QUIT_FALLBACK_S`` later."""
        from PySide6.QtCore import QCoreApplication

        from ..core import hang_watch

        hang_watch.arm("the app was asked to end (the dashboard's X, quit.request or the recorder's hand-over)")
        self._quitting = True
        self.quittingChanged.emit()
        QCoreApplication.quit()
        if self._quit_fallback is None:
            self._quit_fallback = QTimer(self)
            self._quit_fallback.setSingleShot(True)
            self._quit_fallback.timeout.connect(self._quit_anyway)
            self._quit_fallback.start(int(QUIT_FALLBACK_S * 1000))

    def _quit_anyway(self) -> None:
        """Still in the event loop although the app was told to end: a window refused its close and Qt cancelled the
        quit. Leave the loop directly (``exit`` does not ask the windows again)."""
        from PySide6.QtCore import QCoreApplication

        log.warning("quit: still running %.0f s after the quit was asked for (a window refused to close) - leaving "
                    "the event loop anyway", QUIT_FALLBACK_S)  # fmt: skip
        QCoreApplication.exit(0)

    @Slot()
    def dismissPane(self) -> None:
        """The player closed the pane WINDOW: hide it until the next trial (or the next explicit
        choice). Closing an always-on window means "not always": back to Auto, hidden for now."""
        if self._pane_mode == "on":
            self._pane_mode = "auto"
            self._app.settings.ui.pane_mode = "auto"
            self.request_save()
            self.paneChanged.emit()
        self._dismissed = True
        self._update_pane_visible()

    def request_save(self) -> None:
        """Write settings.json once, shortly after the last change (slider drags, window moves)."""
        self._save_timer.start()

    # ---- mouse turn rate (Calibrate page)
    @Slot(str, str, result=bool)
    def setTurnRate(self, text: str, unit: str) -> bool:
        """The player's own turn rate ("turn" = counts per full turn, "deg" = degrees per count).
        False = not a plausible number (nothing changes). Saving + re-applying runs off the Qt thread."""
        dpc = parse_turn_rate(text, unit)
        if dpc is None:
            return False
        self._run(self._app.set_turn_rate_override, dpc, name="ui.turn_rate")
        return True

    @Slot(str, str, result=float)
    def parseTurnRate(self, text: str, unit: str) -> float:
        """Live preview for the field: degrees per count, or -1 when it is not a plausible number."""
        dpc = parse_turn_rate(text, unit)
        return -1.0 if dpc is None else dpc

    @Slot()
    def clearTurnRate(self) -> None:
        """Back to the learned (or placeholder) value."""
        self._run(self._app.set_turn_rate_override, None, name="ui.turn_rate")

    # ---- routes (Routes page): file I/O and re-learning, never on the Qt thread
    @Slot()
    def refreshRoutes(self) -> None:
        self._routes_job(None)

    @Slot(str, int, float, float, float)
    @Slot(str, int, float, float, float, float)
    @Slot(str, int, float, float, float, float, "QVariantList")
    def placeRoute(
        self, session: str, trial: int, x0: float, y0: float, psi_deg: float, scale: float = 1.0, pins: Any = ()
    ) -> None:
        vals = (_f(x0, float("nan")), _f(y0, float("nan")), _f(psi_deg, float("nan")))
        size = _f(scale, float("nan"))
        if not session or not all(math.isfinite(v) for v in (*vals, size)) or size <= 0.0:
            return
        self._place(session, int(trial), vals, size, pins_from(_plain(pins)), {})

    def _place(
        self, session: str, trial: int, vals: tuple[float, float, float], size: float, moved: Any,
        extra: dict[str, Any], *, dpc: Any = "drawn", key: str = "",
    ) -> None:  # fmt: skip
        """Save a placement off the Qt thread (``place_trial``) with the turn rate of the line DRAWN (the placement
        is only true for that shape; the timed line is the one drawn, the list may be newer - a digest)."""
        if dpc == "drawn":
            key = f"{session}#{int(trial)}"
            item = next((r for r in self._s["routes"].get("items", []) if r.get("key") == key), None)
            dpc = (item or {}).get("dpc") or None
            if self._pb_data is not None and self._pb_key == key and self._pb_data.dpc > 0.0:
                dpc = self._pb_data.dpc
        knowledge = self._app.knowledge  # the closure runs on a worker thread: no reference to self
        digest = getattr(self._app, "digest", None)
        more: dict[str, Any] = {"pins": tuple(moved)} if moved else {}
        more.update({k: v for k, v in extra.items() if v})

        def place() -> None:
            from ..learning import placement

            placement.place_trial(knowledge, session, int(trial), *vals, scale=size, dpc=dpc, **more)
            if moved and digest is not None:
                digest.request()  # look at the stretches between them now, not at the next poll

        self._routes_job(place, key=key)

    @Slot(str, int)
    def unplaceRoute(self, session: str, trial: int) -> None:
        if not session:
            return
        # the player took the route off the map: their edits go with it (the page opens it afresh)
        if self._editors.pop(f"{session}#{int(trial)}", None) is not None:
            self._bump_edit()
        self._drop_draft(f"{session}#{int(trial)}")
        knowledge = self._app.knowledge

        def unplace() -> None:
            from ..learning import placement

            placement.unplace_trial(knowledge, session, int(trial))

        self._routes_job(unplace)

    @Slot(str, int, bool)
    def rejectRoute(self, session: str, trial: int, on: bool) -> None:
        """The recording is no good: nothing is learned from it any more (``on=False``: use it again). Nothing is
        deleted, and unsaved edits stay with it."""
        if not session:
            return
        knowledge = self._app.knowledge
        digest = getattr(self._app, "digest", None)
        key = f"{session}#{int(trial)}"
        if not on:
            self._sights_off.discard(key)
        else:
            # its pictures leave the page with it, served and answerable no longer (asked again when it is used again)
            self._sights_off.add(key)
            if self._s["sights"]["key"] == key:
                self._sights_seq += 1  # (a pick still running is not shown)
                self._drop_sights()
                self._show_sights(key, "none", [])

        def reject() -> None:
            from ..learning import placement

            placement.reject_trial(knowledge, session, int(trial), bool(on))
            if digest is not None:
                digest.request()  # the sections it was in are rebuilt in the background

        self._routes_job(reject, failed="Could not save that. Try again.")

    # ---- "What is this?" (Routes page, learning/sights.py): picking and writing off the Qt thread, never in a trial
    @Slot(str, int)
    def openSights(self, session: str, trial: int) -> None:
        """Pick the pictures to ask about for the page's trial. Nothing while a trial is loading or running (asked
        again when it is over); a rejected trial is never asked."""
        if not session:
            self._sights_want = None
            self._show_sights("", "none", [])
            return
        self._sights_want = (session, int(trial))
        key = f"{session}#{int(trial)}"
        if key in self._sights_off:
            self._show_sights(key, "none", [])
            return
        if key == self._s["sights"]["key"] and self._s["sights"]["state"] in ("loading", "ready"):
            return  # the page re-selects its trial whenever the list is read again: the questions hold still
        if not self._play_allowed:
            self._show_sights(key, "waiting", [])
            return
        self._sights_seq += 1
        self._sights_detail = ""
        self._drop_sights()  # picture names repeat from trial to trial: nothing of the last one is answerable now
        self._show_sights(key, "loading", [])
        self._sights_job.submit(kind="open", key=key, session=session, trial=int(trial), seq=self._sights_seq)

    @Slot(str, str)
    def answerSight(self, picture: str, what: str) -> None:
        """The player's answer for one picture of the trial shown ("main_building" | "shack" | "neither" | "unsure").
        Shown at once, written in the background; a write that fails puts the old answer back and says so."""
        from ..learning.sights import WHATS

        row = self._sight_row(picture)
        if row is None or what not in WHATS or not self._play_allowed or not self._sights_ready():
            return
        session, trial = self._sights_want
        before = row.get("what", "")
        row["what"] = what
        self._sights_detail = ""
        self._show_sights(self._s["sights"]["key"], "ready", self._sights_rows)
        self._sights_job.submit(
            kind="answer", key=f"{session}#{trial}", session=session, trial=trial, picture=picture,
            t_ns=int(row["t_ns"]), what=what, picked=str(row.get("picked") or "random"), map_id=self._sights_map,
            before=before,
        )  # fmt: skip

    @Slot(str)
    def takeBackSight(self, picture: str) -> None:
        """Forget the answer for one picture: it is asked again."""
        row = self._sight_row(picture)
        if row is None or not row.get("what") or not self._play_allowed or not self._sights_ready():
            return
        session, trial = self._sights_want
        before = row["what"]
        row["what"] = ""
        self._sights_detail = ""
        self._show_sights(self._s["sights"]["key"], "ready", self._sights_rows)
        self._sights_job.submit(kind="take_back", key=f"{session}#{trial}", session=session, trial=trial,
                                picture=picture, before=before)  # fmt: skip

    def _sights_ready(self) -> bool:
        """The pictures on the page are the ones of the trial that was asked for (not the last trial's while the next
        one's are picked)."""
        want, shown = self._sights_want, self._s["sights"]
        return want is not None and shown["state"] == "ready" and shown["key"] == f"{want[0]}#{want[1]}"

    def _drop_sights(self) -> None:
        """Nothing is offered any more: no picture is served and no answer taken."""
        self._sights_rows = []
        self.sight_pictures.clear()

    def _sight_row(self, picture: str) -> dict[str, Any] | None:
        return next((r for r in self._sights_rows if r.get("picture") == picture), None)

    def _show_sights(self, key: str, state: str, rows: list[dict[str, Any]]) -> None:
        view = sights_view(key, state, rows, self.sight_pictures.seq, detail=self._sights_detail,
                           aspect=self._sights_aspect)  # fmt: skip
        self._set("sights", view, self.sightsChanged)

    def _poll_sights(self) -> None:
        from ..learning.sights import totals_line

        key = self._s["sights"]["key"]
        if not self._play_allowed and self._s["sights"]["state"] != "waiting" and key:
            # a trial began: nothing is asked (or shown) until it is over
            self.sight_pictures.clear()
            self._show_sights(key, "waiting", [])
        elif self._play_allowed and self._s["sights"]["state"] == "waiting" and self._sights_want is not None:
            self.openSights(*self._sights_want)
        for res in self._sights_job.take():
            if isinstance(res.get("totals"), dict):
                self._set("sightsLine", totals_line(res["totals"]), self.sightsChanged)
            kind = res.get("kind")
            if kind == "open" and res.get("seq") == self._sights_seq and res.get("key") == key:
                if not self._play_allowed:
                    continue  # (it is asked again after the trial)
                self._sights_rows = [dict(r) for r in res.get("rows") or []] if res.get("ok") else []
                self._sights_map = str(res.get("map_id") or "")
                self._sights_aspect = float(res.get("aspect") or 0.5625)
                self.sight_pictures.offer(str(res.get("zip") or ""), [r["picture"] for r in self._sights_rows])
                state = "ready" if self._sights_rows else "none"
                self._sights_detail = "" if res.get("ok") else "Could not read this trial's pictures."
                self._show_sights(key, state, self._sights_rows)
            elif kind in ("answer", "take_back") and not res.get("ok") and res.get("key") == key:
                row = self._sight_row(str(res.get("picture")))
                if row is not None:
                    row["what"] = res.get("before", "")
                self._sights_detail = "Could not save that answer. Try again."
                self._show_sights(key, "ready", self._sights_rows)

    # ---- the route editor (Routes page): one slot takes the edit, returns what to draw (docs/UI_DESIGN.md "Routes")
    @Slot(str, str, "QVariantMap", result="QVariantMap")
    def routeEdit(self, key: str, op: str, args: Any = None) -> dict[str, Any]:
        """Apply one gesture / command to the route ``key`` and return what the page draws (``EditSession.view``).

        ``op`` "open" (args: the route list's item) starts or resumes the route's session; "view" only draws. Nothing
        runs while a trial is loading or running (the page says so)."""
        a = args.toVariant() if hasattr(args, "toVariant") else args  # PySide may hand a QJSValue over
        a = dict(a) if isinstance(a, dict) else {}
        if not self._play_allowed:
            return {"ok": False, "key": key, "reason": "Placing waits until the trial is over."}
        sess = self._open_editor(key, a) if op == "open" else self._editors.get(key)
        if sess is None:
            return {"ok": False, "key": key, "reason": ""}
        self._upgrade_editor(sess)
        was = sess.dirty
        if op not in ("open", "view"):
            sess.apply(op, a)
        self._ask(sess)
        out = sess.view()
        if sess.dirty != was:
            self._bump_edit()
        return out

    def _open_editor(self, key: str, item: dict[str, Any]) -> EditSession | None:
        start = item.get("start") if isinstance(item.get("start"), dict) else {}
        placed = item.get("state") == "placed"
        saved = edit_from_start(start) if placed else None
        origin = "placed" if placed else str(item.get("origin") or "centre")
        guess = placed and bool(item.get("guess"))  # on disk is our own guess, accepted
        sess = self._editors.get(key)
        if sess is not None:
            sess.reopen(saved, origin, guess)
        else:
            mp = self._registry_map(str(item.get("mapId", "")))
            data = self._pb_data if self._pb_data is not None and self._pb_data.key == key else None
            if data is not None:
                inp, timed = input_from_playback(data), True
            else:
                inp, timed = (
                    input_from_points([(p["x"], p["y"]) for p in item.get("route", []) if isinstance(p, dict)]),
                    False,
                )
            sess = EditSession(
                key, inp, timed, outline_of(mp), saved, origin=origin, saved_guess=guess,
                box=(float(getattr(mp, "width_m", 0) or 0), float(getattr(mp, "height_m", 0) or 0)),
                untimed_stops=tuple(
                    (float(s.get("x", 0)), float(s.get("y", 0)), str(s.get("what", "")))
                    for s in item.get("stops", []) if isinstance(s, dict)
                ),
            )  # fmt: skip
            if saved is None:  # not placed: where it starts (the suggestion or the middle), as the opening state
                sess.set_opening(edit_from_start(start))
            if data is not None:
                self._editor_timed(sess, data)
            draft = self._drafts.pop(key, None)
            if draft is not None:  # unsaved work of an earlier run: back, unsaved (the file keeps it until then)
                sess.restore_draft(
                    edit_from_start(draft), str(draft.get("saved_at", "")), draft.get("origin") == "proposal"
                )
                self._drafts_open.add(key)
            self._asked.pop(key, None)  # a new session counts its questions from 0 again (review 13)
            self._editors[key] = sess
        # only routes with unsaved work are kept besides the open one
        for k in [k for k, e in self._editors.items() if k != key and not e.dirty]:
            del self._editors[k]
        return sess

    def _editor_timed(self, sess: EditSession, data: PlaybackData) -> None:
        """A session's timed route is there: marks, the escape tail, the automatic placements (off the Qt thread)."""
        marks = tuple((float(m["t"]), str(m["kind"])) for m in data.marks)
        sess.showable, sess.external_asker = showable_from(data), asker_available()
        # this trial's own saved placement must not vote for itself (route_autoplace's learned spots)
        sess.exclude = (data.key.rsplit("#", 1)[0], int(data.start_ns))
        if sess.timed:
            sess.marks, sess.leave_from = marks, exit_from(data)
        else:
            sess.upgrade(input_from_playback(data), marks=marks, leave_from=exit_from(data))
        sess.set_proposals(proposals_from_suggestions(data.suggestions))
        mp = self._registry_map(data.map_id)
        layout = self._app.knowledge.section("map_layout") or {}
        learned = (layout.get("by_map") or {}).get(data.map_id, {}) if isinstance(layout, dict) else {}
        sess.looking = True  # one calm line until it lands; a late result never moves a route the player touched
        self._run(
            self._proposals.run, sess.key, sess.inp, mp, learned, sess.exclude, name="ui.routes.propose"
        )  # the job, not the bridge

    def _ask(self, sess: EditSession) -> None:
        """A question is wanted and the asker is not on it yet: ask_next runs on a worker (plain job, no bridge)."""
        if not sess.guide_wait or self._asked.get(sess.key) == sess.guide_seq:
            return
        self._asked[sess.key] = sess.guide_seq
        mp = self._registry_map(self._pb_data.map_id) if self._pb_data is not None else None
        layout = self._app.knowledge.section("map_layout") or {}
        mid = self._pb_data.map_id if self._pb_data is not None else ""
        learned = (layout.get("by_map") or {}).get(mid, {}) if isinstance(layout, dict) else {}
        self._run(
            self._questions.run, sess.key, sess.guide_seq, sess.inp, mp, learned, sess.edit, sess.proposals,
            sess.showable, sess.exclude, name="ui.routes.ask",
        )  # fmt: skip

    def _upgrade_editor(self, sess: EditSession) -> None:
        data = self._pb_data
        if not sess.timed and data is not None and data.key == sess.key:
            self._editor_timed(sess, data)

    def _poll_proposals(self) -> None:
        asked = self._questions.take()
        if asked is not None:
            key, seq, q, ok = asked
            sess = self._editors.get(key)
            if not ok and sess is not None:
                sess.external_asker = False  # it failed: the page's own order for the rest of this session
                sess.message = "Help could not choose the next moment (the error is in the log): asking in order."
            if sess is not None and sess.set_question(seq, q, asked=ok):
                self._bump_edit()
        got = self._proposals.take()
        if got is None:
            return
        key, props = got
        sess = self._editors.get(key)
        if sess is not None:
            sess.looking = False
            if props:
                sess.set_proposals(props)  # lands on the map only if the player has not interacted at all
            self._bump_edit()

    def _bump_edit(self) -> None:
        self._edit_seq += 1
        self.editSeqChanged.emit()

    @Slot(str)
    def saveRoute(self, key: str) -> None:
        """Save the route ``key`` as the editor has it: the placement, the generators and gates the player put (every
        build reads them), every keyframe, the joins and the splits."""
        sess = self._editors.get(key)
        if sess is None or "#" not in key or not self._play_allowed:
            return
        if sess.saved is None and not sess.can_save:  # our own untouched guess would teach the map itself
            sess.message = (
                "Change the guess, or press \u201cThis is right\u201d, before saving: saving teaches the map."
            )
            self._bump_edit()
            return
        session, trial = key.rsplit("#", 1)
        a = sess.save_args()
        draft = draft_of(sess)
        self._saving.setdefault(key, []).append((sess.saved, sess.origin, sess.saved_guess, draft))
        self._drafts[key] = draft  # on disk until place_trial has returned
        write_drafts(user_dir(), self._disk_drafts())
        self._place(session, int(trial), (a["x0"], a["y0"], a["psi"]), a["scale"], a["pins"], _extra(a), key=key)
        sess.mark_saved()
        self._bump_edit()

    def _take_saves(self) -> None:
        """Finished saves: a written one deletes its draft; a failed one keeps it and the route is unsaved again."""
        done = self._routes.take_saves()
        for key, written in done:
            queue = self._saving.get(key) or [(None, "", False, {})]
            before_saved, before_origin, before_guess, draft = queue.pop(0)
            if not queue:
                self._saving.pop(key, None)
            sess = self._editors.get(key)
            if written:
                if key not in self._saving:
                    self._drafts.pop(key, None)
                    self._drafts_open.discard(key)
                continue
            if sess is not None:
                if not sess.dirty:  # nothing changed since: unsaved again, the draft is the session itself
                    sess.saved, sess.origin, sess.saved_guess = before_saved, before_origin, before_guess
                sess.message = "Could not save that placement: it is kept as unsaved work. Try again."
                if key not in self._saving:
                    self._drafts.pop(key, None)
            elif draft:
                self._drafts[key] = draft
        if done:
            write_drafts(user_dir(), self._disk_drafts())
            self._bump_edit()

    def _drop_draft(self, key: str) -> None:
        """A route saved or taken off the map: its draft of an earlier run is gone from the disk too."""
        if self._drafts.pop(key, None) is not None or key in self._drafts_open:
            self._drafts_open.discard(key)
            write_drafts(user_dir(), self._disk_drafts())

    @Slot(bool)
    def setRoutesHintDone(self, done: bool) -> None:
        if bool(done) != bool(self._app.settings.ui.routes_hint_done):
            self._app.settings.ui.routes_hint_done = bool(done)
            self.request_save()
            self.routesHintChanged.emit()

    @Slot(str, result="QVariantMap")
    def routeMap(self, map_id: str) -> dict[str, Any]:
        """Outline, structures and the reference underlay of any map (the selected route's)."""
        return route_map_view(self._registry_map(map_id), overlays_dir())

    # ---- watching a trial back (Routes page). Loading and decoding run off the Qt thread in plain
    # objects; this side only polls them (refresh) and forwards the player's wishes.
    def install_frame_provider(self, engine: Any) -> None:
        """Serve playback frames to QML as ``image://routeframe/<n>`` (call once, before Main.qml loads)."""
        engine.addImageProvider("routeframe", make_frame_provider(self.frame_store))
        from .scan import make_scan_provider

        # the plain ScanControl, never a closure over the bridge; kept here too, so Python never collects the
        # provider while the QML engine (torn down before the bridge) still uses it
        self._scan_provider = make_scan_provider(self._scan)
        engine.addImageProvider("scan", self._scan_provider)  # image://scan/<seq>
        self._sight_provider = make_sight_provider(self.sight_pictures)  # the plain SightPictures, never the bridge
        engine.addImageProvider("sights", self._sight_provider)  # image://sights/<seq>/<i>
        self._frame_provider = True
        self.playFrameChanged.emit()

    @Slot(str, int)
    def openPlayback(self, session: str, trial: int) -> None:
        """Load a trial for watching back (the Routes page's selection). Cheap when it is the loaded one."""
        if not session:
            return
        key = f"{session}#{int(trial)}"
        if not self._play_allowed:
            # a trial is loading or running (the dashboard stays open by default now): reading a
            # session's events and routes in this interpreter waits until it is over (review 10)
            self._pb_wanted = (session, int(trial))
            return
        self._pb_wanted = None
        if key == self._pb_key and self._s["playback"].get("state") != "unavailable":
            return  # loaded or loading (an unavailable one is tried again: it may be learned by now)
        from ..config.paths import recordings_dir

        self._trial_player.close()
        self._pb_key, self._pb_data, self._pb_path_t = key, None, None
        self._check_geo.pop(key, None)
        self._play_pos, self._playing, self._play_speed = 0.0, False, 1.0
        self.playPosChanged.emit()
        self.playStateChanged.emit()
        self._set("playCursor", {}, self.playCursorChanged)
        self._set("playback", {"state": "loading", "key": key}, self.playbackChanged)
        self._run(self._pb_loader.run, key, session, int(trial), recordings_dir(), name="ui.playback.load")

    @Slot(bool)
    def setPlaybackActive(self, on: bool) -> None:
        """The Routes page is on screen (True) or not: nothing decodes while nobody can see it."""
        self._pb_active = bool(on)
        self._sync_player()

    @Slot()
    def closePlayback(self) -> None:
        self._pb_active = False
        self._sync_player()

    @Slot(bool)
    def setPlaying(self, on: bool) -> None:
        if self._trial_player.is_open:
            self._trial_player.set_playing(bool(on))
            self._poll_player()

    @Slot()
    def togglePlaying(self) -> None:
        self.setPlaying(not self._playing)

    @Slot(float)
    def setPlaySpeed(self, speed: float) -> None:
        if self._trial_player.is_open:
            self._trial_player.set_speed(_f(speed, 1.0))
            self._poll_player()

    @Slot(float)
    def seekPlayback(self, t: float) -> None:
        v = _f(t, float("nan"))
        if self._trial_player.is_open and math.isfinite(v):
            self._trial_player.seek(v)
            self._poll_player()

    @Slot(int)
    def stepPlayback(self, direction: int) -> None:
        """To the previous (direction < 0) or next event on the trial's timeline."""
        if self._pb_data is None or not self._trial_player.is_open:
            return
        t = step_target(self._pb_data.ticks, self._trial_player.position(), int(direction))
        if t is not None:
            self.seekPlayback(t)

    @Slot(str, float, float, float, result="QVariantMap")
    @Slot(str, float, float, float, float, result="QVariantMap")
    @Slot(str, float, float, float, float, "QVariantList", result="QVariantMap")
    def checkPlacement(
        self, key: str, x0: float, y0: float, psi_deg: float, scale: float = 1.0, pins: Any = ()
    ) -> dict[str, Any]:
        """How a placement sits on the map right now (the page asks while the route is moved): generator
        stops inside, the exit-gate mark's distance to the outer wall, the parts of the drawn route that
        leave the outline (index runs into the drawn path) and one plain-language line."""
        vals = (_f(x0, float("nan")), _f(y0, float("nan")), _f(psi_deg, float("nan")), _f(scale, float("nan")))
        geo = self._placement_geo(key) if all(math.isfinite(v) for v in vals) else None
        if geo is None:
            return {"line": "", "level": "none", "outside": [], "gate": {}, "gensIn": 0, "gens": 0}
        *arrays, leave_from = geo
        res = placement_check(*arrays, *vals, leave_from=leave_from)  # ``pins``: old page, ignored (route_bend retired)
        res["gate"] = res["gate"] or {}  # QML: an empty map, never a null
        return res

    def _placement_geo(self, key: str) -> Any:
        geo = self._check_geo.get(key)
        if geo is not None:
            return geo
        import numpy as np

        item = next((r for r in self._s["routes"].get("items", []) if r.get("key") == key), None)
        if item is None:
            return None
        outline = outline_of(self._registry_map(str(item.get("mapId", ""))))
        data = self._pb_data if self._pb_data is not None and self._pb_data.key == key else None
        if data is not None:  # the timed route: exactly the line the page draws, and the player's marks
            path = [(p[0], p[1]) for p in data.path]
            gens = [(s["x"], s["y"]) for s in data.stops if s["what"] == "generator"]
            gates = [(s["x"], s["y"]) for s in data.stops if s["what"] == "exit_gate"]
            gates += [(m["x"], m["y"]) for m in data.marks if m["kind"] == "exit_gate"]
        else:
            path = [(p["x"], p["y"]) for p in item.get("route", [])]
            gens = [(s["x"], s["y"]) for s in item.get("stops", []) if s.get("what") == "generator"]
            gates = [(s["x"], s["y"]) for s in item.get("stops", []) if s.get("what") == "exit_gate"]
        leave = exit_from(data) if data is not None else -1
        geo = (outline, np.array(gens, dtype=float), np.array(gates, dtype=float), np.array(path, dtype=float), leave)
        self._check_geo[key] = geo
        return geo

    def _sync_player(self) -> None:
        """Open the decoder when it may run (page on screen, a trial loaded, no trial in progress),
        close it otherwise - a closed player holds no file and no thread."""
        want = self._pb_active and self._play_allowed and self._pb_data is not None
        if want and not self._trial_player.is_open:
            assert self._pb_data is not None
            self._trial_player.open(self._pb_data, at=self._play_pos)
            self._trial_player.set_speed(self._play_speed)
        elif not want and self._trial_player.is_open:
            self._trial_player.close()
        self._poll_player()

    def _refresh_after_digest(self, state: str) -> None:
        """A digest ENDED: it may have found out why a moved generator was off (and learned spots). Only for a page
        the player is looking at, and never around a trial: a digest held by a loading trial is "waiting", not
        ended, and reading every route then would cost the app its first seconds of it (review 12)."""
        if state == "digesting":
            self._digest_ran = True
        elif state == "idle" and self._digest_ran:
            self._digest_ran = False  # (a page that is not shown asks by itself when it is)
            if self._pb_active and self._play_allowed and self._s["routes"].get("state") in ("ready", "error"):
                self._routes_job(None)

    def _poll_playback(self, mode: str) -> None:
        if self._pb_key and self._pb_data is None:
            got = self._pb_loader.take(self._pb_key)
            if got is not None:
                data, detail = got
                self._pb_data = data
                self._check_geo.pop(self._pb_key, None)
                if data is None:
                    self._set(
                        "playback",
                        {"state": "unavailable", "key": self._pb_key, "detail": detail},
                        self.playbackChanged,
                    )
                else:
                    self._pb_path_t = data.path_t
                    self._set("playback", playback_view(data), self.playbackChanged)
                    sess = self._editors.get(data.key)
                    if sess is not None and not sess.timed:
                        self._editor_timed(sess, data)
                        self._bump_edit()
                self._sync_player()
        allowed = mode == "idle"
        if allowed != self._play_allowed:
            self._play_allowed = allowed
            self.playStateChanged.emit()
            self._sync_player()
            if allowed and self._pb_wanted is not None:
                self.openPlayback(*self._pb_wanted)  # what the page asked for while the trial ran
        elif self._trial_player.is_open:
            self._poll_player()

    def _poll_player(self) -> None:
        if self._trial_player.is_open:
            pos, playing, speed = self._trial_player.state()
        else:
            pos, playing, speed = self._play_pos, False, self._play_speed
        pos = round(pos, 2)
        if pos != self._play_pos:
            self._play_pos = pos
            self.playPosChanged.emit()
        if (playing, speed) != (self._playing, self._play_speed):
            self._playing, self._play_speed = playing, speed
            self.playStateChanged.emit()
        frame = self.frame_store.seq if self._trial_player.is_open and self.frame_store.image() is not None else 0
        if frame != self._play_frame:
            self._play_frame = frame
            self.playFrameChanged.emit()
        if self._pb_data is not None:
            self._set("playCursor", cursor_at(self._pb_data, pos, self._pb_path_t), self.playCursorChanged)

    # ---- footage budget (Learning page): settings.learn.keep_media_gb, applied by the next digest's prune
    @Slot(float)
    def setKeepMediaGb(self, gb: float) -> None:
        v = _f(gb, float("nan"))
        if not math.isfinite(v) or not 1.0 <= v <= 1000.0 or v == self._keep_media:
            return
        self._keep_media = v
        self._app.settings.learn.keep_media_gb = v
        digest = getattr(self._app, "digest", None)
        if digest is not None and hasattr(digest, "keep_media_gb"):
            digest.keep_media_gb = v  # the running learn service prunes against it from its next digest on
        self.request_save()  # written from the app's settings in memory, never by editing the file
        self.keepMediaChanged.emit()

    def _routes_job(self, action: Any, key: str = "", failed: str = "", *, if_changed: bool = False) -> None:
        if not self._routes.begin(is_action=action is not None):
            return  # a refresh is already on its way
        if action is not None:
            cur = dict(self._s["routes"])
            cur["busy"] = True
            self._set("routes", cur, self.routesChanged)
        seq = self._routes.next_seq() if action is not None else 0
        # the job object, not a bound bridge method
        self._run(self._routes.run, action, key, seq, failed, name="ui.routes", if_changed=if_changed)

    @staticmethod
    def _run(fn: Any, *args: Any, name: str, **kwargs: Any) -> None:
        threading.Thread(target=fn, args=args, kwargs=kwargs, name=name, daemon=True).start()

    @Slot()
    def _save_settings(self) -> None:
        from ..config.settings import save_settings

        try:
            save_settings(self._app.settings)
        except OSError:
            log.exception("could not save the UI settings")

    def flush(self) -> None:
        """Write pending settings now (app shutdown). Also stops a trial playback (its decoder thread
        and open video file)."""
        self._pb_active = False
        if self._quit_fallback is not None:
            self._quit_fallback.stop()  # the loop has ended (or a test is done): never an exit() into another loop
        self._trial_player.close()
        self._scan.stop()  # the scan's worker and its memory
        self._sights_job.stop()
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._save_settings()

    @Slot(bool)
    def setLearn(self, on: bool) -> None:
        """Learn / Normal switch. ``App.set_learn`` saves settings and opens or closes the media
        recorder (file I/O, thread joins), so it runs off the Qt thread; the card follows the
        snapshot on the next refresh."""
        threading.Thread(target=self._app.set_learn, args=(bool(on),), name="ui.set_learn", daemon=True).start()


def _extra(a: dict[str, Any]) -> dict[str, Any]:
    """What ``place_trial`` gets besides the placement."""
    keys = ("anchors", "joins", "splits", "origin")
    return {k: a[k] for k in keys if k in a}
