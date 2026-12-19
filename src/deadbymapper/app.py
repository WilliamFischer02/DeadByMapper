"""Composition root: builds the bus, services and models for a run mode and exposes a single
thread-safe ``snapshot()`` for the UI.

Modes
    live    real sensors (Windows): process/window/log/raw-input/capture/audio
    demo    simulated survivor + killer on the Test Arena (no game needed)
    replay  a recorded session replayed in real time through the full pipeline
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, buildinfo
from .config.paths import user_dir
from .config.settings import Settings
from .core.bus import EventBus
from .core.clock import MonotonicClock
from .core.events import (
    CheckpointObserved,
    Event,
    GameProcessChanged,
    GameSettingsObserved,
    GameWindowChanged,
    GenCounterObserved,
    HeadingAnchorObserved,
    InteractionObserved,
    LogEvent,
    LogLine,
    MapAmbiguous,
    MapCandidate,
    MapCleared,
    MapIdentified,
    MatchState,
    MatchStateChanged,
    MotionObserved,
    PlaceObserved,
    PlayerStatusObserved,
    PoseEstimate,
    ScreenObserved,
    ServiceHealth,
    TerrorRadiusObserved,
    Tick,
    TrialCueObserved,
    UserFix,
    UserHeadingFix,
    UserMapOverride,
    UserMark,
    UserMarkGenerator,
    UserTrialControl,
)
from .core.lifecycle import Service, ServiceGroup, ThreadedService
from .input.keymap import KeyMap
from .input.turn_prior import PLACEHOLDER, TurnRatePrior, load_seed, select_prior
from .learn_capture import LearnCapture
from .learning.apply import LearnedRegistry
from .learning.service import LearnService
from .learning.store import KnowledgeStore
from .learning.view import LearnView
from .localization.localizer import Localizer
from .perception.map_identifier import MapIdentifier
from .perception.state_machine import MatchStateMachine
from .recording.media import MediaRecorder
from .recording.media_replay import ReplayAudioSource, ReplayFrameSource, ReplayTimebase, first_media_ns
from .recording.recorder import SessionRecorder
from .world.map_registry import MapRegistry
from .world.match_model import MatchModel, MatchSnapshot

log = logging.getLogger(__name__)

TEST_MAP_ID = "test_realm.test_arena"
# The optical-flow yaw may NOT refine the turn scale live yet (review 3, 2026-11-10): its gain is learned
# as flow-per-count / LEARNED deg-per-count, so live it always reports a turn scale of ~1.0 - it cannot
# see an error in the learned rate, yet it narrows the turn-scale belief to ~4 %. An over-confident turn
# rate is what produced false LOCKED before. Switch on only with a false-LOCKED bench row that has the
# flow gain armed and the turn rate biased (docs/LOCALIZATION.md); the benches run without it today.
FLOW_TURN_SCALE_ENABLED = False
# Game settings whose change can move the mouse turn rate (input/turn_prior.py settings key).
TURN_RATE_SETTINGS = frozenset(
    {"SurvivorMouseSensitivity", "FieldOfView", "bEnableMouseSmoothing", "ini.Input", "FrameRateLimit", "FPSLimitMode"}
)

# Observations the live pipeline produces itself when a replayed session carries picture and sound;
# their recorded copies are skipped so each moment is seen once (by today's detectors).
REDERIVED_IN_MEDIA_REPLAY: tuple[type, ...] = (
    ScreenObserved,
    MapCandidate,
    MapIdentified,
    MapCleared,
    MapAmbiguous,
    GenCounterObserved,
    InteractionObserved,
    CheckpointObserved,
    PlayerStatusObserved,
    PlaceObserved,
    MotionObserved,
    HeadingAnchorObserved,
    TerrorRadiusObserved,
    TrialCueObserved,
    ServiceHealth,
    LogLine,
    LogEvent,
)


@dataclass(frozen=True, slots=True)
class CalibrationView:
    """Mouse turn rate as the localizer uses it, and where the number comes from."""

    # "settings" (typed in by the player) | "learned" (for these game settings) | "carried" (learned for
    # other settings, transferred with extra uncertainty) | "seed" (shipped, measured on the developer's
    # recordings) | "placeholder" (nothing known) | "simulator"  - input/turn_prior.py
    source: str = "placeholder"
    deg_per_count: float = 0.0
    counts_per_turn: float = 0.0  # mouse counts for a full 360 degrees
    rel_sigma: float | None = None  # relative 1-sigma given to the localizer (0.15 = +-15 %); None: placeholder/typed
    settled: bool = False  # learned AND tight enough to stop worrying about
    trials: int = 0  # the player's own trials the value is based on (0 for seed / placeholder)
    game_sensitivity: str = ""  # the game's mouse sensitivity / FOV this value belongs to
    game_fov: str = ""
    detail: str = ""  # one line: where the number comes from and what was assumed (transfers)
    from_key: str = ""  # the knowledge / seed settings key it came from
    capped: bool = False  # the honest sigma is wider than the localizer accepts: handed out at the cap
    rel_sigma_raw: float | None = None  # the honest sigma before the cap
    game_smoothing: str = ""  # MouseSmoothing field of the settings key: on | off | default | ?
    game_frame_cap: str = ""  # FrameRateCap field: fps | none | ?


@dataclass(frozen=True, slots=True)
class AppSnapshot:
    version: str
    mode: str
    game_running: bool
    platform: str | None
    window: tuple[int, int, int, int] | None
    display_mode: str
    health: dict[str, tuple[str, str]]
    match: MatchSnapshot
    calibrated: bool
    ambiguous_maps: tuple[str, ...] = ()
    map_counts: dict[str, int] = field(default_factory=dict)
    learn: LearnView = field(default_factory=LearnView)
    calibration: CalibrationView = field(default_factory=CalibrationView)
    pane_toggles: int = 0  # presses of the in-game minimap key so far (the UI bridge acts on the change)
    build: str = ""  # short commit the running exe was built from ("" from source; "+" = uncommitted changes)


def _fov(game_settings: dict[str, str]) -> float:
    """The game's field-of-view setting in degrees (measured to be the HORIZONTAL angle); 95 if unknown."""
    from .gamelink.game_config import field_of_view

    fov = field_of_view(game_settings)
    return 95.0 if fov is None else fov


def _perception_hud_scale(game_settings: dict[str, str]) -> tuple[float, str]:
    """The HUD scale perception reads with, and a health note when it is ASSUMED (unknown: 100 %)."""
    from .gamelink.game_config import hud_scale

    hud = hud_scale(game_settings)
    if hud is not None:
        return hud, ""
    raw = game_settings.get("HudScaleFactor")
    why = "not in the game's settings" if raw in (None, "") else f"unusable ({str(raw)[:12]!r})"
    return 1.0, f"HUD scale {why} - assuming 100 %"


def _recorded_game_settings(session_dir: Path) -> dict[str, str]:
    """The game options a session was recorded with (replay must not use today's ini)."""
    try:
        meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
        recorded = meta.get("game_settings", {})
        if isinstance(recorded, dict):
            return {str(k): str(v) for k, v in recorded.items()}
    except (OSError, ValueError):
        log.debug("replay: no usable meta.json", exc_info=True)
    return {}


class Ticker(ThreadedService):
    """60 Hz Tick source for live mode (sim/replay supply their own ticks)."""

    name = "ticker"

    def __init__(self, bus: EventBus, clock: MonotonicClock, hz: float = 60.0) -> None:
        super().__init__(bus, clock)
        self.interval_s = 1.0 / hz
        self.hz = hz

    def loop_once(self) -> None:
        self.bus.publish(Tick(ts_ns=self.clock.now_ns(), hz=self.hz))


class App:
    def __init__(
        self,
        mode: str,
        settings: Settings,
        *,
        replay_dir: Path | None = None,
        record: bool = False,
        learn: bool = False,
        replay_from_s: float = 0.0,
        replay_user_events: bool = True,
        recorder: bool = False,
    ) -> None:
        self.mode = mode
        # The background recorder (``--recorder``, background_recorder.py): live sensors + learn-mode
        # recording, no window, no digest (the app digests its sessions later), and it never writes the
        # player's settings - recording is on because it is the recorder, whatever ``learn.enabled`` says.
        self.recorder_mode = recorder and mode == "live"
        # Asked (under the learn lock) before a session opens: the recorder says no while it hands over.
        self.record_gate: Callable[[], bool] | None = None
        self.settings = settings
        self._replay_from_s = replay_from_s
        self._replay_user_events = replay_user_events
        self._replay_timebase: ReplayTimebase | None = None
        self._game_settings: dict[str, str] | None = None  # replay: the RECORDED game's options, not today's
        self.audio: Service | None = None
        self.capture: Service | None = None
        self.clock = MonotonicClock()
        self.bus = EventBus(name="main")
        self.registry = MapRegistry.load()
        self.knowledge = KnowledgeStore()
        # What the localizer and the match model see: each map plus the spots learned from play.
        # The demo runs on the complete synthetic arena and must not depend on the player's knowledge.
        self.maps: MapRegistry = self.registry if mode == "demo" else LearnedRegistry(self.registry, self.knowledge)
        self.model = MatchModel(self.maps, self.clock)
        self.model.attach(self.bus)
        if mode == "replay" and replay_dir is not None:
            self._game_settings = _recorded_game_settings(replay_dir)
        self.keymap = KeyMap.load()
        # Learn mode's recording (learn_capture.py): one session per trial, picture + sound + gated input.
        self.learning = LearnCapture(self, enabled=learn or settings.learn.enabled or self.recorder_mode)
        self.localizer = Localizer(
            self.clock,
            self.maps,
            keymap=self.keymap,
            deg_per_count=0.05 * 1.01 if mode == "demo" else None,  # the simulator's value, slightly off on purpose
            n_particles=settings.localization.n_particles,
            # the player's own habit (off unless they switched it on): outer wall first
            wall_first=settings.localization.wall_first and mode != "demo",
        )
        self.localizer.attach(self.bus)
        self.turn_rate_source = "simulator" if mode == "demo" else "placeholder"
        self._gs_evt: GameSettingsObserved | None = None  # the settings watcher's latest (live) / recorded (replay)
        self._turn_seed = None if mode == "demo" else load_seed()
        self.turn_prior: TurnRatePrior = PLACEHOLDER
        # The turn rate is set from three threads (bus dispatcher at trial start, digest worker, the
        # calibration page's worker): one lock keeps value, source and view consistent.
        self._turn_rate_lock = threading.RLock()
        self._calibration = CalibrationView()
        self._apply_turn_rate()
        self.map_identifier = MapIdentifier(self.registry, self.clock)
        self.map_identifier.attach(self.bus)
        # Attached in every mode: it owns MatchStateChanged in live mode and adopts the states the
        # demo driver / replay publish, so the dashboard's manual Start/Stop trial always works.
        self.state_machine = MatchStateMachine(self.clock)
        self.state_machine.attach(self.bus)
        self.services = ServiceGroup()
        self.recorder: SessionRecorder | None = None

        self._lock = threading.Lock()
        self._health: dict[str, tuple[str, str]] = {}
        self._proc: GameProcessChanged | None = None
        self._win: GameWindowChanged | None = None
        self._map_evt: MapIdentified | None = None  # the map of the trial in progress (session context)
        self._ambiguous: tuple[str, ...] = ()
        self._pane_toggles = 0  # in-game minimap key presses (request_pane_toggle)
        self.bus.subscribe(ServiceHealth, self._on_health)
        self.bus.subscribe(GameProcessChanged, self._on_proc)
        self.bus.subscribe(GameWindowChanged, self._on_win)
        self.bus.subscribe(MapAmbiguous, self._on_ambiguous)
        self.bus.subscribe(MapIdentified, self._on_map_for_context)
        self.bus.subscribe(MapCleared, self._on_map_cleared_for_context)
        self.bus.subscribe(GameSettingsObserved, self._on_game_settings)

        if (record or settings.record_sessions) and not self.recorder_mode:
            # Recorded on purpose: learn mode may add picture and sound to it, but never thins or deletes it.
            self.recorder = SessionRecorder(
                notes=f"mode={mode}", meta={**self.learning.session_meta(), "explicit_record": True}
            )
            self.recorder.attach(self.bus)
        # Digest worker + knowledge view. It only works on its own in live mode; demo/replay just
        # show what is known.
        self.digest = LearnService(
            self.bus,
            self.clock,
            store=self.knowledge,
            keep_media_gb=settings.learn.keep_media_gb,
            keep_extracted_gb=settings.learn.keep_extracted_gb,
            auto=mode == "live" and settings.learn.auto_digest and not self.recorder_mode,
            busy=self._trial_in_progress,
            on_digested=self._on_knowledge_changed,
            # in a process of its own: as a thread it starved the live capture (learning/worker.py)
            isolate=mode == "live" and not self.recorder_mode,
        )
        if not self.recorder_mode:  # knowledge is written by the app only: the recorder never digests
            self.services.add(self.digest)
        self._trial_state = MatchState.OFFLINE  # the last state seen (``_on_state``)
        self.bus.subscribe(MatchStateChanged, self._on_state)  # before the learn capture's own handler
        self.learning.attach(self.bus)

        if mode == "live":
            self._build_live()
        elif mode == "demo":
            from .sim.demo import DemoDriver

            self.services.add(DemoDriver(self.bus, self.clock, self.registry.get(TEST_MAP_ID)))  # type: ignore[arg-type]
        elif mode == "replay":
            if replay_dir is None:
                raise ValueError("replay mode needs replay_dir")
            self._replay_dir = replay_dir
            self._build_replay()

    def _apply_turn_rate(self) -> None:
        with self._turn_rate_lock:
            self._apply_turn_rate_locked()

    def _current_game_settings(self) -> dict[str, str]:
        """The game settings the next trial runs with: a replay's RECORDED ones, else the settings
        watcher's latest, else a direct read of the config files (before the watcher's first poll)."""
        if self._game_settings is not None:
            return self._game_settings
        evt = self._gs_evt
        if evt is not None and evt.values:
            return dict(evt.values)
        try:
            from .gamelink.game_config import read_perception_settings

            return read_perception_settings()
        except Exception:
            log.warning("could not read the game's settings", exc_info=True)
            return {}

    def _apply_turn_rate_locked(self) -> None:
        """Mouse turn rate for the next trial: the player's explicit setting wins, then the prior of
        ``input/turn_prior.py`` - learned for these settings, carried from other settings, the shipped
        seed - and only when nothing is known, the (rough) placeholder. The localizer gets the prior's
        PREDICTIVE sigma for its turn-scale bank."""
        if self.mode == "demo":
            self._calibration = CalibrationView(
                "simulator", self.localizer.dpc, 360.0 / self.localizer.dpc, settled=True
            )
            return
        gs = self._current_game_settings()
        prior = PLACEHOLDER
        try:
            by = self.knowledge.section("mouse_yaw").get("by_settings", {})
            prior = select_prior(by if isinstance(by, dict) else {}, gs, self._turn_seed)
        except Exception:
            log.exception("could not choose a turn-rate prior - using the placeholder")
        if prior.deg_per_count is not None and not (
            0.002 <= prior.deg_per_count <= 1.0 and 0.0 < (prior.rel_sigma or 0.0) <= 0.25
        ):
            # never steer by an impossible turn rate, whatever is in the knowledge folder
            log.error("turn-rate prior %r is not plausible - ignored", prior)
            prior = PLACEHOLDER
        self.turn_prior = prior
        explicit = self.settings.input.survivor_deg_per_count
        if explicit is not None:
            self.localizer.set_turn_rate(explicit)
            self.turn_rate_source = "settings"
        elif prior.deg_per_count is not None:
            self.localizer.set_turn_rate(prior.deg_per_count, prior.rel_sigma)
            self.turn_rate_source = prior.source
        else:
            self.localizer.set_turn_rate(None)
            self.turn_rate_source = "placeholder"
        if self.turn_rate_source != "settings":
            log.info(
                "turn rate: %s %.5f deg/count +- %s (%s)",
                self.turn_rate_source,
                self.localizer.dpc,
                f"{prior.rel_sigma:.1%}" if prior.rel_sigma is not None else "?",
                prior.detail,
            )
        # The optical flow's yaw could refine the turn scale during a trial - see FLOW_TURN_SCALE_ENABLED
        # for why it is ignored for now (None = flow yaw is not used for the turn scale).
        gain = None
        if FLOW_TURN_SCALE_ENABLED:
            try:
                from .learning.learners.mouse_yaw import learned_flow_gain

                gain = learned_flow_gain(self.knowledge, gs)
            except Exception:
                log.debug("no learned flow gain", exc_info=True)
        self.localizer.set_flow_gain(gain)
        dpc = self.localizer.dpc
        from_prior = self.turn_rate_source == prior.source and prior.deg_per_count is not None
        from .input.turn_prior import regime

        reg = regime(gs)
        self._calibration = CalibrationView(
            source=self.turn_rate_source,
            deg_per_count=dpc,
            counts_per_turn=360.0 / dpc if dpc > 0 else 0.0,
            rel_sigma=prior.rel_sigma if from_prior else None,
            settled=self.turn_rate_source == "settings" or (from_prior and prior.settled),
            trials=prior.trials if from_prior else 0,
            game_sensitivity=str(gs.get("SurvivorMouseSensitivity", "")),
            game_fov=str(gs.get("FieldOfView", "")),
            detail=prior.detail if self.turn_rate_source != "settings" else "typed in on the calibration page",
            from_key=prior.from_key if from_prior else "",
            capped=prior.capped if from_prior else False,
            rel_sigma_raw=prior.rel_sigma_raw if from_prior else None,
            game_smoothing=reg["MouseSmoothing"],
            game_frame_cap=reg["FrameRateCap"],
        )

    def set_turn_rate_override(self, deg_per_count: float | None) -> None:
        """The calibration page: the player types a turn rate in (or clears it to use the learned one).
        Persisted; applied now unless a trial is running (then from the next trial)."""
        from .config.settings import save_settings

        value = None if deg_per_count is None or deg_per_count <= 0 else float(deg_per_count)
        self.settings.input.survivor_deg_per_count = value
        try:
            if not self.recorder_mode:  # the recorder never writes the player's settings
                save_settings(self.settings)
        except OSError:
            log.exception("could not persist the mouse turn rate")
        if not self._trial_in_progress():  # loading counts: the trial's breadcrumb starts there
            self._apply_turn_rate()

    def _gate_models(self) -> list:
        """Learned exit-gate appearance (knowledge folder); empty until two sessions agree on it."""
        try:
            from .learning.learners.gate_appearance import load_gate_models

            return list(load_gate_models(self.knowledge))
        except Exception:
            log.exception("could not load the learned exit-gate appearance")
            return []

    def _on_knowledge_changed(self) -> None:
        """A digest finished (digest thread): show the new numbers now, use them from the next trial."""
        if not self._trial_in_progress():
            self._apply_turn_rate()
            perception = getattr(self, "perception", None)
            if perception is not None:
                try:
                    perception.reload_gate_models()
                except Exception:
                    log.exception("could not reload the exit-gate models")

    def _build_replay(self) -> None:
        """A recorded session as the sensors. With picture/sound in the session (learn mode) the whole
        live pipeline runs on them; an events-only session replays its recorded observations."""
        from .recording.media import read_audio_index, read_frames_index

        start = first_media_ns(self._replay_dir)
        has_video = bool(read_frames_index(self._replay_dir))
        has_audio = bool(read_audio_index(self._replay_dir))
        if start is None:
            return  # events only: _replay() paces itself from the first event
        self._replay_timebase = ReplayTimebase(self.clock, start + int(self._replay_from_s * 1e9))
        if has_video:
            client_w = 0
            try:
                client_w = int((self._game_settings or {}).get("ResolutionSizeX", 0))
            except ValueError:
                client_w = 0
            self.capture = ReplayFrameSource(
                self.bus, self.clock, self._replay_dir, self._replay_timebase, client_width=client_w
            )
            self.services.add(self.capture)
        if has_audio:
            from .audio.loopback import LoopbackHeartbeatService

            timebase, session_dir = self._replay_timebase, self._replay_dir
            self.audio = LoopbackHeartbeatService(
                self.bus,
                self.clock,
                settings=self.settings.audio,
                mode="device",  # "use the source the factory gives you" - here: the recorded game audio
                source_factory=lambda _choice, _name: ReplayAudioSource(session_dir, timebase),
                process_support=(False, "replay"),
                endpoint_id=lambda: None,
            )
            self.services.add(self.audio)
        self._build_perception()

    def _build_perception(self) -> None:
        """Perception on ``self.capture.mailbox`` and cue detection on the audio pipeline. Shared by
        live and media-replay modes so a recorded trial exercises exactly what a live one does."""
        mailbox = getattr(self.capture, "mailbox", None)
        if mailbox is not None:
            # Screen perception: trial state, map name from the intro title, HUD generator counter,
            # interactions, the player's own status, the Visual Terror Radius heart.
            from .gamelink.game_config import read_perception_settings
            from .perception.service import PerceptionService

            gs = self._game_settings
            if gs is None:
                try:
                    gs = read_perception_settings()
                except Exception:  # an unreadable ini must not stop the app: defaults are HUD 100 %, en
                    log.exception("could not read the game's settings - assuming HUD scale 100 %, English")
                    gs = {}
            hud_scale, hud_note = _perception_hud_scale(gs)
            self.perception = PerceptionService(
                self.bus,
                self.clock,
                mailbox,
                self.registry,
                hud_scale=hud_scale,
                language=gs.get("Language", "en") or "en",
                analysis_hz=self.settings.capture.perception_fps,
                heart_enabled=self.settings.audio.use_visual_heart,
                hfov_deg=_fov(gs),
                gate_models=self._gate_models,
                # where the HUD layout decided at another aspect ratio is kept (per resolution and HUD scale)
                calibration_dir=user_dir() / "calibration",
                keymap=self.keymap,  # the vault / pallet key as bound (player_acts.py reads around its presses)
                settings_note=hud_note,  # said in the health detail: the HUD scale is assumed
            )
            self.services.add(self.perception)
        pipeline = getattr(self.audio, "pipeline", None)
        if pipeline is not None:
            # Learned sound models (trial cues, terror-radius presence); reloads itself when the digest
            # worker rebuilds the knowledge between trials. Idle (and says so) until something is learned.
            from .audio.learned import install_audio_knowledge

            # The setup (resolution, volume, headphones) is handed over at once: a cue is published only on a setup
            # it was judged on, and without this the detector stayed silent until the settings watcher's first event.
            # Never in the demo: it must not read this PC's game files.
            known = None if self.mode == "demo" else self._current_game_settings()
            self.audio_knowledge = install_audio_knowledge(
                self.bus, self.clock, pipeline, self.digest.store, game_settings=known
            )

    def _build_live(self) -> None:
        from .audio.loopback import LoopbackHeartbeatService
        from .capture.wgc_source import WgcFrameSource
        from .gamelink.log_parser import LogParser
        from .gamelink.log_tail import LogTailService
        from .gamelink.process_watcher import ProcessWatcher
        from .gamelink.settings_watcher import GameSettingsWatcher
        from .gamelink.window_tracker import WindowTracker
        from .input.hotkeys import HotkeyMapper
        from .input.raw_input import RawInputListener

        LogParser.load().attach(self.bus, self.clock)
        HotkeyMapper(self.keymap, commands={"minimap": self.request_pane_toggle}).attach(self.bus)
        # Always capture at the learn width: detectors tuned on learn recordings then see the same
        # pixels in normal mode, and learn mode can be switched on and off without re-attaching.
        width = max(self.settings.capture.analysis_width, self.settings.learn.video_width)
        # Kept as an attribute: perception workers pull frames from self.capture.mailbox.
        self.capture = WgcFrameSource(
            self.bus,
            self.clock,
            analysis_width=width,
            target_fps=self.settings.capture.capture_fps,
        )
        audio = LoopbackHeartbeatService(self.bus, self.clock, settings=self.settings.audio)
        self.audio = audio
        for svc in (
            # Audio first so it subscribes before the process watcher announces the DBD pid.
            audio,
            ProcessWatcher(self.bus, self.clock),
            GameSettingsWatcher(self.bus, self.clock),  # shared read of the game's ini files
            WindowTracker(self.bus, self.clock),
            LogTailService(self.bus, self.clock),
            RawInputListener(self.bus, self.clock, keymap=self.keymap),
            self.capture,
            Ticker(self.bus, self.clock, self.settings.localization.tick_hz),
        ):
            self.services.add(svc)  # type: ignore[arg-type]
        self._build_perception()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.bus.start()
        if self._replay_timebase is not None:
            self._replay_timebase.begin()  # frames, audio and events share this origin
        self.services.start_all()
        if self.learning.enabled:
            self.learning.start()
        if self.mode == "replay":
            self._replay_stop = threading.Event()
            threading.Thread(target=self._replay, name="replay", daemon=True).start()
        log.info("DeadByMapper %s started in %s mode", buildinfo.label(), self.mode)

    def _replay(self) -> None:
        import dataclasses

        from .recording.replayer import read_events

        tb = self._replay_timebase
        skip: tuple[type, ...] = (PoseEstimate, MatchStateChanged)
        if tb is not None:
            # The live pipeline re-derives these from the recorded picture and sound.
            skip = (*skip, *REDERIVED_IN_MEDIA_REPLAY)
        if not self._replay_user_events:
            skip = (*skip, UserTrialControl, UserMapOverride, UserMark, UserFix, UserHeadingFix, UserMarkGenerator)
        events = list(read_events(self._replay_dir, skip_types=skip))
        if not events:
            return
        if tb is None:
            tb = ReplayTimebase(self.clock, events[0].ts_ns + int(self._replay_from_s * 1e9))
        # What was true before the starting point still holds: the game process and its window.
        sticky: dict[type, Event] = {}
        for e in events:
            if e.ts_ns >= tb.start_rec_ns:
                break
            if isinstance(e, GameProcessChanged | GameWindowChanged):
                sticky[type(e)] = e
        now = self.clock.now_ns()
        for e in sticky.values():
            self.bus.publish(dataclasses.replace(e, ts_ns=now))
        for e in events:
            if e.ts_ns < tb.start_rec_ns:
                continue
            if not tb.wait_until(e.ts_ns, self._replay_stop):
                return
            self.bus.publish(dataclasses.replace(e, ts_ns=tb.live(e.ts_ns)))

    def stop(self) -> None:
        """Every step that waits has its own timeout; one that takes longer than its bound is named in the log
        (core/hang_watch.py), and the quit watch leaves every thread's stack if the whole teardown hangs."""
        from .core import hang_watch

        # The app armed the watch when its quit began; the background recorder stops a pipeline per hold and lives on,
        # so what is armed HERE is disarmed here.
        mine = hang_watch.arm(f"stopping the {self.mode} pipeline")
        try:
            if self.mode == "replay" and hasattr(self, "_replay_stop"):
                self._replay_stop.set()
            with hang_watch.step("closing the learn session (video, sound, events)", 6.0):
                self.learning.stop()  # first: its files close while the sensors are still alive
            self.services.stop_all()
            with hang_watch.step("stopping the event bus", 2.5):
                self.bus.stop()
            if self.recorder:
                with hang_watch.step("closing the event recording", 2.0):
                    self.recorder.close()
        finally:
            if mine:
                hang_watch.disarm()

    # ------------------------------------------------------------------ learn mode (learn_capture.py)
    @property
    def learn(self) -> bool:
        return self.learning.enabled

    @property
    def media(self) -> MediaRecorder | None:
        """The picture and sound recorder of the open learn session (None: not recording)."""
        return self.learning.media

    def set_learn(self, enabled: bool) -> None:
        """Switch learn mode on or off (dashboard toggle). Persisted; takes effect immediately."""
        self.learning.set_enabled(enabled)

    def end_recording(self) -> None:
        """Close the open learn session now (the background recorder's thread, before it hands over)."""
        self.learning.end_recording()

    def learn_view(self) -> LearnView:
        return self.learning.view()

    def _trial_in_progress(self) -> bool:
        return self.model.snapshot().match_state in (MatchState.LOADING, MatchState.IN_MATCH)

    def _on_state(self, e: MatchStateChanged) -> None:  # bus thread: keep it tiny
        """The trial's own map ends with it; a trial that begins uses the newest knowledge (the digest may
        have improved it since the last one). The localizer has already reset its breadcrumb for this event
        (it subscribed first); the learn capture's handler runs right after this one."""
        entering = e.state in (MatchState.LOADING, MatchState.IN_MATCH) and self._trial_state not in (
            MatchState.LOADING,
            MatchState.IN_MATCH,
        )
        self._trial_state = e.state
        if e.state in (MatchState.MENU, MatchState.LOBBY, MatchState.OFFLINE):
            self._map_evt = None  # the next trial brings its own map
        if entering:
            self._apply_turn_rate()

    # ------------------------------------------------------------------ state for the UI
    def _on_health(self, e: ServiceHealth) -> None:
        with self._lock:
            self._health[e.service] = (e.status, e.detail)

    def _on_proc(self, e: GameProcessChanged) -> None:
        with self._lock:
            self._proc = e

    def _on_win(self, e: GameWindowChanged) -> None:
        with self._lock:
            self._win = e

    def _on_map_for_context(self, e: MapIdentified) -> None:
        self._map_evt = e

    def _on_game_settings(self, e: GameSettingsObserved) -> None:  # bus thread
        """The game's settings at start or after a change (live: the watcher; replay: the recording).
        A change that moves the turn rate applies now between trials, else from the next trial."""
        self._gs_evt = e
        if self.mode == "replay" and e.values:
            self._game_settings = dict(e.values)  # the recording's own record of its settings wins
        if self.mode == "live" and "HudScaleFactor" in e.changed:
            self.learning.on_hud_scale_changed()  # the names move with the HUD (review 10c)
        if self.mode == "demo" or not set(e.changed) & TURN_RATE_SETTINGS:
            return
        if not self._trial_in_progress():
            self._apply_turn_rate()

    def _on_map_cleared_for_context(self, e: MapCleared) -> None:
        self._map_evt = None
        with self._lock:
            self._ambiguous = ()  # the one-tap choice was about the previous trial's title

    def _on_ambiguous(self, e: MapAmbiguous) -> None:
        with self._lock:
            self._ambiguous = e.candidates

    def map_counts(self) -> dict[str, int]:
        """Counts over maps currently in the live pool (synthetic/removed/PTB maps excluded)."""
        counts: dict[str, int] = {"stub": 0, "partial": 0, "verified": 0}
        for m in self.registry.available():
            counts[m.status] = counts.get(m.status, 0) + 1
        counts["total"] = counts["stub"] + counts["partial"] + counts["verified"]
        return counts

    def snapshot(self) -> AppSnapshot:
        with self._lock:
            proc, win, health, amb = self._proc, self._win, dict(self._health), self._ambiguous
        running = self.mode == "demo" or bool(proc and proc.running)
        return AppSnapshot(
            version=__version__,
            mode=self.mode,
            game_running=running,
            platform="simulated" if self.mode == "demo" else (proc.platform if proc else None),
            window=win.client_rect if win else None,
            display_mode=win.display_mode if win else "unknown",
            health=health,
            match=self.model.snapshot(),
            # A seed or a carried value steers the localizer but is not a calibration of THIS setup
            calibrated=self.localizer.calibrated and self.turn_rate_source in ("settings", "learned", "simulator"),
            ambiguous_maps=amb,
            map_counts=self.map_counts(),
            learn=self.learn_view(),
            calibration=self._calibration,
            pane_toggles=self._pane_toggles,
            build=buildinfo.commit(),
        )

    def request_pane_toggle(self) -> None:
        """The in-game minimap key (F7 by default) was pressed. Called on the bus dispatcher thread,
        so it only counts: the UI bridge sees the count change in its next snapshot (30 Hz) and flips
        the pane on the Qt thread."""
        with self._lock:
            self._pane_toggles += 1
