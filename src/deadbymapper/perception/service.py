"""PerceptionService - live screen perception on its own thread.

Pulls the LATEST frame from the capture ``FrameMailbox`` (never queues), runs
:class:`~.pipeline.PerceptionPipeline` at ``analysis_hz`` (default 10 Hz: the cheap state check every
frame, OCR / HUD readers scheduled by state inside the pipeline) and publishes its observations:

    ScreenObserved (every analysed frame)      -> MatchStateMachine (needs 3 agreeing)
    MapCandidate(OCR_INTRO)                    -> MapIdentifier
    GenCounterObserved, TrialCueObserved(hud)  -> MatchModel
    InteractionObserved, PlayerStatusObserved  -> Localizer / MatchModel
    TerrorRadiusObserved(VISUAL_HEART)         -> MatchModel (low confidence, presence + bpm)
    MotionObserved (optical flow, in trial)    -> Localizer (stuck gate, yaw rate)
    ObjectSighted(exit_gate)                   -> MatchModel (only once a gate appearance is learned)
    PlaceObserved (own pallet drop / vault / basement exit, 0.4-8 s after the act) -> MatchModel

Input: presses of the vault / pallet key (``Action.RUSH`` in the KeyMap) arrive as ``KeyEvent`` on the bus,
already gated by InputGate. The handler only queues the time (auto-repeat ignored); the reading happens on
the perception thread with the next frame.

HUD layout: the per-PC calibration folder (``calibration_dir``, normally ``<user dir>/calibration``) holds
``hud_<w>x<h>_<scale>.json`` for the game's client resolution: regions measured on this PC win over the
defaults, and the HUD layout model decided at another aspect ratio than 16:9 is saved there. The
health detail says which model is in use and whether it is decided or still assumed.

Failure policy: no OCR backend -> "degraded" (state + HUD geometry still work, no map title / labels);
an exception in one frame is logged and counted, the loop continues; never raises into the app.
Measured cost on the reference recording (i5-13600K, 1280x720 frames): ~7 ms per analysed frame in
a trial including OCR, i.e. ~7 % of one core at 10 Hz; menus ~3-5 ms.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

from ..capture.base import FrameMailbox
from ..capture.regions import CalibrationStore, calibration_file
from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.events import InputFocusChanged, KeyEvent
from ..core.lifecycle import Service
from ..input.keymap import Action, KeyMap
from ..world.map_registry import MapRegistry
from .ocr import NullOcr, OcrBackend, best_backend
from .pipeline import PerceptionPipeline

log = logging.getLogger(__name__)


def _default_ocr(language: str) -> OcrBackend:
    return best_backend("en-US" if language.lower().startswith("en") else None)


class PerceptionService(Service):
    name = "perception"

    def __init__(
        self,
        bus: EventBus,
        clock: Clock,
        mailbox: FrameMailbox,
        registry: MapRegistry,
        *,
        hud_scale: float = 1.0,
        language: str = "en",
        analysis_hz: float = 10.0,
        heart_enabled: bool = True,
        ocr_factory: Callable[[], OcrBackend] | None = None,
        hfov_deg: float = 95.0,
        flow_enabled: bool = True,
        gate_models: Callable[[], list] | None = None,
        calibration_dir: Path | None = None,
        keymap: KeyMap | None = None,
        settings_note: str = "",
    ) -> None:
        super().__init__(bus, clock)
        self.settings_note = settings_note  # e.g. "HUD scale unusable - assuming 100 %" (said in the health detail)
        self.mailbox = mailbox
        self.registry = registry
        self.hud_scale = hud_scale
        self.language = language
        self.period_s = 1.0 / max(analysis_hz, 0.5)
        self.heart_enabled = heart_enabled
        self.hfov_deg = hfov_deg  # the game's FieldOfView setting (horizontal)
        self.flow_enabled = flow_enabled
        self.gate_models = gate_models or (lambda: [])  # learned exit-gate appearance (knowledge folder)
        self.ocr_factory = ocr_factory or (lambda: _default_ocr(language))
        self.calibration_dir = calibration_dir  # None: no per-PC HUD calibration (tests, demo)
        self.client_size: tuple[int, int] | None = None  # the game's client area (from the frame's scale)
        self._health_base = ("down", "")
        self._layout_text = ""
        self._layout_key: tuple[tuple[str, bool], ...] | None = None
        self._layout_said_ns = 0
        self.pipeline: PerceptionPipeline | None = None
        self.frames = 0
        self.errors = 0
        self.last_label = "unknown"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # the vault / pallet key(s) as bound in the KeyMap (never a fixed code)
        km = keymap or KeyMap.load()
        self.act_vks = frozenset(km.bindings.get(Action.RUSH, ()))
        # the movement keys: only whether one is held (the checkpoint tracker: did the player walk away?)
        moves = (Action.MOVE_FORWARD, Action.MOVE_BACK, Action.MOVE_LEFT, Action.MOVE_RIGHT)
        self.move_vks = frozenset().union(*(km.bindings.get(a, ()) for a in moves))
        self._held: set[int] = set()
        self._move_held: set[int] = set()
        self._presses: deque[int] = deque(maxlen=64)
        self._unsub = bus.subscribe(KeyEvent, self._on_key) if (self.act_vks or self.move_vks) else None
        bus.subscribe(InputFocusChanged, self._on_focus)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
        self._thread.start()

    def _on_key(self, e: KeyEvent) -> None:
        """Bus handler (< 1 ms): remember when the vault / pallet key went down (auto-repeat is not a press) and
        whether a movement key is held."""
        if e.vk in self.move_vks:
            (self._move_held.add if e.down else self._move_held.discard)(e.vk)
        if e.vk not in self.act_vks:
            return
        if not e.down:
            self._held.discard(e.vk)
        elif e.vk not in self._held:
            self._held.add(e.vk)
            self._presses.append(e.ts_ns)

    def _on_focus(self, e: InputFocusChanged) -> None:
        """The gate drops key-ups while the game is not in front: a W held across Alt-Tab would stay held."""
        if not e.camera_control:
            self._move_held.clear()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.set_health("down", "stopped")

    # ------------------------------------------------------------------ worker
    def _build(self) -> PerceptionPipeline:
        try:
            ocr = self.ocr_factory()  # created on this thread (WinRT objects stay on their apartment)
        except Exception as exc:  # pragma: no cover - backend specific
            log.warning("OCR unavailable: %s", exc)
            ocr = NullOcr()
        try:
            gates = list(self.gate_models())
        except Exception:  # a broken knowledge file must not stop perception
            log.exception("could not load the learned exit-gate appearance")
            gates = []
        p = PerceptionPipeline(
            self.registry,
            ocr,
            hud_scale=self.hud_scale,
            heart_enabled=self.heart_enabled,
            flow_enabled=self.flow_enabled,
            hfov_deg=self.hfov_deg,
            gate_models=gates,
            store_factory=self._calibration_store,
        )
        if isinstance(ocr, NullOcr):
            self._health_base = ("degraded", "No text recognition: map title and action labels are off")
        else:
            self._health_base = ("ok", f"Watching the screen ({ocr.name} OCR)")
        if self.settings_note:
            self._health_base = (self._health_base[0], f"{self._health_base[1]}; {self.settings_note}")
        self._layout_text = ""
        self.set_health(*self._health_base)
        return p

    def _calibration_store(self, width: int, height: int) -> tuple[CalibrationStore | None, tuple[int, int]]:
        """Per-PC calibration of the game's client size (the frame is a downscaled copy of it)."""
        client = self.client_size or (width, height)
        if self.calibration_dir is None:
            return None, client
        return CalibrationStore(calibration_file(self.calibration_dir, *client, self.hud_scale)), client

    def _report_layout(self) -> None:
        """Health detail: the HUD layout in use. Said when the model or its decided state changes, and
        otherwise (vote counts) at most every 5 s; never at 16:9 (nothing to say)."""
        p = self.pipeline
        a = p.classifier.arbiter if p is not None else None
        if p is None or a is None or a.reference:
            return
        key = tuple((g.layout.model, g.decided is not None) for g in p.classifier.arbiters.values())
        now = self.clock.now_ns()
        if key == self._layout_key and now - self._layout_said_ns < 5_000_000_000:
            return
        text = p.layout_status
        if text != self._layout_text:
            self._layout_text, self._layout_key, self._layout_said_ns = text, key, now
            status, detail = self._health_base
            self.set_health(status, f"{detail}; {text}")

    def _run(self) -> None:
        try:
            import cv2

            cv2.setNumThreads(1)
            self.pipeline = self._build()
        except Exception as exc:
            log.exception("perception failed to start")
            self.set_health("down", f"start failed: {type(exc).__name__}: {exc}")
            return
        seq = 0
        next_t = 0.0
        while not self._stop.is_set():
            frame = self.mailbox.wait_newer(seq, timeout=0.5)
            if frame is None:
                continue
            seq = frame.seq
            if frame.scale > 0:
                self.client_size = (round(frame.width / frame.scale), round(frame.height / frame.scale))
            now = time.perf_counter()
            if now < next_t:
                self._stop.wait(next_t - now)
                continue
            next_t = max(next_t + self.period_s, now)
            self.step(frame.image, frame.ts_ns)

    def reload_gate_models(self) -> int:
        """Re-read the learned exit-gate appearance (call after a digest rebuilt the knowledge;
        between trials). Returns the number of models now in use."""
        try:
            models = list(self.gate_models())
        except Exception:
            log.exception("could not reload the learned exit-gate appearance")
            return 0
        if self.pipeline is not None:
            self.pipeline.gate_sighter.models = models
        return len(models)

    def step(self, image, ts_ns: int) -> None:
        """Analyse one frame and publish (tests call this directly)."""
        if self.pipeline is None:
            self.pipeline = self._build()
        while self._presses:
            self.pipeline.on_press(self._presses.popleft())
        if self.move_vks:
            self.pipeline.on_move(bool(self._move_held))
        try:
            r = self.pipeline.process(image, ts_ns)
        except Exception as exc:
            self.errors += 1
            log.exception("perception frame failed")
            if self.errors in (1, 10, 100):
                self.set_health("degraded", f"Perception error ({self.errors}x): {type(exc).__name__}")
            return
        self.frames += 1
        self.last_label = r.reading.label
        self._report_layout()
        self.bus.publish(r.reading.to_event())
        for e in r.events:
            self.bus.publish(e)
