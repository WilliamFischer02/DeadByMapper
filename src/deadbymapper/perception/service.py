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

Failure policy: no OCR backend -> "degraded" (state + HUD geometry still work, no map title / labels);
an exception in one frame is logged and counted, the loop continues; never raises into the app.
Measured cost on the reference recording (i5-13600K, 1280x720 frames): ~7 ms per analysed frame in
a trial including OCR, i.e. ~7 % of one core at 10 Hz; menus ~3-5 ms.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from ..capture.base import FrameMailbox
from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.lifecycle import Service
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
    ) -> None:
        super().__init__(bus, clock)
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
        self.pipeline: PerceptionPipeline | None = None
        self.frames = 0
        self.errors = 0
        self.last_label = "unknown"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
        self._thread.start()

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
        )
        if isinstance(ocr, NullOcr):
            self.set_health("degraded", "No text recognition: map title and action labels are off")
        else:
            self.set_health("ok", f"Watching the screen ({ocr.name} OCR)")
        return p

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
        self.bus.publish(r.reading.to_event())
        for e in r.events:
            self.bus.publish(e)
