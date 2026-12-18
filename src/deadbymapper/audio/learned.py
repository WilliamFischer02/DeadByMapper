"""Install what learn mode taught the audio lane into the live heartbeat pipeline.

    knowledge/audio_cues.json + audio_cues/models.npz  -> CueDetector on ``pipeline.game_taps``
                                                          -> TrialCueObserved(source="audio") on the bus
    knowledge/heartbeat.json ("presence")              -> HeartbeatAnalyzer.presence (tier 0 vs > 0)

Lead wiring (App._build_live, after the LoopbackHeartbeatService is created)::

    from .audio.learned import install_audio_knowledge
    self.audio_knowledge = install_audio_knowledge(self.bus, self.clock, audio.pipeline, self.digest.store)

The cues are judged PER SETUP (``cues.setup_of``: the game's volume, headphone mix and resolution): the detector
listens only for cues whose held-out whole-trial test passed on the setup the game runs with now, as the game's own
config says (``GameSettingsObserved`` - live: the settings watcher; replay: the recording). Until the setup is known,
or on a setup that was never judged, nothing is published.

Only the game's OWN sound is listened to: the detector is on ``pipeline.game_taps`` and ignores every block whose
``game_only`` tag is False (device loopback - the fallback when process loopback fails - carries every program's
sound, and no model was ever judged on it). When that happens it forgets the background it had heard, health says
"the game's own sound is not being captured", and it starts again from an empty background when the game's sound
returns (review of m20, S1).

Knowledge changes (the digest worker rebuilds sections between trials) are picked up automatically:
the tap checks the section files' modification times every ``poll_s`` seconds of audio and reloads
when they changed; ``reload()`` can also be called directly. Health is published as
``ServiceHealth("audio.cues", ...)`` whenever it changes.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..core.events import GameSettingsObserved, MatchState, MatchStateChanged, ServiceHealth
from .cues import (
    CUE_SPECS,
    NOT_MEASURED_HERE,
    SECTION,
    WAITING_FOR_SETUP,
    CueDetector,
    CueModel,
    models_from_knowledge,
    setup_label,
    setup_of,
)
from .tr_presence import TrPresenceModel

log = logging.getLogger(__name__)

SERVICE = "audio.cues"
PRESENCE_SECTION = "heartbeat"
CUE_NAMES = {
    "generator_completed": "generator",
    "exit_gates_powered": "gates powered",
    "exit_gate_opened": "gate opened",
    "survivor_hooked": "hook",
    "survivor_sacrificed": "sacrifice",
}


class AudioKnowledge:
    def __init__(
        self,
        bus: Any,
        clock: Any,
        pipeline: Any,
        store: Any,
        *,
        poll_s: float = 5.0,
        require_trial: bool = True,
        game_settings: dict[str, str] | None = None,
    ) -> None:
        self.bus = bus
        self.clock = clock
        self.pipeline = pipeline
        self.store = store
        self.poll_ns = int(poll_s * 1e9)
        self.detector = CueDetector(publish=bus.publish if bus is not None else None, active=not require_trial)
        self.presence: TrPresenceModel | None = None
        self._lock = threading.Lock()
        self._sig: tuple[float, float] | None = None
        self._next_poll: int | None = None
        self._health: tuple[str, str] | None = None
        self._failed = False
        self._unsubs: list[Callable[[], None]] = []
        self._state: MatchState | None = None
        self._game: bool | None = None  # the latest block's tag: None = no block yet
        self._loaded: tuple[list[CueModel], TrPresenceModel | None, dict[str, str]] | None = None
        # the setup the cues were judged for; {} = not known yet (nothing published)
        self.setup: dict[str, str] = setup_of(game_settings)
        if bus is not None and require_trial:
            self._unsubs.append(bus.subscribe(MatchStateChanged, self._on_state))
        if bus is not None:
            self._unsubs.append(bus.subscribe(GameSettingsObserved, self._on_settings))
        self.reload(force=True)
        pipeline.game_taps.append(self._on_block)

    # ------------------------------------------------------------------ bus / tap (hot paths)
    def _on_state(self, e: MatchStateChanged) -> None:  # bus thread: O(1)
        active = e.state == MatchState.IN_MATCH
        if active and self._state != MatchState.IN_MATCH:
            # Only a trial that follows a loading screen is in its opening (as MatchModel._on_state): the
            # app starting mid-trial, an Esc menu held past MENU_ENDS_TRIAL_NS, a misread end screen or a
            # manual start must not silence the end-game cues for two minutes (review 7).
            opening = self._state == MatchState.LOADING and not e.manual
            self.detector.trial_started(e.ts_ns if opening else None)
        self._state = e.state
        self.detector.active = active
        self._refresh_health()

    def _on_settings(self, e: GameSettingsObserved) -> None:  # bus thread: O(1)
        setup = setup_of(e.values)
        if setup != self.setup:
            self.setup = setup  # (a dict swap: atomic for the audio thread)
            self._sig = None  # reloaded with the new setup at the next block (file reads stay off the bus thread)
            self._next_poll = None

    def _on_block(self, y: np.ndarray, ts_ns: int, game_only: bool = False) -> None:  # audio analysis thread
        if self._next_poll is None or ts_ns >= self._next_poll:
            self._next_poll = ts_ns + self.poll_ns
            self.reload()
        if game_only != self._game:
            if not game_only:
                with self._lock:
                    self.detector.drop_history()  # a background must hold the game's own sound and nothing else
            self._game = game_only
            self._refresh_health()
        if self._failed or not game_only:
            return
        try:
            with self._lock:
                self.detector.feed(y, ts_ns)
        except Exception as exc:  # never take the heartbeat pipeline down
            log.exception("audio cue detector failed; disabled until the next knowledge reload")
            self._failed = True
            self._set_health("down", f"cue detector error: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ knowledge
    def _files(self) -> list[Path]:
        root = Path(self.store.root)
        return [root / f"{SECTION}.json", root / f"{PRESENCE_SECTION}.json"]

    def _signature(self) -> tuple[float, float]:
        out = []
        for p in self._files():
            try:
                out.append(p.stat().st_mtime)
            except OSError:
                out.append(0.0)
        return (out[0], out[1])

    def reload(self, force: bool = False) -> bool:
        """Load the cue models and the presence model if the knowledge changed. Returns True if it did."""
        sig = self._signature()
        if not force and sig == self._sig:
            return False
        self._sig = sig
        try:
            setup = self.setup
            models = models_from_knowledge(self.store.section(SECTION), Path(self.store.root) / SECTION, setup)
            pres = TrPresenceModel.from_json(self.store.section(PRESENCE_SECTION).get("presence") or {})
        except Exception as exc:
            log.exception("audio knowledge: reload failed")
            self._set_health("degraded", f"could not load learned sounds: {exc}")
            return False
        with self._lock:
            # only models that may publish are scored live: a withheld one fires nothing and nothing reads its
            # scores (about half of the detector's CPU with five withheld models, measured 2026-12-16); the
            # front end stays warm, so a model that starts publishing after a reload has its history
            self.detector.set_models([m for m in models if m.publish], history_for=models)
            self._failed = False
        self.presence = pres
        analyzer = getattr(self.pipeline, "analyzer", None)
        if analyzer is not None:
            analyzer.presence = pres  # attribute swap: atomic for the analysis thread
        self._loaded = (models, pres, setup)
        self._refresh_health()
        return True

    def _refresh_health(self) -> None:
        if self._loaded is None or self._failed:
            return
        models, pres, setup = self._loaded
        self._set_health(*self._describe(models, pres, setup, self._game, self._state == MatchState.IN_MATCH))

    @staticmethod
    def _describe(
        models: list[CueModel],
        pres: TrPresenceModel | None,
        setup: dict[str, str] | None = None,
        game: bool | None = True,
        in_trial: bool = False,
    ) -> tuple[str, str]:
        """``game``: whether the latest block was the game's own sound (None: none heard yet)."""
        live = [m for m in models if m.publish]
        withheld = [m for m in models if not m.publish and m.withheld]
        learning = [m for m in models if not m.publish and not m.withheld]
        parts = []
        live_names = ", ".join(f"{CUE_NAMES[m.cue.value]} ({m.examples})" for m in live)
        if live and game is True:
            parts.append("listening for " + live_names)
        elif live and game is False:
            parts.append(
                "the game's own sound is not being captured (other programs' sound is never used): " + live_names
            )
        elif live:
            parts.append("waiting for the game's own sound: " + live_names)
        if learning:
            parts.append(
                "still learning "
                + ", ".join(
                    f"{CUE_NAMES[m.cue.value]} ({m.examples}/{CUE_SPECS[m.cue].min_examples})" for m in learning
                )
            )

        def names(ms: list[CueModel]) -> str:
            return ", ".join(f"{CUE_NAMES[m.cue.value]} ({m.examples})" for m in ms)

        unknown = [m for m in withheld if m.withheld == WAITING_FOR_SETUP]
        unmeasured = [m for m in withheld if m.withheld == NOT_MEASURED_HERE]
        rest = [m for m in withheld if m not in unknown and m not in unmeasured]
        where = f" on {setup_label(setup)}" if setup else ""
        if unknown:
            parts.append("waiting for the game's settings (sounds are judged per setup): " + names(unknown))
        if unmeasured:
            parts.append(f"never tested{where}: " + names(unmeasured))
        if rest:
            parts.append(f"not trusted yet{where} (not good enough when tested on other trials): " + names(rest))
        missing = [CUE_NAMES[c.value] for c in CUE_SPECS if c not in {m.cue for m in models}]
        if missing:
            parts.append("not heard yet: " + ", ".join(missing))
        if pres is not None:
            parts.append(f"terror radius model from {(pres.present_s + pres.absent_s) / 60:.0f} min")
        if not live and pres is None:
            if models:  # learned, but nothing may be published here: say why, not "nothing learned"
                return "disabled", "; ".join(parts)
            return "disabled", "no game sounds learned yet - play trials in learn mode"
        if live and game is False and in_trial:
            return "degraded", "; ".join(parts)
        return "ok", "; ".join(parts)

    def _set_health(self, status: str, detail: str) -> None:
        if self._health == (status, detail):
            return
        self._health = (status, detail)
        if self.bus is not None:
            self.bus.publish(ServiceHealth(ts_ns=self.clock.now_ns(), service=SERVICE, status=status, detail=detail))

    def health(self) -> tuple[str, str]:
        return self._health or ("disabled", "")

    def close(self) -> None:
        for u in self._unsubs:
            u()
        self._unsubs.clear()
        if self._on_block in self.pipeline.game_taps:
            self.pipeline.game_taps.remove(self._on_block)
        analyzer = getattr(self.pipeline, "analyzer", None)
        if analyzer is not None:
            analyzer.presence = None


def install_audio_knowledge(bus: Any, clock: Any, pipeline: Any, store: Any, **kw: Any) -> AudioKnowledge:
    """Attach learned cue detection + TR presence to a ``HeartbeatPipeline`` (see module doc)."""
    return AudioKnowledge(bus, clock, pipeline, store, **kw)
