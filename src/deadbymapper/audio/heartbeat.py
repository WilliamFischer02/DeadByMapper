"""Heartbeat detection DSP (numpy only): low-band energy envelope -> onset strength ->
autocorrelation tempo -> terror-radius tier.

Facts (docs/RESEARCH.md): the heartbeat gets louder and faster as the killer approaches; the TR
music layers 1-3 split the radius into three equal bands; a chase swaps layer 3 for chase music.
The bpm->tier thresholds are NOT known publicly - they ship as uncalibrated placeholders and are
fitted from a recorded custom/KYF session (docs/AUDIO_HEARTBEAT.md). Until calibrated, events
carry confidence <= 0.5 and the UI draws the ring as 'approximate'.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..core.events import TerrorRadiusObserved, TrSource
from .features import _BANDS, FRAME, SR, power_to_db
from .tr_presence import PresenceGate, TrPresenceModel


@dataclass
class TierModel:
    # bpm upper bounds for tier 1 and 2 (anything faster = tier 3). Placeholder values!
    tier1_max_bpm: float = 85.0
    tier2_max_bpm: float = 110.0
    calibrated: bool = False

    def tier(self, bpm: float) -> int:
        if bpm <= self.tier1_max_bpm:
            return 1
        if bpm <= self.tier2_max_bpm:
            return 2
        return 3


@dataclass(frozen=True, slots=True)
class HeartbeatDiag:
    """What the last ``analyze`` saw, for probes/calibration (not published on the bus)."""

    level_db: float  # in-band (30-140 Hz) energy, dB
    periodicity: float  # autocorrelation peak 0..1 (min_periodicity gates tier > 0)
    bpm_candidate: float | None  # tempo of the strongest period, even when below the gate
    level_fast_db: float = -120.0  # in-band energy over the last ``fast_s`` only (reacts within ~1 tick)
    presence: float | None = None  # learned TR-presence score (absent ~0, present ~1), when a model is loaded


@dataclass
class HeartbeatAnalyzer:
    sr: int = 16000
    frame: int = 1024  # 64 ms -> 15.6 Hz bins
    hop: int = 160  # 10 ms -> envelope at 100 Hz
    band_hz: tuple[float, float] = (30.0, 140.0)
    window_s: float = 4.0
    min_bpm: float = 40.0
    max_bpm: float = 180.0
    min_periodicity: float = 0.25
    min_level_db: float = -60.0
    fast_s: float = 0.3  # short window for ``HeartbeatDiag.level_fast_db`` (M6 level-based tiers)
    tiers: TierModel = field(default_factory=TierModel)
    # Learned "is the TR audible" model (audio/tr_presence.py, from the ``heartbeat`` knowledge section).
    # When set it decides tier 0 vs > 0; the M1 tempo path alone flickers on footsteps/music (measured).
    presence: TrPresenceModel | None = None
    down_ticks: int = 2  # presence mode: a lower tier must persist this many ticks (hysteresis)

    def __post_init__(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._env: deque[float] = deque(maxlen=int(self.window_s * self.sr / self.hop))
        freqs = np.fft.rfftfreq(self.frame, 1.0 / self.sr)
        self._band = (freqs >= self.band_hz[0]) & (freqs <= self.band_hz[1])
        self._win = np.hanning(self.frame).astype(np.float32)
        self.diag: HeartbeatDiag | None = None
        self._bands: deque[np.ndarray] = deque(maxlen=300)  # 24 log bands per 10 ms frame (3 s)
        self._gate = PresenceGate()
        self._tier = 0
        self._lower_ticks = 0

    def feed(self, mono: np.ndarray, game_only: bool = True) -> None:
        """Append mono float samples at ``sr`` (resample upstream). ``game_only`` False (device loopback: every
        program's sound): the learned presence model, trained on the game's own sound only, is not consulted - its
        window is emptied and refills with the game's sound when it returns; the M1 tempo path runs as before. The
        live pipeline always passes the block's tag; offline callers feed recorded game sound (the default)."""
        if not game_only and (self._bands or self._tier or self._lower_ticks):
            self._bands.clear()
            self._gate = PresenceGate()
            self._tier = 0
            self._lower_ticks = 0
        x = np.concatenate([self._pending, np.asarray(mono, dtype=np.float32)])
        n = 0 if len(x) < self.frame else 1 + (len(x) - self.frame) // self.hop
        if n > 0:
            frames = sliding_window_view(x, self.frame)[:: self.hop][:n]
            spec = np.abs(np.fft.rfft(frames * self._win, axis=1)) ** 2
            self._env.extend(spec[:, self._band].sum(axis=1).tolist())
            if game_only and self.presence is not None and self.frame == FRAME and self.sr == SR:
                self._bands.extend(power_to_db(spec @ _BANDS))
        self._pending = x[n * self.hop :]

    def analyze(self, ts_ns: int, source: TrSource = TrSource.AUDIO) -> TerrorRadiusObserved | None:
        obs = self._analyze_tempo(ts_ns, source)
        model = self.presence
        if model is None or len(self._bands) < model.window_frames:
            d = self.diag
            if d is not None and d.presence is not None:  # not judged now: never show an old score as current
                self.diag = HeartbeatDiag(d.level_db, d.periodicity, d.bpm_candidate, d.level_fast_db, None)
            return obs
        return self._presence_tier(ts_ns, source, model, obs)

    def _presence_tier(
        self, ts_ns: int, source: TrSource, model: TrPresenceModel, obs: TerrorRadiusObserved | None
    ) -> TerrorRadiusObserved:
        score = model.score_frames(np.asarray(self._bands))
        d = self.diag
        self.diag = (
            HeartbeatDiag(d.level_db, d.periodicity, d.bpm_candidate, d.level_fast_db, round(score, 3))
            if d is not None
            else HeartbeatDiag(-120.0, 0.0, None, -120.0, round(score, 3))
        )
        present = self._gate.update(score, model)
        bpm = obs.bpm if obs is not None and obs.tier > 0 else None
        if not present:
            raw = 0
        elif self.tiers.calibrated and bpm is not None:
            raw = self.tiers.tier(bpm)
        else:
            raw = model.tier(score)
        # hysteresis: up at once (latency budget), down only after ``down_ticks`` lower readings
        if raw >= self._tier or raw == 0:
            self._tier, self._lower_ticks = raw, 0
        else:
            self._lower_ticks += 1
            if self._lower_ticks >= self.down_ticks:
                self._tier, self._lower_ticks = raw, 0
        margin = abs(score - (model.on if present else model.off))
        conf = min(1.0, 0.5 + margin)
        if self._tier > 0 and not (self.tiers.calibrated or model.calibrated):
            conf = min(conf, 0.5)  # the band within the TR is an uncalibrated ordering
        return TerrorRadiusObserved(
            ts_ns=ts_ns, tier=self._tier, bpm=bpm if self._tier > 0 else None, confidence=round(conf, 3), source=source
        )

    def _analyze_tempo(self, ts_ns: int, source: TrSource) -> TerrorRadiusObserved | None:
        env = np.asarray(self._env, dtype=np.float64)
        if env.size < 2 * self.sr / self.hop:  # need >= 2 s
            return None
        level_db = 10.0 * math.log10(float(np.mean(env)) / self.frame + 1e-12)
        n_fast = max(1, int(self.fast_s * self.sr / self.hop))
        fast_db = 10.0 * math.log10(float(np.mean(env[-n_fast:])) / self.frame + 1e-12)
        if level_db < self.min_level_db:
            self.diag = HeartbeatDiag(level_db, 0.0, None, fast_db)
            return TerrorRadiusObserved(ts_ns=ts_ns, tier=0, confidence=0.6, source=source)
        onset = np.maximum(0.0, np.diff(np.log(env + 1e-9)))
        onset -= onset.mean()
        ac = np.correlate(onset, onset, mode="full")[onset.size - 1 :]
        if ac[0] <= 0:
            return None
        ac /= ac[0]
        env_rate = self.sr / self.hop
        lo = int(env_rate * 60.0 / self.max_bpm)
        hi = min(int(env_rate * 60.0 / self.min_bpm), ac.size - 1)
        if hi <= lo + 2:
            return None
        seg = ac[lo:hi]
        k = int(np.argmax(seg)) + lo
        strength = float(ac[k])
        self.diag = HeartbeatDiag(level_db, strength, round(60.0 * env_rate / k, 1) if k > 0 else None, fast_db)
        # prefer the fundamental: if half the lag is also strong it was a 'dub' sub-period
        if strength < self.min_periodicity:
            return TerrorRadiusObserved(ts_ns=ts_ns, tier=0, confidence=0.5, source=source)
        if 0 < k < ac.size - 1:  # parabolic peak refinement
            y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
            d = y0 - 2 * y1 + y2
            kf = k + (0.5 * (y0 - y2) / d if abs(d) > 1e-12 else 0.0)
        else:
            kf = float(k)
        bpm = 60.0 * env_rate / kf
        self.diag = HeartbeatDiag(level_db, strength, round(bpm, 1), fast_db)
        conf = min(1.0, strength) * (1.0 if self.tiers.calibrated else 0.5)
        return TerrorRadiusObserved(
            ts_ns=ts_ns, tier=self.tiers.tier(bpm), bpm=round(bpm, 1), confidence=conf, source=source
        )
