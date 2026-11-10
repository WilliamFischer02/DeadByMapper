"""Streaming downmix + anti-alias + resample to 16 kHz (stateful across audio callbacks)."""

from __future__ import annotations

import numpy as np


def lowpass_kernel(sr: int, cutoff_hz: float, transition_hz: float = 2000.0, atten_db: float = 60.0) -> np.ndarray:
    """Linear-phase Kaiser-windowed sinc low-pass (odd length, unity DC gain)."""
    beta = 0.1102 * (atten_db - 8.7)
    n = int(np.ceil((atten_db - 7.95) / (2.285 * 2 * np.pi * transition_hz / sr))) | 1
    k = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * cutoff_hz / sr * k) * np.kaiser(n, beta)
    return h / h.sum()


class MonoResampler16k:
    """Streaming downmix + anti-alias + resample to 16 kHz for audio callbacks.

    Filter state and resampling phase carry across blocks, so callback boundaries leave no
    artifacts (a per-block resample would glitch at the callback rate - right next to our band).
    Anti-aliasing: a Kaiser-windowed sinc low-pass (flat to ~6 kHz, >= 55 dB down from 8 kHz on), so
    the 16 kHz stream keeps the 0.5-6 kHz content the trial-cue detector (audio/cues.py) needs as
    well as the 30-140 Hz heartbeat band. (M1 used a double boxcar with its first null at 2 kHz: fine
    for the heartbeat, but it erased most of what makes a scream or a chime recognisable.)
    Cost at 48 kHz: ~100 taps, a few ms of CPU per second of audio (np.convolve).
    """

    OUT_SR = 16000
    CUTOFF_HZ = 7000.0  # -6 dB point; transition ~6.0-8.0 kHz

    def __init__(self, sr: int, channels: int = 1) -> None:
        self.sr = int(sr)
        self.channels = int(channels)
        self.step = self.sr / self.OUT_SR
        self.kernel = lowpass_kernel(self.sr, self.CUTOFF_HZ) if self.sr > self.OUT_SR else np.ones(1)
        self._hist = np.zeros(len(self.kernel) - 1, dtype=np.float64)
        self._buf = np.zeros(0, dtype=np.float64)
        self._t = 0.0  # position of the next output sample, in units of input samples into _buf
        self._partial = np.zeros(0, dtype=np.float64)  # interleaved samples of an incomplete frame

    def process(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float64).reshape(-1)
        if self.channels > 1:
            x = np.concatenate([self._partial, x])
            whole = len(x) - len(x) % self.channels
            self._partial = x[whole:]
            x = x[:whole].reshape(-1, self.channels).mean(axis=1)
        if len(self.kernel) > 1:
            xx = np.concatenate([self._hist, x])
            x = np.convolve(xx, self.kernel, mode="valid")
            self._hist = xx[len(xx) - (len(self.kernel) - 1) :]
        buf = np.concatenate([self._buf, x])
        if len(buf) < 2 or self._t > len(buf) - 1:
            self._buf = buf
            return np.zeros(0, dtype=np.float32)
        n_out = int(np.floor((len(buf) - 1 - self._t) / self.step)) + 1
        pos = self._t + self.step * np.arange(n_out)
        out = np.interp(pos, np.arange(len(buf)), buf)
        nxt = self._t + self.step * n_out
        keep_from = min(int(np.floor(nxt)), len(buf) - 1)
        self._buf = buf[keep_from:]
        self._t = nxt - keep_from
        return out.astype(np.float32)
