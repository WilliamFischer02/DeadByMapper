"""Log-band spectral features shared by the trial-cue detector, the terror-radius presence model and
their learners (numpy only, streaming == batch).

    16 kHz mono -> 1024-pt Hann FFT every 10 ms -> power in N log-spaced bands -> dB

The same front end runs live (on ``HeartbeatPipeline.game_taps``) and offline (learners on recorded
snippets, after the same ``MonoResampler16k``), so a model learned from recordings sees exactly the
numbers it will see live. Feeding a signal in arbitrary block sizes gives the same frames as feeding
it at once (tested).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR = 16000
FRAME = 1024  # 64 ms window
HOP = 160  # 10 ms hop -> 100 frames/s
N_BANDS = 24
F_LO, F_HI = 60.0, 7000.0
FLOOR_DB = -120.0
LOG_BANDS_BLOCK = 2048  # frames per block in ``log_bands`` (2048 x 1024 float64 = 16 MB)


def band_edges(n_bands: int = N_BANDS, f_lo: float = F_LO, f_hi: float = F_HI) -> np.ndarray:
    return np.geomspace(f_lo, f_hi, n_bands + 1)


def band_matrix(n_bands: int = N_BANDS, frame: int = FRAME, sr: int = SR) -> np.ndarray:
    """(n_bins, n_bands) averaging matrix: band power = mean power of the FFT bins inside the band
    (a band narrower than one bin takes its nearest bin)."""
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    edges = band_edges(n_bands)
    m = np.zeros((freqs.size, n_bands), dtype=np.float64)
    for b in range(n_bands):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not sel.any():
            sel = np.zeros_like(freqs, dtype=bool)
            sel[int(np.argmin(np.abs(freqs - np.sqrt(edges[b] * edges[b + 1]))))] = True
        m[sel, b] = 1.0 / sel.sum()
    return m


_WIN = np.hanning(FRAME).astype(np.float64)
_BANDS = band_matrix()


def power_to_db(p: np.ndarray) -> np.ndarray:
    return np.maximum(10.0 * np.log10(np.asarray(p, dtype=np.float64) / FRAME + 1e-12), FLOOR_DB)


def band_power(frames: np.ndarray) -> np.ndarray:
    """(n, FRAME) time frames -> (n, N_BANDS) band power (linear)."""
    spec = np.abs(np.fft.rfft(frames * _WIN, axis=1)) ** 2
    return spec @ _BANDS


def log_bands(y: np.ndarray) -> np.ndarray:
    """Batch: 16 kHz mono -> (n_frames, N_BANDS) dB, frame k covering samples [k*HOP, k*HOP+FRAME)."""
    y = np.asarray(y)
    if y.dtype not in (np.float32, np.float64):
        y = y.astype(np.float64)
    # float32 stays float32 here: each block is widened when windowed (``frames * _WIN`` is float64, and float32 ->
    # float64 is exact), so the numbers are the same as from a float64 copy of a whole trial (154 MB per 20 minutes)
    if y.size < FRAME:
        return np.zeros((0, N_BANDS))
    n = 1 + (y.size - FRAME) // HOP
    frames = sliding_window_view(y, FRAME)[::HOP][:n]  # a view: nothing copied yet
    # in blocks of rows (each frame is computed on its own): a whole trial at once took ~1 GB of float64
    out = np.empty((n, N_BANDS), dtype=np.float64)
    for i in range(0, n, LOG_BANDS_BLOCK):
        out[i : i + LOG_BANDS_BLOCK] = power_to_db(band_power(frames[i : i + LOG_BANDS_BLOCK]))
    return out


@dataclass
class BandFrontEnd:
    """Streaming version of ``log_bands``: ``push`` returns the frames completed by this block."""

    def __post_init__(self) -> None:
        self._pending = np.zeros(0, dtype=np.float64)
        self.frames_out = 0  # frames produced so far (frame k ends at sample k*HOP + FRAME)

    def push(self, y: np.ndarray) -> np.ndarray:
        x = np.concatenate([self._pending, np.asarray(y, dtype=np.float64)])
        n = 0 if x.size < FRAME else 1 + (x.size - FRAME) // HOP
        if n == 0:
            self._pending = x
            return np.zeros((0, N_BANDS))
        frames = sliding_window_view(x, FRAME)[::HOP][:n]
        out = power_to_db(band_power(frames))
        self._pending = x[n * HOP :]
        self.frames_out += n
        return out

    def reset(self) -> None:
        self.__post_init__()


def pool_db(frames_db: np.ndarray, step: int) -> np.ndarray:
    """Average ``step`` consecutive frames in the power domain -> coarser dB frames (drops a tail)."""
    n = frames_db.shape[0] // step
    if n == 0:
        return np.zeros((0, frames_db.shape[1]))
    p = 10.0 ** (frames_db[: n * step] / 10.0)
    return 10.0 * np.log10(p.reshape(n, step, -1).mean(axis=1) + 1e-30)
