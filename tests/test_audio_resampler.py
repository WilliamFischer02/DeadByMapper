"""Streaming 16 kHz resampler for the heartbeat pipeline: continuity across callbacks + anti-aliasing."""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.audio.loopback import MonoResampler16k


def _stream(x: np.ndarray, r: MonoResampler16k, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out, i = [], 0
    while i < len(x):
        n = int(rng.integers(64, 1200))  # irregular WASAPI-like block sizes
        out.append(r.process(x[i : i + n]))
        i += n
    return np.concatenate(out)


@pytest.mark.parametrize("sr", [48000, 44100, 16000])
def test_in_band_tone_survives_blocking_without_glitches(sr):
    t = np.arange(sr * 2) / sr
    x = np.sin(2 * np.pi * 100.0 * t)
    y = _stream(x, MonoResampler16k(sr))
    assert abs(len(y) - 32000) <= 2  # 2 s at 16 kHz
    ref = np.sin(2 * np.pi * 100.0 * np.arange(len(y)) / 16000)
    # align the filter's small group delay, then compare sample-by-sample (glitches would show up here)
    best = min(np.max(np.abs(y[200:-200] - np.roll(ref, k)[200:-200])) for k in range(0, 40))
    assert best < 0.02
    assert np.sqrt(np.mean(y[200:-200] ** 2)) == pytest.approx(np.sqrt(0.5), rel=0.01)


@pytest.mark.parametrize("sr", [48000, 44100])
def test_high_frequency_content_does_not_alias_into_the_heartbeat_band(sr):
    t = np.arange(sr * 2) / sr
    f = 16000.0 - 100.0 if sr == 48000 else 15900.0  # would fold down to ~100 Hz without filtering
    x = np.sin(2 * np.pi * f * t)
    y = _stream(x, MonoResampler16k(sr))
    assert np.sqrt(np.mean(y[200:-200] ** 2)) < 0.01  # >= 37 dB suppression of the would-be alias


def test_stereo_downmix_survives_blocks_that_split_frames():
    sr = 48000
    t = np.arange(sr) / sr
    left = np.sin(2 * np.pi * 60.0 * t)
    stereo = np.stack([left, left], axis=1).reshape(-1)
    y = _stream(stereo, MonoResampler16k(sr, channels=2))  # random block sizes, often odd
    assert abs(len(y) - 16000) <= 2  # no samples lost to split frames
    assert np.sqrt(np.mean(y[200:-200] ** 2)) == pytest.approx(np.sqrt(0.5), rel=0.01)


def test_audio16k_feeds_the_resampler_in_blocks_bounded_memory_same_samples():
    """m14/integrity: the heartbeat learner resampled a whole trial in ONE call - 2+ GB of float64 at once,
    a MemoryError on a busy PC (2026-12-15: 197 MiB for 25.8 M samples). In blocks the result is the same to
    rounding and the peak is a fraction of it."""
    import tracemalloc
    from types import SimpleNamespace

    from deadbymapper.audio.resample import MonoResampler16k
    from deadbymapper.audio.training import audio16k

    sr, seconds = 48_000, 120
    rng = np.random.default_rng(3)
    t = np.arange(sr * seconds) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)
    del t
    session = SimpleNamespace(audio=lambda a, b: (x, sr), audio_start_ns=lambda a: a)
    end_ns = seconds * 1_000_000_000
    tracemalloc.start()
    try:
        got = audio16k(session, 0, end_ns)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got is not None
    y, first = got
    assert first == 0
    assert peak < 2 * x.nbytes, f"peak {peak / 1e6:.0f} MB for {x.nbytes / 1e6:.0f} MB of input"
    one_call = MonoResampler16k(sr).process(x)[: int(end_ns * 16000 // 1_000_000_000)]
    assert y.shape == one_call.shape
    assert np.max(np.abs(y - one_call)) < 1e-5  # the same signal (float rounding in the phase only)


def test_log_bands_in_blocks_bounded_memory_same_frames():
    """m14/integrity: after the resampler, ``log_bands`` framed a whole trial at once (~1 GB of float64 for
    nine minutes). In blocks of rows: the same frames to the last digits, a fraction of the memory."""
    import tracemalloc

    from numpy.lib.stride_tricks import sliding_window_view

    from deadbymapper.audio import features as feat

    rng = np.random.default_rng(5)
    y = (0.1 * rng.standard_normal(16000 * 120)).astype(np.float32)
    tracemalloc.start()
    try:
        got = feat.log_bands(y)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    yy = y.astype(np.float64)
    n = 1 + (yy.size - feat.FRAME) // feat.HOP
    one_shot = feat.power_to_db(feat.band_power(sliding_window_view(yy, feat.FRAME)[:: feat.HOP][:n]))
    assert got.shape == one_shot.shape == (n, feat.N_BANDS)
    assert np.max(np.abs(got - one_shot)) < 1e-9
    assert peak < 120e6, f"peak {peak / 1e6:.0f} MB"
