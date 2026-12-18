"""Learned trial-cue detection (audio/cues.py, audio/features.py, audio/learned.py) on SYNTHETIC sounds.

No game audio is used or stored here: cues are harmonic tone stacks generated in code, in coloured
noise with look-alike distractors (other tones, noise bursts).
"""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.audio import cues as cuelib
from deadbymapper.audio.features import FRAME, HOP, BandFrontEnd, log_bands
from deadbymapper.audio.heartbeat import HeartbeatAnalyzer
from deadbymapper.audio.learned import SERVICE, install_audio_knowledge
from deadbymapper.audio.pipeline import HeartbeatPipeline
from deadbymapper.audio.resample import MonoResampler16k
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    GameSettingsObserved,
    MatchState,
    MatchStateChanged,
    ServiceHealth,
    TrialCue,
    TrialCueObserved,
)
from deadbymapper.learning.store import KnowledgeStore

SR = 16000
LOUD = 0.1  # test cues in the detector tests: well above the threshold of a model trained at 0.05
SPEC = cuelib.CueSpec(TrialCue.GENERATOR_COMPLETED, 1.0, 2.0, (-0.5, 0.5), 3.0, min_examples=3)


# --------------------------------------------------------------------------- synthetic audio
def tone(f0: float, dur: float, amp: float, harm: int = 4, glide: float = 0.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + glide * np.minimum(t / 0.2, 1))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, harm + 1))
    env = np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.05)
    return (amp * env * x).astype(np.float32)


def background(rng: np.random.Generator, dur: float, noise: float = 0.08, hard: bool = True) -> np.ndarray:
    n = int(dur * SR)
    brown = np.cumsum(rng.standard_normal(n)).astype(np.float32)
    brown -= np.convolve(brown, np.ones(400) / 400, "same").astype(np.float32)
    x = (0.02 + noise) * rng.standard_normal(n).astype(np.float32) + 0.004 * brown
    t = rng.uniform(0, 1.5)
    while t < dur - 1.6:  # distractors: other tones, noise bursts, near-miss tones
        d = rng.uniform(0.2, 1.4)
        kind = rng.integers(3 if hard else 2)  # 2 = near-miss tone close to the cue (hard worlds only)
        if kind == 0:
            f0 = rng.uniform(250, 3000) if hard else rng.choice([rng.uniform(250, 500), rng.uniform(1400, 3000)])
            seg = tone(f0, d, rng.uniform(0.02, 0.12), harm=int(rng.integers(1, 6)))
        elif kind == 1:
            seg = (rng.standard_normal(int(d * SR)) * rng.uniform(0.02, 0.1)).astype(np.float32)
        else:
            seg = tone(rng.uniform(600, 1100), d, rng.uniform(0.02, 0.08), harm=2)
        i = int(t * SR)
        x[i : i + seg.size] += seg[: n - i]
        t += d + rng.uniform(0.5, 3.0)
    return x


def the_cue(rng: np.random.Generator, amp: float = 0.05) -> np.ndarray:
    return tone(800 * (1 + 0.02 * rng.standard_normal()), 1.2, amp, harm=4, glide=0.06)


def example(
    rng: np.random.Generator,
    noise: float = 0.08,
    at: float = 3.0,
    dur: float = 6.0,
    hard: bool = True,
    amp: float = 0.05,
) -> tuple[np.ndarray, float]:
    x = background(rng, dur, noise, hard)
    c = the_cue(rng, amp)
    i = int(at * SR)
    x[i : i + c.size] += c[: x.size - i]
    return x, at


def positive(rng: np.random.Generator, noise: float = 0.08, hard: bool = True) -> cuelib.PositiveExample:
    x, at = example(rng, noise, hard=hard)
    return cuelib.PositiveExample(cuelib.steps_of(x), at / cuelib.STEP_S, "s")


def negatives(rng: np.random.Generator, n: int, noise: float = 0.08, hard: bool = True) -> list[np.ndarray]:
    return [cuelib.steps_of(background(rng, 6.0, noise, hard)) for _ in range(n)]


@pytest.fixture(scope="module")
def trained() -> cuelib.CueModel:
    rng = np.random.default_rng(7)
    model, _ = cuelib.fit_cue_model(
        SPEC, [positive(rng, 0.03, False) for _ in range(8)], negatives(rng, 20, 0.03, False)
    )
    return model


# --------------------------------------------------------------------------- features
def test_streaming_front_end_equals_batch():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(SR * 3).astype(np.float32) * 0.1
    batch = log_bands(y)
    fe, out, i = BandFrontEnd(), [], 0
    while i < y.size:
        n = int(rng.integers(30, 900))
        out.append(fe.push(y[i : i + n]))
        i += n
    stream = np.vstack(out)
    assert stream.shape == batch.shape == (1 + (y.size - FRAME) // HOP, 24)
    np.testing.assert_allclose(stream, batch, atol=1e-6)


@pytest.mark.parametrize("sr", [48000, 44100])
def test_resampler_keeps_the_cue_band(sr):
    t = np.arange(sr) / sr
    y = MonoResampler16k(sr).process(np.sin(2 * np.pi * 3000.0 * t))
    assert np.sqrt(np.mean(y[500:-500] ** 2)) == pytest.approx(np.sqrt(0.5), rel=0.02)  # M1 boxcar: ~ -25 dB


# --------------------------------------------------------------------------- fitting + detection
def test_alignment_finds_the_onset_despite_label_jitter():
    rng = np.random.default_rng(1)
    exs = []
    for jitter in (-0.3, 0.0, 0.2, 0.4, -0.1):
        x, at = example(rng, 0.03, at=3.0 + jitter, hard=False)
        exs.append(cuelib.PositiveExample(cuelib.steps_of(x), 3.0 / cuelib.STEP_S, "s"))  # label says 3.0
    spec = cuelib.CueSpec(TrialCue.GENERATOR_COMPLETED, 1.0, 2.0, (-0.8, 0.8), 3.0)
    _model, rep = cuelib.fit_cue_model(spec, exs, negatives(rng, 10, 0.03, False))
    err = np.abs(np.array(rep.onsets_s) - np.array([-0.3, 0.0, 0.2, 0.4, -0.1]))
    # resolution is 1-2 steps of 0.1 s; a louder distractor onset inside the search window can still win
    assert (err <= 0.21).sum() >= 4, rep.onsets_s


def test_detector_fires_on_cue_with_low_latency_and_stays_quiet_on_background(trained):
    rng = np.random.default_rng(11)
    events: list[TrialCueObserved] = []
    det = cuelib.CueDetector([trained], publish=events.append)
    x = background(rng, 30.0, 0.03, hard=False)
    onsets = [8.0, 20.0]
    for at in onsets:
        c = the_cue(rng, LOUD)
        x[int(at * SR) : int(at * SR) + c.size] += c
    for i in range(0, x.size, 160):  # 10 ms blocks, ts = arrival of the block's last sample
        det.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
    assert [e.cue for e in events] == [TrialCue.GENERATOR_COMPLETED] * 2
    for e, at in zip(events, onsets, strict=True):
        delay = e.ts_ns / 1e9 - at
        assert 0.0 < delay <= trained.pattern_steps * cuelib.STEP_S + 0.3  # pattern complete + <= 0.3 s
        assert e.source == "audio" and 0.5 <= e.confidence <= 0.95


def test_refractory_suppresses_repeats(trained):
    rng = np.random.default_rng(12)
    det = cuelib.CueDetector([trained])
    x = background(rng, 20.0, 0.03, hard=False)
    for at in (6.0, 7.6, 12.0):  # 2nd is inside the 3 s refractory, 3rd is not
        c = the_cue(rng, LOUD)
        x[int(at * SR) : int(at * SR) + c.size] += c
    for i in range(0, x.size, 160):
        det.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
    times = [h.ts_ns / 1e9 for h in det.hits]
    assert len(times) == 2 and times[0] < 7.6 and times[1] > 12.0


def test_inactive_or_unpublishable_models_never_publish(trained):
    rng = np.random.default_rng(13)
    x, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)
    events: list[TrialCueObserved] = []
    det = cuelib.CueDetector([trained], publish=events.append, active=False)
    weak = cuelib.CueModel(**{**trained.__dict__, "publish": False})
    det2 = cuelib.CueDetector([weak], publish=events.append)
    for i in range(0, x.size, 160):
        det.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
        det2.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
    assert events == [] and det.hits and det2.hits  # scored and counted, but silent


def test_more_examples_make_a_more_accurate_model():
    """The learn-mode promise as a test: same noisy world, same held-out test; the model learned from
    8 examples detects far more cues than the model learned from 1, without more false alarms."""

    def run(n_train: int, seed: int) -> tuple[float, int]:
        rng = np.random.default_rng(seed)
        train = [positive(rng) for _ in range(n_train)]
        model, _ = cuelib.fit_cue_model(SPEC, train, negatives(rng, 20))
        rt = np.random.default_rng(1000 + seed)  # held-out world
        hits = 0
        for _ in range(20):
            pe = positive(rt)
            k = int(pe.label_step)
            hits += int(np.nanmax(model.score_steps(pe.steps)[k - 8 : k + 8]) >= model.threshold)
        fa = sum(int(np.nanmax(model.score_steps(st)) >= model.threshold) for st in negatives(rt, 20))
        return hits / 20, fa

    one = [run(1, s) for s in (0, 2)]
    eight = [run(8, s) for s in (0, 2)]
    det1, det8 = np.mean([r[0] for r in one]), np.mean([r[0] for r in eight])
    fa1, fa8 = sum(r[1] for r in one), sum(r[1] for r in eight)
    assert det8 >= det1 + 0.3, (one, eight)
    assert fa8 <= max(fa1, 0) + 4, (one, eight)  # 40 background windows of 6 s


# --------------------------------------------------------------------------- persistence + runtime
def _write_knowledge(store: KnowledgeStore, models: list[cuelib.CueModel]) -> None:
    mid = cuelib.save_models(models, store.section_dir(cuelib.SECTION))
    store.write_section(
        cuelib.SECTION,
        {
            "cues": {m.cue.value: cuelib.model_meta(m) for m in models},
            "models_file": cuelib.MODELS_FILE,
            "models_id": mid,
        },
    )


def test_models_round_trip_through_a_knowledge_store(tmp_path, trained):
    store = KnowledgeStore(tmp_path / "k")
    _write_knowledge(store, [trained])
    loaded = cuelib.models_from_knowledge(store.section(cuelib.SECTION), store.section_dir(cuelib.SECTION))
    assert len(loaded) == 1
    m = loaded[0]
    rng = np.random.default_rng(3)
    steps = cuelib.steps_of(example(rng, 0.03)[0])
    np.testing.assert_allclose(m.score_steps(steps), trained.score_steps(steps), equal_nan=True)
    assert (m.threshold, m.publish, m.cue) == (trained.threshold, trained.publish, trained.cue)
    # a section that does not match the sidecar (half-written digest) loads nothing
    sec = store.section(cuelib.SECTION)
    sec["models_id"] = "0000"
    assert cuelib.models_from_knowledge(sec, store.section_dir(cuelib.SECTION)) == []
    assert cuelib.models_from_knowledge({}, store.section_dir(cuelib.SECTION)) == []


class _Bus:
    def __init__(self) -> None:
        self.events: list = []
        self.handlers: dict = {}

    def publish(self, e) -> None:
        self.events.append(e)

    def subscribe(self, kind, fn):
        self.handlers.setdefault(kind, []).append(fn)
        return lambda: self.handlers[kind].remove(fn)

    def emit(self, e) -> None:
        for fn in self.handlers.get(type(e), []):
            fn(e)


def _drive(
    pipe: HeartbeatPipeline, clock: ManualClock, x16: np.ndarray, t0_s: float = 0.0, game_only: bool = True
) -> None:
    for i in range(0, x16.size, 160):  # feed the 16 kHz stream straight to the taps, as the pipeline does
        ts = int((t0_s + (i + 160) / SR) * 1e9)
        clock.set_ns(max(ts, clock.now_ns()))
        pipe._feed16k(x16[i : i + 160], ts, game_only=game_only)  # (the game's own sound: process loopback)


def test_runtime_idles_without_knowledge_and_says_so(tmp_path):
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(bus, clock, pipe, KnowledgeStore(tmp_path / "k"))
    health = [e for e in bus.events if isinstance(e, ServiceHealth)]
    assert health and health[-1].service == SERVICE and health[-1].status == "disabled"
    _drive(pipe, clock, background(np.random.default_rng(0), 5.0))
    assert not [e for e in bus.events if isinstance(e, TrialCueObserved)]
    know.close()
    assert pipe.taps == [] and pipe.analyzer.presence is None


def test_runtime_publishes_in_trial_only_and_reloads_new_knowledge(tmp_path, trained):
    store = KnowledgeStore(tmp_path / "k")
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(bus, clock, pipe, store, poll_s=1.0)
    assert know.health()[0] == "disabled"
    _write_knowledge(store, [trained])  # the digest worker learned something
    rng = np.random.default_rng(21)
    x, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)
    _drive(pipe, clock, x, 0.0)  # not in a trial: heard, not published
    assert know.health()[0] == "ok" and "generator" in know.health()[1]
    assert know.detector.hits and not [e for e in bus.events if isinstance(e, TrialCueObserved)]
    # the trial began a minute ago (the game-rule guard: no generator is done in a trial's first 30 s)
    bus.emit(MatchStateChanged(ts_ns=clock.now_ns() - int(60e9), state=MatchState.IN_MATCH))
    _drive(pipe, clock, x, 8.0)
    cues = [e for e in bus.events if isinstance(e, TrialCueObserved)]
    assert [e.cue for e in cues] == [TrialCue.GENERATOR_COMPLETED]
    know.close()


def test_no_cue_in_the_first_seconds_of_a_trial(tmp_path, trained):
    """Every recorded trial begins with the game's sound switching on after the silent loading screen,
    and the intro's camera cut fades it out and in again: neither is a cue, and no cue can be real
    before its game-rule earliest time (all five clean trials of 2026-11-11 fired three cues there)."""
    store = KnowledgeStore(tmp_path / "k")
    _write_knowledge(store, [trained])
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(bus, clock, pipe, store)
    rng = np.random.default_rng(3)
    silence = np.zeros(int(10 * SR), np.float32)
    bus.emit(MatchStateChanged(ts_ns=clock.now_ns(), state=MatchState.LOADING))
    _drive(pipe, clock, silence, 0.0)  # loading screen: digital silence
    bus.emit(MatchStateChanged(ts_ns=clock.now_ns(), state=MatchState.IN_MATCH))
    x, _ = example(rng, 0.03, at=0.3, dur=6.0, hard=False, amp=LOUD)  # a cue-like sound right as it starts
    _drive(pipe, clock, x, 10.0)
    assert not [e for e in bus.events if isinstance(e, TrialCueObserved)]
    know.close()


def test_sound_resuming_after_silence_or_a_dropout_is_not_scored():
    rng = np.random.default_rng(4)
    amb = background(rng, 20.0, 0.03, hard=False)
    x = np.concatenate([np.zeros(int(3 * SR), np.float32), amb])
    st = cuelib.steps_of(x)
    p, b = SPEC.pattern_steps, SPEC.bg_steps
    assert cuelib.patch(st, 30, p, b) is None  # background = silence
    assert cuelib.patch(st, 30 + b + 1, p, b) is not None  # two seconds of game sound later: scored
    y = amb.copy()
    y[int(12 * SR) : int(14 * SR)] *= 0.001  # a 2-s fade (-60 dB) inside the trial
    st2 = cuelib.steps_of(y)
    assert cuelib.patch(st2, 140, p, b) is None
    assert cuelib.patch(st2, 100, p, b) is not None


def test_detector_waits_for_the_game_rule_earliest_time(trained):
    rng = np.random.default_rng(8)
    x, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)
    got = []
    det = cuelib.CueDetector([trained], publish=got.append)
    det.trial_started(0)
    for i in range(0, x.size, 160):
        det.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
    assert got == [] and det.hits  # heard (crossing kept for diagnostics), never published
    det2 = cuelib.CueDetector([trained], publish=got.append)
    det2.trial_started(-int(SPEC.earliest_s * 1e9))
    for i in range(0, x.size, 160):
        det2.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
    assert [e.cue for e in got] == [SPEC.cue]


def test_false_labels_are_not_confirmed_by_the_sound():
    """A HUD reader that reports hooks that never happened must not teach the pattern: an example
    trains only if its sound agrees with the robust centre of the others."""
    rng = np.random.default_rng(11)
    good = [positive(rng, 0.03, False) for _ in range(8)]
    bad = []
    for _ in range(6):  # labels with no cue: other sounds at the label time
        x = background(rng, 6.0, 0.03, hard=False)
        c = tone(float(rng.uniform(250, 400)), 1.0, 0.08, harm=1)
        x[int(3 * SR) : int(3 * SR) + c.size] += c
        bad.append(cuelib.PositiveExample(cuelib.steps_of(x), 3.0 / cuelib.STEP_S, "s"))
    model, rep = cuelib.fit_cue_model(SPEC, good + bad, negatives(rng, 15, 0.03, False))
    assert sum(1 for i in rep.rejected if i >= 8) >= 5 and sum(1 for i in rep.rejected if i < 8) <= 1
    assert model.examples == len(rep.accepted)
    # a label from a reliable reader (generator counter, manual mark) is never rejected by the sound
    trusted = [cuelib.PositiveExample(pe.steps, pe.label_step, pe.session, True) for pe in bad]
    _m, rep2 = cuelib.fit_cue_model(SPEC, good + trusted, negatives(rng, 15, 0.03, False))
    assert not [i for i in rep2.rejected if i >= 8]


def test_a_refit_shares_what_does_not_change_and_learns_the_same_model(monkeypatch):
    """The held-out evaluation refits a model per session with ``loo=False``: every example is then
    scored by the SAME all-rows model, which was refitted per example and per shrinkage, and ``align``
    recomputed every snippet's rises in every iteration and every refit (both most of the 374 s of the
    owner's aggregate). Shared now, and the model, threshold and scores are the same to the bit."""
    rng = np.random.default_rng(21)
    pos = [positive(rng, 0.03, False) for _ in range(10)]
    negs = negatives(rng, 10, 0.03, False)

    def fit(loo: bool):
        return cuelib.fit_cue_model(SPEC, pos, negs, loo=loo, confirm=False)

    def same(a, b) -> None:
        (ma, ra), (mb, rb) = a, b
        assert np.array_equal(ma.w, mb.w) and (ma.offset, ma.scale, ma.threshold) == (mb.offset, mb.scale, mb.threshold)
        assert (ra.onsets_s, ra.pos_scores, ra.neg_q999, ra.shrink) == (
            rb.onsets_s,
            rb.pos_scores,
            rb.neg_q999,
            rb.shrink,
        )

    cuelib.clear_row_cache()
    cold = {loo: fit(loo) for loo in (False, True)}
    warm = {loo: fit(loo) for loo in (False, True)}  # the memoised rises of the first fits are reused
    cuelib.clear_row_cache()
    calls = []
    real = cuelib._lda_base  # the scatter product: what a refit costs

    def counting(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(cuelib, "_lda_base", counting)
    plain = fit(False)
    shared_fits = len(calls)
    plain_loo = fit(True)
    for loo, ref in ((False, plain), (True, plain_loo)):
        same(cold[loo], ref)
        same(warm[loo], ref)
    # one scatter product per background fold, one shared, one final - for all shrinkages together
    assert shared_fits <= cuelib.NEG_FOLDS + 2  # was grid * (folds + examples) + 1 fits
    assert len(calls) - shared_fits >= len(pos)  # held out: one model per example, as before
    cuelib.clear_row_cache()


# --------------------------------------------------------------------------- review 7: the trial-start guard
def _guard_rig(tmp_path, trained):
    store = KnowledgeStore(tmp_path / "k")
    _write_knowledge(store, [trained])
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(bus, clock, pipe, store)
    return know, bus, clock, pipe


def _states(bus, clock, *states, manual=False):
    for st in states:
        bus.emit(MatchStateChanged(ts_ns=clock.now_ns(), state=st, manual=manual))


@pytest.mark.parametrize(
    ("before", "guarded"),
    [
        ((), False),  # late join: the first state the app sees is in_match
        ((MatchState.LOADING, MatchState.IN_MATCH, MatchState.POST_MATCH), False),  # re-entry after a misread end
        ((MatchState.MENU, MatchState.LOBBY, MatchState.LOADING), True),  # a real opening
    ],
)
def test_trial_start_guard_only_after_a_loading_screen(tmp_path, trained, before, guarded):
    know, bus, clock, _pipe = _guard_rig(tmp_path, trained)
    _states(bus, clock, *before, MatchState.IN_MATCH)
    assert (know.detector._trial_start_ns is not None) is guarded
    know.close()


def test_a_manual_start_is_not_an_opening(tmp_path, trained):
    know, bus, clock, _pipe = _guard_rig(tmp_path, trained)
    _states(bus, clock, MatchState.LOADING)
    _states(bus, clock, MatchState.IN_MATCH, manual=True)
    assert know.detector._trial_start_ns is None
    know.close()


def test_a_guarded_crossing_does_not_start_the_refractory_period(trained):
    """A crossing silenced by the game rule must not block a real cue right after the guard ends."""
    rng = np.random.default_rng(17)
    x1, _ = example(rng, 0.03, at=3.0, dur=6.0, hard=False, amp=LOUD)
    x2, _ = example(rng, 0.03, at=1.0, dur=4.0, hard=False, amp=LOUD)
    from dataclasses import replace

    model = replace(trained, refractory_s=20.0)  # a guarded crossing must not start this
    got = []
    det = cuelib.CueDetector([model], publish=got.append)
    guard_ns = int(SPEC.earliest_s * 1e9)
    det.trial_started(-guard_ns + int(5.5e9))  # the guard ends 5.5 s into the feed
    x = np.concatenate([x1, x2])  # a cue at 3 s (guarded), another at 7 s (after the guard: real)
    for i in range(0, x.size, 160):
        det.feed(x[i : i + 160], int((i + 160) / SR * 1e9))
    assert [h.ts_ns < 5.5e9 for h in det.hits][:1] == [True]  # the first crossing was heard (guarded)
    assert [e.cue for e in got] == [SPEC.cue]


def test_the_bench_refuses_a_scratch_folder_inside_the_repository(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    before = {q.name for q in root.iterdir()}
    r = subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "audio_cue_bench.py"),
            "x",
            "--knowledge",
            str(tmp_path / "knowledge"),
            "--scratch",
            str(root / "qa" / "bench"),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode != 0 and "outside the repository" in r.stderr
    assert not (root / "qa" / "bench").exists()
    # a refused run leaves nothing behind: not in the repository (the first version of this test left
    # an empty folder there on every run) and not where the knowledge was said to be
    assert {q.name for q in root.iterdir()} == before and not (tmp_path / "knowledge").exists()


def test_withheld_models_are_not_scored_live_and_nothing_heard_or_said_changes(tmp_path, trained):
    """m14/integrity: five withheld cue models were scored on every 0.1 s step although none may publish and
    nothing reads their scores - half of the detector's CPU. Skipped: the same events, the same health line."""
    published = cuelib.CueModel(**{**trained.__dict__, "publish": True, "withheld": ""})
    withheld = cuelib.CueModel(
        **{
            **trained.__dict__,
            "cue": TrialCue.SURVIVOR_HOOKED,
            "publish": False,
            "withheld": "held-out precision 27% < 80%",
        }
    )
    store = KnowledgeStore(tmp_path / "k")
    _write_knowledge(store, [published, withheld])
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(bus, clock, pipe, store)
    assert [m.cue for m in know.detector.models] == [TrialCue.GENERATOR_COMPLETED]  # the withheld one is not run
    status, detail = know.health()
    assert "listening" not in detail and "waiting for the game's own sound: generator" in detail  # none heard yet
    # the events are those of a detector that scores both (the behaviour before)
    reference_events: list[TrialCueObserved] = []
    reference = cuelib.CueDetector([published, withheld], publish=reference_events.append, active=False)
    bus.emit(MatchStateChanged(ts_ns=clock.now_ns() - int(60e9), state=MatchState.IN_MATCH))
    reference.active = True
    reference.trial_started(None)
    rng = np.random.default_rng(31)
    x, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)
    for i in range(0, x.size, 160):
        ts = int((i + 160) / SR * 1e9)
        clock.set_ns(max(ts, clock.now_ns()))
        pipe._feed16k(x[i : i + 160], ts, game_only=True)
        reference.feed(x[i : i + 160], ts)
    cues = [e for e in bus.events if isinstance(e, TrialCueObserved)]
    assert cues and cues == reference_events
    status, detail = know.health()
    assert status == "ok" and "listening for generator" in detail and "not trusted yet" in detail and "hook" in detail
    assert [e for e in bus.events if isinstance(e, ServiceHealth)][-1].detail == detail
    know.close()


def test_a_withheld_model_keeps_its_history_and_is_scored_at_once_when_it_starts_publishing(tmp_path, trained):
    """Review 18: the detector's history was sized from the SCORED models only, so a withheld model with a
    longer pattern that starts publishing after a reload had no history and stayed silent for its window."""
    from dataclasses import replace

    published = cuelib.CueModel(**{**trained.__dict__, "publish": True, "withheld": ""})
    long_p = 160  # with its background longer than the history the published model alone needs
    withheld = cuelib.CueModel(
        **{
            **trained.__dict__,
            "cue": TrialCue.SURVIVOR_HOOKED,
            "pattern_steps": long_p,
            "w": np.zeros(long_p * cuelib.N_BANDS),
            "publish": False,
            "withheld": "held-out precision 27% < 80%",
        }
    )
    store = KnowledgeStore(tmp_path / "k")
    _write_knowledge(store, [published, withheld])
    clock = ManualClock(0)
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(_Bus(), clock, pipe, store, require_trial=False)
    assert [m.cue for m in know.detector.models] == [TrialCue.GENERATOR_COMPLETED]  # still not scored
    assert know.detector._steps.maxlen == long_p + cuelib.AMBIENT_STEPS + 1
    rng = np.random.default_rng(5)
    x, _ = example(rng, 0.03, at=4.0, dur=30.0, hard=False, amp=LOUD)
    ts = 0
    for i in range(0, x.size - 1600, 160):
        ts = int((i + 160) / SR * 1e9)
        clock.set_ns(max(ts, clock.now_ns()))
        pipe._feed16k(x[i : i + 160], ts, game_only=True)
    _write_knowledge(store, [published, replace(withheld, publish=True, withheld="")])
    assert know.reload(force=True)
    for i in range(x.size - 1600, x.size, 160):  # 0.1 s more
        ts = int((i + 160) / SR * 1e9)
        clock.set_ns(max(ts, clock.now_ns()))
        pipe._feed16k(x[i : i + 160], ts, game_only=True)
    assert TrialCue.SURVIVOR_HOOKED in know.detector.last_scores
    know.close()


def test_the_replay_eval_tool_scores_withheld_models_too(tmp_path, trained):
    """Review 18: tools/audio_replay_eval.py read the LIVE detector's hits and models; since withheld models are
    not scored live (cab3ad0) it printed "no model" for every cue. It builds its own detector with every model."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "tools" / "audio_replay_eval.py"
    spec = importlib.util.spec_from_file_location("audio_replay_eval_under_test", path)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    withheld = cuelib.CueModel(**{**trained.__dict__, "publish": False, "withheld": "held-out precision 27% < 80%"})
    store = KnowledgeStore(tmp_path / "k")
    _write_knowledge(store, [withheld])
    det = tool.own_cue_detector(store)
    assert [m.cue for m in det.models] == [TrialCue.GENERATOR_COMPLETED] and det.active


# --------------------------------------------------------------------------- m20: the vectorised aggregate is the same
def _scalar_patches(steps, p, b, starts):
    out, idx = [], []
    levels = cuelib.step_levels(steps)
    for s in starts:
        x = cuelib.patch(steps, s, p, b, levels)
        if x is not None:
            out.append(x)
            idx.append(s)
    return (np.asarray(out), np.asarray(idx)) if out else (np.zeros((0, p * 24)), np.zeros(0, dtype=int))


def _worlds():
    rng = np.random.default_rng(31)
    yield cuelib.steps_of(example(rng, 0.05)[0])
    yield cuelib.steps_of(background(rng, 12.0))
    y = np.zeros(SR * 25, np.float32)  # silence, then sound, a dropout and a cue: the background checks bite
    y[SR * 4 :] = background(rng, 21.0)
    y[SR * 12 : SR * 13] *= 0.001
    y[SR * 15 : SR * 15 + SR // 2] = 0.0
    c = the_cue(rng, 0.1)
    y[SR * 18 : SR * 18 + c.size] += c
    yield cuelib.steps_of(y)


@pytest.mark.parametrize(("p", "b"), [(10, 20), (15, 20), (20, 30), (3, 20), (1, 1)])
def test_vectorised_patches_are_the_per_step_patches_to_the_bit(p, b):
    for st in _worlds():
        starts = list(range(-3, st.shape[0] + 3))
        xa, ia = cuelib.patches(st, p, b, starts)
        xb, ib = _scalar_patches(st, p, b, starts)
        assert np.array_equal(ia, ib) and np.array_equal(xa, xb)
        assert xa.shape[1] == p * 24


def test_vectorised_rises_are_the_per_step_rises_to_the_bit():
    w = np.random.default_rng(3).random(24)
    for st in _worlds():
        cuelib.clear_row_cache()
        table, valid = cuelib._rise_table(st, 20)
        for s in range(st.shape[0]):
            r = cuelib._rise_bands(st, s, 20)
            assert (r is None) == (not valid[s])
            if r is not None:
                assert np.array_equal(r, table[s])
        for band_w in (None, w):
            got = cuelib._rises_weighed(st, -2, st.shape[0] + 1, 20, band_w)
            ref = [
                cuelib._rise(st, s, 20, band_w) if 0 <= s < st.shape[0] else -np.inf for s in range(-2, st.shape[0] + 2)
            ]
            assert np.array_equal(got, np.asarray(ref))
    cuelib.clear_row_cache()


def test_one_scatter_per_model_is_one_fit_per_shrinkage():
    rng = np.random.default_rng(4)
    xp = rng.standard_normal((30, 48))
    neg = cuelib._stats(rng.standard_normal((200, 48)) + 0.3)
    base = cuelib._lda_base(xp, neg)
    for sh in cuelib.SHRINK_GRID:
        mn, sn, nn = neg
        mp = xp.mean(axis=0)
        zp = xp - mp
        cov = (zp.T @ zp + sn) / max(xp.shape[0] + nn - 2, 1)
        cov = (1.0 - sh) * cov + sh * max(float(np.trace(cov)) / 48, 1e-6) * np.eye(48)
        w = np.linalg.solve(cov, mp - mn)
        a = cuelib._lda_finish(base, neg, sh)
        assert np.array_equal(a[0], w) and a[1] == float(w @ mn) and a[2] == max(float(w @ mp) - float(w @ mn), 1e-9)


# --------------------------------------------------------------------------- m20 round 2: published per setup
LAPTOP = {"MainVolume": "60", "ResolutionSizeX": "2560", "ResolutionSizeY": "1600", "UseHeadphones": "True"}
DESKTOP = {"MainVolume": "40", "ResolutionSizeX": "1920", "ResolutionSizeY": "1080", "UseHeadphones": "True"}


def _write_per_setup(store: KnowledgeStore, model: cuelib.CueModel, *, trusted: bool = True, thr: float = 0.7) -> None:
    """A v4 section: the generator judged on the laptop (passed) and on the desktop (withheld)."""
    mid = cuelib.save_models([model], store.section_dir(cuelib.SECTION))
    meta = {**cuelib.model_meta(model), "publish": False, "threshold": 3.0}
    meta["setups"] = {
        cuelib.setup_key(LAPTOP): {"label": cuelib.setup_label(LAPTOP), "threshold": thr, "published": True,
                                   "withheld": ""},
        cuelib.setup_key(DESKTOP): {"label": cuelib.setup_label(DESKTOP), "threshold": None, "published": False,
                                    "withheld": "needs about 6.0 more trial-hours"},
    }  # fmt: skip
    store.write_section(
        cuelib.SECTION,
        {"cues": {model.cue.value: meta}, "models_file": cuelib.MODELS_FILE, "models_id": mid, "trusted": trusted,
         "trust_note": "" if trusted else "the shifted-label control found sounds where there were none"},
    )  # fmt: skip


def test_a_cue_is_published_only_for_the_setup_it_passed_on(tmp_path, trained):
    store = KnowledgeStore(tmp_path / "k")
    _write_per_setup(store, trained)
    sec, folder = store.section(cuelib.SECTION), store.section_dir(cuelib.SECTION)
    (lap,) = cuelib.models_from_knowledge(sec, folder, LAPTOP)
    assert lap.publish and lap.threshold == 0.7  # the laptop's own threshold, not the flat one
    (desk,) = cuelib.models_from_knowledge(sec, folder, DESKTOP)
    assert not desk.publish and desk.withheld == "needs about 6.0 more trial-hours"
    (none,) = cuelib.models_from_knowledge(sec, folder)
    assert not none.publish and none.withheld == cuelib.WAITING_FOR_SETUP
    other = {**LAPTOP, "MainVolume": "100"}
    (unknown,) = cuelib.models_from_knowledge(sec, folder, other)
    assert not unknown.publish and unknown.withheld == cuelib.NOT_MEASURED_HERE
    # a live setup that records MORE than the judged key may use it (the poorer key feeds the fuller), never less
    (fuller,) = cuelib.models_from_knowledge(sec, folder, {**LAPTOP, "NewField": "x"})
    assert fuller.publish
    (poorer,) = cuelib.models_from_knowledge(sec, folder, {"MainVolume": "60"})
    assert not poorer.publish
    _write_per_setup(store, trained, trusted=False)  # the section does not trust its own test
    (lap,) = cuelib.models_from_knowledge(store.section(cuelib.SECTION), folder, LAPTOP)
    assert not lap.publish and "control" in lap.withheld


def test_the_live_detector_listens_with_the_setup_the_game_says_and_never_says_listening_otherwise(tmp_path, trained):
    store = KnowledgeStore(tmp_path / "k")
    _write_per_setup(store, trained)
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    know = install_audio_knowledge(bus, clock, pipe, store, poll_s=1.0)
    assert know.detector.models == []  # the game's settings are not known yet: nothing is listened for
    status, detail = know.health()
    assert "listening" not in detail and "waiting for the game's settings" in detail
    rng = np.random.default_rng(21)
    x, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)

    bus.emit(GameSettingsObserved(ts_ns=0, values={**LAPTOP, "FieldOfView": "87"}))
    _drive(pipe, clock, x[:1600], 0.0)  # the next block reloads (never on the bus thread)
    assert [m.cue for m in know.detector.models] == [TrialCue.GENERATOR_COMPLETED]
    assert know.detector.models[0].threshold == 0.7
    assert "listening for generator" in know.health()[1]
    bus.emit(MatchStateChanged(ts_ns=clock.now_ns() - int(60e9), state=MatchState.IN_MATCH))
    _drive(pipe, clock, x, 0.1)
    assert [e.cue for e in bus.events if isinstance(e, TrialCueObserved)] == [TrialCue.GENERATOR_COMPLETED]

    n = len([e for e in bus.events if isinstance(e, TrialCueObserved)])
    bus.emit(GameSettingsObserved(ts_ns=0, values=DESKTOP))  # the game switched to a setup the cue failed on
    _drive(pipe, clock, x, 8.2)
    assert know.detector.models == []
    assert len([e for e in bus.events if isinstance(e, TrialCueObserved)]) == n
    status, detail = know.health()
    assert "listening" not in detail and "not trusted yet on 1920x1080, volume 40, headphones" in detail
    know.close()


def test_the_ambient_medians_at_once_are_each_starts_own_median():
    """The background check's slow path (the background dips 20 dB below the loudest recent step) took one np.median per
    start - 430 000 of them over whole trials. Done at once it must be the same numbers and the same answers."""
    rng = np.random.default_rng(1)
    lv = rng.normal(-40, 12, 3000)
    lv[rng.random(3000) < 0.05] = cuelib.SILENCE_DB - 20  # silent steps are left out of the median
    lv[100:400] = cuelib.SILENCE_DB - 30  # a silent stretch: some histories hold no sound at all
    starts = np.arange(1, 3001)
    pad = np.concatenate([np.full(cuelib.AMBIENT_STEPS, -np.inf), lv])
    got = cuelib._ambient_medians(pad, starts)
    for s, m in zip(starts.tolist(), got.tolist(), strict=True):
        hist = lv[max(0, s - cuelib.AMBIENT_STEPS) : s]
        hist = hist[hist > cuelib.SILENCE_DB]
        if hist.size:
            assert m == float(np.median(hist))
        else:
            assert np.isnan(m)
    ok = cuelib._background_ok_many(lv, np.arange(30, 3001), 30)
    assert ok.tolist() == [cuelib.background_ok(lv, s, 30) for s in range(30, 3001)]
    assert 0 < ok.sum() < ok.size


# --------------------------------------------------------------------------- sound that is not provably the game's own
def _laptop_rig(tmp_path, trained):
    store = KnowledgeStore(tmp_path / "k")
    _write_per_setup(store, trained)
    clock = ManualClock(0)
    bus = _Bus()
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda e: None)
    pipe.set_source_rate(SR)
    know = install_audio_knowledge(bus, clock, pipe, store, poll_s=1.0, game_settings=LAPTOP)
    return store, clock, bus, pipe, know


def _blocks(pipe: HeartbeatPipeline, clock: ManualClock, x16: np.ndarray, t0_s: float, game_only: bool) -> None:
    """Through ``process_block``, as the loopback service hands blocks over (the tag is set at capture)."""
    from deadbymapper.audio.blocks import AudioBlock

    for i in range(0, x16.size, 160):
        ts = int((t0_s + (i + 160) / SR) * 1e9)
        clock.set_ns(max(ts, clock.now_ns()))
        pipe.process_block(AudioBlock(ts_ns=ts, mono=x16[i : i + 160], game_only=game_only))


def _cues(bus) -> list[TrialCueObserved]:
    return [e for e in bus.events if isinstance(e, TrialCueObserved)]


def test_the_setup_is_known_at_once_when_the_app_passes_the_game_settings(tmp_path, trained):
    """app.py hands the game's settings to ``install_audio_knowledge``: the detector listens with its setup's
    thresholds before any GameSettingsObserved arrives."""
    _store, _clock, bus, _pipe, know = _laptop_rig(tmp_path, trained)
    assert not [e for e in bus.events if isinstance(e, GameSettingsObserved)]
    assert [m.cue for m in know.detector.models] == [TrialCue.GENERATOR_COMPLETED]
    assert know.detector.models[0].threshold == 0.7
    know.close()


def test_a_cue_in_sound_that_is_not_the_games_own_publishes_nothing_and_health_says_why(tmp_path, trained):
    """Review of m20 (S1): device loopback (the fallback when process loopback fails) carries every program's sound.
    No published cue may come from it - a browser stream crossing the gates-powered threshold would set the gates
    powered - and health must say the game's own sound is not being captured, never "listening"."""
    _store, clock, bus, pipe, know = _laptop_rig(tmp_path, trained)
    bus.emit(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    rng = np.random.default_rng(21)
    x, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)  # a perfect cue
    _blocks(pipe, clock, x, 0.0, game_only=False)
    assert _cues(bus) == []
    status, detail = know.health()
    assert status == "degraded" and "listening" not in detail
    assert "the game's own sound is not being captured" in detail and "generator" in detail
    assert len(know.detector._steps) == 0  # nothing of it was even kept
    # process loopback is back: it listens again by itself
    _blocks(pipe, clock, x, 8.0, game_only=True)
    assert [e.cue for e in _cues(bus)] == [TrialCue.GENERATOR_COMPLETED]
    status, detail = know.health()
    assert status == "ok" and "listening for generator" in detail
    know.close()
    assert pipe.taps == [] and pipe.game_taps == []


def test_after_a_stretch_of_other_sound_the_detector_starts_from_an_empty_background(tmp_path, trained):
    """The detector's background must hold the game's own sound only: history from before the gap is dropped, so for
    the first pattern + background seconds after the game's sound returns nothing can fire (a background that held
    another program's sound, or the game's from before a gap, is as wrong as one that held silence)."""
    _store, clock, bus, pipe, know = _laptop_rig(tmp_path, trained)
    bus.emit(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH))
    rng = np.random.default_rng(22)
    _blocks(pipe, clock, background(rng, 6.0, 0.03, hard=False), 0.0, game_only=True)
    assert len(know.detector._steps) > 30
    _blocks(pipe, clock, background(rng, 2.0, 0.3, hard=False), 6.0, game_only=False)  # loud, someone else's
    assert len(know.detector._steps) == 0
    need_s = (trained.pattern_steps + trained.bg_steps) * cuelib.STEP_S
    early, _ = example(rng, 0.03, at=0.4, dur=need_s, hard=False, amp=LOUD)  # a cue right after the return
    _blocks(pipe, clock, early, 8.0, game_only=True)
    assert _cues(bus) == []
    later, _ = example(rng, 0.03, at=4.0, dur=8.0, hard=False, amp=LOUD)  # once a background of game sound exists
    _blocks(pipe, clock, later, 8.0 + need_s, game_only=True)
    assert [e.cue for e in _cues(bus)] == [TrialCue.GENERATOR_COMPLETED]
    know.close()


def test_a_replay_counts_as_the_games_own_sound_only_when_its_recording_says_so(tmp_path):
    import json

    from deadbymapper.core.clock import ManualClock as _Clock
    from deadbymapper.recording.media_replay import ReplayAudioSource, ReplayTimebase
    from test_learning_core import make_session

    d = make_session(tmp_path, "2026-12-16_120000")
    tb = ReplayTimebase(_Clock(0), start_rec_ns=0)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["media"] = {"audio_source": "process"}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert ReplayAudioSource(d, tb).game_audio is True
    meta["media"] = {"audio_source": "device"}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert ReplayAudioSource(d, tb).game_audio is False


def test_a_judgement_applies_only_to_setups_that_recorded_the_machine():
    """N4: a key that recorded the volume alone agrees with every machine at that volume - it publishes nowhere."""
    judged = {"published": True, "threshold": 1.0}
    poor = {"setups": {cuelib.setup_key({"MainVolume": "60"}): judged}}
    assert cuelib.setup_entry(poor, LAPTOP) is None
    assert cuelib.setup_entry(poor, {"MainVolume": "60"}) is None
    no_res = {"setups": {cuelib.setup_key({"MainVolume": "60", "UseHeadphones": "true"}): judged}}
    assert cuelib.setup_entry(no_res, LAPTOP) is None
    machine = {k: LAPTOP[k] for k in ("ResolutionSizeX", "ResolutionSizeY", "MainVolume")}
    full = {"setups": {cuelib.setup_key(machine): judged, **poor["setups"]}}
    assert cuelib.setup_entry(full, LAPTOP) == (cuelib.setup_key(machine), judged)  # pools into the live key
    assert cuelib.setup_entry({"setups": {cuelib.setup_key(LAPTOP): judged}}, LAPTOP) == (
        cuelib.setup_key(LAPTOP),
        judged,
    )


def test_nothing_in_the_app_listens_on_the_ungated_tap():
    """Review of M20: ``HeartbeatPipeline.taps`` gets every block, also other programs' sound when the capture falls
    back to device loopback. A learned result may only come from ``game_taps``; the ungated list is for developer tools."""
    import re
    from pathlib import Path

    import deadbymapper

    listens = re.compile(r"(?<![a-z_])taps\s*\.\s*(append|extend|insert)|(?<![a-z_])taps\s*(\+=|=\s*\[[^\]])")
    found = []
    for path in Path(deadbymapper.__file__).parent.rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if listens.search(line):
                found.append(f"{path.name}:{n}: {line.strip()}")
    assert found == []
