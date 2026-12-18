"""Audio learners (learning/learners/audio_cues.py, heartbeat.py) and their training helpers, on a
SYNTHETIC session (no game audio): the learner contract end to end through a tmp KnowledgeStore, and
the learned terror-radius presence model inside the live analyser (tier change latency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deadbymapper.audio import cues as cuelib
from deadbymapper.audio.heartbeat import HeartbeatAnalyzer
from deadbymapper.audio.pipeline import HeartbeatPipeline
from deadbymapper.audio.tr_presence import TrPresenceModel
from deadbymapper.audio.training import cue_moments, terror_intervals
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import TerrorRadiusObserved, TrialCue
from deadbymapper.learning.learner import Learner, LearnerContext
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners.audio_cues import AudioCuesLearner
from deadbymapper.learning.learners.heartbeat import HeartbeatLearner
from deadbymapper.learning.store import KnowledgeStore

SR = 48000
T0 = 10**12  # session clock of the first sample


def _tone(f0: float, dur: float, amp: float, sr: int = SR, harm: int = 4) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, harm + 1))
    env = np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.05)
    return (amp * env * x).astype(np.float32)


def _noise(rng: np.random.Generator, dur: float, amp: float = 0.03) -> np.ndarray:
    return (amp * rng.standard_normal(int(dur * SR))).astype(np.float32)


def _tr_sound(rng: np.random.Generator, dur: float) -> np.ndarray:
    """A TR-like layer: 'lub-dub' low thumps at ~1.6 Hz plus a 220 Hz drone."""
    t = np.arange(int(dur * SR)) / SR
    thump = np.zeros_like(t)
    for beat in np.arange(0, dur, 0.62):
        for d in (0.0, 0.18):
            m = (t >= beat + d) & (t < beat + d + 0.09)
            thump[m] += np.sin(2 * np.pi * 55 * (t[m] - beat - d)) * np.hanning(m.sum())
    drone = 0.03 * np.sin(2 * np.pi * 220 * t) + 0.015 * np.sin(2 * np.pi * 440 * t)
    return (0.25 * thump + drone).astype(np.float32)


class FakeSession:
    """The slice of SessionData the audio learners use."""

    def __init__(self, x: np.ndarray, sid: str = "S1") -> None:
        self.x = x
        self.id = sid
        self.has_audio = True
        self.game_settings = {"MainVolume": "40"}
        self.trials: list = []

    def _idx(self, t_ns: int) -> int:
        return int(np.clip((t_ns - T0) * SR // 1_000_000_000, 0, self.x.size))

    def audio(self, start_ns: int, end_ns: int) -> tuple[np.ndarray, int]:
        return self.x[self._idx(start_ns) : self._idx(end_ns)], SR

    def audio_start_ns(self, start_ns: int) -> int:
        return T0 + int(self._idx(start_ns) * 1e9 / SR)


def ns(t: float) -> int:
    return T0 + int(t * 1e9)


@pytest.fixture(scope="module")
def cue_session() -> tuple[FakeSession, list[float]]:
    rng = np.random.default_rng(5)
    dur = 150.0
    x = _noise(rng, dur)
    gens = [20.0, 45.0, 70.0, 95.0, 120.0]  # 5 -> 0
    for t in gens:
        c = _tone(800.0, 1.2, 0.08)
        i = int((t - 0.2) * SR)  # the sound starts 0.2 s before the HUD shows the new count
        x[i : i + c.size] += c
    for t in (33.0, 58.0, 108.0):  # distractors
        c = _tone(float(rng.uniform(300, 2500)), 0.8, 0.06, harm=2)
        x[int(t * SR) : int(t * SR) + c.size] += c
    return FakeSession(x), gens


def _labels(gens: list[float]) -> list[dict]:
    items = [{"kind": "trial", "index": 0, "start_ns": ns(2.0), "end_ns": ns(148.0), "role": "survivor"}]
    items.append({"kind": "gen_counter", "t_ns": ns(3.0), "remaining": 5})
    for k, t in enumerate(gens):
        items.append({"kind": "gen_counter", "t_ns": ns(t), "remaining": 4 - k})
    return items


def test_audio_learners_are_discovered_and_follow_the_contract():
    names = {ln.name for ln in all_learners()}
    assert {"audio_cues", "heartbeat"} <= names
    for ln in (AudioCuesLearner(), HeartbeatLearner()):
        assert isinstance(ln, Learner)
        assert ln.needs_media and isinstance(ln.version, int) and ln.requires == ("trial_timeline",)
        assert ln.describe({}) == [] and ln.level({}) == 0.0


def test_a_label_delivered_twice_is_counted_once():
    """The timeline evidence already carries the manual labels; reading them again must not double a
    trial span (which would count every labelled second twice)."""
    from deadbymapper.audio.training import terror_intervals, timeline_of, trial_spans
    from deadbymapper.learning.labels import write_manual_labels
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.store import KnowledgeStore

    class _Session:
        id = "s1"
        trials: tuple = ()

    manual = [
        {"kind": "trial", "index": 0, "start_ns": ns(10.0), "end_ns": ns(100.0), "role": "survivor"},
        {"kind": "terror", "t_ns": ns(20.0), "present": True},
        {"kind": "terror", "t_ns": ns(50.0), "present": False},
    ]
    import tempfile
    from pathlib import Path

    store = KnowledgeStore(Path(tempfile.mkdtemp()) / "know")
    write_manual_labels(store, "s1", manual)
    merged_by_timeline = [{**m, "source": "manual"} for m in manual]
    detected = {"kind": "trial", "index": 0, "start_ns": ns(12.0), "end_ns": ns(98.0), "role": "survivor"}
    ctx = LearnerContext(store, {"trial_timeline": [*merged_by_timeline, detected]})
    timeline = timeline_of(_Session(), ctx)
    assert len([i for i in timeline if i["kind"] == "trial"]) == 2  # one manual, one detected
    spans = trial_spans(_Session(), timeline)
    assert spans == [(ns(10.0), ns(100.0))]
    intervals = terror_intervals(timeline, spans)
    assert intervals == [(ns(20.0), ns(50.0), True), (ns(50.0), ns(100.0), False)]
    assert trial_spans(_Session(), [detected, {**detected, "start_ns": ns(50.0), "end_ns": ns(120.0)}]) == [
        (ns(12.0), ns(120.0))
    ]


def test_cue_moments_from_the_generator_counter_and_manual_priority():
    items = [
        {"kind": "gen_counter", "t_ns": 100, "remaining": 2, "source": "manual"},
        {"kind": "gen_counter", "t_ns": 5 * 10**9, "remaining": 1, "source": "manual"},
        {"kind": "gen_counter", "t_ns": 9 * 10**9, "remaining": 0, "source": "manual"},
        {"kind": "gen_counter", "t_ns": 5 * 10**9 + 10**9, "remaining": 1},  # detected 1 s later: duplicate
        {"kind": "gen_counter", "t_ns": 0, "remaining": 2},
        {"kind": "cue", "t_ns": 20 * 10**9, "cue": "survivor_hooked", "source": "manual"},
        {"kind": "cue", "t_ns": 21 * 10**9, "cue": "survivor_hooked"},  # duplicate of the manual one
        {"kind": "cue", "t_ns": 30 * 10**9, "cue": "not_a_cue"},
    ]
    got = [(m.cue, m.t_ns, m.source) for m in cue_moments(items)]
    assert got == [
        (TrialCue.GENERATOR_COMPLETED, 5 * 10**9, "manual"),
        (TrialCue.GENERATOR_COMPLETED, 9 * 10**9, "manual"),
        (TrialCue.EXIT_GATES_POWERED, 9 * 10**9, "manual"),
        (TrialCue.SURVIVOR_HOOKED, 20 * 10**9, "manual"),
    ]


def test_terror_intervals_skip_unknown_spans():
    items = [
        {"kind": "terror", "t_ns": 10, "present": False, "source": "manual"},
        {"kind": "terror", "t_ns": 20, "present": True, "source": "manual"},
        {"kind": "terror", "t_ns": 30, "present": None, "source": "manual"},  # heart not visible
        {"kind": "terror", "t_ns": 40, "present": False, "source": "manual"},
    ]
    assert terror_intervals(items, [(0, 50)]) == [(10, 20, False), (20, 30, True), (40, 50, False)]


def test_audio_cues_learner_end_to_end(tmp_path, cue_session):
    session, gens = cue_session
    store = KnowledgeStore(tmp_path / "k")
    from deadbymapper.learning.labels import write_manual_labels

    write_manual_labels(store, session.id, _labels(gens))
    ln = AudioCuesLearner()
    ctx = LearnerContext(store, {}, store.evidence_dir(ln.name, session.id))
    items = ln.extract(session, ctx)
    pos = [i for i in items if i["kind"] == "positive"]
    assert [i["cue"] for i in pos].count("generator_completed") == 5
    assert [i["cue"] for i in pos].count("exit_gates_powered") == 1
    assert all(i["label_source"] == "manual" for i in pos)
    assert any(i["kind"] == "negative" for i in items)
    for i in items:
        if "file" in i:
            assert (ctx.sidecar_dir / i["file"]).exists()
    store.write_evidence(ln.name, session.id, ln.version, items)
    knowledge = ln.aggregate(store.evidence(ln.name), LearnerContext(store))
    gen = knowledge["cues"]["generator_completed"]
    assert gen["examples"] == 5 and gen["calibrated"] is False  # one session
    # data honesty: one session's trial cannot be held out from itself - no threshold can be chosen inside folds
    why = gen["setups"]["MainVolume=40"]["withheld"]
    assert why.startswith("too few of this setup's moments (") and "in 1 trials) to choose a threshold" in why
    assert gen["publish"] is False
    assert gen["setups"]["MainVolume=40"]["published"] is False
    assert gen["onset_offset_s"] == pytest.approx(-0.2, abs=0.15)  # learned: the sound leads the HUD
    assert knowledge["trusted"] is True and knowledge["setups"]["MainVolume=40"]["whole_trials"] == 1
    store.write_section(ln.name, knowledge)
    models = cuelib.models_from_knowledge(
        store.section(ln.name), store.section_dir(cuelib.SECTION), {"MainVolume": "40"}
    )
    assert {m.cue for m in models} == {TrialCue.GENERATOR_COMPLETED, TrialCue.EXIT_GATES_POWERED}
    assert not any(m.publish for m in models)
    metrics = ln.evaluate(store.evidence(ln.name), knowledge)
    assert metrics["whole_trials"] == 1.0 and metrics["generator_completed.volume 40.published"] == 0.0
    lines = ln.describe(knowledge)
    assert f"Generator done sound: trained on 5 examples from 1 session - not used yet: volume 40: {why}" in lines
    assert (
        "Exit gates powered sound: trained on 1 example from 1 session - not used yet: needs 3 confirmed examples"
    ) in lines
    assert not [s for s in lines if "listening" in s]  # never "listening" for something that does not publish
    assert 0.0 < ln.level(knowledge) < 1.0


def test_describe_and_level_count_what_trained_not_what_was_labelled():
    ln = AudioCuesLearner()
    knowledge = {
        "examples": {"generator_completed": 34, "survivor_hooked": 65, "exit_gate_opened": 2, "survivor_sacrificed": 2},
        "cues": {
            "generator_completed": {"examples": 34, "sessions": 9, "publish": True, "withheld": ""},
            "survivor_hooked": {
                "examples": 34,
                "sessions": 10,
                "publish": False,
                "withheld": "held-out detection 47% < 50%",
            },
            "exit_gate_opened": {"examples": 2, "sessions": 2, "publish": False, "withheld": ""},
        },
        "not_learned": {"survivor_sacrificed": "no example is confirmed by its sound"},
    }
    lines = ln.describe(knowledge)
    assert lines == [
        "Generator done sound: trained on 34 examples from 9 sessions - in use",
        "Exit gate opening sound: trained on 2 examples from 2 sessions - not used yet: needs 3 confirmed examples",
        "Hook scream: trained on 34 examples from 10 sessions (31 of 65 labelled moments not confirmed by their"
        " sound) - not used yet: held-out detection 47% < 50%",
        "Sacrifice sound: 2 labelled moments, nothing learned (no example is confirmed by its sound)",
    ]
    # level: generator 34 -> 1.0, hook 34 -> 1.0, gate opened 2 -> 0.2, sacrifice and gates powered 0
    assert ln.level(knowledge) == pytest.approx((1.0 + 1.0 + 0.2) / 5)


@pytest.fixture(scope="module")
def tr_session() -> tuple[FakeSession, list[tuple[float, float, bool]]]:
    rng = np.random.default_rng(9)
    spans = [(0.0, 20.0, False), (20.0, 45.0, True), (45.0, 70.0, False), (70.0, 95.0, True), (95.0, 120.0, False)]
    x = _noise(rng, 120.0, 0.02)
    for a, b, p in spans:
        if p:
            x[int(a * SR) : int(b * SR)] += _tr_sound(rng, b - a)
    return FakeSession(x), spans


def test_heartbeat_learner_learns_presence_and_says_how_well(tmp_path, tr_session):
    session, spans = tr_session
    store = KnowledgeStore(tmp_path / "k")
    from deadbymapper.learning.labels import write_manual_labels

    labels = [{"kind": "trial", "index": 0, "start_ns": ns(0.5), "end_ns": ns(119.5)}]
    labels += [{"kind": "terror", "t_ns": ns(a), "present": p} for a, _b, p in spans]
    write_manual_labels(store, session.id, labels)
    ln = HeartbeatLearner()
    ctx = LearnerContext(store, {}, store.evidence_dir(ln.name, session.id))
    items = ln.extract(session, ctx)
    assert items and items[0]["present_s"] > 30 and items[0]["absent_s"] > 30
    store.write_evidence(ln.name, session.id, ln.version, items)
    knowledge = ln.aggregate(store.evidence(ln.name), LearnerContext(store))
    m = ln.evaluate(store.evidence(ln.name), knowledge)
    assert m["auc"] > 0.95 and m["balanced_accuracy"] > 0.9
    assert knowledge["tiers"]["calibrated"] is False
    model = TrPresenceModel.from_json(knowledge["presence"])
    assert model is not None and model.calibrated is False
    assert ln.describe(knowledge) and 0.0 < ln.level(knowledge) < 1.0


def _presence_model(tmp_path, tr_session) -> TrPresenceModel:
    session, spans = tr_session
    store = KnowledgeStore(tmp_path / "k")
    from deadbymapper.learning.labels import write_manual_labels

    labels = [{"kind": "trial", "index": 0, "start_ns": ns(0.5), "end_ns": ns(119.5)}]
    labels += [{"kind": "terror", "t_ns": ns(a), "present": p} for a, _b, p in spans]
    write_manual_labels(store, session.id, labels)
    ln = HeartbeatLearner()
    ctx = LearnerContext(store, {}, store.evidence_dir(ln.name, session.id))
    store.write_evidence(ln.name, session.id, ln.version, ln.extract(session, ctx))
    return TrPresenceModel.from_json(ln.aggregate(store.evidence(ln.name), LearnerContext(store))["presence"])


def test_presence_model_drives_tiers_with_low_latency(tmp_path, tr_session):
    """Learned presence inside the live pipeline (0.1 s ticks): tier 0 while the TR layer is absent,
    tier > 0 within 0.4 s after it starts (the latency budget), back to 0 within 1 s after it stops;
    confidence <= 0.5 (uncalibrated)."""
    model = _presence_model(tmp_path, tr_session)

    rng = np.random.default_rng(99)  # a fresh world: 10 s quiet, then the TR layer, then quiet again
    x = _noise(rng, 30.0, 0.02)
    x[int(10 * SR) : int(20 * SR)] += _tr_sound(rng, 10.0)
    clock = ManualClock(0)
    out: list[TerrorRadiusObserved] = []
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(presence=model), out.append, tick_s=0.1)
    pipe.set_source_rate(SR)
    from deadbymapper.audio.blocks import AudioBlock

    for i in range(0, x.size, 480):  # 10 ms blocks
        ts = int((i + 480) / SR * 1e9)
        clock.set_ns(ts)
        pipe.process_block(AudioBlock(ts_ns=ts, mono=x[i : i + 480], game_only=True))
        pipe.maybe_analyze(ts)
    first_on = next(e for e in out if e.tier > 0)
    assert 10.0 < first_on.ts_ns / 1e9 < 10.4
    assert all(e.tier == 0 for e in out if 3.0 < e.ts_ns / 1e9 < 10.0)
    off = next(e for e in out if e.tier == 0 and e.ts_ns / 1e9 > 20.0)
    assert off.ts_ns / 1e9 < 21.0  # leaving is slower (~0.9 s): the 0.5 s window must drain; erring late is safe
    assert all(e.confidence <= 0.5 for e in out if e.tier > 0)


def test_snippets_with_missing_audio_blocks_are_not_extracted():
    """A starved recording lost most of its audio blocks; ``session.audio`` glues the survivors
    together, so a 'snippet' is short and its times are wrong (44 of the v2 examples): never learn it."""
    from deadbymapper.audio.training import audio16k

    rng = np.random.default_rng(2)
    full = FakeSession(_noise(rng, 20.0))
    assert audio16k(full, ns(5.0), ns(11.0)) is not None

    class Gappy(FakeSession):
        def audio(self, start_ns, end_ns):  # only a third of the blocks survived
            x, sr = super().audio(start_ns, end_ns)
            return x[: x.size // 3], sr

    assert audio16k(Gappy(full.x), ns(5.0), ns(11.0)) is None


# --------------------------------------------------------------------------- m20: the per-session steps cache
def _cue_store(tmp_path, cue_session):
    from deadbymapper.learning.labels import write_manual_labels

    session, gens = cue_session
    store = KnowledgeStore(tmp_path / "k")
    write_manual_labels(store, session.id, _labels(gens))
    ln = AudioCuesLearner()
    ctx = LearnerContext(store, {}, store.evidence_dir(ln.name, session.id))
    store.write_evidence(ln.name, session.id, ln.version, ln.extract(session, ctx))
    return store, store.evidence_dir(ln.name, session.id)


def _section(store):
    import json

    ln = AudioCuesLearner()  # a fresh learner: nothing in memory
    ln.held_out_quality = False
    return json.dumps(ln.aggregate(store.evidence(ln.name), LearnerContext(store)), sort_keys=True)


def test_the_steps_cache_changes_nothing_and_follows_its_snippets(tmp_path, cue_session):
    from deadbymapper.learning.learners import audio_cues as lc

    store, folder = _cue_store(tmp_path, cue_session)
    cache = folder / lc.STEPS_CACHE
    first = _section(store)  # computed from the snippets, cache written
    assert cache.exists() and not list(folder.glob("*.tmp*"))
    stamp = cache.stat().st_mtime_ns
    assert _section(store) == first  # read from the cache: the same section
    assert cache.stat().st_mtime_ns == stamp  # nothing recomputed, nothing rewritten

    # a snippet that changes (re-extracted) is computed again from its file, the others are kept
    snip = sorted(folder.glob("neg_*.npy"))[0]
    a = np.load(snip)
    np.save(snip, (a // 2).astype(a.dtype))
    changed = _section(store)
    cache.unlink()
    assert _section(store) == changed  # == computing everything from the snippets

    # an unreadable cache is only slower
    cache.write_bytes(b"not a cache")
    assert _section(store) == changed
    loaded = lc.SessionSteps.load(folder, [snip.name])
    assert not loaded.dirty  # rewritten by the aggregate above, readable again

    # a cache of another feature version is not used
    import json

    with np.load(cache) as z:
        meta = json.loads(bytes(z["meta"]).decode())
        arrays = {k: z[k] for k in z.files if k != "meta"}
    meta["version"] = lc.STEPS_CACHE_VERSION + 1
    np.savez(cache, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
    assert lc.SessionSteps.load(folder, [snip.name]).dirty


def test_the_steps_cache_goes_with_its_session(tmp_path, cue_session):
    from deadbymapper.learning.learners import audio_cues as lc

    store, folder = _cue_store(tmp_path, cue_session)
    _section(store)
    assert (folder / lc.STEPS_CACHE).exists()
    store.clear_evidence("audio_cues", cue_session[0].id)  # a re-extraction or a purge
    assert not folder.exists()


# --------------------------------------------------------------------------- m20 round 2: whole trials (v4)
def _two_trial_timeline() -> list[dict]:
    return [
        {"kind": "trial", "index": 0, "start_ns": ns(2.0), "end_ns": ns(70.0), "role": "survivor"},
        {"kind": "trial", "index": 1, "start_ns": ns(80.0), "end_ns": ns(148.0), "role": "survivor"},
        {"kind": "gen_counter", "t_ns": ns(3.0), "remaining": 5},
        {"kind": "gen_counter", "t_ns": ns(20.0), "remaining": 4, "conf": 0.9},
        {"kind": "gen_counter", "t_ns": ns(45.0), "remaining": 3, "conf": 0.9},
        {"kind": "gen_counter", "t_ns": ns(81.0), "remaining": 5},
        {"kind": "gen_counter", "t_ns": ns(95.0), "remaining": 4, "conf": 0.9},
        {"kind": "gen_counter", "t_ns": ns(120.0), "remaining": 3, "conf": 0.9},
    ]


def _extract_two(tmp_path, session) -> tuple[KnowledgeStore, list[dict]]:
    store = KnowledgeStore(tmp_path / "k")
    tl = _two_trial_timeline()
    store.write_evidence("trial_timeline", session.id, 1, tl)  # what rejected.Sieve numbers trials by
    ln = AudioCuesLearner()
    ctx = LearnerContext(store, {"trial_timeline": tl}, store.evidence_dir(ln.name, session.id))
    items = ln.extract(session, ctx)
    store.write_evidence(ln.name, session.id, ln.version, items)
    return store, items


def test_whole_trials_are_kept_as_band_steps_with_their_moments_and_setup(tmp_path, cue_session):
    session, _gens = cue_session
    store, items = _extract_two(tmp_path, session)
    whole = [i for i in items if i["kind"] == "trial_steps"]
    assert [w["trial"] for w in whole] == [0, 1]
    folder = store.evidence_dir("audio_cues", session.id)
    for w, (a, b) in zip(whole, [(2.0, 70.0), (80.0, 148.0)], strict=True):
        steps = np.load(folder / w["file"])
        assert steps.dtype == np.float32 and steps.shape == (w["steps"], 24)
        pre = min(a, 20.0)  # 20 s before IN_MATCH where the recording has it
        assert w["steps"] == pytest.approx((b - a + pre) * 10, abs=12)
        assert w["s0_ns"] == ns(a) and w["opening"] is False  # no loading screen recorded: no game-rule guard
        assert [c for c, _t in w["moments"]] == ["generator_completed", "generator_completed"]
        assert steps.nbytes == 96 * w["steps"]  # 24 float32 per 100 ms: 0.58 MB per 10 minutes
    summary = next(i for i in items if i["kind"] == "summary")
    assert summary["setup"] == {"MainVolume": "40"} and summary["whole_trials"] == 2 and summary["whole_skipped"] == []


def test_a_trial_with_missing_sound_or_too_long_keeps_no_steps(tmp_path, cue_session, monkeypatch):
    from deadbymapper.learning.learners import audio_cues as lc

    session, _gens = cue_session

    class Gappy(FakeSession):
        def audio(self, start_ns, end_ns):  # the second trial was recorded while the app starved
            x, sr = super().audio(start_ns, end_ns)
            return (x[: x.size // 3], sr) if start_ns > ns(50.0) else (x, sr)

    _store, items = _extract_two(tmp_path, Gappy(session.x))
    summary = next(i for i in items if i["kind"] == "summary")
    assert [i["trial"] for i in items if i["kind"] == "trial_steps"] == [0]
    assert summary["whole_skipped"] == ["trial 1: sound incomplete"]
    monkeypatch.setattr(lc, "MAX_TRIAL_S", 60.0)
    _store, items = _extract_two(tmp_path / "b", session)
    assert not [i for i in items if i["kind"] == "trial_steps"]
    assert next(i for i in items if i["kind"] == "summary")["whole_skipped"] == [
        "trial 0: longer than 1 minutes",
        "trial 1: longer than 1 minutes",
    ]


def test_a_rejected_trials_steps_are_sieved_out_like_its_other_items(tmp_path, cue_session):
    from deadbymapper.learning import rejected

    session, _gens = cue_session
    store, items = _extract_two(tmp_path, session)
    assert {i["trial"] for i in items if i["kind"] == "positive"} == {0, 1}
    rejected.set_rejected(store, session.id, 1, True)
    kept = store.evidence("audio_cues")
    assert [i["trial"] for i in kept if i["kind"] == "trial_steps"] == [0]
    assert {i["trial"] for i in kept if i["kind"] == "positive"} == {0}
    assert all(i["start_ns"] < ns(78.0) for i in kept if i["kind"] == "negative")
    ln = AudioCuesLearner()
    data = ln._load(kept, LearnerContext(store))
    assert [t.trial for t in data.whole] == [0]


# --------------------------------------------------------------------------- m20 round 2: the digest and v4
class _Timeline:
    """Stands in for the vision timeline: one trial over the recorded 2 s, the counter dropping once."""

    name = "trial_timeline"
    title = "Timeline"
    version = 1
    requires: tuple[str, ...] = ()
    needs_media = True

    def extract(self, session, ctx):
        return [
            {"kind": "trial", "index": 0, "start_ns": int(0.5e9), "end_ns": int(1.6e9)},
            {"kind": "gen_counter", "t_ns": int(0.6e9), "remaining": 5},
            {"kind": "gen_counter", "t_ns": int(1.2e9), "remaining": 4, "conf": 0.9},
        ]

    def aggregate(self, evidence, ctx):
        return {"items": len(evidence)}

    def evaluate(self, evidence, knowledge):
        return {}

    def describe(self, knowledge):
        return []


def _game_session(root, name):
    """A recorded session (picture + sound) whose sound is provably the game's (process loopback)."""
    import json

    from test_learning_core import make_session

    d = make_session(root, name)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["media"] = {"audio_source": "process"}
    meta["game_settings"] = {**meta["game_settings"], **{"MainVolume": "60", "UseHeadphones": "True"}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def _evidence_is_whole(store, sid):
    doc = store.evidence_doc("audio_cues", sid)
    assert doc is not None and doc["version"] == AudioCuesLearner.version
    folder = store.evidence_dir("audio_cues", sid)
    named = {i["file"] for i in doc["items"] if "file" in i}
    assert named and all((folder / f).exists() for f in named)
    leftovers = {p.name for p in folder.iterdir()} - named - {"steps_cache.npz"}
    assert not leftovers  # nothing half-written from an ended run
    return doc


def test_a_session_whose_sound_is_gone_keeps_its_v3_evidence_is_never_asked_again_and_never_blocks_the_pruner(
    tmp_path,
):
    from deadbymapper.learning import digest as dg

    store = KnowledgeStore(tmp_path / "know")
    learners = [_Timeline(), AudioCuesLearner()]
    old = _game_session(tmp_path / "rec", "2026-11-11_010000")
    new = _game_session(tmp_path / "rec", "2026-12-16_120000")
    for d in (old, new):
        assert dg.digest_session(d, store, learners).ok
    # the old session was learned by v3 (no whole trials), then its media went
    doc = store.evidence_doc("audio_cues", old.name)
    v3_items = [i for i in doc["items"] if i["kind"] != "trial_steps"]
    store.write_evidence("audio_cues", old.name, 3, v3_items)
    ledger = store.ledger()
    ledger["sessions"][old.name]["learners"]["audio_cues"] = {"version": 3, "items": len(v3_items)}
    store.write_ledger(ledger)
    for p in list(old.iterdir()):
        if p.suffix in (".mp4", ".wav"):
            p.unlink()
    assert not dg.needs_digest(old, store, learners)  # nothing better can be extracted: not pending
    assert old not in dg.pending_sessions(store, learners, root=tmp_path / "rec")
    report = dg.digest_session(old, store, learners)
    assert report.skipped["audio_cues"] == "media already pruned"
    assert store.evidence_doc("audio_cues", old.name) == {**doc, "version": 3, "items": v3_items}  # kept as it was
    # and the pruner goes past it to the session that still has media
    assert dg.prune_media(store, 0.0, learners, root=tmp_path / "rec") == [new.name]
    # the aggregate takes the v3 session's snippets for training and the v4 session's whole trial for the test
    section = AudioCuesLearner().aggregate(store.evidence("audio_cues"), LearnerContext(store))
    assert section["evaluation"]["whole_trials"] == 1


@pytest.mark.parametrize("how", ["stopped", "ended"])
def test_a_digest_stopped_or_ended_inside_the_whole_trial_extraction_is_finished_by_the_next(tmp_path, how):
    from deadbymapper.learning import digest as dg
    from deadbymapper.learning.learners import audio_cues as lc

    class Killed(BaseException):
        pass

    store = KnowledgeStore(tmp_path / "know")
    learners = [_Timeline(), AudioCuesLearner()]
    d = _game_session(tmp_path / "rec", "2026-12-16_120000")
    # it was learned by v3 before: being redone, it must come off the record first
    store.write_evidence("audio_cues", d.name, 3, [{"kind": "summary", "trials": 1}])
    ledger = store.ledger()
    ledger["sessions"][d.name] = {"learners": {"audio_cues": {"version": 3, "items": 1}}, "audio_game_only": True}
    store.write_ledger(ledger)
    real = lc.AudioCuesLearner._whole_trials

    def interrupted(self, session, ctx, *a, **kw):
        np.save(ctx.sidecar_dir / "trial_000.npy", np.zeros((3, 24), np.float32))  # half-written
        if how == "ended":
            raise Killed
        ctx.should_stop = lambda: True
        ctx.checkpoint()

    lc.AudioCuesLearner._whole_trials = interrupted
    try:
        if how == "ended":
            with pytest.raises(Killed):
                dg.digest_session(d, store, learners)
        else:
            report = dg.digest_session(d, store, learners)
            assert report.skipped["audio_cues"] == "interrupted"
    finally:
        lc.AudioCuesLearner._whole_trials = real
    rec = store.ledger()["sessions"].get(d.name, {}).get("learners", {})
    assert "audio_cues" not in rec  # never "done" with half the work
    assert dg.needs_digest(d, store, learners)
    done = dg.digest_session(d, store, learners)
    assert done.ok and done.extracted.get("audio_cues")
    doc = _evidence_is_whole(store, d.name)
    assert [i["trial"] for i in doc["items"] if i["kind"] == "trial_steps"] == [0]
    assert not dg.needs_digest(d, store, learners)


def test_the_presence_model_judges_only_the_games_own_sound(tmp_path, tr_session):
    """Review of m20 (S1): the learned presence model was trained on the game's own sound (process loopback) and
    must not judge device loopback (every program's sound). While blocks are not the game's own it is not consulted
    (the M1 tempo path runs as before), and after the game's sound returns it waits for a window of it."""
    from deadbymapper.audio.blocks import AudioBlock

    model = _presence_model(tmp_path, tr_session)
    rng = np.random.default_rng(98)
    x = _noise(rng, 20.0, 0.02) + _tr_sound(rng, 20.0)  # the TR layer all the time
    clock = ManualClock(0)
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(presence=model), lambda e: None, tick_s=0.1)
    pipe.set_source_rate(SR)
    scored: list[tuple[float, bool]] = []
    for i in range(0, x.size, 480):
        ts = int((i + 480) / SR * 1e9)
        clock.set_ns(ts)
        game = not (5.0 <= ts / 1e9 < 12.0)  # process loopback failed for 7 s: device loopback in between
        pipe.process_block(AudioBlock(ts_ns=ts, mono=x[i : i + 480], game_only=game))
        pipe.maybe_analyze(ts)
        d = pipe.analyzer.diag
        scored.append((ts / 1e9, d is not None and d.presence is not None))
    assert any(on for t, on in scored if 3.0 < t < 5.0)  # the game's own sound: judged
    # someone else's: never judged from the first analysis tick on (ticks every 0.1 s; nothing is published between)
    assert not any(on for t, on in scored if 5.0 + 0.11 <= t < 12.0)
    window_s = model.window_frames * 0.01
    assert not any(on for t, on in scored if 12.0 <= t < 12.0 + window_s - 0.02)  # a full window first
    assert any(on for t, on in scored if 12.0 + window_s < t < 14.0)


def test_the_aggregate_streams_its_trials_and_judges_only_the_newest_window(tmp_path, cue_session, monkeypatch):
    """S2: the aggregate holds ONE trial's band steps at a time, whatever the number of trials, and judges per setup
    only the newest MAX_TRIAL_H_PER_SETUP trial-hours; the section says how many were left out."""
    import gc
    import shutil
    import weakref

    from deadbymapper.audio import cue_folds as cf

    store, ev = _cue_store(tmp_path, cue_session)
    ln = AudioCuesLearner()
    session, _gens = cue_session
    doc = store.evidence_doc(ln.name, session.id)
    copies = [f"2026-12-{d:02d}_120000" for d in (2, 3, 4, 5)]
    for sid in copies:  # the same trial under four more session ids
        dst = Path(store.evidence_dir(ln.name, sid))
        dst.mkdir(parents=True, exist_ok=True)
        for p in Path(ev).glob("*.npy"):
            shutil.copy(p, dst / p.name)
        store.write_evidence(ln.name, sid, ln.version, doc["items"])
    whole = [e for e in store.evidence(ln.name) if e.get("kind") == "trial_steps"]
    assert len(whole) == 5
    one_h = (whole[0]["end_ns"] - whole[0]["s0_ns"]) / 3.6e12
    monkeypatch.setattr(cf, "MAX_TRIAL_H_PER_SETUP", 2.5 * one_h)  # room for the newest two
    alive: weakref.WeakSet = weakref.WeakSet()
    most = [0]
    made = [0]
    real = cf.TrialPatches

    class Counted(real):
        def __init__(self, trial):
            super().__init__(trial)
            gc.collect()
            alive.add(self)
            made[0] += 1
            most[0] = max(most[0], len(alive))

    monkeypatch.setattr(cf, "TrialPatches", Counted)
    section = AudioCuesLearner().aggregate(store.evidence(ln.name), LearnerContext(store))
    assert made[0] == 2 and most[0] == 1
    assert section["evaluation"]["whole_trials"] == 2
    ((_key, left),) = section["window"]["left_out"].items()
    assert left["trials"] == 3 and left["older_than"] == sorted([*copies, session.id])[-2]  # newest by session id
    # ... and the snippets of the three sessions older than the window do not train either
    assert section["window"]["snippet_sessions_left_out"] == 3
    assert section["examples"]["generator_completed"] == 2 * len(_gens)
