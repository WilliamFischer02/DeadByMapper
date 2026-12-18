"""Audio learners (learning/learners/audio_cues.py, heartbeat.py) and their training helpers, on a
SYNTHETIC session (no game audio): the learner contract end to end through a tmp KnowledgeStore, and
the learned terror-radius presence model inside the live analyser (tier change latency)."""

from __future__ import annotations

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
    # data honesty: one session cannot give a HELD-OUT precision, so the cue is not published yet
    assert gen["publish"] is False and "precision" in gen["withheld"]
    assert gen["onset_offset_s"] == pytest.approx(-0.2, abs=0.15)  # learned: the sound leads the HUD
    store.write_section(ln.name, knowledge)
    models = cuelib.models_from_knowledge(store.section(ln.name), store.section_dir(cuelib.SECTION))
    assert {m.cue for m in models} == {TrialCue.GENERATOR_COMPLETED, TrialCue.EXIT_GATES_POWERED}
    metrics = ln.evaluate(store.evidence(ln.name), knowledge)
    assert metrics["generator_completed.detection_rate"] >= 0.8
    assert metrics["generator_completed.fa_in_sample"] == 1.0  # honest: single session
    lines = ln.describe(knowledge)
    assert (
        "Generator done sound: trained on 5 examples from 1 session"
        " - not used yet: held-out precision not measured (needs examples from 2 sessions)"
    ) in lines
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


def test_presence_model_drives_tiers_with_low_latency(tmp_path, tr_session):
    """Learned presence inside the live pipeline (0.1 s ticks): tier 0 while the TR layer is absent,
    tier > 0 within 0.4 s after it starts (the latency budget), back to 0 within 1 s after it stops;
    confidence <= 0.5 (uncalibrated)."""
    session, spans = tr_session
    store = KnowledgeStore(tmp_path / "k")
    from deadbymapper.learning.labels import write_manual_labels

    labels = [{"kind": "trial", "index": 0, "start_ns": ns(0.5), "end_ns": ns(119.5)}]
    labels += [{"kind": "terror", "t_ns": ns(a), "present": p} for a, _b, p in spans]
    write_manual_labels(store, session.id, labels)
    ln = HeartbeatLearner()
    ctx = LearnerContext(store, {}, store.evidence_dir(ln.name, session.id))
    store.write_evidence(ln.name, session.id, ln.version, ln.extract(session, ctx))
    model = TrPresenceModel.from_json(ln.aggregate(store.evidence(ln.name), LearnerContext(store))["presence"])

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
        pipe.process_block(AudioBlock(ts_ns=ts, mono=x[i : i + 480]))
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
