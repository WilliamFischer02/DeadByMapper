"""Learning core: session access, evidence -> knowledge digest, ledger, pruning, the digest worker."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from deadbymapper.capture.base import FrameMailbox
from deadbymapper.capture.frame import Frame
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock, MonotonicClock
from deadbymapper.core.events import (
    KeyEvent,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    UserMark,
    to_record,
)
from deadbymapper.learning import digest as dg
from deadbymapper.learning.labels import write_manual_labels
from deadbymapper.learning.learner import LearnerContext, ordered
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners.sessions import SessionsLearner
from deadbymapper.learning.service import LearnService
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.recording.media import MediaRecorder

cv2 = pytest.importorskip("cv2")


def _wait_for(pred, timeout_s: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(0.01)
    return False


def make_session(root: Path, name: str, *, media: bool = True, trial: bool = True) -> Path:
    """A tiny but complete learn session: 2 s of events, 20 frames, 2 s of a 440 Hz tone."""
    d = root / name
    d.mkdir(parents=True)
    s = 1_000_000_000
    events = [MatchStateChanged(ts_ns=0, state=MatchState.MENU)]
    if trial:
        events += [
            MapIdentified(ts_ns=s // 2, map_id="test_realm.test_arena", confidence=1.0, source=MapSource.MANUAL),
            MatchStateChanged(ts_ns=s // 2, state=MatchState.IN_MATCH),
            PlayerStatusObserved(ts_ns=int(1.5 * s), status=PlayerStatus.ESCAPED),
            MatchStateChanged(ts_ns=int(1.6 * s), state=MatchState.POST_MATCH),
        ]
    events.append(MatchStateChanged(ts_ns=2 * s, state=MatchState.MENU))
    (d / "events.jsonl").write_text("\n".join(json.dumps(to_record(e)) for e in events) + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"learn": media, "game_settings": {"FieldOfView": "95"}}), encoding="utf-8")
    if media:
        mailbox = FrameMailbox()
        rec = MediaRecorder(EventBus(synchronous=True), MonotonicClock(), d, mailbox, fps=10.0, max_width=160)
        rec.start()
        try:
            for i in range(20):
                img = np.full((90, 160, 3), i * 10, np.uint8)
                mailbox.put(Frame(ts_ns=i * (s // 10), image=img))
                assert _wait_for(lambda n=i + 1: rec.stats().frames == n)
            t = np.arange(4800, dtype=np.float32) / 48_000.0
            tone = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
            for i in range(20):
                rec.audio_tap(tone, 48_000, (i + 1) * (s // 10))
            assert _wait_for(lambda: rec.stats().audio_s >= 1.999)
        finally:
            rec.stop()
    return d


class CountingLearner:
    """Counts frames brighter than a threshold; knowledge = totals. Exercises every contract hook."""

    name = "bright"
    title = "Bright frames"
    version = 1
    requires: tuple[str, ...] = ()
    needs_media = True

    def __init__(self) -> None:
        self.extract_calls = 0

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        self.extract_calls += 1
        n = sum(1 for _ts, img in session.iter_frames() if img.mean() > 100)
        assert ctx.sidecar_dir is not None
        (ctx.sidecar_dir / "note.txt").write_text("sidecar", encoding="utf-8")
        return [{"bright": n, "v": self.version}]

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        return {"bright": sum(e["bright"] for e in evidence), "sessions": sorted({e["_session"] for e in evidence})}

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {"bright": float(knowledge["bright"])}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        return [f"{knowledge['bright']} bright frames"] if knowledge.get("bright") else []

    def level(self, knowledge: dict[str, Any]) -> float:
        return min(1.0, knowledge.get("bright", 0) / 40.0)


class DependentLearner(CountingLearner):
    name = "after_bright"
    requires = ("bright",)
    needs_media = False

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        return [{"bright": ctx.evidence_of("bright")[0]["bright"] * 2}]


class FailingLearner(CountingLearner):
    name = "broken"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        raise RuntimeError("boom")


# --------------------------------------------------------------------------- session access
def test_session_data_reads_frames_audio_and_trials(tmp_path):
    s = SessionData(make_session(tmp_path, "2026-01-01_000000"))
    try:
        assert s.has_video and s.has_audio and s.game_settings["FieldOfView"] == "95"
        assert len(s.frames_index) == 20 and abs(s.duration_s - 2.0) < 0.11
        ts, img = s.frame_at(1_040_000_000)  # nearest recorded frame is #10 at 1.0 s
        assert ts == 1_000_000_000 and img.shape == (90, 160, 3) and abs(int(img.mean()) - 100) <= 6
        assert [t for t, _ in s.iter_frames(500_000_000, 1_000_000_000)] == [k * 100_000_000 for k in range(5, 11)]
        assert len(list(s.iter_frames(every_s=0.5))) == 4
        x, sr = s.audio(500_000_000, 1_000_000_000)
        assert sr == 48_000 and 0.5 <= len(x) / sr <= 0.71  # whole blocks overlapping the window
        spec = np.abs(np.fft.rfft(x[:4800]))
        assert abs(int(np.argmax(spec)) * sr / 4800 - 440.0) < 11.0
        assert s.audio_start_ns(500_000_000) == 400_000_000
        (trial,) = s.trials
        assert trial.map_id == "test_realm.test_arena" and trial.outcome == "escaped"
        assert abs(trial.duration_s - 1.1) < 1e-6
    finally:
        s.close()


def test_thinned_and_skipping_reads_give_the_same_frames_as_reading_every_frame(tmp_path):
    """A short forward skip is decoded through instead of sought (``READ_THROUGH``): the very same pixels."""
    from deadbymapper.learning import session as sm

    d = make_session(tmp_path, "s")
    every = {ts: img.copy() for ts, img in SessionData(d).iter_frames()}
    for through in (0, sm.READ_THROUGH):
        s = SessionData(d)
        old, sm.READ_THROUGH = sm.READ_THROUGH, through
        try:
            for step in (0.2, 0.35):
                got = list(s.iter_frames(every_s=step))
                assert len(got) > 3 and all(np.array_equal(img, every[ts]) for ts, img in got)
            for k in (15, 3, 4, 19, 0, 13):  # backwards, forwards, a long jump
                assert np.array_equal(s.read_frame(k), every[s.frames_index[k][2]])
        finally:
            sm.READ_THROUGH = old
            s.close()


def test_session_data_tolerates_a_session_without_media(tmp_path):
    s = SessionData(make_session(tmp_path, "s", media=False, trial=False))
    assert not s.has_video and not s.has_audio and s.trials == [] and s.frame_at(0) is None
    x, _sr = s.audio(0, 10**9)
    assert x.size == 0


# --------------------------------------------------------------------------- digest
def test_digest_extracts_aggregates_and_is_idempotent(tmp_path):
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    bright, after = CountingLearner(), DependentLearner()
    learners = [after, bright]  # deliberately out of dependency order
    a = make_session(root, "2026-01-01_000000")
    report = dg.digest_session(a, store, learners)
    assert report.ok and report.extracted == {"bright": 1, "after_bright": 1}
    assert store.section("bright")["bright"] == 9  # frames 11..19 are brighter than 100
    assert store.section("after_bright")["bright"] == 18
    assert store.section("bright")["_meta"]["sessions"] == 1
    assert (store.evidence_dir("bright", a.name) / "note.txt").read_text(encoding="utf-8") == "sidecar"
    assert report.gains == ["9 bright frames", "18 bright frames"]
    assert not dg.needs_digest(a, store, learners)

    again = dg.digest_session(a, store, learners)  # nothing new to learn from the same session
    assert again.extracted == {} and bright.extract_calls == 1

    b = make_session(root, "2026-01-02_000000")
    assert [p.name for p in dg.pending_sessions(store, learners, root)] == [b.name]
    dg.digest_session(b, store, learners)
    assert store.section("bright")["bright"] == 18 and len(store.section("bright")["sessions"]) == 2
    assert [m["metrics"]["bright"]["bright"] for m in store.metrics()] == [9.0, 18.0]  # knowledge grows with data


def test_a_better_learner_version_relearns_only_while_the_media_exists(tmp_path):
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    a = make_session(root, "a")
    b = make_session(root, "b")
    for d in (a, b):
        dg.digest_session(d, store, [ln])
    assert dg.prune_media(store, keep_gb=0.0, learners=[ln], root=root) == ["a", "b"]
    assert not list(a.glob("*.mp4")) and (a / "events.jsonl").exists()
    assert store.ledger()["sessions"]["a"]["media"] is False

    ln.version = 2
    assert not dg.needs_digest(a, store, [ln])  # media gone: the old evidence is the best we have
    report = dg.digest_session(a, store, [ln])
    assert report.skipped == {"bright": "media already pruned"}
    assert store.evidence_doc("bright", "a")["version"] == 1

    c = make_session(root, "c")
    dg.digest_session(c, store, [ln])
    assert store.evidence_doc("bright", "c")["items"] == [{"bright": 9, "v": 2}]
    assert dg.rebuild(store, [ln]) == {"bright": {"bright": 27.0}}  # rebuilt from evidence alone


def test_a_video_in_use_is_kept_and_the_ledger_says_only_what_is_gone(tmp_path, monkeypatch):
    """Review 10: the Routes page plays a session's video back while the pruner runs; Windows refuses
    to delete the open file. The session then is NOT pruned (the ledger never claims more than the disk
    holds), the sessions after it still are, and the next prune takes it."""
    from pathlib import Path

    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    a = make_session(root, "a")
    b = make_session(root, "b")
    for d in (a, b):
        dg.digest_session(d, store, [ln])
    before = sorted(p.name for p in a.iterdir())
    real = Path.rename
    held = sorted(a.glob("*.mp4"))[-1]  # the segment the player has open (a rename needs delete access too)

    def rename(self, target):
        if self == held:
            raise PermissionError(13, "in use", str(self))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    assert dg.prune_media(store, keep_gb=0.0, learners=[ln], root=root) == ["b"]
    # ALL of a's media is still there under its own names (never a session of one segment and no sound)
    assert sorted(p.name for p in a.iterdir()) == before and not list(b.glob("*.mp4"))
    sessions = store.ledger()["sessions"]
    assert sessions["a"].get("media") is not False and sessions["b"]["media"] is False
    monkeypatch.setattr(Path, "rename", real)
    (a / ("frames_009.mp4" + dg.PRUNING_SUFFIX)).write_bytes(b"x")  # left by a prune that was killed
    assert dg.prune_media(store, keep_gb=0.0, learners=[ln], root=root) == ["a"]
    assert store.ledger()["sessions"]["a"]["media"] is False
    assert not list(a.glob("*.mp4")) and not list(a.glob("*" + dg.PRUNING_SUFFIX))


def test_a_prune_that_was_ended_half_way_is_undone_or_finished(tmp_path):
    """Review 10c: the worker can be ended at any line. While it was still renaming, the session gets its
    files back (never a fragment); once all had moved, the deleting is finished - also under the budget."""
    root, store, ln = tmp_path / "rec", KnowledgeStore(tmp_path / "know"), CountingLearner()
    a, b = make_session(root, "a"), make_session(root, "b")
    for d in (a, b):
        dg.digest_session(d, store, [ln])
    before = sorted(p.name for p in a.iterdir())
    media_a = [p for p in a.iterdir() if p.suffix in dg.MEDIA_SUFFIXES]
    assert len(media_a) >= 2
    media_a[0].rename(a / (media_a[0].name + dg.PRUNING_SUFFIX))
    for p in [p for p in b.iterdir() if p.suffix in dg.MEDIA_SUFFIXES]:
        p.rename(b / (p.name + dg.PRUNING_SUFFIX))
    assert dg.prune_media(store, keep_gb=100.0, learners=[ln], root=root) == []
    assert sorted(p.name for p in a.iterdir()) == before
    assert not [p for p in b.iterdir() if p.suffix in (*dg.MEDIA_SUFFIXES, dg.PRUNING_SUFFIX)]


def test_prune_never_touches_undigested_or_protected_sessions(tmp_path):
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    a, b, c = (make_session(root, n) for n in "abc")
    dg.digest_session(a, store, [ln])
    dg.digest_session(b, store, [ln])
    assert dg.prune_media(store, keep_gb=0.0, learners=[ln], root=root, protect=("b",)) == ["a"]
    assert list(b.glob("*.mp4")) and list(c.glob("*.mp4"))  # b protected (being recorded), c not learned yet
    assert dg.prune_media(store, keep_gb=1.0, learners=[ln], root=root) == []  # under budget: keep everything


def test_a_session_that_never_digests_cannot_fill_the_disk(tmp_path):
    """Normally undigested media is sacred; above the hard ceiling the oldest goes anyway."""
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    a, b, c = (make_session(root, n) for n in "abc")  # none digested
    size = dg.media_bytes(root)
    budget_gb = (size / 3 * 1.25) / 1e9  # ceiling = 2.5 sessions' worth: exactly one of three must go
    assert dg.prune_media(store, keep_gb=size / 1e9, learners=[ln], root=root) == []  # under budget
    pruned = dg.prune_media(store, keep_gb=budget_gb, learners=[ln], root=root, protect=("a",))
    assert pruned == ["b"]  # oldest unprotected first, and only as many as needed
    assert list(a.glob("*.mp4")) and list(c.glob("*.mp4")) and not list(b.glob("*.mp4"))
    assert (b / "events.jsonl").exists()


def test_one_failing_learner_does_not_lose_the_others(tmp_path):
    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    report = dg.digest_session(a, store, [FailingLearner(), CountingLearner()])
    assert not report.ok and "boom" in report.errors["broken"]
    assert store.section("bright")["bright"] == 9
    assert dg.needs_digest(a, store, [FailingLearner(), CountingLearner()])  # the failed learner stays pending


def test_a_long_extraction_yields_to_a_trial_and_is_retried_later(tmp_path):
    """A learner that polls ctx.checkpoint() stops when a trial starts; nothing half-done is stored and
    the session stays pending for that learner."""

    class Slow(CountingLearner):
        name = "slow"

        def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
            assert ctx.sidecar_dir is not None
            (ctx.sidecar_dir / "partial.bin").write_bytes(b"x")
            for _ts, _img in session.iter_frames():
                ctx.checkpoint()
            return [{"bright": 1}]

    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    learners = [Slow(), CountingLearner()]
    stop = [False]

    def should_stop() -> bool:
        stop[0] = True  # "a trial started" right after the first check
        return False

    polls = iter([False, True])
    report = dg.digest_session(a, store, learners, should_stop=lambda: next(polls, True))
    assert report.skipped.get("slow") == "interrupted" or report.skipped.get("bright") == "interrupted"
    assert store.evidence_doc("slow", "a") is None
    assert not (store.evidence_dir("slow", "a") / "partial.bin").exists()
    assert dg.needs_digest(a, store, learners)
    done = dg.digest_session(a, store, learners)  # the trial is over: finish the job
    assert done.ok and store.evidence_doc("slow", "a")["items"] == [{"bright": 1}]
    assert not dg.needs_digest(a, store, learners)
    _ = should_stop


def test_better_evidence_upstream_re_extracts_what_was_built_on_it(tmp_path):
    """A learner version bump re-extracts that learner AND the learners that depend on it (hard
    ``requires`` or soft ``uses``), even though their own version did not change."""

    class Soft(CountingLearner):
        name = "soft_user"
        needs_media = False
        uses = ("bright", "not_installed")

        def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
            self.extract_calls += 1
            return [{"bright": ctx.evidence_of("bright")[0]["v"]}]

    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    bright, hard, soft = CountingLearner(), DependentLearner(), Soft()
    learners = [soft, hard, bright]
    assert next(ln.name for ln in ordered(learners)) == "bright"  # soft users run after what they read
    dg.digest_session(a, store, learners)
    assert store.evidence_doc("soft_user", "a")["items"] == [{"bright": 1}]
    assert dg.digest_session(a, store, learners).extracted == {}  # nothing changed: nothing re-done

    bright.version = 2
    report = dg.digest_session(a, store, learners)
    assert set(report.extracted) == {"bright", "after_bright", "soft_user"}
    assert store.evidence_doc("soft_user", "a")["items"] == [{"bright": 2}]
    assert soft.extract_calls == 2


def test_learner_ordering_rejects_unknown_requirements_and_cycles():
    class A(CountingLearner):
        name, requires = "a", ("b",)

    class B(CountingLearner):
        name, requires = "b", ("a",)

    with pytest.raises(ValueError, match="cycle"):
        ordered([A(), B()])
    with pytest.raises(ValueError, match="unknown"):
        ordered([DependentLearner()])
    assert [ln.name for ln in ordered([DependentLearner(), CountingLearner()])] == ["bright", "after_bright"]


def test_the_built_in_sessions_learner_counts_play_time_without_media(tmp_path):
    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a", media=False)
    report = dg.digest_session(a, store, all_learners())
    assert report.ok
    k = store.section("sessions")
    assert k["sessions"] == 1 and k["trials"] == 1 and k["trials_by_map"] == {"test_realm.test_arena": 1}
    assert report.gains and "1 trials on 1 maps" in report.gains[0]


# --------------------------------------------------------------------------- digest worker
def test_digest_worker_waits_for_the_trial_to_end_and_reports_what_it_learned(tmp_path):
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    make_session(root, "a")
    make_session(root, "b")
    in_trial = [True]
    svc = LearnService(
        EventBus(synchronous=True),
        ManualClock(),
        store=store,
        learners=[CountingLearner()],
        root=root,
        keep_media_gb=0.0,
        busy=lambda: in_trial[0],
    )
    svc.active_session = "b"  # still being recorded
    assert svc.step() is False
    assert svc.view().state == "waiting" and svc.view().sessions_pending == 1
    in_trial[0] = False
    assert svc.step() is True
    v = svc.view()
    assert (v.state, v.sessions_digested, v.sessions_pending) == ("idle", 1, 0)
    assert v.last_gain == ("9 bright frames",)
    (topic,) = v.topics
    assert (topic.key, topic.title, topic.detail) == ("bright", "Bright frames", "9 bright frames")
    assert abs(topic.level - 9 / 40) < 1e-9 and topic.trend == pytest.approx(9 / 40)
    assert not list((root / "a").glob("*.mp4")) and list((root / "b").glob("*.mp4"))  # pruned vs protected
    assert svc.step() is False  # "b" is the active session
    svc.active_session = None
    assert svc.step() is True and svc.view().sessions_digested == 2


def _health_session(root: Path, name: str, details: list[tuple[float, str]], *, audio_from_s: float = 0.6) -> Path:
    """A legacy session (no audio_source in meta) whose audio service reported ``details`` over time."""
    from deadbymapper.core.events import ServiceHealth

    d = make_session(root, name)
    s = 1_000_000_000
    lines = [
        json.dumps(to_record(ServiceHealth(ts_ns=int(t * s), service="audio.heartbeat", status="ok", detail=text)))
        for t, text in details
    ]
    with (d / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    idx = [
        ln
        for ln in (d / "audio.idx").read_text(encoding="ascii").splitlines()
        if int(ln.split(",")[3]) >= audio_from_s * s
    ]
    (d / "audio.idx").write_text("\n".join(idx) + "\n", encoding="ascii")
    return d


def test_only_sessions_whose_sound_is_provably_the_games_own_count_as_game_only(tmp_path):
    root = tmp_path / "rec"
    plain = SessionData(make_session(root, "no_evidence"))
    assert plain.audio_game_only is False  # nothing says where the sound came from: do not trust it
    marked = make_session(root, "marked")
    (marked / "meta.json").write_text(
        json.dumps({"learn": True, "media": {"audio_source": "process"}}), encoding="utf-8"
    )
    assert SessionData(marked).audio_game_only is True
    (marked / "meta.json").write_text(
        json.dumps({"learn": True, "media": {"audio_source": "device"}}), encoding="utf-8"
    )
    assert SessionData(marked).audio_game_only is False
    ok = _health_session(root, "legacy_process", [(0.1, "process loopback: Dead by Daylight (pid 1), 48000 Hz")])
    assert SessionData(ok).audio_game_only is True
    mixed = _health_session(
        root,
        "legacy_mixed",
        [
            (0.1, "process loopback: Dead by Daylight (pid 1), 48000 Hz"),
            (1.0, "device loopback: Speakers (captures ALL)"),
        ],
    )
    assert SessionData(mixed).audio_game_only is False
    # sound recorded BEFORE the first "process loopback" report cannot be vouched for
    late = _health_session(root, "legacy_late", [(1.5, "process loopback: Dead by Daylight (pid 1), 48000 Hz")])
    assert SessionData(late).audio_game_only is False


def test_audio_evidence_of_a_session_that_is_not_game_only_is_purged_even_after_its_media_is_gone(tmp_path):
    """Evidence written before the game-only rule existed must not keep feeding the models."""

    class Snippets(CountingLearner):
        name = "snips"
        game_audio_only = True

        def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
            assert ctx.sidecar_dir is not None
            (ctx.sidecar_dir / "clip.npy").write_bytes(b"raw audio")
            return [{"bright": 1}]

    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = Snippets()
    good = _health_session(root, "good", [(0.1, "process loopback: Dead by Daylight (pid 1), 48000 Hz")])
    bad = make_session(root, "bad")  # nothing vouches for its sound
    # as an older build would have left it: evidence for both, media of "bad" already pruned
    for d in (good, bad):
        store.write_evidence("snips", d.name, 1, [{"bright": 1}])
        (store.evidence_dir("snips", d.name) / "clip.npy").write_bytes(b"raw audio")
    ledger = store.ledger()
    for d in (good, bad):
        ledger["sessions"][d.name] = {"learners": {"snips": {"version": 1, "items": 1}}}
    store.write_ledger(ledger)
    for p in bad.glob("*"):
        if p.suffix in dg.MEDIA_SUFFIXES:
            p.unlink()

    assert {p.name for p in dg.pending_sessions(store, [ln], root)} == {"good", "bad"}  # not yet vetted
    for d in (good, bad):
        dg.digest_session(d, store, [ln])
    assert store.evidence_doc("snips", "bad")["items"] == []
    assert not (store.evidence_dir("snips", "bad") / "clip.npy").exists()
    assert store.evidence_doc("snips", "good")["items"] == [{"bright": 1}]
    assert store.section("snips")["bright"] == 1  # the model was rebuilt without the purged session
    assert dg.pending_sessions(store, [ln], root) == []  # vetted once, not re-checked every poll
    assert store.ledger()["sessions"]["bad"]["audio_game_only"] is False


# --------------------------------------------------------------------------- sessions in which nothing was played
class TimelineStub(CountingLearner):
    """Stands in for the screen timeline: a trial where the recorded states had one, a menu otherwise."""

    name = "trial_timeline"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [{"kind": "eval", "frames": len(session.frames_index)}]
        items.append({"kind": "state", "t_ns": 0, "state": "menu", "conf": 0.9})
        for t in session.trials:
            items.append({"kind": "trial", "index": t.index, "start_ns": t.start_ns, "end_ns": t.end_ns})
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        return {"trials": sum(1 for e in evidence if e.get("kind") == "trial")}

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        return []

    def level(self, knowledge: dict[str, Any]) -> float:
        return 0.0


def _add_events(session_dir: Path, events: list[Any]) -> None:
    with (session_dir / "events.jsonl").open("a", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(to_record(e), separators=(",", ":")) + "\n")


class MediaTimeline(TimelineStub):
    """... and, like the real one, it needs the picture."""

    needs_media = True


def test_a_session_of_the_app_without_the_game_is_removed_and_a_pruned_one_never(tmp_path):
    """The app open with the game closed (2026-12-18, 100 minutes): no frame and no sound was ever stored, so the screen
    timeline was skipped as "media already pruned", nobody could say that nothing was played, and the folder stayed for
    good - one per start of the app. Empty index files say that there never was a picture; then the events decide."""
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    learners = [MediaTimeline(), SessionsLearner()]

    def no_game(name: str, **kw: Any) -> Path:
        d = make_session(root, name, media=False, **kw)
        (d / "meta.json").write_text(json.dumps({"learn": True}), encoding="utf-8")
        for idx in ("frames.idx", "audio.idx"):
            (d / idx).write_text("", encoding="utf-8")
        return d

    closed = no_game("a_game_closed", trial=False)
    walked = no_game("b_no_picture_but_walked", trial=False)  # a capture that failed while the player played
    _add_events(walked, [KeyEvent(ts_ns=i, vk=0x57, down=True) for i in range(dg.MIN_PLAY_KEY_EVENTS)])
    trial = no_game("c_no_picture_but_a_trial")  # ... or the app saw a trial
    pruned = no_game("d_video_pruned", trial=False)  # its video is gone, its indexes say there was one
    (pruned / "frames.idx").write_text("0,0,0\n", encoding="utf-8")
    foreign = no_game("e_no_indexes", trial=False)  # not written by the learn recorder: nothing is concluded
    (foreign / "frames.idx").unlink()
    for d in (closed, walked, trial, pruned, foreign):
        report = dg.digest_session(d, store, learners)
        assert report.ok and report.skipped == {"trial_timeline": "media already pruned"}

    assert [s.session for s in dg.empty_sessions(store, learners, root)] == ["a_game_closed"]
    assert [s.session for s in dg.discard_empty_sessions(store, learners, root)] == ["a_game_closed"]
    assert not closed.exists() and all(d.exists() for d in (walked, trial, pruned, foreign))
    assert store.ledger()["sessions"]["a_game_closed"]["discarded"] == "nothing was played"
    assert dg.discard_empty_sessions(store, learners, root) == []


def test_a_session_in_which_nothing_was_played_is_removed_once_it_was_looked_at(tmp_path):
    """The game sat in a menu while learn mode was on: nothing to learn, so not a byte is kept. Every
    doubt keeps the session - a trial the detectors missed is the recording a developer needs."""
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    learners = [TimelineStub(), SessionsLearner()]
    played = make_session(root, "a_played")
    menu = make_session(root, "b_menu", trial=False)
    undigested = make_session(root, "c_menu_not_digested", trial=False)
    kept = make_session(root, "d_menu_keep", trial=False)
    (kept / dg.KEEP_MARKER).write_text("", encoding="utf-8")
    walked = make_session(root, "e_menu_but_walked", trial=False)
    _add_events(walked, [KeyEvent(ts_ns=i, vk=0x57, down=True) for i in range(dg.MIN_PLAY_KEY_EVENTS)])
    marked = make_session(root, "f_menu_but_marked", trial=False)
    _add_events(marked, [UserMark(ts_ns=5, kind="generator")])
    labelled = make_session(root, "g_menu_but_labelled", trial=False)
    write_manual_labels(store, "g_menu_but_labelled", [{"kind": "trial", "start_ns": 0, "end_ns": 1}], owner="review")
    recording = make_session(root, "h_menu_being_recorded", trial=False)
    typed = make_session(root, "i_menu_typed_a_little", trial=False)
    _add_events(typed, [KeyEvent(ts_ns=i, vk=0x57, down=True) for i in range(20)])
    on_purpose = make_session(root, "j_record_only", media=False, trial=False)  # --record: no learn flag
    with_learn = make_session(root, "k_record_with_learn_on", trial=False)  # --record while learn mode was on
    (with_learn / "meta.json").write_text(json.dumps({"learn": True, "explicit_record": True}), encoding="utf-8")
    for d in (played, menu, kept, walked, marked, labelled, recording, typed, on_purpose, with_learn):
        assert dg.digest_session(d, store, learners).ok

    found = dg.empty_sessions(store, learners, root, protect=("h_menu_being_recorded",))
    assert [s.session for s in found] == ["b_menu", "i_menu_typed_a_little"]
    assert all(s.bytes > 0 for s in found) and menu.exists()  # looking deletes nothing

    gone = dg.discard_empty_sessions(store, learners, root, protect=("h_menu_being_recorded",))
    assert [s.session for s in gone] == ["b_menu", "i_menu_typed_a_little"]
    assert not menu.exists() and not typed.exists()
    for d in (played, undigested, kept, walked, marked, labelled, recording, on_purpose, with_learn):
        assert (d / "events.jsonl").exists(), d.name
    entry = store.ledger()["sessions"]["b_menu"]
    assert entry["media"] is False and entry["discarded"] == "nothing was played"
    assert store.evidence_doc("sessions", "b_menu") is not None  # the knowledge base still knows it happened
    assert dg.discard_empty_sessions(store, learners, root, protect=("h_menu_being_recorded",)) == []
    assert [d.name for d in dg.pending_sessions(store, learners, root)] == ["c_menu_not_digested"]


def test_a_kept_session_is_never_pruned(tmp_path):
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    a, b = make_session(root, "a"), make_session(root, "b")
    (a / dg.KEEP_MARKER).write_text("", encoding="utf-8")
    for d in (a, b):
        dg.digest_session(d, store, [ln])
    assert dg.prune_media(store, keep_gb=0.0, learners=[ln], root=root) == ["b"]
    assert list(a.glob("*.mp4")) and not list(b.glob("*.mp4"))


def test_an_older_build_never_re_extracts_what_a_newer_one_wrote(tmp_path):
    """Two builds sharing one knowledge folder (a dev checkout next to the installed app) must not
    overwrite each other's evidence for ever: only a HIGHER learner version re-extracts."""
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    ln.version = 2
    a = make_session(tmp_path / "rec", "a")
    dg.digest_session(a, store, [ln])
    old = CountingLearner()  # version 1: the older build
    assert not dg.needs_digest(a, store, [old])
    dg.digest_session(a, store, [old])
    assert old.extract_calls == 0 and store.evidence_doc("bright", "a")["version"] == 2
    newer = CountingLearner()
    newer.version = 3
    assert dg.needs_digest(a, store, [newer])


def test_the_digest_worker_tidies_after_a_digest_and_once_at_start(tmp_path):
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    learners = [TimelineStub(), SessionsLearner()]
    left_over = make_session(root, "a_menu_from_an_earlier_run", trial=False)
    dg.digest_session(left_over, store, learners)
    svc = LearnService(EventBus(synchronous=True), ManualClock(), store=store, learners=learners, root=root)
    assert svc.step() is False and not left_over.exists()  # nothing pending: the one look at start
    fresh = make_session(root, "b_menu", trial=False)
    trial = make_session(root, "c_trial")
    svc.active_session = "c_trial"
    assert svc.step() is True and not fresh.exists()  # digested, found empty, removed
    svc.active_session = None
    assert svc.step() is True and (trial / "events.jsonl").exists() and list(trial.glob("*.mp4"))
    assert svc.view().media_gb >= 0.0


def test_kept_sessions_do_not_count_against_the_budget(tmp_path):
    """A session the player keeps must not push the others out: without this, kept media above twice the
    budget would have dropped every other session's media - learned from or not."""
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    ln = CountingLearner()
    a, b, c = (make_session(root, n) for n in "abc")
    (a / dg.KEEP_MARKER).write_text("", encoding="utf-8")
    for d in (a, b, c):
        dg.digest_session(d, store, [ln])
    one = dg.media_bytes(root) / 3
    assert dg.prune_media(store, keep_gb=one * 2.2 / 1e9, learners=[ln], root=root) == []  # b + c fit
    assert dg.prune_media(store, keep_gb=one * 1.2 / 1e9, learners=[ln], root=root) == ["b"]  # only the oldest goes
    assert list(a.glob("*.mp4")) and list(c.glob("*.mp4"))


@pytest.mark.windows_only
def test_a_session_that_is_still_being_written_is_left_alone(tmp_path):
    """Whoever records it - this app before it has named its active session, another instance, a tool:
    a session whose event file is still open for writing is not digested, pruned or tidied. A digest of
    a half-written session would mark it as learned for good."""
    root = tmp_path / "rec"
    store = KnowledgeStore(tmp_path / "know")
    learners = [TimelineStub(), SessionsLearner()]
    live = make_session(root, "a_live", trial=False)
    done = make_session(root, "b_done", trial=False)
    writer = (live / "events.jsonl").open("a", encoding="utf-8")  # the recorder holds it like this
    try:
        assert dg.being_written(live) and not dg.being_written(done)
        assert [d.name for d in dg.pending_sessions(store, learners, root)] == ["b_done"]
        dg.digest_session(live, store, learners)  # as if an earlier build had digested it too early
        dg.digest_session(done, store, learners)
        assert [s.session for s in dg.empty_sessions(store, learners, root)] == ["b_done"]
        assert dg.prune_media(store, keep_gb=0.0, learners=learners, root=root) == ["b_done"]
        assert list(live.glob("*.mp4"))
        with (live / "events.jsonl").open(encoding="utf-8") as reader:  # reading it is never in the way
            assert reader.readline()
            assert dg.being_written(live)
    finally:
        writer.close()
    assert not dg.being_written(live)
    assert [s.session for s in dg.discard_empty_sessions(store, learners, root)] == ["a_live", "b_done"]
