"""A session's events once its video is gone: compressed, read back the same by every reader, never lost or doubled
when the compression is ended at any line (recording/events_file.py, digest.compress_pruned_events)."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

from deadbymapper.core.events import (
    KeyEvent,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    Tick,
    UserMark,
    to_record,
)
from deadbymapper.learning import digest as dg
from deadbymapper.learning.service import LearnService
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.recording import events_file as ev
from deadbymapper.recording.replayer import read_events

S = 1_000_000_000


class Killed(BaseException):
    """The process ends here: nothing after this line runs (no ``except OSError`` catches it)."""


def write_events(d: Path, *, torn: bool = False, n_ticks: int = 400) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    events = [
        MatchStateChanged(ts_ns=0, state=MatchState.MENU),
        MapIdentified(ts_ns=S // 2, map_id="test_realm.test_arena", confidence=1.0, source=MapSource.MANUAL),
        MatchStateChanged(ts_ns=S // 2, state=MatchState.IN_MATCH),
        *(Tick(ts_ns=S // 2 + i * 16_666_667, hz=60.0) for i in range(n_ticks)),
        KeyEvent(ts_ns=2 * S, vk=0x57, down=True),
        UserMark(ts_ns=3 * S, kind="generator"),
        PlayerStatusObserved(ts_ns=8 * S, status=PlayerStatus.ESCAPED),
        MatchStateChanged(ts_ns=9 * S, state=MatchState.POST_MATCH),
    ]
    # as the recorder writes it on Windows: text mode, "\r\n" line ends (the content must come back byte for byte)
    with (d / ev.PLAIN).open("w", encoding="utf-8", newline="\r\n") as f:
        for e in events:
            f.write(json.dumps(to_record(e), separators=(",", ":")) + "\n")
        if torn:
            f.write('{"type":"Tick","ts_')  # a session ended by a crash
    (d / "meta.json").write_text(json.dumps({"learn": True}), encoding="utf-8")
    return d


def readings(d: Path) -> tuple[list, list[bytes], list[str], int]:
    """What every kind of reader gets: replayed events, raw lines, text lines, SessionData's events."""
    replayed = [to_record(e) for e in read_events(d, skip_types=())] if not (d / "torn").exists() else []
    with ev.open_events(d, "b") as f:
        raw = list(f)
    with ev.open_events(d, errors="replace") as f:
        text = list(f)
    return replayed, raw, text, len(SessionData(d).events)


# --------------------------------------------------------------------------- the file itself
def test_compressed_events_read_back_the_same_for_every_reader(tmp_path):
    d = write_events(tmp_path / "s")
    before = readings(d)
    plain_bytes = (d / ev.PLAIN).read_bytes()
    res = ev.compress_events(d)
    assert res.done and res.lines == plain_bytes.count(b"\n") and res.after < res.before
    assert not (d / ev.PLAIN).exists() and (d / ev.COMPRESSED).exists() and not (d / ev.TEMP).exists()
    assert ev.is_compressed(d) and ev.has_events(d) and ev.events_file(d) == d / ev.COMPRESSED
    assert readings(d) == before
    assert gzip.decompress((d / ev.COMPRESSED).read_bytes()) == plain_bytes  # byte for byte, "\r\n" included
    assert ev.compress_events(d).done  # again: nothing to do, still done


def test_a_torn_last_line_survives_compression(tmp_path):
    d = write_events(tmp_path / "s", torn=True)
    plain_bytes = (d / ev.PLAIN).read_bytes()
    n = len(SessionData(d).events)
    res = ev.compress_events(d)
    assert res.done and res.lines == plain_bytes.count(b"\n") + 1
    assert gzip.decompress((d / ev.COMPRESSED).read_bytes()) == plain_bytes
    assert len(SessionData(d).events) == n  # the torn line is dropped exactly as before


def test_the_same_events_always_give_the_same_bytes(tmp_path):
    a, b = write_events(tmp_path / "a"), write_events(tmp_path / "b")
    ev.compress_events(a)
    ev.compress_events(b)
    assert (a / ev.COMPRESSED).read_bytes() == (b / ev.COMPRESSED).read_bytes()


def test_a_copy_that_does_not_read_back_the_same_is_dropped_and_the_plain_file_stays(tmp_path, monkeypatch):
    d = write_events(tmp_path / "s")
    real = ev.digest_of
    monkeypatch.setattr(ev, "digest_of", lambda p: ev.Digest("bad", 0, 0) if p.name == ev.TEMP else real(p))
    res = ev.compress_events(d)
    assert not res.done and res.why == "mismatch"
    assert (d / ev.PLAIN).exists() and not (d / ev.COMPRESSED).exists() and not (d / ev.TEMP).exists()


@pytest.mark.parametrize("step", ["read", "written", "verified", "in place", "done"])
def test_ended_at_any_step_nothing_is_lost_or_doubled_and_the_next_pass_finishes(tmp_path, step):
    d = write_events(tmp_path / "s")
    before = readings(d)
    plain_bytes = (d / ev.PLAIN).read_bytes()

    def end(name: str) -> None:
        if name == step:
            raise Killed

    with pytest.raises(Killed):
        ev.compress_events(d, _step=end)
    assert readings(d) == before  # whatever is on disk now, every reader gets the same events, once
    assert ev.compress_events(d).done  # the next pass recognises the leftover and finishes
    assert sorted(p.name for p in d.iterdir()) == ["events.jsonl.gz", "meta.json"]
    assert gzip.decompress((d / ev.COMPRESSED).read_bytes()) == plain_bytes
    assert readings(d) == before


def test_a_half_written_temporary_file_is_removed(tmp_path):
    d = write_events(tmp_path / "s")
    full = gzip.compress((d / ev.PLAIN).read_bytes())
    (d / ev.TEMP).write_bytes(full[: len(full) // 2])  # the process ended inside the write
    before = readings(d)
    assert readings(d) == before and ev.events_file(d) == d / ev.PLAIN
    assert ev.tidy(d) == "" and not (d / ev.TEMP).exists() and (d / ev.PLAIN).exists()


def test_both_files_that_differ_keep_the_plain_one(tmp_path):
    """Plain and compressed side by side but not the same (it cannot happen by our order of writes; a disk can):
    the plain one is what was recorded."""
    d = write_events(tmp_path / "s")
    (d / ev.COMPRESSED).write_bytes(gzip.compress(b'{"type":"Tick","ts_ns":1,"hz":60.0}\n'))
    before_plain = (d / ev.PLAIN).read_bytes()
    assert ev.tidy(d) == ""
    assert not (d / ev.COMPRESSED).exists() and (d / ev.PLAIN).read_bytes() == before_plain


@pytest.mark.windows_only
@pytest.mark.skipif(sys.platform != "win32", reason="Windows refuses to delete an open file")
def test_a_reader_holding_the_plain_file_keeps_it_until_the_next_pass(tmp_path):
    d = write_events(tmp_path / "s")
    before = readings(d)
    with (d / ev.PLAIN).open("rb") as held:  # the Routes page reading it this instant
        res = ev.compress_events(d)
        assert not res.done and res.why == "busy"
        assert held.read(10) == (d / ev.PLAIN).read_bytes()[:10]
        assert readings(d) == before and ev.events_file(d) == d / ev.PLAIN  # still read once, plain
    assert ev.compress_events(d).done and readings(d) == before


# --------------------------------------------------------------------------- which sessions, and the service
class EventsLearner:
    """Needs no media: reads the events only (works on a compressed session)."""

    name = "marks"
    title = "Marks"
    version = 1
    requires: tuple[str, ...] = ()
    needs_media = False

    def extract(self, session, ctx):
        return [{"marks": len(session.events_of(UserMark)), "events": len(session.events)}]

    def aggregate(self, evidence, ctx):
        return {"marks": sum(e["marks"] for e in evidence)}

    def evaluate(self, evidence, knowledge):
        return {}

    def describe(self, knowledge):
        return []

    def level(self, knowledge):
        return 0.0


class MediaLearner(EventsLearner):
    name = "pictures"
    needs_media = True


def _media(d: Path) -> None:
    (d / "frames_000.mp4").write_bytes(b"\0" * 1000)


def test_only_finished_sessions_are_compressed(tmp_path):
    root, store = tmp_path / "rec", KnowledgeStore(tmp_path / "know")
    learners = [EventsLearner(), MediaLearner()]
    names = ["a_pruned", "b_video", "c_kept", "d_record", "e_protect", "f_undigested", "g_notlearn"]
    for n in names:
        write_events(root / n)
    for n in ("b_video",):
        _media(root / n)
    (root / "c_kept" / dg.KEEP_MARKER).write_text("", encoding="utf-8")
    (root / "d_record" / "meta.json").write_text(json.dumps({"learn": True, "explicit_record": True}), "utf-8")
    (root / "g_notlearn" / "meta.json").write_text(json.dumps({}), "utf-8")
    for n in names:
        if n != "f_undigested":
            dg.digest_session(root / n, store, learners)
    done, more = dg.compress_pruned_events(store, learners, root, protect=("e_protect",))
    assert done == ["a_pruned"] and not more
    for n in names[1:]:
        assert (root / n / ev.PLAIN).exists() and not (root / n / ev.COMPRESSED).exists(), n
    # a compressed session is still a session: not pending, learned from again after a version bump (no media needed)
    a = root / "a_pruned"
    assert not dg.needs_digest(a, store, learners) and a not in dg.pending_sessions(store, learners, root)
    learners[0].version = 2
    assert a in dg.pending_sessions(store, learners, root)
    rep = dg.digest_session(a, store, learners)
    assert rep.extracted == {"marks": 1} and store.evidence_doc("marks", "a_pruned")["items"][0]["marks"] == 1


def test_the_time_budget_and_a_stop_leave_the_rest_for_the_next_pass(tmp_path):
    root, store, learners = tmp_path / "rec", KnowledgeStore(tmp_path / "know"), [EventsLearner()]
    for n in ("a", "b", "c"):
        dg.digest_session(write_events(root / n), store, learners)
    done, more = dg.compress_pruned_events(store, learners, root, should_stop=lambda: True)
    assert done == [] and more
    done, more = dg.compress_pruned_events(store, learners, root, budget_s=0.0)
    assert done == [] and more  # (the budget is looked at before each session)
    done, more = dg.compress_pruned_events(store, learners, root)
    assert done == ["a", "b", "c"] and not more


def test_a_session_being_written_is_never_compressed(tmp_path):
    root, store, learners = tmp_path / "rec", KnowledgeStore(tmp_path / "know"), [EventsLearner()]
    d = write_events(root / "live")
    dg.digest_session(d, store, learners)
    if sys.platform == "win32":
        with (d / ev.PLAIN).open("a", encoding="utf-8"):  # the recorder holds it like this
            assert dg.compress_pruned_events(store, learners, root)[0] == []
            assert (d / ev.PLAIN).exists() and not (d / ev.COMPRESSED).exists()
    assert dg.compress_pruned_events(store, learners, root)[0] == ["live"]


def test_extracted_data_counts_the_compressed_size(tmp_path):
    root, store, learners = tmp_path / "rec", KnowledgeStore(tmp_path / "know"), [EventsLearner()]
    d = write_events(root / "a", n_ticks=20_000)
    dg.digest_session(d, store, learners)
    before = dg.kept_bytes(store, root)
    res = ev.compress_events(d)
    assert res.done and res.after < res.before / 5
    assert dg.kept_bytes(store, root) == before - res.before + res.after


def test_empty_session_check_reads_compressed_events(tmp_path):
    """``_played`` scans the raw lines for key reports and marks: the same answer from a compressed file."""
    root, store = tmp_path / "rec", KnowledgeStore(tmp_path / "know")
    d = write_events(root / "s")
    for learner in ("trial_timeline", "sessions"):
        store.write_evidence(learner, "s", 1, [])
    assert dg._played(d, store) is True  # (a UserMark)
    ev.compress_events(d)
    assert dg._played(d, store) is True


def test_the_service_compresses_after_pruning_and_at_its_start(tmp_path):
    root, store, learners = tmp_path / "rec", KnowledgeStore(tmp_path / "know"), [EventsLearner(), MediaLearner()]
    old = write_events(root / "2026-01-01_000000")  # pruned long ago, before compression existed
    dg.digest_session(old, store, learners)
    new = write_events(root / "2026-01-02_000000")
    _media(new)
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock

    svc = LearnService(EventBus(synchronous=True), ManualClock(), store=store, learners=learners, root=root,
                       keep_media_gb=0.0)  # fmt: skip
    assert svc.step() is True  # digests the new one, prunes its video (budget 0), compresses both
    assert not list(new.glob("*.mp4"))
    assert ev.is_compressed(old) and ev.is_compressed(new)
    assert svc.view().extracted_gb >= 0.0
