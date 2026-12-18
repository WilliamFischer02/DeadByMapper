"""The digest never gets in the way of the game or of the app's own live pipeline.

Seen on 2026-11-10 in the installed app: the digest ran as a thread, an interrupted digest aggregated
anyway, and one 75-second aggregate took 40 minutes next to the live threads while the capture fell
from 30 to 3 frames a second - through three trials. Now: the app runs the digest in a worker PROCESS
(learning/worker.py) that pauses while a trial loads or runs; a digest that is stopped leaves what it
owes in the ledger instead of aggregating.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.learning import digest as dg
from deadbymapper.learning import worker as wk
from deadbymapper.learning.learner import DigestInterrupted, LearnerContext, breathe, pausing
from deadbymapper.learning.service import PAUSED, LearnService
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from test_learning_core import CountingLearner, make_session


def _wait_for(pred, timeout_s: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(0.05)
    return False


class Slow(CountingLearner):
    """Checkpoints on every frame, like a real video learner."""

    name = "slow"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        for _ts, _img in session.iter_frames():
            ctx.checkpoint()
        return [{"bright": 1}]


# --------------------------------------------------------------------------- a stopped digest owes
def test_a_stopped_digest_does_not_aggregate_and_the_next_one_pays_the_debt(tmp_path):
    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    learners = [CountingLearner(), Slow()]
    aggregated: list[str] = []
    for ln in learners:
        ln.aggregate = lambda ev, ctx, _ln=ln, _f=ln.aggregate: aggregated.append(_ln.name) or _f(ev, ctx)  # type: ignore[method-assign]
    calls = [0]

    def trial_starts_during_the_second_learner() -> bool:
        calls[0] += 1
        return calls[0] > 2  # asked before "bright", before "slow", then inside slow's frames

    report = dg.digest_session(a, store, learners, should_stop=trial_starts_during_the_second_learner)
    assert report.extracted == {"bright": 1} and report.skipped["slow"] == "interrupted"
    assert report.skipped["aggregate"] == "interrupted"
    assert aggregated == [] and store.section("bright") == {}  # nothing was rebuilt through the trial
    assert dg.aggregates_owed(store) == ["bright"]
    # what "bright" extracted is in the ledger already: it is not done again
    assert store.ledger()["sessions"]["a"]["learners"]["bright"] == {"version": 1, "items": 1}

    done = dg.digest_session(a, store, learners)
    assert done.ok and done.extracted == {"slow": 1}
    assert aggregated == ["bright", "slow"]
    assert store.section("bright")["bright"] == 9 and dg.aggregates_owed(store) == []
    assert "aggregate_pending" not in store.ledger()


def test_owed_sections_are_rebuilt_without_a_session_and_the_service_does_it_when_idle(tmp_path):
    store = KnowledgeStore(tmp_path / "know")
    root = tmp_path / "rec"
    a = make_session(root, "a")
    learners = [CountingLearner()]
    calls = [0]

    def stop_after_the_extract() -> bool:
        calls[0] += 1
        return calls[0] > 1

    report = dg.digest_session(a, store, learners, should_stop=stop_after_the_extract)
    assert report.extracted == {"bright": 1} and report.skipped == {"aggregate": "interrupted"}
    assert not dg.needs_digest(a, store, learners)  # the session itself is done ...
    assert dg.aggregates_owed(store) == ["bright"]  # ... its knowledge is not

    in_trial = [True]
    svc = LearnService(
        EventBus(synchronous=True), ManualClock(), store=store, learners=learners, root=root, busy=lambda: in_trial[0]
    )
    assert svc.step() is False and svc.view().state == "waiting"
    assert store.section("bright") == {}
    in_trial[0] = False
    assert svc.step() is True
    assert store.section("bright")["bright"] == 9 and dg.aggregates_owed(store) == []
    assert svc.view().last_gain == ("9 bright frames",)
    assert svc.step() is False and svc.view().state == "idle"


# --------------------------------------------------------------------------- a digest that is ended, not stopped
class Killed(BaseException):
    """The worker process is ended (the app closes, or is gone): nothing after this line runs."""


class Upstream(CountingLearner):
    name = "up"


class Downstream(CountingLearner):
    name = "down"
    needs_media = False
    uses = ("up",)
    die = False

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if self.die:
            raise Killed
        return [{"bright": len(ctx.evidence_of("up"))}]


def _evidence_is_whole(store: KnowledgeStore, session: Path, learners: list[Any]) -> None:
    """After a clean digest: every learner's evidence is there and the session is done."""
    for ln in learners:
        assert store.evidence_doc(ln.name, session.name) is not None, ln.name
    assert not dg.needs_digest(session, store, learners)


def test_a_learner_being_redone_is_not_on_record_as_done(tmp_path):
    """Review 6, F1: the upstream learner got better and was re-extracted, the one built on it had its
    evidence cleared to be redone - and the worker was ended there. The ledger said "current": the
    session was never pending again, the evidence was gone and the media would have been pruned."""
    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    up, down = Upstream(), Downstream()
    learners = [up, down]
    assert dg.digest_session(a, store, learners).ok
    _evidence_is_whole(store, a, learners)

    up.version = 2
    down.die = True
    with pytest.raises(Killed):
        dg.digest_session(a, store, learners)
    assert store.evidence_doc("down", "a") is None  # cleared to be redone ...
    assert dg.needs_digest(a, store, learners)  # ... and therefore still to do
    assert dg.prune_media(store, 0.0, learners, tmp_path / "rec") == []  # its media is not thrown away

    down.die = False
    assert dg.digest_session(a, store, learners).ok
    _evidence_is_whole(store, a, learners)
    assert store.section("down")["bright"] == 1


def test_a_digest_ended_at_any_learner_is_finished_by_the_next_one(tmp_path):
    """Ended inside each learner in turn, on a fresh session: a clean digest afterwards always leaves
    every learner's evidence and a session that is done."""

    class Snippets(CountingLearner):
        name = "snips"
        game_audio_only = True  # make_session's sound is not vouched for: the "not ours" branch

    class Dying(CountingLearner):
        die = False

        def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
            if self.die:
                raise Killed
            return super().extract(session, ctx)

    for victim in range(3):
        store = KnowledgeStore(tmp_path / f"know{victim}")
        a = make_session(tmp_path / f"rec{victim}", "a")
        first, second, third = Dying(), Dying(), Dying()
        first.name, second.name, third.name = "one", "two", "three"
        learners = [Snippets(), first, second, third]
        dying = (first, second, third)[victim]
        dying.die = True
        with pytest.raises(Killed):
            dg.digest_session(a, store, learners)
        dying.die = False
        for _ in range(2):  # the second run must find nothing left to do
            assert dg.digest_session(a, store, learners).ok
            _evidence_is_whole(store, a, learners)
        assert dg.aggregates_owed(store) == []
        assert store.section("one")["bright"] == 9


def test_the_sound_is_not_ours_branch_is_on_record_even_when_its_evidence_was_already_there(tmp_path):
    """Review 6, F2: evidence written, worker ended before the ledger: every later digest skipped the
    learner without recording it and the session stayed pending for ever."""

    class Snippets(CountingLearner):
        name = "snips"
        game_audio_only = True

    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    ln = Snippets()
    store.write_evidence("snips", "a", ln.version, [])  # as the ended worker left it: no ledger entry
    assert dg.needs_digest(a, store, [ln])
    assert dg.digest_session(a, store, [ln]).ok
    assert not dg.needs_digest(a, store, [ln])
    assert store.ledger()["sessions"]["a"]["learners"]["snips"] == {"version": ln.version, "items": 0}


def test_a_digest_stopped_after_the_upstream_learner_still_redoes_what_was_built_on_it(tmp_path):
    """Review 6b, F-A: the upstream learner got better and was re-extracted, then the digest was STOPPED
    (the app closed) before the learners built on it had their turn. They stayed "current" on the old
    upstream: the session was no longer pending and its media was pruned."""

    class Second(CountingLearner):  # built on "down", which is built on "up": the chain counts
        name = "second"
        needs_media = False
        requires = ("down",)

        def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
            return [{"bright": ctx.evidence_of("down")[0]["bright"] + 100}]

    store = KnowledgeStore(tmp_path / "know")
    root = tmp_path / "rec"
    a = make_session(root, "a")
    up, down, second = Upstream(), Downstream(), Second()
    learners = [up, down, second]
    assert dg.digest_session(a, store, learners).ok
    _evidence_is_whole(store, a, learners)

    up.version = 2
    asked = [0]

    def the_app_closes_after_the_first_learner() -> bool:
        asked[0] += 1
        return asked[0] > 1

    report = dg.digest_session(a, store, learners, should_stop=the_app_closes_after_the_first_learner)
    assert report.extracted == {"up": 1} and report.skipped["down"] == "interrupted"
    on_record = store.ledger()["sessions"]["a"]["learners"]
    assert "down" not in on_record and "second" not in on_record  # built on what was replaced: not done
    assert dg.needs_digest(a, store, learners)
    assert dg.prune_media(store, 0.0, learners, root) == []
    done = dg.digest_session(a, store, learners)
    assert done.ok and done.extracted == {"down": 1, "second": 1}
    _evidence_is_whole(store, a, learners)


class NotOurs(CountingLearner):
    name = "snips"
    game_audio_only = True  # make_session's sound is not vouched for


def test_sound_that_is_not_the_games_never_stays_in_a_section_when_a_digest_is_ended(tmp_path, monkeypatch):
    """Review 6b, F-B (docs/FAIR_PLAY.md: sound is learned only from process loopback). A session from
    before sound was vetted: evidence with items, a section built from them. The purge is ended at its
    worst moment - whichever that is, the next digest leaves a section WITHOUT this session."""
    ln = NotOurs()

    def before_vetting(name: str) -> tuple[KnowledgeStore, Path]:
        store = KnowledgeStore(tmp_path / name / "know")
        a = make_session(tmp_path / name / "rec", "a")
        store.write_evidence("snips", "a", ln.version, [{"bright": 3}])
        ledger = store.ledger()
        ledger["sessions"]["a"] = {"learners": {"snips": {"version": ln.version, "items": 1}}, "audio_game_only": False}
        store.write_ledger(ledger)
        dg.rebuild(store, [ln])
        assert store.section("snips")["bright"] == 3
        return store, a

    # 1) ended between the ledger and the purge (the order now): pending, owed, healed
    store, a = before_vetting("one")
    real_clear = KnowledgeStore.clear_evidence

    def ended(self: KnowledgeStore, learner: str, session_id: str) -> None:
        raise Killed

    monkeypatch.setattr(KnowledgeStore, "clear_evidence", ended)
    with pytest.raises(Killed):
        dg.digest_session(a, store, [ln])
    monkeypatch.setattr(KnowledgeStore, "clear_evidence", real_clear)
    assert dg.needs_digest(a, store, [ln]) and dg.aggregates_owed(store) == ["snips"]
    assert dg.digest_session(a, store, [ln]).ok
    assert store.evidence_doc("snips", "a")["items"] == [] and store.section("snips")["bright"] == 0
    assert not dg.needs_digest(a, store, [ln]) and dg.aggregates_owed(store) == []

    # 2) as a build before this fix left it: evidence already emptied, ledger and section untouched
    store, a = before_vetting("two")
    store.write_evidence("snips", "a", ln.version, [])
    assert dg.digest_session(a, store, [ln]).ok
    assert store.section("snips")["bright"] == 0  # rebuilt without the session
    assert store.ledger()["sessions"]["a"]["learners"]["snips"] == {"version": ln.version, "items": 0}

    # 3) vetted once: nothing is written again on every later look
    writes: list[str] = []
    monkeypatch.setattr(KnowledgeStore, "write_evidence", lambda self, *a, **k: writes.append("evidence"))
    assert dg.digest_session(a, store, [ln]).ok and writes == []


def test_done_on_record_without_evidence_on_disk_is_redone(tmp_path):
    """What the build of 2026-11-11 00:28 could leave behind (review 6, F1) heals by itself."""
    store = KnowledgeStore(tmp_path / "know")
    root = tmp_path / "rec"
    a = make_session(root, "a")
    up, down = Upstream(), Downstream()
    learners = [up, down]
    assert dg.digest_session(a, store, learners).ok
    store.clear_evidence("down", "a")  # ... but the ledger still says version 1, 1 item
    assert store.ledger()["sessions"]["a"]["learners"]["down"] == {"version": 1, "items": 1}
    assert dg.needs_digest(a, store, learners)
    assert [p.name for p in dg.pending_sessions(store, learners, root)] == ["a"]
    assert dg.prune_media(store, 0.0, learners, root) == []  # not thrown away while something is owed
    report = dg.digest_session(a, store, learners)
    assert report.ok and report.extracted == {"down": 1}
    _evidence_is_whole(store, a, learners)
    # a learner that needs the picture cannot be redone once the media is gone: not pending for ever
    for p in a.glob("*"):
        if p.suffix in dg.MEDIA_SUFFIXES:
            p.unlink()
    store.clear_evidence("up", "a")
    assert not dg.needs_digest(a, store, learners)


def test_a_ledger_that_cannot_be_read_is_not_an_empty_ledger(tmp_path, monkeypatch):
    """Two processes share the folder: a ledger that stays locked must raise, not read as "nothing"
    (which would be written back and wipe the record of every digested session)."""
    store = KnowledgeStore(tmp_path / "know")
    store.write_ledger({"schema": 1, "sessions": {"a": {"learners": {}}}})
    real = Path.read_text

    def locked(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "ledger.json":
            raise PermissionError("in use")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(PermissionError):
        store.ledger()
    assert store.section("anything") == {}  # a section may read as empty: nothing is written back from it


def test_a_busy_knowledge_folder_neither_kills_nor_degrades_the_service(tmp_path, monkeypatch):
    """The ledger raises when it stays locked (never "empty"). The service thread must live through
    that - also inside its own error handling - and look again at the next poll."""
    store = KnowledgeStore(tmp_path / "know")
    root = tmp_path / "rec"
    make_session(root, "a", media=False)
    svc = LearnService(
        EventBus(synchronous=True), ManualClock(), store=store, learners=[CountingLearner()], root=root, poll_s=0.05
    )
    svc._refresh("idle", "")
    assert svc.view().sessions_pending == 1
    locked = [True]
    real = KnowledgeStore.ledger

    def ledger(self: KnowledgeStore) -> dict[str, Any]:
        if locked[0]:
            raise PermissionError("in use")
        return real(self)

    monkeypatch.setattr(KnowledgeStore, "ledger", ledger)
    svc._refresh("idle", "")  # keeps the last numbers instead of raising
    assert svc.view().sessions_pending == 1 and svc.view().sessions_digested == 0
    svc.start()
    try:
        time.sleep(0.4)  # several polls against a locked ledger
        assert svc._thread is not None and svc._thread.is_alive()
        assert svc.health == "ok"
        locked[0] = False
        assert _wait_for(lambda: svc.view().sessions_pending == 0 and svc.view().sessions_digested == 1, 10.0)
    finally:
        svc.stop()


# --------------------------------------------------------------------------- pausing
def test_a_checkpoint_waits_first_and_only_then_asks_whether_to_stop():
    order: list[str] = []
    ctx = LearnerContext(
        KnowledgeStore.__new__(KnowledgeStore),
        wait=lambda: order.append("wait"),
        should_stop=lambda: bool(order.append("stop")) or len(order) > 2,
    )
    ctx.checkpoint()
    assert order == ["wait", "stop"]
    with pytest.raises(DigestInterrupted):
        ctx.checkpoint()


def test_aggregation_pauses_between_learners_and_wherever_a_learner_breathes(tmp_path):
    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    waits: list[str] = []
    where = ["extract"]

    class Breathing(CountingLearner):
        def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
            where[0] = "aggregate"
            breathe()
            return super().aggregate(evidence, ctx)

        def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
            where[0] = "evaluate"
            breathe()
            return super().evaluate(evidence, knowledge)

    report = dg.digest_session(a, store, [Breathing()], wait=lambda: waits.append(where[0]))
    assert report.ok
    # before the learner's extract, before its aggregate, inside aggregate, inside evaluate
    assert waits == ["extract", "extract", "aggregate", "evaluate"]
    breathe()  # outside a digest: nothing to wait for
    with pausing(lambda: waits.append("nested")):
        breathe()
    breathe()
    assert waits[-1] == "nested" and len(waits) == 5


# --------------------------------------------------------------------------- the worker's gate
def test_the_gate_pauses_on_the_flag_and_stops_on_the_stop_flag(tmp_path):
    gate = wk.Gate(tmp_path, poll_s=0.01)
    assert gate.stop() is False
    gate.wait()  # nothing held up: returns at once
    wk.set_flag(tmp_path, wk.PAUSE_FLAG, True)
    time.sleep(0.02)
    released = threading.Event()
    t = threading.Thread(target=lambda: (gate.wait(), released.set()), daemon=True)
    t.start()
    assert not released.wait(0.3)  # paused while the flag is up
    wk.set_flag(tmp_path, wk.PAUSE_FLAG, False)
    assert released.wait(2.0)

    wk.set_flag(tmp_path, wk.PAUSE_FLAG, True)
    time.sleep(0.02)
    released.clear()
    t = threading.Thread(target=lambda: (gate.wait(), released.set()), daemon=True)
    t.start()
    assert not released.wait(0.2)
    wk.set_flag(tmp_path, wk.STOP_FLAG, True)  # the app closes while the worker is paused
    assert released.wait(2.0) and gate.stop() is True


def test_the_gate_stops_when_the_app_that_started_the_worker_is_gone(tmp_path):
    orphaned = threading.Event()
    gate = wk.Gate(tmp_path, orphaned, poll_s=0.0)
    assert gate.stop() is False
    orphaned.set()
    assert gate.stop() is True


def test_a_held_worker_leaves_by_itself_when_the_apps_end_of_the_pipe_closes(tmp_path):
    """The app crashed: nobody raises the stop flag. The worker notices that the app's end of its
    standard-input pipe is closed - no process is opened or queried for this (fair play)."""
    know, control = tmp_path / "know", tmp_path / "run"
    control.mkdir()
    a = make_session(tmp_path / "rec", "a", media=False)
    wk.set_flag(control, wk.PAUSE_FLAG, True)  # a trial is running: the worker is held
    proc = wk.spawn(["--session", str(a), "--knowledge", str(know), "--control", str(control)])
    try:
        time.sleep(4.0)
        assert proc.poll() is None and wk.read_result(control) is None  # held
        assert proc.stdin is not None
        proc.stdin.close()  # what the operating system does with our end when we die
        assert proc.wait(timeout=20) in (0, 3)
    finally:
        if proc.poll() is None:
            proc.kill()
    result = wk.read_result(control)
    if result is not None:  # it reached a checkpoint in time and left tidily
        assert "interrupted" in result["skipped"].values()
    assert dg.needs_digest(a, KnowledgeStore(know), dg.default_learners())  # still to be learned from


def test_no_shipped_code_opens_a_process():
    """The worker watches a pipe, not its parent process (tests/test_input_privacy.py pins the rule)."""
    text = Path(wk.__file__).read_text(encoding="utf-8")
    assert "OpenProcess" not in text


def test_the_worker_command_is_this_program_again(monkeypatch):
    assert wk.worker_command(["--aggregates"])[1:] == ["-m", "deadbymapper", "--digest-worker", "--aggregates"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Programs\DeadByMapper\DeadByMapper.exe")
    assert wk.worker_command(["--aggregates"]) == [
        r"C:\Programs\DeadByMapper\DeadByMapper.exe",
        "--digest-worker",
        "--aggregates",
    ]


# --------------------------------------------------------------------------- a real worker process
def _run_worker(args: list[str], timeout_s: float = 120.0) -> int:
    proc = wk.spawn(args)
    try:
        return proc.wait(timeout=timeout_s)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_a_worker_process_digests_a_session_with_the_built_in_learners(tmp_path):
    know, control = tmp_path / "know", tmp_path / "run"
    control.mkdir()
    a = make_session(tmp_path / "rec", "a", media=False)
    code = _run_worker(["--session", str(a), "--knowledge", str(know), "--control", str(control)])
    assert code == 0
    result = wk.read_result(control)
    assert result is not None and result["session"] == "a" and result["errors"] == {}
    assert result["extracted"].get("sessions", 0) >= 1
    store = KnowledgeStore(know)
    assert "a" in store.ledger()["sessions"] and dg.aggregates_owed(store) == []
    assert store.section("sessions")  # aggregated by the worker, read here by another process
    log = Path(tmp_path / "user" / "logs" / "digest.log")
    assert log.exists() and "digest worker" in log.read_text(encoding="utf-8")


def test_a_worker_that_fails_says_so_in_its_result_and_never_raises_a_dialog(tmp_path):
    control = tmp_path / "run"
    control.mkdir()
    code = _run_worker(
        [
            "--session",
            str(tmp_path / "no such session"),
            "--knowledge",
            str(tmp_path / "know"),
            "--control",
            str(control),
        ]
    )
    assert code == 1
    result = wk.read_result(control)
    assert result is not None and "crashed" in result


def _isolated_service(tmp_path, busy) -> tuple[LearnService, KnowledgeStore]:
    store = KnowledgeStore(tmp_path / "know")
    control = tmp_path / "run"
    control.mkdir(exist_ok=True)
    svc = LearnService(
        EventBus(synchronous=True),
        ManualClock(),
        store=store,
        root=tmp_path / "rec",
        keep_media_gb=10.0,
        busy=busy,
        isolate=True,
        control=control,
    )
    return svc, store


def test_the_service_runs_the_digest_in_a_worker_and_holds_it_while_a_trial_runs(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    in_trial = [False]
    svc, store = _isolated_service(tmp_path, lambda: in_trial[0])
    spawned: list[subprocess.Popen[bytes]] = []
    real_spawn = svc._spawn

    def spawn_and_the_trial_loads(args: list[str]) -> subprocess.Popen[bytes]:
        proc = real_spawn(args)
        spawned.append(proc)
        in_trial[0] = True  # the loading screen comes up right after the worker was started
        wk.set_flag(tmp_path / "run", wk.PAUSE_FLAG, True)  # (the service does this within its poll)
        return proc

    svc._spawn = spawn_and_the_trial_loads  # type: ignore[method-assign]
    out: list[bool] = []
    t = threading.Thread(target=lambda: out.append(svc.step()), daemon=True)
    t.start()
    assert _wait_for(lambda: svc.view().detail == PAUSED)
    time.sleep(4.0)  # far longer than the worker needs for this session
    assert t.is_alive() and spawned[0].poll() is None  # held, not finished and not abandoned
    assert "a" not in store.ledger()["sessions"]
    assert svc.view().state == "waiting"
    in_trial[0] = False  # the trial is over
    t.join(timeout=60)
    assert out == [True]
    assert "a" in store.ledger()["sessions"] and store.section("sessions")
    v = svc.view()
    assert (v.state, v.sessions_digested, v.sessions_pending) == ("idle", 1, 0)
    assert not (tmp_path / "run" / wk.PAUSE_FLAG).exists()


def test_closing_the_app_ends_a_held_worker_at_once(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)
    spawned: list[subprocess.Popen[bytes]] = []
    real_spawn = svc._spawn

    def spawn_held(args: list[str]) -> subprocess.Popen[bytes]:
        wk.set_flag(tmp_path / "run", wk.PAUSE_FLAG, True)
        spawned.append(real_spawn(args))
        return spawned[-1]

    svc._spawn = spawn_held  # type: ignore[method-assign]
    svc.busy = lambda: bool(spawned)  # a trial from the moment the worker runs
    out: list[bool] = []
    t = threading.Thread(target=lambda: out.append(svc.step()), daemon=True)
    t.start()
    assert _wait_for(lambda: bool(spawned))
    time.sleep(1.0)
    t0 = time.monotonic()
    svc._stop.set()
    t.join(timeout=15)
    assert out == [False] and time.monotonic() - t0 < 8.0
    assert spawned[0].poll() is not None  # no worker is left behind


def test_a_worker_that_cannot_be_started_is_an_error_not_a_crash(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)

    def no_spawn(args: list[str]) -> subprocess.Popen[bytes]:
        raise OSError("blocked")

    svc._spawn = no_spawn  # type: ignore[method-assign]
    assert svc.step() is True  # reported, and the session is not retried until the next start
    assert svc.view().sessions_pending == 0
    assert svc.step() is False


class _FakeWorker:
    """A worker that has already ended, leaving this result behind."""

    stdin = None
    returncode = 0

    def __init__(self, control: Path, result: dict[str, Any] | None, args: list[str] | None = None) -> None:
        if result is not None:
            token = args[args.index("--token") + 1] if args and "--token" in args else ""
            (control / wk.RESULT_FILE).write_text(json.dumps({"token": token, **result}), encoding="utf-8")

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


def test_a_worker_that_keeps_stopping_early_is_not_started_for_ever(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)
    starts = [0]

    def spawn(args: list[str]) -> Any:
        starts[0] += 1
        return _FakeWorker(tmp_path / "run", {"session": "a", "skipped": {"sessions": "interrupted"}}, args)

    svc._spawn = spawn  # type: ignore[method-assign,assignment]
    for _ in range(10):
        svc.step()
    assert starts[0] == 3  # three tries, then it waits for the next start of the app
    assert svc.view().sessions_pending == 0 and svc.view().state == "idle"


def test_a_session_that_stays_pending_after_a_clean_digest_is_not_digested_in_a_loop(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)
    starts = [0]

    def spawn(args: list[str]) -> Any:
        starts[0] += 1
        return _FakeWorker(tmp_path / "run", {"session": "a", "extracted": {}, "skipped": {}, "errors": {}}, args)

    svc._spawn = spawn  # type: ignore[method-assign,assignment]
    for _ in range(5):
        svc.step()
    assert starts[0] == 1


def test_a_worker_that_dies_without_a_result_is_reported_once(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)
    starts = [0]

    def spawn(args: list[str]) -> Any:
        starts[0] += 1
        return _FakeWorker(tmp_path / "run", None)

    svc._spawn = spawn  # type: ignore[method-assign,assignment]
    for _ in range(5):
        svc.step()
    assert starts[0] == 1 and svc.health == "degraded"


def test_a_result_left_by_another_worker_is_not_taken_for_this_ones(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)

    def spawn(args: list[str]) -> Any:
        return _FakeWorker(tmp_path / "run", {"token": "somebody else", "session": "zzz", "errors": {}})

    svc._spawn = spawn  # type: ignore[method-assign,assignment]
    assert svc.step() is True and svc.health == "degraded"  # no result of its own: reported, not believed


def test_result_file_round_trips_a_report(tmp_path):
    report = dg.DigestReport(session="a", extracted={"x": 1}, gains=["one"], metrics={"x": {"m": float("nan")}})
    from dataclasses import asdict

    (tmp_path / wk.RESULT_FILE).write_text(json.dumps(asdict(report)), encoding="utf-8")
    back = wk.read_result(tmp_path)
    assert back is not None and back["extracted"] == {"x": 1} and back["gains"] == ["one"]


# --------------------------------------------------------------------------- heavy sections wait for the end of a queue
class Cheap(CountingLearner):
    name = "cheap"


class Heavy(CountingLearner):
    """Its aggregate is measured as heavy (HEAVY_AGGREGATE_S is lowered in the tests)."""

    name = "heavy"
    die_in_aggregate = False

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        if self.die_in_aggregate:
            raise Killed
        time.sleep(0.12)
        return super().aggregate(evidence, ctx)


class OnHeavy(CountingLearner):
    """Built on the heavy one: rebuilt on an old section otherwise - it waits with it."""

    name = "on_heavy"
    needs_media = False
    requires = ("heavy",)

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        return [{"bright": len(ctx.evidence_of("heavy"))}]


def _counting(learners: list[Any]) -> list[str]:
    calls: list[str] = []
    for ln in learners:
        ln.aggregate = lambda ev, ctx, _ln=ln, _f=ln.aggregate: calls.append(_ln.name) or _f(ev, ctx)  # type: ignore[method-assign]
    return calls


def _all_rebuilt(store: KnowledgeStore, learners: list[Any], sessions: list[str]) -> None:
    """Nothing owed, and every section built from every session's evidence."""
    assert dg.aggregates_owed(store) == [] and "aggregate_pending" not in store.ledger()
    for ln in learners:
        assert store.section(ln.name)["sessions"] == sessions, ln.name


@pytest.fixture
def heavy_is_measured(monkeypatch):
    monkeypatch.setattr(dg, "HEAVY_AGGREGATE_S", 0.05)


def test_heavy_sections_are_rebuilt_once_when_the_queue_of_sessions_is_empty(tmp_path, heavy_is_measured):
    """m14 perf: with five matches waiting audio_cues' 374 s aggregate ran five times."""
    store = KnowledgeStore(tmp_path / "know")
    root = tmp_path / "rec"
    for name in ("a", "b", "c"):
        make_session(root, name)
    learners = [Cheap(), Heavy(), OnHeavy()]
    calls = _counting(learners)
    svc = LearnService(EventBus(synchronous=True), ManualClock(), store=store, learners=learners, root=root)
    assert svc.step() is True  # a: never measured = cheap, all rebuilt (and now measured)
    assert calls == ["cheap", "heavy", "on_heavy"] and store.section("heavy")["_meta"]["aggregate_s"] > 0.05
    assert store.section("cheap")["_meta"]["aggregate_s"] < 0.05
    calls.clear()
    assert svc.step() is True  # b: c is still queued - the heavy section (and what is built on it) waits
    assert calls == ["cheap"] and dg.aggregates_owed(store) == ["heavy", "on_heavy"]
    assert store.section("cheap")["sessions"] == ["a", "b"] and store.section("heavy")["sessions"] == ["a"]
    assert svc.step() is True  # c: the last one pays once
    assert calls == ["cheap", "cheap", "heavy", "on_heavy"]
    _all_rebuilt(store, learners, ["a", "b", "c"])


def test_a_lone_session_rebuilds_everything_at_once(tmp_path, heavy_is_measured):
    store = KnowledgeStore(tmp_path / "know")
    a, b = make_session(tmp_path / "rec", "a"), make_session(tmp_path / "rec", "b")
    learners = [Cheap(), Heavy()]
    assert dg.digest_session(a, store, learners).ok
    assert dg.digest_session(b, store, learners).ok  # defer_heavy not asked: nothing waits
    _all_rebuilt(store, learners, ["a", "b"])


def _deferred_debt(tmp_path, learners) -> tuple[KnowledgeStore, list[Path]]:
    """Session a measured (all rebuilt), b digested while more were queued: heavy owed."""
    store = KnowledgeStore(tmp_path / "know")
    a, b, c = (make_session(tmp_path / "rec", n) for n in ("a", "b", "c"))
    assert dg.digest_session(a, store, learners).ok
    report = dg.digest_session(b, store, learners, defer_heavy=True)
    assert (
        report.ok
        and report.skipped["aggregate"].startswith("deferred")
        and "interrupted" not in report.skipped.values()
    )
    assert dg.aggregates_owed(store) == ["heavy"]
    return store, [a, b, c]


def test_the_app_closing_between_sessions_keeps_the_deferred_debt(tmp_path, heavy_is_measured):
    learners = [Cheap(), Heavy()]
    store, (_a, b, c) = _deferred_debt(tmp_path, learners)
    # the app closes here (between b and c); a new start of the app digests c, the last one queued: it pays
    svc = LearnService(
        EventBus(synchronous=True), ManualClock(), store=KnowledgeStore(tmp_path / "know"), learners=learners,
        root=tmp_path / "rec",
    )  # fmt: skip
    assert svc.step() is True and svc.view().state == "idle"
    _all_rebuilt(store, learners, ["a", "b", "c"])
    _evidence_is_whole(store, b, learners)
    _evidence_is_whole(store, c, learners)


def test_a_stop_while_heavy_sections_wait_keeps_owing_both(tmp_path, heavy_is_measured):
    learners = [Cheap(), Heavy()]
    store, (_a, _b, c) = _deferred_debt(tmp_path, learners)
    asked = [0]

    def the_app_closes_before_the_aggregate() -> bool:
        asked[0] += 1
        return asked[0] > 2  # (before cheap, before heavy, then at the aggregate)

    report = dg.digest_session(c, store, learners, should_stop=the_app_closes_before_the_aggregate, defer_heavy=True)
    assert report.skipped["aggregate"] == "interrupted"
    assert dg.aggregates_owed(store) == ["cheap", "heavy"]  # the stop's own debt AND the deferred one
    assert dg.finish_aggregates(store, learners).ok
    _all_rebuilt(store, learners, ["a", "b", "c"])
    _evidence_is_whole(store, c, learners)


@pytest.mark.parametrize("where", ["cheap aggregate", "before the note", "heavy aggregate at the end"])
def test_a_digest_ended_in_the_deferral_branch_is_finished_by_the_next_one(
    tmp_path, heavy_is_measured, monkeypatch, where
):
    """The ledger never claims more than the disk holds: ended anywhere in the new branch, a clean digest
    afterwards leaves every section rebuilt from every session."""
    cheap, heavy = Cheap(), Heavy()
    learners = [cheap, heavy]
    store, (_a, _b, c) = _deferred_debt(tmp_path, learners)
    # (its own patches in a context: ``monkeypatch.undo()`` would also end the isolation from the player's real folder)
    with monkeypatch.context() as mp:
        if where == "cheap aggregate":
            mp.setattr(cheap, "aggregate", lambda ev, ctx: (_ for _ in ()).throw(Killed()))
            defer = True
        elif where == "before the note":
            mp.setattr(dg, "_note_aggregates", lambda store, names, **_kw: (_ for _ in ()).throw(Killed()))
            defer = True
        else:
            heavy.die_in_aggregate = True
            defer = False
        with pytest.raises(Killed):
            dg.digest_session(c, store, learners, defer_heavy=defer)
        assert "heavy" in dg.aggregates_owed(store)  # still owed: never on record as rebuilt
    heavy.die_in_aggregate = False
    cheap.aggregate = Cheap.aggregate.__get__(cheap)  # type: ignore[method-assign]
    assert dg.digest_session(c, store, learners).ok
    _all_rebuilt(store, learners, ["a", "b", "c"])
    _evidence_is_whole(store, c, learners)


def test_time_held_by_a_trial_does_not_make_a_section_heavy(tmp_path, heavy_is_measured):
    """mouse_yaw must not be deferred because a trial held its aggregate for ten minutes."""
    from deadbymapper.learning.learner import breathe as breathe_

    class Breathing(CountingLearner):
        name = "breathing"

        def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
            breathe_()
            return super().aggregate(evidence, ctx)

    store = KnowledgeStore(tmp_path / "know")
    a = make_session(tmp_path / "rec", "a")
    assert dg.digest_session(a, store, [Breathing()], wait=lambda: time.sleep(0.2)).ok
    assert store.section("breathing")["_meta"]["aggregate_s"] < 0.05


def test_the_service_asks_the_worker_to_defer_only_while_more_sessions_are_queued(tmp_path):
    make_session(tmp_path / "rec", "a", media=False)
    make_session(tmp_path / "rec", "b", media=False)
    svc, _store = _isolated_service(tmp_path, lambda: False)
    seen: list[list[str]] = []

    def spawn(args: list[str]) -> Any:
        seen.append(args)
        return _FakeWorker(tmp_path / "run", {"session": "x", "errors": {"x": "fake"}}, args)

    svc._spawn = spawn  # type: ignore[method-assign,assignment]
    svc.step()  # a, with b behind it
    svc.step()  # b, the last
    assert "--defer-heavy" in seen[0] and "--defer-heavy" not in seen[1]
    assert seen[0][seen[0].index("--session") + 1].endswith("a")


# --------------------------------------------------------------------------- review 18: what is never deferred
class HeavyNotOurs(Heavy):
    """Heavy AND a learner of game sound: make_session's sound is not vouched for, so its evidence is purged."""

    name = "heavy_snips"
    game_audio_only = True


def _built_from_sound_that_is_not_ours(tmp_path, name: str) -> tuple[KnowledgeStore, Path, HeavyNotOurs]:
    ln = HeavyNotOurs()
    store = KnowledgeStore(tmp_path / name / "know")
    a = make_session(tmp_path / name / "rec", "a")
    store.write_evidence(ln.name, "a", ln.version, [{"bright": 3}])
    ledger = store.ledger()
    ledger["sessions"]["a"] = {"learners": {ln.name: {"version": ln.version, "items": 1}}, "audio_game_only": False}
    store.write_ledger(ledger)
    dg.rebuild(store, [ln])
    sec = store.section(ln.name)
    assert sec["bright"] == 3 and sec["_meta"]["aggregate_s"] > dg.HEAVY_AGGREGATE_S  # heavy, and holds the sound
    return store, a, ln


def test_a_purge_of_sound_that_is_not_the_games_is_never_deferred(tmp_path, heavy_is_measured):
    """Review 18 (docs/FAIR_PLAY.md: sound is learned only from process loopback): a heavy section built with a
    session's sound that is not provably the game's was left live until the queue emptied. Rebuilt at once."""
    store, a, ln = _built_from_sound_that_is_not_ours(tmp_path, "x")
    report = dg.digest_session(a, store, [ln], defer_heavy=True)  # more sessions are queued
    assert report.ok and "aggregate" not in report.skipped
    assert store.section(ln.name)["bright"] == 0 and store.section(ln.name)["sessions"] == []
    assert dg.aggregates_owed(store) == []


@pytest.mark.parametrize("how", ["ended", "stopped"])
def test_a_purge_ended_or_stopped_in_its_rebuild_is_finished_by_the_next_digest(
    tmp_path, heavy_is_measured, monkeypatch, how
):
    store, a, ln = _built_from_sound_that_is_not_ours(tmp_path, how)
    if how == "ended":
        ln.die_in_aggregate = True
        with pytest.raises(Killed):
            dg.digest_session(a, store, [ln], defer_heavy=True)
        ln.die_in_aggregate = False
    else:
        asked = [0]

        def stop_at_the_aggregate() -> bool:
            asked[0] += 1
            return asked[0] > 1  # (before the learner: go on; at the aggregate: stop)

        report = dg.digest_session(a, store, [ln], should_stop=stop_at_the_aggregate, defer_heavy=True)
        assert report.skipped["aggregate"] == "interrupted"
    assert dg.aggregates_owed(store) == [ln.name]  # owed, never on record as rebuilt
    assert store.evidence_doc(ln.name, "a")["items"] == []  # (the evidence is gone already)
    assert dg.digest_session(a, store, [ln], defer_heavy=True).ok
    assert store.section(ln.name)["bright"] == 0 and dg.aggregates_owed(store) == []
    assert not dg.needs_digest(a, store, [ln])


def test_learners_whose_section_is_read_are_never_deferred(tmp_path, heavy_is_measured):
    """Review 18: trial_tracks, leg_review, leg_footage and map_layout read the mouse_yaw SECTION, and the live
    app the gate models: the evidence links behind the deferral do not see that."""
    import re

    by_name = {ln.name: ln for ln in dg.default_learners()}
    src = Path(dg.__file__).resolve().parent / "learners"
    read = set()
    for p in src.glob("*.py"):
        read |= set(re.findall(r"""(?:section|knowledge)\(\s*["']([a-z_]+)["']\s*\)""", p.read_text(encoding="utf-8")))
    must = (read & set(by_name)) | {"gate_appearance"}
    assert {"mouse_yaw", "gate_appearance"} <= must
    for name in must:
        assert getattr(by_name[name], "never_defer", False) is True, name

    class ReadBySection(Heavy):
        name = "read_by_section"
        never_defer = True

    store = KnowledgeStore(tmp_path / "know")
    learners = [Heavy(), ReadBySection()]
    dg.rebuild(store, learners)  # both measured heavy
    assert dg.deferred_sections(store, learners, learners) == {"heavy"}
