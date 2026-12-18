"""``digest.forget_session``: one session taken out completely, in an order that survives being ended at any line."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import rejected
from deadbymapper.learning.labels import write_manual_labels
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.learning.worker import digest_running, holding_running
from test_learning_core import CountingLearner, make_session

STEPS = ["note", "ledger", "evidence", "owed again", "rejections", "folder"]


class Killed(BaseException):
    """The process ends here (BaseException: nothing in the code under test may catch it)."""


OTHER = "2026-01-09_000000#0"  # a rejection of another session: it stays


def _two(tmp_path: Path, *, reject_a: bool = True) -> tuple[KnowledgeStore, Path, CountingLearner, Path, Path]:
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    a, b = make_session(root, "2026-01-01_000000"), make_session(root, "2026-01-02_000000")
    for d in (a, b):
        assert dg.digest_session(d, store, [ln]).ok
    write_manual_labels(store, a.name, [{"kind": "trial", "t0_s": 0, "t1_s": 1}])
    write_manual_labels(store, a.name, [{"kind": "note"}], owner="lead")
    write_manual_labels(store, b.name, [{"kind": "note"}])
    if reject_a:
        rejected.set_rejected(store, a.name, 0, True)
    rejected.set_rejected(store, OTHER.split("#", 1)[0], 0, True)
    return store, root, ln, a, b


def _is_gone(store: KnowledgeStore, root: Path, ln: CountingLearner, a: Path, b: Path) -> None:
    led = store.ledger()
    assert a.name not in led["sessions"] and b.name in led["sessions"]
    assert not store.has_evidence("bright", a.name) and not (store.root / "evidence" / "bright" / a.name).exists()
    assert store.has_evidence("bright", b.name)
    labels = sorted(p.name for p in (store.root / "labels").iterdir())
    assert labels == [f"{b.name}.json"]
    assert rejected.keys(store) == {OTHER}
    assert not a.exists() and b.exists()
    assert not dg.forgetting(store, a.name)
    assert "bright" in dg.aggregates_owed(store)
    dg.finish_aggregates(store, [ln])
    assert store.section("bright")["sessions"] == [b.name]  # rebuilt without it


def test_forget_takes_one_session_out_completely_and_owes_what_it_fed(tmp_path):
    store, root, ln, a, b = _two(tmp_path)
    dry = dg.forget_session(store, a.name, root, learners=[ln], apply=False)
    assert not dry.done and dry.why == "dry run" and dry.owed == ["bright"]
    assert any("ledger.json" in r for r in dry.removed) and str(a) in dry.removed
    assert a.exists() and store.has_evidence("bright", a.name) and not dg.forgetting(store, a.name)  # nothing changed
    res = dg.forget_session(store, a.name, root, learners=[ln])
    assert res.done and res.owed == ["bright"]
    _is_gone(store, root, ln, a, b)
    again = dg.forget_session(store, a.name, root, learners=[ln])  # idempotent: nothing left, nothing fails
    assert again.done and again.removed == [] and again.owed == []


@pytest.mark.parametrize("step", STEPS)
def test_forget_ended_at_any_step_is_finished_by_the_next_call_and_nothing_digests_it_meanwhile(tmp_path, step):
    store, root, ln, a, b = _two(tmp_path)

    def end(s: str) -> None:
        if s == step:
            raise Killed

    with pytest.raises(Killed):
        dg.forget_session(store, a.name, root, learners=[ln], _step=end)
    assert dg.forgetting(store, a.name)
    if a.exists():  # on its way out: not pending, and a digest asked for it by name adds nothing back
        assert a not in dg.pending_sessions(store, [ln], root)
        assert not dg.needs_digest(a, store, [ln])
        assert dg.digest_session(a, store, [ln]).skipped == {"*": "forgotten"}
    res = dg.forget_session(store, a.name, root, learners=[ln])
    assert res.done
    _is_gone(store, root, ln, a, b)


def test_an_aggregate_between_the_ledger_and_the_evidence_is_owed_again(tmp_path):
    """The worker rebuilt the section after the ledger step, while the evidence was still on disk: the section holds the
    forgotten session and says it is current. The later steps owe it again."""
    store, root, ln, a, b = _two(tmp_path, reject_a=False)

    def end(s: str) -> None:
        if s == "ledger":
            raise Killed

    with pytest.raises(Killed):
        dg.forget_session(store, a.name, root, learners=[ln], _step=end)
    dg.finish_aggregates(store, [ln])
    assert store.section("bright")["sessions"] == [a.name, b.name] and "bright" not in dg.aggregates_owed(store)
    assert dg.forget_session(store, a.name, root, learners=[ln]).done
    _is_gone(store, root, ln, a, b)


def test_forget_refuses_while_a_digest_runs_and_leaves_no_trace(tmp_path):
    store, root, ln, a, b = _two(tmp_path)
    control = tmp_path / "run"
    with holding_running(control):
        assert digest_running(control)
        res = dg.forget_session(store, a.name, root, learners=[ln], control=control)
        assert not res.done and res.why == "a digest runs"
    assert not dg.forgetting(store, a.name) and a.exists() and a.name in store.ledger()["sessions"]
    assert not digest_running(control)  # the lock went with the digest: a file left behind is no "running"
    assert (control / "digest.running").exists()
    assert dg.forget_session(store, a.name, root, learners=[ln], control=control).done
    _is_gone(store, root, ln, a, b)


@pytest.mark.skipif(sys.platform != "win32", reason="being_written is Windows only (the app is)")
def test_forget_refuses_a_session_being_written(tmp_path):
    store, root, ln, a, b = _two(tmp_path)
    with open(a / "events.jsonl", "a", encoding="utf-8"):  # the recorder holds it open while it writes
        res = dg.forget_session(store, a.name, root, learners=[ln])
    assert not res.done and res.why == "being written"
    assert not dg.forgetting(store, a.name) and a.name in store.ledger()["sessions"]


def test_forget_a_session_known_only_to_the_ledger_or_only_on_disk(tmp_path):
    store, root, ln, a, b = _two(tmp_path)
    for p in (store.root / "evidence" / "bright").glob(f"{a.name}*"):
        p.unlink() if p.is_file() else None
    res = dg.forget_session(store, a.name, root, learners=[ln])  # the ledger still names it: owed all the same
    assert res.done and res.owed == ["bright"]
    stray = make_session(root, "2026-01-03_000000")  # recorded, never digested
    res = dg.forget_session(store, stray.name, root, learners=[ln])
    assert res.done and res.owed == [] and not stray.exists()


def test_the_tool_lists_then_forgets(tmp_path, monkeypatch, capsys):
    import importlib.util

    from deadbymapper.config.paths import recordings_dir, user_dir

    store = KnowledgeStore(user_dir() / "knowledge")
    root = recordings_dir()
    ln = CountingLearner()
    a = make_session(root, "2026-01-01_000000")
    dg.digest_session(a, store, [ln])
    spec = importlib.util.spec_from_file_location("learn_tool", Path(__file__).parents[1] / "tools" / "learn.py")
    assert spec is not None and spec.loader is not None
    tool: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "all_learners", lambda: [ln])
    monkeypatch.setattr(sys, "argv", ["learn.py", "forget", a.name])
    assert tool.main() == 0
    out = capsys.readouterr().out
    assert "would go" in out and "--apply" in out and a.exists()
    monkeypatch.setattr(sys, "argv", ["learn.py", "forget", a.name, "--apply"])
    assert tool.main() == 0
    assert f"forgot {a.name}" in capsys.readouterr().out and not a.exists()
    assert a.name not in json.loads((store.root / "ledger.json").read_text(encoding="utf-8"))["sessions"]


def test_a_real_worker_holds_the_lock_while_it_digests_and_forget_waits_for_it(tmp_path):
    """Through the real worker process: held by a trial it still holds the lock; once it is gone, nothing does."""
    import time

    from deadbymapper.learning import worker as wk

    know, control, root = tmp_path / "know", tmp_path / "run", tmp_path / "rec"
    control.mkdir()
    a = make_session(root, "2026-01-01_000000", media=False)
    wk.set_flag(control, wk.PAUSE_FLAG, True)  # a trial is running: the worker is held at its first checkpoint
    proc = wk.spawn(["--session", str(a), "--knowledge", str(know), "--control", str(control)])
    try:
        deadline = time.monotonic() + 30.0
        while not digest_running(control) and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.2)
        assert digest_running(control)
        res = dg.forget_session(KnowledgeStore(know), a.name, root, learners=[], control=control)
        assert res.why == "a digest runs" and a.exists()
        wk.set_flag(control, wk.STOP_FLAG, True)
        assert proc.wait(timeout=30) in (0, 3)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    assert not digest_running(control)
    assert dg.forget_session(KnowledgeStore(know), a.name, root, control=control).done and not a.exists()
