"""``digest.forget_session``: one session taken out completely, in an order that survives being ended at any line."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import rejected
from deadbymapper.learning.labels import write_manual_labels
from deadbymapper.learning.lock import digest_running, knowledge_lock
from deadbymapper.learning.store import KnowledgeStore
from test_learning_core import CountingLearner, make_session

STEPS = ["note", "ledger", "removed", "evidence", "owed again", "rejections", "folder"]  # "removed": in step 2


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
    again = dg.forget_session(store, a.name, root, learners=[ln])  # nothing left: "unknown", nothing written
    assert not again.done and again.why == "unknown" and again.removed == [] and again.owed == []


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
    with knowledge_lock(control) as got:
        assert got and digest_running(control)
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


# --------------------------------------------------------------------------- review of m21: B1, S1, S2, N1-N3


def _tool() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("learn_tool", Path(__file__).parents[1] / "tools" / "learn.py")
    assert spec is not None and spec.loader is not None
    tool: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def _tree(*roots: Path) -> dict[str, bytes | None]:
    """Every file (its bytes) and folder (None) under the roots, the roots' parents included as folders."""
    out: dict[str, bytes | None] = {}
    for r in roots:
        out[str(r)] = None
        for p in sorted(r.rglob("*")):
            out[str(p)] = p.read_bytes() if p.is_file() else None
    return out


REAL = "2026-01-01_000000"
BAD_IDS = ["", ".", "..", "../x", "a/b", "a\\b", "*", f"{REAL}.", f"{REAL} ", f"..\\{REAL}", "C:\\", "NUL", "con"]


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("bad", [*BAD_IDS, REAL[:-1], "2026-01-01_0000000", "x"])
def test_forget_refuses_anything_but_a_session_id_and_touches_nothing(tmp_path, bad, apply):
    """``forget ..`` once deleted the whole user folder, ``forget ""`` every learner's evidence and every recording.
    A path or a name that is not a plain session id is refused before anything is read or written; a plain id that is
    not a session (a prefix of a real one, a typo) is "unknown" and nothing is written either."""
    store, root, ln, a, b = _two(tmp_path)
    control = tmp_path / "run"
    before = _tree(tmp_path)
    res = dg.forget_session(store, bad, root, learners=[ln], control=control, apply=apply)
    assert not res.done and res.why in ("not a session id", "unknown")
    assert res.why == ("unknown" if dg.valid_session_id(bad) else "not a session id")
    assert _tree(tmp_path) == before  # not a byte, not even the lock file or the note folder
    assert not (store.root / dg.FORGET_DIR).exists()


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("bad", [*BAD_IDS, REAL[:-1], "<recordings>", "<recordings>\\", "<user>", "<elsewhere>"])
def test_the_tool_refuses_anything_but_a_session_id_or_a_path_directly_in_the_recordings_folder(
    tmp_path, monkeypatch, capsys, bad, apply
):
    from deadbymapper.config.paths import recordings_dir, user_dir

    store = KnowledgeStore(user_dir() / "knowledge")
    root, ln = recordings_dir(), CountingLearner()
    a = make_session(root, REAL)
    assert dg.digest_session(a, store, [ln]).ok
    write_manual_labels(store, a.name, [{"kind": "trial", "t0_s": 0, "t1_s": 1}])
    elsewhere = make_session(tmp_path / "elsewhere", REAL, media=False)  # same name, not in the recordings folder
    bad = {
        "<recordings>": str(root),
        "<recordings>\\": str(root) + "\\",
        "<user>": str(user_dir()),
        "<elsewhere>": str(elsewhere),
    }.get(bad, bad)
    tool = _tool()
    monkeypatch.setattr(tool, "all_learners", lambda: [ln])
    before = _tree(store.root, root, elsewhere)
    monkeypatch.setattr(sys, "argv", ["learn.py", "forget", bad, *(["--apply"] if apply else [])])
    rc = tool.main()
    out = capsys.readouterr()
    assert _tree(store.root, root, elsewhere) == before
    assert not (store.root / dg.FORGET_DIR).exists()
    if dg.valid_session_id(bad):
        assert rc == 0 and "nothing of" in out.out  # a plain id nothing is known of
    else:
        assert rc == 2 and "not a session" in out.err


def test_the_tool_takes_the_full_path_of_a_session_folder(tmp_path, monkeypatch, capsys):
    from deadbymapper.config.paths import recordings_dir, user_dir

    store = KnowledgeStore(user_dir() / "knowledge")
    ln = CountingLearner()
    a = make_session(recordings_dir(), REAL)
    assert dg.digest_session(a, store, [ln]).ok
    tool = _tool()
    monkeypatch.setattr(tool, "all_learners", lambda: [ln])
    monkeypatch.setattr(sys, "argv", ["learn.py", "forget", str(a) + os.sep, "--apply"])  # a trailing separator too
    assert tool.main() == 0 and not a.exists() and recordings_dir().is_dir() and store.root.is_dir()
    assert f"forgot {REAL}" in capsys.readouterr().out


def test_every_delete_is_checked_right_before_it_happens(tmp_path, monkeypatch):
    """Belt and braces: whatever the list of files says, nothing outside its folder, no folder itself, nothing named
    for another session is deleted."""
    store, root, ln, a, b = _two(tmp_path)
    ev = store.root / "evidence"
    outside = tmp_path / "outside" / f"{a.name}.json"
    outside.parent.mkdir()
    outside.write_text("{}", encoding="utf-8")
    for files in (
        [(ev / "bright", ev)],  # a learner's whole evidence folder
        [(ev / "bright", ev / "bright")],  # a folder as its own parent
        [(outside, ev / "bright")],  # a file outside the folder it claims
        [(ev / "bright" / f"{b.name}.json", ev / "bright")],  # another session's evidence
        [(ev / "bright" / ".." / "bright" / f"{a.name}.json", ev)],  # a path that resolves elsewhere
    ):
        before = _tree(tmp_path)
        with monkeypatch.context() as mp:
            mp.setattr(dg, "_session_files", lambda _s, _n, f=files: f)
            res = dg.forget_session(store, a.name, root, learners=[ln])
        assert not res.done and res.why == "unsafe path"
        after = _tree(tmp_path)
        assert {k: v for k, v in after.items() if dg.FORGET_DIR not in k and "ledger" not in k} == {
            k: v for k, v in before.items() if dg.FORGET_DIR not in k and "ledger" not in k
        }  # only the note and the ledger (owed) moved: every file is still there
        assert (ev / "bright").is_dir() and outside.exists() and store.has_evidence("bright", b.name)
    assert dg.forget_session(store, a.name, root, learners=[ln]).done  # the real list, finished
    _is_gone(store, root, ln, a, b)
    with pytest.raises(dg.UnsafePathError):
        dg._remove(b, b, b.name)  # (the check itself) a folder as its own parent
    with pytest.raises(dg.UnsafePathError):
        dg._remove(root / "..", root, "..")  # never a bad id
    with pytest.raises(dg.UnsafePathError):
        dg._remove(b / "meta.json", b, b.name)  # in its folder, but not named for the session
    assert b.exists() and (b / "meta.json").exists()


def test_owing_keeps_every_section_already_owed(tmp_path):
    """Review N2: a caller with a subset of the learners erased the other owed sections."""
    store, root, ln, a, b = _two(tmp_path)
    led = store.ledger()
    led["aggregate_pending"] = ["somebody_else", "bright"]
    store.write_ledger(led)
    assert dg.forget_session(store, a.name, root, learners=[]).done  # a subset: none at all
    assert store.ledger()["aggregate_pending"] == ["somebody_else", "bright"]
    led = store.ledger()
    led["aggregate_pending"] = ["somebody_else"]
    store.write_ledger(led)
    assert dg.forget_session(store, b.name, root, learners=[]).done
    assert store.ledger()["aggregate_pending"] == ["somebody_else", "bright"]


def test_the_dry_run_says_what_of_the_players_own_goes(tmp_path, monkeypatch, capsys):
    from deadbymapper.config.paths import recordings_dir, user_dir

    store = KnowledgeStore(user_dir() / "knowledge")
    ln = CountingLearner()
    a = make_session(recordings_dir(), REAL)
    assert dg.digest_session(a, store, [ln]).ok
    write_manual_labels(store, a.name, [{"kind": "trial", "t0_s": 0, "t1_s": 1}])
    write_manual_labels(store, a.name, [{"kind": "note"}], owner="lead")
    rejected.set_rejected(store, a.name, 0, True)
    tool = _tool()
    monkeypatch.setattr(tool, "all_learners", lambda: [ln])
    monkeypatch.setattr(sys, "argv", ["learn.py", "forget", REAL])
    assert tool.main() == 0
    out = capsys.readouterr().out
    assert "(2 file(s)) and 1 rejection(s) will be deleted" in out and "cannot be undone" in out


@pytest.mark.skipif(sys.platform != "win32", reason="a file held open cannot be deleted on Windows only")
@pytest.mark.parametrize("held", ["evidence", "recording"])
def test_a_file_held_open_leaves_a_half_forgotten_session_that_status_lists(tmp_path, monkeypatch, capsys, held):
    """A real open handle (the Routes page plays the video, a reader holds an evidence file): "busy", the note stays,
    nothing digests the session, ``status`` says to run forget again - and that finishes it."""
    from deadbymapper.config.paths import recordings_dir, user_dir

    store = KnowledgeStore(user_dir() / "knowledge")
    root, ln = recordings_dir(), CountingLearner()
    a, b = make_session(root, REAL), make_session(root, "2026-01-02_000000")
    for d in (a, b):
        assert dg.digest_session(d, store, [ln]).ok
    path = store.root / "evidence" / "bright" / f"{a.name}.json" if held == "evidence" else a / "video_held.bin"
    path.write_bytes(path.read_bytes() if path.exists() else b"x" * 1000)
    tool = _tool()
    monkeypatch.setattr(tool, "all_learners", lambda: [ln])
    with open(path, "rb"):  # a plain open on Windows shares no delete
        res = dg.forget_session(store, a.name, root, learners=[ln])
        assert not res.done and res.why == "busy"
        assert dg.forgetting(store, a.name) and not dg.needs_digest(a, store, [ln])
        assert a.name not in store.ledger()["sessions"] and "bright" in dg.aggregates_owed(store)
        monkeypatch.setattr(sys, "argv", ["learn.py", "status"])
        assert tool.main() == 0
        assert f"forget {a.name} --apply" in capsys.readouterr().out
    assert dg.forget_session(store, a.name, root, learners=[ln]).done
    assert not a.exists() and b.exists() and not dg.forgetting(store, a.name)
    assert not store.has_evidence("bright", a.name) and store.has_evidence("bright", b.name)
    assert tool.main() == 0 and "half-forgotten" not in capsys.readouterr().out


# ---- S1 / S2: the lock is HELD, never asked


def test_an_in_process_aggregate_holds_the_lock_and_a_forget_inside_it_is_refused(tmp_path, monkeypatch):
    """The reviewer's order: an aggregate that read the evidence before forget's step 2 and finishes after step 3 would
    write a section WITH the forgotten session and note it current. Held lock: forget cannot run in between at all."""
    store, root, ln, a, b = _two(tmp_path, reject_a=False)
    control = tmp_path / "run"
    led = store.ledger()
    led["aggregate_pending"] = ["bright"]
    store.write_ledger(led)
    seen: list[dg.Forgotten] = []
    real = type(ln).aggregate

    def mid(self: Any, evidence: list[dict[str, Any]], ctx: Any) -> dict[str, Any]:
        out = real(self, evidence, ctx)  # the evidence is read ...
        seen.append(dg.forget_session(store, a.name, root, learners=[ln], control=control))  # ... forget comes ...
        return out  # ... and the section is written after it

    with monkeypatch.context() as mp:
        mp.setattr(type(ln), "aggregate", mid)
        with knowledge_lock(control) as got:  # what ``tools/learn.py rebuild`` / ``digest`` hold
            assert got
            dg.finish_aggregates(store, [ln])
    assert seen and seen[0].why == "a digest runs" and not seen[0].done
    assert not dg.forgetting(store, a.name) and a.exists() and a.name in store.ledger()["sessions"]
    assert dg.forget_session(store, a.name, root, learners=[ln], control=control).done
    _is_gone(store, root, ln, a, b)


@pytest.mark.parametrize("cmd", ["digest", "rebuild"])
def test_the_tools_in_process_digests_take_the_lock(tmp_path, monkeypatch, capsys, cmd):
    from deadbymapper.config.paths import recordings_dir, user_dir
    from deadbymapper.learning.worker import control_dir

    store = KnowledgeStore(user_dir() / "knowledge")
    ln = CountingLearner()
    a = make_session(recordings_dir(), REAL)
    tool = _tool()
    monkeypatch.setattr(tool, "all_learners", lambda: [ln])
    monkeypatch.setattr(sys, "argv", ["learn.py", cmd])
    with knowledge_lock(control_dir()) as got:  # a forget (or the app's worker) holds it
        assert got
        assert tool.main() == 1
    assert "in use" in capsys.readouterr().err and a.name not in store.ledger()["sessions"]
    held: list[bool] = []
    monkeypatch.setattr(ln, "aggregate", lambda ev, ctx: held.append(digest_running(control_dir())) or {})
    assert tool.main() == 0 and held and all(held)  # and while it works, it holds it
    if cmd == "digest":
        assert a.name in store.ledger()["sessions"]


def _spawn_worker(session: Path, know: Path, control: Path, token: str) -> Any:
    from deadbymapper.learning import worker as wk

    return wk.spawn(["--session", str(session), "--knowledge", str(know), "--control", str(control), "--token", token])


def test_a_real_worker_started_while_forget_holds_the_lock_does_nothing_then_digests_normally(tmp_path):
    """Through the real worker process: started in the middle of a forget it waits about a second, reports busy (exit
    0) and has digested and noted nothing; once the forget is done it digests normally."""
    from deadbymapper.learning import worker as wk

    store, root, ln, a, b = _two(tmp_path, reject_a=False)
    control = tmp_path / "run"
    c = make_session(root, "2026-01-03_000000", media=False)
    seen: list[tuple[int, dict[str, Any] | None, bool]] = []

    def mid(step: str) -> None:
        if step != "evidence":
            return
        before = _tree(store.root)
        proc = _spawn_worker(c, store.root, control, "busy1")
        rc = proc.wait(timeout=60)
        seen.append((rc, wk.read_result(control), _tree(store.root) == before))

    assert dg.forget_session(store, a.name, root, learners=[ln], control=control, _step=mid).done
    ((rc, result, untouched),) = seen
    assert rc == 0 and untouched  # nothing digested, nothing noted - not even the ledger
    assert result is not None and result["token"] == "busy1" and result["skipped"] == {"*": dg.BUSY}
    assert c.name not in store.ledger()["sessions"]
    _is_gone(store, root, ln, a, b)
    proc = _spawn_worker(c, store.root, control, "free")
    assert proc.wait(timeout=120) == 0
    result = wk.read_result(control)
    assert result is not None and result["token"] == "free" and result.get("skipped") != {"*": dg.BUSY}
    assert c.name in store.ledger()["sessions"]


def test_a_second_worker_meeting_a_held_lock_reports_busy(tmp_path):
    from deadbymapper.learning import worker as wk

    know, control, root = tmp_path / "know", tmp_path / "run", tmp_path / "rec"
    control.mkdir()
    a = make_session(root, "2026-01-01_000000", media=False)
    b = make_session(root, "2026-01-02_000000", media=False)
    wk.set_flag(control, wk.PAUSE_FLAG, True)  # a trial: the first worker is held, holding the lock
    first = _spawn_worker(a, know, control, "first")
    try:
        deadline = time.monotonic() + 30.0
        while not digest_running(control) and time.monotonic() < deadline and first.poll() is None:
            time.sleep(0.2)
        assert digest_running(control)
        second = _spawn_worker(b, know, control, "second")
        assert second.wait(timeout=60) == 0
        result = wk.read_result(control)
        assert result is not None and result["token"] == "second" and result["skipped"] == {"*": dg.BUSY}
        assert first.poll() is None and digest_running(control)  # the first one goes on
        assert b.name not in KnowledgeStore(know).ledger()["sessions"]
        wk.set_flag(control, wk.PAUSE_FLAG, False)  # the trial is over: the first one finishes its own session
        assert first.wait(timeout=120) == 0
    finally:
        if first.poll() is None:
            wk.set_flag(control, wk.STOP_FLAG, True)
            try:
                first.wait(timeout=30)
            finally:
                if first.poll() is None:
                    first.kill()
                    first.wait(timeout=10)
    assert not digest_running(control)
    assert a.name in KnowledgeStore(know).ledger()["sessions"]


def test_the_service_waits_while_the_folder_is_held_and_never_counts_it(tmp_path):
    """The app's learning service: its worker reports busy while a forget holds the lock - "waiting", nothing failed,
    no give-up however often; once free, the same service digests."""
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.learning.service import LearnService

    know, control, root = tmp_path / "know", tmp_path / "run", tmp_path / "rec"
    a = make_session(root, "2026-01-01_000000", media=False)
    store = KnowledgeStore(know)
    svc = LearnService(
        EventBus(synchronous=True), ManualClock(), store=store, root=root, isolate=True, control=control, poll_s=0.01
    )
    with knowledge_lock(control) as got:  # a forget runs
        assert got
        for _ in range(4):  # more than MAX_WORKER_TRIES
            assert svc.step() is False
            assert svc.view().state == "waiting"
        assert not svc._failed and not svc._gave_up and not svc._owed_failed
        assert a.name not in store.ledger()["sessions"]
    svc._held_until = 0.0  # (past the back-off)
    assert svc.step() is True
    assert a.name in store.ledger()["sessions"]


# ---- review of m21, second pass: S-A (the app's housekeeping), N-a, N-c

MENU, PLAYED = "2026-01-01_000000", "2026-01-02_000000"


def _menu_and_played(tmp_path: Path) -> tuple[KnowledgeStore, Path, list[Any], Path, Path]:
    from test_learning_core import SessionsLearner, TimelineStub

    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    learners: list[Any] = [TimelineStub(), SessionsLearner()]
    menu, played = make_session(root, MENU, trial=False), make_session(root, PLAYED)
    for d in (menu, played):
        assert dg.digest_session(d, store, learners).ok
    assert [s.session for s in dg.empty_sessions(store, learners, root)] == [MENU]
    return store, root, learners, menu, played


@pytest.mark.parametrize("who", ["another session", "the discarded session itself"])
def test_a_forget_between_discards_read_and_its_write_stays_forgotten(tmp_path, monkeypatch, who):
    """The tidy pass read the ledger, deleted folders for seconds and wrote back the copy it read: a forget in between
    came back (its entry, the old ``aggregate_pending``) - or, for the session it was deleting, a KeyError ("Learning
    paused"). It now writes only its own keys, into the ledger as it is then, and never makes an entry."""
    store, root, learners, menu, played = _menu_and_played(tmp_path)
    target = played if who == "another session" else menu
    forgot: list[dg.Forgotten] = []
    real = dg.shutil.rmtree

    def rmtree(path: Any, *a: Any, **k: Any) -> None:
        real(path, *a, **k)
        if Path(path) == menu and not forgot:  # between the read (empty_sessions) and the write
            forgot.append(dg.forget_session(store, target.name, root, learners=learners))

    with monkeypatch.context() as mp:
        mp.setattr(dg.shutil, "rmtree", rmtree)
        gone = dg.discard_empty_sessions(store, learners, root)  # no KeyError
    assert [s.session for s in gone] == [MENU] and forgot and forgot[0].done and forgot[0].owed
    led = store.ledger()
    assert target.name not in led["sessions"]  # not put back
    assert set(forgot[0].owed) <= set(dg.aggregates_owed(store))  # what it fed is still owed
    if who == "another session":
        assert led["sessions"][MENU]["discarded"] == "nothing was played" and led["sessions"][MENU]["media"] is False


def test_a_forget_between_prunes_read_and_its_write_stays_forgotten(tmp_path, monkeypatch):
    store, root, ln, a, b = _two(tmp_path, reject_a=False)
    forgot: list[dg.Forgotten] = []
    real = dg.prune_order

    def order(sessions: list[Path], st: KnowledgeStore) -> list[Path]:
        out = real(sessions, st)  # (the ledger was read just before)
        forgot.append(dg.forget_session(store, a.name, root, learners=[ln]))
        return out

    with monkeypatch.context() as mp:
        mp.setattr(dg, "prune_order", order)
        assert dg.prune_media(store, 0.0, [ln], root) == [b.name]
    assert forgot[0].done
    led = store.ledger()
    assert a.name not in led["sessions"] and led["sessions"][b.name]["media"] is False
    assert "bright" in dg.aggregates_owed(store)


def _service(store: KnowledgeStore, root: Path, learners: list[Any], control: Path, **kw: Any) -> Any:
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.learning.service import LearnService

    bus = EventBus(synchronous=True)
    return LearnService(bus, ManualClock(), store=store, learners=learners, root=root, control=control, **kw), bus


def test_the_services_housekeeping_holds_the_lock_and_waits_while_another_holds_it(tmp_path):
    """Housekeeping after a digest finds the lock held (a forget that just started): nothing pruned, nothing tidied,
    nothing counted; "waiting"; done at the next poll once the folder is free."""
    import contextlib

    from deadbymapper.learning.service import HELD

    store, root, learners, menu, played = _menu_and_played(tmp_path)
    control = tmp_path / "run"
    c = make_session(root, "2026-01-03_000000")
    svc, _bus = _service(store, root, learners, control, keep_media_gb=0.0, poll_s=0.01)
    held = contextlib.ExitStack()
    grabbed: list[bool] = []
    real = type(learners[1]).aggregate

    def grab(self: Any, evidence: list[dict[str, Any]], ctx: Any) -> dict[str, Any]:
        if not grabbed:  # a forget takes the folder while this digest finishes
            grabbed.append(held.enter_context(knowledge_lock(control)))
            assert grabbed[0]
        return real(self, evidence, ctx)

    learners[1].aggregate = grab.__get__(learners[1])
    assert svc.step() is True  # the digest itself is done ...
    assert c.name in store.ledger()["sessions"]
    assert menu.exists() and list(c.glob("*.mp4"))  # ... its housekeeping is not: nothing tidied, nothing pruned
    assert svc._housekeeping_due and svc.view().state == "waiting" and svc.view().detail == HELD
    assert not svc._failed and not svc._gave_up and not svc._owed_failed
    assert svc.step() is False and menu.exists()  # still held: waits, counts nothing
    held.close()
    time.sleep(0.1)  # (past the back-off)
    assert svc.step() is False  # nothing pending: the housekeeping that was due
    assert not menu.exists() and not list(c.glob("*.mp4")) and not svc._housekeeping_due
    assert svc.view().state == "idle"


def test_the_service_probes_before_it_starts_a_worker_and_backs_off(tmp_path):
    """A stale holder (a long rebuild by hand, a frozen console) must not cost a worker exe every five seconds: no
    worker while it is held, the look-again interval doubles up to a minute, the health line says why once."""
    from deadbymapper.core.events import ServiceHealth
    from deadbymapper.learning import service as svc_mod

    know, control, root = tmp_path / "know", tmp_path / "run", tmp_path / "rec"
    make_session(root, "2026-01-01_000000", media=False)
    svc, bus = _service(KnowledgeStore(know), root, dg.default_learners(), control, isolate=True, poll_s=0.01)
    spawned: list[list[str]] = []
    svc._spawn = lambda args: spawned.append(args) or (_ for _ in ()).throw(AssertionError("no worker while held"))
    said: list[str] = []
    bus.subscribe(ServiceHealth, lambda e: said.append(e.detail) if e.detail == svc_mod.HELD else None)
    backoffs = []
    with knowledge_lock(control) as got:
        assert got
        for _ in range(16):
            svc._held_until = 0.0  # (as if each back-off had run out)
            assert svc.step() is False
            backoffs.append(svc._held_backoff)
        assert svc.view().state == "waiting" and svc.view().detail == svc_mod.HELD
    assert spawned == [] and said == [svc_mod.HELD]  # said once
    assert backoffs[:3] == [0.01, 0.02, 0.04] and backoffs[-1] == svc_mod.HELD_BACKOFF_MAX_S
    assert svc.step() is False  # inside the back-off: not even probed
    svc._held_until = 0.0
    svc._spawn = lambda args: spawned.append(args) or _spawn_worker_args(args)
    assert svc.step() is True and len(spawned) == 1 and svc._held_backoff == 0.0


def _spawn_worker_args(args: list[str]) -> Any:
    from deadbymapper.learning import worker as wk

    return wk.spawn(args)


def test_a_file_named_like_the_session_is_not_deleted(tmp_path):
    """N-a: step 5 deleted what ``exists()`` - a FILE of that name too, which the dry run did not list."""
    store, root, ln, a, b = _two(tmp_path, reject_a=False)
    stray = root / "2026-01-05_000000"
    stray.write_text("not a session", encoding="utf-8")
    res = dg.forget_session(store, stray.name, root, learners=[ln])
    assert res.why == "unknown" and stray.is_file()
    led = store.ledger()
    led["sessions"][stray.name] = {"learn": True}  # the ledger knows the id, a file sits where its folder was
    store.write_ledger(led)
    dry = dg.forget_session(store, stray.name, root, learners=[ln], apply=False)
    assert str(stray) not in dry.removed
    assert dg.forget_session(store, stray.name, root, learners=[ln]).done
    assert stray.is_file() and stray.read_text(encoding="utf-8") == "not a session"
