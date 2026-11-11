"""One live copy per user folder, and what a second launch does instead (core/single_instance.py).

The bug behind it (2026-11-10): two live copies answered the same F7 key, their minimaps took turns at
the same spot, and the player could not switch the minimap off.
"""

from __future__ import annotations

import pytest

from deadbymapper.core.single_instance import SHOW_REQUEST, InstanceLock, mutex_name, needs_lock, request_show


def test_only_live_mode_takes_the_lock():
    assert needs_lock("live")
    assert not needs_lock("demo") and not needs_lock("replay")  # they sense nothing: fine next to the app


def test_the_lock_name_belongs_to_the_user_folder(tmp_path):
    a = mutex_name(tmp_path)
    assert a.startswith("Local\\DeadByMapper-live-") and "/" not in a and a.count("\\") == 1
    assert mutex_name(tmp_path / "x" / "..") == a  # the same folder, spelled differently
    assert mutex_name(tmp_path / "throwaway") != a  # a test / warm-up folder never blocks the real app


def test_request_show_leaves_the_file_the_running_copy_looks_for(tmp_path):
    path = request_show(tmp_path)
    assert path == tmp_path / SHOW_REQUEST and path.exists()


@pytest.mark.windows_only
def test_a_second_lock_on_the_same_folder_is_refused_until_the_first_lets_go(tmp_path):
    first, second, elsewhere = InstanceLock(tmp_path), InstanceLock(tmp_path), InstanceLock(tmp_path / "other")
    try:
        assert first.acquire() and first.held
        assert first.acquire()  # asking again is harmless
        assert not second.acquire() and not second.held
        assert elsewhere.acquire()  # another user folder is another app
        first.release()
        assert not first.held
        assert second.acquire()  # ... and the next copy may start
    finally:
        for lock in (first, second, elsewhere):
            lock.release()


@pytest.mark.windows_only
def test_a_second_launch_starts_nothing_and_asks_the_first_for_its_dashboard(tmp_path, monkeypatch):
    import deadbymapper.__main__ as entry
    import deadbymapper.app as app_mod

    def no_second_copy(*_a, **_k):
        raise AssertionError("a second live copy was started")

    monkeypatch.setenv("DBM_USER_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "_setup_logging", lambda _level: None)
    monkeypatch.setattr(app_mod, "App", no_second_copy)
    running = InstanceLock(tmp_path)
    assert running.acquire()
    try:
        import deadbymapper.core.single_instance as si

        told: list[str] = []
        wait = si.second_launch  # main() imports both names when it runs: patch them on the module
        monkeypatch.setattr(si, "second_launch", lambda d, lk: wait(d, lk, timeout_s=0.3, poll_s=0.02))
        monkeypatch.setattr(si, "tell_stuck", lambda: told.append("stuck"))
        # nobody answers here (the "running copy" is only a held lock): the launch says so, exit code 4
        assert entry.main([]) == 4 and told == ["stuck"]
        assert not (tmp_path / SHOW_REQUEST).exists()
        assert entry.main(["--headless", "1"]) == 3  # a diagnostic run says so and asks for nothing
        assert not (tmp_path / SHOW_REQUEST).exists()
    finally:
        running.release()


def test_a_launch_gets_an_answer_takes_over_or_says_so(tmp_path):
    """A second launch must never silently do nothing (fair-play review 5): the running copy answers,
    or it was closing and this launch starts, or the player is told that it does not respond."""
    import threading
    import time

    from deadbymapper.core.single_instance import second_launch

    class Lock:  # stands in for the mutex: free after `free_after` polls
        def __init__(self, free_after: float = float("inf")) -> None:
            self.calls, self.free_after = 0, free_after

        def acquire(self) -> bool:
            self.calls += 1
            return self.calls > self.free_after

    # 1. a running copy takes the request file away (it polls once a second)
    def answer() -> None:
        time.sleep(0.15)
        (tmp_path / SHOW_REQUEST).unlink()

    t = threading.Thread(target=answer)
    t.start()
    assert second_launch(tmp_path, Lock(), timeout_s=3.0, poll_s=0.02) == "shown"
    t.join()
    # 2. the other copy was on its way out: the lock comes free, the stale request is removed
    assert second_launch(tmp_path, Lock(free_after=3), timeout_s=3.0, poll_s=0.02) == "start"
    assert not (tmp_path / SHOW_REQUEST).exists()
    # 3. nobody answers and the lock stays taken: say so, and leave no request behind
    assert second_launch(tmp_path, Lock(), timeout_s=0.2, poll_s=0.02) == "stuck"
    assert not (tmp_path / SHOW_REQUEST).exists()


def test_the_place_signature_learner_stays_held_back():
    """Unregistered on purpose (learning/learners/place_signatures.py): registering it again is a
    decision - disk and CPU per trial in the owner's digest - not a side effect of a merge."""
    from deadbymapper.learning.learners import place_signatures

    assert place_signatures.LEARNERS == []
