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
        assert entry.main([]) == 0  # the desktop shortcut, clicked again
        assert (tmp_path / SHOW_REQUEST).exists()
        (tmp_path / SHOW_REQUEST).unlink()
        assert entry.main(["--headless", "1"]) == 3  # a diagnostic run says so and asks for nothing
        assert not (tmp_path / SHOW_REQUEST).exists()
    finally:
        running.release()
