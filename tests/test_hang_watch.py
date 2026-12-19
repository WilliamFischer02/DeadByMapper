"""core/hang_watch.py: a quit that hangs leaves the stacks of every thread and then ends; a clean quit leaves neither.
Each case runs in a process of its own (faulthandler is per process)."""

from __future__ import annotations

import logging
import subprocess
import sys
import time

import pytest

SCRIPT = """
import sys, time, threading
from pathlib import Path
from deadbymapper.core import hang_watch as hw
folder = Path(sys.argv[1])
mode = sys.argv[2]
def waiting_thread():
    threading.Event().wait()  # a join that never returns, in another thread
threading.Thread(target=waiting_thread, name="stuck-helper", daemon=True).start()
if mode != "disabled":
    hw.enable()
hw.arm("test quit", dump_after_s=0.4, hard_exit_s=1.5, net_after_s=2.0, folder=folder, name="fh.log")
if mode == "clean":
    hw.disarm()
if mode == "loglock":  # a log handler another thread holds for ever (a locked or full log file)
    import logging
    h = logging.StreamHandler()
    logging.getLogger().addHandler(h)
    logging.getLogger().setLevel(logging.DEBUG)
    threading.Thread(target=h.acquire, daemon=True).start()
if mode == "held":  # stuck in native code WITH the interpreter lock, after the first dump: no Python thread runs
    import ctypes
    time.sleep(1.1)
    ctypes.PyDLL("kernel32.dll").Sleep(20000)
time.sleep(4.0)
print("survived", flush=True)
"""


def _run(tmp_path, mode: str) -> tuple[int, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path), mode], capture_output=True, text=True, timeout=30, check=False
    )
    took = time.monotonic() - t0
    log = (tmp_path / "fh.log").read_text(encoding="utf-8")
    return p.returncode, log + p.stdout, took


def test_a_quit_that_hangs_leaves_every_threads_stack_and_then_ends(tmp_path):
    from deadbymapper.core.hang_watch import HARD_EXIT_CODE

    rc, out, took = _run(tmp_path, "hang")
    assert rc == HARD_EXIT_CODE and "survived" not in out
    assert "quit began: test quit" in out
    assert "Timeout (0:00:00" in out  # faulthandler's own dump, from its C thread
    assert "waiting_thread" in out  # ... with the other threads too
    assert "still running 2 s after the quit began: ending the process" in out
    assert "quit finished" not in out
    assert took < 15.0


def test_the_last_bound_waits_for_no_log_handler(tmp_path):
    """Review of M20: the exit path logged first - with a handler's lock held elsewhere the process never ended."""
    from deadbymapper.core.hang_watch import HARD_EXIT_CODE

    rc, out, took = _run(tmp_path, "loglock")
    assert rc == HARD_EXIT_CODE and "survived" not in out and took < 15.0
    assert "ending the process" in out


@pytest.mark.windows_only
def test_a_quit_stuck_with_the_interpreter_lock_is_ended_by_the_timer_under_the_last_bound(tmp_path):
    """The last bound is a Python thread; a main thread stuck in native code that holds the interpreter lock never lets
    it run. faulthandler's C timer, set again after the first dump, dumps once more and ends the process."""
    if sys.platform != "win32":
        pytest.skip("holds the interpreter lock through kernel32")
    rc, out, took = _run(tmp_path, "held")
    assert rc == 1 and "survived" not in out and took < 15.0
    assert out.count("Timeout (0:00:0") == 2  # the dump after 0.4 s, and the net's
    assert "ending the process" not in out  # (the Python thread never got to say so)


def test_a_clean_quit_leaves_no_dump_and_no_exit(tmp_path):
    rc, out, _ = _run(tmp_path, "clean")
    assert rc == 0 and "survived" in out
    assert "quit began: test quit" in out
    assert "Timeout" not in out and "ending the process" not in out
    assert "quit finished in" in out


def test_nothing_is_armed_without_the_process_entry_saying_so(tmp_path):
    """The test process (or a library) running the real quit path is never dumped or ended."""
    p = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path), "disabled"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 0 and "survived" in p.stdout
    assert not (tmp_path / "fh.log").exists()


def test_a_step_that_runs_over_its_bound_is_named_in_the_log(caplog):
    from deadbymapper.core.hang_watch import step

    with caplog.at_level(logging.WARNING, logger="deadbymapper.core.hang_watch"):
        with step("fast", 1.0):
            pass
        with step("stopping capture.wgc", 0.01):
            time.sleep(0.05)
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1 and msgs[0].startswith("quit: stopping capture.wgc took")


@pytest.mark.parametrize(
    ("argv", "name"),
    [
        (["DeadByMapper.exe"], "faulthandler.log"),
        (["x", "--recorder"], "faulthandler-recorder.log"),
        (["x", "--digest-worker", "--session", "s"], "faulthandler-digest.log"),
    ],
)
def test_each_process_writes_into_its_own_faulthandler_log(argv, name):
    from deadbymapper.core.hang_watch import log_name

    assert log_name(argv) == name


def test_a_test_that_leaves_the_watch_on_cannot_end_the_test_run(tmp_path):
    """conftest's ``_no_quit_watch_left_behind`` undoes exactly this after every test: in-process, enabled and armed."""
    from deadbymapper.core import hang_watch as hw

    assert not hw._W.enabled and not hw.is_armed()  # whatever ran before this test left nothing behind
    hw.enable()
    assert hw.arm("a test's quit", dump_after_s=600.0, hard_exit_s=600.0, folder=tmp_path, name="fh.log")
    assert hw.is_armed()  # left armed on purpose: the fixture's teardown is what the next test checks


def test_the_watch_left_on_by_the_test_before_is_off():
    from deadbymapper.core import hang_watch as hw

    assert not hw._W.enabled and not hw.is_armed()
