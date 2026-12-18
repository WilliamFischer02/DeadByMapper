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
hw.arm("test quit", dump_after_s=0.4, hard_exit_s=1.5, folder=folder, name="fh.log")
if mode == "clean":
    hw.disarm()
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
