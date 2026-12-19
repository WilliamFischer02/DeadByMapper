from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:  # works with or without an editable install
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolated_user_dir(tmp_path, monkeypatch):
    """Never touch the real %LOCALAPPDATA%\\DeadByMapper from tests."""
    monkeypatch.setenv("DBM_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("DBM_DBD_SAVED_DIR", str(tmp_path / "dbd_saved"))
    yield


@pytest.fixture(autouse=True)
def _roomy_drive(monkeypatch):
    """The learn recorder pauses under 5 GB free (recording/media.py). A test must not fail because the
    developer's drive is nearly full - it did, on 2026-11-11 at 4.5 GB free. Tests about the pause set
    their own ``shutil.disk_usage``."""
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(10**12, 5 * 10**11, 5 * 10**11))
    yield


@pytest.fixture(autouse=True)
def _no_quit_watch_left_behind():
    """The quit watch (core/hang_watch.py) ends its PROCESS 120 s after a quit began that never finished. A test that
    calls the entry point in-process switches it on for good (``entry.main([])``), the next test with a real quit arms
    it, nobody disarms - and pytest itself is ended with code 5 two minutes later, without a summary: every full run
    since the watch exists finished inside those two minutes, until one ran on a busy machine (2026-12-19)."""
    yield
    from deadbymapper.core import hang_watch

    hang_watch.disarm()
    hang_watch.enable(False)


@pytest.fixture(scope="session")
def registry():
    from deadbymapper.world.map_registry import MapRegistry

    return MapRegistry.load()


@pytest.fixture(scope="session")
def arena(registry):
    return registry.get("test_realm.test_arena")


def pytest_collection_modifyitems(config, items):
    win = sys.platform == "win32"
    for item in items:
        if "windows_only" in item.keywords and not win:
            item.add_marker(pytest.mark.skip(reason="Windows only"))
        if "needs_game" in item.keywords and not os.environ.get("DBM_GAME_TESTS"):
            item.add_marker(pytest.mark.skip(reason="needs Dead by Daylight running (set DBM_GAME_TESTS=1)"))
        if "audio_hw" in item.keywords and not os.environ.get("DBM_AUDIO_HW_TESTS"):
            item.add_marker(pytest.mark.skip(reason="plays tones through the speakers (set DBM_AUDIO_HW_TESTS=1)"))
