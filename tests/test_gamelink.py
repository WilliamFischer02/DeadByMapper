from __future__ import annotations

import codecs
from pathlib import Path

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import GameProcessChanged, LogEvent, LogLine
from deadbymapper.gamelink.game_config import parse_ini, read_display_settings
from deadbymapper.gamelink.log_parser import LogParser, LogRule
from deadbymapper.gamelink.log_tail import LogTailer
from deadbymapper.gamelink.process_watcher import ProcessWatcher, ProcInfo, platform_from_exe


# --------------------------------------------------------------------------- log tailing
def test_tailer_starts_at_end_and_reads_new_lines(tmp_path: Path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_text("old line 1\nold line 2\n", encoding="utf-8")
    t = LogTailer(log)
    assert t.poll() == []  # starts at end: history is not replayed
    with log.open("a", encoding="utf-8") as f:
        f.write("new A\nnew B partial")
    assert t.poll() == ["new A"]
    with log.open("a", encoding="utf-8") as f:
        f.write(" done\n")
    assert t.poll() == ["new B partial done"]


def test_tailer_detects_recreated_file(tmp_path: Path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_text("a" * 200 + "\n", encoding="utf-8")
    t = LogTailer(log)
    t.poll()
    log.unlink()
    log.write_text("fresh 1\nfresh 2\n", encoding="utf-8")  # new launch -> new (smaller) file
    assert t.poll() == ["fresh 1", "fresh 2"]
    assert t.rotations == 1


def test_tailer_utf16(tmp_path: Path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(codecs.BOM_UTF16_LE + "first\n".encode("utf-16-le"))
    t = LogTailer(log, start_at_end=False)
    assert t.poll() == ["first"]
    with log.open("ab") as f:
        f.write("second\n".encode("utf-16-le"))
    assert t.poll() == ["second"]


def test_tailer_missing_file(tmp_path: Path):
    assert LogTailer(tmp_path / "nope.log").poll() == []


def test_tailer_reads_only_through_the_shared_read(tmp_path: Path, monkeypatch):
    """The game's log is opened with read / write / DELETE shared and held for one read only
    (``game_config.read_bytes_shared``), never with Python's own open (no delete sharing)."""
    from deadbymapper.gamelink import game_config

    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(b"old line\n")
    real, calls = game_config.read_bytes_shared, []

    def spy(path, offset=0, limit=game_config.MAX_INI_BYTES):
        calls.append((Path(path).name, offset, limit))
        with open(path, "rb") as f:  # (builtins.open: the spy's own read, not the code under test)
            f.seek(offset)
            return f.read(limit)

    def no_path_open(self, *a, **k):
        if self.name == "DeadByDaylight.log" and "a" not in (a[0] if a else k.get("mode", "r")):
            raise AssertionError("the game's log opened with Path.open")
        return real_open(self, *a, **k)

    real_open = Path.open
    monkeypatch.setattr(game_config, "read_bytes_shared", spy)
    monkeypatch.setattr(Path, "open", no_path_open)
    t = LogTailer(log)
    assert t.poll() == []
    with log.open("ab") as f:
        f.write(b"new A\n")
    assert t.poll() == ["new A"]
    assert calls[0] == ("DeadByDaylight.log", 0, 4096)  # the sniff: the head only
    assert calls[-1] == ("DeadByDaylight.log", len("old line\n"), len("new A\n"))  # only the new bytes
    assert real is not spy


def test_shared_read_takes_an_offset_and_a_limit(tmp_path: Path):
    from deadbymapper.gamelink.game_config import read_bytes_shared

    f = tmp_path / "x.bin"
    f.write_bytes(bytes(range(100)))
    assert read_bytes_shared(f) == bytes(range(100))
    assert read_bytes_shared(f, 10, 5) == bytes(range(10, 15))
    assert read_bytes_shared(f, 95, 50) == bytes(range(95, 100))
    assert read_bytes_shared(f, 200, 5) == b""


# --------------------------------------------------------------------------- parsing
def test_log_parser_rules_and_events():
    import re

    p = LogParser([LogRule("r1", "map_hint", re.compile(r"Map:\s*(?P<token>\w+)"), True, True)])
    bus = EventBus(synchronous=True)
    out: list[LogEvent] = []
    bus.subscribe(LogEvent, out.append)
    p.attach(bus, ManualClock())
    bus.publish(LogLine(ts_ns=1, text="[x] Loading Map: Ind_CoalTower"))
    assert out and out[0].data["token"] == "Ind_CoalTower" and out[0].verified


def test_default_rules_are_unverified_and_probe_works():
    p = LogParser.load()
    assert all(not r.verified for r in p.rules)
    rep = p.probe(["LogFoo: nothing", "LogLevel: LoadMap /Game/Maps/Hos_Treatment", "Theme Swp_ThePaleRose"])
    assert rep["n_keyword_hits"] >= 1
    assert ("Hos_Treatment", 1) in rep["tokens"]


# --------------------------------------------------------------------------- ini
def test_ue_ini_parser_handles_prefixes_and_duplicates():
    ini = parse_ini(
        "\ufeff[/Script/Engine.InputSettings]\n+AxisConfig=(A)\n+AxisConfig=(B)\n"
        "[ScalabilityGroups]\nsg.ResolutionQuality=100\n; comment\nKillerMouseSensitivity=-60\n"
    )
    assert ini.sections["/script/engine.inputsettings"]["axisconfig"] == ["(A)", "(B)"]
    assert ini.get("scalabilitygroups", "sg.resolutionquality") == "100"
    assert ini.find("sensitiv")[0][2] == "-60"


def test_read_display_settings(tmp_path: Path):
    d = tmp_path / "WindowsClient"
    d.mkdir()
    (d / "GameUserSettings.ini").write_text(
        "[/Script/DeadByDaylight.DBDGameUserSettings]\nResolutionSizeX=2560\nResolutionSizeY=1440\nFullscreenMode=1\n"
        "SurvivorMouseSensitivity=42\n",
        encoding="utf-8",
    )
    s = read_display_settings(d)
    assert s.resolution == (2560, 1440)
    assert s.fullscreen_mode == "windowed_fullscreen"
    assert any(k == "survivormousesensitivity" for _sec, k, _v in s.sensitivity_candidates)


# --------------------------------------------------------------------------- process
def test_platform_detection():
    assert platform_from_exe(r"C:\Program Files (x86)\Steam\steamapps\common\Dead by Daylight\x.exe") == "steam"
    assert platform_from_exe(r"C:\Program Files\Epic Games\DeadByDaylight\x.exe") == "epic"
    assert platform_from_exe(r"C:\XboxGames\Dead by Daylight\x.exe") == "msstore"


def test_process_watcher_publishes_changes():
    procs: list[ProcInfo] = []
    bus = EventBus(synchronous=True)
    out: list[GameProcessChanged] = []
    bus.subscribe(GameProcessChanged, out.append)
    w = ProcessWatcher(bus, ManualClock(), procs=lambda: list(procs))
    w.loop_once()
    assert out == []
    procs.append(ProcInfo(42, "DeadByDaylight-Win64-Shipping.exe", r"D:\steamapps\common\dbd\x.exe"))
    w.loop_once()
    w.loop_once()
    assert len(out) == 1 and out[0].running and out[0].platform == "steam"
    procs.clear()
    w.loop_once()
    assert len(out) == 2 and not out[1].running
