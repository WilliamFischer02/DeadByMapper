"""The game's config files: strict whitelist, Input.ini / Engine.ini, and the settings watcher.

Every ini here is synthetic and written to tmp_path - the game's own folder is never touched."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import MonotonicClock
from deadbymapper.core.events import GameSettingsObserved, ServiceHealth, from_record, to_record
from deadbymapper.gamelink import game_config as gc
from deadbymapper.gamelink.settings_watcher import GameSettingsWatcher, changed_keys

# What an account / login section might look like (made-up values of the right SHAPE).
ACCOUNT_LIKE = (
    "[/Script/DeadByDaylight.DBDGameUserSettings]\n"
    "CachedClientId=0f3c9a1e5b7d4c2a9e8f6b1d3c5a7e9f\n"
    "LoginToken=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abc\n"
    "SharedLoginInformation=steam:76561198000000000\n"
    "LastLoggedInPlatformAccountId=76561198000000000\n"
    "PlayerName=SomeoneElse\n"
    "SurvivorMouseSensitivity=50\n"
    "FieldOfView=87\n"
    # whitelisted keys carrying something that is not a value of their kind: dropped too
    "Language=eyJhbGciOiJIUzI1NiJ9.token\n"
    "HudScaleFactor=0f3c9a1e5b7d4c2a\n"
)

GUS = (
    "[/Script/DeadByDaylight.DBDGameUserSettings]\n"
    "SurvivorMouseSensitivity=50\nKillerMouseSensitivity=50\nSurvivorCameraSensitivity=50\nFieldOfView=87\n"
    "HudScaleFactor=100\nLanguage=en\nFPSLimitMode=60\n"
    "[/Script/Engine.GameUserSettings]\n"
    "bUseVSync=True\nResolutionSizeX=2560\nResolutionSizeY=1600\nFullscreenMode=1\nFrameRateLimit=60.000000\n"
)


def _cfg(tmp_path: Path, gus: str | None = GUS, inp: str | None = None, eng: str | None = None) -> Path:
    d = tmp_path / "WindowsClient"
    d.mkdir(exist_ok=True)
    for name, text in (("GameUserSettings.ini", gus), ("Input.ini", inp), ("Engine.ini", eng)):
        p = d / name
        if text is None:
            p.unlink(missing_ok=True)
        else:
            p.write_text(text, encoding="utf-8")
    return d


# --------------------------------------------------------------------------- whitelist
def test_an_account_like_key_never_surfaces(tmp_path):
    d = _cfg(tmp_path, gus=ACCOUNT_LIKE)
    got = gc.read_game_settings(d)
    joined = repr(got)
    for secret in ("0f3c9a1e", "eyJhbGci", "76561198", "SomeoneElse", "steam:"):
        assert secret not in joined, secret
    assert set(got.values) <= set(gc.GUS_KEYS) | set(gc.INI_STATE_KEYS.values())
    assert got.values["SurvivorMouseSensitivity"] == "50" and got.values["FieldOfView"] == "87"
    assert "Language" not in got.values and "HudScaleFactor" not in got.values  # wrong kind: dropped
    assert not any("token" in k.lower() or "login" in k.lower() or k.lower()[-2:] == "id" for k in got.values)
    # the short form the rest of the app uses is the same whitelist
    assert gc.read_perception_settings(d) == got.values


def test_values_are_normalised_by_kind():
    assert gc.clean_value("num", "60.000000") == "60.000000"
    assert gc.clean_value("num", "0.07f") == "0.07"
    assert gc.clean_value("int", "1") == "1" and gc.clean_value("int", "2.0") == "2"
    assert gc.clean_value("bool", "true") == "True" and gc.clean_value("bool", "0") == "False"
    assert gc.clean_value("lang", "pt-BR") == "pt-BR" and gc.clean_value("lang", "zh-Hans") == "zh-Hans"
    for kind, raw in (("num", "abc"), ("int", "1e400x"), ("bool", "maybe"), ("lang", "x" * 30), ("num", "")):
        assert gc.clean_value(kind, raw) is None


def test_reads_every_watched_key_from_the_three_files(tmp_path):
    inp = (
        "[/Script/Engine.InputSettings]\nbEnableMouseSmoothing=False\nbDisableMouseAcceleration=True\n"
        "bEnableFOVScaling=True\nFOVScale=0.011110\n"
        '+AxisConfig=(AxisKeyName="MouseX",AxisProperties=(DeadZone=0.000000,Sensitivity=0.070000,'
        "Exponent=1.000000,bInvert=False))\n"
        "SomethingElse=whatever\n"
    )
    eng = "[SystemSettings]\nt.MaxFPS=120\nr.VSync=0\nr.SecretThing=1\n[Core.Log]\nLogFoo=Verbose\n"
    d = _cfg(tmp_path, inp=inp, eng=eng)
    v = gc.read_game_settings(d).values
    assert v["ini.Input"] == "present" and v["ini.Engine"] == "present" and v["ini.GameUserSettings"] == "present"
    assert v["bEnableMouseSmoothing"] == "False" and v["bEnableFOVScaling"] == "True" and v["FOVScale"] == "0.011110"
    assert v["MouseX.Sensitivity"] == "0.070000" and v["MouseX.Exponent"] == "1.000000"
    assert v["MouseX.bInvert"] == "False"
    assert v["t.MaxFPS"] == "120" and v["r.VSync"] == "False"
    assert v["FrameRateLimit"] == "60.000000" and v["bUseVSync"] == "True" and v["ResolutionSizeY"] == "1600"
    assert "SomethingElse" not in v and "r.SecretThing" not in v and "LogFoo" not in v


def test_an_absent_input_ini_says_so_and_invents_nothing(tmp_path):
    d = _cfg(tmp_path)
    v = gc.read_game_settings(d).values
    assert v["ini.Input"] == "absent" and v["ini.Engine"] == "absent"
    assert "bEnableMouseSmoothing" not in v and "bEnableFOVScaling" not in v  # unknown: the game's default
    assert gc.read_game_settings(tmp_path / "nowhere").values == {
        "ini.GameUserSettings": "absent",
        "ini.Input": "absent",
        "ini.Engine": "absent",
    }


def test_an_unreadable_file_is_reported_not_raised(tmp_path):
    d = _cfg(tmp_path, inp="[/Script/Engine.InputSettings]\nbEnableMouseSmoothing=False\n")

    def reader(p: Path) -> gc.IniFile:
        if p.name == "Input.ini":
            raise PermissionError("locked by the game")
        return gc.read_ini(p)

    got = gc.read_game_settings(d, reader=reader)
    assert got.errors == ("Input.ini",) and got.values["ini.Input"] == "unreadable"
    assert got.values["SurvivorMouseSensitivity"] == "50"
    # a truncated UTF-16 file does not raise either
    (d / "Engine.ini").write_bytes(b"\xff\xfe[\x00S")  # odd length: not valid UTF-16
    got = gc.read_game_settings(d)
    assert "Engine.ini" in got.errors and got.values["ini.Engine"] == "unreadable"


def test_game_settings_event_round_trips():
    e = GameSettingsObserved(ts_ns=5, values={"FieldOfView": "87"}, source="GameUserSettings.ini", changed=("x",))
    back = from_record(to_record(e))
    assert back == e


# --------------------------------------------------------------------------- the watcher
class _Rec:
    def __init__(self, bus: EventBus) -> None:
        self.events: list[GameSettingsObserved] = []
        self.health: list[ServiceHealth] = []
        self.lock = threading.Lock()
        bus.subscribe(GameSettingsObserved, self._on)
        bus.subscribe(ServiceHealth, self._on_h)

    def _on(self, e: GameSettingsObserved) -> None:
        with self.lock:
            self.events.append(e)

    def _on_h(self, e: ServiceHealth) -> None:
        with self.lock:
            self.health.append(e)


@pytest.fixture
def bus():
    b = EventBus(name="t")
    yield b


def _drain(bus: EventBus) -> None:
    bus.drain()


def _watcher(bus: EventBus, d: Path | None, **kw) -> GameSettingsWatcher:
    return GameSettingsWatcher(bus, MonotonicClock(), config_dir=d, locate=lambda _d: d, **kw)


def test_changed_keys():
    assert changed_keys(None, {"b": "1", "a": "2"}) == ("a", "b")
    assert changed_keys({"a": "1", "b": "2"}, {"a": "1", "b": "3", "c": "4"}) == ("b", "c")
    assert changed_keys({"a": "1"}, {}) == ("a",)


def test_watcher_publishes_at_start_and_on_change_only(tmp_path, bus):
    d = _cfg(tmp_path)
    rec = _Rec(bus)
    w = _watcher(bus, d)
    w.loop_once()
    w.loop_once()  # nothing changed: nothing published
    assert w.published == 1 and w.last is not None
    assert w.last.values["FieldOfView"] == "87" and "GameUserSettings.ini" in w.last.source
    assert "FieldOfView" in w.last.changed
    # the player changes the FOV in the game: published once the file has held still for one poll
    _cfg(tmp_path, gus=GUS.replace("FieldOfView=87", "FieldOfView=103"))
    w.loop_once()
    assert w.published == 1  # just changed: wait
    w.loop_once()
    assert w.published == 2 and w.last.changed == ("FieldOfView",) and w.last.values["FieldOfView"] == "103"
    # an Input.ini appears
    _cfg(tmp_path, gus=GUS.replace("FieldOfView=87", "FieldOfView=103"), inp="[/Script/Engine.InputSettings]\n"
         "bEnableMouseSmoothing=False\n")  # fmt: skip
    w.loop_once()
    w.loop_once()
    assert w.published == 3 and set(w.last.changed) == {"bEnableMouseSmoothing", "ini.Input"}
    _drain(bus)
    assert len(rec.events) == 3


def test_watcher_survives_a_missing_folder_and_publishes_once_found(tmp_path, bus):
    rec = _Rec(bus)
    box: dict[str, Path | None] = {"d": None}
    w = GameSettingsWatcher(bus, MonotonicClock(), locate=lambda _d: box["d"])
    w.loop_once()
    w.loop_once()
    assert w.published == 1 and w.last is not None and w.last.values == {}  # a session still records "unknown"
    box["d"] = _cfg(tmp_path)
    w.loop_once()
    w.loop_once()
    assert w.published == 2 and w.last.values["SurvivorMouseSensitivity"] == "50"
    _drain(bus)
    assert any(h.status == "degraded" and "no Dead by Daylight config" in h.detail for h in rec.health)


def test_watcher_keeps_the_last_values_while_a_file_is_locked(tmp_path, bus):
    d = _cfg(tmp_path)
    rec = _Rec(bus)
    locked = {"on": False}

    def read(dd: Path | None) -> gc.GameSettingsRead:
        def reader(p: Path) -> gc.IniFile:
            if locked["on"] and p.name == "GameUserSettings.ini":
                raise PermissionError("sharing violation")
            return gc.read_ini(p)

        return gc.read_game_settings(dd, reader=reader)

    w = _watcher(bus, d, read=read)
    w.loop_once()
    assert w.published == 1
    locked["on"] = True
    _cfg(tmp_path, gus=GUS.replace("FieldOfView=87", "FieldOfView=95"))
    for _ in range(12):
        w.loop_once()
    assert w.published == 1 and w.last.values["FieldOfView"] == "87"  # never replaced by an unreadable read
    locked["on"] = False
    for _ in range(3):
        w.loop_once()
    assert w.published == 2 and w.last.values["FieldOfView"] == "95"
    _drain(bus)
    assert any(h.status == "degraded" and "unreadable" in h.detail for h in rec.health)
    assert rec.health[-1].status == "ok"


def test_watcher_does_not_believe_a_half_written_file(tmp_path, bus):
    d = _cfg(tmp_path)
    w = _watcher(bus, d)
    w.loop_once()
    # the game truncated the file and has not finished writing it
    (d / "GameUserSettings.ini").write_text("[/Script/DeadByDaylight.DBDGameUs", encoding="utf-8")
    for _ in range(4):
        w.loop_once()
    assert w.published == 1 and w.last.values["FieldOfView"] == "87"
    # finished: the new values are published
    _cfg(tmp_path, gus=GUS.replace("SurvivorMouseSensitivity=50", "SurvivorMouseSensitivity=60"))
    for _ in range(3):
        w.loop_once()
    assert w.published == 2 and w.last.values["SurvivorMouseSensitivity"] == "60"
    assert w.last.changed == ("SurvivorMouseSensitivity",)


def test_a_file_that_stays_empty_is_believed_in_the_end_but_said(tmp_path, bus):
    d = _cfg(tmp_path, gus="")
    rec = _Rec(bus)
    w = _watcher(bus, d)
    for _ in range(12):
        w.loop_once()
    assert w.published == 1 and "FieldOfView" not in w.last.values
    _drain(bus)
    assert rec.health[-1].status == "degraded" and "no known setting" in rec.health[-1].detail


def test_watcher_never_raises_out_of_its_loop(tmp_path, bus):
    rec = _Rec(bus)

    def boom(_d: Path | None) -> gc.GameSettingsRead:
        raise RuntimeError("disk on fire")

    w = _watcher(bus, _cfg(tmp_path), read=boom)
    w.loop_once()
    _drain(bus)
    assert w.published == 0 and rec.health[-1].status == "degraded"


def test_watcher_thread_runs_and_stops(tmp_path, bus):
    rec = _Rec(bus)
    bus.start()
    w = _watcher(bus, _cfg(tmp_path), interval_s=0.01)
    w.start()
    try:
        for _ in range(200):
            if w.published:
                break
            threading.Event().wait(0.01)
    finally:
        w.stop()
        bus.stop()
    assert w.published == 1 and rec.events and rec.events[0].values["FieldOfView"] == "87"


def test_reading_a_config_file_leaves_the_game_free_to_move_or_delete_it(tmp_path):
    """Review 8: our read opens the game's file sharing read, write AND delete, so the game can rename
    the file away or delete it while we hold it (Python's own open would block both). Replacing a file
    that anybody holds open is refused by Windows whatever the reader shares - which is why the handle
    lives only for the read itself. A missing file is an OSError like before."""
    import sys

    from deadbymapper.gamelink import game_config as gc

    ini = tmp_path / "GameUserSettings.ini"
    ini.write_bytes(b"[/Script/DeadByDaylight.DBDGameUserSettings]\nFieldOfView=87\n")
    assert gc.read_bytes_shared(ini).endswith(b"FieldOfView=87\n")
    assert gc.read_ini(ini).find("FieldOfView")
    with pytest.raises(OSError):
        gc.read_bytes_shared(tmp_path / "missing.ini")
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]  # fmt: skip
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        def held(path, share):
            h = k32.CreateFileW(str(path), 0x80000000, share, None, 3, 0, None)
            assert h not in (None, wintypes.HANDLE(-1).value)
            return h

        ours = held(ini, 0x7)  # the way read_bytes_shared opens
        try:
            away = tmp_path / "GameUserSettings.old"
            ini.rename(away)  # the game moves its file away while we hold it
            away.unlink()  # ... and deletes it
        finally:
            k32.CloseHandle(ours)
        # the contrast: without delete sharing (Python's open) the same rename is refused
        ini.write_bytes(b"[x]\nFieldOfView=103\n")
        theirs = held(ini, 0x3)
        try:
            with pytest.raises(PermissionError):
                ini.rename(tmp_path / "GameUserSettings.old2")
        finally:
            k32.CloseHandle(theirs)
        assert gc.read_bytes_shared(ini).endswith(b"FieldOfView=103\n")
