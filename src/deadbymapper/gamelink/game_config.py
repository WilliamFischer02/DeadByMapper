"""Reads DBD's Unreal Engine .ini files (read-only) for settings that matter to us.

UE ini quirks handled: section headers like ``[/Script/Engine.InputSettings]``, duplicate keys,
array prefixes (``+Key=``, ``-Key=``, ``.Key=``, ``!Key=``), case-insensitive keys, BOMs.
We search by pattern rather than hard-coding key names, because DBD's exact keys are not
documented and change across patches (community posts mention e.g. ``KillerMouseSensitivity``
in GameUserSettings.ini and axis ``Scale=`` values in Input.ini).
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.paths import dbd_config_dirs

_SECTION = re.compile(r"^\s*\[(?P<name>[^\]]+)\]\s*$")
_KV = re.compile(r"^\s*(?P<prefix>[+\-.!]?)(?P<key>[^=;#]+?)\s*=\s*(?P<val>.*?)\s*$")


@dataclass
class IniFile:
    path: Path | None
    sections: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    def get(self, section: str, key: str) -> str | None:
        vals = self.sections.get(section.lower(), {}).get(key.lower())
        return vals[-1] if vals else None

    def find(self, key_pattern: str) -> list[tuple[str, str, str]]:
        rx = re.compile(key_pattern, re.IGNORECASE)
        out = []
        for sec, kv in self.sections.items():
            for k, vals in kv.items():
                if rx.search(k):
                    out.extend((sec, k, v) for v in vals)
        return out


def parse_ini(text: str, path: Path | None = None) -> IniFile:
    ini = IniFile(path)
    current = ini.sections.setdefault("", {})
    for raw in text.lstrip("﻿").splitlines():
        line = raw.strip()
        if not line or line[0] in ";#":
            continue
        m = _SECTION.match(line)
        if m:
            current = ini.sections.setdefault(m.group("name").strip().lower(), {})
            continue
        kv = _KV.match(line)
        if kv:
            current.setdefault(kv.group("key").strip().lower(), []).append(kv.group("val"))
    return ini


MAX_INI_BYTES = 4 * 1024 * 1024  # a config file is a few kB; never slurp something else


def read_bytes_shared(path: Path, offset: int = 0, limit: int = MAX_INI_BYTES) -> bytes:
    """Read a file the GAME owns without getting in its way: opened for reading only, sharing read, write
    AND delete. Python's own ``open`` on Windows shares read and write but not delete, which would stop
    the game from renaming or deleting its own file during our read (review 8). Windows refuses to
    REPLACE a file anybody holds open, whatever the reader shares - so the handle lives only for this
    one read (well under a millisecond) and the watcher reads only after a change has held still.
    We never write, lock or keep the handle. ``offset`` / ``limit``: at most ``limit`` bytes from
    ``offset`` on (the log tail reads its new bytes this way)."""
    offset, limit = max(0, int(offset)), max(0, int(limit))
    if sys.platform != "win32":
        with path.open("rb") as f:
            f.seek(offset)
            return f.read(limit)
    import ctypes
    import msvcrt
    from ctypes import wintypes

    generic_read, open_existing = 0x80000000, 3
    share_all = 0x00000001 | 0x00000002 | 0x00000004  # FILE_SHARE_READ | WRITE | DELETE
    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                       wintypes.DWORD, wintypes.HANDLE]  # fmt: skip
    create.restype = wintypes.HANDLE
    handle = create(str(path), generic_read, share_all, None, open_existing, 0, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        err = ctypes.get_last_error()
        raise OSError(None, ctypes.FormatError(err).strip(), str(path), err)  # winerror -> the right subclass
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))  # the fd owns the handle
    except Exception:
        close = ctypes.WinDLL("kernel32").CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close(handle)  # never leave a handle on the game's file behind
        raise
    with os.fdopen(fd, "rb") as f:
        f.seek(offset)
        return f.read(limit)


def read_ini(path: Path) -> IniFile:
    data = read_bytes_shared(path)
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        text = data.decode("utf-16")
    else:
        text = data.decode("utf-8", errors="replace")
    return parse_ini(text, path)


@dataclass(frozen=True, slots=True)
class DbdDisplaySettings:
    resolution: tuple[int, int] | None
    fullscreen_mode: str | None  # "fullscreen" | "windowed_fullscreen" | "windowed"
    sensitivity_candidates: tuple[tuple[str, str, str], ...]  # (section, key, value) for the calibration UI
    source: Path | None


_FS_MODES = {"0": "fullscreen", "1": "windowed_fullscreen", "2": "windowed"}


def read_display_settings(config_dir: Path | None = None) -> DbdDisplaySettings:
    dirs = [config_dir] if config_dir else dbd_config_dirs()
    for d in dirs:
        gus = d / "GameUserSettings.ini"
        if not gus.exists():
            continue
        ini = read_ini(gus)
        rx = ini.find(r"^resolutionsizex$")
        ry = ini.find(r"^resolutionsizey$")
        res = (int(rx[-1][2]), int(ry[-1][2])) if rx and ry and rx[-1][2].isdigit() and ry[-1][2].isdigit() else None
        fs = ini.find(r"^fullscreenmode$")
        mode = _FS_MODES.get(fs[-1][2]) if fs else None
        sens = tuple(ini.find(r"sensitiv"))
        return DbdDisplaySettings(res, mode, sens, gus)
    return DbdDisplaySettings(None, None, (), None)


# Keys of GameUserSettings.ini that change what perception sees or hears. Read-only; nothing here
# identifies the player (login tokens and the like are deliberately not on the list). Kept for callers
# that want the short list; ``read_game_settings`` reads the full whitelist below.
PERCEPTION_KEYS = (
    "FieldOfView",
    "SurvivorMouseSensitivity",
    "KillerMouseSensitivity",
    "HudScaleFactor",
    "MenuScaleFactor",
    "SkillCheckScaleFactor",
    "LargeText",
    "HUDConstrainedAspectRatio",
    "ScreenRenderSize",
    "ResolutionSizeX",
    "ResolutionSizeY",
    "FullscreenMode",
    "FPSLimitMode",
    "TerrorRadiusVisualFeedback",
    "ColorBlindMode",
    "Language",
    "MainVolume",
    "MainVolumeOn",
    "UseHeadphones",
    "MuteOnFocusLost",
    "SurvivorInvertYAxisMouse",
    "HUDPlayerNamesVisibility",
    "Subtitles",
)


def read_perception_settings(config_dir: Path | None = None) -> dict[str, str]:
    """The game's own options that perception and the turn rate depend on (FOV, HUD scale, sensitivity,
    frame cap, the Input.ini smoothing flags, ...): ``read_game_settings(...).values`` - whitelisted keys
    only. Empty when no config folder is found."""
    return read_game_settings(config_dir).values


# --------------------------------------------------------------------------- parsed values
# ONE parser per setting that steers perception or a privacy mask. Each returns the value or None
# (unknown: absent, not a number, not finite, or outside the range the app accepts); the CALLER decides
# what unknown means (perception: the default with a health detail; a privacy mask: the widest mask).
HUD_SCALE_RANGE = (0.5, 1.5)  # HudScaleFactor / 100 (a 0 in the file gave every HUD region zero area)
HUD_SCALES_POSSIBLE = tuple(round(0.5 + 0.05 * n, 2) for n in range(21))  # the range in 5 % steps (masks)
FOV_RANGE_DEG = (60.0, 130.0)  # FieldOfView, horizontal degrees


def _number_in(settings: Any, key: str, lo: float, hi: float, scale: float = 1.0) -> float | None:
    try:
        raw = settings.get(key)
        if raw is None or str(raw).strip() == "":
            return None
        v = float(str(raw).strip().rstrip("fF")) * scale
    except (AttributeError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) and lo <= v <= hi else None


def hud_scale(settings: Any) -> float | None:
    """The game's HUD scale as a fraction (``HudScaleFactor`` / 100), or None when it is unknown."""
    return _number_in(settings, "HudScaleFactor", *HUD_SCALE_RANGE, scale=0.01)


def field_of_view(settings: Any) -> float | None:
    """The game's field of view in degrees (``FieldOfView``, measured to be HORIZONTAL), or None when unknown."""
    return _number_in(settings, "FieldOfView", *FOV_RANGE_DEG)


# --------------------------------------------------------------------------- the whitelist
# Every key that can change the camera's yaw per mouse count or the HUD geometry, and nothing else.
# STRICT: a key that is not listed here never leaves this module, whatever the files hold (the
# game's GameUserSettings.ini also carries login / client ids - they are never read into a result).
# Each key has a value kind; a value that does not parse as that kind is dropped too, so not even a
# listed key can carry a token. Names are matched case-insensitively in any section (DBD moves keys
# between sections across patches); the output uses the spelling below.
_NUM, _INT, _BOOL, _LANG = "num", "int", "bool", "lang"

GUS_KEYS: dict[str, str] = {
    # mouse / camera (the slider values, 0-100)
    "SurvivorMouseSensitivity": _NUM,
    "KillerMouseSensitivity": _NUM,
    "SurvivorCameraSensitivity": _NUM,
    "KillerCameraSensitivity": _NUM,
    "SurvivorControllerSensitivity": _NUM,
    "KillerControllerSensitivity": _NUM,
    "K44PillarMouseSensitivity": _NUM,
    "K44PillarControllerSensitivity": _NUM,
    "SurvivorInvertYAxisMouse": _BOOL,
    "KillerInvertYAxisMouse": _BOOL,
    "InvertY": _BOOL,
    "AimAssist": _BOOL,
    "ControlType": _INT,
    "UseAtlantaSurvivorQuickTurn": _BOOL,
    "UseAtlantaKillerQuickTurn": _BOOL,
    # field of view (the meaning of this key for the SURVIVOR camera is unverified: the game's FOV
    # slider, added in 7.5.0 with range 87-103, is described as a first-person killer option)
    "FieldOfView": _NUM,
    # frame rate
    "FPSLimitMode": _INT,
    "FrameRateLimit": _NUM,
    "bUseVSync": _BOOL,
    "bUseDynamicResolution": _BOOL,
    # resolution / window
    "ResolutionSizeX": _INT,
    "ResolutionSizeY": _INT,
    "DesiredScreenWidth": _INT,
    "DesiredScreenHeight": _INT,
    "FullscreenMode": _INT,
    "PreferredFullscreenMode": _INT,
    "LastConfirmedFullscreenMode": _INT,
    "ScreenRenderSize": _NUM,
    "sg.ResolutionQuality": _NUM,
    # HUD geometry and what it shows
    "HudScaleFactor": _NUM,
    "MenuScaleFactor": _NUM,
    "SkillCheckScaleFactor": _NUM,
    "HUDConstrainedAspectRatio": _BOOL,
    "LargeText": _BOOL,
    "Language": _LANG,
    "HUDPlayerNamesVisibility": _INT,
    "Subtitles": _BOOL,
    "ColorBlindMode": _INT,
    "TerrorRadiusVisualFeedback": _BOOL,
    # sound (what the loopback hears)
    "MainVolume": _NUM,
    "MainVolumeOn": _BOOL,
    "UseHeadphones": _BOOL,
    "MuteOnFocusLost": _BOOL,
}
# Input.ini, section [/Script/Engine.InputSettings] (absent on most PCs: then the game's shipped default
# applies, whatever it is - unknown to us, never invented).
INPUT_KEYS: dict[str, str] = {
    "bEnableMouseSmoothing": _BOOL,
    "bEnableFOVScaling": _BOOL,
    "FOVScale": _NUM,
    "bDisableMouseAcceleration": _BOOL,
    "bViewAccelerationEnabled": _BOOL,
}
# Engine.ini, section [SystemSettings]: console-variable overrides of the frame cap / vsync.
ENGINE_KEYS: dict[str, str] = {"t.MaxFPS": _NUM, "r.VSync": _BOOL}
# Mouse axis entries of Input.ini (+AxisConfig=(AxisKeyName="MouseX",AxisProperties=(...))): the engine
# multiplies every count by Sensitivity (default 0.07) and applies Exponent. Published as
# "MouseX.Sensitivity" etc. - numbers only.
_AXIS_RE = re.compile(r'AxisKeyName\s*=\s*"?(?P<axis>Mouse[XY])"?', re.IGNORECASE)
_AXIS_PROPS = ("Sensitivity", "Exponent", "DeadZone", "bInvert")

# Pseudo-keys (ours, not the game's): which file was found. "absent" = the game's default applies to
# every key of that file (unknown to us); "unreadable" = it exists but could not be read just now.
INI_STATE_KEYS = {"GameUserSettings.ini": "ini.GameUserSettings", "Input.ini": "ini.Input", "Engine.ini": "ini.Engine"}
WATCHED_FILES = tuple(INI_STATE_KEYS)

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)f?$")
_LANG_RE = re.compile(r"^[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{2,8})?$")


def clean_value(kind: str, raw: str) -> str | None:
    """The value as published, or None when it does not look like ``kind`` (then it is dropped)."""
    v = raw.strip().strip('"').strip()
    if kind in (_NUM, _INT):
        if not _NUM_RE.match(v):
            return None
        v = v.rstrip("fF")
        if kind == _INT:
            try:
                return str(int(float(v)))
            except ValueError:
                return None
        return v
    if kind == _BOOL:
        low = v.lower()
        if low in ("true", "1", "yes", "on"):
            return "True"
        if low in ("false", "0", "no", "off"):
            return "False"
        return None
    if kind == _LANG:
        return v if _LANG_RE.match(v) else None
    return None


def pick_whitelisted(ini: IniFile, keys: dict[str, str], sections: tuple[str, ...] = ()) -> dict[str, str]:
    """Whitelisted keys of one ini (last occurrence wins, as in UE). ``sections`` limits the search
    (lower-case names); empty = any section."""
    out: dict[str, str] = {}
    lower = {k.lower(): (k, kind) for k, kind in keys.items()}
    for sec, kv in ini.sections.items():
        if sections and sec not in sections:
            continue
        for k, vals in kv.items():
            hit = lower.get(k)
            if hit is None or not vals:
                continue
            got = clean_value(hit[1], vals[-1])
            if got is not None:
                out[hit[0]] = got
    return out


def mouse_axis_values(ini: IniFile) -> dict[str, str]:
    """MouseX / MouseY axis properties from Input.ini's AxisConfig lines - numbers only."""
    out: dict[str, str] = {}
    for line in ini.sections.get("/script/engine.inputsettings", {}).get("axisconfig", []):
        m = _AXIS_RE.search(line)
        if not m:
            continue
        axis = "Mouse" + m.group("axis")[-1].upper()
        for prop in _AXIS_PROPS:
            pm = re.search(rf"\b{prop}\s*=\s*([^,()]+)", line, re.IGNORECASE)
            if not pm:
                continue
            got = clean_value(_BOOL if prop.startswith("b") else _NUM, pm.group(1))
            if got is not None:
                out[f"{axis}.{prop}"] = got
    return out


@dataclass(frozen=True, slots=True)
class GameSettingsRead:
    """What the game's config files say right now. ``values``: whitelisted keys plus the ``ini.*`` file
    states; ``source``: the files that were read (for ``GameSettingsObserved.source``); ``stamps``:
    (mtime_ns, size) per watched file, None when absent; ``errors``: files that exist but failed."""

    values: dict[str, str]
    source: str
    config_dir: Path | None
    stamps: dict[str, tuple[int, int] | None]
    errors: tuple[str, ...] = ()


def file_stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def pick_config_dir(config_dir: Path | None = None) -> Path | None:
    """The folder whose GameUserSettings.ini is the game's (UE5 WindowsClient, older WindowsNoEditor,
    Game Pass WinGDK - the first that has the file)."""
    if config_dir is not None:
        return config_dir
    for d in dbd_config_dirs():
        if (d / "GameUserSettings.ini").exists():
            return d
    return None


def read_game_settings(
    config_dir: Path | None = None, *, reader: Callable[[Path], IniFile] = read_ini
) -> GameSettingsRead:
    """Read GameUserSettings.ini, Input.ini and Engine.ini of the game's config folder (shared read:
    ``read_bytes_shared``, held only for the read - the game's files are never written, locked or renamed). Never raises
    for a missing / locked / undecodable file: it is reported in ``ini.*`` and ``errors``."""
    d = pick_config_dir(config_dir)
    values: dict[str, str] = {}
    stamps: dict[str, tuple[int, int] | None] = dict.fromkeys(WATCHED_FILES)
    if d is None:
        return GameSettingsRead({}, "", None, stamps)
    read_ok: list[str] = []
    errors: list[str] = []
    for name in WATCHED_FILES:
        path = d / name
        stamps[name] = file_stamp(path)
        if stamps[name] is None:
            values[INI_STATE_KEYS[name]] = "absent"
            continue
        try:
            ini = reader(path)
        except (OSError, UnicodeError, ValueError):
            values[INI_STATE_KEYS[name]] = "unreadable"
            errors.append(name)
            continue
        values[INI_STATE_KEYS[name]] = "present"
        read_ok.append(name)
        if name == "GameUserSettings.ini":
            values.update(pick_whitelisted(ini, GUS_KEYS))
        elif name == "Input.ini":
            values.update(pick_whitelisted(ini, INPUT_KEYS, ("/script/engine.inputsettings",)))
            values.update(mouse_axis_values(ini))
        else:
            values.update(pick_whitelisted(ini, ENGINE_KEYS, ("systemsettings",)))
    return GameSettingsRead(values, ", ".join(read_ok), d, stamps, tuple(errors))
