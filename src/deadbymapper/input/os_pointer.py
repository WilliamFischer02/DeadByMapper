"""This PC's own pointer settings (Windows "mouse pointer speed" 1-20, "enhance pointer precision").

Read-only, from the operating system (``SystemParametersInfoW``) - never the game, never written.
EVIDENCE ONLY: the value goes into a session's meta (``os_pointer``) and is used by nothing. Why it is
recorded: the turn rate learned on the owner's laptop (0.132 deg/count) is 22 % above the desktop's
(0.109) at the same in-game slider, and nobody knows why. The app counts RAW mouse counts, which the
pointer speed does not touch - but if the game turned by the cursor's movement instead, deg per raw count
would follow this setting.
ANSWERED the same evening by the owner: the desktop is at 10 / 20 (x1.0), the laptop at 8 / 20 (x0.75).
A game following the cursor would turn LESS per raw count on the laptop; it turns 22 % more. So the
pointer speed is not the cause (and the mice differ: 1100 dpi on the desktop - which raw counts do not
care about either). The value stays in the meta as a cheap record; no code may scale anything by it.
"""

from __future__ import annotations

import sys

# Windows' documented multipliers for the 1-20 pointer speed (without "enhance pointer precision")
SPEED_FACTOR: dict[int, float] = {
    1: 1 / 32, 2: 1 / 16, 3: 1 / 8, 4: 1 / 4, 5: 3 / 8, 6: 1 / 2, 7: 5 / 8, 8: 3 / 4, 9: 7 / 8, 10: 1.0,
    11: 1.25, 12: 1.5, 13: 1.75, 14: 2.0, 15: 2.25, 16: 2.5, 17: 2.75, 18: 3.0, 19: 3.25, 20: 3.5,
}  # fmt: skip
_SPI_GETMOUSE = 0x0003
_SPI_GETMOUSESPEED = 0x0070


def read_pointer_settings() -> dict[str, str]:
    """{"speed": "8", "enhance_precision": "off"} - empty off Windows or when the system does not answer."""
    if sys.platform != "win32":
        return {}
    try:
        import ctypes

        user32 = ctypes.windll.user32
        speed = ctypes.c_int(0)
        if not user32.SystemParametersInfoW(_SPI_GETMOUSESPEED, 0, ctypes.byref(speed), 0):
            return {}
        out = {"speed": str(int(speed.value))}
        accel = (ctypes.c_int * 3)()
        if user32.SystemParametersInfoW(_SPI_GETMOUSE, 0, accel, 0):
            out["enhance_precision"] = "on" if accel[2] else "off"
        return out
    except Exception:  # a locked-down session, a missing API: no value is fine
        return {}
