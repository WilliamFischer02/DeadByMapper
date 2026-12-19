"""The Live page's game link and sensor chips: one chip per sensor with a human-readable reason."""

from __future__ import annotations

from typing import Any

# Sensor chips in reading order (left to right, top to bottom on the dashboard). Keys are the
# ``Service.name`` strings. "Demo" only appears in demo mode; "Map data" is always appended last.
CHIP_LABELS: list[tuple[str, str]] = [
    ("gamelink.process", "Process"),
    ("gamelink.window", "Window"),
    ("gamelink.log", "Log"),
    ("input.raw", "Input"),
    ("capture.wgc", "Capture"),
    ("audio.heartbeat", "Audio"),
    ("demo", "Demo"),
    ("ticker", "Clock"),
]
# Internal plumbing: no chip while healthy, a chip only when it fails (the user can do nothing about it
# otherwise, and a healthy clock is noise).
QUIET_UNLESS_FAILING = frozenset({"ticker"})
# Sensors that are switched off BY DESIGN on some installs: no tile at all while "disabled" (the game
# encrypts its log, so the log sensor stands down and the screen is read instead).
HIDDEN_WHEN_DISABLED = frozenset({"gamelink.log"})
# Plain-language detail for services that report "ok" without one.
OK_DETAIL = {
    "gamelink.log": "Following the game log",
    "input.raw": "Keyboard + mouse, read-only",
    "capture.wgc": "Capturing the game window",
    "audio.heartbeat": "Listening for the heartbeat",
    "demo": "Simulated survivor on the Test Arena",
    "ticker": "Running",
}
MAP_STATUS_DETAIL = {
    "synthetic": "test layout",
    "verified": "verified layout",
    "partial": "partial layout",
    "stub": "no layout yet",
}


# Player-facing words for ids that come from the game link (never show raw ids).
PLATFORM_LABEL = {"steam": "Steam", "epic": "Epic Games", "msstore": "Microsoft Store", "simulated": "Simulated"}
DISPLAY_LABEL = {
    "fullscreen": "Exclusive fullscreen",
    "windowed_fullscreen": "Windowed fullscreen",
    "windowed": "Windowed",
}


def link_view(snap: Any) -> dict[str, Any]:
    w = snap.window
    return {
        "running": snap.game_running,
        "platform": snap.platform or "",
        "platformLabel": PLATFORM_LABEL.get(snap.platform or "", ""),
        "mode": snap.mode,
        "resolution": f"{w[2]}×{w[3]}" if w else "",
        "display": snap.display_mode,
        "displayLabel": DISPLAY_LABEL.get(snap.display_mode, ""),
        "version": snap.version,
        "build": getattr(snap, "build", ""),  # the exe's commit ("" from source)
    }


def chips_view(snap: Any) -> list[dict[str, str]]:
    """One chip per sensor with a human-readable reason, so a failure is visible at a glance."""
    out = []
    demo = snap.mode == "demo"
    for key, label in CHIP_LABELS:
        if key == "demo" and not demo:
            continue
        if key in snap.health:
            status, detail = snap.health[key]
            if key in QUIET_UNLESS_FAILING and status in ("ok", "disabled"):
                continue
            if key in HIDDEN_WHEN_DISABLED and status == "disabled":
                continue  # by design, not a fault: no tile (the dashboard stays calm)
            detail = detail or default_detail(key, status, snap)
        elif key in QUIET_UNLESS_FAILING:
            continue
        else:
            status, detail = "off", "Not used in demo mode" if demo else "Not started"
        out.append({"key": key, "label": label, "status": status, "detail": detail})
    mp = snap.match.map
    if mp is None:
        status, detail = "off", "No map picked yet"
    else:
        status = "ok" if mp.status in ("verified", "synthetic") else "degraded"
        # the status first: the chip is narrow (205 px at 1024) and "no layout yet" after a long name was elided away
        word = MAP_STATUS_DETAIL.get(mp.status, mp.status)
        detail = f"{word[:1].upper()}{word[1:]} · {mp.name}"
    out.append({"key": "map", "label": "Map data", "status": status, "detail": detail})
    return out


def default_detail(key: str, status: str, snap: Any) -> str:
    if status == "down":
        return "Stopped"
    if status == "degraded":
        return "Degraded"
    if status == "disabled":
        return "Disabled"
    if key == "gamelink.process":
        if not snap.game_running:
            return "Game not running"
        platform = PLATFORM_LABEL.get(snap.platform or "", "")
        return f"Game running · {platform}" if platform else "Game running"
    if key == "gamelink.window":
        w = snap.window
        if not w:
            return "No game window yet"
        mode = DISPLAY_LABEL.get(snap.display_mode, "")
        return f"{w[2]}×{w[3]} · {mode}" if mode else f"{w[2]}×{w[3]}"
    return OK_DETAIL.get(key, "Running")
