"""The pane's own settings and keys: see-through range, when and as what it shows, map detail switches, the key
strip (docs/UI_DESIGN.md "When and as what", "Your keys answer at once")."""

from __future__ import annotations

import math
from typing import Any

# Pane see-through range. Below 40 % the header text loses contrast over bright scenes (QA composites
# over real game frames); 100 % is the old solid card.
PANE_OPACITY_MIN = 0.4
PANE_OPACITY_MAX = 1.0

# When the pane is shown (settings.ui.pane_mode) and how (settings.ui.pane_window).
PANE_MODES = ("auto", "on", "off")
PANE_WINDOWS = ("overlay", "window")
# Map detail (settings.ui.map_callouts / map_tiles): which callout labels the map carries.
MAP_CALLOUTS = ("clock", "zones", "off")
AUTO_PANE_MODES = frozenset({"loading", "match", "review"})  # "auto": loading screen -> scoreboard


# The pane's key strip (lowest row): one cell per app key that has a glyph (MarkGlyph). There is no pallet
# key - pallets are noticed by themselves.
PANE_KEY_KINDS = ("floor_change", "minimap", "note", "generator", "exit_gate")


def pane_keys(hotkeys: dict[int, str]) -> list[dict[str, str]]:
    """The live keymap's own keys as strip cells, in key order: a rebound key moves, a removed one goes."""
    from ...input.keymap import VK_NAME

    return [
        {"key": VK_NAME.get(vk, f"0x{vk:02X}"), "kind": kind}
        for vk, kind in sorted(hotkeys.items())
        if kind in PANE_KEY_KINDS
    ]


def clamp_opacity(v: float) -> float:
    if not math.isfinite(v):
        return PANE_OPACITY_MAX
    return round(min(max(float(v), PANE_OPACITY_MIN), PANE_OPACITY_MAX), 2)


def norm_pane_mode(v: Any) -> str:
    return v if v in PANE_MODES else "auto"


def norm_pane_window(v: Any) -> str:
    return v if v in PANE_WINDOWS else "overlay"


def norm_map_callouts(v: Any) -> str:
    return v if v in MAP_CALLOUTS else "clock"


MAP_VIEWS = ("2d", "3d")


def norm_map_view(v: Any) -> str:
    return v if v in MAP_VIEWS else "3d"


def pane_visible(pane_mode: str, mode: str, *, dismissed: bool = False) -> bool:
    """Is the minimap pane shown? "on"/"off" are the player's word; "auto" follows the trial."""
    if pane_mode == "on":
        return True
    if pane_mode == "off":
        return False
    return mode in AUTO_PANE_MODES and not dismissed
