"""The OLD drawn portrait glyphs (the drawings tests/test_perception_portraits.py and tests/test_perception_live.py had
at commit 9212a62, before lane m21/hud), plus the deterministic scenes and tracker script that pin the v6 reader
(``legacy=True``) bit for bit in tests/test_hud_legacy_pin.py. No game art: everything is drawn in code.

Do not change anything here without regenerating the pinned values from the code at 9212a62 (see that test's
docstring): the scenes ARE the pin.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import cv2
import numpy as np

import hud_icons  # tests/hud_icons.py (pytest puts tests/ on the path)

W, H = 1280, 720
HALF = 500_000_000  # the pipeline reads the portraits at 2 Hz
WHITE = (235, 235, 235)
SLOT_X = 0.0688  # = hud_reader.SLOT_X / SLOT_YS at 9212a62 and today; fixed here so the scenes never move
SLOT_YS = (0.4194, 0.5014, 0.5833, 0.6653)


def centre(slot: int) -> tuple[int, int]:
    return round(SLOT_X * W), round(SLOT_YS[slot] * H)


def old_glyph(img: np.ndarray, cx: int, cy: int, state: str, white: tuple[int, int, int] = WHITE) -> None:
    """The glyphs as drawn before m21 (a bar, a disc, a hook line, a skull disc)."""
    if state == "downed":
        cv2.rectangle(img, (cx - 14, cy - 3), (cx + 14, cy + 4), white, -1)
    elif state == "carried":
        cv2.circle(img, (cx, cy), 8, white, -1)
    elif state == "hooked":
        cv2.line(img, (cx, cy - 14), (cx, cy + 9), white, 2)
        cv2.ellipse(img, (cx - 5, cy + 9), (5, 4), 0, 0, 180, white, 1)
    elif state == "dead":
        cv2.circle(img, (cx, cy), 9, white, -1)
        cv2.circle(img, (cx - 3, cy - 2), 2, (20, 20, 20), -1)
        cv2.circle(img, (cx + 3, cy - 2), 2, (20, 20, 20), -1)


def noise(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(25, 90, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def warm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = np.clip(np.array([90, 140, 200], np.int32) + rng.integers(0, 30, (H // 8, W // 8, 3)), 0, 255)
    return cv2.resize(small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)


def face(img: np.ndarray, slot: int, *, injured: bool = False) -> None:
    cx, cy = centre(slot)
    cv2.circle(img, (cx, cy), 26, (20, 20, 20), -1)
    cv2.ellipse(img, (cx, cy + 2), (12, 15), 0, 0, 360, (120, 160, 210), -1)
    for dx in (-5, 5):
        cv2.circle(img, (cx + dx, cy - 2), 2, (40, 50, 70), -1)
    cv2.line(img, (cx - 4, cy + 8), (cx + 4, cy + 8), (60, 70, 110), 1)
    if injured:
        for d in (-6, 0, 6):
            cv2.line(img, (cx - 12 + d, cy + 12), (cx + 8 + d, cy - 12), (0, 0, 230), 2)


def _icon(kind: str, state: str) -> Callable[[np.ndarray, int, int], None]:
    if kind == "old":
        return lambda img, cx, cy: old_glyph(img, cx, cy, state)
    if kind == "pie":
        return lambda img, cx, cy: hud_icons.carried(img, cx, cy, pie_edge=True)
    if kind == "ring":

        def ringed(img: np.ndarray, cx: int, cy: int) -> None:
            hud_icons.own_ring(img, cx, cy)
            hud_icons.ICONS[state](img, cx, cy)

        return ringed
    return hud_icons.ICONS[state]


OLD_STATES = ("downed", "carried", "hooked", "dead")
ICON_STATES = ("hooked", "carried", "downed", "dead", "escaped")


def scenes() -> Iterator[tuple[str, np.ndarray, int]]:
    """(name, 1280x720 frame, slot) for single crops: old glyphs and m21 icons over noise and a warm wall, faces."""
    for bg_name, bg in (("noise", noise), ("warm", warm)):
        for slot in (0, 1, 3):
            seed = 10 * slot + (1 if bg_name == "noise" else 2)
            for kind, states in (("old", OLD_STATES), ("icon", ICON_STATES), ("ring", ("hooked", "carried"))):
                for st in states:
                    img = bg(seed)
                    _icon(kind, st)(img, *centre(slot))
                    yield f"{bg_name}/{kind}/{st}/slot{slot}", img, slot
            img = bg(seed)
            hud_icons.carried(img, *centre(slot), pie_edge=True)
            yield f"{bg_name}/pie/carried/slot{slot}", img, slot
            for inj in (False, True):
                img = bg(seed)
                face(img, slot, injured=inj)
                yield f"{bg_name}/face/{'injured' if inj else 'healthy'}/slot{slot}", img, slot
            yield f"{bg_name}/empty/slot{slot}", bg(seed), slot


# The tracker script: per step, what slot 0 (own) and slot 1 show; slots 2 and 3 keep a face. Reads every 0.5 s.
# Built to pass through the paths the m21 change touched: the own hook after a missed carry, carried -> hooked,
# a hook after a down without a carry, the escape door, the skull, a re-hook and the hook limit.
SCRIPT: tuple[tuple[str, str, int], ...] = (
    ("face", "face", 10),
    ("face:inj", "old:downed", 4),
    ("face:inj", "old:carried", 4),
    ("face:inj", "old:hooked", 6),
    ("old:downed", "face:inj", 6),
    ("ring:hooked", "icon:downed", 8),
    ("ring:hooked", "pie:carried", 6),
    ("face:inj", "icon:hooked", 8),
    ("old:carried", "face", 4),
    ("old:hooked", "icon:downed", 4),
    ("old:hooked", "icon:hooked", 6),
    ("face", "face:inj", 50),
    ("icon:downed", "old:downed", 4),
    ("icon:carried", "old:carried", 4),
    ("icon:hooked", "old:hooked", 8),
    ("face:inj", "icon:escaped", 6),
    ("face:inj", "face", 4),
    ("face", "icon:carried", 4),
    ("face", "old:hooked", 6),
    ("face", "old:dead", 8),
    ("face", "icon:dead", 4),
    ("old:dead", "empty", 6),
)


def _draw(img: np.ndarray, slot: int, what: str) -> None:
    if what == "empty":
        return
    if what.startswith("face"):
        face(img, slot, injured=what.endswith(":inj"))
        return
    kind, st = what.split(":")
    _icon(kind, st)(img, *centre(slot))


def tracker_frames() -> Iterator[tuple[int, np.ndarray]]:
    """(ts_ns, frame) of the tracker script."""
    i = 0
    for own, mate, n in SCRIPT:
        for _ in range(n):
            img = noise(500 + i % 7)
            _draw(img, 0, own)
            _draw(img, 1, mate)
            face(img, 2)
            face(img, 3, injured=True)
            yield i * HALF, img
            i += 1
