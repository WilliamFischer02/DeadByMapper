"""Status icons of the HUD portrait column, DRAWN in code (no game art in the repo).

Shapes follow the boxes measured on the owner's recordings (m21/hud, docs/research/2026-12-18/hud.md):
fractions of the portrait crop (49 px at 1280x720). Both the v6 reader (``legacy=True``) and the m21
reader name these drawings the same, so tests that only need "a hooked icon" work with either.

    hooked   white hook with a barb, a ring at the top and red blood    aspect 0.82 fill 0.26 top 0.35
    carried  a bent figure (a bar on two legs, one arm)                 aspect 1.06 fill 0.39 top 0.39
    downed   a crawling figure, long and low                            aspect 3.0  fill 0.34 top 0.57
    dead     a skull (cranium with eye holes, teeth) and a red streak   aspect 0.63 fill 0.44 top 0.29
    escaped  a door frame with a running figure, no red                 aspect 0.63 fill 0.26 top 0.27
(union of the light strokes in the 1280x720 crop, ``hud_reader.glyph_shape``). The v6 reader takes the escape door
for "hooked" and the carried figure under the progress pie's edge (``pie_edge=True``) for "hooked" too; with the own
ring (``own_ring``) it reads every icon as a face.
"""

from __future__ import annotations

import cv2
import numpy as np

WHITE = (235, 235, 235)
RED = (0, 0, 220)


def hooked(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.circle(img, (cx - 3, cy + 9), 5, RED, -1)  # blood
    cv2.line(img, (cx + 3, cy - 4), (cx + 3, cy + 7), WHITE, 2)  # shank
    cv2.ellipse(img, (cx - 2, cy + 7), (5, 5), 0, 0, 180, WHITE, 2)  # bend
    cv2.line(img, (cx - 7, cy + 7), (cx - 9, cy + 3), WHITE, 2)  # barb
    cv2.circle(img, (cx + 5, cy - 6), 2, WHITE, 1)  # ring


def carried(img: np.ndarray, cx: int, cy: int, *, pie_edge: bool = False) -> None:
    cv2.rectangle(img, (cx - 9, cy - 6), (cx + 8, cy - 4), WHITE, -1)  # back
    cv2.rectangle(img, (cx - 9, cy - 3), (cx - 8, cy + 10), WHITE, -1)  # legs
    cv2.rectangle(img, (cx + 7, cy - 3), (cx + 8, cy + 10), WHITE, -1)
    cv2.line(img, (cx + 2, cy - 3), (cx + 2, cy + 6), WHITE, 1)  # arm
    if pie_edge:
        # the progress pie drawn over the icon: its white radial edge at 12 o'clock touches the figure
        cv2.line(img, (cx, cy - 22), (cx, cy - 6), WHITE, 1)


def downed(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.circle(img, (cx - 4, cy + 6), 4, RED, -1)
    cv2.line(img, (cx - 11, cy + 9), (cx + 14, cy + 9), WHITE, 2)  # body
    cv2.circle(img, (cx - 12, cy + 6), 2, WHITE, -1)  # head
    cv2.line(img, (cx - 9, cy + 9), (cx - 14, cy + 12), WHITE, 1)  # arm
    cv2.line(img, (cx + 4, cy + 9), (cx + 9, cy + 4), WHITE, 1)  # leg
    cv2.line(img, (cx + 9, cy + 4), (cx + 12, cy + 3), WHITE, 1)


def dead(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.line(img, (cx - 12, cy - 12), (cx - 6, cy + 10), RED, 3)  # streak
    cv2.ellipse(img, (cx, cy - 3), (8, 9), 0, 0, 360, WHITE, -1)  # cranium
    for dx in (-4, 4):
        cv2.circle(img, (cx + dx, cy - 2), 3, (20, 20, 20), -1)  # eyes
    cv2.line(img, (cx, cy + 2), (cx, cy + 4), (20, 20, 20), 2)  # nose
    for dx in (-4, 0, 4):
        cv2.line(img, (cx + dx, cy + 8), (cx + dx, cy + 15), WHITE, 1)  # teeth
    cv2.line(img, (cx - 4, cy + 15), (cx + 4, cy + 15), WHITE, 1)


def escaped(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.rectangle(img, (cx - 8, cy - 12), (cx + 8, cy + 14), WHITE, 1)  # door frame
    cv2.circle(img, (cx + 1, cy - 5), 2, WHITE, -1)  # runner
    cv2.line(img, (cx, cy - 3), (cx - 2, cy + 4), WHITE, 1)
    cv2.line(img, (cx - 2, cy + 4), (cx - 5, cy + 10), WHITE, 1)
    cv2.line(img, (cx - 2, cy + 4), (cx + 3, cy + 9), WHITE, 1)
    cv2.line(img, (cx, cy - 1), (cx + 4, cy + 1), WHITE, 1)


def own_ring(img: np.ndarray, cx: int, cy: int) -> None:
    """The orange / red ring drawn around the player's OWN portrait: skin-coloured pixels around any icon."""
    cv2.circle(img, (cx, cy), 22, (90, 140, 210), 3)


ICONS = {"hooked": hooked, "carried": carried, "downed": downed, "dead": dead, "escaped": escaped}
