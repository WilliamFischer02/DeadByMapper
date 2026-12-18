# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Shared helpers for the detector lane (scratch only)."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import json  # noqa: E402
import subprocess  # noqa: E402
import zipfile  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(2)
D = Path(__file__).resolve().parents[1]
DATA = D / "data"
CLASSES = ["generator", "hook", "pallet", "window", "locker", "exit_gate", "chest", "totem"]


def game_running() -> bool:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout.lower()
    return "deadbydaylight-win64" in out


def below_normal() -> None:
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def index() -> list[dict]:
    return json.loads((D / "index.json").read_text())


@lru_cache(maxsize=8)
def _zip(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def load(pid: str) -> np.ndarray:
    sess, file, name = pid.split("/")
    z = _zip(str(DATA / "trial_pictures" / sess / file))
    return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)


def content_box(w: int, h: int) -> tuple[int, int, int, int]:
    """The game's own 16:9 picture inside the frame (16:10 frames carry black bars top and bottom)."""
    ch = round(w * 9 / 16)
    y0 = max(0, (h - ch) // 2)
    return 0, y0, w, y0 + min(h, ch)


OWN_CHARACTER = (0.40, 0.35, 0.60, 1.00)  # same numbers as learners/object_sightings.py
HUD = ((0.00, 0.28, 0.26, 1.00), (0.80, 0.78, 1.00, 1.00), (0.00, 0.00, 0.30, 0.12))
INSIDE = 0.7


def ignore_rects(w: int, h: int) -> list[tuple[float, float, float, float]]:
    """Pixel rects (x0, y0, x1, y1): the own character and the HUD corners (EYE-placed on the peek sheets)."""
    x0, y0, x1, y1 = content_box(w, h)
    cw, ch = x1 - x0, y1 - y0
    return [(x0 + a * cw, y0 + b * ch, x0 + c * cw, y0 + d * ch) for a, b, c, d in (OWN_CHARACTER, *HUD)]


def furniture(box, w: int, h: int) -> bool:
    """A box lying mostly (INSIDE) within the own character or a HUD rect."""
    x0, y0, x1, y1 = box[:4]
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    for rx0, ry0, rx1, ry1 in ignore_rects(w, h):
        ix, iy = max(0.0, min(x1, rx1) - max(x0, rx0)), max(0.0, min(y1, ry1) - max(y0, ry0))
        if ix * iy / area >= INSIDE:
            return True
    return False
