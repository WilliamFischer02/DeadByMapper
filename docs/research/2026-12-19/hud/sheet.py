# ruff: noqa
# Research script of lane m22/hud (2026-12-19), from lane m21/hud (docs/research/2026-12-18/hud/). NOT app code.
"""Contact-sheet helpers (scratch only, deleted at the end). Crops are the portrait discs (left of the name column)."""

from __future__ import annotations

import cv2
import numpy as np

import common

_cache: dict = {}


def trial_crops(name: str):
    if name not in _cache:
        if len(_cache) > 6:
            _cache.clear()
        d = np.load(common.OUT / "crops" / f"{name}.npz")
        _cache[name] = (d["ts"], [d[f"slot{s}"] for s in range(4)])
    return _cache[name]


def tile(crop: np.ndarray, size: int = 96) -> np.ndarray:
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)


def column(name: str, t_ns: int, size: int = 96, slots=(0, 1, 2, 3)) -> np.ndarray:
    """The four portraits (stacked) of the read nearest to ``t_ns``."""
    ts, crops = trial_crops(name)
    i = int(np.argmin(np.abs(ts - t_ns)))
    return np.vstack([tile(crops[s][i], size) for s in slots])


def label(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.zeros((18, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def grid(tiles: list[np.ndarray], per_row: int, pad: int = 6) -> np.ndarray:
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    rows = []
    for r in range(0, len(tiles), per_row):
        row = []
        for t in tiles[r : r + per_row]:
            c = np.full((h + pad, w + pad, 3), 40, np.uint8)
            c[: t.shape[0], : t.shape[1]] = t
            row.append(c)
        while len(row) < per_row:
            row.append(np.full((h + pad, w + pad, 3), 40, np.uint8))
        rows.append(np.hstack(row))
    return np.vstack(rows)
