"""tools/corner_fit.py - the offline corner fit, on synthetic trials only (no game data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import corner_fit as cf  # noqa: E402


def _run(poly, rng, **kw):  # type: ignore[no-untyped-def]
    trial, truth = cf.synthetic_trial(poly, rng, **kw)
    return cf.fit(poly, np.array(trial["track"]), trial["presses"]), truth


def test_asymmetric_outline_gives_a_true_track() -> None:
    rng = np.random.default_rng(1)
    for _ in range(8):
        r, truth = _run(cf.L_SHAPE, rng, n_press=4)
        assert r.status == "unique"
        assert cf.track_error(r, truth) < 3.0


def test_one_false_press_is_called_not_a_corner() -> None:
    rng = np.random.default_rng(2)
    r, truth = _run(cf.L_SHAPE, rng, n_press=4, false_press=True)
    assert r.status == "unique"
    assert -1 in r.candidates[0].assignment
    assert cf.track_error(r, truth) < 3.0


def test_square_stays_ambiguous() -> None:
    rng = np.random.default_rng(3)
    r, _ = _run(cf.SQUARE, rng, n_press=4)
    assert r.status == "ambiguous"
    assert r.track is None


def test_never_unique_and_wrong_with_hard_dead_reckoning() -> None:
    rng = np.random.default_rng(4)
    for n_press in (2, 3, 4):
        for _ in range(6):
            r, truth = _run(cf.L_SHAPE, rng, n_press=n_press, heading_jump_deg=15.0, scale_err=0.08)
            if r.status == "unique":
                assert cf.track_error(r, truth) < 4.0


def test_real_outline_runs() -> None:
    poly = json.loads((ROOT / "data" / "maps" / "coldwind_farm" / "thompson_house.json").read_text(encoding="utf-8"))[
        "bounds_polygon_m"
    ]
    rng = np.random.default_rng(5)
    r, truth = _run(poly, rng, n_press=4)
    assert r.status in ("unique", "ambiguous")
    if r.status == "unique":
        assert cf.track_error(r, truth) < 3.0


def test_too_few_presses() -> None:
    r = cf.fit(cf.L_SHAPE, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), [0.5])
    assert r.status == "too few presses"
