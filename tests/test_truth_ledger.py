"""The truth ledger (localization/truth_ledger.py): hiding the player's points and scoring the solver against them."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.localization import truth_ledger as tl
from deadbymapper.localization.route_edit import Anchor, RouteEdit, RouteInput


def _route(
    scale_on_map: float = 1.0, psi: float = 30.0, step: float = 10.0
) -> tuple[RouteInput, RouteEdit, list[Anchor]]:
    t = np.arange(0.0, 120.0, 0.5)
    x, y = 1.5 * t, 12.0 * np.sin(t / 15.0)
    length = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    inp = RouteInput(t, x, y, length)
    c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))

    def on_map(tv: float) -> tuple[float, float]:
        rx, ry = float(np.interp(tv, t, x)), float(np.interp(tv, t, y))
        return 40.0 + scale_on_map * (c * rx - s * ry), 20.0 + scale_on_map * (s * rx + c * ry)

    anchors = [Anchor(tv, "point", *on_map(tv), 2.0) for tv in np.arange(5.0, 116.0, step)]
    return inp, RouteEdit(40.0, 20.0, psi, 1.0, tuple(anchors)), anchors


def test_groups_join_near_duplicates_and_ignore_other_sources() -> None:
    a = [Anchor(10.0, "point", 0, 0), Anchor(10.8, "point", 1, 0), Anchor(20.0, "point", 5, 5),
         Anchor(30.0, "point", 9, 9, source="draft"), Anchor(40.0, "point", 2, 2, source="auto")]  # fmt: skip
    g = tl.player_groups(a)
    assert [len(x) for x in g] == [2, 1]
    assert all(an.source == "player" for x in g for an in x)


def test_hidden_times_leave_the_joins() -> None:
    a = (Anchor(10.0, "generator", 0, 0), Anchor(50.0, "generator", 0, 0), Anchor(90.0, "generator", 0, 0))
    e = RouteEdit(anchors=a, joins=((10.0, 50.0, 90.0), (10.0, 50.0)))
    out = tl.edit_without(e, tl.player_groups(a), [0, 2])
    assert [an.t for an in out.anchors] == [10.0, 90.0]
    assert out.joins == ((10.0, 90.0),)  # the second join kept one visit only: dropped


def test_exact_points_on_a_right_route_are_found_again() -> None:
    inp, edit, _ = _route()
    hidden = tl.leave_one_out(inp, edit)
    assert len(hidden) == 12
    assert max(h.err_m for h in hidden) < 1.0


def test_the_controls_know_nothing() -> None:
    inp, edit, _ = _route()
    real = np.median([h.err_m for h in tl.leave_one_out(inp, edit)])
    ctrl = np.median(tl.random_time_errors(inp, edit))
    assert ctrl > 10.0 * max(real, 0.5)


def test_scales_read_a_short_route_and_no_drift() -> None:
    inp, edit, _ = _route(scale_on_map=0.8, step=16.0)  # chords >= tl.LONG_CHORD_M
    sc = tl.scales(inp, edit)
    assert sc.length_scale == pytest.approx(0.8, abs=0.02)
    assert sc.turn_spread_deg < 1.0


def test_keep_k_and_summary() -> None:
    inp, edit, _ = _route()
    errs = tl.keep_k(inp, edit, 2, reps=2)
    assert len(errs) == 2 * 10
    s = tl.summary(errs)
    assert s["n"] == 20 and s["median"] < 5.0
    assert tl.summary([])["n"] == 0


def test_distance_to_outline() -> None:
    sq = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    assert tl.distance_to_outline(5.0, 1.0, sq) == pytest.approx(1.0)
    assert tl.distance_to_outline(12.0, 5.0, sq) == pytest.approx(2.0)
