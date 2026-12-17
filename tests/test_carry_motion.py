"""localization/carry_motion.py: the carry vector from the picture, the hard limit, the time-only fallback."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.localization import carry_motion as cm
from deadbymapper.localization.carry_motion import CarryPair, carry_estimate, limit_m, to_route_frame


def _walk(seconds: float, travel: float, *, dt: float = 0.1, yaw: float = 0.0, counted: float = 0.0) -> list[CarryPair]:
    return [CarryPair(dt, counted, yaw, travel, True) for _ in range(int(round(seconds / dt)))]


def test_not_wired() -> None:
    assert cm.CARRY_MOTION_ENABLED is False


def test_limit_leaves_out_lift_and_hook_animation() -> None:
    assert limit_m(10.0, ended_on_hook=True) == pytest.approx(cm.CARRIED_MPS_MAX * (10.0 - cm.LIFT_S - cm.HOOK_CUT_S))
    assert limit_m(10.0, ended_on_hook=False) == pytest.approx(cm.CARRIED_MPS_MAX * (10.0 - cm.LIFT_S))
    assert limit_m(1.0, ended_on_hook=True) == 0.0
    # a grab (healthy / injured -> carried) has no lift
    assert limit_m(10.0, ended_on_hook=False, after_down=False) == pytest.approx(cm.CARRIED_MPS_MAX * 10.0)
    assert cm.soft_limit_m(10.0, ended_on_hook=True) < limit_m(10.0, ended_on_hook=True)


def test_no_picture_is_time_only() -> None:
    e = carry_estimate(None, carried_s=12.0, ended_on_hook=True)
    assert e.source == "time" and e.measured == 0.0
    assert (e.dx, e.dy, e.dheading) == (0.0, 0.0, 0.0)
    assert e.cov[2][2] == pytest.approx(cm.HEADING_SIGMA_DEG**2)  # the counted heading is kept, not free
    assert math.sqrt(e.cov[0][0]) < e.soft_limit_m < e.limit_m


def test_walking_backwards_relative_to_the_camera() -> None:
    # the carried camera looks back: travel 180 deg = towards +y (behind the pickup heading)
    e = carry_estimate(_walk(5.0, 180.0), carried_s=5.0 + cm.LIFT_S + cm.HOOK_CUT_S, ended_on_hook=True)
    assert e.source == "picture"
    assert e.dx == pytest.approx(0.0, abs=1e-6)
    assert e.dy == pytest.approx(5.0 * cm.CARRIED_MPS, rel=1e-6)
    assert e.dheading == pytest.approx(0.0)


def test_counted_turn_turns_the_walk() -> None:
    # 9 deg per pair counted and seen for 10 pairs = 90 deg right, then walking "ahead" goes right on the map
    turn = [CarryPair(0.1, 9.0, 9.0, 0.0, False) for _ in range(10)]
    e = carry_estimate([*turn, *_walk(2.0, 0.0)], carried_s=10.0, ended_on_hook=False)
    assert e.dx == pytest.approx(2.0 * cm.CARRIED_MPS, rel=1e-6)
    assert e.dy == pytest.approx(0.0, abs=1e-6)
    assert e.dheading == pytest.approx(0.0)


def test_uncounted_turn_is_reported_not_applied() -> None:
    pairs = [CarryPair(0.1, 0.0, 1.0, 0.0, True) for _ in range(30)]
    e = carry_estimate(pairs, carried_s=8.0, ended_on_hook=False)
    assert e.uncounted_deg == pytest.approx(30.0)
    assert e.dheading == 0.0
    assert e.dx == pytest.approx(0.0, abs=1e-9)  # walked straight ahead on the counted heading
    assert e.dy == pytest.approx(-3.0 * cm.CARRIED_MPS, rel=1e-6)


def test_never_beyond_the_limit() -> None:
    e = carry_estimate(_walk(10.0, 0.0), carried_s=6.0, ended_on_hook=True)
    assert math.hypot(e.dx, e.dy) <= e.limit_m + 1e-9


def test_too_little_seen_falls_back() -> None:
    pairs = [CarryPair(0.1, 0.0) for _ in range(50)] + _walk(1.0, 0.0)
    assert carry_estimate(pairs, carried_s=8.0, ended_on_hook=True).source == "time"


def test_covariance_is_positive_definite() -> None:
    e = carry_estimate(_walk(6.0, 135.0, yaw=0.2), carried_s=10.0, ended_on_hook=True)
    c = np.array(e.cov)
    assert np.allclose(c, c.T)
    assert np.all(np.linalg.eigvalsh(c) > 0)


def test_route_frame_rotation() -> None:
    e = carry_estimate(_walk(2.0, 0.0), carried_s=6.0, ended_on_hook=False)  # 2 s straight ahead
    x, y, cov = to_route_frame(e, 90.0)  # heading right on the map
    assert x == pytest.approx(2.0 * cm.CARRIED_MPS, rel=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert cov.shape == (2, 2)
