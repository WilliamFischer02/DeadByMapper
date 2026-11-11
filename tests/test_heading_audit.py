"""Heading audit: picture-vs-count heading losses (perception/view_shift.py) and the drift solver
(localization/heading_drift.py). Images are drawn here (a synthetic 360-degree panorama seen through
the game's 95-degree pinhole camera); no game art."""

from __future__ import annotations

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deadbymapper.localization.heading_drift import (  # noqa: E402
    LossPair,
    correct_samples,
    find_jumps,
    lost_heading_intervals,
    solve_drift,
    wrap180,
)
from deadbymapper.localization.track import TrackSamples  # noqa: E402
from deadbymapper.perception.place import frame_keypoints  # noqa: E402
from deadbymapper.perception.view_shift import (  # noqa: E402
    ShiftCluster,
    StaticMask,
    heading_loss,
    match_clusters,
    shift_clusters,
    view_shift,
)

W, H, HFOV = 1280, 720, 95.0
PX_PER_DEG = 10


def _panorama(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pano = np.full((180 * PX_PER_DEG, 360 * PX_PER_DEG), 90, np.uint8)
    for _ in range(2500):
        x, y = int(rng.integers(0, pano.shape[1])), int(rng.integers(0, pano.shape[0]))
        w, h = int(rng.integers(8, 60)), int(rng.integers(8, 60))
        cv2.rectangle(pano, (x, y), (x + w, y + h), int(rng.integers(0, 255)), -1)
    for _ in range(1500):
        x, y = int(rng.integers(0, pano.shape[1])), int(rng.integers(0, pano.shape[0]))
        cv2.circle(pano, (x, y), int(rng.integers(3, 25)), int(rng.integers(0, 255)), -1)
    pano = np.concatenate([pano, pano[:, : 120 * PX_PER_DEG]], axis=1)  # wrap for remap
    return cv2.GaussianBlur(pano, (3, 3), 0)


_PANO: list[np.ndarray] = []


def _view(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Pinhole view (hfov 95) of far scenery at camera yaw ``yaw_deg`` (clockwise)."""
    if not _PANO:
        _PANO.append(_panorama())
    f = 0.5 / math.tan(math.radians(HFOV / 2))
    xs = (np.arange(W) + 0.5) / W - 0.5
    ys = (0.5 - (np.arange(H) + 0.5) / H) * H / W
    X, Y = np.meshgrid(xs, ys)
    p = math.radians(pitch_deg)
    z = f * math.cos(p) - Y * math.sin(p)
    yv = f * math.sin(p) + Y * math.cos(p)
    az = np.degrees(np.arctan2(X, z)) + yaw_deg
    el = np.degrees(np.arctan2(yv, np.hypot(X, z)))
    mx = (np.mod(az, 360.0) * PX_PER_DEG).astype(np.float32)
    my = ((90.0 - el) * PX_PER_DEG).astype(np.float32)
    g = cv2.remap(_PANO[0], mx, my, cv2.INTER_LINEAR)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _with_pivot_and_hud(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    # an object at the orbit pivot: same screen spot whatever the heading, below the horizon, near centre
    cv2.rectangle(out, (300, 420), (470, 640), (40, 40, 40), -1)
    for k in range(10):
        cv2.rectangle(out, (310 + 15 * k, 430 + 18 * k), (322 + 15 * k, 444 + 18 * k), (230, 230, 230), -1)
    # a screen-space status icon column at the right edge (not covered by the fixed masks)
    for k in range(3):
        cv2.circle(out, (1225, 300 + 50 * k), 14, (255, 255, 255), 2)
        cv2.line(out, (1215, 300 + 50 * k), (1235, 300 + 50 * k), (255, 255, 255), 2)
        cv2.putText(out, "XYZ", (1120, 305 + 50 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


# ------------------------------------------------------------------ view_shift
def test_far_scene_shift_equals_the_turn() -> None:
    a, b = frame_keypoints(_view(10.0)), frame_keypoints(_view(17.0))
    cl = view_shift(match_clusters(a, b), same_spot=True)
    assert cl is not None
    assert cl.shift_deg == pytest.approx(7.0, abs=0.5)
    assert cl.n >= 20


def test_heading_loss_is_counted_minus_true_and_gain_free_for_small_shifts() -> None:
    a, b = frame_keypoints(_view(40.0)), frame_keypoints(_view(44.0))
    cl = view_shift(match_clusters(a, b), same_spot=True)
    # counts say the camera turned 4 deg + a 130-deg loss; the views say 4 deg
    hl = heading_loss(134.0, cl)
    assert hl is not None
    assert hl.loss_deg == pytest.approx(130.0, abs=1.5)
    assert heading_loss(4.0, cl).loss_deg == pytest.approx(0.0, abs=1.5)  # type: ignore[union-attr]


def test_pivot_object_never_stands_for_the_turn() -> None:
    a = frame_keypoints(_with_pivot_and_hud(_view(100.0)))
    b = frame_keypoints(_with_pivot_and_hud(_view(112.0)))
    cls = match_clusters(a, b)
    assert any(abs(c.shift_deg) < 0.5 for c in cls)  # the pivot / HUD cluster exists ...
    cl = view_shift(cls, same_spot=True)
    assert cl is not None and cl.shift_deg == pytest.approx(12.0, abs=0.7)  # ... but is not chosen


def test_pivot_like_flag() -> None:
    assert ShiftCluster(0.0, 40, 15.0, -10.0, 8.0).pivot_like
    assert not ShiftCluster(0.0, 40, 15.0, 6.0, 8.0).pivot_like  # above the horizon
    assert not ShiftCluster(0.0, 40, 15.0, -10.0, 30.0).pivot_like  # off to the side


def test_static_mask_learns_screen_space_icons() -> None:
    v = [frame_keypoints(_with_pivot_and_hud(_view(y))) for y in (0.0, 25.0, 50.0, 75.0)]
    sm = StaticMask()
    for i in range(4):
        for j in range(i + 1, 4):
            sm.observe(v[i], v[j], 25.0 * (j - i))
    assert sm.cells()
    f = sm.filter(v[0])
    assert len(f) < len(v[0])
    # keypoints of the icon column (theta > 38 deg) are dropped, the far scenery stays
    icons = lambda k: int(np.sum((k.theta > 38.0) & (np.abs(k.phi) < 12.0)))  # noqa: E731
    assert icons(v[0]) - icons(f) >= 15
    assert len(f) > 0.6 * len(v[0])
    # a turn below the threshold teaches nothing
    assert StaticMask().observe(v[0], v[1], 5.0) == 0


def test_heading_loss_refuses_large_shifts_and_weak_big_claims() -> None:
    assert heading_loss(50.0, ShiftCluster(45.0, 80, 30.0, 5.0, 20.0)) is None
    assert heading_loss(100.0, ShiftCluster(0.5, 45, 30.0, 5.0, 20.0)) is None  # 100-deg claim, 45 points
    assert heading_loss(100.0, ShiftCluster(0.5, 80, 30.0, 5.0, 20.0)) is not None
    assert heading_loss(3.0, None) is None


def test_shift_clusters_split_far_and_near() -> None:
    rng = np.random.default_rng(0)
    far = 10.0 + rng.normal(0, 0.2, 60)
    near = 3.0 + rng.normal(0, 0.2, 30)
    th = np.concatenate([rng.uniform(-40, 40, 60), rng.uniform(-10, 10, 30)])
    ph = np.concatenate([rng.uniform(0, 20, 60), rng.uniform(-20, -5, 30)])
    cls = shift_clusters(np.concatenate([far, near]), th, ph)
    assert cls[0].shift_deg == pytest.approx(10.0, abs=0.2) and cls[0].n >= 55
    assert cls[1].shift_deg == pytest.approx(3.0, abs=0.2)
    assert view_shift(cls, same_spot=True).shift_deg == pytest.approx(10.0, abs=0.2)  # type: ignore[union-attr]


# ------------------------------------------------------------------ heading_drift
def _true_drift(t: np.ndarray) -> np.ndarray:
    return np.where(t >= 50.0, 30.0, 0.0) + np.where(t >= 80.0, -12.0, 0.0)


def _pairs(rng, t_end: float = 100.0, gap=(35.0, 40.0), noise: float = 0.5) -> list[LossPair]:
    out = []
    ts = np.arange(0.0, t_end, 0.5)
    for i, ta in enumerate(ts):
        for tb in ts[i + 1 : i + 12]:
            if ta < gap[1] and tb > gap[0]:  # nothing spans the gap
                continue
            loss = float(_true_drift(np.array([tb]))[0] - _true_drift(np.array([ta]))[0]) + rng.normal(0, noise)
            out.append(LossPair(float(ta), float(tb), float(wrap180(loss)), 1.5))
    return out


def test_solver_recovers_jumps_and_reports_them() -> None:
    rng = np.random.default_rng(1)
    pairs = _pairs(rng)
    pairs.append(LossPair(10.0, 30.0, 40.0, 1.5))  # one wrong long pair (true change 0): an outlier
    curve = solve_drift(pairs, 0.0, 100.0)
    t = curve.t_s
    good = (np.abs(t - 50) > 1.5) & (np.abs(t - 80) > 1.5)
    assert np.max(np.abs(curve.drift_deg[good] - _true_drift(t)[good])) < 2.5
    jumps = find_jumps(curve, min_deg=6.0)
    assert len(jumps) == 2
    assert jumps[0].size_deg == pytest.approx(30.0, abs=2.5) and 48.0 <= jumps[0].step_t0_s <= 50.5
    assert jumps[1].size_deg == pytest.approx(-12.0, abs=2.5)
    # the 35-40 s gap has no pair spanning it: coverage says so
    gap_links = (t[:-1] > 35.5) & (t[1:] < 39.5)
    assert np.all(curve.coverage[gap_links] == 0)
    assert curve.pair_weight[-1] < 0.5


def test_solver_resolves_the_360_ambiguity() -> None:
    rng = np.random.default_rng(2)
    pairs = []
    true = lambda x: 4.0 * x  # noqa: E731  steady 4 deg/s for 60 s = 240 deg
    for ta in np.arange(0.0, 60.0, 0.5):
        for tb in (ta + 0.5, ta + 1.0, ta + 2.0):
            if tb <= 60.0:
                pairs.append(LossPair(ta, tb, float(wrap180(true(tb) - true(ta) + rng.normal(0, 0.5))), 1.0))
    curve = solve_drift(pairs, 0.0, 60.0, prior_deg=50.0)
    assert curve.drift_deg[-1] == pytest.approx(240.0, abs=4.0)


def test_correct_samples_removes_the_drift() -> None:
    pairs = [LossPair(0.0, 20.0, 0.0), LossPair(20.0, 21.0, 10.0, 0.5), LossPair(21.0, 40.0, 0.0)]
    curve = solve_drift(pairs, 0.0, 40.0)
    dpc = 0.1
    t_ms = np.arange(0, 40_001, 50, dtype=np.int64)
    yaw = np.full(len(t_ms), 500, np.int64)  # counted heading constant: 50 deg
    tr = TrackSamples(t_ms, yaw, np.zeros(len(t_ms), np.int64))
    out = correct_samples(tr, curve, 0.0, dpc)
    assert out.yaw[0] == 500
    assert out.yaw[-1] == pytest.approx(400, abs=3)  # 10 deg of drift = 100 counts removed


def test_lost_heading_intervals_cover_each_carry() -> None:
    st = [
        (5.0, "healthy"),
        (40.0, "downed"),
        (44.0, "carried"),
        (55.0, "hooked"),
        (90.0, "injured"),
        (120.0, "carried"),
    ]
    assert lost_heading_intervals(st) == [(44.0, 57.0), (120.0, 122.0)]
    assert lost_heading_intervals([(1.0, "healthy")]) == []


def test_a_carry_takes_the_loss_that_a_return_measures() -> None:
    # short pairs everywhere except across the carry (45-55 s); one return pair 30 -> 70 s says the
    # counted heading lost 50 deg in between: the loss lands inside the carry, not spread around it
    rng = np.random.default_rng(4)
    pairs = []
    for ta in np.arange(0.0, 100.0, 0.5):
        for tb in (ta + 0.5, ta + 1.5, ta + 3.0):
            if tb <= 100.0 and not (ta < 55.0 and tb > 45.0):
                pairs.append(LossPair(float(ta), float(tb), float(rng.normal(0, 0.5)), 1.0))
    pairs.append(LossPair(30.0, 70.0, 50.0, 2.0))
    curve = solve_drift(pairs, 0.0, 100.0, free_intervals=[(45.0, 55.0)])
    before = curve.at(np.array([44.0]))[0]
    after = curve.at(np.array([56.0]))[0]
    assert after - before == pytest.approx(50.0, abs=3.0)
    assert abs(curve.at(np.array([30.0]))[0] - before) < 2.0
    assert abs(curve.at(np.array([70.0]))[0] - after) < 2.0
