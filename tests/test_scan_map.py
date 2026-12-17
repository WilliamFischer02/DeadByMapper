"""localization/scan_map.py: geometry round trips, triangulation, the grid's evidence and the controls."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.localization import scan_map as sm

CAM = sm.Camera(hfov_deg=87.0, height_m=1.64, pitch_deg=14.0, boom_m=1.8)


def test_camera_sits_behind_the_character_on_the_heading() -> None:
    # heading 90 = facing +x: the camera is 1.8 m to the -x side
    assert sm.camera_xy(10.0, 5.0, 90.0, CAM) == pytest.approx((8.2, 5.0))
    # heading 0 = facing up (-y): the camera is below (+y)
    assert sm.camera_xy(10.0, 5.0, 0.0, CAM) == pytest.approx((10.0, 6.8))


def test_camera_to_map_round_trip_and_axes() -> None:
    rng = np.random.default_rng(1)
    pc = rng.uniform([-5, -2, 1], [5, 2, 20], (50, 3))
    for h in (0.0, 37.0, 200.0):
        pm = sm.camera_to_map(pc, (3.0, 4.0), h, CAM)
        assert sm.map_to_camera(pm, (3.0, 4.0), h, CAM) == pytest.approx(pc, abs=1e-9)
    # straight ahead along the optical axis at heading 90: +x on the map, below camera height (it looks down)
    p = sm.camera_to_map(np.array([[0.0, 0.0, 10.0]]), (0.0, 0.0), 90.0, CAM)[0]
    assert p[0] > 9 and abs(p[1]) < 1e-9 and p[2] < CAM.height_m
    # picture-right at heading 0 is map +x
    p = sm.camera_to_map(np.array([[1.0, 0.0, 0.0]]), (0.0, 0.0), 0.0, CAM)[0]
    assert p[0] == pytest.approx(1.0) and p[1] == pytest.approx(0.0)


def test_a_floor_pixel_backprojects_to_height_zero() -> None:
    w, h = 504, 284
    f = CAM.fx(w)
    v = 250.0
    p = math.radians(CAM.pitch_deg)
    z = CAM.height_m / ((v - h / 2) / f * math.cos(p) + math.sin(p))
    pc = sm.backproject(np.array([z]), np.array([100.0]), np.array([v]), w, h, CAM)
    assert sm.camera_to_map(pc, (0, 0), 0.0, CAM)[0, 2] == pytest.approx(0.0, abs=1e-9)


def test_triangulation_with_known_poses_recovers_a_point() -> None:
    target = np.array([[20.0, 0.0, 1.0], [18.0, 3.0, 2.5]])
    w, h = 504, 284
    views = []
    for cx in (0.0, 2.0):  # walking +x, heading 90
        cxy = (cx, 0.0)
        pc = sm.map_to_camera(target, cxy, 90.0, CAM)
        f = CAM.fx(w)
        u, v = pc[:, 0] / pc[:, 2] * f + w / 2, pc[:, 1] / pc[:, 2] * f + h / 2
        d = sm.dirs_to_map(sm.ray_dirs(u, v, w, h, CAM), 90.0, CAM)
        views.append((np.array([*cxy, CAM.height_m]), d, pc[:, 2]))
    (c1, d1, z1), (c2, d2, _z2) = views
    pts, s, gap = sm.triangulate(d1, c1, d2, c2)
    assert pts == pytest.approx(target, abs=1e-6)
    assert s == pytest.approx(z1, rel=1e-6)  # depth along frame 1's optical axis (ray z = 1)
    assert gap == pytest.approx(0.0, abs=1e-6)


def test_robust_scale_ignores_outliers() -> None:
    rng = np.random.default_rng(3)
    m = rng.uniform(1, 10, 100)
    t = m * 2.5 * np.exp(rng.normal(0, 0.05, 100))
    t[:10] = 100.0
    s, spread, n = sm.robust_scale(m, t)
    assert s == pytest.approx(2.5, rel=0.03) and spread < 0.1 and n >= 85
    assert sm.robust_scale(m[:3], t[:3]) is None


def _wall_frame(grid: sm.ScanGrid, cam_xy: tuple[float, float], t: float) -> None:
    """A wall at x = 10 (2 m tall) and the floor in front of it, seen from cam_xy."""
    ys = np.linspace(-4, 4, 40)
    wall = np.stack([np.full_like(ys, 10.0), ys, np.full_like(ys, 1.2)], 1)
    xs = np.linspace(cam_xy[0] + 1.5, 9.5, 20)
    fx, fy = np.meshgrid(xs, ys)
    floor = np.stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)], 1)
    grid.add_frame(np.concatenate([wall, floor]), cam_xy, t)


def test_grid_marks_the_wall_structure_and_the_floor_free_and_counts_views() -> None:
    g = sm.ScanGrid(-2.0, -6.0, 30, 24, 0.5)
    for k in range(5):
        _wall_frame(g, (2.0, 0.0), t=k * 1.0)  # one view (same 10 s)
    _wall_frame(g, (3.0, 1.0), t=40.0)  # a second, independent one
    st = g.state()
    assert sm.lookup(st, g, np.array([10.1]), np.array([0.2]))[0] == 2
    assert sm.lookup(st, g, np.array([6.0]), np.array([0.2]))[0] == 1
    assert sm.lookup(st, g, np.array([12.5]), np.array([0.2]))[0] == 0  # behind the wall: never seen
    i, j, _ = g.index(np.array([10.1]), np.array([0.2]))
    assert g.views[j[0], i[0]] == 2
    assert g.band()[j[0], i[0]] == 2  # 1.2 m: the "mid" band (1.2 - 2.5)
    segs = sm.wall_segments(g, min_conf=0.0)
    assert segs and all(abs(a[0] - 10.25) < 1.0 for a, _b, _c, _h in segs)


def test_pass_agreement_is_against_chance() -> None:
    rng = np.random.default_rng(5)
    a = rng.choice([1, 2], size=(40, 40), p=[0.8, 0.2]).astype(np.int8)
    same = sm.pass_agreement(a, a.copy())
    assert same["agree"] == 1.0 and same["kappa"] == pytest.approx(1.0)
    b = rng.choice([1, 2], size=(40, 40), p=[0.8, 0.2]).astype(np.int8)
    ind = sm.pass_agreement(a, b)
    assert ind["agree"] > 0.6 and abs(ind["kappa"]) < 0.1  # 68 % "agree" by chance alone


def test_controls_move_the_structure() -> None:
    g = sm.ScanGrid(0.0, 0.0, 10, 6, 1.0)
    g.struct[1, 2] = 5.0
    sq = sm.square(g)
    assert sq.nx == sq.ny == 10
    st = sq.state()
    assert (st == 2).sum() == 1
    for how in ("mirror_x", "mirror_y", "rot90", "rot180"):
        moved = sm.transformed(st, how)
        assert (moved == 2).sum() == 1 and not np.array_equal(moved, st)
    # the square grid keeps map positions
    assert sm.lookup(st, sq, np.array([2.5]), np.array([1.5]))[0] == 2


def test_coarse_sums_the_evidence() -> None:
    g = sm.ScanGrid(0.0, 0.0, 4, 4, 0.5)
    g.struct[0, 0] = 2.0
    g.floor[1, 1] = 1.0
    g.views[0, 1] = 3
    c = sm.coarse(g, 2)
    assert (c.nx, c.ny, c.cell_m) == (2, 2, 1.0)
    assert c.struct[0, 0] == 2.0 and c.floor[0, 0] == 1.0 and c.views[0, 0] == 3
