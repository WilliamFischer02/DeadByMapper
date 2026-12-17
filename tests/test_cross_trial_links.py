"""perception/cross_trial_links.py: two-view geometry on synthetic 3-D scenes and the group test on matches built
from a known placement. No game picture: places are random 3-D points with random descriptors, projected through
a pinhole camera drawn in code."""

from __future__ import annotations

import math
import random

import pytest

from deadbymapper.perception.cross_trial_links import (
    CrossMatch,
    LinkParams,
    View,
    find_links,
    heading_of,
    pair_check,
    repeated_views,
    rootsift,
    rot,
    two_view,
    wrap_deg,
)
from deadbymapper.perception.cross_trial_links import k_matrix as kmat


# --------------------------------------------------------------------------- synthetic pictures
def _place(seed: int, n: int = 320):
    import numpy as np

    rng = np.random.default_rng(seed)
    z = rng.uniform(6.0, 30.0, n)
    xyz = np.c_[rng.uniform(-0.8, 0.8, n) * z, rng.uniform(-0.4, 0.4, n) * z, z]
    desc = rng.integers(0, 256, (n, 128)).astype(np.uint8)
    return xyz, desc


def _view(place, hfov: float, yaw_deg: float = 0.0, t=(0.0, 0.0, 0.0)):
    """Camera turned ``yaw_deg`` clockwise and moved by ``t`` (reference camera axes: x right, y down, z ahead)."""
    import numpy as np

    xyz, desc = place
    a = math.radians(yaw_deg)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])  # cam -> world
    pc = (xyz - np.asarray(t)) @ R
    K = kmat(hfov, 640)
    ok = pc[:, 2] > 1.0
    uv = (pc[ok] @ K.T)[:, :2] / pc[ok][:, 2:3]
    keep = (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 360)
    return uv[keep].astype(np.float32), rootsift(desc[ok][keep])


def test_two_view_reads_turn_and_direction_across_two_fields_of_view() -> None:
    p = _place(1)
    pa, da = _view(p, 87.0, 15.0, (2.0, 0.0, 1.0))  # laptop FOV, turned right, moved right and ahead
    pb, db = _view(p, 95.0)  # desktop FOV, reference
    tv = two_view(pa, da, 87.0, pb, db, 95.0)
    assert tv.inliers >= 100
    assert tv.yaw_deg == pytest.approx(15.0, abs=1.5)
    assert tv.t_dir is not None
    n = math.hypot(2.0, 1.0)
    assert tv.t_dir[0] == pytest.approx(2.0 / n, abs=0.1) and tv.t_dir[2] == pytest.approx(1.0 / n, abs=0.1)
    assert tv.spread > 0.3


def test_two_view_rejects_another_place() -> None:
    pa, da = _view(_place(2), 90.0)
    pb, db = _view(_place(3), 90.0)
    assert two_view(pa, da, 90.0, pb, db, 90.0).inliers < 25


# --------------------------------------------------------------------------- matches from a known placement
TURN, SHIFT = 37.0, (12.0, -20.0)


def _to_b(xy, h):
    """A point / heading of A's frame expressed in B's frame (inverse of p_A = R(TURN) p_B + SHIFT)."""
    q = rot((xy[0] - SHIFT[0], xy[1] - SHIFT[1]), -TURN)
    return q, h - TURN


def _match(xy_a, h_a, t_a, t_b, walked_a, walked_b, seg=(0, 0), inl=60, yaw=0.0, noise=0.0, rng=None):
    rng = rng or random.Random(0)
    xy_b, h_b = _to_b(xy_a, h_a - yaw)  # camera a is turned ``yaw`` from camera b
    xy_b = (xy_b[0] + rng.gauss(0, noise), xy_b[1] + rng.gauss(0, noise))
    a = View("A", t_a, xy_a[0], xy_a[1], h_a, walked_a, seg[0])
    b = View("B", t_b, xy_b[0], xy_b[1], h_b, walked_b, seg[1])
    return CrossMatch(a, b, inl, yaw)


def _three_places(noise: float = 0.0):
    rng = random.Random(5)
    out = []
    route = [((0.0, 0.0), 10.0), ((15.0, 4.0), 80.0), ((9.0, 22.0), 170.0)]
    for k, (xy, h) in enumerate(route):
        for j in range(2):  # two frames per place, one second apart
            out.append(_match(xy, h + 4 * j, 100 + 12 * k + j, 300 + 10 * k + j, 30 + 16 * k, 50 + 15 * k,
                              yaw=6.0 * (j - 0.5), noise=noise, rng=rng))  # fmt: skip
    return out


def test_pair_check_accepts_a_rigid_pair_and_rejects_a_shuffled_one() -> None:
    p = LinkParams()
    ms = _three_places()
    c = pair_check(ms[0], ms[2], p)
    assert c.ok and c.distinct and c.len_err_m < 0.5 and c.dir_gap_deg is not None and c.dir_gap_deg < 2
    m = ms[2]
    moved = CrossMatch(
        m.a, View("B", m.b.t_s, m.b.x + 9.0, m.b.y - 7.0, m.b.heading_deg, m.b.walked_m, 0), 60, m.yaw_deg
    )
    assert not pair_check(ms[0], moved, p).ok
    turned = CrossMatch(m.a, View("B", m.b.t_s, m.b.x, m.b.y, m.b.heading_deg + 50, m.b.walked_m, 0), 60, m.yaw_deg)
    assert pair_check(ms[0], turned, p).reason == "turn"
    other_seg = CrossMatch(m.a, View("B", m.b.t_s, m.b.x, m.b.y, m.b.heading_deg, m.b.walked_m, 1), 60, m.yaw_deg)
    assert pair_check(ms[0], other_seg, p).reason == "segments"


def test_find_links_recovers_the_placement_from_three_places() -> None:
    links = find_links(_three_places(noise=0.8))
    assert len(links) == 1
    lk = links[0]
    assert lk.places == 3 and lk.matches == 6
    assert lk.turn_deg == pytest.approx(TURN, abs=4.0)
    assert lk.turn_from_layout_deg is not None
    assert abs(wrap_deg(lk.turn_from_headings_deg - TURN)) < 4.0
    # a B point lands on its A point
    m = _three_places()[2]
    xa = lk.apply(m.b.camera_xy(2.5))
    assert math.dist(xa, m.a.camera_xy(2.5)) < 3.0
    rec = lk.to_record()
    assert rec["places"] == 3 and len(rec["members"]) == 6 and len(rec["shift_cov_m2"]) == 3


def test_one_standing_view_is_one_place_and_no_link() -> None:
    ms = [_match((5.0, 5.0), 30.0 + j, 100 + j, 200 + j, 40.0, 60.0, yaw=0.5 * j) for j in range(9)]
    assert find_links(ms) == []


def test_repeated_texture_with_random_geometry_two_and_three_places() -> None:
    """Lockers / bark / wall textures: verified pairs whose places in the two trials are unrelated. Over 20 random
    sets of 60 such matches, a TWO-place group passes by chance now and then (the reason its false rate is measured
    with shuffled and different-map controls on real data, research note section 4); THREE places never do."""
    two = three = 0
    for seed in range(20):
        rng = random.Random(seed)
        ms = []
        for _k in range(60):
            ta, tb = rng.uniform(0, 600), rng.uniform(0, 600)
            a = View("A", ta, rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(-180, 180), ta * 1.5, 0)
            b = View("B", tb, rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(-180, 180), tb * 1.5, 0)
            ms.append(CrossMatch(a, b, 40, rng.uniform(-40, 40)))
        two += len(find_links(ms, LinkParams(min_places=2)))
        three += len(find_links(ms, LinkParams(min_places=3)))
    assert three == 0
    assert two <= 10  # chance level of the pair test, pinned so a looser change is noticed


def test_repeated_views_flags_far_self_matches_only() -> None:
    p = LinkParams()
    v0 = View("A", 10.0, 0.0, 0.0, 0.0, 0.0, 0)
    near = View("A", 80.0, 3.0, 1.0, 0.0, 100.0, 0)  # a revisit: within the dead-reckoning error
    far = View("A", 90.0, 60.0, 0.0, 0.0, 70.0, 0)  # 60 m away after 70 m walked: the same view elsewhere
    rep = repeated_views([CrossMatch(v0, near, 50, 0.0), CrossMatch(v0, far, 50, 0.0)], p)
    assert (("A", 90.0) in rep) and (("A", 80.0) not in rep)


def test_heading_convention() -> None:
    assert heading_of(0.0, -1.0) == pytest.approx(0.0)
    assert heading_of(1.0, 0.0) == pytest.approx(90.0)
    assert rot((0.0, -1.0), 90.0) == pytest.approx((1.0, 0.0))


def test_metric_offset_takes_its_scale_from_the_walked_baseline() -> None:
    from deadbymapper.perception.cross_trial_links import metric_offset

    p = _place(7, 500)
    a = _view(p, 87.0)
    a2 = _view(p, 87.0, 3.0, (0.3, 0.0, 2.0))  # one second later: 2.02 m walked in trial A
    b = _view(p, 95.0, -12.0, (3.0, 0.0, 1.5))  # trial B's camera, 3 m right and 1.5 m ahead of A's
    mo = metric_offset(a, a2, math.hypot(0.3, 2.0), b, 87.0, 95.0)
    assert mo is not None and mo.common >= 50
    assert mo.x_m == pytest.approx(3.0, abs=0.3) and mo.z_m == pytest.approx(1.5, abs=0.3)
    assert abs(mo.y_m) < 0.3 and mo.scale_iqr < 0.2


def test_grow_candidates_point_where_the_seed_predicts() -> None:
    from deadbymapper.perception.cross_trial_links import grow_candidates

    seed = _three_places()[0]
    # trial A walks on 20 m; trial B walked the same corridor (true placement) plus a decoy 40 m off
    va = [View("A", 100 + k, 2.0 * k, 0.0, 90.0, 30 + 2.0 * k, 0) for k in range(10)]
    vb = []
    for k in range(10):
        q, h = _to_b((2.0 * k, 0.0), 90.0)
        vb.append(View("B", 300 + k, q[0], q[1], h, 50 + 2.0 * k, 0))
        vb.append(View("B", 400 + k, q[0] + 40.0, q[1], h, 90 + 2.0 * k, 0))
    cands = grow_candidates(seed, va, vb, LinkParams())
    assert cands, "the corridor ahead must be searched"
    assert all(b.t_s < 400 for _a, b in cands)  # never the decoy
    assert all(math.dist(a.camera_xy(2.5), seed.a.camera_xy(2.5)) >= 6.0 for a, _b in cands)  # other places only
