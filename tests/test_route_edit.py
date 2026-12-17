"""The M16 contract (localization/route_edit.py): what every solver must keep, checked on the entry point."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from deadbymapper.localization import route_edit as re_
from deadbymapper.localization.route_edit import Anchor, Gap, RouteEdit, RouteInput


def walk(corners: list[tuple[float, float]], speed: float = 4.0, hz: float = 10.0):
    """A walk along ``corners``: (t, x, y, length)."""
    xs, ys = [corners[0][0]], [corners[0][1]]
    for (ax, ay), (bx, by) in pairwise(corners):
        n = max(int(math.hypot(bx - ax, by - ay) / speed * hz), 1)
        xs += list(np.linspace(ax, bx, n + 1)[1:])
        ys += list(np.linspace(ay, by, n + 1)[1:])
    x, y = np.array(xs), np.array(ys)
    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    return np.arange(len(x)) / hz, x, y, np.cumsum(step)


def turned(x, y, deg, dx, dy):
    r = math.radians(deg)
    return math.cos(r) * x - math.sin(r) * y + dx, math.sin(r) * x + math.cos(r) * y + dy


@pytest.fixture
def carried_route():
    """The truth, and the same trial as recorded: after a carry the heading is 150 deg wrong."""
    t, x, y, length = walk([(0, 0), (30, 0), (30, 20), (50, 20), (50, 60), (20, 60), (20, 40)])
    i0, i1 = 130, 170
    rx, ry = x.copy(), y.copy()
    rx[i1:], ry[i1:] = turned(x[i1:] - x[i1], y[i1:] - y[i1], 150.0, x[i0], y[i0])
    rx[i0:i1], ry[i0:i1] = x[i0], y[i0]
    gap = Gap(float(t[i0]), float(t[i1]), "carry", 40.0)
    return RouteInput(t, rx, ry, length, (gap,)), x, y, i0, i1


def anchor(t, x, y, i, kind="point"):
    return Anchor(float(t[i]), kind, float(x[i]), float(y[i]))


def test_without_anchors_one_piece_is_the_rigid_placement():
    t, x, y, length = walk([(0, 0), (30, 0), (30, 20)])
    s = re_.solve(RouteInput(t, x, y, length), RouteEdit(5.0, 6.0, 90.0, 1.0))
    ex, ey = turned(x, y, 90.0, 5.0, 6.0)
    assert np.allclose(s.x, ex, atol=1e-6) and np.allclose(s.y, ey, atol=1e-6)
    assert not s.links and not s.issues and np.allclose(s.strain, 0.0)


def test_points_after_a_carry_leave_the_part_before_it_alone(carried_route):
    """The owner's Coal Tower trial: two right points after the carries turned the route before them by 174 deg."""
    inp, x, y, i0, i1 = carried_route
    edit = RouteEdit(anchors=(anchor(inp.t, x, y, i1 + 20), anchor(inp.t, x, y, len(x) - 10)))
    s = re_.solve(inp, edit)
    assert np.hypot(s.x[:i0] - x[:i0], s.y[:i0] - y[:i0]).max() < 0.5
    assert np.hypot(s.x[i1:] - x[i1:], s.y[i1:] - y[i1:]).max() < 2.0
    assert len(s.links) == 1 and s.links[0].why == "carry" and s.links[0].ok


def test_a_gap_longer_than_the_killer_can_walk_is_said_not_hidden(carried_route):
    inp, x, y, _i0, i1 = carried_route
    far = [Anchor(float(inp.t[i]), "point", float(x[i]) + 200.0, float(y[i])) for i in (i1 + 20, len(x) - 10)]
    s = re_.solve(inp, RouteEdit(anchors=tuple(far)))
    assert any(i.kind == "gap_too_long" for i in s.issues) and not s.links[0].ok


def test_anchors_that_cannot_both_be_true_are_reported():
    t, x, y, length = walk([(0, 0), (30, 0)])
    s = re_.solve(
        RouteInput(t, x, y, length), RouteEdit(anchors=(Anchor(1.0, "point", 0, 0), Anchor(3.0, "point", 80, 0)))
    )
    assert any(i.kind == "anchor_conflict" for i in s.issues)
    assert np.hypot(np.diff(s.x), np.diff(s.y)).max() < 1.0  # no tear


def test_gaps_are_runs_of_carried_and_hooked():
    st = [(0.0, "healthy"), (10.0, "downed"), (20.0, "carried"), (30.0, "hooked"), (50.0, "injured"), (80.0, "hooked")]
    a, b = re_.gaps_from(st, 90.0)
    assert (a.t0, a.t1, a.why) == (20.0, 50.0, "carry")
    # 10 s carried after a down and onto a hook: 1.5 s lift and 1.34 s hook animation are not walked
    assert a.limit_m == pytest.approx(4.3424 * (10.0 - 1.5 - 1.34)) and a.soft_limit_m == pytest.approx(2.9 * 7.16)
    assert a.heading_sigma == re_.KEPT_HEADING_SIGMA_DEG and a.move is None
    assert (b.t0, b.t1, b.why, b.limit_m) == (80.0, 90.0, "hook", 0.0)


def test_visits_to_one_generator_are_one_object_and_the_player_can_overrule():
    t, x, y, length = walk([(0, 0), (30, 0), (33, 3), (60, 3)])
    stops = ((7.5, 8.0, "generator"), (8.5, 9.0, "generator"), (14.0, 15.0, "generator"))
    inp = RouteInput(t, x, y, length, (), stops)
    assert [g.visits for g in re_.group_objects(inp)] == [(7.5, 8.5), (14.0,)]
    assert len(re_.group_objects(inp, RouteEdit(splits=(8.5,)))) == 3
    assert len(re_.group_objects(inp, RouteEdit(joins=((7.5, 14.0),)))) == 1


def test_old_pins_are_read_as_anchors_and_survive_a_round_trip():
    a = re_.anchors_from([{"t": 111.25, "what": "generator", "x": 74.34, "y": 26.96}, {"t": "x"}, None, {"t": 1}])
    assert [(p.kind, p.x) for p in a] == [("generator", 74.34)]
    assert re_.anchors_from([p.to_json() for p in a]) == a


def test_a_locked_keyframe_stays_locked_when_saved():
    a = Anchor(5.0, "corner", 1.0, 2.0, heading=370.0, locked=True)
    (b,) = re_.anchors_from([a.to_json()])
    assert b.locked and b.heading == 10.0
    assert not re_.anchors_from([{"t": 1.0, "kind": "point", "x": 0, "y": 0, "locked": "yes"}])[0].locked


def test_the_players_word_about_a_wall_and_the_pages_snapping_are_kept_apart():
    """A point snapped onto the published outline must not read as "the player confirmed the wall is here"."""
    (a,) = re_.anchors_from([{"t": 1.0, "kind": "corner", "x": 0, "y": 0, "snapped": True}])
    assert a.snapped and a.wall == ""
    (b,) = re_.anchors_from([Anchor(1.0, "corner", 0.0, 0.0, wall="outer").to_json()])
    assert b.wall == "outer" and not b.snapped and not b.blind
    assert re_.anchors_from([Anchor(1.0, "point", 0.0, 0.0, blind=True).to_json()])[0].blind
    assert re_.anchors_from([{"t": 1.0, "kind": "corner", "x": 0, "y": 0, "wall": ["outer"]}])[0].wall == ""
