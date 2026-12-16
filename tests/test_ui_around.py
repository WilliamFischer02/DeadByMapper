"""The pane's "around you" view (ui/around.py): honesty rules as pure functions."""

from __future__ import annotations

import itertools
from dataclasses import replace

from deadbymapper.core.events import PoseEstimate, PoseStatus
from deadbymapper.ui import around as ar
from deadbymapper.world.match_model import DiscoveredView


def _find(kind="generator", x=0.0, y=0.0, state="touched", seg=0, w=0.0, lx=None, ly=None) -> DiscoveredView:
    return DiscoveredView(kind, x, y, state, 1, 0, 0, segment=seg, first_walked_m=w, last_walked_m=w, lx=lx, ly=ly)


def test_the_error_grows_with_the_length_walked_as_measured():
    assert ar.err90(0) == ar.ERR_BASE_M
    assert ar.err90(100) == ar.ERR_BASE_M + 100 * ar.ERR_PER_M
    assert ar.err90(-5) == ar.ERR_BASE_M  # never below the base
    # the measured revisits (module docstring) lie under the p90 line but one
    for walked, err in ((9.3, 2.51), (35.0, 3.28), (50.9, 4.47), (107.1, 2.88), (109.6, 9.17), (328.4, 10.06)):
        assert err <= ar.err90(walked)


def test_a_find_fades_with_distance_walked_and_is_dropped_once_wider_than_the_view():
    assert ar.fade(0) == 1.0
    assert ar.fade(30) == 1.0  # p90 under 6 m: sharp
    mid = ar.fade(150)
    assert ar.FADE_FLOOR < mid < 1.0
    assert ar.fade(320) == ar.FADE_FLOOR
    assert ar.fade(500) == 0.0
    vals = [ar.fade(w) for w in range(0, 400, 10)]
    assert all(a >= b for a, b in itertools.pairwise(vals))


def test_no_distance_finer_than_5_m():
    for d in (0.0, 1.0, 3.0, 7.4, 12.6, 29.0, 31.0, 64.0, 99.0, 140.0, 333.0):
        c = ar.coarse_m(d)
        assert c >= 5 and c % 5 == 0
    assert ar.coarse_m(64.0) == 60 and ar.coarse_m(140.0) == 150


def test_the_route_pose_never_goes_through_the_map_frame():
    rel = PoseEstimate(ts_ns=1, status=PoseStatus.NO_FIX, x=3.0, y=-4.0, heading_deg=90.0, relative=True)
    assert ar.route_pose(rel) == (3.0, -4.0, 90.0)
    mapped = PoseEstimate(
        ts_ns=1, status=PoseStatus.SEARCHING, x=50.0, y=60.0, heading_deg=100.0, psi_deg=30.0, rel_xy=(3.0, -4.0)
    )
    assert ar.route_pose(mapped) == (3.0, -4.0, 70.0)  # the route position, not (50, 60)
    assert ar.route_pose(None) is None


def test_only_a_locked_dot_hands_the_pane_to_the_map():
    base = PoseEstimate(ts_ns=1, status=PoseStatus.LOCKED, x=5.0, y=5.0, rel_xy=(0.0, 0.0), psi_deg=0.0)
    assert ar.pose_locked(base)
    assert ar.pose_locked(replace(base, display="dot"))
    assert not ar.pose_locked(replace(base, display="area"))
    assert not ar.pose_locked(replace(base, status=PoseStatus.CONVERGING))
    assert not ar.pose_locked(replace(base, relative=True))


def test_the_view_switch_has_hysteresis_and_never_flaps():
    sw = ar.AroundSwitch()
    assert sw.update(enabled=True, in_trial=True, locked=False, now=0.0)  # a trial starts "around you"
    assert sw.update(enabled=True, in_trial=True, locked=True, now=1.0)
    assert sw.update(enabled=True, in_trial=True, locked=True, now=3.9)  # 2.9 s locked: still around you
    assert not sw.update(enabled=True, in_trial=True, locked=True, now=4.0)  # 3 s: the map
    assert not sw.update(enabled=True, in_trial=True, locked=False, now=5.0)
    assert not sw.update(enabled=True, in_trial=True, locked=False, now=9.9)
    assert sw.update(enabled=True, in_trial=True, locked=False, now=10.0)  # 5 s without: back
    # a lock that comes and goes every second never switches
    for i in range(20):
        assert sw.update(enabled=True, in_trial=True, locked=i % 2 == 0, now=20.0 + i)
    assert not sw.update(enabled=False, in_trial=True, locked=False, now=50.0)  # the player chose "map"
    assert not sw.update(enabled=True, in_trial=False, locked=False, now=51.0)  # no trial: nothing


def test_earlier_segments_are_counted_never_drawn():
    items = [_find(seg=0), _find("exit_gate", seg=0), _find(seg=1, w=10.0), _find("pallet", seg=0)]
    now, before, faded = ar.current_finds(items, segment=1, walked=20.0)
    assert [d.segment for d in now] == [1]
    assert len(before) == 3 and faded == 0
    assert ar.before_view(before, "hook") == {"n": 3, "text": "3 before the hook"}
    assert ar.CAUSE_TALLY["carry"] == "before the carry"


def test_a_find_walked_away_from_too_far_is_faded_out_and_counted():
    now, _before, faded = ar.current_finds([_find(w=0.0), _find(x=5.0, w=500.0)], segment=0, walked=520.0)
    assert len(now) == 1 and faded == 1


def test_finds_are_drawn_where_the_player_last_stood_at_them_in_the_route_frame():
    d = _find(x=0.0, y=0.0, lx=1.5, ly=-2.0, w=40.0)
    (item,) = ar.finds_view([d], walked=50.0)
    assert (item["x"], item["y"], item["w"]) == (1.5, -2.0, 40.0)
    assert "mx" not in item and "my" not in item


def test_pointers_nearest_unfinished_generator_first_with_coarse_distances():
    finds = [
        _find(x=0.0, y=-60.0),  # 60 m up
        _find(x=33.0, y=0.0),  # 33 m right: the nearest
        _find(x=-90.0, y=0.0, state="completed"),  # done: no pointer
        _find("exit_gate", x=0.0, y=45.0),
        _find(x=5.0, y=5.0),  # inside the view
    ]
    arrows, nearest = ar.arrows_view(finds, (0.0, 0.0), walked=0.0, radius=25.0)
    assert round(nearest, 1) == 7.1  # the generator in view is the nearest unfinished one
    assert [a["kind"] for a in arrows] == ["generator", "generator", "exit_gate"]
    assert [a["label"] for a in arrows] == ["30 m", "60 m", "50 m"]
    assert arrows[0]["bearing"] == 90.0 and arrows[1]["bearing"] == 0.0 and arrows[2]["bearing"] == 180.0
    assert not any(a["first"] for a in arrows)  # the nearest one is in view: no pointer is "first"
    arrows, _ = ar.arrows_view(finds[:4], (0.0, 0.0), walked=0.0, radius=25.0)
    assert arrows[0]["first"] and arrows[0]["label"] == "30 m"


def test_the_zoom_follows_the_nearest_generator_within_25_to_40_m_with_hysteresis():
    assert ar.next_radius(None, None) == ar.RADIUS_MIN_M
    assert ar.next_radius(None, 100.0) == ar.RADIUS_MAX_M
    r = ar.next_radius(None, 25.0)  # 1.15 x 25 + 3 = 31.75
    assert 31 < r < 32
    assert ar.next_radius(r, 26.0) == r  # a small change: kept
    assert ar.next_radius(r, 30.0) != r


def test_trail_pieces_close_every_20_m_and_the_head_continues_them():
    trail = [(float(i) * 0.5, 0.0, float(i) * 0.5) for i in range(0, 130)]  # 64.5 m straight
    closed, head = ar.trail_chunks(trail, walked=64.5)
    assert [c["w"] for c in closed] == [20.0, 40.0, 60.0]
    assert closed[1]["pts"][0] == closed[0]["pts"][-1]  # pieces join
    assert head[0] == closed[-1]["pts"][-1]
    assert ar.trail_head(trail, closed[-1]["w"]) == head
    closed, _ = ar.trail_chunks(trail, walked=60.0 + ar.TRAIL_KEEP_M - 1)
    assert [c["w"] for c in closed] == [60.0]  # the old pieces are no longer drawn


def test_clip_polyline_keeps_only_what_lies_inside_the_canvas():
    # a line through the box, one that leaves and comes back (two runs), one fully outside, one fully inside
    assert ar.clip_polyline([(-5.0, 5.0), (15.0, 5.0)], 0, 0, 10, 10) == [[(0.0, 5.0), (10.0, 5.0)]]
    runs = ar.clip_polyline([(2.0, 2.0), (2.0, -4.0), (8.0, -4.0), (8.0, 2.0)], 0, 0, 10, 10)
    assert runs == [[(2.0, 2.0), (2.0, 0.0)], [(8.0, 0.0), (8.0, 2.0)]]
    assert ar.clip_polyline([(-5.0, -5.0), (-1.0, -9.0)], 0, 0, 10, 10) == []
    assert ar.clip_polyline([(1.0, 1.0), (2.0, 3.0), (4.0, 4.0)], 0, 0, 10, 10) == [
        [(1.0, 1.0), (2.0, 3.0), (4.0, 4.0)]
    ]


def test_a_model_box_spans_its_faces():
    faces = [{"p": [-1.0, 0.5, 1.0, 0.5, 0.0, -2.0]}, {"p": [0.0, 1.0, 2.0, 1.0]}]
    assert ar.model_box(faces) == [-1.0, -2.0, 2.0, 1.0]
    assert ar.model_box([]) == [0.0, 0.0, 0.0, 0.0]


def _gen_at(x: float, n: int, seg: int = 0, kind: str = "generator", w: float = 0.0) -> DiscoveredView:
    return replace(_find(kind, x=x, seg=seg, w=w), first_ns=n)


def test_only_what_is_really_on_screen_counts_as_drawn_the_fifth_pointer_and_far_pallets_are_tallied():
    # review 16: five generators far away get four pointers; the fifth and a pallet out of view are NOT drawn
    finds = [_gen_at(60.0 + 10 * i, i + 1) for i in range(5)] + [_gen_at(70.0, 9, kind="pallet")]
    arrows, _nearest = ar.arrows_view(finds, (0.0, 0.0), 0.0, 25.0)
    assert len(arrows) == ar.MAX_ARROWS
    shown = ar.on_screen(finds, (0.0, 0.0), 25.0, arrows)
    assert [d.first_ns for d in shown] == [1, 2, 3, 4]
    near = [_gen_at(5.0, 20, kind="pallet")]
    assert ar.on_screen(near, (0.0, 0.0), 25.0, []) == near


def test_the_tally_says_before_the_hook_only_when_every_undrawn_find_is_from_an_earlier_segment():
    items = [_gen_at(0.0, 1, seg=0), _gen_at(5.0, 2, seg=1), _gen_at(90.0, 3, seg=1)]
    assert ar.tally_word(items, {1, 2}, 1, "hook") == "before the hook"
    assert ar.tally_word(items, {1}, 1, "hook") == "noted"  # this segment's far generator is undrawn too
    assert ar.tally_word(items, {0, 1, 2}, 1, "hook") == "noted"  # nothing undrawn


def test_the_hint_states_a_distance_only_while_the_error_is_under_half_of_it():
    sure, _ = ar.arrows_view([_gen_at(40.0, 1, w=0.0)], (0.0, 0.0), 41.0, 25.0)
    assert sure[0]["sure"] is True  # p90 6.7 m at 40 m
    unsure, _ = ar.arrows_view([_gen_at(40.0, 1, w=0.0)], (0.0, 0.0), 300.0, 25.0)
    assert unsure[0]["sure"] is False  # p90 30 m at 40 m
