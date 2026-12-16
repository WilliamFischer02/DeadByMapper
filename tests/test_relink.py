"""Relinks: the player is recognised back at a place of an EARLIER segment (also across a hook or carry), which gives
the turn and shift between the two segments' frames (docs/UI_DESIGN.md "Around you"). Model side only, no event
wiring: `MatchModel.relink(seg_a, seg_b, turn_deg, shift_m, spread_m)`."""

from __future__ import annotations

import math

import pytest

from deadbymapper.core.events import MatchState, MatchStateChanged, PlayerStatus
from deadbymapper.world.match_model import link_apply, link_compose, link_inverse
from test_find_segments import _cp, _model, _start, _status, _walk


def _two_segments():
    """Segment 0: a generator found at x = 10 after walking 0 -> 10 m; then a hook; segment 1 walks 20 -> 40 m and
    finds a generator at x = 30. Returns (model, bus)."""
    model, bus = _model()
    bus.publish(_start(0.0))
    for e in _walk(0.0, 0.0, 10.0):
        bus.publish(e)
    bus.publish(_cp(3.0))
    bus.publish(_status(4.0, PlayerStatus.HOOKED))
    bus.publish(_status(9.0, PlayerStatus.INJURED))  # unhooked: segment 2
    for e in _walk(10.0, 20.0, 40.0):
        bus.publish(e)
    bus.publish(_cp(20.0))
    return model, bus


def test_link_algebra_inverse_and_compose():
    t = (90.0, 5.0, -2.0)
    x, y = link_apply(t, 3.0, 1.0)
    # rotating (3, 1) by 90 deg clockwise on screen (+y down) gives (-1, 3); then shifted
    assert (round(x, 6), round(y, 6)) == (4.0, 1.0)
    back = link_apply(link_inverse(*t), x, y)
    assert back == pytest.approx((3.0, 1.0))
    both = link_compose(t, (30.0, 1.0, 1.0))
    assert link_apply(both, 3.0, 1.0) == pytest.approx(link_apply((30.0, 1.0, 1.0), x, y))


def test_a_relink_brings_the_earlier_segment_back_transformed_with_its_spread():
    model, _bus = _two_segments()
    snap = model.snapshot()
    assert snap.segment == 2 and [d.segment for d in snap.discovered] == [0, 2]
    assert snap.discovered[0].ax is None  # not linked: never drawn as if its place were known
    assert [seg for seg, _pts in snap.past_trails] == [0]
    assert model.relink(0, 2, 180.0, (50.0, 0.0), 6.0) == "linked"
    snap = model.snapshot()
    old = snap.discovered[0]
    want = link_apply((180.0, 50.0, 0.0), old.rx, old.ry)
    assert (old.ax, old.ay) == pytest.approx(want, abs=0.01)
    assert old.link_spread_m == 6.0
    assert snap.discovered[1].ax is None  # the current segment's own find stays as it is
    ((seg, spread, link_w, pts),) = snap.linked_trails
    assert seg == 0 and spread == 6.0 and link_w == pytest.approx(snap.walked_m) and old.link_walked_m == link_w
    x0, y0, _w = snap.past_trails[0][1][0]
    assert pts[0][:2] == pytest.approx(link_apply((180.0, 50.0, 0.0), x0, y0), abs=0.01)


def test_finds_that_now_coincide_within_the_spread_merge_and_the_current_one_keeps_its_place():
    model, _bus = _two_segments()
    gen_old, gen_new = model.snapshot().discovered
    # put the old generator 3 m from the new one: within a 5 m spread
    t = (0.0, gen_new.rx - gen_old.rx + 3.0, 0.0)
    model.relink(0, 2, *[t[0]], (t[1], t[2]), 5.0)
    old, new = model.snapshot().discovered
    assert old.merged_into == 1 and new.merged_into == -1
    assert (new.rx, new.ry, new.ax) == (gen_new.rx, gen_new.ry, None)  # no jump of what is already there


def test_a_far_find_does_not_merge():
    model, _bus = _two_segments()
    gen_old, gen_new = model.snapshot().discovered
    model.relink(0, 2, 0.0, (gen_new.rx - gen_old.rx + 12.0, 0.0), 5.0)
    assert model.snapshot().discovered[0].merged_into == -1


def test_chains_a_b_c_add_their_spreads():
    model, bus = _two_segments()  # segments 0, (1 = hooked, no walking), 2
    bus.publish(_status(30.0, PlayerStatus.CARRIED))  # segment 3
    for e in _walk(31.0, 40.0, 45.0):
        bus.publish(e)
    assert model.snapshot().segment == 3
    model.relink(0, 2, 90.0, (1.0, 2.0), 4.0)
    assert model.snapshot().discovered[0].ax is None  # 0 is tied to 2, not to the current segment 3
    model.relink(2, 3, -90.0, (3.0, 0.0), 2.0)
    snap = model.snapshot()
    d0 = snap.discovered[0]
    want = link_apply(link_compose((90.0, 1.0, 2.0), (-90.0, 3.0, 0.0)), d0.rx, d0.ry)
    assert (d0.ax, d0.ay) == pytest.approx(want, abs=0.01)
    assert d0.link_spread_m == pytest.approx(6.0)
    assert snap.discovered[1].link_spread_m == pytest.approx(2.0)
    assert sorted(seg for seg, _sp, _w, _pts in snap.linked_trails) == [0, 2]


def test_relinking_the_pair_backwards_is_the_same_link():
    model, _bus = _two_segments()
    model.relink(2, 0, *[90.0], (4.0, 1.0), 5.0)  # segment 2 -> 0 given: stored as its inverse
    d = model.snapshot().discovered[0]
    turn, dx, dy = link_inverse(90.0, 4.0, 1.0)
    assert (d.ax, d.ay) == pytest.approx(link_apply((turn, dx, dy), d.rx, d.ry), abs=0.01)


def test_a_second_relink_that_agrees_keeps_the_first_and_one_that_contradicts_removes_the_link():
    model, _bus = _two_segments()
    assert model.relink(0, 2, 10.0, (5.0, 0.0), 4.0) == "linked"
    first = model.snapshot().discovered[0]
    assert model.relink(0, 2, 14.0, (7.0, 1.0), 3.0) == "kept"  # within 15 deg and 4 + 3 m: no averaging
    assert model.snapshot().discovered[0] == first
    assert model.relink(0, 2, 60.0, (5.0, 0.0), 4.0) == "removed"  # 50 deg off: contradicts
    snap = model.snapshot()
    assert snap.discovered[0].ax is None and snap.linked_trails == () and snap.seg_links == ()
    assert model.relink(0, 2, 10.0, (5.0, 0.0), 4.0) == "refused"  # contradicted pairs stay apart this trial


def test_a_contradicting_shift_removes_the_link_too():
    model, _bus = _two_segments()
    model.relink(0, 2, 0.0, (5.0, 0.0), 2.0)
    assert model.relink(0, 2, 0.0, (5.0 + 2.0 + 2.0 + 0.5, 0.0), 2.0) == "removed"


def test_bad_relinks_are_refused():
    model, _bus = _two_segments()
    assert model.relink(0, 0, 0.0, (0.0, 0.0), 3.0) == "refused"
    assert model.relink(0, 7, 0.0, (0.0, 0.0), 3.0) == "refused"  # a segment that has not happened
    assert model.relink(0, 2, 0.0, (0.0, 0.0), 0.0) == "refused"


def test_a_new_trial_forgets_links_and_past_trails():
    model, bus = _two_segments()
    model.relink(0, 2, 0.0, (1.0, 0.0), 3.0)
    bus.publish(MatchStateChanged(ts_ns=99 * 10**9, state=MatchState.LOADING))
    bus.publish(_start(100.0))
    snap = model.snapshot()
    assert snap.seg_links == () and snap.linked_trails == () and snap.past_trails == () and snap.discovered == ()


def test_past_trails_keep_every_segment_for_the_review():
    model, bus = _two_segments()
    bus.publish(_status(30.0, PlayerStatus.CARRIED))
    snap = model.snapshot()
    assert [seg for seg, _pts in snap.past_trails] == [0, 2]
    assert math.isclose(snap.past_trails[1][1][-1][0], 40.0)


# ---- the view side (ui/around.py): a relinked find is drawn in the current frame, its error raised by the spread


def test_relinked_finds_are_drawn_where_the_link_puts_them_and_merged_ones_once():
    from deadbymapper.ui import around as ar

    model, _bus = _two_segments()
    before = model.snapshot()
    now, earlier, _faded = ar.current_finds(before.discovered, before.segment, before.walked_m)
    assert [d.segment for d in now] == [2] and [d.segment for d in earlier] == [0]  # not linked: counted only
    model.relink(0, 2, 180.0, (70.0, 0.0), 6.0)  # the old generator lands 20 m from the new one: no merge
    snap = model.snapshot()
    now, earlier, _faded = ar.current_finds(snap.discovered, snap.segment, snap.walked_m)
    assert sorted(d.segment for d in now) == [0, 2] and earlier == []
    items = {it["sp"]: it for it in ar.finds_view(now, snap.walked_m)}
    old = snap.discovered[0]
    assert (items[6.0]["x"], items[6.0]["y"]) == (round(old.ax, 1), round(old.ay, 1))
    assert ar.fade(0.0, 6.0) < ar.fade(0.0)  # the spread adds to the error: dimmer from the start
    # a pointer to a relinked generator: never a distance, never "first"
    arrows, nearest = ar.arrows_view(now, (40.0, 0.0), snap.walked_m, 5.0)
    back = [a for a in arrows if a["label"] == ""]
    assert back and not any(a["first"] or a["sure"] for a in back)
    # merged: drawn once
    gen_old, gen_new = before.discovered
    model2, _ = _two_segments()
    model2.relink(0, 2, 0.0, (gen_new.rx - gen_old.rx + 1.0, 0.0), 5.0)
    s2 = model2.snapshot()
    assert len(ar.current_finds(s2.discovered, s2.segment, s2.walked_m)[0]) == 1


def test_the_returning_trail_is_one_piece_per_segment_in_the_current_frame():
    from deadbymapper.ui import around as ar

    model, _bus = _two_segments()
    model.relink(0, 2, 90.0, (5.0, 5.0), 4.0)
    ((piece),) = ar.linked_view(model.snapshot().linked_trails)
    assert piece["seg"] == 0 and piece["sp"] == 4.0 and len(piece["pts"]) >= 2


def test_the_review_route_is_the_whole_trial_broken_where_it_broke_and_empty_without_a_route():
    from deadbymapper.ui import around as ar
    from deadbymapper.world.match_model import MatchSnapshot

    assert ar.review_view(MatchSnapshot()) == {}
    model, _bus = _two_segments()
    rv = ar.review_view(model.snapshot())
    assert [s["seg"] for s in rv["segs"]] == [0, 2] and rv["breaks"] == 1
    assert [s["linked"] for s in rv["segs"]] == [False, False]
    assert rv["start"] == rv["segs"][0]["pts"][0] and rv["end"] == rv["segs"][-1]["pts"][-1]
    assert len(rv["finds"]) == 2 and rv["box"][0] <= 1.0 and rv["box"][2] >= 39.0
    model.relink(0, 2, 0.0, (100.0, 0.0), 3.0)
    rv = ar.review_view(model.snapshot())
    assert rv["segs"][0]["linked"] is True and rv["segs"][0]["pts"][0]["x"] == pytest.approx(100.0, abs=0.5)
