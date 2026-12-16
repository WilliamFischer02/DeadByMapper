"""Automatic placement of a finished route (localization/route_autoplace.py, M16 lane placer)."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from deadbymapper.localization import route_autoplace as ap
from deadbymapper.localization.route_edit import Anchor, Gap, RouteEdit, RouteInput
from deadbymapper.world.map_model import Floor, MapData

W, H = 80.0, 60.0  # an L-shaped outline: no symmetry, so the outline alone prefers one turn
POLY = [(0, 0), (80, 0), (80, 30), (40, 30), (40, 60), (0, 60)]


def lmap(**kw) -> MapData:
    return MapData(id="t.l", name="L", realm="T", status="partial", width_m=W, height_m=H, bounds_polygon_m=POLY, **kw)


def walk(corners, speed=4.0, hz=10.0, t0=0.0):
    xs, ys = [corners[0][0]], [corners[0][1]]
    for (ax, ay), (bx, by) in pairwise(corners):
        n = max(int(math.hypot(bx - ax, by - ay) / speed * hz), 1)
        xs += list(np.linspace(ax, bx, n + 1)[1:])
        ys += list(np.linspace(ay, by, n + 1)[1:])
    x, y = np.array(xs, float), np.array(ys, float)
    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    return t0 + np.arange(len(x)) / hz, x, y, np.cumsum(step)


def turned(x, y, deg, dx=0.0, dy=0.0):
    r = math.radians(deg)
    return math.cos(r) * x - math.sin(r) * y + dx, math.sin(r) * x + math.cos(r) * y + dy


TRUTH = [(5, 5), (75, 5), (75, 25), (35, 25), (35, 55), (5, 55), (5, 10)]
GENS = [(75, 5), (35, 55)]


@pytest.fixture(scope="module")
def trial():
    """The truth walked along the L; the recorded route is the same walk in a frame turned by 130 deg."""
    t, x, y, length = walk(TRUTH)
    rx, ry = turned(x - x[0], y - y[0], 130.0)
    stops = []
    for gx, gy in GENS:
        i = int(np.argmin(np.hypot(x - gx, y - gy)))
        stops.append((float(t[i]), float(t[i]) + 10.0, "generator"))
    return RouteInput(t, rx, ry, length, (), tuple(stops)), x, y


def miss(p: ap.Placed, x, y) -> float:
    return float(np.median(np.hypot(p.x - x, p.y - y)))


def test_best_first_shares_and_deterministic(trial):
    inp, x, y = trial
    learned = [{"kind": "generator", "x": gx, "y": gy, "sigma": 2.0, "weight": 1.0} for gx, gy in GENS]
    a = ap.propose_placed(inp, lmap(), learned)
    b = ap.propose_placed(inp, lmap(), learned)
    assert a and [p.proposal for p in a] == [p.proposal for p in b]
    shares = [p.proposal.share for p in a]
    assert shares == sorted(shares, reverse=True) and sum(shares) <= 1.0 + 1e-6
    assert miss(a[0], x, y) < 8.0  # the L fits one way inside the outline, with both generators on their places
    assert all(an.source == "auto" for an in a[0].proposal.edit.anchors)
    assert any("generators on expected places" in r for r in a[0].proposal.reasons)


def test_player_anchors_are_kept_untouched_and_obeyed(trial):
    inp, x, y = trial
    i, j = 40, len(x) - 60
    anchors = (Anchor(float(inp.t[i]), "corner", float(x[i]), float(y[i]), locked=True),
               Anchor(float(inp.t[j]), "point", float(x[j]), float(y[j])))  # fmt: skip
    got = ap.propose_placed(inp, lmap(), [], RouteEdit(anchors=anchors))
    assert got
    for p in got:
        player = [a for a in p.proposal.edit.anchors if a.source == "player"]
        assert player == list(anchors) and all(a is b for a, b in zip(player, anchors, strict=True))
    assert miss(got[0], x, y) < 4.0
    assert any("Keeps your 2 points" in r for r in got[0].proposal.reasons)


def test_a_carry_makes_pieces_placed_on_their_own(trial):
    """After a carry the recorded heading is 120 deg wrong: the pieces are placed separately, each one right."""
    inp, x, y = trial
    n = len(inp.t)
    i0, i1 = int(0.45 * n), int(0.45 * n) + 40
    rx, ry = inp.x.copy(), inp.y.copy()
    rx[i1:], ry[i1:] = turned(inp.x[i1:] - inp.x[i1], inp.y[i1:] - inp.y[i1], 120.0, inp.x[i0], inp.y[i0])
    rx[i0:i1], ry[i0:i1] = inp.x[i0], inp.y[i0]
    gap = Gap(float(inp.t[i0]), float(inp.t[i1]), "carry", 20.0)
    carried = RouteInput(inp.t, rx, ry, inp.length, (gap,), inp.stops)
    anchors = tuple(Anchor(float(inp.t[k]), "point", float(x[k]), float(y[k])) for k in (i1 + 30, n - 20))
    got = ap.propose_placed(carried, lmap(), [], RouteEdit(anchors=anchors))
    assert got and len(got[0].pieces) == 2
    b = got[0]
    a0, a1 = b.pieces[1]
    assert float(np.median(np.hypot(b.x[a0:a1] - x[a0:a1], b.y[a0:a1] - y[a0:a1]))) < 4.0
    assert any("carry" in r for r in b.proposal.reasons)


def test_nothing_to_say_is_an_empty_answer(trial):
    inp, _x, _y = trial
    two = lmap(floors=[Floor(id="ground", name="G"), Floor(id="upper", name="U")])
    assert ap.propose(inp, two, {}) == ()
    assert ap.propose(inp, lmap(), {"waiting_for": "floors"}) == ()
    assert ap.propose(inp, MapData(id="a.b", name="B", realm="A", status="stub"), {}) == ()
    bad = RouteInput(inp.t, inp.x * np.nan, inp.y, inp.length)
    assert ap.propose(bad, lmap(), {}) == ()
    assert ap.propose(RouteInput(inp.t[:1], inp.x[:1], inp.y[:1], inp.length[:1]), lmap(), None) == ()
    assert ap.ask_next(bad, lmap(), {}) is None


def test_learned_places_from_the_raw_entry():
    g = {"kind": "generator", "sigma": 2, "weight": 1}
    entry = {"generators": [{**g, "x": 1, "y": 2, "members": ["s#0"]}, {**g, "x": 5, "y": 6, "members": ["s#1"]}]}
    assert ap.learned_places(entry) == []  # one trial behind each: not without ``exclude``
    assert [c["x"] for c in ap.learned_places(entry, exclude="s#0")] == [5]
    assert [c["x"] for c in ap.learned_places(entry, exclude=("s", 0))] == []  # (session, start_ns): the whole session
    assert ap.learned_places({"waiting_for": "floors"}) is None
    assert ap.learned_places(None) == [] and ap.learned_places({}) == [] and ap.learned_places("x") == []


def test_every_term_can_be_switched_off(trial):
    inp, _x, _y = trial
    for name in ("outline", "gates", "learned", "links", "anchors"):
        terms = ap.Terms(**{name: 0.0})
        assert ap.propose_placed(inp, lmap(), [], None, terms=terms)


def test_ask_next_asks_a_showable_moment_outside_gaps_and_stops_when_fixed(trial):
    inp, x, y = trial
    gap = Gap(float(inp.t[300]), float(inp.t[340]), "carry", 10.0)
    g_inp = RouteInput(inp.t, inp.x, inp.y, inp.length, (gap,), inp.stops)
    q = ap.ask_next(g_inp, lmap(), [], showable=lambda t: t > 5.0)
    assert q is not None and q.t > 5.0 and not gap.t0 - 0.5 <= q.t <= gap.t1 + 0.5 and q.why
    # a generator stop is a moment the player recognises: the first question of an untouched piece
    assert any(abs(q.t - (s[0] + 1.0)) < 1e-6 for s in inp.stops) or q.spread_m >= ap.ASK_SPREAD_M
    # with the route pinned at both ends of each piece nothing is left to ask
    pins = []
    for i0, i1 in g_inp.pieces:
        for k in (i0 + 5, i1 - 5, (i0 + i1) // 2):
            pins.append(Anchor(float(inp.t[k]), "point", float(x[k]), float(y[k]), 1.0))
    assert ap.ask_next(g_inp, lmap(), [], RouteEdit(anchors=tuple(pins))) is None


def test_auto_place_stays_off():
    from deadbymapper.localization import layout_learning

    assert layout_learning.AUTO_PLACE is False


def test_a_trial_is_not_placed_by_its_own_earlier_placement(trial):
    """Places that only this trial's placement made: the same proposals with and without them when ``exclude`` names
    the trial, and without ``exclude`` a place needs two trials behind it."""
    inp, _x, _y = trial
    g = {"kind": "generator", "sigma": 2.0, "weight": 1.0}
    own = {"generators": [{**g, "x": gx, "y": gy, "members": ["sess#0"]} for gx, gy in GENS]}
    bare = ap.propose(inp, lmap(), {"generators": []}, exclude=("sess", 123))
    assert bare
    assert ap.propose(inp, lmap(), own, exclude=("sess", 123)) == bare
    assert ap.propose(inp, lmap(), own, exclude="sess#0") == bare
    assert ap.propose(inp, lmap(), own) == bare  # forgotten exclude: one trial behind a place is not enough
    shared = {"generators": [{**g, "x": gx, "y": gy, "members": ["sess#0", "other#0"]} for gx, gy in GENS]}
    kept = ap.learned_places(shared, exclude=("sess", 123))
    assert [c["members"] for c in kept] == [["other#0"], ["other#0"]] and kept[0]["weight"] == pytest.approx(0.5)
    assert len(ap.learned_places(shared)) == 2


def test_an_escape_through_the_hatch_is_not_forced_to_the_wall():
    """ "escaped" with the gates open: the route may end anywhere inside (the hatch) - the end stays where the walk
    put it, 15 m from every wall."""
    truth = [*TRUTH, (20, 15)]
    t, x, y, length = walk(truth)
    rx, ry = turned(x - x[0], y - y[0], 130.0)
    stops = []
    for gx, gy in GENS:
        i = int(np.argmin(np.hypot(x - gx, y - gy)))
        stops.append((float(t[i]), float(t[i]) + 10.0, "generator"))
    inp = RouteInput(t, rx, ry, length, (), tuple(stops), exit_t=float(t[int(0.8 * len(t))]), escaped=True)
    learned = [{"kind": "generator", "x": gx, "y": gy, "sigma": 2.0, "weight": 1.0} for gx, gy in GENS]
    got = ap.propose_placed(inp, lmap(), learned)
    assert got
    assert math.hypot(got[0].x[-1] - 20.0, got[0].y[-1] - 15.0) < 6.0
    assert float(np.median(np.hypot(got[0].x - x, got[0].y - y))) < 8.0


def _carried(inp, turn_deg, heading_sigma):
    n = len(inp.t)
    i0, i1 = int(0.45 * n), int(0.45 * n) + 40
    rx, ry = inp.x.copy(), inp.y.copy()
    rx[i1:], ry[i1:] = turned(inp.x[i1:] - inp.x[i1], inp.y[i1:] - inp.y[i1], turn_deg, inp.x[i0], inp.y[i0])
    rx[i0:i1], ry[i0:i1] = inp.x[i0], inp.y[i0]
    gap = Gap(float(inp.t[i0]), float(inp.t[i1]), "carry", 20.0, 12.0, heading_sigma)
    return RouteInput(inp.t, rx, ry, inp.length, (gap,), inp.stops), i0, i1


HEADING = ap.Terms(gap_heading=1.0)  # round 2's kept heading: built, measured, OFF by default


def test_the_kept_heading_is_off_by_default():
    assert ap.DEFAULT_TERMS.gap_heading == 0.0 and ap.SOFT_RADIAL is False


def test_the_kept_heading_carries_a_piece_nobody_placed(trial, monkeypatch):
    """The counted heading survives the carry (Gap.heading_sigma): two points in the first piece place the second one
    too - its turn is the first piece's, its start within the soft limit of where the carry began."""
    inp, x, y = trial
    monkeypatch.setattr(ap, "SOFT_RADIAL", True)
    carried, i0, _i1 = _carried(inp, 0.0, 14.0)
    anchors = tuple(Anchor(float(inp.t[k]), "point", float(x[k]), float(y[k])) for k in (20, i0 - 20))
    got = ap.propose_placed(carried, lmap(), [], RouteEdit(anchors=anchors), terms=HEADING)
    assert got and len(got[0].pieces) == 2
    a0, a1 = got[0].pieces[1]
    assert float(np.median(np.hypot(got[0].x[a0:a1] - x[a0:a1], got[0].y[a0:a1] - y[a0:a1]))) < 8.0


def test_a_lost_heading_marked_kept_is_still_placed_by_the_players_points(trial, monkeypatch):
    """The heading was NOT kept (120 deg off) although the gap says so: the outlier share lets the player's points
    win."""
    inp, x, y = trial
    monkeypatch.setattr(ap, "SOFT_RADIAL", True)
    carried, _i0, i1 = _carried(inp, 120.0, 14.0)
    n = len(inp.t)
    anchors = tuple(Anchor(float(inp.t[k]), "point", float(x[k]), float(y[k])) for k in (i1 + 30, n - 20))
    got = ap.propose_placed(carried, lmap(), [], RouteEdit(anchors=anchors), terms=HEADING)
    a0, a1 = got[0].pieces[1]
    assert float(np.median(np.hypot(got[0].x[a0:a1] - x[a0:a1], got[0].y[a0:a1] - y[a0:a1]))) < 4.0


def test_proposals_hand_out_plain_floats_and_ask_next_takes_windows(trial):
    inp, _x, _y = trial
    learned = [{"kind": "generator", "x": gx, "y": gy, "sigma": 2.0, "weight": 1.0, "members": ["a#0", "b#0"]}
               for gx, gy in GENS]  # fmt: skip
    props = ap.propose(inp, lmap(), learned)
    assert props
    e = props[0].edit
    assert all(type(v) is float for v in (e.x0, e.y0, e.psi, e.scale, props[0].share))
    assert all(type(v) is float for a in e.anchors for v in (a.t, a.x, a.y))
    t0, t1 = float(inp.t[0]), float(inp.t[-1])
    q = ap.ask_next(inp, lmap(), learned, showable=[(t0 + 0.6 * (t1 - t0), t1)])
    assert q is None or (type(q.t) is float and q.t >= t0 + 0.6 * (t1 - t0))


def test_ask_next_raises_on_failure_and_propose_does_not(trial, monkeypatch):
    inp, _x, _y = trial

    def boom(*_a, **_k):
        raise ValueError("boom")

    monkeypatch.setattr(ap, "_run", boom)
    assert ap.propose(inp, lmap(), []) == ()
    with pytest.raises(ValueError):
        ap.ask_next(inp, lmap(), [])


def test_the_share_calibration_keeps_the_order():
    raw = np.linspace(0.001, 0.999, 400)
    cal = [ap._calibrated(float(p)) for p in raw]
    assert all(b > a for a, b in pairs(cal))


def pairs(v):
    return zip(v, v[1:], strict=False)
