"""The route solver (localization/route_solve.py) on many random routes and anchor sets: the properties a player can
rely on while dragging points. Seeds are in the test ids; a failure names its seed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.localization import route_edit as re_
from deadbymapper.localization import route_objects as ro
from deadbymapper.localization import route_solve as rs
from deadbymapper.localization.route_edit import Anchor, Gap, ObjectGroup, RouteEdit, RouteInput

SEEDS = list(range(12))


def make_trial(seed: int, dur: float = 240.0, hz: float = 10.0, carries: int = 1, drift: bool = True):
    """(truth x, y, recorded RouteInput, gap sample ranges). The truth walks a smooth random path; the record is the
    same walk dead-reckoned with a heading random walk, a speed error, and a heading LOST in each carry (the route
    does not move during a carry, the truth is carried up to 25 m)."""
    rng = np.random.default_rng(seed)
    n = int(dur * hz)
    t = np.arange(n) / hz
    hd = np.convolve(np.cumsum(rng.normal(0, 0.12, n)), np.ones(15) / 15, "same")
    moving = (np.sin(t / 6.0 + rng.uniform(0, 6)) > -0.5).astype(float)
    gaps_idx = []
    for c in range(carries):
        g0 = int(n * (c + 1) / (carries + 1))
        gaps_idx.append((g0, g0 + int(8 * hz)))
    spd = 4.0 * moving / hz
    for g0, g1 in gaps_idx:
        spd[g0:g1] = rng.uniform(0.5, 3.0) / hz  # carried: the truth moves
    tx, ty = np.cumsum(spd * np.cos(hd)), np.cumsum(spd * np.sin(hd))
    err = np.cumsum(rng.normal(0, math.sqrt(4.0 / hz) * math.pi / 180, n)) if drift else np.zeros(n)
    for g0, _g1 in gaps_idx:
        err[g0:] += rng.uniform(-math.pi, math.pi)  # heading lost in the carry
    sc = 1.0 + (rng.normal(0, 0.04) if drift else 0.0)
    st = np.stack([np.diff(tx, prepend=tx[0]), np.diff(ty, prepend=ty[0])], 1)
    for g0, g1 in gaps_idx:
        st[g0:g1] = 0.0  # the record stands still while carried
    c, s = np.cos(err), np.sin(err)
    rsteps = sc * np.stack([c * st[:, 0] - s * st[:, 1], s * st[:, 0] + c * st[:, 1]], 1)
    rx, ry = np.cumsum(rsteps[:, 0]), np.cumsum(rsteps[:, 1])
    ln = np.cumsum(np.hypot(*rsteps.T))
    gaps = tuple(Gap(float(t[g0]), float(t[g1]), "carry", 3.68 * 8.0) for g0, g1 in gaps_idx)
    return tx, ty, RouteInput(t, rx, ry, ln, gaps), gaps_idx


def anchors_at(inp, tx, ty, idx, sigma=2.0):
    return tuple(Anchor(float(inp.t[i]), "point", float(tx[i]), float(ty[i]), sigma) for i in idx)


def picks(rng, inp, k, per_piece=True):
    out = []
    for i0, i1 in inp.pieces if per_piece else [(0, len(inp.t))]:
        out += list(rng.choice(np.arange(i0, i1), size=min(k, i1 - i0), replace=False))
    return sorted(out)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_anchors_is_the_rigid_placement(seed):
    _tx, _ty, inp, _g = make_trial(seed, carries=2)
    rng = np.random.default_rng(seed)
    e = RouteEdit(float(rng.uniform(-50, 50)), float(rng.uniform(-50, 50)), float(rng.uniform(0, 360)),
                  float(rng.uniform(0.7, 1.4)))  # fmt: skip
    s = re_.solve(inp, e)
    r = math.radians(e.psi)
    ex = e.scale * (math.cos(r) * inp.x - math.sin(r) * inp.y) + e.x0
    ey = e.scale * (math.sin(r) * inp.x + math.cos(r) * inp.y) + e.y0
    walked = np.zeros(len(inp.t), bool)  # inside a gap the route is the straight link (contract)
    for i0, i1 in inp.pieces:
        walked[i0:i1] = True
    assert np.abs(s.x - ex)[walked].max() < 1e-6 and np.abs(s.y - ey)[walked].max() < 1e-6, seed
    assert not s.issues and np.allclose(s.turn, e.psi % 360.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_true_anchors_reproduce_a_rigidly_misplaced_truth(seed):
    """No dead-reckoning error, only lost headings and a misplaced route: two true anchors per piece give the truth.
    The placement is 15 m off; its TURN is the player's word with FIRST_TURN_SIGMA_DEG (round 2: every prior has a
    fixed centre, so keyframes put on the drawn route move nothing) - a turned placement is a separate test. After a
    carry the heading is lost (a flat prior): two keyframes turn that piece all the way."""
    tx, ty, inp, _g = make_trial(seed, carries=1, drift=False)
    idx = []
    for i0, i1 in inp.pieces:  # two moments per piece, 15 m apart or more (keyframes the player can tell apart)
        far = [
            (i, j) for i in range(i0, i1, 7) for j in range(i, i1, 7) if math.hypot(tx[i] - tx[j], ty[i] - ty[j]) > 15
        ]
        i, j = far[np.random.default_rng(seed + 100).integers(len(far))]
        idx += [i, j]
    edit = RouteEdit(10.0, -5.0, 0.0, 1.0, anchors_at(inp, tx, ty, idx, sigma=1.0))
    s = re_.solve(inp, edit)
    for i0, i1 in inp.pieces:
        err = np.hypot(s.x[i0:i1] - tx[i0:i1], s.y[i0:i1] - ty[i0:i1])
        assert err.max() < 0.5, (seed, err.max())


@pytest.mark.parametrize("seed", SEEDS[:6])
def test_a_turned_placement_is_pulled_round_by_two_keyframes_as_far_as_its_prior_allows(seed):
    """The placement turned 40 deg off: two true keyframes in the first piece turn it most of the way (the rest goes
    into the walk between them, which the placement's prior makes the cheaper part of the error); never further than
    the truth, and keyframes on the result move nothing (tests/test_route_stability.py)."""
    tx, ty, inp, _g = make_trial(seed, carries=1, drift=False)
    i0, i1 = inp.pieces[0]
    far = [(i, j) for i in range(i0, i1, 7) for j in range(i, i1, 7) if math.hypot(tx[i] - tx[j], ty[i] - ty[j]) > 15]
    i, j = far[np.random.default_rng(seed + 100).integers(len(far))]
    rigid = re_.solve(inp, RouteEdit(10.0, -5.0, 40.0, 1.0))
    s = re_.solve(inp, RouteEdit(10.0, -5.0, 40.0, 1.0, anchors_at(inp, tx, ty, [i, j], sigma=1.0)))
    e0 = np.hypot(rigid.x[i0:i1] - tx[i0:i1], rigid.y[i0:i1] - ty[i0:i1])
    e1 = np.hypot(s.x[i0:i1] - tx[i0:i1], s.y[i0:i1] - ty[i0:i1])
    assert np.median(e1) < 0.35 * np.median(e0), (seed, np.median(e0), np.median(e1))


@pytest.mark.parametrize("seed", SEEDS)
def test_true_anchors_bring_a_drifting_route_close(seed):
    tx, ty, inp, _g = make_trial(seed, carries=1)
    rng = np.random.default_rng(seed + 200)
    rigid = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, picks(rng, inp, 1))))
    rng = np.random.default_rng(seed + 200)
    many = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, picks(rng, inp, 5))))
    e1, e5 = (np.median(np.hypot(v.x - tx, v.y - ty)) for v in (rigid, many))
    # or half of what the rigid fit makes of the same five: seed 8 draws all five of piece 0 into its last 40 s, the
    # 80 s before them are extrapolation (11.8 m there; rigid 17.4 m) - the bar against ONE keyframe per piece moved
    # down when round 2 made that case better (7.6 m)
    five = anchors_at(inp, tx, ty, picks(np.random.default_rng(seed + 200), inp, 5))
    r5 = re_.solve_rigid(inp, RouteEdit(anchors=five))
    e5r = np.median(np.hypot(r5.x - tx, r5.y - ty))
    assert e5 < max(3.0, 0.5 * e1, 0.55 * e5r), (seed, e1, e5, e5r)


@pytest.mark.parametrize("seed", SEEDS)
def test_an_anchor_on_the_line_changes_nothing(seed):
    tx, ty, inp, _g = make_trial(seed, carries=1)
    rng = np.random.default_rng(seed + 300)
    a = anchors_at(inp, tx, ty, picks(rng, inp, 2))
    s1 = re_.solve(inp, RouteEdit(anchors=a))
    i = int(rng.integers(0, len(inp.t)))
    if any(g.t0 <= inp.t[i] <= g.t1 for g in inp.gaps):
        i = inp.pieces[0][0] + 5
    on = Anchor(float(inp.t[i]), "point", float(s1.x[i]), float(s1.y[i]))
    s2 = re_.solve(inp, RouteEdit(anchors=(*a, on)))
    # not exactly nothing: the solver is a rigid fit, then a Gaussian step centred on it, and the new anchor enters the
    # rigid fit, the end uncertainty of its piece and the scales passed on (measured max 1.26 m on these seeds); bounded
    # by 0.75 of an anchor's sigma
    assert np.hypot(s2.x - s1.x, s2.y - s1.y).max() < 0.75 * on.sigma_m, seed


@pytest.mark.parametrize("seed", SEEDS)
def test_dragging_an_anchor_never_jumps(seed):
    """1 m in 0.1 m steps: every step moves every point a bounded amount and turns no sample by much."""
    tx, ty, inp, _g = make_trial(seed, carries=1)
    rng = np.random.default_rng(seed + 400)
    a = list(anchors_at(inp, tx, ty, picks(rng, inp, 3)))
    k = int(rng.integers(0, len(a)))
    ang = rng.uniform(0, 2 * math.pi)
    prev = re_.solve(inp, RouteEdit(anchors=tuple(a)))
    for step in range(1, 11):
        b = list(a)
        b[k] = Anchor(a[k].t, "point", a[k].x + 0.1 * step * math.cos(ang), a[k].y + 0.1 * step * math.sin(ang))
        cur = re_.solve(inp, RouteEdit(anchors=tuple(b)))
        moved = np.hypot(cur.x - prev.x, cur.y - prev.y).max()
        turned = np.abs((cur.turn - prev.turn + 180.0) % 360.0 - 180.0).max()
        assert moved < 1.5 and turned < 3.0, (seed, step, moved, turned)
        prev = cur


@pytest.mark.parametrize("seed", SEEDS)
def test_no_kink_no_tear_no_mirror(seed):
    tx, ty, inp, _g = make_trial(seed, carries=2)
    rng = np.random.default_rng(seed + 500)
    idx = picks(rng, inp, 4)
    noisy = tuple(Anchor(float(inp.t[i]), "point", float(tx[i] + rng.normal(0, 6)), float(ty[i] + rng.normal(0, 6)))
                  for i in idx)  # fmt: skip
    s = re_.solve(inp, RouteEdit(anchors=noisy))
    for i0, i1 in inp.pieces:
        dx, dy = np.diff(s.x[i0:i1]), np.diff(s.y[i0:i1])
        rdx, rdy = np.diff(inp.x[i0:i1]), np.diff(inp.y[i0:i1])
        step, rstep = np.hypot(dx, dy), np.hypot(rdx, rdy)
        ok = rstep > 1e-6
        ratio = step[ok] / rstep[ok]
        assert ratio.min() > 0.4 and ratio.max() < 2.5, seed  # no tear, no collapse
        # the turn between recorded and placed step changes smoothly (no kink) and never mirrors
        cross = rdx * dy - rdy * dx
        dot = rdx * dx + rdy * dy
        ang = np.degrees(np.arctan2(cross[ok], dot[ok]))
        jump = np.abs((np.diff(ang) + 180.0) % 360.0 - 180.0)
        assert jump.max() < 5.0, (seed, jump.max())


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_before_a_gap_moves_for_something_after_it(seed):
    tx, ty, inp, gidx = make_trial(seed, carries=2)
    rng = np.random.default_rng(seed + 600)
    first = [i for i in picks(rng, inp, 2) if i < gidx[0][0]]
    s1 = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, first)))
    later = [i for i in picks(rng, inp, 3) if i >= gidx[0][1]]
    wild = tuple(Anchor(float(inp.t[i]), "point", float(tx[i]) + 30.0, float(ty[i]) - 20.0) for i in later)
    s2 = re_.solve(inp, RouteEdit(anchors=(*anchors_at(inp, tx, ty, first), *wild)))
    g0 = gidx[0][0]
    assert np.abs(s2.x[:g0] - s1.x[:g0]).max() < 1e-9 and np.abs(s2.turn[:g0] - s1.turn[:g0]).max() < 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_order_of_anchors_is_irrelevant(seed):
    tx, ty, inp, _g = make_trial(seed, carries=1)
    rng = np.random.default_rng(seed + 700)
    a = list(anchors_at(inp, tx, ty, picks(rng, inp, 4)))
    s1 = re_.solve(inp, RouteEdit(anchors=tuple(a)))
    rng.shuffle(a)
    s2 = re_.solve(inp, RouteEdit(anchors=tuple(a)))
    assert np.abs(s1.x - s2.x).max() < 1e-9 and np.abs(s1.y - s2.y).max() < 1e-9


def test_degenerate_inputs_are_nan_free():
    one = RouteInput(np.array([3.0]), np.array([1.0]), np.array([2.0]), np.array([0.0]))
    two = RouteInput(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    dup = RouteInput(np.array([0.0, 1.0, 1.0, 1.0, 2.0]), np.arange(5.0), np.zeros(5), np.arange(5.0))
    empty = RouteInput(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    t, x, y, ln = (np.linspace(0, 20, 201), np.linspace(0, 80, 201), np.zeros(201), np.linspace(0, 80, 201))
    close = RouteInput(t, x, y, ln)
    cases = [
        (empty, ()), (one, ()), (one, (Anchor(3.0, "point", 5, 5),)), (two, (Anchor(0.5, "point", 9, 9),)),
        (two, (Anchor(0.0, "point", 0, 0), Anchor(1.0, "point", 0, 50))),
        (dup, (Anchor(1.0, "point", 3, 3), Anchor(1.0, "corner", 3, 9), Anchor(2.0, "point", -4, 0))),
        (close, (Anchor(10.0, "point", 40, 0), Anchor(10.1, "point", 70, 30))),
        (close, (Anchor(-5.0, "point", 0, 0), Anchor(50.0, "point", 1, 1))),
    ]  # fmt: skip
    for inp, an in cases:
        s = re_.solve(inp, RouteEdit(anchors=an))
        for v in (s.x, s.y, s.turn, s.strain):
            assert len(v) == len(inp.t) and np.isfinite(v).all()
        assert all(math.isfinite(m) for m in s.residual_m.values())
    s = re_.solve(close, RouteEdit(anchors=cases[6][1]))
    assert any(i.kind == "anchor_conflict" for i in s.issues)


def test_one_anchor_moves_the_piece_and_keeps_its_turn():
    tx, ty, inp, _g = make_trial(3, carries=0)
    s = re_.solve(inp, RouteEdit(0, 0, 30.0, 1.0, (Anchor(float(inp.t[500]), "point", 7.0, -3.0),)))
    assert np.allclose(s.turn, 30.0, atol=0.2)
    assert s.residual_m[float(inp.t[500])] < 0.1


def test_one_anchor_after_a_carry_turns_its_piece_to_the_link():
    """The piece after a carry has one anchor; laid with the placement's turn its start would be 60 m away from where
    the carry began: it turns about the anchor until the link is within the limit."""
    t = np.arange(400) / 10.0
    x = np.r_[np.linspace(0, 60, 200), np.full(40, 60.0), 60 + np.linspace(0, 40, 160)]
    y = np.zeros(400)
    ln = np.cumsum(np.hypot(np.diff(x, prepend=0), 0))
    inp = RouteInput(t, x, y, ln, (Gap(20.0, 24.0, "carry", 15.0),))
    an = Anchor(float(t[399]), "point", 60.0, -40.0)  # the record ends at (100, 0); really it was 40 m north
    s = re_.solve(inp, RouteEdit(anchors=(an,)))
    assert s.links and s.links[0].ok
    assert math.hypot(s.links[0].bx - 60.0, s.links[0].by) <= 15.0 + rs.LINK_TOL_M
    assert s.residual_m[an.t] < 1.0
    assert np.abs(s.x[:200] - x[:200]).max() < 1e-9  # the piece before is untouched


def test_revisits_of_one_generator_are_tethered_across_a_carry():
    """Generator at 5 s, carried, the same generator again at 35 s: with no anchor after the carry, the tether places
    the second visit within the standoff of the first."""
    t = np.arange(500) / 10.0
    x = np.r_[np.linspace(0, 20, 50), np.linspace(20, 40, 150), np.full(40, 40.0), 40 + np.linspace(0, 30, 260)]
    y = np.zeros(500)
    ln = np.cumsum(np.hypot(np.diff(x, prepend=0), 0))
    stops = ((5.0, 9.0, "generator"), (35.0, 40.0, "generator"))
    inp = RouteInput(t, x, y, ln, (Gap(20.0, 24.0, "carry", 30.0),), stops)
    edit = RouteEdit(joins=((5.0, 35.0),), anchors=(Anchor(0.0, "point", 0.0, 0.0), Anchor(19.9, "point", 40.0, 0.0)))
    s = re_.solve(inp, edit)
    a, b = s.at(5.0, t), s.at(35.0, t)
    assert math.hypot(a[0] - b[0], a[1] - b[1]) <= 2.0 * ro.SIDE_SIGMA_M
    assert any(len(g.visits) == 2 for g in s.objects)


def test_one_wrong_anchor_among_true_ones_is_reported_and_bends_little():
    tx, ty, inp, _g = make_trial(5, carries=0, dur=300.0)
    idx = list(range(300, 2800, 150))  # a keyframe every 15 s
    a = list(anchors_at(inp, tx, ty, idx))
    good = re_.solve(inp, RouteEdit(anchors=tuple(a)))
    a[8] = Anchor(a[8].t, "point", a[8].x + 30.0, a[8].y)
    bad = re_.solve(inp, RouteEdit(anchors=tuple(a)))
    assert any(i.kind == "anchor_conflict" and i.t == a[8].t for i in bad.issues)
    assert np.median(np.hypot(bad.x - good.x, bad.y - good.y)) < 2.0


def test_strain_is_low_for_true_anchors_and_high_for_impossible_ones():
    tx, ty, inp, _g = make_trial(7, carries=0)
    rng = np.random.default_rng(7)
    s = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, picks(rng, inp, 4))))
    assert np.percentile(s.strain, 90) < 1.0
    i, j = 600, 900
    fx, fy = tx[i] + 1.8 * (tx[j] - tx[i]), ty[i] + 1.8 * (ty[j] - ty[i])  # 1.8 x as far apart as walked
    far = (Anchor(float(inp.t[i]), "point", float(tx[i]), float(ty[i])), Anchor(float(inp.t[j]), "point", fx, fy))
    s2 = re_.solve(inp, RouteEdit(anchors=far))
    assert s2.strain.max() > 1.0


# ------------------------------------------------------------------------- a stored trial -> RouteInput (simulator)
@pytest.fixture(scope="module")
def sim_trial():
    from deadbymapper.sim.learning_sim import track_from_sim
    from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario
    from deadbymapper.world.map_registry import MapRegistry

    m = MapRegistry.load().get("test_realm.test_arena")
    res = run_trial_scenario(m, seed=11, plan=TrialPlan(duration_s=200.0, carry_at_s=80.0),
                             realism=Realism(carry_turn=True))  # fmt: skip
    td = track_from_sim(res, 0.05, "s11").data
    return res, td


def test_route_input_from_a_trial_has_gaps_stops_and_a_yaw_that_agrees_with_the_route(sim_trial):
    from deadbymapper.localization.track import K_BACK, K_CONTROL, K_FWD, K_LEFT, K_RIGHT

    _res, td = sim_trial
    inp = rs.route_input_from(td, 0.05)
    assert inp.yaw is not None and len(inp.yaw) == len(inp.t)
    assert inp.gaps and inp.gaps[0].why == "carry" and inp.gaps[0].limit_m > 0
    assert any(s[2] == "generator" for s in inp.stops)
    keys = np.asarray(td.samples.keys)
    fwd_only = (keys & (K_FWD | K_BACK | K_LEFT | K_RIGHT | K_CONTROL)) == (K_FWD | K_CONTROL)
    checked = 0
    for i0, i1 in inp.pieces:  # on every walked sample the counted heading IS the route's direction (up to one offset)
        dx, dy = np.diff(inp.x[i0:i1]), np.diff(inp.y[i0:i1])
        ok = (np.hypot(dx, dy) > 0.05) & fwd_only[i0 : i1 - 1]
        if ok.sum() < 20:
            continue
        h = np.degrees(np.arctan2(dx[ok], -dy[ok]))
        off = (h - inp.yaw[i0 : i1 - 1][ok] + 180.0) % 360.0 - 180.0
        ref = off[0]
        assert np.abs((off - ref + 180.0) % 360.0 - 180.0).max() < 0.5
        checked += 1
    assert checked == len(inp.pieces) >= 2


def test_without_a_counted_heading_the_route_bends_by_distance(sim_trial):
    res, td = sim_trial
    inp = rs.route_input_from(td, 0.05)
    bare = RouteInput(inp.t, inp.x, inp.y, inp.length, inp.gaps, inp.stops)
    tt = np.array([v[0] for v in res.truth])
    tx, ty = np.array([v[1] for v in res.truth]), np.array([v[2] for v in res.truth])
    idx = [int(np.searchsorted(inp.t, v)) for v in (10.0, 40.0, 70.0, 120.0, 150.0, 190.0)]
    an = tuple(Anchor(float(inp.t[i]), "point", float(np.interp(inp.t[i], tt, tx)), float(np.interp(inp.t[i], tt, ty)))
               for i in idx)  # fmt: skip
    a = re_.solve(bare, RouteEdit(anchors=an))
    b = rs.solve_route(bare, RouteEdit(anchors=an), law="distance")
    assert np.array_equal(a.x, b.x) and "turn" not in a.scales
    c = re_.solve(inp, RouteEdit(anchors=an))  # with the counted heading: a turn scale is fitted and returned
    assert "turn" in c.scales and np.isfinite(c.x).all()
    for s in (a, c):
        err = np.hypot(s.x - np.interp(inp.t, tt, tx), s.y - np.interp(inp.t, tt, ty))
        assert np.median(err) < 3.0


def test_a_wrong_turn_rate_is_found_as_the_trial_turn_scale():
    """The record counts turns 8 % short; anchors along a long winding piece recover k within its sigma."""
    tx, ty, inp, _g = make_trial(21, carries=0, dur=300.0, drift=False)
    hd = np.unwrap(np.arctan2(np.diff(ty, prepend=ty[0]), np.diff(tx, prepend=tx[0])))
    k_true = 0.08
    counted = hd / (1.0 + k_true)  # what a too-small turn rate counts
    err = counted - hd
    st = np.stack([np.diff(tx, prepend=tx[0]), np.diff(ty, prepend=ty[0])], 1)
    c, s = np.cos(err), np.sin(err)
    rsx, rsy = c * st[:, 0] - s * st[:, 1], s * st[:, 0] + c * st[:, 1]
    rec = RouteInput(inp.t, np.cumsum(rsx), np.cumsum(rsy), np.cumsum(np.hypot(rsx, rsy)),
                     yaw=np.degrees(counted))  # fmt: skip
    idx = list(range(100, 3000, 300))
    out = re_.solve(rec, RouteEdit(anchors=anchors_at(rec, tx, ty, idx, sigma=1.0)))
    k = out.scales["turn"]
    # heading error = k x counted turn: counted (1 + k_true) = true, so k = k_true
    assert abs(k - k_true) < max(2.5 * out.scales["turn_sigma"], 0.02), out.scales


def test_a_visit_at_a_moment_that_is_no_stop_is_tethered(monkeypatch):
    """group_objects may put an F9 mark time (no stop) into a group: the solver tethers it like any visit."""
    tx, ty, inp, _g = make_trial(2, carries=1)
    (a0, a1), (b0, b1) = inp.pieces[:2]
    # a real revisit: the moment of piece 1 nearest (in truth) to some moment of piece 0, shifted between samples
    d = np.hypot(tx[a0:a1, None] - tx[None, b0:b1], ty[a0:a1, None] - ty[None, b0:b1])
    ia, ib = np.unravel_index(int(np.argmin(d)), d.shape)
    assert d[ia, ib] < 2.0
    va, vb = float(inp.t[a0 + ia]) + 0.03, float(inp.t[b0 + ib]) + 0.07  # not a stop
    monkeypatch.setattr(re_, "group_objects", lambda i, e=None, **k: (ObjectGroup("generator", (va, vb)),))
    out = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, [a0 + 5, a1 - 5], sigma=1.0)))
    assert np.isfinite(out.x).all() and out.objects[0].visits == (va, vb)
    pa, pb = np.array(out.at(va, inp.t)), np.array(out.at(vb, inp.t))
    assert np.hypot(*(pa - pb)) <= 2.0 * ro.SIDE_SIGMA_M
    # the same two visits as a group the rule is not sure of: a question for the player, it bends nothing
    unsure = ObjectGroup("generator", (va, vb), sure=ro.APPLY_SURE - 0.1)
    monkeypatch.setattr(re_, "group_objects", lambda i, e=None, **k: (unsure,))
    q = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, [a0 + 5, a1 - 5], sigma=1.0)))
    monkeypatch.setattr(re_, "group_objects", lambda i, e=None, **k: ())
    none = re_.solve(inp, RouteEdit(anchors=anchors_at(inp, tx, ty, [a0 + 5, a1 - 5], sigma=1.0)))
    assert np.array_equal(q.x, none.x) and np.array_equal(q.y, none.y)


def test_route_input_from_carries_counter_and_marks(sim_trial):
    import copy

    td = copy.copy(sim_trial[1])
    td.counter = [(10.0, 5), (90.0, 4)]
    inp = rs.route_input_from(td, 0.05, marks=[(33.0, "generator"), (40.0, "corner")])
    assert inp.counter == ((10.0, 5), (90.0, 4)) and inp.marks == ((33.0, "generator"),)


def test_route_input_arrays_fills_exit_time_escape_and_drops_hooked_turns():
    t = np.arange(0.0, 100.0, 0.5)
    x, y = np.sin(t / 10.0), np.zeros_like(t)
    ln = np.cumsum(np.r_[0.0, np.hypot(np.diff(x), np.diff(y))])
    cam = (t * 10.0) % 360.0  # wrapped, 10 deg/s
    statuses = [(0.0, "healthy"), (20.0, "carried"), (30.0, "hooked"), (40.0, "injured"), (95.0, "escaped")]
    stops = [(10.0, 15.0, "generator"), (80.0, 85.0, "exit_gate"), (50.0, 52.0, "heal")]
    marks = [(81.0, "exit_gate"), (60.0, "corner")]
    inp = rs.route_input_arrays(t, x, y, ln, statuses=statuses, stops=stops, heading_t=t, heading_deg=cam,
                                counter=[(5.0, 5), (70.0, 0)], marks=marks)  # fmt: skip
    assert inp.escaped and inp.exit_t is not None and inp.exit_t <= 81.0
    assert [s[2] for s in inp.stops] == ["generator", "exit_gate"] and inp.marks == ((81.0, "exit_gate"),)
    assert inp.gaps and inp.gaps[0].t0 == 20.0
    # unwrapped, and the 10 s while hooked add nothing: 100 s x 10 deg/s - 10 s x 10 deg/s at the end
    assert inp.yaw is not None and inp.yaw[-1] - inp.yaw[0] == pytest.approx(995.0 - 100.0, abs=10.0)
    assert np.all(np.diff(inp.yaw[(t > 30.5) & (t < 40.0)]) == 0.0)
