"""What the route editor needs from the solver while the player drags (M16, the owner's complaint "the route jumps when
points are put where they belong"): idempotence, continuity, locality between pieces, no per-trial scale that a single
edit can move, and a warm start that changes nothing. On simulated trials AND on a synthetic copy of the hard real
case (Coal Tower 2026-12-15_221311: the route drawn too large for its walking, a large turn between pieces, a piece
held by two visits of one generator 1 m apart, a piece held by one keyframe, a carry longer than the soft limit).
docs/LOCALIZATION.md "Route solver, round 2: stability" has the numbers these bounds come from."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from deadbymapper.localization import route_edit as re_
from deadbymapper.localization import route_solve as rs
from deadbymapper.localization.route_edit import Anchor, Gap, RouteEdit, RouteInput
from test_route_solve import make_trial

SEEDS = list(range(10))
IDEMPOTENT_M = 0.5  # the coordinator's bar: keyframes put on the drawn route move nothing by more than this
LOCAL_M = 1.0  # a piece with two keyframes, an edit in another piece
# Continuity: a keyframe moved by d turns / sizes its piece about the piece's other keyframe, so a point at distance R
# from that pivot moves by up to d x R / (the two keyframes' distance) - the LEVER. A 1 m move may move no point by more
# than CONTINUITY_LEVER x (1 + R_max / separation) metres (the leading 1: the moved keyframe itself). Measured over 200
# simulated trials (docs/LOCALIZATION.md "Route solver, round 2"): worst 0.87 of it (before round 2: 0.91).
CONTINUITY_LEVER = 1.0


def _far_pair(rng: np.random.Generator, tx: np.ndarray, ty: np.ndarray, i0: int, i1: int) -> list[int]:
    """Two samples of one piece at least 15 m apart (keyframes a player can tell apart)."""
    far = [(i, j) for i in range(i0, i1, 9) for j in range(i, i1, 9) if math.hypot(tx[i] - tx[j], ty[i] - ty[j]) > 15]
    i, j = far[int(rng.integers(len(far)))]
    return [i, j]


def _trial(seed: int):
    tx, ty, inp, _g = make_trial(seed, carries=2)
    rng = np.random.default_rng(seed + 900)
    idx = []
    for i0, i1 in inp.pieces:
        idx += _far_pair(rng, tx, ty, i0, i1)
    an = tuple(Anchor(float(inp.t[i]), "point", float(tx[i]), float(ty[i]), 1.5) for i in idx)
    return tx, ty, inp, RouteEdit(anchors=an), rng


def _case():
    """The synthetic copy of Coal Tower 2026-12-15_221311 (see the module docstring). Pieces 0-160 s, 185-295 s,
    330-490 s at 5 Hz; the truth is the record turned and shrunk per piece, the placement draws it 1.5x
    too large; piece 0 is held by two visits of one generator 24 s and 1 m apart, piece 1 by one keyframe, piece 2 by
    two keyframes 58 m apart; the second carry is longer than its soft limit as drawn."""
    rng = np.random.default_rng(221311)
    hz = 5.0
    t = np.arange(0.0, 490.0, 1.0 / hz)
    hd = np.cumsum(rng.normal(0, 0.03, len(t)))
    spd = np.where(np.sin(t / 7.0) > -0.6, 3.0, 0.0) / hz
    gaps = ((160.0, 185.0), (295.0, 330.0))
    for g0, g1 in gaps:
        spd[(t >= g0) & (t < g1)] = 0.0
    # the generator visited twice: out and back between 111 s and 135 s (the record returns to about where it was)
    i_a, i_b = int(111.2 * hz), int(135.4 * hz)
    spd[i_a:i_b] = 3.0 / hz
    hd[i_a:i_b] = hd[i_a]
    hd[(i_a + i_b) // 2 : i_b] += math.pi
    rx, ry = np.cumsum(spd * np.cos(hd)), np.cumsum(spd * np.sin(hd))
    ln = np.cumsum(np.hypot(np.diff(rx, prepend=rx[0]), np.diff(ry, prepend=ry[0])))
    gp = tuple(Gap(g0, g1, "carry", 4.34 * (g1 - g0), soft_limit_m=2.9 * (g1 - g0), heading_sigma=14.0)
               for g0, g1 in gaps)  # fmt: skip
    inp = RouteInput(t, rx, ry, ln, gp)
    edit = RouteEdit(70.0, 4.0, 20.7, 1.5)  # drawn 1.5x too large: the size is wrong everywhere
    base = re_.solve(inp, edit)

    def at(tv: float, dx: float = 0.0, dy: float = 0.0) -> tuple[float, float]:
        x, y = base.at(tv, t)
        return x + dx, y + dy

    # the owner's keyframes: piece 2 turned far against the rest (its two keyframes sit 58 m apart, rotated)
    an = [
        Anchor(111.2, "generator", *at(111.2, 2.0, -1.0), 1.5),
        Anchor(135.4, "generator", *at(111.2, 3.0, -1.0), 1.5),
        Anchor(228.8, "generator", *at(228.8, -12.0, 6.0), 1.5),
        Anchor(364.2, "generator", *at(364.2, 25.0, -30.0), 1.5),
        Anchor(421.0, "exit_gate", *at(364.2, 25.0 + 9.0, -30.0 + 57.0), 1.5),
    ]
    return inp, replace(edit, anchors=tuple(an))


def _moved(a: re_.Solved, b: re_.Solved, sl: slice | None = None) -> float:
    sl = sl or slice(None)
    return float(np.hypot(a.x[sl] - b.x[sl], a.y[sl] - b.y[sl]).max())


def _lever(inp: RouteInput, s: re_.Solved, edit: RouteEdit, j: int) -> float:
    """1 + R_max / separation for keyframe ``j`` (see CONTINUITY_LEVER); 1 for a piece it holds alone."""
    a = edit.anchors[j]
    for i0, i1 in inp.pieces:
        if inp.t[i0] <= a.t <= inp.t[i1 - 1]:
            break
    others = [b for b in edit.anchors if b is not a and inp.t[i0] <= b.t <= inp.t[i1 - 1]]
    if not others:
        return 1.0
    o = others[0]
    r = float(np.hypot(s.x[i0:i1] - o.x, s.y[i0:i1] - o.y).max())
    return 1.0 + r / max(math.hypot(a.x - o.x, a.y - o.y), 1.0)


def _on_route(rng: np.random.Generator, inp: RouteInput, s: re_.Solved, k: int) -> tuple[Anchor, ...]:
    out = []
    for i in rng.choice(np.arange(len(inp.t)), size=k, replace=False):
        if any(g.t0 <= inp.t[i] <= g.t1 for g in inp.gaps):
            continue
        out.append(Anchor(float(inp.t[i]), "point", float(s.x[i]), float(s.y[i]), 1.5))
    return tuple(out)


@pytest.mark.parametrize("seed", SEEDS)
def test_keyframes_put_on_the_drawn_route_move_nothing(seed):
    """Idempotence: solve, put 1-5 keyframes ON the result anywhere, solve again: nothing moves by more than 0.5 m."""
    _tx, _ty, inp, edit, rng = _trial(seed)
    s0 = re_.solve(inp, edit)
    for _ in range(3):
        extra = _on_route(rng, inp, s0, int(rng.integers(1, 6)))
        s1 = re_.solve(inp, replace(edit, anchors=edit.anchors + extra))
        assert _moved(s0, s1) <= IDEMPOTENT_M, (seed, _moved(s0, s1))


def test_keyframes_on_the_drawn_route_move_nothing_on_the_hard_case():
    inp, edit = _case()
    s0 = re_.solve(inp, edit)
    rng = np.random.default_rng(7)
    for _ in range(12):
        extra = _on_route(rng, inp, s0, int(rng.integers(1, 6)))
        s1 = re_.solve(inp, replace(edit, anchors=edit.anchors + extra))
        assert _moved(s0, s1) <= IDEMPOTENT_M, _moved(s0, s1)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_one_metre_move_of_a_keyframe_moves_the_route_a_bounded_amount(seed):
    """Continuity: a keyframe moved by 1 m (8 directions) moves no point by more than its lever allows, and half a metre
    moves it about half as much (no jump to another solution during a drag)."""
    _tx, _ty, inp, edit, _rng = _trial(seed)
    s0 = re_.solve(inp, edit)
    for j in range(len(edit.anchors)):
        a = edit.anchors[j]
        for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            moved = []
            for d in (0.5, 1.0):
                b = list(edit.anchors)
                b[j] = replace(a, x=a.x + d * math.cos(ang), y=a.y + d * math.sin(ang))
                moved.append(_moved(s0, re_.solve(inp, replace(edit, anchors=tuple(b)))))
            assert moved[1] <= CONTINUITY_LEVER * _lever(inp, s0, edit, j), (seed, j, moved)
            assert moved[0] <= 0.75 * moved[1] + 0.2, (seed, j, moved)  # smooth: no branch switch on the way


@pytest.mark.parametrize("seed", SEEDS)
def test_a_piece_with_two_keyframes_stays_when_another_piece_is_edited(seed):
    """Locality: moving a keyframe of one piece by 10 m moves no point of another piece that has two keyframes by
    more than 1 m - before it (never) or after it (only what a carry link can pull)."""
    _tx, _ty, inp, edit, _rng = _trial(seed)
    s0 = re_.solve(inp, edit)
    for k, (i0, i1) in enumerate(inp.pieces):
        mine = [j for j, a in enumerate(edit.anchors) if inp.t[i0] <= a.t <= inp.t[i1 - 1]]
        for j in mine[:1]:
            b = list(edit.anchors)
            b[j] = replace(b[j], x=b[j].x + 10.0, y=b[j].y - 4.0)
            s1 = re_.solve(inp, replace(edit, anchors=tuple(b)))
            for kk, (j0, j1) in enumerate(inp.pieces):
                if kk == k:
                    continue
                assert _moved(s0, s1, slice(j0, j1)) <= LOCAL_M, (seed, k, kk, _moved(s0, s1, slice(j0, j1)))


def test_the_hard_case_a_generator_moved_moves_no_other_piece():
    """The editor's finding (b): a generator of piece 1 moved by 10 m (both its visits) swung piece 2 by 20 m through
    the turn passed on across the carry. Now the other pieces stay; a single visit moved by 1 m moves no other piece."""
    inp, edit = _case()
    s0 = re_.solve(inp, edit)
    for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        b = list(edit.anchors)
        for j in (0, 1):
            b[j] = replace(b[j], x=b[j].x + 10 * math.cos(ang), y=b[j].y + 10 * math.sin(ang))
        s1 = re_.solve(inp, replace(edit, anchors=tuple(b)))
        for i0, i1 in inp.pieces[1:]:
            assert _moved(s0, s1, slice(i0, i1)) <= LOCAL_M
        b = list(edit.anchors)
        b[0] = replace(b[0], x=b[0].x + math.cos(ang), y=b[0].y + math.sin(ang))
        s1 = re_.solve(inp, replace(edit, anchors=tuple(b)))
        for i0, i1 in inp.pieces[1:]:
            assert _moved(s0, s1, slice(i0, i1)) <= LOCAL_M


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_no_trial_scale_moves_the_other_pieces(seed):
    """Each piece's size and turn scale have the placement as their prior, never the pieces before: an edit that
    stretches piece 0 by 20 % leaves the SHAPE of every later piece (its pairwise distances) as it was."""
    tx, ty, inp, edit, _rng = _trial(seed)
    s0 = re_.solve(inp, edit)
    (i0, i1), *rest = inp.pieces
    a, b_ = [j for j, an in enumerate(edit.anchors) if inp.t[i0] <= an.t <= inp.t[i1 - 1]][:2]
    an = list(edit.anchors)
    mx, my = (an[a].x + an[b_].x) / 2, (an[a].y + an[b_].y) / 2
    for j in (a, b_):
        an[j] = replace(an[j], x=mx + 1.2 * (an[j].x - mx), y=my + 1.2 * (an[j].y - my))
    s1 = re_.solve(inp, replace(edit, anchors=tuple(an)))
    for j0, j1 in rest:
        p0 = np.stack([s0.x[j0:j1:25], s0.y[j0:j1:25]], 1)
        p1 = np.stack([s1.x[j0:j1:25], s1.y[j0:j1:25]], 1)
        d0 = np.linalg.norm(p0[:, None] - p0[None], axis=2)
        d1 = np.linalg.norm(p1[:, None] - p1[None], axis=2)
        assert np.abs(d1 - d0).max() <= 0.01 * max(float(d0.max()), 1.0) + 0.05, seed


@pytest.mark.parametrize("seed", SEEDS[:4])
def test_a_warm_solve_is_bit_identical_to_a_cold_one(seed):
    """``warm=<the last Solved>`` (the page during a drag) reuses the pieces before the first changed one: the result
    is exactly the cold result, whichever piece the change is in."""
    _tx, _ty, inp, edit, _rng = _trial(seed)
    last = re_.solve(inp, edit)
    for j in range(len(edit.anchors)):
        b = list(edit.anchors)
        b[j] = replace(b[j], x=b[j].x + 0.7, y=b[j].y - 0.3)
        e2 = replace(edit, anchors=tuple(b))
        warm, cold = re_.solve(inp, e2, warm=last), re_.solve(inp, e2)
        assert np.array_equal(warm.x, cold.x) and np.array_equal(warm.y, cold.y)
        assert np.array_equal(warm.turn, cold.turn) and np.array_equal(warm.strain, cold.strain)
        assert warm.links == cold.links and warm.issues == cold.issues and warm.scales == cold.scales
        last = warm
    other = RouteInput(inp.t, inp.x + 1.0, inp.y, inp.length, inp.gaps)  # another input: the state is not used
    assert np.array_equal(re_.solve(other, edit, warm=last).x, re_.solve(other, edit).x)
    assert rs.solve_route(inp, edit, warm=None).warm is not None


def test_a_warm_drag_solves_only_the_pieces_whose_inputs_changed(monkeypatch):
    """The point of ``warm``: a keyframe dragged in the last piece costs one elastic solve, not one per piece; a piece
    after the dragged one is solved again only when something it uses moved (a tether, a pulling link)."""
    _tx, _ty, inp, edit, _rng = _trial(0)
    assert len(inp.pieces) == 3
    last = re_.solve(inp, edit)
    calls: list[int] = []
    orig = rs._elastic

    def counting(pc, *args, **kw):
        calls.append(pc.i0)
        return orig(pc, *args, **kw)

    monkeypatch.setattr(rs, "_elastic", counting)
    b = list(edit.anchors)
    b[-1] = replace(b[-1], x=b[-1].x + 0.5)
    re_.solve(inp, replace(edit, anchors=tuple(b)), warm=last)
    assert calls == [inp.pieces[-1][0]]
    calls.clear()
    re_.solve(inp, replace(edit, anchors=tuple(b)), warm=last)  # an unchanged repeat after a different edit
    assert calls == [inp.pieces[-1][0]]


def _one_piece(seed: int):
    tx, ty, inp, _g = make_trial(seed, carries=0)
    rng = np.random.default_rng(seed + 700)
    n = len(inp.t)
    auto = tuple(
        Anchor(float(inp.t[i]), "point", float(tx[i]) + 150.0, float(ty[i]), 4.0, source="auto")
        for i in sorted(rng.choice(np.arange(5, n - 5), 30, replace=False))
    )
    exact = [int(n * 0.15), int(n * 0.5), int(n * 0.85)]
    return tx, ty, inp, auto, [Anchor(float(inp.t[i]), "point", float(tx[i]), float(ty[i]), 1.5) for i in exact]


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_proposals_count_nothing_beside_two_of_the_players_keyframes(seed):
    """30 "auto" anchors of a wrong guess (150 m off, sigma 4) held a 300 m piece there against two or three exact
    keyframes of the player, strain 0.6, no Issue (measured on the merged code). With two of the player's own the
    proposals count nothing (the route is the players-only one, bit for bit) and the misfit is said."""
    _tx, _ty, inp, auto, exact = _one_piece(seed)
    for k in (2, 3):
        mine = tuple(exact[:k])
        alone = re_.solve(inp, RouteEdit(anchors=mine))
        both = re_.solve(inp, RouteEdit(anchors=mine + auto))
        assert np.array_equal(both.x, alone.x) and np.array_equal(both.y, alone.y)
        assert max(both.residual_m[a.t] for a in mine) < 1.5
        assert any(i.kind == "anchor_conflict" for i in both.issues)


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_proposals_beside_one_keyframe_only_turn_the_piece_about_it(seed):
    """With ONE keyframe of the player, proposals may turn (and size) the piece about it, all together like one
    keyframe - never move it off the player's point."""
    _tx, _ty, inp, auto, exact = _one_piece(seed)
    s = re_.solve(inp, RouteEdit(anchors=(exact[1], *auto)))
    assert s.residual_m[exact[1].t] < 1.0, s.residual_m[exact[1].t]


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_a_majority_of_weak_keyframes_never_hides_two_exact_ones(seed):
    """The robust loss lets a majority win; then the player's keyframes that lost must be SAID: any of the player's
    keyframes left more than 3 sigma (and 1.5 m) from the route means an anchor_conflict Issue."""
    _tx, _ty, inp, auto, exact = _one_piece(seed)
    weak = tuple(replace(a, source="player") for a in auto)  # the same wrong guess, as the player's own word
    two = tuple(replace(a, sigma_m=1.0) for a in exact[:2])
    s = re_.solve(inp, RouteEdit(anchors=two + weak))
    bad = [a for a in two + weak if s.residual_m[a.t] > max(3.0 * a.sigma_m, rs.CONFLICT_MIN_M)]
    assert bad  # they cannot all fit: 150 m apart
    assert any(i.kind == "anchor_conflict" for i in s.issues)


def _exact_pieces(seed: int, keys: int = 2):
    """A recorded route whose SHAPE is exact: the truth is each piece of the record turned by up to 180 deg and moved
    (size right). ``keys`` exact keyframes per piece, at least 8 m apart (they tell the turn). The lead's check of
    round 2 (turns at random, two keyframes per piece: p90 17 m where the rigid answer is exact)."""
    g = np.random.default_rng(4100 + seed)
    n, dt = 1500, 0.4
    t = np.arange(n) * dt
    h = np.cumsum(g.normal(0.0, 4.0, n))
    v = g.uniform(0.5, 1.2)
    x = np.cumsum(v * np.sin(np.radians(h)))
    y = np.cumsum(-v * np.cos(np.radians(h)))
    cuts = (500, 1000)
    gaps = tuple(Gap(float(t[c]), float(t[c + 30]), "carry", 40.0, 25.0, 14.0) for c in cuts)
    inp = RouteInput(t, x, y, np.arange(n) * v, gaps)
    tx, ty = np.full(n, np.nan), np.full(n, np.nan)
    anchors = []
    for a, b in inp.pieces:
        psi = math.radians(g.uniform(-180.0, 180.0))
        c, s = math.cos(psi), math.sin(psi)
        ox, oy = g.uniform(0.0, 80.0, 2)
        dx, dy = x[a:b] - x[a], y[a:b] - y[a]
        tx[a:b], ty[a:b] = c * dx - s * dy + ox, s * dx + c * dy + oy
        while True:
            idx = np.sort(g.choice(np.arange(a + 5, b - 5), keys, replace=False))
            if min(math.hypot(tx[i] - tx[j], ty[i] - ty[j]) for i in idx for j in idx if i < j) >= 8.0:
                break
        anchors += [Anchor(round(float(t[i]), 2), "point", float(tx[i]), float(ty[i]), 1.0) for i in idx]
    return inp, tx, ty, RouteEdit(50.0, 50.0, 0.0, 1.0, tuple(anchors))


@pytest.mark.parametrize("seed", SEEDS)
def test_exact_keyframes_give_the_rigid_answer_whatever_the_turn(seed):
    """Fault A (lead's check of round 2): with the size right and two exact keyframes per piece that tell its turn,
    the placement's own turn (psi 0 here, the pieces turned by up to +-180 deg) has no vote - the result is the rigid
    answer, under 0.3 m everywhere it was walked, and the solver says nothing is wrong."""
    inp, tx, ty, edit = _exact_pieces(seed)
    s = re_.solve(inp, edit)
    walked = ~np.isnan(tx)
    err = np.hypot(s.x - tx, s.y - ty)[walked]
    assert float(err.max()) < 0.3, (seed, float(err.max()))
    assert not any(i.kind in ("anchor_conflict", "rigid_fallback") for i in s.issues)


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_holds_and_drafts_give_way_to_the_players_keyframes(seed):
    """Contract (M16): "hold" / "draft" keep the drawn place like a firm point but never outvote "player". Placed 12 m
    off the truth against two exact keyframes of the player per piece, they give way: the player's keyframes are met,
    no anchor_conflict is raised for them. Laid on the drawn route instead, they move nothing; and they count for the
    turn like the player's (rule A: one player's keyframe + a hold 8 m+ away = the rigid answer)."""
    inp, tx, ty, edit = _exact_pieces(seed)
    s0 = re_.solve(inp, edit)
    rng = np.random.default_rng(seed + 33)
    mine = {a.t for a in edit.anchors}  # (Solved.residual_m is keyed by time: never two keyframes at one moment)
    walked = [i for i in range(len(inp.t)) if not np.isnan(tx[i]) and round(float(inp.t[i]), 2) not in mine]
    off = []
    for k, i in enumerate(rng.choice(walked, 6, replace=False)):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        src = "hold" if k % 2 else "draft"
        x_, y_ = tx[i] + 12.0 * math.cos(ang), ty[i] + 12.0 * math.sin(ang)
        off.append(Anchor(round(float(inp.t[i]), 2), "point", float(x_), float(y_), 1.0, source=src))
    s1 = re_.solve(inp, replace(edit, anchors=tuple(sorted(edit.anchors + tuple(off), key=lambda q: q.t))))
    assert max(s1.residual_m[a.t] for a in edit.anchors) < 3.0 * 1.0
    assert not any(i.kind == "anchor_conflict" for i in s1.issues)
    on = []
    for k, i in enumerate(rng.choice(walked, 5, replace=False)):
        on.append(Anchor(round(float(inp.t[i]), 2), "point", float(s0.x[i]), float(s0.y[i]), 1.0,
                         source="hold" if k % 2 else "draft"))  # fmt: skip
    s2 = re_.solve(inp, replace(edit, anchors=tuple(sorted(edit.anchors + tuple(on), key=lambda q: q.t))))
    assert _moved(s0, s2) <= IDEMPOTENT_M
    first = [a for a in edit.anchors if a.t < inp.t[inp.pieces[0][1] - 1]]
    j = int(np.searchsorted(inp.t, first[1].t))
    hold = replace(first[1], source="hold")
    s3 = re_.solve(inp, replace(edit, anchors=(first[0], hold, *edit.anchors[2:])))
    a, b = inp.pieces[0]
    assert float(np.hypot(s3.x - tx, s3.y - ty)[a:b].max()) < 0.3, j
