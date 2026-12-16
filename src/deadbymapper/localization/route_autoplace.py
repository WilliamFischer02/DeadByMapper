"""Automatic placement of a finished route on its map - every option tried, best first, with an honest share (M16).

The owner (2026-12-16): "when I open the routes page I should be looking at the most intelligently placed orientation
of the route" - every detected generator tried against every expected place, gates at the outer wall, at most two
gates, the route inside the outline, chosen as the best over ALL options.

**Model.** A route is a chain of PIECES (``RouteInput.pieces``: a carry / hook ends one; the heading is lost across it).
Each piece is placed by a turn, a shift and the trial's common size; how far the next piece may start from where this
one ended is limited by ``Gap.limit_m`` (the killer's walk). Every placement of every piece on a grid (``CELL_M`` x
``PSI_STEP_DEG`` x ``SCALE_BANK``) gets the sum of the evidence terms below; the pieces are joined EXACTLY by a
forward-backward pass over the chain (the gap limit is a disk kernel, the heading across a gap is free). So nothing is
chosen piece by piece and nothing is thrown away: the share of a proposal is its posterior mass among all placements.

Evidence terms (``Terms``; each can be switched off for the bench's ablation):

* ``outline`` - the walked path stays inside the outline (one point per ``PATH_STEP_M``; after ``exit_t`` an escape
  may walk ``EXIT_TAIL_M`` past the wall, exit_tail.py).
* ``gates`` - a stop at an exit gate is in the band along the outer wall (outline.GATE_*); ``escape`` - an escaped
  route ends past / at the wall.
* ``learned`` / ``published`` / ``tiles`` / ``buildings`` - a generator (one per ``route_edit.group_objects`` group, any
  number of visits) is near an expected place: a mixture of the places with "on none of them" (``_gen_mix``), so a
  missing place costs a bounded amount instead of forcing a wrong fit (autofit's lesson).
* ``anchors`` - what the player set is HARD evidence: a proposal keeps every anchor (sigma as given).
* ``links`` - the gap limit; ``gens_apart`` / ``two_gates`` - objects of different pieces are either one object
  (re-visited) or apart, and there are at most two gates (applied to the proposals, see ``_cross_terms``).

``propose`` is pure and deterministic, writes nothing and is never learned from: a proposal's anchors have source
``auto``. Cost: < 2 s per trial on one thread (tools/bench_autoplace.py ``cost``).
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ..core.geometry import points_in_polygon
from ..world.map_model import MapData, expected_spots
from . import exit_tail
from . import outline as outline_mod
from . import route_edit as re_
from .route_edit import Anchor, Gap, Proposal, Question, RouteEdit, RouteInput
from .route_objects import APPLY_SURE

log = logging.getLogger(__name__)

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

# ------------------------------------------------------------------------------------------------- the grid
CELL_M = 2.5  # translation step: below the 8 m "right" radius and the 2 m outline error
PSI_STEP_DEG = 6.0  # 60 turns: 6 deg is 4.2 m at 40 m from a segment's start
SCALE_BANK = (1.0,)  # trial sizes tried; (0.94, 1.0, 1.06) bought nothing measurable at 3x the cost (LOCALIZATION.md)
SCALE_PRIOR_SIGMA = 0.05
GRID_MARGIN_M = 6.0  # a piece's first sample lies at most this far outside the outline's box
PATH_STEP_M = 4.0  # one outline point per this much path (autofit OUT_STEP_M)
MIN_PIECE_M = 3.0  # a piece shorter than this with nothing on it is folded into the gap around it
SEG_M = 80.0  # a piece is cut into segments of at most this much path (0 = rigid pieces) ...
MAX_SEGMENTS = 14  # ... and at most about this many in a trial (cost of the longest real trials; docs)
HEAD_CORE_DEG = 4.0  # ... whose turns differ by a core (turn-rate error over one segment) ...
HEAD_JUMP_DEG = 20.0  # ... or a jump (heading audit: 10-25 deg; simulator: 15 deg every 40 s) ...
HEAD_JUMP_RATE_S = 1.0 / 60.0  # ... at this rate (autofit HEADING_JUMP_RATE_S)

# ------------------------------------------------------------------------------------------------- the terms
OUT_TOL_M = 2.0  # the outline is drawn +-2 m (outline.OUTLINE_ERR_M)
OUT_COST_PER_M = 1.2  # global_match / autofit: nats per metre beyond the tolerance ...
OUT_CAP = 4.0  # ... capped (a misdrawn corner costs a bounded amount)
OUT_WEIGHT = 0.5  # per point: neighbouring points 4 m apart are not independent readings
GATE_IN_M = outline_mod.GATE_STAND_IN_M
GATE_SIGMA_M = outline_mod.GATE_SIGMA_M
GATE_HIT = outline_mod.GATE_HIT
GATE_SPAN_M = outline_mod.GATE_UNIFORM_SPAN_M
ESCAPE_WALL_M = 4.0  # an escape through a gate ends past the wall or at most this far inside it ...
P_GATE_ESCAPE = 0.75  # ... and an escape (with the gates open) was through a gate this often; else the hatch: anywhere
GEN_STANDOFF_M = 1.1  # the player stands ~1 m from a generator, on any side
ROUTE_SIGMA_M = 2.0  # where a stop lies in its piece, rigid model: a floor ...
ROUTE_SIGMA_FRAC = 0.02  # ... plus this share of the piece's length (heading drift inside a piece)
EXPECTED_GEN_PLACES = 14  # layout_learning.EXPECTED_GEN_SPOTS (ASSUMPTION, unverified)
P_OFF_LIST_MIN = 0.3  # a generator is on none of the listed places at least this often (missing places, heals)
TILE_SIGMA_M = 5.0  # a generator somewhere on a 16 m tile slot
TILE_TRUST = 0.15
BUILDING_TRUST = 0.2  # the main building usually holds a generator (unverified box, weak)
ANCHOR_MODEL_M = 1.5  # the player's anchor against a rigid piece on a 2 m grid
LINK_SLACK_M = 3.0  # the gap limit is a speed x time bound; the ends are where the player stood
LINK_EDGE_M = 3.0  # soft edge beyond it
GAP_HEAD_EPS = 0.2  # across a gap: kept heading (Gap.heading_sigma) or, this often, anything (0.05-0.4 alike, docs)
SOFT_RADIAL = False  # the gap's soft limit as a Gaussian radial term (False: flat up to the hard limit); OFF with it
SOFT_95_SIGMAS = 2.4477  # a 2-D Gaussian holds 95 % within this many sigmas
GENS_SAME_M = 4.0  # two generator groups of different pieces this close are one generator (re-visited) ...
GENS_APART_M = 12.0  # ... and different generators stand at least this far apart (layout_learning.AUTO_GEN_GAP_M)
GENS_BETWEEN_NATS = 1.5  # cost of a pair in between (neither one nor two generators)
GATE_SAME_M = 8.0
THIRD_GATE_NATS = 3.0  # cost of every gate place beyond two
EXACT_SHARES = 3  # proposals whose share is computed exactly (a restricted pass each); the rest by their ratio
MINOR_MODEL_W = 0.15  # below: that reading of the list borrows the main reading's restricted pass (cost)
LIST_TRUST = 0.7  # prior that the list of places holds for this trial at all (else it says nothing)
SHARE_CAL_A, SHARE_CAL_B = 1.15, -0.7  # share calibration: sigma(A logit(share) + B); 0.5 -> 0.33, 0.9 -> 0.86
TEMPER = 1.0  # all evidence x 1/TEMPER: 1.5 or 2.2 placed worse (seeds 9000-9049); the map above instead

# ------------------------------------------------------------------------------------------------- the answer
SAME_M = 8.0  # two placements are the same within 8 m at a piece's centre ...
SAME_DEG = 20.0  # ... and 20 deg (the brief's "right")
ANGLE_MIN_M = 15.0  # a piece shorter than this has no turn worth judging
SURE_SHARE = 0.5  # below it the page says "a guess"
MAX_FAMILIES = 12
FIELD_CACHE = 6


@dataclass(frozen=True, slots=True)
class Terms:
    """Weight of every evidence term (0 = off): the bench switches them one at a time."""

    outline: float = 1.0
    gates: float = 1.0
    escape: float = 1.0
    learned: float = 1.0
    published: float = 1.0
    tiles: float = 0.0  # tile-slot centres: unmeasurable in the simulator, layout data unverified - OFF
    buildings: float = 0.0  # main building box: unverified positions (CLAUDE.md: reference only) - OFF
    anchors: float = 1.0
    links: float = 1.0
    gens_apart: float = 1.0
    two_gates: float = 1.0
    # the counted heading kept across a carry / hook (Gap.heading_sigma); 0 = a free turn. OFF: it added confident
    # wrong placements on fresh seeds in the free AND the kept world (docs/LOCALIZATION.md, round 2)
    gap_heading: float = 0.0


DEFAULT_TERMS = Terms()


@dataclass(frozen=True)
class Placed:
    """One proposal in full (the bench and the page's drawing): per-sample map positions and per-piece poses."""

    proposal: Proposal
    x: F64  # (N,) map metres per input sample (inside a gap: the straight link)
    y: F64
    poses: tuple[tuple[float, float, float, float], ...]  # per piece (x0, y0, psi, scale): map = s R(psi) p + (x0, y0)
    piece_share: tuple[float, ...]  # per piece: share of its own placement
    pieces: tuple[tuple[int, int], ...]


# ================================================================================================= input helpers
# ================================================================================================= map fields
@dataclass
class _Fields:
    """Lookups on one map: outside distance and inside distance on a padded grid of ``CELL_M`` cells."""

    gx0: float  # map metres of translation cell (0, 0)
    gy0: float
    h: int  # translation grid
    w: int
    pad: int  # field grid = translation grid + pad cells on each side
    out_d: F32  # (h + 2 pad, w + 2 pad) metres outside the outline (0 inside)
    in_d: F32  # metres inside (0 outside)
    area: float
    _gen: dict[tuple[Any, ...], F32] = field(default_factory=dict)

    def xs(self) -> F64:
        return self.gx0 + CELL_M * np.arange(self.w)

    def ys(self) -> F64:
        return self.gy0 + CELL_M * np.arange(self.h)

    def field_xy(self) -> tuple[F64, F64]:
        u = self.gx0 + CELL_M * (np.arange(self.w + 2 * self.pad) - self.pad)
        v = self.gy0 + CELL_M * (np.arange(self.h + 2 * self.pad) - self.pad)
        return np.meshgrid(u, v)


_FIELDS: OrderedDict[tuple[Any, ...], _Fields] = OrderedDict()


def _fields(m: MapData, pad_m: float, margin_m: float) -> _Fields:
    poly = [tuple(map(float, p)) for p in (m.bounds_polygon_m or [])]
    pad = int(math.ceil(pad_m / 32.0)) * 16  # cells, in 32 m buckets (the cache stays small)
    key = (m.id, tuple(poly), pad, round(margin_m, 1))
    hit = _FIELDS.get(key)
    if hit is not None:
        _FIELDS.move_to_end(key)
        return hit
    pts = np.array(poly)
    bx0, by0 = pts.min(0) - margin_m
    bx1, by1 = pts.max(0) + margin_m
    w, h = int(math.ceil((bx1 - bx0) / CELL_M)) + 1, int(math.ceil((by1 - by0) / CELL_M)) + 1
    # inside / outside distances on a 0.5 m raster of the whole field grid, then sampled at the cell centres
    fine = 0.5
    fx0, fy0 = bx0 - pad * CELL_M - 2.0, by0 - pad * CELL_M - 2.0
    fw = int(math.ceil(((w + 2 * pad) * CELL_M + 4.0) / fine))
    fh = int(math.ceil(((h + 2 * pad) * CELL_M + 4.0) / fine))
    gx, gy = np.meshgrid(fx0 + fine * (np.arange(fw) + 0.5), fy0 + fine * (np.arange(fh) + 0.5))
    inside = points_in_polygon(gx, gy, poly).astype(np.uint8)
    d_out = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5).astype(np.float32) * fine
    d_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5).astype(np.float32) * fine
    u = bx0 + CELL_M * (np.arange(w + 2 * pad) - pad)
    v = by0 + CELL_M * (np.arange(h + 2 * pad) - pad)
    ju = np.clip(((u - fx0) / fine).astype(int), 0, fw - 1)
    iv = np.clip(((v - fy0) / fine).astype(int), 0, fh - 1)
    f = _Fields(
        float(bx0), float(by0), h, w, pad,
        np.ascontiguousarray(d_out[np.ix_(iv, ju)]), np.ascontiguousarray(d_in[np.ix_(iv, ju)]),
        float(inside.sum()) * fine * fine,
    )  # fmt: skip
    _FIELDS[key] = f
    while len(_FIELDS) > FIELD_CACHE:
        _FIELDS.popitem(last=False)
    return f


def _out_cost(d_out: F32, tol: float) -> F32:
    return np.minimum(OUT_COST_PER_M * np.maximum(d_out - tol, 0.0), OUT_CAP).astype(np.float32)


def _gate_ll(f: _Fields) -> F32:
    d = f.in_d - f.out_d  # signed: metres inside
    g = np.exp(-0.5 * ((d - GATE_IN_M) / GATE_SIGMA_M) ** 2) / (GATE_SIGMA_M * math.sqrt(2 * math.pi))
    return (np.log(GATE_HIT * g + (1.0 - GATE_HIT) / GATE_SPAN_M) - math.log(1.0 / GATE_SPAN_M)).astype(np.float32)


def _escape_ll(f: _Fields) -> F32:
    """Where an escaped route ends: at a gate (past the wall or at most ``ESCAPE_WALL_M`` inside) with probability
    ``P_GATE_ESCAPE``, else through the hatch - anywhere inside. A mixture: "escaped" never forces the end to the
    wall."""
    over = np.maximum(f.in_d - ESCAPE_WALL_M, 0.0)
    far = np.maximum(f.out_d - exit_tail.EXIT_TAIL_M, 0.0)
    gate = -np.minimum(0.5 * over + OUT_COST_PER_M * far, OUT_CAP)
    hatch = np.where(f.out_d > OUT_TOL_M, -OUT_CAP, 0.0)
    return np.log(P_GATE_ESCAPE * np.exp(gate) + (1.0 - P_GATE_ESCAPE) * np.exp(hatch)).astype(np.float32)


@dataclass(frozen=True, slots=True)
class _Place:
    x: float
    y: float
    sigma: float
    trust: float  # how likely this listed place is a real generator place (0..1)
    source: str  # "learned" | "published" | "tile" | "building"


def places_for(m: MapData, learned: Sequence[Any], terms: Terms = DEFAULT_TERMS) -> list[_Place]:
    """Every expected generator place with its trust. ``learned``: layout_learning.Candidate-like objects (or dicts)
    with kind, x, y, sigma, weight (and approx); the player's placed trials made them."""
    out: list[_Place] = []

    def get(c: Any, k: str, d: Any = None) -> Any:
        return c.get(k, d) if isinstance(c, dict) else getattr(c, k, d)

    if terms.learned > 0:
        for c in learned:
            if str(get(c, "kind", "generator")) != "generator":
                continue
            try:
                x, y, sg = float(get(c, "x")), float(get(c, "y")), float(get(c, "sigma", 3.0))
                w = float(get(c, "weight", 1.0))
            except (TypeError, ValueError):
                continue
            t = min(max(w, 0.0), 1.0) * (0.5 if get(c, "approx", False) else 1.0) * terms.learned
            if t > 0 and all(math.isfinite(v) for v in (x, y, sg)):
                out.append(_Place(x, y, max(sg, 1.0), min(t, 1.0), "learned"))
    if terms.published > 0:
        for s in expected_spots(m, "generator", floor="ground"):
            out.append(_Place(float(s.pos_m[0]), float(s.pos_m[1]), float(s.sigma_m), s.weight * terms.published,
                              "published"))  # fmt: skip
    if terms.tiles > 0:
        for ts in m.tile_slots:
            out.append(_Place(ts.origin_m[0] + ts.size_m[0] / 2, ts.origin_m[1] + ts.size_m[1] / 2, TILE_SIGMA_M,
                              TILE_TRUST * terms.tiles, "tile"))  # fmt: skip
    if terms.buildings > 0:
        for st in m.structures:
            if st.type == "main_building" and st.floor == "ground":
                p = np.array(st.polygon_m, float)
                r = 0.5 * float(np.hypot(*(p.max(0) - p.min(0))))
                out.append(_Place(float(p[:, 0].mean()), float(p[:, 1].mean()), max(r / 2, 3.0),
                                  BUILDING_TRUST * terms.buildings, "building"))  # fmt: skip
    return out


def _gen_mix(f: _Fields, places: list[_Place], route_sigma: float) -> F32 | None:
    """log p(generator here) - log p(uniform) on the field grid: (1 - eps) sum pi_j N_j + eps / A."""
    if not places:
        return None
    key = ("gen", round(route_sigma, 1), tuple((round(p.x, 2), round(p.y, 2), round(p.sigma, 2), round(p.trust, 3))
                                               for p in places))  # fmt: skip
    hit = f._gen.get(key)
    if hit is not None:
        return hit
    trust = np.array([p.trust for p in places])
    cover = min(1.0 - P_OFF_LIST_MIN, float(trust.sum()) / EXPECTED_GEN_PLACES)
    eps = 1.0 - cover
    pi = cover * trust / trust.sum()
    fx, fy = f.field_xy()
    dens = np.zeros(fx.shape)
    for p, w in zip(places, pi, strict=True):
        var = p.sigma**2 + GEN_STANDOFF_M**2 + route_sigma**2
        dens += w * np.exp(-0.5 * ((fx - p.x) ** 2 + (fy - p.y) ** 2) / var) / (2 * math.pi * var)
    ll = np.log(dens * f.area + eps).astype(np.float32)
    if len(f._gen) > 16:
        f._gen.clear()
    f._gen[key] = ll
    return ll


# ================================================================================================= the chain
@dataclass
class _Seg:
    piece: int
    i0: int
    i1: int  # samples [i0, i1)
    start: F64  # (2,) route frame
    path: F64  # (K, 2) offsets from start
    path_exit: NDArray[np.bool_]  # (K,) the point is after exit_t
    objs: list[tuple[str, F64, float, int]]  # (kind, offset, route sigma, group index)
    anchors: list[tuple[Anchor, F64]]
    centroid: F64  # offset of the piece's centre
    radius: float
    length: float
    gap_before: Gap | None = None
    limit_before: float = 0.0
    soft_before: float | None = None  # "gap": 95 % of the measured carries end within this (Gap.soft_limit_m)
    head_before: float | None = None  # "gap": the kept heading's sigma (Gap.heading_sigma); None = a free turn
    link: str = ""  # how it hangs on the segment before: "gap" (heading lost, gap limit) | "split" (same piece)
    dt_before: float = 0.0  # "split": seconds the segment before lasted (the heading-change prior)


def _segments(inp: RouteInput, edit: RouteEdit | None, exit_t: float | None, groups: Sequence[Any]) -> list[_Seg]:
    pieces = inp.pieces
    walked = float(sum(inp.length[b - 1] - inp.length[a] for a, b in pieces))
    seg_m = max(SEG_M, walked / MAX_SEGMENTS) if SEG_M > 0 else 0.0  # cost: a long trial gets longer segments
    gap_of: list[Gap | None] = [None]
    if len(pieces) > 1:
        # the gap between piece k-1 and k: the one that starts at or after the end of piece k-1
        for k in range(1, len(pieces)):
            t_end = float(inp.t[pieces[k - 1][1] - 1])
            t_start = float(inp.t[pieces[k][0]])
            g = [gp for gp in inp.gaps if gp.t0 >= t_end - 1e-6 and gp.t1 <= t_start + 1e-6]
            if g:
                softs = [gp.soft_limit_m for gp in g]
                heads = [gp.heading_sigma for gp in g]
                gap_of.append(
                    Gap(
                        g[0].t0, g[-1].t1, g[0].why, float(sum(gp.limit_m for gp in g)),
                        None if any(v is None for v in softs) else float(sum(softs)),  # type: ignore[arg-type]
                        None if any(v is None for v in heads) else float(math.hypot(*heads)),  # type: ignore[arg-type]
                    )
                )  # fmt: skip
            else:
                gap_of.append(Gap(t_end, t_start, "carry", re_.CARRIED_MPS * max(t_start - t_end, 0.0)))
    anchors = [a for a in (edit.anchors if edit is not None else ()) if a.source == "player"]
    segs: list[_Seg] = []
    carry_extra = 0.0
    for k, (p0, p1) in enumerate(pieces):
        Lp = float(inp.length[p1 - 1] - inp.length[p0])
        tp0, tp1 = float(inp.t[p0]), float(inp.t[p1 - 1])
        g_before = gap_of[k]
        empty = not any(tp0 - 1e-6 <= a.t <= tp1 + 1e-6 for a in anchors) and not any(
            tp0 - 1e-6 <= v <= tp1 + 1e-6 for g in groups for v in g.visits
        )
        if segs and Lp < MIN_PIECE_M and k < len(pieces) - 1 and empty:
            # nothing to place: the next gap starts here (its limit grows by this piece's length)
            carry_extra += (g_before.limit_m if g_before is not None else 0.0) + Lp
            continue
        n_seg = max(1, int(math.ceil(Lp / seg_m))) if seg_m > 0 else 1
        cuts = (
            [p0]
            + [
                int(np.clip(np.searchsorted(inp.length, inp.length[p0] + Lp * c / n_seg), p0 + 1, p1 - 1))
                for c in range(1, n_seg)
            ]
            + [p1]
        )
        cuts = sorted(set(cuts))
        for c in range(len(cuts) - 1):
            i0, i1 = cuts[c], cuts[c + 1]
            if c < len(cuts) - 2:
                i1 = min(i1 + 1, p1)  # neighbouring segments share their boundary sample
            seg = _one_segment(inp, k, i0, i1, groups, anchors, exit_t, first=(c == 0))
            if c == 0 and segs:
                seg.link, seg.gap_before = "gap", g_before
                seg.limit_before = (g_before.limit_m if g_before is not None else 0.0) + carry_extra
                if g_before is not None and g_before.soft_limit_m is not None:
                    seg.soft_before = float(g_before.soft_limit_m) + carry_extra
                if g_before is not None and carry_extra == 0.0:
                    seg.head_before = g_before.heading_sigma
                carry_extra = 0.0
            elif c > 0:
                prev = segs[-1]
                seg.link, seg.dt_before = "split", float(inp.t[prev.i1 - 1] - inp.t[prev.i0])
            segs.append(seg)
    return segs


def _one_segment(
    inp: RouteInput, piece: int, i0: int, i1: int, groups: Sequence[Any], anchors: list[Anchor],
    exit_t: float | None, *, first: bool,
) -> _Seg:  # fmt: skip
    L = float(inp.length[i1 - 1] - inp.length[i0])
    t0, t1 = float(inp.t[i0]), float(inp.t[i1 - 1])
    lo = t0 - 1e-6 if first else t0 + 1e-6  # a shared boundary sample belongs to the earlier segment
    start = np.array([inp.x[i0], inp.y[i0]])
    sel = np.searchsorted(inp.length[i0:i1], inp.length[i0] + np.arange(0.0, L + 1e-9, PATH_STEP_M))
    sel = np.unique(np.clip(sel, 0, i1 - i0 - 1)) + i0
    sel = np.unique(np.append(sel, i1 - 1))
    path = np.stack([inp.x[sel], inp.y[sel]], 1) - start
    pexit = (inp.t[sel] >= exit_t) if exit_t is not None else np.zeros(len(sel), bool)
    rs = math.hypot(ROUTE_SIGMA_M, ROUTE_SIGMA_FRAC * L)
    objs: list[tuple[str, F64, float, int]] = []
    for gid, g in enumerate(groups):
        vs = [v for v in g.visits if lo <= v <= t1 + 1e-6]
        if not vs:
            continue
        pts = np.array([[np.interp(v, inp.t, inp.x), np.interp(v, inp.t, inp.y)] for v in vs])
        if g.sure >= APPLY_SURE:  # one object: its visits' mean place, whatever side it was worked on from
            objs.append((g.kind, pts.mean(0) - start, rs, gid))
        else:  # a merge nobody is sure of: every visit counts as its own reading
            objs.extend((g.kind, p - start, rs, gid) for p in pts)
    an = [
        (a, np.array([np.interp(a.t, inp.t, inp.x), np.interp(a.t, inp.t, inp.y)]) - start)
        for a in anchors
        if lo <= a.t <= t1 + 1e-6
    ]
    allp = np.stack([inp.x[i0:i1], inp.y[i0:i1]], 1) - start
    return _Seg(piece, i0, i1, start, path, pexit, objs, an, allp.mean(0), float(np.hypot(*allp.T).max()), L)


def _rot(thetas: F64) -> tuple[F64, F64]:
    r = np.radians(thetas)
    return np.cos(r), np.sin(r)


def _shift_cells(off: F64, scales: F64, cos: F64, sin: F64) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Offsets (K, 2) -> cell shifts (S, T, K) for every scale and turn."""
    ox, oy = off[:, 0], off[:, 1]
    dx = scales[:, None, None] * (cos[None, :, None] * ox - sin[None, :, None] * oy)
    dy = scales[:, None, None] * (sin[None, :, None] * ox + cos[None, :, None] * oy)
    return np.rint(dy / CELL_M).astype(np.int64), np.rint(dx / CELL_M).astype(np.int64)


def _good_size(n: int) -> int:
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class _Problem:
    """One route on one map at every scale and turn: unaries, the chain, families."""

    def __init__(
        self,
        inp: RouteInput,
        m: MapData,
        learned: Sequence[Any],
        edit: RouteEdit | None,
        exit_t: float | None,
        escaped: bool,
        terms: Terms,
    ) -> None:
        self.inp, self.m, self.terms, self.edit = inp, m, terms, edit
        self.exit_t, self.escaped = exit_t, escaped
        center = edit.scale if edit is not None and 0.4 <= edit.scale <= 2.0 else 1.0
        self.scales = np.array([center * s for s in SCALE_BANK])
        self.log_prior_s = -0.5 * (np.log(np.array(SCALE_BANK)) / SCALE_PRIOR_SIGMA) ** 2
        self.thetas = np.arange(0.0, 360.0, PSI_STEP_DEG)
        self.cos, self.sin = _rot(self.thetas)
        self.groups = re_.group_objects(inp, edit)
        self.segs = _segments(inp, edit, exit_t, self.groups)
        r_max = max((s.radius for s in self.segs), default=0.0) * float(self.scales.max())
        margin = GRID_MARGIN_M + (exit_tail.EXIT_TAIL_M if exit_t is not None else 0.0)
        self.f = _fields(m, r_max + CELL_M * 2, margin)
        self.places = places_for(m, learned, terms)
        S, T = len(self.scales), len(self.thetas)
        self.shape = (S, T, self.f.h, self.f.w)

    # ------------------------------------------------------------------ unary
    def unary(self, seg: _Seg) -> tuple[F32, F32 | None]:
        """(every term but the generator places, the generator places' term or None)."""
        f, terms = self.f, self.terms
        S, T, H, W = self.shape
        U = np.zeros(self.shape, np.float32)
        P = f.pad
        # the walked path inside the outline: one correlation per (scale, turn) through the FFT
        if terms.outline > 0 and len(seg.path):
            for exit_part in (False, True):
                sel = seg.path_exit == exit_part
                if not sel.any():
                    continue
                tol = OUT_TOL_M if not exit_part else OUT_TOL_M + exit_tail.EXIT_TAIL_M
                cost = _out_cost(f.out_d, tol) * np.float32(OUT_WEIGHT * terms.outline)
                U -= self._correlate(cost, seg.path[sel], seg.radius)
        # objects: a slice of their field per (scale, turn)
        fields: list[tuple[F32, F64]] = []
        gfields: list[tuple[F32, F64]] = []
        gate_ll = _gate_ll(f) if terms.gates > 0 else None
        for kind, off, rs, _gid in seg.objs:
            if kind == "exit_gate" and gate_ll is not None:
                fields.append((gate_ll * np.float32(terms.gates), off))
            elif kind == "generator":
                g = _gen_mix(f, self.places, rs)
                if g is not None:
                    gfields.append((g, off))
        if self.escaped and terms.escape > 0 and seg is self.segs[-1] and self.exit_t is not None:
            fields.append((_escape_ll(f) * np.float32(terms.escape), seg.path[-1]))
        G = np.zeros(self.shape, np.float32) if gfields else None
        for dest, flds in ((U, fields), (G, gfields)):
            for fld, off in flds:
                assert dest is not None
                dy, dx = _shift_cells(off[None, :], self.scales, self.cos, self.sin)
                for s in range(S):
                    for t in range(T):
                        a, b = P + int(dy[s, t, 0]), P + int(dx[s, t, 0])
                        dest[s, t] += fld[a : a + H, b : b + W]
        # the player's anchors: hard evidence, analytic on the grid
        if terms.anchors > 0 and seg.anchors:
            X, Y = f.xs(), f.ys()
            for a, off in seg.anchors:
                var = a.sigma_m**2 + ANCHOR_MODEL_M**2
                ox = self.scales[:, None] * (self.cos[None, :] * off[0] - self.sin[None, :] * off[1])
                oy = self.scales[:, None] * (self.sin[None, :] * off[0] + self.cos[None, :] * off[1])
                ex = (X[None, None, None, :] + ox[:, :, None, None] - a.x) ** 2
                ey = (Y[None, None, :, None] + oy[:, :, None, None] - a.y) ** 2
                U += (-0.5 * (ex + ey) / var * terms.anchors).astype(np.float32)
        if TEMPER != 1.0:
            U *= np.float32(1.0 / TEMPER)
            if G is not None:
                G *= np.float32(1.0 / TEMPER)
        return U, G

    def _correlate(self, fld: F32, pts: F64, radius: float) -> F32:
        f = self.f
        S, T, H, W = self.shape
        p = min(int(math.ceil(radius * float(self.scales.max()) / CELL_M)) + 2, f.pad)
        crop = fld[f.pad - p : f.pad + H + p, f.pad - p : f.pad + W + p]
        hf, wf = _good_size(crop.shape[0]), _good_size(crop.shape[1])
        F = np.fft.rfft2(crop, s=(hf, wf))
        dy, dx = _shift_cells(pts, self.scales, self.cos, self.sin)
        out = np.empty(self.shape, np.float32)
        tt = np.broadcast_to(np.arange(T)[:, None], dy.shape[1:])
        for s in range(S):
            spl = np.zeros((T, hf, wf), np.float32)
            np.add.at(spl, (tt, np.clip(dy[s] + p, 0, hf - 1), np.clip(dx[s] + p, 0, wf - 1)), 1.0)
            c = np.fft.irfft2(F[None] * np.conj(np.fft.rfft2(spl)), s=(hf, wf))
            out[s] = c[:, :H, :W]
        return out

    # ------------------------------------------------------------------ links
    def end_shift(self, seg: _Seg) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        dy, dx = _shift_cells(seg.path[-1][None, :], self.scales, self.cos, self.sin)
        return dy[..., 0], dx[..., 0]

    def kernel(self, limit: float, soft: float | None = None) -> F32 | None:
        """p(start of the next piece | end of this one) on the grid (sums to 1); None = no limit."""
        if self.terms.links <= 0:
            return None
        r = limit + LINK_SLACK_M
        n = int(math.ceil((r + 3 * LINK_EDGE_M) / CELL_M))
        if 2 * n + 1 > 2 * max(self.f.h, self.f.w):
            return None
        g = CELL_M * np.arange(-n, n + 1)
        d = np.hypot(*np.meshgrid(g, g))
        k = np.exp(_radial_log(d, limit, soft))
        return (k / k.sum()).astype(np.float32)

    def gap_theta_kernel(self, sigma: float) -> F32:
        """K[t_new, t_old] across a gap whose counted heading is kept: (1 - eps) N(0, sigma) + eps uniform."""
        d = (self.thetas + 180.0) % 360.0 - 180.0
        g = np.exp(-0.5 * (d / max(sigma, 1e-3)) ** 2)
        k = (1.0 - GAP_HEAD_EPS) * g / g.sum() + GAP_HEAD_EPS / len(d)
        T = len(k)
        idx = (np.arange(T)[:, None] - np.arange(T)[None, :]) % T
        return k[idx].astype(np.float32)

    def gap_mode(self, seg: _Seg) -> tuple[F32 | None, F32 | None, F32 | None]:
        """(turn kernel within a piece, turn kernel across a kept-heading gap, radial kernel) for the link before."""
        if seg.link == "split":
            return self.theta_kernel(seg.dt_before), None, None
        k: Any = self.kernel(seg.limit_before, seg.soft_before)
        if k is not None and seg.soft_before is not None and SOFT_RADIAL:
            # a Gaussian radial term: separable, far cheaper over 60 turn images; the hard edge lies >= 3 sigma out
            k = float((seg.soft_before + LINK_SLACK_M) / SOFT_95_SIGMAS / CELL_M)
        if seg.head_before is not None and self.terms.gap_heading > 0:
            return None, self.gap_theta_kernel(float(seg.head_before)), k
        return None, None, k

    @staticmethod
    def _conv_turns(e: F32, k: Any) -> F32:
        """The radial kernel (an array, or a Gaussian's sigma in cells) over every turn image at once (cv2 channels)."""
        if k is None:
            return np.broadcast_to(e.sum(axis=(1, 2), keepdims=True) / (e.shape[1] * e.shape[2]), e.shape).copy()
        out = np.empty_like(e)
        for a in range(0, e.shape[0], 500):
            blk = np.ascontiguousarray(np.moveaxis(e[a : a + 500], 0, -1))
            out[a : a + 500] = np.moveaxis(_Problem._conv(blk, k).reshape(blk.shape), -1, 0)
        return out

    @staticmethod
    def _conv(img: F32, k: Any) -> F32:
        if k is None:
            return np.full_like(img, img.sum() / img.size)
        if isinstance(k, float):
            n = int(math.ceil(3.0 * k))
            g = cv2.getGaussianKernel(2 * n + 1, k, cv2.CV_32F)
            return cv2.sepFilter2D(img, -1, g, g, borderType=cv2.BORDER_CONSTANT)
        return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_CONSTANT)

    @staticmethod
    def _push(prob: F32, dy: NDArray[np.int64], dx: NDArray[np.int64]) -> F32:
        """sum over turns of prob[t] moved by (dy[t], dx[t]) cells (where each placement's piece ENDS)."""
        T, H, W = prob.shape
        out = np.zeros((H, W), np.float32)
        for t in range(T):
            a, b = int(dy[t]), int(dx[t])
            if abs(a) >= H or abs(b) >= W:
                continue
            out[max(a, 0) : H + min(a, 0), max(b, 0) : W + min(b, 0)] += prob[
                t, max(-a, 0) : H - max(a, 0), max(-b, 0) : W - max(b, 0)
            ]
        return out

    @staticmethod
    def _pull(img: F32, dy: NDArray[np.int64], dx: NDArray[np.int64]) -> F32:
        """out[t, i, j] = img[i + dy[t], j + dx[t]] (0 outside)."""
        H, W = img.shape
        out = np.zeros((len(dy), H, W), np.float32)
        for t in range(len(dy)):
            a, b = int(dy[t]), int(dx[t])
            if abs(a) >= H or abs(b) >= W:
                continue
            out[t, max(-a, 0) : H - max(a, 0), max(-b, 0) : W - max(b, 0)] = img[
                max(a, 0) : H + min(a, 0), max(b, 0) : W + min(b, 0)
            ]
        return out

    def theta_kernel(self, dt: float) -> F32:
        """K[t_new, t_old] = p(turn of this segment | turn of the one before), columns sum to 1 (circulant)."""
        k = self.theta_row(dt)
        T = len(k)
        idx = (np.arange(T)[:, None] - np.arange(T)[None, :]) % T
        return k[idx]

    def theta_row(self, dt: float) -> F32:
        """The circulant kernel's first column: k[d] = p(turn + d steps | turn), sums to 1."""
        pj = 1.0 - math.exp(-max(dt, 0.0) * HEAD_JUMP_RATE_S)
        d = (self.thetas + 180.0) % 360.0 - 180.0
        k = (1.0 - pj) * np.exp(-0.5 * (d / HEAD_CORE_DEG) ** 2) / HEAD_CORE_DEG
        k += pj * np.exp(-0.5 * (d / HEAD_JUMP_DEG) ** 2) / HEAD_JUMP_DEG
        return (k / k.sum()).astype(np.float32)

    @staticmethod
    def _theta_conv(e: F32, kt: F32, transpose: bool = False) -> F32:
        """Over the turn axis (axis 0): K @ e (or K.T @ e)."""
        k = kt.T if transpose else kt
        return (k @ e.reshape(e.shape[0], -1)).reshape(e.shape)

    @staticmethod
    def _move(prob: F32, dy: NDArray[np.int64], dx: NDArray[np.int64], sign: int) -> F32:
        """Per turn t: sign +1 -> out[t, i + dy, j + dx] = prob[t, i, j] (push); -1 -> out[t, i, j] = prob[t, i + dy,
        j + dx] (pull). Zero outside."""
        T, H, W = prob.shape
        out = np.zeros_like(prob)
        for t in range(T):
            a, b = int(dy[t]) * sign, int(dx[t]) * sign
            if abs(a) >= H or abs(b) >= W:
                continue
            out[t, max(a, 0) : H + min(a, 0), max(b, 0) : W + min(b, 0)] = prob[
                t, max(-a, 0) : H - max(a, 0), max(-b, 0) : W - max(b, 0)
            ]
        return out

    def forward(self, U: list[F32], q0: int = 0, before: list[F32] | None = None) -> tuple[list[F32], F64]:
        """alpha per segment and log Z per scale; from segment ``q0`` on, with the alphas ``before`` it (a rerun)."""
        S = self.shape[0]
        alphas: list[F32] = list(before[:q0]) if before is not None else []
        for q, seg in enumerate(self.segs):
            if q < len(alphas):
                continue
            if q == 0:
                alphas.append(U[0].copy())
                continue
            prev = alphas[-1]
            dy, dx = self.end_shift(self.segs[q - 1])
            a = np.empty(self.shape, np.float32)
            kt, kg, k = self.gap_mode(seg)
            for s in range(S):
                mx = float(prev[s].max())
                if not math.isfinite(mx):
                    a[s] = -np.inf
                    continue
                pr = np.exp(prev[s] - mx)
                if kt is not None:
                    g = self._theta_conv(self._move(pr, dy[s], dx[s], +1), kt)
                elif kg is not None:
                    g = self._conv_turns(self._theta_conv(self._move(pr, dy[s], dx[s], +1), kg), k)
                else:
                    g = self._conv(self._push(pr, dy[s], dx[s]), k)[None]
                with np.errstate(divide="ignore"):
                    a[s] = U[q][s] + np.log(np.maximum(g, 0.0)) + mx
            alphas.append(a)
        last = alphas[-1].reshape(S, -1)
        mx = last.max(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            logz = np.where(np.isfinite(mx), np.log(np.exp(last - mx[:, None]).sum(1)) + mx, -np.inf)
        return alphas, logz

    def backward(self, U: list[F32]) -> list[F32]:
        S = self.shape[0]
        n = len(self.segs)
        betas: list[F32] = [np.zeros(self.shape, np.float32) for _ in range(n)]
        for q in range(n - 2, -1, -1):
            nxt = self.segs[q + 1]
            dy, dx = self.end_shift(self.segs[q])
            kt, kg, k = self.gap_mode(nxt)
            for s in range(S):
                v = U[q + 1][s] + betas[q + 1][s]
                mx = float(v.max())
                if not math.isfinite(mx):
                    betas[q][s] = -np.inf
                    continue
                h = np.exp(v - mx)
                if kt is not None:
                    back = self._move(self._theta_conv(h, kt, transpose=True), dy[s], dx[s], -1)
                elif kg is not None:
                    back = self._move(self._conv_turns(self._theta_conv(h, kg, transpose=True), k), dy[s], dx[s], -1)
                else:
                    j = self._conv(h.sum(0), k)
                    back = self._pull(j, dy[s], dx[s])
                with np.errstate(divide="ignore"):
                    betas[q][s] = np.log(np.maximum(back, 0.0)) + mx
        return betas

    # ------------------------------------------------------------------ geometry of placements
    def centre_cells(self, seg: _Seg) -> tuple[F64, F64]:
        """Map position (S, T, 1, 1) offsets of the piece's centre from its start."""
        c = seg.centroid
        ox = self.scales[:, None] * (self.cos[None, :] * c[0] - self.sin[None, :] * c[1])
        oy = self.scales[:, None] * (self.sin[None, :] * c[0] + self.cos[None, :] * c[1])
        return ox[:, :, None, None], oy[:, :, None, None]

    def family_mask(self, seg: _Seg, cx: float, cy: float, th: float) -> NDArray[np.bool_]:
        ox, oy = self.centre_cells(seg)
        X, Y = self.f.xs(), self.f.ys()
        d2 = (X[None, None, None, :] + ox - cx) ** 2 + (Y[None, None, :, None] + oy - cy) ** 2
        mask = d2 <= SAME_M**2
        if seg.radius >= ANGLE_MIN_M:
            dth = np.abs((self.thetas - th + 180.0) % 360.0 - 180.0)
            mask &= (dth <= SAME_DEG)[None, :, None, None]
        return mask

    def pose_of(self, seg: _Seg, s: int, t: int, i: int, j: int) -> tuple[float, float, float, float]:
        """(x0, y0, psi, scale) with map = scale R(psi) p + (x0, y0) for the route frame point p."""
        sc, c, sn = float(self.scales[s]), float(self.cos[t]), float(self.sin[t])
        X, Y = self.f.gx0 + CELL_M * j, self.f.gy0 + CELL_M * i
        x0 = X - sc * (c * seg.start[0] - sn * seg.start[1])
        y0 = Y - sc * (sn * seg.start[0] + c * seg.start[1])
        return x0, y0, float(self.thetas[t]), sc

    def centre_of(self, seg: _Seg, s: int, t: int, i: int, j: int) -> tuple[float, float]:
        ox, oy = self.centre_cells(seg)
        return self.f.gx0 + CELL_M * j + float(ox[s, t, 0, 0]), self.f.gy0 + CELL_M * i + float(oy[s, t, 0, 0])


def _lse(a: F64 | F32) -> float:
    a = np.asarray(a, dtype=np.float64)
    mx = float(np.max(a)) if a.size else -math.inf
    if not math.isfinite(mx):
        return -math.inf
    return float(np.log(np.exp(a - mx).sum()) + mx)


def _apply(pose: tuple[float, float, float, float], x: F64, y: F64) -> tuple[F64, F64]:
    x0, y0, psi, sc = pose
    r = math.radians(psi)
    c, s = sc * math.cos(r), sc * math.sin(r)
    return c * x - s * y + x0, s * x + c * y + y0


# ================================================================================================= entry point
def learned_places(learned: Any, exclude: Any = None) -> list[Any] | None:
    """The learned generator places of one map from what the page has: the raw ``map_layout`` entry
    (``section["by_map"][map_id]``: {"generators": [...], ...}), a list of candidates (objects or dicts), or nothing.
    None when the map waits for a floor state (``{"waiting_for": "floors"}``: nothing is proposed there).

    ``exclude``: the trial being placed - (session, start_ns) (every trial of that session) or "<session>#<trial>".
    Its own visits are taken out of every place (the weight shrinks by their share; a place only it made is gone): a
    trial must not be placed by its own earlier placement. Without ``exclude`` only places that two or more trials
    made are used, so that forgetting it cannot make a trial confirm itself."""
    if learned is None:
        return []
    if isinstance(learned, dict):
        if learned.get("waiting_for"):
            return None
        items = learned.get("generators", [])
    else:
        items = learned
    if not isinstance(items, (list, tuple)):
        return []
    if isinstance(exclude, (tuple, list)) and exclude:
        session = str(exclude[0])

        def mine(k: str) -> bool:
            return k.split("#", 1)[0] == session
    elif isinstance(exclude, str):

        def mine(k: str) -> bool:
            return k == exclude
    else:
        mine = None
    out = []
    for c in items:
        members = c.get("members", []) if isinstance(c, dict) else getattr(c, "members", [])
        members = [str(k) for k in members] if isinstance(members, (list, tuple)) else []
        if mine is None:
            n = len(set(members)) if members else int(_get(c, "trials", 0) or 0)
            if n >= 2:
                out.append(c)
            continue
        own = sum(mine(k) for k in members)
        if own == 0:
            out.append(c)
        elif own < len(members):
            keep = (len(members) - own) / len(members)
            d = dict(c) if isinstance(c, dict) else {k: _get(c, k) for k in ("kind", "x", "y", "sigma", "approx")}
            d["weight"] = float(_get(c, "weight", 1.0) or 1.0) * keep
            d["members"] = [k for k in members if not mine(k)]
            out.append(d)
    return out


def _get(c: Any, k: str, d: Any = None) -> Any:
    return c.get(k, d) if isinstance(c, dict) else getattr(c, k, d)


def _input_ok(inp: Any) -> bool:
    try:
        n = len(inp.t)
        arrs = [np.asarray(a, float) for a in (inp.t, inp.x, inp.y, inp.length)]
    except (AttributeError, TypeError, ValueError):
        return False
    return (
        n >= 2
        and all(a.shape == (n,) and bool(np.isfinite(a).all()) for a in arrs)
        and bool(np.all(np.diff(arrs[0]) >= 0.0))
    )


def propose(
    inp: RouteInput,
    m: MapData,
    learned: Any = None,
    edit: RouteEdit | None = None,
    limit: int = 5,
    *,
    exclude: Any = None,
) -> tuple[Proposal, ...]:
    """The best placements of a finished route on its map, best first (at most ``limit``). Pure and deterministic;
    () when there is nothing to say (no outline, two floors, a route too short) - never raises for odd input.

    ``learned``: the map's raw ``map_layout`` entry or a list of learned generator places (``learned_places``).
    ``edit``: what the player already set; its player anchors are hard evidence and come back untouched in every
    proposal. ``inp.exit_t`` / ``inp.escaped``: from when the route may run past the outer wall (exit_tail) and whether
    it ended in an escape. ``exclude``: this trial ((session, start_ns) or "<session>#<trial>"), so that its own earlier
    placement does not place it; without it only places that two or more trials made are used."""
    try:
        spots = learned_places(learned, exclude)
        if spots is None or m is None or m.is_multi_floor or not _input_ok(inp):
            return ()
        got = _run(inp, m, spots, edit, limit, *_exit(inp), DEFAULT_TERMS, None, (learned, exclude))[0]
        return tuple(p.proposal for p in got)
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError, cv2.error):
        log.exception("route_autoplace.propose failed (%s); no proposals", getattr(m, "id", "?"))
        return ()


def propose_placed(
    inp: RouteInput,
    m: MapData,
    learned_spots: Sequence[Any] = (),
    edit: RouteEdit | None = None,
    limit: int = 5,
    *,
    terms: Terms = DEFAULT_TERMS,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[Placed, ...]:
    """``propose`` with each proposal's per-sample map positions and per-piece poses (the bench, the page);
    ``learned_spots`` already chosen (``learned_places``)."""
    return _run(inp, m, learned_spots, edit, limit, *_exit(inp), terms, checkpoint, (learned_spots, None))[0]


def _exit(inp: RouteInput) -> tuple[float | None, bool]:
    t = getattr(inp, "exit_t", None)
    return (None if t is None else float(t)), bool(getattr(inp, "escaped", False))


_RUNS: OrderedDict[tuple[Any, ...], tuple[tuple[tuple[Placed, ...], Callable[[F64], F64] | None], Any]] = OrderedDict()


def _run(
    inp: RouteInput,
    m: MapData,
    learned_spots: Sequence[Any],
    edit: RouteEdit | None,
    limit: int,
    exit_t: float | None,
    escaped: bool,
    terms: Terms,
    checkpoint: Callable[[], None] | None = None,
    ident: Any = None,
) -> tuple[tuple[Placed, ...], Callable[[F64], F64] | None]:
    """The proposals and the posterior spread of the route's place per moment (``ask_next``). The last two runs are
    kept in memory, keyed by the identity of the input objects (the page asks both for one opened trial)."""
    src = ident if ident is not None else (learned_spots, None)
    consts = (SHARE_CAL_A, SHARE_CAL_B, SEG_M, MAX_SEGMENTS, SCALE_BANK, LIST_TRUST, TEMPER, GAP_HEAD_EPS, SOFT_RADIAL)
    key = (id(inp), id(m), m.id, id(src[0]), src[1], edit, int(limit), exit_t, escaped, terms, consts)
    hit = _RUNS.get(key)
    if hit is not None:
        _RUNS.move_to_end(key)
        return hit[0]
    got = _compute(inp, m, learned_spots, edit, limit, exit_t, escaped, terms, checkpoint)
    _RUNS[key] = (got, (inp, m, src[0]))  # the objects stay alive while cached: their ids cannot be reused
    while len(_RUNS) > 2:
        _RUNS.popitem(last=False)
    return got


def _calibrated(share: float) -> float:
    """The model's share -> how often such a placement was right (logistic map fitted on simulator seeds 9000-9049,
    docs/LOCALIZATION.md): the raw share was overconfident above 0.2."""
    p = min(max(share, 1e-6), 1.0 - 1e-6)
    return 1.0 / (1.0 + math.exp(-(SHARE_CAL_A * math.log(p / (1.0 - p)) + SHARE_CAL_B)))


@dataclass
class _Model:
    """One reading of the evidence (with / without the list of places) and its chain."""

    logw: float  # log prior + log evidence
    U: list[F32]
    alphas: list[F32]
    betas: list[F32]
    tot: float  # log evidence (over scales)
    w: float = 0.0  # posterior weight


def _compute(
    inp: RouteInput,
    m: MapData,
    learned_spots: Sequence[Any],
    edit: RouteEdit | None,
    limit: int,
    exit_t: float | None,
    escaped: bool,
    terms: Terms,
    checkpoint: Callable[[], None] | None,
) -> tuple[tuple[Placed, ...], Callable[[F64], F64] | None]:
    if not m.has_geometry or len(inp.t) < 2 or float(inp.length[-1]) < MIN_PIECE_M:
        return (), None
    pr = _Problem(inp, m, learned_spots, edit, exit_t, escaped, terms)
    if not pr.segs:
        return (), None
    base, gens = [], []
    for seg in pr.segs:
        u, g = pr.unary(seg)
        base.append(u)
        gens.append(g)
        if checkpoint is not None:
            checkpoint()
    with_list = [u if g is None else u + g for u, g in zip(base, gens, strict=True)]
    # The list of places may be wrong for this trial as a whole (shuffled, another layout): a mixture of "the list
    # holds" (prior LIST_TRUST) and "it says nothing", weighted by how well each explains the trial.
    variants = [(0.0, with_list)]
    if 0.0 < LIST_TRUST < 1.0 and any(g is not None for g in gens):
        variants = [(math.log(LIST_TRUST), with_list), (math.log(1.0 - LIST_TRUST), base)]
    models = []
    for lw, U_m in variants:
        al, lz = pr.forward(U_m)
        t_m = _lse(lz + pr.log_prior_s)
        if math.isfinite(t_m):
            models.append(_Model(lw + t_m, U_m, al, pr.backward(U_m), t_m))
    if not models:
        return (), None
    tot = _lse(np.array([md.logw for md in models]))
    for md in models:
        md.w = math.exp(md.logw - tot)
    margs = []
    for q in range(len(pr.segs)):
        parts = [
            (md.alphas[q] + md.betas[q] + ((pr.log_prior_s - md.tot).astype(np.float32) + np.float32(math.log(md.w)))
             [:, None, None, None])
            for md in models if md.w > 1e-12
        ]  # fmt: skip
        margs.append(parts[0] if len(parts) == 1 else np.logaddexp(parts[0], parts[1]))  # log marginal (all scales)
    main = max(models, key=lambda md: md.w)
    U, alphas, betas = main.U, main.alphas, main.betas

    # families of every segment; the lead is the most uncertain one worth judging
    def families(q: int, n: int) -> list[tuple[float, tuple[int, int, int, int], NDArray[np.bool_]]]:
        """Disjoint families of segment q, heaviest first: (mass, best pose, cells)."""
        lp = margs[q]
        alive = np.ones(lp.shape, bool)
        out = []
        for _ in range(n):
            v = np.where(alive, lp, -np.inf)
            idx = int(np.argmax(v))
            if not math.isfinite(float(v.flat[idx])):
                break
            s, t, i, j = np.unravel_index(idx, lp.shape)
            cx, cy = pr.centre_of(pr.segs[q], s, t, i, j)
            mask = pr.family_mask(pr.segs[q], cx, cy, float(pr.thetas[t])) & alive
            mass = math.exp(_lse(lp[mask])) if mask.any() else 0.0
            out.append((mass, (int(s), int(t), int(i), int(j)), mask))
            alive &= ~mask
            if mass < 1e-4:
                break
        return out

    # Every piece is judged at its middle segment (the page's "right": within SAME_M / SAME_DEG there). The
    # proposals are the disjoint families of the most uncertain of those, each completed by the best placement of
    # every other segment; a proposal's share = P(every piece's middle is in its family), exact: Z restricted / Z.
    reps = []
    for k in sorted({sg.piece for sg in pr.segs}):
        qs = [q for q, sg in enumerate(pr.segs) if sg.piece == k]
        mid = 0.5 * (pr.inp.length[pr.segs[qs[0]].i0] + pr.inp.length[pr.segs[qs[-1]].i1 - 1])
        reps.append(next((q for q in qs if pr.inp.length[pr.segs[q].i1 - 1] >= mid), qs[-1]))
    top_mass = {}
    for q in reps:
        f1 = families(q, 1)
        top_mass[q] = f1[0][0] if f1 else 1.0
    judged = [q for q in reps if pr.segs[q].length >= 10.0] or reps
    lead = min(judged, key=lambda q: (top_mass[q], q))
    fams = families(lead, max(int(limit), 1) + 1)
    fams = [f for f in fams if f[0] >= 0.01 * fams[0][0]] if fams else fams

    placed: list[tuple[list[tuple[int, int, int, int]], float, NDArray[np.bool_]]] = []
    for mass, pose, fmask in fams:
        chain = _complete(pr, U, alphas, betas, lead, pose)
        if all(chain != c for c, _m, _f in placed):
            placed.append((chain, mass, fmask))
    results = []
    ex_share = ex_mass = 0.0
    for rank, (chain, mass, fmask) in enumerate(placed):
        masks = {}
        for q in range(len(pr.segs)):
            s, t, i, j = chain[q]
            cx, cy = pr.centre_of(pr.segs[q], s, t, i, j)
            masks[q] = pr.family_mask(pr.segs[q], cx, cy, float(pr.thetas[t]))
        piece_share = tuple(min(math.exp(_lse(margs[q][masks[q]])), 1.0) for q in range(len(pr.segs)))
        masks[lead] = fmask  # disjoint between proposals: the shares add up to at most 1
        if len(reps) == 1:
            share = mass
        elif rank >= EXACT_SHARES and ex_mass > 0:  # cost: the exact ratio of the heavier ones, within what is left
            share = min(mass * ex_share / ex_mass, max(1.0 - sum(r[0] for r in results), 0.0))
        else:
            share = 0.0
            # a reading with little weight shares the main reading's restricted pass (cost; error <= its weight)
            for md in [mm for mm in models if mm.w >= MINOR_MODEL_W] or [main]:
                Ur = [np.where(masks[q], u, -np.inf).astype(np.float32) if q in reps else u for q, u in enumerate(md.U)]
                _, lzr = pr.forward(Ur, reps[0], md.alphas)
                share += math.exp(min(_lse(lzr + pr.log_prior_s) - md.tot, 0.0)) * (
                    md.w if md is not main else main.w + sum(mm.w for mm in models if mm.w < MINOR_MODEL_W)
                )
            ex_share, ex_mass = ex_share + share, ex_mass + mass
        results.append((share, chain, piece_share))
    results = _cross_terms(pr, results)
    results = [(_calibrated(sh), ch, ps) for sh, ch, ps in results]
    total = sum(r[0] for r in results)
    if total > 1.0:
        results = [(sh / total, ch, ps) for sh, ch, ps in results]
    results.sort(key=lambda r: -r[0])
    out = tuple(_placed(pr, share, chain, ps) for share, chain, ps in results[: max(int(limit), 1)])
    return out, _spread_fn(pr, margs)


def _spread_fn(pr: _Problem, margs: list[F32]) -> Callable[[F64], F64]:
    """t (trial seconds) -> posterior spread (m, the RMS distance from the mean place) of the route at t. Inside a
    gap: inf (nobody can say where they were)."""
    X, Y = pr.f.xs(), pr.f.ys()
    mom = []
    for lp in margs:
        P = np.exp(lp.astype(np.float64))
        a0 = P.sum((2, 3))
        px, py = P.sum(2), P.sum(3)  # (S, T, W), (S, T, H)
        mom.append((a0, px @ X, px @ (X * X), py @ Y, py @ (Y * Y)))
    inp = pr.inp
    rot_c = pr.scales[:, None, None] * pr.cos[None, :, None]
    rot_s = pr.scales[:, None, None] * pr.sin[None, :, None]

    def spread(ts: F64) -> F64:
        ts = np.atleast_1d(np.asarray(ts, float))
        out = np.full(len(ts), np.inf)
        for q, seg in enumerate(pr.segs):
            t0, t1 = float(inp.t[seg.i0]), float(inp.t[seg.i1 - 1])
            sel = (ts >= t0) & (ts <= t1) & ~np.isfinite(out)
            if not sel.any():
                continue
            ox0 = np.interp(ts[sel], inp.t, inp.x) - seg.start[0]
            oy0 = np.interp(ts[sel], inp.t, inp.y) - seg.start[1]
            ox = rot_c * ox0 - rot_s * oy0  # (S, T, K)
            oy = rot_s * ox0 + rot_c * oy0
            a0, a1x, a2x, a1y, a2y = (v[:, :, None] for v in mom[q])
            ex = (a1x + ox * a0).sum((0, 1))
            ey = (a1y + oy * a0).sum((0, 1))
            vx = (a2x + 2 * ox * a1x + ox * ox * a0).sum((0, 1)) - ex * ex
            vy = (a2y + 2 * oy * a1y + oy * oy * a0).sum((0, 1)) - ey * ey
            out[sel] = np.sqrt(np.maximum(vx + vy, 0.0))
        return out

    return spread


ASK_SPREAD_M = 8.0  # no question when the placements lie closer together than this everywhere (the "right" radius)
ASK_STEP_S = 2.0  # moments considered
ASK_AWAY_S = 3.0  # not this close to a point the player already set
ASK_FIXED_M = 5.0  # a piece is fixed by two of the player's points at least this far apart


def ask_next(
    inp: RouteInput,
    m: MapData,
    learned: Any = None,
    edit: RouteEdit | None = None,
    proposals: Sequence[Proposal] | None = None,
    *,
    showable: Callable[[float], bool] | Sequence[tuple[float, float]] | None = None,
    exclude: Any = None,
) -> Question | None:
    """The one moment whose place would help most, or None when the placements agree within ``ASK_SPREAD_M``.

    Order (docs/research/2026-12-16/outlook.md P1: the FIRST question must not be the most-spread moment): a piece the
    player has not touched is asked at its first generator stop (a moment they recognise), else at its start - the
    longest such piece first; after that, the moment where the placements lie farthest apart. Never inside a gap,
    never near a point already set, never where there is no picture: ``showable`` is a predicate ``showable(t)`` or the
    (t0, t1) windows that can be shown. ``proposals`` is accepted for the page's convenience; the spread comes from the
    run ``propose`` made for the same objects (kept in memory).

    None means "nothing left to ask" (or nothing to say: no outline, two floors, odd input). A failure is logged and
    RAISED - the page must not read it as "placed well enough"."""
    del proposals
    spots = learned_places(learned, exclude)
    if spots is None or m is None or m.is_multi_floor or not _input_ok(inp):
        return None
    try:
        return _ask(inp, m, spots, edit, _shown(showable), *_exit(inp), (learned, exclude))
    except Exception:
        log.exception("route_autoplace.ask_next failed (%s)", getattr(m, "id", "?"))
        raise


def _shown(showable: Any) -> Callable[[float], bool] | None:
    """A predicate from what the page hands: None, a callable, or a sequence of (t0, t1) windows with a picture."""
    if showable is None or callable(showable):
        return showable
    wins = [(float(a), float(b)) for a, b in showable]
    return lambda t: any(a <= t <= b for a, b in wins)


def _ask(
    inp: RouteInput,
    m: MapData,
    spots: Sequence[Any],
    edit: RouteEdit | None,
    showable: Callable[[float], bool] | None,
    exit_t: float | None,
    escaped: bool,
    ident: Any,
) -> Question | None:
    placed, spread = _run(inp, m, spots, edit, 5, exit_t, escaped, DEFAULT_TERMS, None, ident)
    if not placed or spread is None:
        return None
    player = [a for a in (edit.anchors if edit is not None else ()) if a.source == "player"]

    def ok(t: float) -> bool:
        if any(g.t0 - 0.5 <= t <= g.t1 + 0.5 for g in inp.gaps) or any(abs(a.t - t) < ASK_AWAY_S for a in player):
            return False
        return showable is None or bool(showable(t))

    ts = np.arange(float(inp.t[0]) + 1.0, float(inp.t[-1]) - 0.5, ASK_STEP_S)
    sp = spread(ts)
    if not np.isfinite(sp).any() or float(np.nanmax(np.where(np.isfinite(sp), sp, 0.0))) < ASK_SPREAD_M:
        return None
    # 1. an untouched piece: its first generator stop, else its start (longest piece first)
    untouched = []
    for i0, i1 in inp.pieces:
        t0, t1 = float(inp.t[i0]), float(inp.t[i1 - 1])
        if any(t0 <= a.t <= t1 for a in player):
            continue
        inside = (ts >= t0) & (ts <= t1) & np.isfinite(sp)
        if inside.any() and float(sp[inside].max()) >= ASK_SPREAD_M:
            untouched.append((float(inp.length[i1 - 1] - inp.length[i0]), t0, t1))
    for _L, t0, t1 in sorted(untouched, reverse=True):
        gens = sorted(st[0] for st in inp.stops if st[2] == "generator" and t0 <= st[0] <= t1)
        for t in [g + 1.0 for g in gens] + [float(v) for v in ts[(ts >= t0) & (ts <= t1)]]:
            if ok(t):
                why = ("Where was this generator? One point places this part of the route." if t - 1.0 in gens
                       else "Where were you here? One point places this part of the route.")  # fmt: skip
                return Question(round(float(t), 2), why, round(float(spread(np.array([t]))[0]), 1))
    # 2. the moment where the placements lie farthest apart
    order = np.argsort(-np.where(np.isfinite(sp), sp, -1.0))
    for k in order:
        if not np.isfinite(sp[k]) or sp[k] < ASK_SPREAD_M:
            break
        t = float(ts[k])
        if ok(t):
            return Question(round(float(t), 2), "Where were you here? Here the possible placements lie furthest apart.",
                            round(float(sp[k]), 1))  # fmt: skip
    return None


def _complete(
    pr: _Problem, U: list[F32], alphas: list[F32], betas: list[F32], lead: int, pose: tuple[int, int, int, int]
) -> list[tuple[int, int, int, int]]:
    """The best placement of every other segment given the lead's (one scale for the trial)."""
    s = pose[0]
    n = len(pr.segs)
    chain: list[tuple[int, int, int, int] | None] = [None] * n
    chain[lead] = pose
    X, Y = pr.f.xs(), pr.f.ys()
    ii, jj = np.arange(pr.f.h)[:, None], np.arange(pr.f.w)[None, :]
    for q in range(lead + 1, n):
        seg = pr.segs[q]
        _, tp, ip, jp = chain[q - 1]  # type: ignore[misc]
        dy, dx = pr.end_shift(pr.segs[q - 1])
        ey, ex = ip + int(dy[s, tp]), jp + int(dx[s, tp])
        kt, kg, _k = pr.gap_mode(seg)
        if kt is not None:
            with np.errstate(divide="ignore"):
                lt = np.log(kt[:, tp])
            lk = lt[:, None, None] - ((ii - ey) ** 2 + (jj - ex) ** 2)[None].astype(np.float32)
        else:
            lk = _link_log(pr, seg.limit_before, X[None, :] - (pr.f.gx0 + CELL_M * ex),
                           Y[:, None] - (pr.f.gy0 + CELL_M * ey), seg.soft_before)[None]  # fmt: skip
            if kg is not None:
                lk = lk + np.log(kg[:, tp])[:, None, None]
        v = U[q][s] + betas[q][s] + lk
        t, i, j = np.unravel_index(int(np.argmax(v)), v.shape)
        chain[q] = (s, int(t), int(i), int(j))
    for q in range(lead - 1, -1, -1):
        nxt = pr.segs[q + 1]
        _, tn, i_n, jn = chain[q + 1]  # type: ignore[misc]
        dy, dx = pr.end_shift(pr.segs[q])
        # the end of q under each (t, i, j) = its start cell + shift(t)
        ei = ii[None] + dy[s][:, None, None]
        ej = jj[None] + dx[s][:, None, None]
        kt, kg, _k = pr.gap_mode(nxt)
        if kt is not None:
            with np.errstate(divide="ignore"):
                lt = np.log(kt[tn, :])
            lk = lt[:, None, None] - ((ei - i_n) ** 2 + (ej - jn) ** 2).astype(np.float32)
        else:
            lk = _link_log(pr, nxt.limit_before, CELL_M * (ej - jn), CELL_M * (ei - i_n), nxt.soft_before)
            if kg is not None:
                lk = lk + np.log(kg[tn, :])[:, None, None]
        v = alphas[q][s] + lk
        t, i, j = np.unravel_index(int(np.argmax(v)), v.shape)
        chain[q] = (s, int(t), int(i), int(j))
    return [c for c in chain if c is not None]


def _link_log(pr: _Problem, limit: float, dx: Any, dy: Any, soft: float | None = None) -> F32:
    if pr.terms.links <= 0:
        return np.zeros(np.broadcast(dx, dy).shape, np.float32)
    return _radial_log(np.hypot(dx, dy), limit, soft).astype(np.float32)


def _radial_log(d: Any, limit: float, soft: float | None) -> Any:
    """log p(the next piece starts d metres from where this one ended), unnormalised. Without a soft limit: flat up to
    the hard limit (+ slack), a soft edge beyond. With one (carry_motion: 95 % of the carries end within it): a
    Gaussian whose 95 % radius is the soft limit, and the hard limit's edge on top."""
    r = limit + LINK_SLACK_M
    hard = -0.5 * (np.maximum(d - r, 0.0) / LINK_EDGE_M) ** 2
    if soft is None or not SOFT_RADIAL:
        return hard
    sig = (soft + LINK_SLACK_M) / SOFT_95_SIGMAS
    return hard - 0.5 * (np.asarray(d) / sig) ** 2


def _cross_terms(
    pr: _Problem, results: list[tuple[float, list[tuple[int, int, int, int]], tuple[float, ...]]]
) -> list[tuple[float, list[tuple[int, int, int, int]], tuple[float, ...]]]:
    """Objects of DIFFERENT pieces: one generator re-visited or two apart; at most two gates. The chain cannot hold
    these (they join pieces that are not neighbours), so each proposal's share is reweighted by them and the
    proposals keep their total."""
    if len({sg.piece for sg in pr.segs}) < 2 or not results:
        return results
    out = []
    for share, chain, ps in results:
        gens: list[tuple[int, float, float, int]] = []
        gates: list[tuple[float, float]] = []
        for q, (s, t, i, j) in enumerate(chain):
            seg = pr.segs[q]
            pose = pr.pose_of(seg, s, t, i, j)
            for kind, off, _rs, gid in seg.objs:
                p = seg.start + off
                x, y = _apply(pose, np.array([p[0]]), np.array([p[1]]))
                if kind == "generator":
                    gens.append((seg.piece, float(x[0]), float(y[0]), gid))
                elif kind == "exit_gate":
                    gates.append((float(x[0]), float(y[0])))
        c = 0.0
        if pr.terms.gens_apart > 0:
            for a in range(len(gens)):
                for b in range(a + 1, len(gens)):
                    if gens[a][0] == gens[b][0] or gens[a][3] == gens[b][3]:
                        continue  # one piece: its drift is in the route sigma; one (unsure) group: both readings
                    d = math.hypot(gens[a][1] - gens[b][1], gens[a][2] - gens[b][2])
                    if GENS_SAME_M < d < GENS_APART_M:
                        c -= GENS_BETWEEN_NATS * pr.terms.gens_apart
        if pr.terms.two_gates > 0 and len(gates) > 2:
            places: list[tuple[float, float]] = []
            for g in gates:
                if all(math.hypot(g[0] - p[0], g[1] - p[1]) > GATE_SAME_M for p in places):
                    places.append(g)
            c -= THIRD_GATE_NATS * max(len(places) - 2, 0) * pr.terms.two_gates
        out.append((share, chain, ps, c))
    total = sum(r[0] for r in out)
    w = np.array([r[0] * math.exp(r[3] / TEMPER) for r in out])
    if w.sum() <= 0:
        return [(r[0], r[1], r[2]) for r in out]
    w = w / w.sum() * total
    return [(float(wi), r[1], r[2]) for wi, r in zip(w, out, strict=True)]


# ================================================================================================= the answer
def _fmt_t(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _placed(
    pr: _Problem, share: float, chain: list[tuple[int, int, int, int]], piece_share: tuple[float, ...]
) -> Placed:
    inp = pr.inp
    n = len(inp.t)
    x, y = np.zeros(n), np.zeros(n)
    poses_seg = [pr.pose_of(pr.segs[q], *chain[q]) for q in range(len(pr.segs))]
    pieces = inp.pieces
    poses: list[tuple[float, float, float, float]] = []
    pshare: list[float] = []
    for k, (i0, i1) in enumerate(pieces):
        qs = [q for q, sg in enumerate(pr.segs) if sg.piece == k]
        if not qs:  # folded piece: take the next placed one's pose (it is short and empty)
            qs = [next((q for q, sg in enumerate(pr.segs) if sg.piece > k), len(pr.segs) - 1)]
        poses.append(poses_seg[qs[0]])
        pshare.append(min(piece_share[q] for q in qs))
        px, py = inp.x[i0:i1], inp.y[i0:i1]
        if len(qs) == 1:
            x[i0:i1], y[i0:i1] = _apply(poses_seg[qs[0]], px, py)
            continue
        # segments of one piece: each sample between the two nearest segment centres, blended (no seam)
        cen = np.array([0.5 * (inp.length[pr.segs[q].i0] + inp.length[pr.segs[q].i1 - 1]) for q in qs])
        xs = np.stack([_apply(poses_seg[q], px, py)[0] for q in qs])
        ys = np.stack([_apply(poses_seg[q], px, py)[1] for q in qs])
        pos = np.interp(inp.length[i0:i1], cen, np.arange(len(qs), dtype=float))
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(qs) - 1)
        w = pos - lo
        cols = np.arange(i1 - i0)
        x[i0:i1] = (1 - w) * xs[lo, cols] + w * xs[hi, cols]
        y[i0:i1] = (1 - w) * ys[lo, cols] + w * ys[hi, cols]
    for k in range(1, len(pieces)):  # inside a gap: the straight link
        j0, i0 = pieces[k - 1][1], pieces[k][0]
        if i0 > j0:
            x[j0:i0] = np.linspace(x[j0 - 1], x[i0], i0 - j0 + 2)[1:-1]
            y[j0:i0] = np.linspace(y[j0 - 1], y[i0], i0 - j0 + 2)[1:-1]
    if pieces and pieces[0][0] > 0:
        x[: pieces[0][0]], y[: pieces[0][0]] = x[pieces[0][0]], y[pieces[0][0]]
    if pieces and pieces[-1][1] < n:
        x[pieces[-1][1] :], y[pieces[-1][1] :] = x[pieces[-1][1] - 1], y[pieces[-1][1] - 1]
    if pr.m.is_multi_floor:
        share = 0.0  # one outline for two floors (localizer.MULTI_FLOOR_AREA_ONLY): a guess at most
    anchors = _auto_anchors(pr, poses, x, y)
    x0, y0, psi, sc = poses[0]
    edit = RouteEdit(
        float(x0), float(y0), float(psi) % 360.0, float(sc), anchors,
        pr.edit.joins if pr.edit is not None else (), pr.edit.splits if pr.edit is not None else (),
    )  # fmt: skip
    prop = Proposal(edit, round(float(min(max(share, 0.0), 1.0)), 4), _reasons(pr, share, x, y, pshare))
    return Placed(prop, x, y, tuple(poses), tuple(pshare), tuple(pieces))


def _auto_anchors(pr: _Problem, poses: list[tuple[float, float, float, float]], x: F64, y: F64) -> tuple[Anchor, ...]:
    """The player's anchors, and per segment two "auto" points that fix it (at 25 % and 75 % of its path) where the
    player has not fixed it already."""
    inp = pr.inp
    player = [a for a in (pr.edit.anchors if pr.edit is not None else ()) if a.source == "player"]
    out: list[Anchor] = list(player)  # the same objects: untouched, locked or not
    for seg in pr.segs:
        i0, i1 = seg.i0, seg.i1
        t0, t1 = float(inp.t[i0]), float(inp.t[i1 - 1])
        mine = [a for a in player if t0 <= a.t <= t1]
        if len(mine) >= 2 and max(math.hypot(a.x - b.x, a.y - b.y) for a in mine for b in mine) > 5.0:
            continue
        L0, L = float(inp.length[i0]), float(inp.length[i1 - 1] - inp.length[i0])
        want = (0.25, 0.75) if not mine else (0.25 if mine[0].t > 0.5 * (t0 + t1) else 0.75,)
        for frac in want:
            i = int(np.clip(np.searchsorted(inp.length, L0 + frac * L), i0, i1 - 1))
            t = float(inp.t[i])
            if any(abs(a.t - t) < 0.05 for a in out):
                continue
            out.append(Anchor(round(t, 2), "point", float(x[i]), float(y[i]), 4.0, None, "auto"))  # plain floats
    return tuple(sorted(out, key=lambda a: a.t))


def _reasons(pr: _Problem, share: float, x: F64, y: F64, pshare: list[float]) -> tuple[str, ...]:
    inp, f = pr.inp, pr.f
    out: list[str] = []
    if pr.m.is_multi_floor:
        out.append("This map has two floors drawn as one: any placement is a guess.")
    elif share < SURE_SHARE:
        out.append(f"A guess: this placement holds {share:.0%} of the evidence among all placements tried.")
    else:
        out.append(f"This placement holds {share:.0%} of the evidence among all placements tried.")
    player = [a for a in (pr.edit.anchors if pr.edit is not None else ()) if a.source == "player"]
    if player:
        out.append(f"Keeps your {len(player)} point{'s' if len(player) != 1 else ''}.")

    def at(t: float) -> tuple[float, float]:
        return float(np.interp(t, inp.t, x)), float(np.interp(t, inp.t, y))

    def lookup(fld: F32, px: float, py: float) -> float:
        j = int(np.clip(round((px - f.gx0) / CELL_M) + f.pad, 0, fld.shape[1] - 1))
        i = int(np.clip(round((py - f.gy0) / CELL_M) + f.pad, 0, fld.shape[0] - 1))
        return float(fld[i, j])

    groups = pr.groups
    gens = [g for g in groups if g.kind == "generator"]
    gates = [g for g in groups if g.kind == "exit_gate"]
    if gens and pr.places:
        near = 0
        for g in gens:
            px, py = at(g.visits[0])
            if any(math.hypot(px - p.x, py - p.y) <= max(2.0 * p.sigma, 5.0) for p in pr.places):
                near += 1
        out.append(f"{near} of {len(gens)} generators on expected places.")
    elif gens:
        out.append(f"{len(gens)} generator{'s' if len(gens) != 1 else ''}, but no expected places on this map yet.")
    for g in gates:
        px, py = at(g.visits[0])
        d = lookup(f.in_d, px, py) - lookup(f.out_d, px, py)
        out.append("The exit gate is at the outer wall." if abs(d - GATE_IN_M) <= 4.0
                   else f"The exit gate is {abs(d):.0f} m {'inside' if d > 0 else 'outside'} the wall.")  # fmt: skip
    k = np.arange(0, len(inp.t), max(len(inp.t) // 400, 1))
    if pr.exit_t is not None:
        k = k[inp.t[k] < pr.exit_t]
    if len(k):
        od = np.array([lookup(f.out_d, float(x[i]), float(y[i])) for i in k])
        frac = float(np.mean(od > OUT_TOL_M + 2.0))
        out.append("The route stays inside the map." if frac < 0.02 else f"{frac:.0%} of the route is outside the map.")
    for q, seg in enumerate(pr.segs[1:], start=1):
        g = seg.gap_before
        if g is None:
            continue
        a = pr.segs[q - 1].i1 - 1
        d = math.hypot(float(x[seg.i0] - x[a]), float(y[seg.i0] - y[a]))
        what = "carry" if g.why == "carry" else "hook"
        if d <= seg.limit_before + LINK_SLACK_M:
            out.append(f"The {what} at {_fmt_t(g.t0)} spans {d:.0f} m (the killer can walk {seg.limit_before:.0f} m).")
        else:
            out.append(f"The {what} at {_fmt_t(g.t0)} spans {d:.0f} m, more than the killer can walk.")
        if pshare[seg.piece] < SURE_SHARE <= share or pshare[seg.piece] < 0.3:
            out.append(f"The part after the {what} at {_fmt_t(g.t0)} is a guess.")
    return tuple(out)


def best_guess(proposals: Sequence[Proposal]) -> tuple[Proposal | None, bool]:
    """(the proposal the page opens on, whether it is sure enough to be shown without the word "guess")."""
    if not proposals:
        return None, False
    return proposals[0], proposals[0].share >= SURE_SHARE


__all__ = ["DEFAULT_TERMS", "Placed", "Terms", "ask_next", "best_guess", "learned_places",
           "places_for", "propose", "propose_placed"]  # fmt: skip
